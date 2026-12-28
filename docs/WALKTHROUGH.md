# Walkthrough: the concept chain

Read top to bottom. Each step answers the question the step before it raises.
Every step has the same shape: **Idea → Why → In this repo → Interview line.**

```
1. Problem → 2. Regex limits → 3. Why not RAG / reasoning models → 4. QLoRA distillation → 5. Production: vLLM + guided decoding
```

---

## 1. The problem

**Idea.** Given a food label's ingredient list and a user's restrictions, say which restrictions are violated and by which ingredient.

**Why it's hard.**
- Labels are free text: nested brackets, percentages, typos, many languages.
- Meaning depends on context. "Milk" is dairy, but "coconut milk" isn't.
- A **false negative** means telling an allergic user that something is safe when it isn't. A false alarm only costs a little convenience. So the metric is **Safety Recall** (zero false negatives), not accuracy.
- Downstream code needs **machine-readable output**, so every answer must be valid JSON in a fixed schema.

**In this repo.** [src/schemas.py](../src/schemas.py) defines the contract: `IngredientCheckRequest` goes in and `IngredientCheckResponse` comes out. A model validator rejects responses where `is_compliant` disagrees with `violations`.

**Interview line.** *"I defined the output contract before the model. The model's job is to fill a schema, and anything outside the schema is an error."*

➡️ **Next question:** what's the cheapest thing that could work?

---

## 2. Regex: what it's good at, and where it breaks

**Idea.** Layer 1 is one pattern per restriction, plus a short list of exclusions.

**What it's good at.**
- It's free, takes microseconds, and is deterministic.
- It's easy to audit: every flag points at the exact text that matched.
- It catches the big obvious majority: "sugar", "palm oil", "milk".

**Where it breaks.**
- **False positives from context.** "Coconut milk", "cocoa butter" and "peanut butter" all match `milk|butter`. Each needs a hand-written exclusion.
- **False negatives from the long tail.** "Laksa paste" hides fish sauce, and "natural flavouring (contains anchovy)" hides fish. No pattern list ever finishes.
- **Exclusions interact.** "Coconut milk, skimmed milk powder" must exclude the first "milk" but still flag the second.
- Every new language or restriction means another round of patterns.

**In this repo.** [src/regex_guard.py](../src/regex_guard.py). The test `test_coconut_milk_exclusion_does_not_hide_real_dairy` exists because a careless exclusion silently drops real violations.

**Interview line.** *"Regex handles the easy majority for free. It does a poor job on context and the long tail, and that's the gap the model fills."*

➡️ **Next question:** why not just call a big model for everything?

---

## 3. Why not RAG? Why not a reasoning model?

**RAG (retrieval-augmented generation)**
- RAG fixes **missing knowledge**. Here the model already knows fish sauce is made from fish.
- The real problem is **consistent classification into a fixed schema**. Retrieval doesn't help with that.
- RAG adds a vector store, an extra round trip, and a new failure mode: fetching the wrong document.

**Reasoning / "thinking" models**
- They spend hundreds to thousands of hidden tokens per request, which means more latency and more cost per call.
- The output length varies, so latency is unpredictable, which is bad for an API with a time budget.
- This task is shallow pattern-plus-context work, so long chains of reasoning don't buy recall.
- A frontier model is still useful **offline**, as a teacher that labels the training data.

**In this repo.** Qwen3 is a hybrid model, and `enable_thinking=False` switches its reasoning off. That flag is applied the same way in training and inference; see `format_chat` in [src/train.py](../src/train.py).

**Interview line.** *"Use the big model once, offline, to write labels. Serve a small model that has learned to copy it."*

➡️ **Next question:** how does the small model learn to copy it cheaply?

---

## 4. QLoRA distillation

**Distillation**
- The teacher (a large model behind an OpenAI-compatible API) labels about 350 real Open Food Facts products.
- Labels come back through **Structured Outputs**, so each one is schema-shaped before it's saved, and Pydantic checks it again on save.
- The student (Qwen3-8B) learns the mapping from input to JSON.

**QLoRA = quantized base + LoRA adapters**
- **Q (4-bit):** the 8B base weights are frozen and loaded in 4-bit (NF4), about 5–6 GB, so they fit on a 16 GB T4.
- **LoRA:** a small pair of low-rank matrices sits beside chosen linear layers, and only those are trained, typically well under 1% of the parameters.
- **Knobs:**
  - `r` (rank) is the adapter's capacity.
  - `lora_alpha / r` scales how much the adapter changes the output.
  - `target_modules` chooses which layers get adapters: attention only, or attention plus MLP.
- **Train on responses only:** the loss covers just the assistant's JSON. The long system prompt is context, not something to learn.

**Why it works with 300 rows.** The model already knows the domain. Fine-tuning teaches *format and policy*, such as "coconut milk isn't dairy" and "only output this JSON". It doesn't teach new facts.

**In this repo.** [src/data_pipeline.py](../src/data_pipeline.py) builds the data. [src/train.py](../src/train.py) runs Unsloth for one epoch with fp16 on the T4. [src/evaluate.py](../src/evaluate.py) shows whether it worked: base vs fine-tuned on Valid JSON % and Safety Recall %.

**Interview line.** *"Fine-tuning changed behaviour, not knowledge: the base model already knew the facts, and the adapter taught it our schema and our edge-case policy."*

➡️ **Next question:** how does this hold up at real traffic?

---

## 5. Production scaling: vLLM + guided decoding

**vLLM serving**
- **PagedAttention + continuous batching** give much higher throughput than calling `model.generate()` in a loop.
- **LoRA serving:** vLLM can load adapters on top of one shared base model (`--enable-lora`). One GPU can serve several adapter versions, which makes A/B tests and rollbacks cheap.
- It exposes an **OpenAI-compatible API**. The data pipeline's client code works against it unchanged.

**Guided (constrained) decoding**
- Pass the `IngredientCheckResponse` JSON schema to vLLM's structured-output / guided-JSON option. At each step, the decoder may only pick tokens that keep the output valid against the schema.
- Result: **Valid JSON % becomes ~100% by construction**, not by hoping the model behaves.
- Pydantic still validates afterwards. Guided decoding guarantees the *shape*; the model validator checks the *logic* (`is_compliant` must agree with `violations`).

**Full production path**
1. Pydantic validates the request.
2. Layer 1 regex runs. A confident verdict returns in microseconds.
3. Ambiguous cases go to vLLM (Qwen3-8B + LoRA, thinking off, guided JSON).
4. Pydantic validates the response. Anything invalid **fails closed** and is treated as unsafe.

**Interview line.** *"Regex absorbs the cheap traffic, vLLM batches the rest, guided decoding makes the format guaranteed, and Pydantic is the final gate. Every layer fails closed."*

---

## One-breath summary

> Contract first. Regex for the cheap majority. A big teacher labels data offline. QLoRA distils it into an 8B student with thinking off. vLLM with guided decoding serves it fast and schema-safe. Recall is the metric, because a miss is a safety bug.
