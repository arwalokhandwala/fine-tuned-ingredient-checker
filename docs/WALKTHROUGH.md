# Walkthrough: the concept chain

This document has 6 links. Each link answers the question at the end of the link before it.
Read them in order. Each link has the same parts:

1. **Fact**: what is true before we decide anything.
2. **Idea**: what we do because of that fact.
3. **Trade-off**: what we gain, what we pay, and what we chose.
4. **Recall check**: a question with a hidden answer. Answer it before you open it.
5. **Next question**: the question that the next link answers.

```
Problem → Regex → Why not RAG or a reasoning model → QLoRA distillation → The live app → Production serving
```

---

## Link 1: The problem

**Fact.** A food label lists its ingredients as free text.

**The task.** A user gives one or more restrictions, for example "no fish". The system reads the label. It reports each ingredient that breaks a restriction.

**Example.** A laksa label says "laksa paste (lemongrass, chilli, fish sauce)". The word "fish oil" is not on the label. But fish sauce comes from fish. So the label breaks "no fish".

**Two errors, two costs.**
- **False positive:** the system flags a safe product. The user loses one product choice.
- **False negative:** the system passes an unsafe product. The user can get sick.

A false negative costs much more. So the main metric is **recall**: the percentage of true violations that the system finds. The target is 100%, which means zero false negatives.

**Why the output has a fixed format.** Other software reads the result. That software needs the same fields every time. So the contract comes first: one Pydantic schema for the input and one for the output ([src/schemas.py](../src/schemas.py)). If an answer does not match the schema, the system rejects it.

**Fail closed.** When the system cannot give a valid answer, it treats the product as unsafe. It never treats "no answer" as "safe".

**Trade-off: recall against precision.**

| Option | Gain | Cost |
|---|---|---|
| Flag more often | Higher recall: fewer unsafe products pass | Lower precision: more safe products get flagged |
| Flag less often | Higher precision | Lower recall: more unsafe products pass |

**Our choice:** high recall first. A false alarm is an annoyance. A miss is a safety failure.

<details><summary><b>Recall check:</b> Which error is worse here, and what does "fail closed" mean?</summary>

A false negative is worse, because it tells the user that an unsafe product is safe. "Fail closed" means that an invalid or missing answer counts as unsafe.
</details>

**Next question:** What is the simplest tool that can find "fish sauce" in text?

---

## Link 2: Regex, the first layer

**Fact.** Most violations use common words: "sugar", "palm oil", "milk".

**Idea.** A regular expression (regex) is a text pattern. Write one pattern for each restriction. Run the patterns on the label. This is Layer 1 ([src/regex_guard.py](../src/regex_guard.py)).

**What regex does well.**
- It costs nothing and runs in about 0.1 ms.
- It is **deterministic**: the same input always gives the same output.
- It is **explainable**: each flag points to the exact text that matched.

**Where regex fails.**
- **Context.** "Coconut milk" matches the pattern `milk`, but it is not dairy. Each case like this needs a hand-written exclusion rule.
- **Hidden ingredients.** "Natural flavouring (contains anchovy)" hides fish. The list of patterns never ends.
- **Rules that interact.** In "coconut milk, skimmed milk powder", the system must skip the first "milk" and flag the second. A broad exclusion rule skips both and causes a false negative.

**Result on our test set:** regex finds 80.0% of violations.

**Trade-off: rules against a model.**

| Option | Gain | Cost |
|---|---|---|
| Regex only | Free, fast, explainable, easy to test | Misses context and the long tail of rare ingredients |
| Model only | Understands context | Slower, costs GPU time, can give invalid output |
| Regex first, then model | Regex handles common cases for free; the model handles context | Two systems to build and maintain |

**Our choice:** both layers. Regex is the cheap first pass. The model handles the cases that need context.

<details><summary><b>Recall check:</b> Name two reasons why regex alone cannot reach 100% recall.</summary>

1. It cannot read context, so it needs a manual exclusion rule for each case like "coconut milk".
2. It cannot know every hidden ingredient, such as fish inside "natural flavouring".
</details>

**Next question:** If we need a model, why not use the largest model available, or give it extra documents?

---

## Link 3: Why not RAG or a reasoning model

**Fact.** A large language model already knows that fish sauce comes from fish. The knowledge is not missing.

**What is missing is consistent behavior.** The model must apply our rules the same way every time. It must also return JSON that matches our schema every time.

**RAG (retrieval-augmented generation).** RAG searches a document store and adds the results to the prompt.
- RAG solves missing knowledge. Our problem is not missing knowledge.
- RAG adds a vector database, an extra network call, and a new failure: it can retrieve the wrong document.

**Reasoning models.** A reasoning model writes hidden "thinking" tokens before it answers.
- Each thinking token costs time and money.
- The number of thinking tokens changes from request to request. So the latency is not predictable.
- Our task is short classification. Long reasoning does not add much recall.

**Qwen3 can do both.** Qwen3 is a hybrid model: it can think or not think. We set `enable_thinking=False` everywhere: in training, in evaluation and in serving. If the setting differs between training and serving, the model sees a format at serving time that it did not see in training. This problem is **train/serve skew**.

**Prompting a large API model for every request.**
- It works, but each request costs money and depends on an outside service.
- The data leaves our system.

**Trade-off: where the large model goes.**

| Option | Gain | Cost |
|---|---|---|
| Large API model for every request | Best quality, no training | Cost for each request, network latency, outside dependency |
| RAG | Adds facts | Our problem is behavior, not facts; extra parts to fail |
| Reasoning model | Better on multi-step problems | High and variable latency |
| Large model offline as a teacher, small model online | Low cost per request, we own the model | Needs a training pipeline |

**Our choice:** use the large model once, offline, to label data. Serve a small model that learns from those labels.

<details><summary><b>Recall check:</b> Why does RAG not help this task, and what is train/serve skew?</summary>

RAG adds knowledge, but the model already has the knowledge. The task needs consistent behavior and format. Train/serve skew is a difference between the input format in training and the input format in serving. Here it happens if `enable_thinking` differs between the two.
</details>

**Next question:** How does a small model learn from a large model on one cheap GPU?

---

## Link 4: QLoRA distillation

**Fact.** Our GPU is a free Colab T4 with 16 GB of memory. Qwen3-8B in 16-bit needs about 16 GB for the weights alone, so it does not fit for training.

### Step A: Distillation

**Distillation** means a large **teacher** model labels data, and a small **student** model learns from the labels.
- Teacher: `gemini-3.5-flash-lite`, through an OpenAI-compatible API.
- Data: 350 real products from Open Food Facts. 300 are for training and 50 are for testing.
- The teacher returns labels through **Structured Outputs**, so each label already matches the schema. Pydantic checks each label again before we save it ([src/data_pipeline.py](../src/data_pipeline.py)).

**Important limit.** Our test labels also come from the teacher. So our recall number measures agreement with the teacher, not with a human expert. If the teacher is wrong, the student learns the same error. The teacher quality sets the upper limit for the student.

### Step B: Quantization (the "Q")

**Quantization** stores each weight in fewer bits. QLoRA stores the base weights in 4-bit NF4 format. The 8B model then needs about 5 to 6 GB, and it fits on the T4. The base weights are frozen: training does not change them.

### Step C: LoRA

**LoRA (low-rank adaptation)** adds two small matrices next to selected layers. Training changes only these small matrices. These matrices are the **adapter**.

Our settings ([src/train.py](../src/train.py)):

| Setting | Value | What it controls |
|---|---|---|
| `r` (rank) | 16 | The size of the adapter, so how much it can learn |
| `lora_alpha` | 16 | How strongly the adapter changes the output. The scale is `alpha / r` = 1.0 |
| `target_modules` | All 7 linear layers | Which layers get an adapter: attention (`q`, `k`, `v`, `o`) and MLP (`gate`, `up`, `down`) |
| Epochs | 1 | How many times the model sees each example |

These settings give about 43.6 million trainable parameters. That is about 0.5% of the 8 billion in the base model.

**Train on responses only.** The loss uses only the JSON answer. The long system prompt is input, not something the model must learn to write.

**Why 300 examples are enough.** The model already knows the facts about food. Fine-tuning teaches it two behaviors: our output format, and our rules for edge cases such as "coconut milk is not dairy".

**Trade-off: adapter size.**

| Option | Gain | Cost |
|---|---|---|
| Low rank, attention only | Less memory, less **overfitting** (learning the training rows instead of the rule) | Can fail to learn a strict output format |
| Higher rank, all layers | Learns format and rules better | More memory, more overfitting risk on 300 rows |
| Full fine-tune | Maximum capacity | Does not fit on a T4; can damage what the model already knows (**catastrophic forgetting**) |

**Our choice:** rank 16 on all 7 layers, 1 epoch. All layers help the model learn the strict format. One epoch limits overfitting on a small dataset.

### Step D: The result

| System | Valid JSON % | Safety Recall % | Avg Latency (ms) |
|---|---:|---:|---:|
| Layer 1 Regex | 100.0 | 80.0 | 0.1 |
| Base Qwen3-8B | 96.0 | 82.5 | 3041.2 |
| Fine-tuned Qwen3-8B | 100.0 | 87.5 | 2101.8 |

- Fine-tuning raised valid JSON from 96% to 100%.
- Fine-tuning raised recall by 5.0 points over the base model and 7.5 points over regex.
- Fine-tuning reduced latency by 31%. We have not measured the cause yet.
- The test set has only 50 products. So a difference of a few points can come from one or two examples.
- We do not measure precision yet. So we do not know the false-positive rate.

<details><summary><b>Recall check:</b> What does each letter in QLoRA do, and why does 87.5% recall not mean "87.5% correct"?</summary>

"Q" stores the frozen base model in 4-bit, so it fits on a 16 GB GPU. "LoRA" trains small adapter matrices instead of the full model. 87.5% recall means the system found 87.5% of the violations that the teacher found. It does not measure false positives, and it compares with the teacher, not with human experts.
</details>

**Next question:** How does a person in a shop get a verdict from this model?

---

## Link 5: The live app, from photo to verdict

**Fact.** People in a shop do not type an ingredient list. They take a photo. Qwen3-8B reads text only, so it cannot read the photo.

**Idea.** Add one step before the two layers, and keep the tested text pipeline the same.

1. **Photo reader:** a vision model (Gemini, free tier) copies the ingredient list from the photo.
2. **Text box:** the app shows the text. The user compares it with the label and can fix a word.
3. **Router** ([src/predict.py](../src/predict.py)): regex runs first. A regex hit returns "do not eat" at once, and the model is not called.
4. **Layer 2:** only labels that look clean go to the model. This is fine-tuned Qwen3-8B on a GPU, or Gemini without a GPU.
5. **Pydantic:** the answer must match the contract. If it does not, the app says "do not eat". This is **fail closed**.

**Why the text box matters.** A misread can drop an ingredient. A dropped ingredient can give a wrong "safe" verdict. So the user sees the text before they trust the verdict. If the reader finds no text, the app gives no verdict.

**Trade-off: who reads the photo.**

| Option | Gain | Cost |
|---|---|---|
| Vision API (our choice) | Reads curved, glossy and small print well; returns only the ingredient list | The photo leaves the machine; a rate limit on the free tier |
| Local OCR on the CPU | The photo stays on the machine; no limit | Weaker on hard photos; returns all text, so the app must find the ingredient list |
| A vision-language model as Layer 2 | One model for photo and check | We must label photos and fine-tune again; the tested text pipeline changes |

**Trade-off: when to stop early.**

| Option | Gain | Cost |
|---|---|---|
| Stop at a regex hit (our choice) | 0.1 ms for obvious cases; no model cost | The list of violations can be incomplete |
| Always run the model | A full list of violations | About 2 seconds and one model call for every label |

<details><summary><b>Recall check:</b> Why can the app stop at a regex hit, but not at a regex "no hit"?</summary>

A regex hit already gives the correct verdict: do not eat. A regex "no hit" can be wrong, because regex cannot read hidden names like "nam pla". So a clean label must go to the model.
</details>

**Next question:** How do we serve this model to many users quickly and safely?

---

## Link 6: Production serving with vLLM and guided decoding

**Fact.** Our evaluation calls `model.generate()` for one request at a time. The GPU stays mostly idle between requests. This method does not scale.

### vLLM

vLLM is an inference server for language models.
- **Continuous batching:** vLLM adds new requests to the running batch at each step. It does not wait for the current batch to finish. This keeps the GPU busy.
- **PagedAttention:** vLLM stores the attention cache (the **KV cache**) in small blocks, like pages in memory. Less memory is wasted, so more requests fit at the same time.
- **Multi-LoRA serving:** one base model can serve many adapters. A new adapter version does not need a new GPU. This makes A/B tests and rollbacks cheap.
- **OpenAI-compatible API:** the client code in our data pipeline also works with vLLM.

### Guided decoding

**Guided decoding** (also called constrained decoding) limits which tokens the model can choose at each step. We give vLLM the JSON schema of `IngredientCheckResponse`. The model can then only produce JSON that matches the schema.

- Result: valid JSON becomes close to 100% because invalid output is impossible, not because the model behaves well.
- Pydantic still checks every answer. Guided decoding controls the **shape** of the JSON. Pydantic also checks the **logic**: `is_compliant` must agree with the list of violations.

### The full request path

1. Pydantic checks the request.
2. Regex runs.
3. The model runs on vLLM with the adapter, thinking off and guided JSON.
4. Pydantic checks the response.
5. If any step fails, the system treats the product as unsafe.

Each layer catches a different type of error. This design is **defense in depth**.

**Trade-off: how to combine the two layers.**

| Option | Gain | Cost |
|---|---|---|
| Regex decides clear cases, model gets the rest | Lowest cost and latency | A regex miss on a "clear" case is never checked again |
| Run both, flag if either flags (union) | Highest recall | Model runs on every request; more false positives |
| Model only | One system | Loses regex speed and explainability |

**Our choice for the next step:** test the union. Recall is the main metric, so the extra cost and false positives are acceptable if recall goes up.

**What production also needs.**
- **Latency percentiles:** report p50 and p95 latency, not only the average. A few slow requests can hide in an average.
- **Monitoring and drift:** new products and new ingredient words appear over time. Track the flag rate and sample answers for human review.
- **A human-labeled test set:** this removes the dependence on the teacher for the final recall number.

<details><summary><b>Recall check:</b> What does guided decoding guarantee, and what does it not guarantee?</summary>

It guarantees that the output matches the JSON schema. It does not guarantee that the answer is correct, or that `is_compliant` agrees with the violations. Pydantic checks that logic, and recall measures correctness.
</details>

---

## The chain on one page

1. **Problem:** a missed violation can make a user sick, so recall is the main metric and the system fails closed.
2. **Regex:** free, fast and explainable, but it cannot read context. It finds 80%.
3. **Not RAG, not reasoning:** the model already has the knowledge. We need consistent behavior at low, predictable latency.
4. **QLoRA distillation:** a large teacher labels data once. A 4-bit base with a small adapter learns from it on one T4. Recall goes to 87.5% with 100% valid JSON.
5. **The live app:** a vision model reads the photo, the user checks the text, regex stops obvious cases, and the model checks the rest.
6. **Production:** vLLM gives throughput, guided decoding gives valid JSON, Pydantic is the final check, and every layer fails closed.
