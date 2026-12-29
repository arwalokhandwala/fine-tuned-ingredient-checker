# fine-tuned-ingredient-checker

**TL;DR**
- This repo checks a food label against dietary restrictions. It reports each ingredient that breaks a restriction.
- It uses two layers: a regex filter, then a small fine-tuned model (Qwen3-8B with a LoRA adapter).
- The fine-tuned model finds 87.5% of violations with 100% valid JSON. Regex alone finds 80%.
- A mobile web app lets you take a photo of a label and check it: `make app`.

👉 For the full reasoning, one step at a time, read [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md).

---

## 1. Why this project exists

A food label lists its ingredients as free text. People with allergies or diets must read every label by hand.

The text is hard to read correctly:
- "Coconut milk" contains the word "milk", but it is not dairy.
- "Laksa paste (lemongrass, chilli, fish sauce)" contains fish, but the word "fish oil" is not on the label.

The two possible errors have very different costs:
- **False positive:** the system flags a safe product. The user loses one product choice.
- **False negative:** the system passes an unsafe product. The user can get sick.

So the main metric is **Safety Recall**: the percentage of true violations that the system finds. The target is 100%.

---

## 2. What we tried, and the limits we found

| Step | Approach | Result | Limit |
|---|---|---|---|
| 1 | **Regex only.** One text pattern for each restriction. | 80.0% recall, 0.1 ms, 100% valid JSON | Cannot read context. Each case like "coconut milk" needs a manual rule. Rare hidden ingredients are missed. |
| 2 | **Base Qwen3-8B with a prompt.** No training. | 82.5% recall, 96% valid JSON, 3041 ms | 4% of answers are not valid JSON. Recall improves only a little over regex. |
| 3 | **RAG** (add retrieved documents to the prompt). Considered, not built. | — | RAG adds knowledge. The model already knows that fish sauce comes from fish. The problem is consistent behavior, not missing knowledge. |
| 4 | **Reasoning model** (the model "thinks" before it answers). Considered, not built. | — | Thinking tokens add cost and latency, and the latency changes per request. Our task is short classification. |
| 5 | **Large API model for every request.** Considered, not built. | — | Cost for each request, network latency, an outside dependency, and the data leaves our system. |
| 6 | **QLoRA distillation.** A large teacher labels data once. Qwen3-8B learns from the labels. | **87.5% recall, 100% valid JSON, 2102 ms** | See [Known limits](#7-known-limits). |

**The decision:** use the large model once, offline, as a teacher. Serve a small model that we own. Keep regex as a free first layer.

---

## 3. What this repo does

1. **Builds a dataset.** It streams 350 real products from Open Food Facts. A teacher model (`gemini-3.5-flash-lite`) labels each product through Structured Outputs. Pydantic checks each label before the pipeline saves it.
2. **Fine-tunes a model.** It trains a LoRA adapter on Qwen3-8B in 4-bit (QLoRA) on one free Colab T4 GPU.
3. **Benchmarks three systems.** It compares regex, base Qwen3-8B and fine-tuned Qwen3-8B on 50 held-out products.
4. **Serves live checks.** A router sends each label through both layers ([src/predict.py](src/predict.py)). You can use it from the command line or from a Gradio web app ([src/app.py](src/app.py)). In the app, you can take a photo of the label. A vision model reads the ingredient list from the photo ([src/label_reader.py](src/label_reader.py)).

Every input and every output goes through one strict Pydantic v2 contract ([src/schemas.py](src/schemas.py)). If an answer does not match the contract, the system treats the product as unsafe. This rule is **fail closed**.

---

## 4. Architecture

**The app at a glance.** One photo goes in. One verdict comes out.

<p align="center"><img src="docs/system-design.svg" alt="System design: phone photo, photo reader, text box, Layer 1 regex, Layer 2 model, Pydantic check, then a verdict or fail closed" width="560"></p>

**The full system, with training.**

```mermaid
flowchart TD
    subgraph Training["Offline: build data and train"]
        OFF["Open Food Facts<br/>streamed from Hugging Face"] --> T["Teacher LLM<br/>Structured Outputs"]
        T --> P1{"Pydantic check"}
        P1 --> D["train.jsonl: 300<br/>test.jsonl: 50"]
        D --> Q["QLoRA with Unsloth<br/>Qwen3-8B, 4-bit, r=16"]
    end

    subgraph Inference["Online: src/predict.py"]
        PH["Label photo"] --> OCR["Vision model reads the text<br/>src/label_reader.py"]
        OCR -- "text shown to the user" --> A
        OCR -- "no text found" --> X2["Ask for a new photo<br/>no verdict"]
        A["Ingredient list + restrictions"] --> V1{"Pydantic: request"}
        V1 -- invalid --> X["Reject"]
        V1 -- valid --> L1["Layer 1: regex<br/>about 0.1 ms"]
        L1 -- "violation found" --> R1["Result: DO NOT EAT<br/>source: layer_1_regex"]
        L1 -- "no violation" --> L2["Layer 2: fine-tuned Qwen3-8B on GPU<br/>or teacher model on CPU"]
        L2 --> V2{"Pydantic: response"}
        V2 -- valid --> R2["Result<br/>source: layer_2_*"]
        V2 -- "invalid or error" --> F["Fail closed: DO NOT EAT<br/>source: fail_closed"]
    end

    Q --> L2
```

**Why Layer 1 stops at the first violation.** A regex hit is already a "do not eat" verdict, so the model call is not necessary. This saves about 2 seconds for each obvious case. Only labels that look clean go to the model, which can find hidden ingredients.

**Why the photo text is shown.** The vision model can misread small print. If it drops an ingredient, the check can say "safe" by mistake. So the app puts the text in the text box, and you can compare it with the label. If the model finds no text, the app gives no verdict.

**Layer 2 choice.** With a CUDA GPU and an adapter in `outputs/lora_adapter/`, Layer 2 is the fine-tuned model. Without a GPU, Layer 2 is the teacher model through `OPENAI_API_KEY`, so the app also works on a laptop.

---

## 5. Setup

### Path A: your laptop (no GPU)

This path runs the tests, the mock pipeline and the regex benchmark.

```bash
make install
```

```bash
make test
```

```bash
make data-dry
```

```bash
python -m src.evaluate --systems regex --test-path data/dry_run/test.jsonl
```

### Path B: Google Colab (free T4 GPU)

1. Open [`notebooks/colab_runner.ipynb` in Colab](https://colab.research.google.com/github/arwalokhandwala/fine-tuned-ingredient-checker/blob/main/notebooks/colab_runner.ipynb).
2. Set the runtime to **T4 GPU**.
3. Run all cells. The notebook labels the data (about 25 minutes), trains, evaluates, and saves the data and the adapter to Google Drive.

### Path C: check a real label

The app and the command need Layer 2: a CUDA GPU with the adapter, or `OPENAI_API_KEY` for the teacher model.

```bash
python -m src.predict --ingredients "Rice noodles, nam pla, salt" --restrictions no_dairy no_fish_oil
```

```bash
make app
```

The photo button shows only when `OPENAI_API_KEY` is set, because Qwen3-8B reads text only. On a phone, the photo button opens the camera.

To open the app on your phone, add a public link. Anyone with the link can use your GPU or API key, and the link stops after 72 hours.

```bash
make app ARGS="--share"
```

In Colab, use the adapter that the notebook saved to Google Drive:

```python
!make app PY=python ARGS="--share --adapter /content/drive/MyDrive/ingredient-checker/lora_adapter"
```

### Settings for labeling

| Variable | Use |
|---|---|
| `OPENAI_API_KEY` | API key for the teacher model (OpenAI or Gemini) |
| `OPENAI_BASE_URL` | Endpoint for an OpenAI-compatible provider, for example Gemini |
| `LABELER_MODEL` | Teacher model name |
| `LABELER_RPM` | Maximum requests per minute, to stay under a free-tier rate limit |
| `VISION_MODEL` | Model that reads label photos in the app. If not set, the app uses `LABELER_MODEL` |

---

## 6. Metrics

Test set: 50 held-out products. Hardware: Colab T4. Teacher: `gemini-3.5-flash-lite`.

| System | Valid JSON % | Safety Recall % | Avg Latency (ms) |
|---|---:|---:|---:|
| Layer 1 Regex | 100.0 | 80.0 | 0.1 |
| Base Qwen3-8B | 96.0 | 82.5 | 3041.2 |
| Fine-tuned Qwen3-8B | 100.0 | **87.5** | 2101.8 |

**What the numbers show**
- Fine-tuning raised valid JSON from 96% to 100%.
- Fine-tuning raised recall by 5.0 points over the base model and by 7.5 points over regex.
- Fine-tuning reduced latency by 31%. We have not measured the cause yet.

**How we measure**
- **Valid JSON %:** the raw output must parse and match the schema. We do not clean the output first.
- **Safety Recall %:** we count each (product, restriction) pair that the teacher flags. Invalid output counts as a miss.
- **Avg Latency:** time for each product, one request at a time, with greedy decoding.

---

## 7. Known limits

- **The labels come from a teacher model.** So recall measures agreement with the teacher, not with a human expert. Teacher errors become student errors.
- **We do not measure precision yet.** So we do not know the false-positive rate.
- **The test set is small.** With 50 products, one or two examples can move a result by a few points.
- **Zero false negatives is not reached.** The best system still misses 12.5% of violations.
- **The router is not benchmarked as one system yet.** The table above measures each layer on its own.
- **A Layer 1 hit stops the check.** The verdict is correct, but the list shows only what regex found. A second, hidden violation is not listed.
- **Photo reading is not measured.** We have no test set of real label photos. A misread can drop an ingredient and give a wrong "safe" verdict. Always compare the text box with the label.
- **The photo goes to an outside API.** This is true also on the GPU path, because Qwen3-8B cannot read images.
- **The teacher fallback sends the label text to an outside API.** Use the GPU path if the data must stay local.
- **The regex reads English labels only.** It flags "may contain traces of milk" as dairy, and it does not treat shrimp paste as fish.

---

## 8. Design decisions and trade-offs

| Decision | Gain | Cost | Why we chose it |
|---|---|---|---|
| Regex as Layer 1 | Free, 0.1 ms, deterministic, explainable | Cannot read context | It handles common words at no cost. Each flag points to exact text. |
| Distillation instead of an API call per request | Low cost per request; we own the model; data stays with us | Needs a training pipeline; the teacher sets the quality limit | The teacher runs once, offline. Serving cost stays flat. |
| QLoRA instead of a full fine-tune | Fits on a 16 GB T4; base weights stay frozen | Slightly lower capacity | A full fine-tune does not fit on a T4. It can also damage what the model knows (catastrophic forgetting). |
| `r=16`, `alpha=16`, all 7 linear layers | About 43.6M trainable parameters (0.5%); learns the strict format | More memory than attention-only | The model must learn an exact JSON format, and the MLP layers help with that. |
| 1 epoch on 300 rows | Low risk of overfitting | The model sees each example once | The model already knows the facts. It only needs to learn our format and rules. |
| `enable_thinking=False` everywhere | Low, predictable latency | No step-by-step reasoning | The same setting in training, evaluation and serving prevents train/serve skew. |
| Layer 1 stops at the first violation | Obvious cases return in about 0.1 ms, with no model cost | The violation list can be incomplete | The verdict is already "do not eat". Speed matters more than a full list. |
| Teacher model as Layer 2 without a GPU | The app works on any laptop | Cost for each request; data leaves the machine | A demo must run without a GPU. The GPU path stays the default when it is available. |
| A vision API reads the photo, then the text goes through both layers | The tested text pipeline stays the same; the regex still sees exact words | A second model call; the photo leaves the machine | People take photos in a shop; they do not type. A separate step can be tested on its own. |
| Loss on the response only | The model learns the answer, not the prompt | None in practice | The long system prompt is input, not output. |
| Strict Pydantic at every boundary | Invalid data cannot move to the next step | Strict models reject small format differences | A silent format error can hide a safety miss. |

---

## 9. Engineering practices

- **Tests first.** Each core function had a test before it had code. 71 tests run with `pytest -W error`, so any warning fails the run.
- **Static types.** All code passes `mypy --strict`.
- **No GPU in tests.** Tests never load the model. They use a fake tokenizer, so they run on a laptop in under 1 second.
- **One shared prompt function.** Training and evaluation use the same `format_chat`, so the two cannot drift apart.
- **Reproducible data.** Restriction assignment and the train/test split use fixed seeds.
- **Safe dry run.** `--dry-run` writes 10 mock rows to a separate folder, so it never overwrites real labels.
- **Rate limits.** Labeling spaces its calls to a set rate, and the client retries with exponential backoff.
- **Fail closed in code.** Any Layer 2 error, such as an API error or invalid JSON, gives "do not eat". A test checks this.
- **Notebook without logic.** The Colab notebook only calls `make` targets. All logic is in `src/`.

---

## 10. Next steps

1. **Benchmark the router.** Add it as a fourth system in `make eval`.
2. **Union of the two layers.** Today the router stops at the first regex hit. A union runs both layers on every label and lists every violation. This costs a model call for each label.
3. **Benchmark photo reading.** Build a set of real label photos and measure how many ingredients the reader drops.
4. **Measure precision.** Report the false-positive rate next to recall.
5. **A human-labeled test set.** This removes the dependence on the teacher for the final number.
6. **Serve with vLLM.** Continuous batching and PagedAttention give higher throughput. One base model can serve many LoRA adapters.
7. **Guided decoding.** Constrain generation to the JSON schema, so invalid output becomes impossible.
8. **Report p50 and p95 latency.** An average can hide slow requests.

---

## Repository layout

| Path | What it contains |
|---|---|
| [src/schemas.py](src/schemas.py) | Pydantic v2 contracts for input, output and data rows |
| [src/regex_guard.py](src/regex_guard.py) | Layer 1: regex patterns and exclusions |
| [src/data_pipeline.py](src/data_pipeline.py) | Data streaming, teacher labels, JSONL output |
| [src/train.py](src/train.py) | QLoRA fine-tune with Unsloth |
| [src/evaluate.py](src/evaluate.py) | Benchmark of the three systems |
| [src/predict.py](src/predict.py) | Live 2-layer router and command-line tool |
| [src/label_reader.py](src/label_reader.py) | Reads the ingredient list from a label photo |
| [src/app.py](src/app.py) | Mobile-friendly Gradio web app with photo input |
| [tests/](tests/) | 71 tests, no GPU or API key needed |
| [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb) | Colab runner: data, train, eval |
| [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) | The full reasoning as a 6-link chain |
| [CLAUDE.md](CLAUDE.md) | Engineering standards for this repo |
