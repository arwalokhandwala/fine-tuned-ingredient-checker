# fine-tuned-ingredient-checker

Checks a food label's ingredient list against dietary restrictions (`no_dairy`, `no_fish_oil`, `no_added_sugar`, `no_refined_oils`) and returns schema-valid JSON listing each violation.

## Executive summary

- **Problem:** Ingredient lists are messy free text. "Coconut milk" isn't dairy, and "laksa paste (… fish sauce)" is fish. A missed violation (false negative) is a safety failure, so **Safety Recall** is the headline metric.
- **Approach:** a 2-layer hybrid.
  - **Layer 1** is a deterministic regex filter: free, instant and explainable. It handles the obvious cases.
  - **Layer 2** is `Qwen/Qwen3-8B` fine-tuned with QLoRA, distilled from a large teacher model's labels. It handles context the regex can't. Thinking mode is off (`enable_thinking=False`) for low, predictable latency.
- **Contract:** every output from either layer is validated by Pydantic v2 ([src/schemas.py](src/schemas.py)). Invalid output is an error and is never passed downstream.
- **Cost:** training is one epoch over 300 examples on a single 16 GB T4.

## Architecture

```mermaid
flowchart TD
    A["Ingredient list + restrictions<br/>IngredientCheckRequest"] --> V1{"Pydantic v2<br/>request validation"}
    V1 -- invalid --> E["Reject: 422 / ValidationError"]
    V1 -- valid --> L1["Layer 1: regex_guard.py<br/>patterns + exclusions"]
    L1 -- confident verdict --> V2{"Pydantic v2<br/>response validation"}
    L1 -- ambiguous --> L2["Layer 2: fine-tuned Qwen3-8B<br/>LoRA adapter, enable_thinking=False"]
    L2 --> V2
    V2 -- invalid --> F["Fail closed: treat as unsafe"]
    V2 -- valid --> R["IngredientCheckResponse"]

    subgraph Offline training
        OFF["Open Food Facts<br/>HF streaming"] --> T["Teacher LLM<br/>Structured Outputs"]
        T --> D["data/train.jsonl 300<br/>data/test.jsonl 50"]
        D --> Q["QLoRA via Unsloth<br/>train.py"]
        Q --> L2
    end
```

## Quickstart

No local GPU? [Open `notebooks/colab_runner.ipynb` in Colab](https://colab.research.google.com/github/arwalokhandwala/fine-tuned-ingredient-checker/blob/main/notebooks/colab_runner.ipynb) and run every cell on a free T4. It goes from data to train to eval.

```bash
make install    # uv venv + editable install with dev deps
```

```bash
make test       # pytest -W error + mypy --strict
```

```bash
make data-dry   # 10 mock rows -> data/dry_run/ (no network)
```

```bash
make data       # real run: needs OPENAI_API_KEY (optional OPENAI_BASE_URL, LABELER_MODEL, LABELER_RPM)
```

On a CUDA GPU machine (a T4 is enough), install the training extras first:

```bash
uv pip install --python .venv/bin/python -e ".[train]"
```

```bash
make train      # writes outputs/lora_adapter/
```

```bash
make eval       # prints the benchmark table below
```

`python -m src.evaluate --systems regex` runs the regex-only benchmark on a CPU.

## Benchmark results

Run on `data/test.jsonl` (50 held-out products). **Not run yet:** fill in from `make eval` output.

| System | Valid JSON % | Safety Recall % | Avg Latency (ms) |
|---|---:|---:|---:|
| Layer 1 Regex | — | — | — |
| Base Qwen/Qwen3-8B | — | — | — |
| Fine-tuned Qwen/Qwen3-8B | — | — | — |

How each column is measured:

- **Valid JSON %:** the raw output parses and validates against `IngredientCheckResponse` with no fence stripping.
- **Safety Recall %:** the share of true violations caught. Invalid output counts as a miss.
- **Avg Latency (ms):** wall-clock time per item with greedy decoding, batch size 1.

## Layout

| Path | Responsibility |
|---|---|
| [src/schemas.py](src/schemas.py) | Pydantic v2 contracts |
| [src/regex_guard.py](src/regex_guard.py) | Layer 1 regex filter |
| [src/data_pipeline.py](src/data_pipeline.py) | HF streaming → teacher labels → JSONL |
| [src/train.py](src/train.py) | Unsloth QLoRA fine-tune |
| [src/evaluate.py](src/evaluate.py) | 3-way benchmark |
| [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md) | Concept chain, read top to bottom |
