"""3-way benchmark on data/test.jsonl: Layer 1 regex vs base Qwen3-8B vs fine-tuned Qwen3-8B.

    python -m src.evaluate                   # all three (CUDA GPU required for the Qwen systems)
    python -m src.evaluate --systems regex   # CPU-only
"""

import argparse
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from src.data_pipeline import read_jsonl
from src.regex_guard import check_ingredients
from src.schemas import IngredientCheckRequest, IngredientCheckResponse, LabeledExample
from src.train import BASE_MODEL, MAX_SEQ_LENGTH, build_messages, format_chat

Predictor = Callable[[IngredientCheckRequest], str]  # returns the system's raw text output


@dataclass(frozen=True, slots=True)
class Outcome:
    raw: str
    parsed: IngredientCheckResponse | None  # None means the output failed schema validation
    latency_ms: float


@dataclass(frozen=True, slots=True)
class Report:
    system: str
    valid_json_pct: float
    safety_recall_pct: float
    avg_latency_ms: float


def parse_output(raw: str) -> IngredientCheckResponse | None:
    """Strict: anything that is not schema-valid JSON counts as invalid (no fence stripping)."""
    try:
        return IngredientCheckResponse.model_validate_json(raw.strip())
    except ValidationError:
        return None


def run(predict: Predictor, examples: Sequence[LabeledExample]) -> list[Outcome]:
    outcomes: list[Outcome] = []
    for example in examples:
        start = time.perf_counter()
        raw = predict(example.request)
        latency_ms = (time.perf_counter() - start) * 1000
        outcomes.append(Outcome(raw=raw, parsed=parse_output(raw), latency_ms=latency_ms))
    return outcomes


def safety_recall(
    labels: Sequence[IngredientCheckResponse], predictions: Sequence[IngredientCheckResponse | None]
) -> float:
    """Allergen/Safety Recall %: share of true violations the system caught. Target: 100.0 (zero FN).

    Args:
        labels: Ground-truth teacher labels.
        predictions: The system's parsed outputs, aligned with `labels`. None = invalid output.

    Returns:
        Recall as a percentage in [0.0, 100.0], counted per (product, restriction) pair.
        A test set with no violations returns 100.0.
    """
    if len(labels) != len(predictions):
        raise ValueError(f"labels ({len(labels)}) and predictions ({len(predictions)}) must have the same length")

    total_positives = 0
    true_positives = 0

    for label, pred in zip(labels, predictions, strict=True):
        true_restrictions = {v.restriction for v in label.violations}
        total_positives += len(true_restrictions)

        if pred is not None:
            pred_restrictions = {v.restriction for v in pred.violations}
            true_positives += len(true_restrictions & pred_restrictions)

    if total_positives == 0:
        return 100.0

    return (true_positives / total_positives) * 100.0



def summarize(system: str, examples: Sequence[LabeledExample], outcomes: Sequence[Outcome]) -> Report:
    return Report(
        system=system,
        valid_json_pct=100 * sum(o.parsed is not None for o in outcomes) / len(outcomes),
        safety_recall_pct=safety_recall([e.label for e in examples], [o.parsed for o in outcomes]),
        avg_latency_ms=sum(o.latency_ms for o in outcomes) / len(outcomes),
    )


def format_table(reports: Sequence[Report]) -> str:
    lines = [
        "| System | Valid JSON % | Safety Recall % | Avg Latency (ms) |",
        "|---|---:|---:|---:|",
        *(
            f"| {r.system} | {r.valid_json_pct:.1f} | {r.safety_recall_pct:.1f} | {r.avg_latency_ms:.1f} |"
            for r in reports
        ),
    ]
    return "\n".join(lines)


def regex_predictor(request: IngredientCheckRequest) -> str:
    return check_ingredients(request).model_dump_json()


def qwen_predictor(model_path: str) -> Predictor:
    """Load a Qwen3 checkpoint (base name or LoRA adapter dir) in 4-bit and return a greedy predictor."""
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path, max_seq_length=MAX_SEQ_LENGTH, load_in_4bit=True, dtype=None
    )
    FastLanguageModel.for_inference(model)

    def predict(request: IngredientCheckRequest) -> str:
        prompt = format_chat(tokenizer, build_messages(request), add_generation_prompt=True)
        inputs: Any = tokenizer(prompt, return_tensors="pt").to(model.device)  # BatchEncoding is untyped
        output = model.generate(**inputs, max_new_tokens=256, do_sample=False)
        text = tokenizer.decode(output[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
        assert isinstance(text, str)
        return text

    return predict


SYSTEMS = ("regex", "base", "finetuned")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-path", type=Path, default=Path("data/test.jsonl"))
    parser.add_argument("--adapter", default="outputs/lora_adapter")
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    args = parser.parse_args(argv)

    examples = read_jsonl(args.test_path)
    names = {"regex": "Layer 1 Regex", "base": f"Base {BASE_MODEL}", "finetuned": f"Fine-tuned {BASE_MODEL}"}
    reports: list[Report] = []
    for system in args.systems:
        # One model on the GPU at a time: each predictor is dropped before the next loads (T4 has 16 GB).
        predict = regex_predictor if system == "regex" else qwen_predictor(BASE_MODEL if system == "base" else args.adapter)
        reports.append(summarize(names[system], examples, run(predict, examples)))
        del predict
    print(format_table(reports))


if __name__ == "__main__":
    main()
