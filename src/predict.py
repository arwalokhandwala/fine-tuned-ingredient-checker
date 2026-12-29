"""Live 2-layer router: regex first, then a model, with a fail-closed output contract.

    python -m src.predict --ingredients "Rice noodles, nam pla" --restrictions no_dairy no_fish_oil
"""

import argparse
import logging
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from src.regex_guard import check_ingredients
from src.schemas import IngredientCheckRequest, IngredientCheckResponse, Restriction, Violation

log = logging.getLogger(__name__)

Source = Literal["layer_1_regex", "layer_2_finetuned", "layer_2_teacher", "fail_closed"]
DEFAULT_ADAPTER = Path("outputs/lora_adapter")
FAIL_CLOSED_INGREDIENT = "Could not verify: Layer 2 gave no valid answer"


class Prediction(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    response: IngredientCheckResponse
    source: Source
    latency_ms: float


@dataclass(frozen=True, slots=True)
class Layer2:
    source: Literal["layer_2_finetuned", "layer_2_teacher"]
    run: Callable[[IngredientCheckRequest], IngredientCheckResponse]


def fail_closed(request: IngredientCheckRequest) -> IngredientCheckResponse:
    """An 'unsafe' verdict for every requested restriction, used when no valid answer exists."""
    return IngredientCheckResponse(
        is_compliant=False,
        violations=[Violation(restriction=r, ingredient=FAIL_CLOSED_INGREDIENT) for r in request.restrictions],
    )


def predict(request: IngredientCheckRequest, layer2: Layer2) -> Prediction:
    """Route one request through both layers.

    Layer 1 short-circuits on any violation: the verdict is already "do not eat". In that case the
    violation list holds only what regex found, so a second, hidden violation is not listed.
    """
    start = time.perf_counter()
    source: Source
    regex = check_ingredients(request)
    if not regex.is_compliant:
        response, source = regex, "layer_1_regex"
    else:
        try:
            # Re-validate: a backend can return a model that skipped validation.
            response = IngredientCheckResponse.model_validate(layer2.run(request).model_dump())
            source = layer2.source
        except Exception:  # safety boundary: any Layer 2 failure (API, GPU, invalid JSON) means unsafe
            log.exception("Layer 2 failed; failing closed")
            response, source = fail_closed(request), "fail_closed"
    return Prediction(response=response, source=source, latency_ms=(time.perf_counter() - start) * 1000)


def _has_cuda() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def load_layer2(adapter: Path = DEFAULT_ADAPTER) -> Layer2:
    """Fine-tuned Qwen3-8B on a CUDA GPU; otherwise the OpenAI-compatible teacher model."""
    if adapter.exists() and _has_cuda():
        from src.evaluate import parse_output, qwen_predictor

        generate = qwen_predictor(str(adapter))

        def run_finetuned(request: IngredientCheckRequest) -> IngredientCheckResponse:
            parsed = parse_output(generate(request))
            if parsed is None:
                raise ValueError("fine-tuned model returned invalid JSON")
            return parsed

        log.info("Layer 2: fine-tuned Qwen3-8B from %s", adapter)
        return Layer2("layer_2_finetuned", run_finetuned)

    if os.environ.get("OPENAI_API_KEY"):
        from openai import OpenAI

        from src.data_pipeline import DEFAULT_LABELER_MODEL, label

        client = OpenAI()
        model = os.environ.get("LABELER_MODEL", DEFAULT_LABELER_MODEL)
        log.info("Layer 2: teacher model %s (no GPU or no adapter at %s)", model, adapter)
        return Layer2("layer_2_teacher", lambda request: label(client, model, request))

    raise RuntimeError(
        f"Layer 2 needs a CUDA GPU with an adapter at {adapter}, or OPENAI_API_KEY for the teacher model."
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ingredients", required=True, help="the ingredient list, as printed on the label")
    parser.add_argument("--restrictions", nargs="+", required=True, choices=[r.value for r in Restriction])
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    request = IngredientCheckRequest(
        ingredients_text=args.ingredients, restrictions=[Restriction(r) for r in args.restrictions]
    )
    print(predict(request, load_layer2(args.adapter)).model_dump_json(indent=2))


if __name__ == "__main__":
    main()
