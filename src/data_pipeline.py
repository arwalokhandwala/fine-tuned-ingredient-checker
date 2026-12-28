"""Build data/train.jsonl + data/test.jsonl: stream Open Food Facts, label with a teacher LLM, validate.

    python -m src.data_pipeline            # real run: HF streaming + teacher labels (costs API calls)
    python -m src.data_pipeline --dry-run  # 10 mock rows, no network
"""

import argparse
import logging
import os
import random
import re
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import ValidationError

from src.schemas import IngredientCheckRequest, IngredientCheckResponse, LabeledExample, Restriction, Violation

if TYPE_CHECKING:
    from openai import OpenAI

log = logging.getLogger(__name__)

HF_DATASET = "openfoodfacts/product-database"
DEFAULT_LABELER_MODEL = "gpt-4o-2024-08-06"

TEACHER_PROMPT = """You label food ingredient lists against dietary restrictions.
Restriction meanings:
- no_dairy: any ingredient from animal milk (milk, cream, butter, cheese, whey, casein, lactose, ghee, yogurt).
  Plant "milks" and butters (coconut milk, almond milk, cocoa butter, peanut butter) are NOT dairy.
- no_fish_oil: any fish-derived ingredient (fish oil, fish sauce, anchovy, cod liver oil, fish gelatin).
- no_added_sugar: any added sweetener (sugar, syrups, dextrose, honey, fruit juice concentrate used as sweetener).
- no_refined_oils: industrially refined seed/vegetable oils (sunflower, palm, soybean, canola/rapeseed, corn,
  cottonseed, "vegetable oil", hydrogenated oils). Extra virgin olive oil and cold-pressed oils are allowed.
Check ONLY the restrictions given. Ignore "may contain traces of" allergen warnings.
For each violation, quote the offending ingredient exactly as written. is_compliant is true iff there are none."""

_HTML_TAG = re.compile(r"<[^>]+>")


def pick_text(field: object, langs: Sequence[str] = ("en",)) -> str | None:
    """Return the first non-empty text for one of `langs` from an OFF multilingual field.

    OFF rows store text as [{"lang": "main"|"en"|..., "text": str}, ...]; English text may contain
    <span class="allergen"> markup, which is stripped.
    """
    if not isinstance(field, list):
        return None
    for lang in langs:
        for entry in field:
            if isinstance(entry, Mapping) and entry.get("lang") == lang and isinstance(entry.get("text"), str):
                text = " ".join(_HTML_TAG.sub("", entry["text"]).split())
                if text:
                    return text
    return None


def assign_restrictions(code: str) -> list[Restriction]:
    """Deterministically pick 1-3 restrictions for a product, seeded by its barcode."""
    rng = random.Random(code)
    return sorted(rng.sample(list(Restriction), k=rng.randint(1, 3)))


def to_request(row: Mapping[str, object]) -> IngredientCheckRequest | None:
    ingredients = pick_text(row.get("ingredients_text"))
    code = row.get("code")
    if ingredients is None or not isinstance(code, str):
        return None
    return IngredientCheckRequest(
        ingredients_text=ingredients,
        restrictions=assign_restrictions(code),
        product_name=pick_text(row.get("product_name"), ("en", "main")),
    )


def stream_requests() -> Iterator[IngredientCheckRequest]:
    """Stream products with English ingredient lists from Hugging Face (no full download)."""
    from datasets import load_dataset  # heavy import; only needed for the real run

    for row in load_dataset(HF_DATASET, split="food", streaming=True):
        request = to_request(row)
        if request is not None:
            yield request


def label(client: "OpenAI", model: str, request: IngredientCheckRequest) -> IngredientCheckResponse:
    """Ask the teacher for a label via Structured Outputs, then re-validate it with Pydantic."""
    completion = client.chat.completions.parse(
        model=model,
        temperature=0,
        response_format=IngredientCheckResponse,
        messages=[
            {"role": "system", "content": TEACHER_PROMPT},
            {"role": "user", "content": request.model_dump_json(include={"ingredients_text", "restrictions"})},
        ],
    )
    message = completion.choices[0].message
    if message.parsed is None:
        raise ValueError(f"teacher returned no parsed output (refusal={message.refusal!r})")
    # Re-validate: some OpenAI-compatible servers skip the model_validator during parse.
    return IngredientCheckResponse.model_validate(message.parsed.model_dump())


def label_requests(
    requests: Iterator[IngredientCheckRequest], client: "OpenAI", model: str, n: int, rpm: float | None = None
) -> list[LabeledExample]:
    """Label requests until `n` valid examples exist; invalid teacher output is logged and skipped.

    `rpm` spaces calls to stay under a provider's requests-per-minute cap (e.g. 15 on Gemini's free tier).
    """
    examples: list[LabeledExample] = []
    interval = 60 / rpm if rpm else 0.0
    last_call = float("-inf")
    for request in requests:
        time.sleep(max(0.0, last_call + interval - time.monotonic()))
        last_call = time.monotonic()
        try:
            examples.append(LabeledExample(request=request, label=label(client, model, request)))
        except (ValidationError, ValueError) as exc:
            log.warning("skipping %r: %s", request.product_name, exc)
            continue
        log.info("labeled %d/%d", len(examples), n)
        if len(examples) == n:
            break
    if len(examples) < n:
        raise RuntimeError(f"only {len(examples)}/{n} examples labeled; stream ran out")
    return examples


def split(examples: Sequence[LabeledExample], n_test: int, seed: int) -> tuple[list[LabeledExample], list[LabeledExample]]:
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    return shuffled[n_test:], shuffled[:n_test]


def write_jsonl(path: Path, examples: Sequence[LabeledExample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(e.model_dump_json() + "\n" for e in examples), encoding="utf-8")


def read_jsonl(path: Path) -> list[LabeledExample]:
    return [LabeledExample.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _mock(
    ingredients: str, restrictions: list[Restriction], violations: list[tuple[Restriction, str]], name: str
) -> LabeledExample:
    return LabeledExample(
        request=IngredientCheckRequest(ingredients_text=ingredients, restrictions=restrictions, product_name=name),
        label=IngredientCheckResponse(
            is_compliant=not violations,
            violations=[Violation(restriction=r, ingredient=i) for r, i in violations],
        ),
    )


R = Restriction
MOCK_EXAMPLES: list[LabeledExample] = [
    _mock(
        "Rice noodles, coconut milk, laksa paste (lemongrass, chilli, shrimp paste, fish sauce), tofu puffs",
        [R.NO_DAIRY, R.NO_FISH_OIL], [(R.NO_FISH_OIL, "fish sauce")], "Laksa noodle kit",
    ),
    _mock("Coconut milk (coconut extract 60%, water), guar gum", [R.NO_DAIRY], [], "Coconut milk"),
    _mock("Potatoes, sunflower oil, salt", [R.NO_REFINED_OILS], [(R.NO_REFINED_OILS, "sunflower oil")], "Ready salted crisps"),
    _mock(
        "Sugar, palm oil, hazelnuts 13%, skimmed milk powder 8.7%, fat-reduced cocoa 7.4%, emulsifier: lecithins (soya), vanillin",
        [R.NO_ADDED_SUGAR, R.NO_DAIRY, R.NO_REFINED_OILS],
        [(R.NO_ADDED_SUGAR, "Sugar"), (R.NO_DAIRY, "skimmed milk powder"), (R.NO_REFINED_OILS, "palm oil")],
        "Hazelnut cocoa spread",
    ),
    _mock("Wholegrain rolled oats", [R.NO_ADDED_SUGAR, R.NO_DAIRY], [], "Rolled oats"),
    _mock(
        "Rapeseed oil, water, parmesan cheese (milk), egg yolk, anchovies, garlic, lemon juice",
        [R.NO_DAIRY, R.NO_FISH_OIL],
        [(R.NO_DAIRY, "parmesan cheese (milk)"), (R.NO_FISH_OIL, "anchovies")],
        "Caesar dressing",
    ),
    _mock("Fish oil (from anchovy, sardine), gelatin, glycerol", [R.NO_FISH_OIL], [(R.NO_FISH_OIL, "Fish oil")], "Omega-3 capsules"),
    _mock("Water, almonds 2.5%, sea salt, gellan gum", [R.NO_DAIRY, R.NO_ADDED_SUGAR], [], "Unsweetened almond drink"),
    _mock(
        "Oats, glucose syrup, honey, sunflower oil, almonds",
        [R.NO_ADDED_SUGAR],
        [(R.NO_ADDED_SUGAR, "glucose syrup"), (R.NO_ADDED_SUGAR, "honey")],
        "Honey oat bar",
    ),
    _mock(
        "Pasteurised milk, live cultures (L. bulgaricus, S. thermophilus)",
        [R.NO_DAIRY], [(R.NO_DAIRY, "Pasteurised milk")], "Greek yogurt",
    ),
]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="write 10 mock rows; no network")
    parser.add_argument("--out-dir", type=Path, help="default: data/ (data/dry_run/ with --dry-run)")
    parser.add_argument("--n-train", type=int, default=300)
    parser.add_argument("--n-test", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per HTTP request drowns the progress log

    if args.dry_run:
        # Separate default dir so a dry run never overwrites paid-for teacher labels.
        out_dir: Path = args.out_dir or Path("data/dry_run")
        examples, n_test = MOCK_EXAMPLES, 2
    else:
        from openai import OpenAI  # reads OPENAI_API_KEY / OPENAI_BASE_URL

        rpm = os.environ.get("LABELER_RPM")

        out_dir = args.out_dir or Path("data")
        model = os.environ.get("LABELER_MODEL", DEFAULT_LABELER_MODEL)
        # Extra retries ride out an occasional 429 even with rpm set; the SDK backs off between them.
        client = OpenAI(max_retries=8)
        examples = label_requests(
            stream_requests(), client, model, args.n_train + args.n_test, float(rpm) if rpm else None
        )
        n_test = args.n_test

    train, test = split(examples, n_test, args.seed)
    write_jsonl(out_dir / "train.jsonl", train)
    write_jsonl(out_dir / "test.jsonl", test)
    log.info("wrote %d train / %d test rows to %s", len(train), len(test), out_dir)


if __name__ == "__main__":
    main()
