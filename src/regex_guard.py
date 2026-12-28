"""Layer 1: deterministic regex filter. Fast, explainable, zero-cost."""

import re
from collections.abc import Mapping
from functools import cache

from src.schemas import IngredientCheckRequest, IngredientCheckResponse, Restriction, Violation


@cache
def build_patterns() -> Mapping[Restriction, re.Pattern[str]]:
    """Return one compiled, case-insensitive pattern per restriction.

    Returns:
        A mapping that covers every member of `Restriction`. Each pattern's match
        (`m.group(0)`) is reported verbatim as `Violation.ingredient`, so match the
        whole ingredient phrase ("fish sauce", "palm oil"), not a fragment ("fish").

    Invariants:
        - Pure and deterministic (it is cached; never depend on input or global state).
        - Patterns are compiled with re.IGNORECASE.
    """
    return {
        Restriction.NO_ADDED_SUGAR: re.compile(r"\b(high fructose corn syrup|glucose-fructose syrup|glucose syrup|cane sugar|brown sugar|maltodextrin|dextrose|sugar)\b", re.IGNORECASE),
        Restriction.NO_REFINED_OILS: re.compile(
            r"\b(hydrogenated\s+\w+\s+oil|sunflower oil|palm oil|soybean oil|canola oil|rapeseed oil|corn oil|cottonseed oil|vegetable oil)\b",
            re.IGNORECASE,
        ),
        Restriction.NO_DAIRY: re.compile(
            r"\b(milk|cream|butter|cheese|whey|casein|lactose|yogurt|yoghurt|ghee)\b",
            re.IGNORECASE,
        ),
        Restriction.NO_FISH_OIL: re.compile(
            r"\b(cod liver oil|fish sauce|fish oil|anchovy|anchovies)\b",
            re.IGNORECASE,
        ),
    }


def is_excluded(ingredients_text: str, match: re.Match[str], restriction: Restriction) -> bool:
    """Return True if a pattern hit is a known false positive and must be ignored.

    Args:
        ingredients_text: The full normalised ingredient list the match came from.
        match: A match produced by `build_patterns()[restriction]` on `ingredients_text`.
        restriction: The restriction the match was found for.

    Returns:
        True to drop the match (e.g. the "milk" in "coconut milk" under NO_DAIRY).
    """
    if restriction == Restriction.NO_DAIRY:
        prefix= ingredients_text[max(0,match.start()-15):match.start()].lower()
        non_dairy_prefixes = ("coconut ", "almond ", "oat ", "soy ", "rice ", "cashew ", "peanut ", "cocoa ", "shea ")
        if prefix.endswith(non_dairy_prefixes):
            return True
    return False


def check_ingredients(request: IngredientCheckRequest) -> IngredientCheckResponse:
    """Run every requested restriction's pattern over the ingredient list."""
    text = " ".join(request.ingredients_text.split())
    patterns = build_patterns()
    violations: list[Violation] = []
    seen: set[tuple[Restriction, str]] = set()
    for restriction in request.restrictions:
        for match in patterns[restriction].finditer(text):
            key = (restriction, match.group(0).lower())
            if key in seen or is_excluded(text, match, restriction):
                continue
            seen.add(key)
            violations.append(Violation(restriction=restriction, ingredient=match.group(0)))
    return IngredientCheckResponse(is_compliant=not violations, violations=violations)
