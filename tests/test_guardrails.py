"""Guardrail tests: schema contracts and Layer 1 regex rules."""

import pytest
from pydantic import ValidationError

from src.regex_guard import check_ingredients
from src.schemas import IngredientCheckRequest, IngredientCheckResponse, Restriction, Violation


def _check(ingredients: str, *restrictions: Restriction) -> IngredientCheckResponse:
    return check_ingredients(IngredientCheckRequest(ingredients_text=ingredients, restrictions=list(restrictions)))


def _flagged(resp: IngredientCheckResponse) -> set[Restriction]:
    return {v.restriction for v in resp.violations}


# --- Contracts: malformed input is rejected at the boundary -------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        '{"ingredients_text": "sugar", "restrictions": ["no_added_sugar"]',  # truncated JSON
        "not json at all",
        '{"restrictions": ["no_dairy"]}',  # missing ingredients_text
        '{"ingredients_text": "   ", "restrictions": ["no_dairy"]}',  # blank after strip
        '{"ingredients_text": "milk", "restrictions": []}',  # no restrictions
        '{"ingredients_text": "milk", "restrictions": ["no_gluten"]}',  # unknown restriction
        '{"ingredients_text": "milk", "restrictions": ["no_dairy"], "extra": 1}',  # extra field
        '{"ingredients_text": 42, "restrictions": ["no_dairy"]}',  # wrong type, strict mode
    ],
)
def test_malformed_request_json_is_rejected(raw: str) -> None:
    with pytest.raises(ValidationError):
        IngredientCheckRequest.model_validate_json(raw)


def test_valid_request_json_parses() -> None:
    req = IngredientCheckRequest.model_validate_json('{"ingredients_text": " milk ", "restrictions": ["no_dairy"]}')
    assert req.ingredients_text == "milk"
    assert req.restrictions == [Restriction.NO_DAIRY]


@pytest.mark.parametrize(
    "raw",
    [
        '{"is_compliant": true, "violations": [{"restriction": "no_dairy", "ingredient": "milk"}]}',
        '{"is_compliant": false, "violations": []}',
        '{"is_compliant": "yes", "violations": []}',
        '{"is_compliant": false, "violations": [{"restriction": "no_dairy", "ingredient": ""}]}',
    ],
)
def test_malformed_or_inconsistent_response_json_is_rejected(raw: str) -> None:
    """Layer 2 output that is malformed or self-contradictory must never pass downstream."""
    with pytest.raises(ValidationError):
        IngredientCheckResponse.model_validate_json(raw)


def test_violation_is_immutable() -> None:
    v = Violation(restriction=Restriction.NO_DAIRY, ingredient="milk")
    with pytest.raises(ValidationError):
        v.ingredient = "butter"  # type: ignore[misc]


# --- Layer 1: obvious cases -------------------------------------------------------------------


@pytest.mark.parametrize(
    "ingredients",
    [
        "Water, sugar, citric acid",
        "Oats, glucose-fructose syrup, salt",
        "Wheat flour, dextrose, yeast",
        "Corn flakes, high fructose corn syrup",
        "Yogurt, cane sugar, strawberries",
    ],
)
def test_obvious_added_sugar_is_flagged(ingredients: str) -> None:
    resp = _check(ingredients, Restriction.NO_ADDED_SUGAR)
    assert not resp.is_compliant
    assert _flagged(resp) == {Restriction.NO_ADDED_SUGAR}


@pytest.mark.parametrize(
    "ingredients",
    [
        "Potatoes, sunflower oil, salt",
        "Flour, palm oil, emulsifier",
        "Corn, refined soybean oil",
        "Wheat, hydrogenated vegetable oil",
        "Chickpeas, canola oil, tahini",
    ],
)
def test_obvious_refined_oil_is_flagged(ingredients: str) -> None:
    resp = _check(ingredients, Restriction.NO_REFINED_OILS)
    assert not resp.is_compliant
    assert _flagged(resp) == {Restriction.NO_REFINED_OILS}


def test_clean_ingredients_are_compliant() -> None:
    resp = _check("Brown rice, water, sea salt", *Restriction)
    assert resp.is_compliant
    assert resp.violations == []


# --- Layer 1: edge cases ----------------------------------------------------------------------


def test_coconut_milk_is_not_a_dairy_violation() -> None:
    resp = _check("Coconut milk (coconut extract, water), guar gum", Restriction.NO_DAIRY)
    assert resp.is_compliant, resp.violations


def test_coconut_milk_exclusion_does_not_hide_real_dairy() -> None:
    resp = _check("Coconut milk, skimmed milk powder, sugar", Restriction.NO_DAIRY)
    assert not resp.is_compliant
    assert _flagged(resp) == {Restriction.NO_DAIRY}


LAKSA = "Rice noodles, coconut milk, laksa paste (lemongrass, chilli, shrimp paste, fish sauce), tofu puffs"


def test_laksa_fish_sauce_violates_no_fish_oil() -> None:
    resp = _check(LAKSA, Restriction.NO_FISH_OIL)
    assert not resp.is_compliant
    assert any("fish sauce" in v.ingredient.lower() for v in resp.violations)


def test_laksa_flags_fish_but_not_coconut_milk() -> None:
    resp = _check(LAKSA, Restriction.NO_DAIRY, Restriction.NO_FISH_OIL)
    assert _flagged(resp) == {Restriction.NO_FISH_OIL}
