"""Pydantic v2 contracts for the pipeline: every layer's input and output passes through these."""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Restriction(StrEnum):
    NO_DAIRY = "no_dairy"
    NO_FISH_OIL = "no_fish_oil"  # any fish-derived ingredient, not only literal "fish oil"
    NO_ADDED_SUGAR = "no_added_sugar"
    NO_REFINED_OILS = "no_refined_oils"


class _Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, str_strip_whitespace=True)


class IngredientCheckRequest(_Strict):
    ingredients_text: str = Field(min_length=1)
    restrictions: list[Restriction] = Field(min_length=1)
    product_name: str | None = None


class Violation(_Strict):
    restriction: Restriction
    ingredient: str = Field(min_length=1, description="The offending ingredient as written on the label.")


class IngredientCheckResponse(_Strict):
    is_compliant: bool
    violations: list[Violation]

    @model_validator(mode="after")
    def _compliance_matches_violations(self) -> Self:
        if self.is_compliant == bool(self.violations):
            raise ValueError("is_compliant must be True exactly when violations is empty")
        return self


class LabeledExample(_Strict):
    """One JSONL row in data/train.jsonl and data/test.jsonl."""

    request: IngredientCheckRequest
    label: IngredientCheckResponse


class LabelText(_Strict):
    """What the vision model reads from a label photo. Empty text means no ingredient list was readable."""

    ingredients_text: str
