"""CPU-only tests for evaluate.py (the regex system only; Qwen predictors need a GPU)."""

import pytest

from src.data_pipeline import MOCK_EXAMPLES
from src.evaluate import Report, format_table, parse_output, regex_predictor, run, safety_recall
from src.schemas import IngredientCheckResponse, Restriction, Violation


FLAGGED = IngredientCheckResponse(
    is_compliant=False, violations=[Violation(restriction=Restriction.NO_FISH_OIL, ingredient="fish sauce")]
)
CLEAN = IngredientCheckResponse(is_compliant=True, violations=[])


@pytest.mark.parametrize("raw", ['```json\n{"is_compliant": true, "violations": []}\n```', "Sure! Here you go", ""])
def test_parse_output_rejects_non_json(raw: str) -> None:
    assert parse_output(raw) is None


def test_parse_output_accepts_valid_json() -> None:
    assert parse_output(' {"is_compliant": true, "violations": []}\n') == CLEAN


def test_run_regex_system_on_mock_rows() -> None:
    outcomes = run(regex_predictor, MOCK_EXAMPLES)
    assert len(outcomes) == len(MOCK_EXAMPLES)
    assert all(o.parsed is not None and o.latency_ms >= 0 for o in outcomes)


def test_format_table() -> None:
    table = format_table([Report("Layer 1 Regex", 100.0, 87.5, 0.04)])
    assert table.splitlines()[2] == "| Layer 1 Regex | 100.0 | 87.5 | 0.0 |"


def test_safety_recall_all_caught() -> None:
    assert safety_recall([FLAGGED, CLEAN], [FLAGGED, CLEAN]) == 100.0


def test_safety_recall_missed_violation() -> None:
    assert safety_recall([FLAGGED, FLAGGED], [FLAGGED, CLEAN]) == 50.0


def test_safety_recall_invalid_output_fails_closed() -> None:
    assert safety_recall([FLAGGED], [None]) == 0.0


def test_safety_recall_false_alarms_do_not_count() -> None:
    assert safety_recall([FLAGGED, CLEAN], [FLAGGED, FLAGGED]) == 100.0


def test_safety_recall_length_mismatch_raises() -> None:
    with pytest.raises(ValueError):
        safety_recall([FLAGGED], [])
