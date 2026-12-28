import time
from pathlib import Path

import pytest

from src import data_pipeline
from src.data_pipeline import MOCK_EXAMPLES, assign_restrictions, main, pick_text, split, to_request
from src.schemas import LabeledExample


def test_pick_text_prefers_english_and_strips_allergen_markup() -> None:
    field = [
        {"lang": "fr", "text": "lait"},
        {"lang": "en", "text": '<span class="allergen">MILK</span>,  sugar'},
    ]
    assert pick_text(field) == "MILK, sugar"


def test_pick_text_returns_none_without_english() -> None:
    assert pick_text([{"lang": "fr", "text": "lait"}]) is None
    assert pick_text(None) is None


def test_assign_restrictions_is_deterministic() -> None:
    first = assign_restrictions("0000101209159")
    assert first == assign_restrictions("0000101209159")
    assert 1 <= len(first) <= 3


def test_to_request_skips_rows_without_english_ingredients() -> None:
    assert to_request({"code": "1", "ingredients_text": [{"lang": "fr", "text": "lait"}]}) is None
    req = to_request({"code": "1", "ingredients_text": [{"lang": "en", "text": "milk"}]})
    assert req is not None and req.ingredients_text == "milk"


def test_split_is_disjoint_and_complete() -> None:
    train, test = split(MOCK_EXAMPLES, n_test=2, seed=0)
    assert len(train) == 8 and len(test) == 2
    assert {e.model_dump_json() for e in train + test} == {e.model_dump_json() for e in MOCK_EXAMPLES}


def test_dry_run_writes_valid_jsonl(tmp_path: Path) -> None:
    main(["--dry-run", "--out-dir", str(tmp_path)])
    for name, expected in (("train.jsonl", 8), ("test.jsonl", 2)):
        lines = (tmp_path / name).read_text(encoding="utf-8").splitlines()
        assert len(lines) == expected
        for line in lines:
            LabeledExample.model_validate_json(line)


def test_label_requests_throttles_to_rpm(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(time, "sleep", fake_sleep)
    monkeypatch.setattr(data_pipeline, "label", lambda client, model, request: MOCK_EXAMPLES[1].label)

    requests = iter([e.request for e in MOCK_EXAMPLES[:3]])
    examples = data_pipeline.label_requests(requests, client=None, model="m", n=3, rpm=15)  # type: ignore[arg-type]

    assert len(examples) == 3
    assert sleeps == [0.0, 4.0, 4.0]  # first call immediate, then 60/15 s apart
