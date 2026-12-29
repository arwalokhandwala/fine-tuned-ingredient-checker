"""Router tests. Layer 2 is a fake, so no GPU or API key is needed."""

import json

import pytest

from src import predict as predict_module
from src.app import PRESETS, check, render
from src.predict import FAIL_CLOSED_INGREDIENT, Layer2, Prediction, predict
from src.schemas import IngredientCheckRequest, IngredientCheckResponse, Restriction, Violation

SAFE = IngredientCheckResponse(is_compliant=True, violations=[])


class FakeLayer2:
    def __init__(self, result: IngredientCheckResponse | Exception = SAFE) -> None:
        self.result = result
        self.calls: list[IngredientCheckRequest] = []

    def __call__(self, request: IngredientCheckRequest) -> IngredientCheckResponse:
        self.calls.append(request)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result

    @property
    def layer(self) -> Layer2:
        return Layer2("layer_2_finetuned", self)


def _request(text: str, *restrictions: Restriction) -> IngredientCheckRequest:
    return IngredientCheckRequest(ingredients_text=text, restrictions=list(restrictions or Restriction))


def test_layer_1_short_circuits_on_sugar_without_calling_layer_2() -> None:
    fake = FakeLayer2()
    result = predict(_request("Water, sugar, citric acid", Restriction.NO_ADDED_SUGAR), fake.layer)
    assert result.source == "layer_1_regex"
    assert not result.response.is_compliant
    assert fake.calls == []


def test_coconut_milk_routes_to_layer_2() -> None:
    fake = FakeLayer2()
    result = predict(_request("Coconut milk (coconut extract, water), guar gum", Restriction.NO_DAIRY), fake.layer)
    assert result.source == "layer_2_finetuned"
    assert result.response.is_compliant
    assert len(fake.calls) == 1


@pytest.mark.parametrize("error", [ValueError("invalid JSON"), RuntimeError("API down")])
def test_layer_2_failure_fails_closed(error: Exception) -> None:
    request = _request("Rice, water", Restriction.NO_DAIRY, Restriction.NO_FISH_OIL)
    result = predict(request, FakeLayer2(error).layer)
    assert result.source == "fail_closed"
    assert not result.response.is_compliant
    assert {v.restriction for v in result.response.violations} == {Restriction.NO_DAIRY, Restriction.NO_FISH_OIL}
    assert all(v.ingredient == FAIL_CLOSED_INGREDIENT for v in result.response.violations)


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_presets_reach_layer_2(preset: str) -> None:
    """Each preset demonstrates a case that regex cannot decide, so it must reach Layer 2."""
    fake = FakeLayer2()
    assert predict(_request(PRESETS[preset]), fake.layer).source == "layer_2_finetuned"


def test_cli_prints_prediction_json(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(predict_module, "load_layer2", lambda adapter: FakeLayer2().layer)
    predict_module.main(["--ingredients", "Rice, water", "--restrictions", "no_dairy"])
    out = json.loads(capsys.readouterr().out)
    assert out["source"] == "layer_2_finetuned"
    assert out["response"]["is_compliant"] is True


def test_render_shows_verdict_layer_and_latency() -> None:
    result = predict(_request("Water, sugar", Restriction.NO_ADDED_SUGAR), FakeLayer2().layer)
    banner, details = render(result)
    assert "DO NOT EAT" in banner and "unsafe" in banner
    assert "sugar" in details and "Layer 1 Regex" in details and " ms" in details

    banner, _ = render(Prediction(response=SAFE, source="layer_2_finetuned", latency_ms=12.0))
    assert "SAFE TO EAT" in banner


def test_render_escapes_model_text() -> None:
    response = IngredientCheckResponse(
        is_compliant=False, violations=[Violation(restriction=Restriction.NO_DAIRY, ingredient="<script>x</script>")]
    )
    _, details = render(Prediction(response=response, source="layer_2_teacher", latency_ms=1.0))
    assert "<script>" not in details


def test_check_handles_empty_input() -> None:
    fake = FakeLayer2()
    assert "Paste an ingredient list" in check("  ", ["no_dairy"], fake.layer)[0]
    assert "at least one restriction" in check("Rice", [], fake.layer)[0]
    assert fake.calls == []
