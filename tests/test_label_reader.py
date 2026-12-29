"""Photo input tests. The vision model is a fake, so no API key is needed."""

import base64
import io
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from src.app import read_photo
from src.label_reader import MAX_SIDE, encode_image, load_reader, read_label
from src.schemas import IngredientCheckRequest, IngredientCheckResponse, LabelText, Restriction
from src.predict import Layer2

ALL = [r.value for r in Restriction]
PHOTO = Image.new("RGB", (4000, 3000), "white")
SAFE = IngredientCheckResponse(is_compliant=True, violations=[])


class FakeLayer2:
    def __init__(self) -> None:
        self.calls: list[IngredientCheckRequest] = []
        self.layer = Layer2("layer_2_finetuned", self._run)

    def _run(self, request: IngredientCheckRequest) -> IngredientCheckResponse:
        self.calls.append(request)
        return SAFE


class FakeVisionClient:
    """Stands in for OpenAI(): records the request and returns a fixed parsed answer."""

    def __init__(self, parsed: LabelText | None) -> None:
        self.kwargs: dict[str, Any] = {}  # Any: mirrors the SDK's loosely typed keyword arguments
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self._parse))
        self._parsed = parsed

    def _parse(self, **kwargs: Any) -> SimpleNamespace:  # Any: same as above
        self.kwargs = kwargs
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=self._parsed))])


def test_encode_image_downscales_to_jpeg_data_url() -> None:
    url = encode_image(PHOTO)
    assert url.startswith("data:image/jpeg;base64,")
    decoded = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert max(decoded.size) == MAX_SIDE
    assert PHOTO.size == (4000, 3000)  # the caller's image is not changed


def test_read_label_sends_image_and_returns_text() -> None:
    client = FakeVisionClient(LabelText(ingredients_text="Water, sugar"))
    assert read_label(client, "vision-model", PHOTO) == "Water, sugar"  # type: ignore[arg-type]
    content = client.kwargs["messages"][0]["content"]
    assert content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert client.kwargs["response_format"] is LabelText


def test_read_label_raises_without_structured_answer() -> None:
    with pytest.raises(ValueError):
        read_label(FakeVisionClient(None), "vision-model", PHOTO)  # type: ignore[arg-type]


def test_load_reader_is_none_without_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert load_reader() is None


def test_photo_fills_text_box_and_checks_it() -> None:
    fake = FakeLayer2()
    text, banner, details = read_photo(PHOTO, ALL, lambda _: "Water, sugar, salt", fake.layer)
    assert text == "Water, sugar, salt"
    assert "DO NOT EAT" in banner
    assert "Layer 1 Regex" in details
    assert fake.calls == []  # sugar is caught by Layer 1, so Layer 2 is not called


@pytest.mark.parametrize("reader_text", ["", "   "])
def test_unreadable_photo_gives_no_verdict(reader_text: str) -> None:
    text, banner, _ = read_photo(PHOTO, ALL, lambda _: reader_text, FakeLayer2().layer)
    assert text == ""
    assert "SAFE" not in banner and "No ingredient list found" in banner


def test_reader_error_gives_no_verdict() -> None:
    def broken(_: Image.Image) -> str:
        raise RuntimeError("API down")

    text, banner, _ = read_photo(PHOTO, ALL, broken, FakeLayer2().layer)
    assert text == "" and "SAFE" not in banner and "Could not read the photo" in banner
