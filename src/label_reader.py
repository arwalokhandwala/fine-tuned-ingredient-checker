"""Read the ingredient list from a photo of a food label, before Layer 1 runs.

Qwen3-8B reads text only, so this step uses an OpenAI-compatible vision model
(VISION_MODEL, else LABELER_MODEL). The photo leaves the machine.
"""

import base64
import io
import os
from collections.abc import Callable
from typing import TYPE_CHECKING

from PIL import Image

from src.data_pipeline import DEFAULT_LABELER_MODEL
from src.schemas import LabelText

if TYPE_CHECKING:
    from openai import OpenAI

Reader = Callable[[Image.Image], str]

READER_PROMPT = (
    "This is a photo of a food package. Copy the ingredient list exactly as printed, "
    "including text in brackets, E-numbers and percentages. Do not translate, summarise or fix spelling. "
    "If no ingredient list is readable, return an empty string. Never guess an ingredient."
)
MAX_SIDE = 1600  # phone photos are ~4000 px; 1600 keeps small print readable and the upload small


def encode_image(image: Image.Image) -> str:
    """Return the photo as a JPEG data URL, downscaled so its longest side is at most MAX_SIDE."""
    small = image.convert("RGB")
    small.thumbnail((MAX_SIDE, MAX_SIDE))
    buffer = io.BytesIO()
    small.save(buffer, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def read_label(client: "OpenAI", model: str, image: Image.Image) -> str:
    """Return the ingredient text in the photo, or "" if none is readable. Raises ValueError on no structured answer."""
    completion = client.chat.completions.parse(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": READER_PROMPT},
                    {"type": "image_url", "image_url": {"url": encode_image(image)}},
                ],
            }
        ],
        response_format=LabelText,
    )
    parsed = completion.choices[0].message.parsed
    if parsed is None:
        raise ValueError("vision model returned no structured answer")
    return LabelText.model_validate(parsed.model_dump()).ingredients_text


def load_reader() -> Reader | None:
    """The photo reader, or None when OPENAI_API_KEY is not set (the app then hides photo input)."""
    if not os.environ.get("OPENAI_API_KEY"):
        return None
    from openai import OpenAI

    client = OpenAI(max_retries=8)
    model = os.environ.get("VISION_MODEL") or os.environ.get("LABELER_MODEL", DEFAULT_LABELER_MODEL)
    return lambda image: read_label(client, model, image)
