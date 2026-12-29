"""Mobile-friendly Gradio app for the 2-layer checker.

    python -m src.app            # local only: http://127.0.0.1:7860
    python -m src.app --share    # public link for 72 h, for example to open on a phone
"""

import argparse
import html
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image
from pydantic import ValidationError

from src.label_reader import Reader, load_reader
from src.predict import DEFAULT_ADAPTER, Layer2, Prediction, Source, load_layer2, predict
from src.schemas import IngredientCheckRequest, Restriction

if TYPE_CHECKING:
    import gradio as gr

PRESETS: dict[str, str] = {
    "Toddler Crackers (Hidden Sugar)": (
        "Wheat flour, apple juice concentrate, rice syrup, oat flour, cinnamon, raising agent (sodium bicarbonate)"
    ),
    "Laksa Paste (Hidden Fish Sauce)": (
        "Lemongrass, galangal, shallots, dried chilli, candlenut, belacan, nam pla, tamarind, salt"
    ),
    "Organic Coconut Milk (Safe Edge Case)": "Organic coconut milk (organic coconut extract 60%, water), guar gum",
}

LAYER_NAMES: dict[Source, str] = {
    "layer_1_regex": "Layer 1 Regex",
    "layer_2_finetuned": "Layer 2 Fine-Tuned Qwen3-8B",
    "layer_2_teacher": "Layer 2 Teacher Model (no GPU)",
    "fail_closed": "Fail closed (Layer 2 gave no valid answer)",
}

RESTRICTION_LABELS: dict[Restriction, str] = {
    Restriction.NO_ADDED_SUGAR: "No added sugar",
    Restriction.NO_REFINED_OILS: "No refined oils",
    Restriction.NO_DAIRY: "No dairy",
    Restriction.NO_FISH_OIL: "No fish",
}

CSS = """
.ingredients textarea { font-size: 18px !important; }
.verdict { padding: 20px; border-radius: 12px; text-align: center; font-size: 28px; font-weight: 800; color: #fff; }
.verdict.safe { background: #15803d; }
.verdict.unsafe { background: #b91c1c; }
.verdict.neutral { background: #475569; font-size: 20px; }
"""


def _banner(kind: str, text: str) -> str:
    return f'<div class="verdict {kind}" role="status">{html.escape(text)}</div>'


def render(prediction: Prediction) -> tuple[str, str]:
    """Return (verdict banner HTML, details Markdown) for one prediction."""
    response = prediction.response
    if response.is_compliant:
        banner = _banner("safe", "✅ SAFE TO EAT")
        found = "No violations found."
    else:
        banner = _banner("unsafe", "⛔ DO NOT EAT")
        found = "\n".join(
            f"- **{RESTRICTION_LABELS[v.restriction]}:** {html.escape(v.ingredient)}" for v in response.violations
        )
    details = f"{found}\n\n**Checked by:** {LAYER_NAMES[prediction.source]}  \n**Time:** {prediction.latency_ms:.1f} ms"
    return banner, details


def check(ingredients: str, restrictions: list[str], layer2: Layer2) -> tuple[str, str]:
    if not ingredients.strip():
        return _banner("neutral", "Paste an ingredient list first."), ""
    if not restrictions:
        return _banner("neutral", "Select at least one restriction."), ""
    try:
        request = IngredientCheckRequest(
            ingredients_text=ingredients, restrictions=[Restriction(r) for r in restrictions]
        )
    except ValidationError as exc:
        return _banner("neutral", "The input is not valid."), html.escape(str(exc))
    return render(predict(request, layer2))


def read_photo(
    image: Image.Image | None, restrictions: list[str], reader: Reader, layer2: Layer2
) -> tuple[str, str, str]:
    """Read the label photo into the text box, then check it. Returns (ingredients text, banner, details).

    The text box shows what was read, so the user can compare it with the label before trusting a SAFE verdict.
    """
    if image is None:
        return "", _banner("neutral", "Take a photo of the ingredient list."), ""
    try:
        text = reader(image)
    except Exception:
        logging.getLogger(__name__).exception("label reader failed")
        return "", _banner("neutral", "Could not read the photo. Try again or type the ingredients."), ""
    if not text.strip():
        return "", _banner("neutral", "No ingredient list found. Retake the photo closer, in good light."), ""
    return (text, *check(text, restrictions, layer2))


def build_ui(layer2: Layer2, reader: Reader | None = None) -> "gr.Blocks":
    import gradio as gr

    demo = gr.Blocks(title="Ingredient Checker")
    with demo:
        intro = "Take a photo of the ingredient list, or paste it." if reader else "Paste the ingredient list."
        gr.Markdown(f"# Ingredient Checker\n{intro} Pick your restrictions. Tap **Check**.")
        # "upload" on a phone offers the camera; the live webcam source is awkward on mobile.
        photo = gr.Image(label="Photo of the ingredient list", type="pil", sources=["upload"], visible=reader is not None)
        ingredients = gr.Textbox(
            label="Ingredient list", lines=5, placeholder="Paste the ingredients here", elem_classes="ingredients"
        )
        with gr.Row():
            for name, text in PRESETS.items():
                gr.Button(name, size="sm").click(lambda t=text: t, outputs=ingredients)
        restrictions = gr.CheckboxGroup(
            choices=[(label, r.value) for r, label in RESTRICTION_LABELS.items()],
            value=[r.value for r in RESTRICTION_LABELS],
            label="Restrictions",
        )
        check_button = gr.Button("Check", variant="primary", size="lg")
        verdict = gr.HTML()
        details = gr.Markdown()
        check_button.click(
            lambda text, chosen: check(text, chosen, layer2), inputs=[ingredients, restrictions], outputs=[verdict, details]
        )
        if reader is not None:
            photo.upload(
                lambda image, chosen: read_photo(image, chosen, reader, layer2),
                inputs=[photo, restrictions],
                outputs=[ingredients, verdict, details],
            )
    return demo


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--share", action="store_true", help="create a public gradio.live link (anyone with it can use your Layer 2)")
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    build_ui(load_layer2(args.adapter), load_reader()).launch(share=args.share, css=CSS)


if __name__ == "__main__":
    main()
