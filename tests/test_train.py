"""CPU-only tests for train.py. Nothing here imports unsloth or touches a GPU."""

from collections.abc import Sequence
from typing import Any

import pytest

from src.data_pipeline import MOCK_EXAMPLES
from src.schemas import IngredientCheckResponse
from src.train import Message, build_messages, format_chat, lora_hyperparams

QWEN3_LINEAR_LAYERS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


class FakeTokenizer:
    """Records apply_chat_template calls so we can assert on the kwargs."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def apply_chat_template(self, conversation: Sequence[Message], **kwargs: Any) -> str:
        self.calls.append(kwargs)
        return "|".join(m["content"] for m in conversation)


def test_build_messages_inference_has_no_assistant_turn() -> None:
    msgs = build_messages(MOCK_EXAMPLES[0].request)
    assert [m["role"] for m in msgs] == ["system", "user"]


def test_build_messages_training_assistant_turn_is_valid_label() -> None:
    example = MOCK_EXAMPLES[0]
    msgs = build_messages(example.request, example.label)
    assert msgs[-1]["role"] == "assistant"
    assert IngredientCheckResponse.model_validate_json(msgs[-1]["content"]) == example.label


@pytest.mark.parametrize("add_generation_prompt", [True, False])
def test_format_chat_disables_thinking(add_generation_prompt: bool) -> None:
    tok = FakeTokenizer()
    out = format_chat(tok, build_messages(MOCK_EXAMPLES[0].request), add_generation_prompt=add_generation_prompt)
    assert isinstance(out, str)
    assert tok.calls == [{"tokenize": False, "add_generation_prompt": add_generation_prompt, "enable_thinking": False}]


def test_lora_hyperparams_are_sane() -> None:
    hp = lora_hyperparams()
    assert hp["r"] > 0 and hp["lora_alpha"] > 0
    assert hp["target_modules"] and set(hp["target_modules"]) <= QWEN3_LINEAR_LAYERS
