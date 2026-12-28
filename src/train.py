"""Layer 2 training: Unsloth QLoRA fine-tune of Qwen/Qwen3-8B on data/train.jsonl.

    python -m src.train  # CUDA GPU required (sized for a 16 GB T4); pip install -e ".[train]"

GPU libraries are imported inside functions so this module (and its prompt helpers, which
evaluate.py reuses) can be imported and tested on a CPU-only machine.
"""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, TypedDict

from src.data_pipeline import TEACHER_PROMPT, read_jsonl
from src.schemas import IngredientCheckRequest, IngredientCheckResponse, LabeledExample

BASE_MODEL = "Qwen/Qwen3-8B"
MAX_SEQ_LENGTH = 1024  # longest OFF ingredient list + schema prompt + label fits well under this
SEED = 3407

SYSTEM_PROMPT = (
    TEACHER_PROMPT
    + "\nReply with only a JSON object matching this schema, no prose and no code fences:\n"
    + json.dumps(IngredientCheckResponse.model_json_schema(), separators=(",", ":"))
)


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatTokenizer(Protocol):
    def apply_chat_template(self, conversation: Sequence[Message], **kwargs: Any) -> Any: ...  # HF returns str | ids


class LoraHyperparams(TypedDict):
    r: int
    lora_alpha: int
    target_modules: list[str]


def build_messages(request: IngredientCheckRequest, label: IngredientCheckResponse | None = None) -> list[Message]:
    """System + user turn for a request; add the assistant turn when a label is given (training)."""
    messages: list[Message] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": request.model_dump_json(include={"ingredients_text", "restrictions"})},
    ]
    if label is not None:
        messages.append({"role": "assistant", "content": label.model_dump_json()})
    return messages


def format_chat(tokenizer: ChatTokenizer, messages: Sequence[Message], *, add_generation_prompt: bool) -> str:
    """Render messages into the exact Qwen3 prompt string used for BOTH training and inference.

    Args:
        tokenizer: The Qwen3 tokenizer (anything with `apply_chat_template`).
        messages: From `build_messages`.
        add_generation_prompt: False for training (assistant turn is in `messages`);
            True for inference (prompt ends where the model should start writing).

    Returns:
        The rendered prompt as a string (not token ids).

    Invariants:
        - Thinking mode is OFF: no reasoning tokens are ever trained on or generated.
        - Training text == inference prompt + assistant completion (+ end-of-turn token).
          If these diverge, the fine-tune learns a format it never sees at serve time.
    """
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
    )
    assert isinstance(rendered, str)
    return rendered


def lora_hyperparams() -> LoraHyperparams:
    """The LoRA adapter shape passed to FastLanguageModel.get_peft_model.

    Returns:
        r: adapter rank. lora_alpha: scaling numerator (effective scale = lora_alpha / r).
        target_modules: Qwen3 linear layer names to wrap with adapters.
    """
    return {
        "r": 16,
        "lora_alpha": 16,
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    }



def to_text_rows(tokenizer: ChatTokenizer, examples: Sequence[LabeledExample]) -> list[dict[str, str]]:
    return [
        {"text": format_chat(tokenizer, build_messages(e.request, e.label), add_generation_prompt=False)}
        for e in examples
    ]


def train(train_path: Path, output_dir: Path) -> None:
    """Load 4-bit base, attach LoRA, run 1 epoch of SFT on completions only, save the adapter."""
    # Unsloth must be imported before trl/transformers so its patches apply.
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import train_on_responses_only

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL, max_seq_length=MAX_SEQ_LENGTH, load_in_4bit=True, dtype=None
    )
    model = FastLanguageModel.get_peft_model(
        model,
        **lora_hyperparams(),
        lora_dropout=0,  # Unsloth's fast path requires 0
        bias="none",
        use_gradient_checkpointing="unsloth",  # cuts activation memory, which T4 needs
        random_state=SEED,
    )
    dataset = Dataset.from_list(to_text_rows(tokenizer, read_jsonl(train_path)))
    bf16 = is_bfloat16_supported()  # False on T4, so fp16 is used
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=SFTConfig(
            dataset_text_field="text",  # max length comes from the Unsloth model; trl renamed that kwarg across versions
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,  # effective batch 8, so ~38 steps for 300 rows
            num_train_epochs=1,
            learning_rate=2e-4,
            warmup_steps=5,
            lr_scheduler_type="linear",
            weight_decay=0.01,
            optim="adamw_8bit",
            fp16=not bf16,
            bf16=bf16,
            logging_steps=5,
            seed=SEED,
            output_dir=str(output_dir / "checkpoints"),
            report_to="none",
        ),
    )
    # Loss only on the assistant JSON, not on the long system prompt.
    trainer = train_on_responses_only(
        trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n"
    )
    trainer.train()
    model.save_pretrained(str(output_dir / "lora_adapter"))
    tokenizer.save_pretrained(str(output_dir / "lora_adapter"))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args(argv)
    train(args.train_path, args.output_dir)


if __name__ == "__main__":
    main()
