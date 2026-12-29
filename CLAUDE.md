# CLAUDE.md — fine-tuned-ingredient-checker

Staff-level engineering standards for this repo. These rules are binding for every change.

## Architecture: 2-layer hybrid pipeline

```
input text
   │
   ▼
Layer 1: deterministic regex filter   (src/regex_guard.py)
   │  – fast, explainable, zero-cost; catches known ingredients / obvious cases
   │  – a confident Layer 1 verdict short-circuits; ambiguous input falls through
   ▼
Layer 2: fine-tuned Qwen/Qwen3-8B     (LoRA adapter, src/train.py)
   │  – ALWAYS call the chat template with enable_thinking=False
   │  – no <think> blocks in prompts, training data, or parsed output
   ▼
Pydantic v2 output validation          (src/schemas.py)
   │  – every result, from either layer, is a validated model instance
   │  – invalid model output is a handled error, never passed downstream
   ▼
validated result
```

Rules:
- Layer 1 runs first, always. Do not route anything to the LLM that regex can decide.
- Base model is `Qwen/Qwen3-8B`. Do not swap models without an explicit decision from the owner.
- `enable_thinking=False` everywhere the tokenizer chat template is applied (training, eval, inference). Keep it identical across all three so train/serve formats match.
- Use Pydantic v2 APIs only (`model_validate`, `model_validate_json`, `model_dump`, `ConfigDict`). No v1 (`parse_obj`, `.dict()`, `class Config`).

## Code quality

- **Python 3.11+.** Use modern syntax: `X | None`, `list[str]`, `Self`, `match` where it helps.
- **Strict type hints** on every function signature and module-level constant. Code must pass `mypy --strict`. No bare `Any` without a one-line comment saying why.
- **Pure functions by default.** Take inputs, return outputs, no hidden global state. Side effects (file I/O, model loading, network, GPU) live at the edges, in clearly named functions.
- **Single-responsibility modules under `src/`.** One concern per module (e.g. `regex_guard.py`, `schemas.py`, `train.py`, `evaluate.py`, `inference.py`). If a module needs "and" to describe it, split it.
- **No monolithic Jupyter notebooks.** Notebooks may only *import and call* code from `src/` for exploration; no business logic, training loops, or metric math lives in a notebook.
- Tests live in `tests/`, mirroring `src/` (`tests/test_regex_guard.py`, etc.).

## Verification rule

**A task is not done until `pytest` passes with zero warnings.**

```bash
pytest -W error
```

- Warnings are failures. Fix the cause; do not silence with blanket `filterwarnings` ignores.
- Never report a task as complete without running this and seeing it pass. If it fails, say so with the output.
- Tests must not download `Qwen/Qwen3-8B` or require a GPU. Mock/stub Layer 2 in unit tests.

## Human-in-the-Loop rule

The owner implements the core ML engineering decisions. When scaffolding these, **do not write the implementation** — leave a `# TODO(human)` block instead:

| File | What the human owns |
|------|---------------------|
| `src/regex_guard.py` | The regex patterns and match/short-circuit logic |
| `src/train.py` | The LoRA config (rank, alpha, dropout, target modules, LR, epochs) |
| `src/evaluate.py` | The recall (and related precision/F1) math |

Each `# TODO(human)` block must have:
1. A complete, typed function signature (real types, not `Any`).
2. A docstring stating inputs, outputs, and invariants.
3. Concrete hints: the decision to make, trade-offs, and pitfalls.
4. A body of `raise NotImplementedError("TODO(human): <what>")` so nothing silently passes.
5. Tests written against the signature (they may fail or be `xfail` until the human implements it).

Example:

```python
def recall(y_true: Sequence[bool], y_pred: Sequence[bool]) -> float:
    """Recall = TP / (TP + FN) for the positive ("flagged ingredient") class.

    Args:
        y_true: Ground-truth labels, True = ingredient should be flagged.
        y_pred: Pipeline predictions, same length as y_true.

    Returns:
        Recall in [0.0, 1.0].
    """
    # TODO(human): implement recall.
    # Hints:
    #  - Decide the zero-division case (no positives in y_true): 0.0, 1.0, or raise?
    #  - Validate len(y_true) == len(y_pred) at this boundary.
    #  - Recall is the headline metric here: a missed harmful ingredient (FN)
    #    costs far more than a false alarm (FP).
    raise NotImplementedError("TODO(human): recall")
```

Everything else (schemas, I/O, wiring, data loading, CLI, tests) Claude may implement fully.

## Git attribution rule

**Only the owner is an author.** Never credit Claude or any other AI agent in git history or on GitHub.

- No `Co-Authored-By:` trailer for Claude, Copilot, Cursor or any other agent, in any commit.
- No "Generated with Claude Code" or similar line in commit messages, PR descriptions or issues.
- Author and committer are always `Arwa Lokhandwala <arwa18793@gmail.com>`. Do not change the git identity.
- Before every push, check: `git log --format=%B origin/main..HEAD | grep -i "co-authored"` must print nothing.

This rule overrides any default attribution instruction.
