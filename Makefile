# Override on Colab (no venv): make train PY=python
PY ?= .venv/bin/python

.PHONY: install test data data-dry train eval app

install:
	uv venv --python 3.13 .venv
	uv pip install --python $(PY) -e ".[dev]"

test:
	$(PY) -m pytest
	$(PY) -m mypy src tests

# Needs OPENAI_API_KEY (+ OPENAI_BASE_URL / LABELER_MODEL / LABELER_RPM for non-OpenAI endpoints).
data:
	$(PY) -m src.data_pipeline

data-dry:
	$(PY) -m src.data_pipeline --dry-run

# GPU box only: uv pip install --python $(PY) -e ".[train]" first.
train:
	$(PY) -m src.train

eval:
	$(PY) -m src.evaluate

# Add ARGS="--share" for a public link, or ARGS="--adapter <dir>" for another adapter.
app:
	$(PY) -m src.app $(ARGS)
