PY ?= python
export PYTHONPATH := src

.PHONY: data pipeline evaluate dashboard sample test lint
data pipeline evaluate dashboard sample test:
	$(PY) -m segmentpulse $@
lint:
	$(PY) -m ruff check .
