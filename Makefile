PYTHON ?= python

.PHONY: install test audit benchmark run

install:
	$(PYTHON) -m pip install --no-cache-dir setuptools==84.2.1 wheel==0.48.0
	$(PYTHON) -m pip install --no-cache-dir --no-build-isolation -e ".[dev]"

test:
	$(PYTHON) -m pytest -v

audit:
	$(PYTHON) -m src.cli audit

benchmark:
	$(PYTHON) -m src.cli benchmark

run:
	$(PYTHON) -m pytest -v
	$(PYTHON) -m src.cli
