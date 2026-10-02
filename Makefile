.PHONY: help install dev test lint fmt typecheck clean doctor bench run watch docs

PY ?= python
PYTEST_ARGS ?=

help:
	@$(PY) -c "print('LECTURETRON dev targets: install, dev, test, lint, fmt, typecheck, doctor, bench, run, watch, clean')"

install:
	$(PY) -m pip install -e ".[audio]"

dev:
	$(PY) -m pip install -e ".[all,dev]"

test:
	$(PY) -m pytest $(PYTEST_ARGS)

test-fast:
	$(PY) -m pytest -m "not gpu and not slow and not network" $(PYTEST_ARGS)

lint:
	$(PY) -m ruff check src tests
	$(PY) -m ruff format --check src tests

fmt:
	$(PY) -m ruff format src tests
	$(PY) -m ruff check --fix src tests

typecheck:
	$(PY) -m mypy src/lecturetron

doctor:
	$(PY) -m lecturetron doctor --json

run:
	$(PY) -m lecturetron run $(ARGS)

watch:
	$(PY) -m lecturetron watch $(ARGS)

bench:
	$(PY) scripts/bench.py $(ARGS)

clean:
	rm -rf build dist .pytest_cache .mypy_cache .ruff_cache htmlcov .coverage
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
