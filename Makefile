.PHONY: help build cli gui test test-rust test-python lint fmt doctor models qualify release-check clean

CARGO ?= cargo
PY ?= python
PYTEST_ARGS ?=

help:
	@$(PY) -c "print('LECTURETRON targets: build, cli, gui, test, test-rust, test-python, lint, fmt, doctor, models, qualify, release-check, clean')"

build:
	$(CARGO) build --workspace

cli:
	$(CARGO) run -p lecturetron-cli -- $(ARGS)

gui:
	$(CARGO) run -p lecturetron-gui

test: test-rust

test-rust:
	$(CARGO) test --workspace --all-targets

test-python:
	$(PY) -m pytest --basetemp=tmp/pytest-make $(PYTEST_ARGS)

lint:
	$(CARGO) clippy --workspace --all-targets -- -D warnings

fmt:
	$(CARGO) fmt --all -- --check

doctor:
	$(CARGO) run -p lecturetron-cli -- doctor --json

models:
	$(CARGO) run -p lecturetron-cli -- models --json

qualify:
	powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/qualify_rust.ps1 $(ARGS)

release-check:
	powershell -NoLogo -NoProfile -ExecutionPolicy Bypass -File scripts/check_rust_release.ps1 $(ARGS)

clean:
	$(CARGO) clean
