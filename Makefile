.DEFAULT_GOAL := help
UV ?= uv
RUN := $(UV) run

.PHONY: help setup check lint format typecheck test test-all clean-cache

help: ## Show this help
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup: ## Create .venv and install locked dependencies
	$(UV) sync --locked

check: lint typecheck test ## Everything CI runs

lint: ## Ruff lint + format check
	$(RUN) ruff check .
	$(RUN) ruff format --check .

format: ## Auto-fix lint issues and format
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

typecheck: ## mypy on src/
	$(RUN) mypy

test: ## Fast offline tests
	$(RUN) pytest -m "not network and not slow"

test-all: ## All tests, including network and model-download tests
	$(RUN) pytest

clean-cache: ## Remove tool caches (keeps data/ and checkpoints/)
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
