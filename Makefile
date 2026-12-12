.DEFAULT_GOAL := help
.PHONY: help install dev check lint format typecheck arch test cov openapi docker

help: ## List targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install: ## Create .venv with runtime + dev dependencies (uv)
	uv sync --locked

dev: ## Run the API with hot reload on http://localhost:8000
	uv run python -m app --reload

check: lint typecheck arch test ## Definition of done: everything CI runs (except Docker)

lint: ## Ruff lint + format check
	uv run ruff check .
	uv run ruff format --check .

format: ## Fix lint issues and format
	uv run ruff check --fix .
	uv run ruff format .

typecheck: ## mypy (strict)
	uv run mypy

arch: ## Architecture rules (import-linter)
	uv run lint-imports

test: ## Unit + API tests
	uv run pytest

cov: ## Tests with coverage report
	uv run pytest --cov --cov-report=term --cov-report=xml

openapi: ## Regenerate openapi.json (commit it)
	uv run python -m app.openapi openapi.json

docker: ## Build the production image
	docker build -t python-ai-boilerplate:local .
