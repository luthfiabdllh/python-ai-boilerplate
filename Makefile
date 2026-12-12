.DEFAULT_GOAL := help
.PHONY: help install dev check lint format typecheck arch test test-int cov openapi docker db-up db-migrate db-revision db-check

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

test: ## Unit + API tests (no database)
	uv run pytest

TEST_DB ?= postgresql://app:app@localhost:5433/app_test
test-int: ## Integration tests on PostgreSQL + pgvector (starts compose postgres-test)
	docker compose --profile test up -d --wait postgres-test
	DATABASE_URL_TEST=$(TEST_DB) uv run pytest -m integration

cov: ## Tests with coverage report
	uv run pytest --cov --cov-report=term --cov-report=xml

db-up: ## Start the development PostgreSQL (pgvector) in the background
	docker compose up -d --wait postgres

db-migrate: ## Apply migrations (DATABASE_URL)
	uv run alembic upgrade head

db-revision: ## New migration from ORM changes: make db-revision m="add x"
	uv run alembic revision --autogenerate -m "$(m)"

db-check: ## Fail when the ORM and the migrations disagree
	uv run alembic check

openapi: ## Regenerate openapi.json (commit it)
	uv run python -m app.openapi openapi.json

docker: ## Build the production image
	docker build -t python-ai-boilerplate:local .
