# One entry point for the local setup. Every step is idempotent: re-running
# `make bootstrap` on a ready machine changes nothing and finishes in seconds.
# Needs: Docker (running) and uv. Run from the repo root.
# Single steps do only their own work (some start the DB first); bootstrap gives the order.

.DEFAULT_GOAL := help
.PHONY: help bootstrap sync db migrate seed embed test lint format api

help: ## List the targets
	@grep -E '^[a-z-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

bootstrap: sync db migrate seed embed ## Empty machine -> database ready to query
	@echo "Bootstrap done."

sync: ## Install Python and dependencies into .venv (uv.lock)
	uv sync

db: ## Start Postgres + pgvector and wait until it is healthy
	docker compose up -d --wait

migrate: db ## Apply database migrations
	uv run alembic upgrade head

seed: ## Load books, authors, categories and emotions from the processed CSV
	uv run python -m backend.pipeline.seed

embed: ## Embed books that have no vector yet (first run downloads the model)
	uv run python -m backend.pipeline.embed

test: db ## Run the test suite (needs the database)
	uv run pytest

lint: ## Lint and check formatting (what CI runs)
	uv run ruff check . && uv run ruff format --check .

format: ## Auto-fix lint and format
	uv run ruff check --fix . && uv run ruff format .

api: db ## Run the FastAPI dev server
	uv run uvicorn backend.main:app --reload --no-access-log --log-level warning
