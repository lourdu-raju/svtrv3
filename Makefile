.PHONY: quality lint format security lock assets

quality: lint security
	uv run --frozen --only-group quality python tools/check_contracts.py

lint:
	uv run --frozen --only-group quality ruff check src tools tests
	uv run --frozen --only-group quality ruff format --check src tools tests

format:
	uv run --frozen --only-group quality ruff check --fix src tools tests
	uv run --frozen --only-group quality ruff format src tools tests

security:
	uv run --frozen --only-group quality bandit -r src -c pyproject.toml

lock:
	uv lock

assets:
	uv run --frozen python tools/make_readme_gif.py
