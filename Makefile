.PHONY: install run debug clean lint

install:
	uv sync --group dev

run:
	uv run python -m src

debug:
	uv run --group dev python -m debugpy --listen 5678 --wait-for-client -m src

clean:
	rm -rf .mypy_cache .pytest_cache .ruff_cache src/__pycache__
	rm -f data/processed/index.json

lint:
	uv run flake8 src --max-line-length=88 --extend-ignore=E203
	uv run mypy src