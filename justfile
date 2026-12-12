set dotenv-load := false

lint:
    uv run ruff check src tests
    uv run mypy src tests

format:
    uv run ruff format src tests

test:
    uv run pytest -v

train config="configs/baselines/pctr.yaml":
    uv run python scripts/run_experiment.py --config {{config}}
