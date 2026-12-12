def ranking_run_name(day: int, model: str, variant: str) -> str:
    """Format the validation day, model and variant as an MLflow run name."""
    return f"День {day} · {model} · {variant}"
