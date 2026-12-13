import polars as pl


def aligned_candidate_scores(
    name: str, predictions: pl.DataFrame, reference: pl.DataFrame | None = None
) -> pl.DataFrame:
    """Return finite candidate scores in key order and check alignment when given a reference."""
    keys = ["search_id", "item_id"]
    frame = predictions.select(*keys, "target", "score").sort(keys)
    if frame.is_empty() or frame.select(keys).n_unique() != frame.height:
        raise ValueError(f"{name}: candidate keys must be nonempty and unique")
    if (
        frame.null_count().row(0) != (0, 0, 0, 0)
        or not frame["score"].is_finite().all()
        or not frame["target"].is_finite().all()
    ):
        raise ValueError(f"{name}: missing or non-finite values")
    if reference is not None and not frame.select(*keys, "target").equals(reference):
        raise ValueError(f"{name}: candidates or labels differ")
    return frame


def fractional_rank() -> pl.Expr:
    """Return ascending fractional ranks within each search, averaging ties."""
    rank = pl.col("score").rank(method="average").over("search_id")
    return (rank - 1) / (pl.len().over("search_id") - 1).clip(lower_bound=1)
