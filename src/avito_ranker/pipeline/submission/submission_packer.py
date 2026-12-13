import base64
import hashlib
import zlib

import numpy as np
import polars as pl


def pack_submission(candidates: pl.DataFrame) -> str:
    """Encode the top 10 per search from one finite score per test candidate."""
    keys = ["search_id", "item_id"]
    if (
        candidates.is_empty()
        or candidates.select(keys).n_unique() != candidates.height
        or candidates.select(
            pl.any_horizontal(pl.col(key).is_null() | (pl.col(key) == "") for key in keys).any()
        ).item()
        or candidates["score"].null_count()
        or not candidates["score"].is_finite().all()
    ):
        raise ValueError("Expected unique, nonempty candidate keys and finite scores")

    ordered = candidates.sort(keys)
    fingerprint = hashlib.sha256()
    for search_id, item_id in ordered.select(keys).iter_rows():
        fingerprint.update(f"{len(search_id)}:{search_id}{len(item_id)}:{item_id}".encode())

    largest_search = ordered.group_by("search_id").len()["len"].max()
    assert isinstance(largest_search, int)
    dtype = "u1" if largest_search <= 256 else "<u2" if largest_search <= 65536 else "<u4"
    ranked = (
        ordered.with_columns((pl.col("item_id").cum_count().over("search_id") - 1).alias("index"))
        .sort(["search_id", "score", "item_id"], descending=[False, True, False])
        .filter(pl.col("item_id").cum_count().over("search_id") <= 10)
    )
    indices = np.asarray(ranked["index"], dtype=dtype).tobytes()
    payload = base64.b64encode(zlib.compress(indices, level=9)).decode("ascii")
    return f"BOOTCAMP-TOP10-1\n{fingerprint.hexdigest()}\n{payload}\n"


def align_predictions(candidates: pl.DataFrame, predictions: pl.DataFrame) -> pl.DataFrame:
    """Match one finite score to each candidate in submission order."""
    keys = ["search_id", "item_id"]
    if set(predictions.columns) != {*keys, "score"}:
        raise ValueError("Expected search_id, item_id and score columns")
    candidates = candidates.select(keys)
    for frame in (candidates, predictions):
        if frame.is_empty() or frame.select(keys).n_unique() != frame.height:
            raise ValueError("Submission candidate keys must be nonempty and unique")
        missing = pl.any_horizontal(pl.col(keys).is_null() | (pl.col(keys) == ""))
        if frame.select(missing.any()).item():
            raise ValueError("Submission candidate identifiers must be nonempty")
    if candidates.height != predictions.height:
        raise ValueError("Submission candidates do not match test predictions")
    scores = predictions.with_columns(pl.col("score").cast(pl.Float64, strict=False))
    aligned = candidates.join(scores, on=keys, how="left", validate="1:1", maintain_order="left")
    if aligned["score"].null_count() or not aligned["score"].is_finite().all():
        raise ValueError("Expected one finite prediction for every submission candidate")
    return aligned
