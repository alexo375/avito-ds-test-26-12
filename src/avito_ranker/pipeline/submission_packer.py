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
