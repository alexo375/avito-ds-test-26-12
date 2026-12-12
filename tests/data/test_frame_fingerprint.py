import polars as pl

from avito_ranker.data.frame_fingerprint import frame_fingerprint


def test_fingerprint_detects_row_order_values_and_schema() -> None:
    frame = pl.DataFrame({"query": ["a", "b"], "day": [1, 2]})
    assert frame_fingerprint(frame) == frame_fingerprint(frame.clone())
    assert frame_fingerprint(frame) != frame_fingerprint(frame.reverse())
    assert frame_fingerprint(frame) != frame_fingerprint(frame.with_columns(pl.lit(3).alias("day")))
    assert frame_fingerprint(frame) != frame_fingerprint(frame.rename({"query": "title"}))
