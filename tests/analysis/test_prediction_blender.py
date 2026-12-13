import polars as pl
import pytest

from avito_ranker.analysis.ranking.prediction_blender import PredictionBlender


def test_blend_normalizes_per_query_and_handles_ties() -> None:
    first = pl.DataFrame(
        {
            "search_id": ["a", "a", "b"],
            "item_id": ["1", "2", "3"],
            "target": [1, 0, 3],
            "score": [2.0, 4.0, 7.0],
        }
    )
    second = first.with_columns(pl.lit(5.0).alias("score"))
    blender = PredictionBlender()
    rank = blender.blend({"first": first, "second": second}, {"first": 1, "second": 1}, "rank")
    assert rank["score"].to_list() == [0.25, 0.75, 0.0]
    standard = blender.blend(
        {"first": first, "second": second}, {"first": 1, "second": 1}, "standardized"
    )
    assert standard["score"].to_list() == [-0.5, 0.5, 0.0]


def test_blend_rejects_mismatched_labels_and_invalid_scores() -> None:
    frame = pl.DataFrame({"search_id": ["a"], "item_id": ["1"], "target": [1], "score": [1.0]})
    blender = PredictionBlender()
    with pytest.raises(ValueError, match="labels differ"):
        blender.blend(
            {"a": frame, "b": frame.with_columns(pl.lit(0).alias("target"))},
            {"a": 1, "b": 1},
            "rank",
        )
    with pytest.raises(ValueError, match="non-finite"):
        blender.blend(
            {"a": frame.with_columns(pl.lit(float("nan")).alias("score"))}, {"a": 1}, "rank"
        )
    with pytest.raises(ValueError, match="Weights"):
        blender.blend({"a": frame}, {"a": -1}, "rank")
    with pytest.raises(ValueError, match="Weights"):
        blender.blend({"a": frame, "b": frame}, {"a": 1e308, "b": 1e308}, "rank")
