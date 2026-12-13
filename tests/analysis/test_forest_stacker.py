import polars as pl
import pytest

from avito_ranker.analysis.stacking.forest_stacker import ForestStacker


def test_forest_stacker_aligns_candidates_and_rejects_bad_labels() -> None:
    frame = pl.DataFrame(
        {
            "search_id": ["a", "a", "b", "b"],
            "item_id": ["1", "2", "1", "2"],
            "target": [3, 0, 0, 1],
            "score": [4.0, 1.0, 1.0, 4.0],
        }
    )
    model = ForestStacker(["a", "b"], {"n_estimators": 3, "random_state": 42})
    predictions = {"a": frame, "b": frame.reverse()}
    model.fit(predictions)
    assert model.predict(predictions).height == frame.height
    invalid = frame.with_columns(pl.lit(2).alias("target"))
    with pytest.raises(ValueError, match="Expected targets"):
        model.fit({"a": invalid, "b": invalid})
