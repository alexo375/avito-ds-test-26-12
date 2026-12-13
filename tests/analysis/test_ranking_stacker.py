import polars as pl
import pytest

from avito_ranker.analysis.stacking.ranking_stacker import RankingStacker


def test_ranking_stacker_groups_queries_and_validates_alignment() -> None:
    frame = pl.DataFrame(
        {
            "search_id": ["b", "a", "b", "a"],
            "item_id": ["1", "1", "2", "2"],
            "target": [3, 1, 0, 0],
            "score": [2.0, 2.0, 1.0, 1.0],
        }
    )
    stacker = RankingStacker(
        ["first", "second"],
        {
            "n_estimators": 2,
            "num_leaves": 2,
            "min_child_samples": 1,
            "n_jobs": 1,
            "label_gain": [0, 1, 2, 3],
        },
    )
    predictions = {"first": frame, "second": frame.reverse()}
    stacker.fit(predictions)
    result = stacker.predict(predictions)
    assert result.height == frame.height
    assert result["score"].is_finite().all()
    with pytest.raises(ValueError, match="candidates or labels differ"):
        stacker.fit({"first": frame, "second": frame.head(3)})
