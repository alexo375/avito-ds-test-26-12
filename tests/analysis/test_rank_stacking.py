import polars as pl
import pytest

from avito_ranker.analysis.stacking.rank_stacking import RankStacking


def test_stacker_aligns_candidates_and_rejects_mismatches() -> None:
    frame = pl.DataFrame(
        {
            "search_id": ["a", "a", "b", "b"],
            "item_id": ["1", "2", "1", "2"],
            "target": [3, 0, 0, 1],
            "score": [4.0, 1.0, 1.0, 4.0],
        }
    )
    predictions = {"a": frame, "b": frame.reverse()}
    stacker = RankStacking(["a", "b"])
    ranks = stacker.features(predictions)
    assert ranks["rank_0"].to_list() == ranks["rank_1"].to_list() == [1, 0, 0, 1]
    stacker.fit(predictions)
    output = stacker.predict(predictions)
    assert output["score"][0] > output["score"][1]
    with pytest.raises(ValueError, match="candidates or labels differ"):
        stacker.features({"a": frame, "b": frame.head(3)})
