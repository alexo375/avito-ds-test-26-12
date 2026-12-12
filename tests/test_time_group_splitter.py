import polars as pl
import pytest

from avito_ranker.data.time_group_splitter import TimeGroupSplitter


def test_temporal_split_preserves_day_boundary() -> None:
    df = pl.DataFrame(
        {
            "search_id": ["s1", "s1", "s2", "s3", "s4"],
            "day": [1, 1, 2, 3, 4],
            "target": [0, 1, 0, 3, 0],
        }
    )
    splitter = TimeGroupSplitter(val_days=2, sample_fraction=1.0, seed=42)
    train_df, val_df = splitter.split(df)

    assert train_df["day"].max() == 2
    assert val_df["day"].min() == 3
    assert len(set(train_df["search_id"]).intersection(set(val_df["search_id"]))) == 0


def test_sample_searches_keeps_whole_groups() -> None:
    df = pl.DataFrame(
        {
            "search_id": ["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"],
            "day": [1, 1, 1, 1, 2, 2, 2, 2],
        }
    )
    splitter = TimeGroupSplitter(val_days=1, sample_fraction=0.5, seed=42)
    sampled = splitter.sample_searches(df)
    counts = sampled.group_by("search_id").len()["len"].to_list()
    assert all(c == 2 for c in counts)


def test_split_rejects_searches_spanning_both_periods() -> None:
    df = pl.DataFrame({"search_id": ["s1", "s2", "s1"], "day": [1, 1, 2]})
    with pytest.raises(ValueError, match="search_id occurs in both"):
        TimeGroupSplitter(val_days=1).split(df)


def test_split_rejects_empty_training_period() -> None:
    df = pl.DataFrame({"search_id": ["s1"], "day": [1]})
    with pytest.raises(ValueError, match="both training and validation"):
        TimeGroupSplitter(val_days=1).split(df)
