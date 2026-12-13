from pathlib import Path

import polars as pl
import pytest

from avito_ranker.core.experiment_config import (
    DataConfig,
    ExperimentConfig,
    FeatureConfig,
    ModelConfig,
    SplitConfig,
    TrackingConfig,
)
from avito_ranker.pipeline.neural.temporal_score_generator import TemporalScoreGenerator


def test_temporal_scores_use_only_earlier_labels(tmp_path: Path) -> None:
    path = tmp_path / "train.csv"
    data = pl.DataFrame(
        {
            "search_id": [f"s{day}" for day in range(4) for _ in range(2)],
            "item_id": [f"i{day}-{item}" for day in range(4) for item in range(2)],
            "day": [day for day in range(4) for _ in range(2)],
            "pctr": [0.8, 0.2] * 4,
            "target": [1, 0] * 4,
        }
    )
    config = ExperimentConfig(
        data=DataConfig(train_path=path, test_path=path, sample_submission_path=path),
        split=SplitConfig(val_days=1),
        features=FeatureConfig(numeric_cols=["pctr"]),
        model=ModelConfig(adapter="linear_ridge"),
        tracking=TrackingConfig(enabled=False),
    )
    data.write_csv(path)
    first = TemporalScoreGenerator(config).generate().sort("day", "item_id")
    data.with_columns(
        pl.when(pl.col("day") >= 2)
        .then(3 - pl.col("target"))
        .otherwise(pl.col("target"))
        .alias("target")
    ).write_csv(path)
    second = TemporalScoreGenerator(config).generate().sort("day", "item_id")

    assert first.height == 6
    assert first.filter(pl.col("day") == 2)["catboost_score"].to_list() == pytest.approx(
        second.filter(pl.col("day") == 2)["catboost_score"].to_list()
    )
    assert first.filter(pl.col("day") == 3)["catboost_score"].to_list() != pytest.approx(
        second.filter(pl.col("day") == 3)["catboost_score"].to_list()
    )
