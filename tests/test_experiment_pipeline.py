from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest

from avito_ranker.adapters.linear_ranker_adapter import LinearRankerAdapter
from avito_ranker.core.experiment_config import (
    DataConfig,
    ExperimentConfig,
    FeatureConfig,
    ModelConfig,
    SplitConfig,
    TrackingConfig,
)
from avito_ranker.pipeline.experiment_pipeline import ExperimentPipeline
from avito_ranker.tracking.null_tracker import NullTracker


@pytest.mark.parametrize("use_validation_for_fit", [True, False])
def test_experiment_pipeline_smoke(
    tmp_path: Path, use_validation_for_fit: bool
) -> None:
    train_path = tmp_path / "train.csv"
    df = pl.DataFrame(
        {
            "search_id": ["s1", "s1", "s2", "s2", "s3", "s3"],
            "item_id": ["i1", "i2", "i3", "i4", "i5", "i6"],
            "day": [1, 1, 1, 1, 2, 2],
            "pctr": [0.8, 0.2, 0.9, 0.1, 0.7, 0.3],
            "price": [100.0, 200.0, 150.0, 300.0, 120.0, 250.0],
            "target": [3, 0, 1, 0, 3, 0],
        }
    )
    df.write_csv(train_path)

    config = ExperimentConfig(
        data=DataConfig(
            train_path=train_path,
            test_path=train_path,
            sample_submission_path=train_path,
        ),
        split=SplitConfig(val_days=1, sample_fraction=1.0, seed=42),
        features=FeatureConfig(numeric_cols=["pctr", "price"]),
        model=ModelConfig(adapter="linear_ridge", params={"alpha": 1.0}),
        tracking=TrackingConfig(enabled=False),
        use_validation_for_fit=use_validation_for_fit,
    )

    adapter = LinearRankerAdapter(alpha=1.0)
    pipeline = ExperimentPipeline(
        config=config,
        adapter=adapter,
        tracker=NullTracker(),
    )
    with patch.object(adapter, "fit", wraps=adapter.fit) as fit:
        score = pipeline.run()
    assert 0.0 <= score <= 1.0
    assert fit.call_args is not None
    assert (fit.call_args.kwargs["x_val"] is not None) == use_validation_for_fit


def test_compute_groups_rle_is_deterministic() -> None:
    s = pl.Series("search_id", ["a", "a", "b", "b", "b", "c"])
    groups = ExperimentPipeline._compute_groups(s)
    assert groups.tolist() == [2, 3, 1]
