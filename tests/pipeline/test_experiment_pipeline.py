from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest

from avito_ranker.adapters.linear_ranker_adapter import LinearRankerAdapter
from avito_ranker.core.experiment_config import (
    ConfigLoader,
    DataConfig,
    ExperimentConfig,
    FeatureConfig,
    ModelConfig,
    SplitConfig,
    TrackingConfig,
)
from avito_ranker.data.frame_data_loader import FrameDataLoader
from avito_ranker.pipeline.experiment_pipeline import ExperimentPipeline
from avito_ranker.tracking.mlflow_tracker import MlflowTracker
from avito_ranker.tracking.null_tracker import NullTracker


@pytest.mark.parametrize("use_validation_for_fit", [True, False])
def test_experiment_pipeline_smoke(tmp_path: Path, use_validation_for_fit: bool) -> None:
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
    prepared_score, prepared_predictions = pipeline.fit_prepared(pipeline.prepare_data())
    assert prepared_score == pytest.approx(score)
    assert prepared_predictions.equals(pipeline.validation_predictions)


def test_compute_groups_rle_is_deterministic() -> None:
    s = pl.Series("search_id", ["a", "a", "b", "b", "b", "c"])
    groups = ExperimentPipeline._compute_groups(s)
    assert groups.tolist() == [2, 3, 1]


def test_tracking_uri_uses_local_dotenv_and_respects_environment_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_config = Path(__file__).resolve().parents[2] / "configs" / "baselines" / "ridge.yaml"
    config_path = tmp_path / "configs" / "baselines" / original_config.name
    config_path.parent.mkdir(parents=True)
    config_path.write_text(original_config.read_text())
    notebooks = tmp_path / "notebooks"
    notebooks.mkdir()
    monkeypatch.chdir(notebooks)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    (tmp_path / ".env").write_text("MLFLOW_TRACKING_URI=http://tracker:5000\n")

    assert ConfigLoader.load(config_path).tracking.tracking_uri == "http://tracker:5000"
    config = ConfigLoader.load(config_path)
    assert config.data.train_path == tmp_path / "data/raw/train.csv.gz"
    assert config.data.cache_dir == tmp_path / "data/cache"
    monkeypatch.chdir(tmp_path.parent)
    assert ConfigLoader.load(config_path).tracking.tracking_uri == "http://tracker:5000"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://override:5000")
    assert ConfigLoader.load(config_path).tracking.tracking_uri == "http://override:5000"


def test_pipeline_aborts_before_loading_data_if_mlflow_is_unreachable() -> None:
    config_path = Path(__file__).resolve().parents[2] / "configs" / "baselines" / "ridge.yaml"
    config = ConfigLoader.load(config_path)
    pipeline = ExperimentPipeline(
        config, LinearRankerAdapter(), MlflowTracker("http://tracker:5000")
    )

    with (
        patch("avito_ranker.tracking.mlflow_tracker.urlopen", side_effect=TimeoutError),
        patch("avito_ranker.data.polars_data_loader.PolarsDataLoader.load_frame") as load_frame,
        pytest.raises(RuntimeError, match="Could not start an MLflow run"),
    ):
        pipeline.run()
    load_frame.assert_not_called()


def test_end_day_must_be_present_in_sampled_data(tmp_path: Path) -> None:
    frame = pl.DataFrame(
        {
            "search_id": ["a", "b", "c"],
            "item_id": ["1", "2", "3"],
            "day": [0, 1, 2],
            "pctr": [0.1, 0.2, 0.3],
            "target": [1, 1, 1],
        }
    )
    config = ExperimentConfig(
        data=DataConfig(
            train_path=tmp_path / "unused",
            test_path=tmp_path / "unused",
            sample_submission_path=tmp_path / "unused",
        ),
        split=SplitConfig(val_days=1, end_day=3),
        features=FeatureConfig(numeric_cols=["pctr"]),
        model=ModelConfig(adapter="linear_ridge"),
        tracking=TrackingConfig(enabled=False),
    )
    pipeline = ExperimentPipeline(
        config, LinearRankerAdapter(), NullTracker(), FrameDataLoader(frame)
    )
    with pytest.raises(ValueError, match="Requested end_day 3 is missing"):
        pipeline.prepare_data()
    config.split.end_day = 2
    prepared = pipeline.prepare_data()
    assert prepared.validation_keys["search_id"].to_list() == ["c"]
