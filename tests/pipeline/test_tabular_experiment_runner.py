from pathlib import Path

import polars as pl
from mlflow import MlflowClient

from avito_ranker.data.frame_data_loader import FrameDataLoader
from avito_ranker.pipeline.research.tabular_experiment_runner import TabularExperimentRunner


def test_runner_configures_and_runs_baseline_without_tracking() -> None:
    runner = TabularExperimentRunner(Path("configs"), seed=42, tracking=False)
    config = runner.config("pctr", "test")
    config.features.numeric_cols = ["pctr"]
    config.features.categorical_cols = []
    config.features.views = []
    frame = pl.DataFrame(
        {
            "search_id": ["a", "a", "b", "b"],
            "item_id": ["1", "2", "3", "4"],
            "day": [1, 1, 2, 2],
            "pctr": [0.8, 0.1, 0.9, 0.2],
            "target": [1, 0, 3, 0],
        }
    )
    score, elapsed, predictions = runner.run(config, FrameDataLoader(frame))
    assert score == 1.0
    assert elapsed >= 0
    assert predictions["item_id"].to_list() == ["3", "4"]
    assert not config.use_validation_for_fit
    assert not config.tracking.enabled


def test_runner_keeps_feature_importance_and_logs_it(tmp_path: Path) -> None:
    runner = TabularExperimentRunner(Path("configs"), seed=42, tracking=True)
    config = runner.config("lightgbm", "test recorded run")
    config.tracking.tracking_uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    config.tracking.experiment_name = "runner-test"
    config.features.numeric_cols = ["pctr"]
    config.features.categorical_cols = []
    config.features.views = []
    config.model.params.update({"n_estimators": 2, "n_jobs": 1})
    config.split.end_day = 2
    frame = pl.DataFrame(
        {
            "search_id": ["a", "a", "b", "b"],
            "item_id": ["1", "2", "3", "4"],
            "day": [1, 1, 2, 2],
            "pctr": [0.8, 0.1, 0.9, 0.2],
            "target": [1, 0, 3, 0],
        }
    )
    runner.run(config, FrameDataLoader(frame))
    client = MlflowClient(tracking_uri=config.tracking.tracking_uri)
    experiment = client.get_experiment_by_name("runner-test")
    assert experiment is not None
    run = client.search_runs([experiment.experiment_id])[0]
    assert run.info.status == "FINISHED"
    assert run.data.params["end_day"] == "2"
    assert "pctr" in runner.feature_importances["test recorded run"]
    artifacts = {a.path for a in client.list_artifacts(run.info.run_id)}
    assert {"feature_importance.json", "experiment_config.json", "val_oof.parquet"} <= artifacts
