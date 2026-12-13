from pathlib import Path
from unittest.mock import patch

import mlflow
import polars as pl
import pytest
from mlflow import MlflowClient

from avito_ranker.adapters.adapter_factory import AdapterFactory
from avito_ranker.core.experiment_config import ConfigLoader
from avito_ranker.data.frame_data_loader import FrameDataLoader
from avito_ranker.features.feature_store import FeatureStore
from avito_ranker.pipeline.experiments.experiment_pipeline import ExperimentPipeline
from avito_ranker.pipeline.research.tree_tuning import TreeTuning
from avito_ranker.tracking.null_tracker import NullTracker


def training_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "search_id": [f"s{i // 4}" for i in range(32)],
            "item_id": [f"i{i}" for i in range(32)],
            "day": [1] * 16 + [2] * 16,
            "pctr": [0.8, 0.3, 0.2, 0.1] * 8,
            "target": [3, 0, 1, 0] * 8,
        }
    )


def test_study_prepares_once_and_logs_history_in_one_run(tmp_path: Path) -> None:
    config = ConfigLoader.load(Path("configs/baselines/lightgbm.yaml"))
    config.tracking.tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    config.tracking.experiment_name = "tuning-test"
    config.features.numeric_cols = ["pctr"]
    config.features.views = []
    config.split.sample_fraction = 1.0
    config.use_validation_for_fit = False
    config.model.params["n_jobs"] = 1
    loader = FrameDataLoader(training_frame())
    previous_params = {
        "learning_rate": 0.04,
        "num_leaves": 12,
        "n_estimators": 50,
        "min_child_samples": 30,
        "reg_lambda": 0.5,
    }
    original_fit = FeatureStore.fit_transform
    calls = []

    def count_fit(store: FeatureStore, frame: pl.DataFrame) -> pl.DataFrame:
        calls.append(frame)
        return original_fit(store, frame)

    with patch.object(FeatureStore, "fit_transform", count_fit):
        study = TreeTuning(config, "lightgbm", 42, extended=True).run(
            3, loader, initial_trials=[{}, previous_params]
        )
    assert len(calls) == 1
    assert calls[0]["day"].unique().to_list() == [1]
    client = MlflowClient(tracking_uri=config.tracking.tracking_uri)
    experiment = client.get_experiment_by_name("tuning-test")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    run = runs[0]
    assert run.info.status == "FINISHED"
    values = [m.value for m in client.get_metric_history(run.info.run_id, "trial_ndcg_at_10")]
    best = [m.value for m in client.get_metric_history(run.info.run_id, "best_ndcg_at_10")]
    assert len(values) == 3
    assert best == [max(values[:i]) for i in range(1, 4)]
    assert study.best_value == max(values)
    reference = ExperimentPipeline(
        config, AdapterFactory.create(config.model), NullTracker(), loader
    ).run()
    assert study.trials[0].user_attrs["baseline"] is True
    assert study.trials[0].value == pytest.approx(reference)
    assert study.trials[1].params == previous_params
    assert "preparation_seconds" in run.data.metrics
    assert mlflow.active_run() is None


def test_preparation_failure_marks_run_failed(tmp_path: Path) -> None:
    config = ConfigLoader.load(Path("configs/baselines/lightgbm.yaml"))
    config.tracking.tracking_uri = f"sqlite:///{tmp_path / 'failed.db'}"
    config.tracking.experiment_name = "failed-test"
    config.features.numeric_cols = ["missing_column"]
    config.features.views = []
    config.split.sample_fraction = 1.0
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        TreeTuning(config, "lightgbm", 42).run(1, FrameDataLoader(training_frame()))
    client = MlflowClient(tracking_uri=config.tracking.tracking_uri)
    experiment = client.get_experiment_by_name("failed-test")
    assert experiment is not None
    runs = client.search_runs([experiment.experiment_id])
    assert len(runs) == 1
    assert runs[0].info.status == "FAILED"
    assert mlflow.active_run() is None
