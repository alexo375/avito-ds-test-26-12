from pathlib import Path
from time import perf_counter

import polars as pl

from avito_ranker.adapters.adapter_factory import AdapterFactory
from avito_ranker.core.experiment_config import ConfigLoader, ExperimentConfig
from avito_ranker.data.polars_data_loader import PolarsDataLoader
from avito_ranker.pipeline.experiments.experiment_pipeline import ExperimentPipeline
from avito_ranker.tracking.mlflow_tracker import MlflowTracker
from avito_ranker.tracking.null_tracker import NullTracker


class TabularExperimentRunner:
    """Configure and run the fixed-iteration tabular comparison experiments."""

    def __init__(self, config_dir: Path, seed: int, tracking: bool = True) -> None:
        self._config_dir = config_dir
        self._seed = seed
        self._tracking = tracking
        self.feature_importances: dict[str, dict[str, float]] = {}
        self.last_run_id: str | None = None

    def config(self, name: str, run_name: str, fraction: float = 1.0) -> ExperimentConfig:
        """Load a model configuration and apply the tabular comparison protocol."""
        config = ConfigLoader.load(self._config_dir / "baselines" / f"{name}.yaml")
        config.split.val_days = 1
        config.split.sample_fraction = fraction
        config.split.seed = self._seed
        config.tracking.enabled = self._tracking
        config.tracking.run_name = run_name
        config.generate_submission = False
        config.use_validation_for_fit = False
        iterations = {
            "lightgbm": "n_estimators",
            "catboost": "iterations",
            "xgboost": "n_estimators",
        }
        if name in iterations:
            config.model.params[iterations[name]] = 200
        if name == "catboost":
            config.model.params["verbose"] = False
        return config

    def run(
        self, config: ExperimentConfig, loader: PolarsDataLoader
    ) -> tuple[float, float, pl.DataFrame]:
        """Train and return validation score, elapsed seconds, and candidate predictions."""
        tracker = (
            MlflowTracker(config.tracking.tracking_uri)
            if config.tracking.enabled
            else NullTracker()
        )
        self.last_run_id = None
        if config.tracking.run_name:
            self.feature_importances.pop(config.tracking.run_name, None)
        pipeline = ExperimentPipeline(config, AdapterFactory.create(config.model), tracker, loader)
        started = perf_counter()
        score = pipeline.run()
        if isinstance(tracker, MlflowTracker):
            self.last_run_id = tracker.run_id
        if pipeline.feature_importance is not None and config.tracking.run_name:
            self.feature_importances[config.tracking.run_name] = pipeline.feature_importance
        return score, perf_counter() - started, pipeline.validation_predictions
