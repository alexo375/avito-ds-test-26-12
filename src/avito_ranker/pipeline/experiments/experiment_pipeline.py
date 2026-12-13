from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from numpy.typing import NDArray

from avito_ranker.core.experiment_config import ExperimentConfig
from avito_ranker.core.interfaces import ExperimentAdapter, ExperimentTracker
from avito_ranker.core.ndcg_evaluator import NdcgEvaluator
from avito_ranker.data.polars_data_loader import PolarsDataLoader
from avito_ranker.data.time_group_splitter import TimeGroupSplitter
from avito_ranker.features.feature_store import FeatureStore
from avito_ranker.pipeline.experiments.experiment_recorder import ExperimentRecorder
from avito_ranker.pipeline.experiments.prepared_ranking_data import PreparedRankingData
from avito_ranker.pipeline.submission.submission_writer import SubmissionWriter


class ExperimentPipeline:
    """Orchestrates a single end-to-end experiment run."""

    def __init__(
        self,
        config: ExperimentConfig,
        adapter: ExperimentAdapter,
        tracker: ExperimentTracker,
        loader: PolarsDataLoader | None = None,
        evaluator: NdcgEvaluator | None = None,
    ) -> None:
        self._config = config
        self._adapter = adapter
        self._tracker = tracker
        self._loader = loader or PolarsDataLoader()
        self._evaluator = evaluator or NdcgEvaluator(k=config.metric.k)
        self._validation_predictions: pl.DataFrame | None = None
        self._feature_importance: dict[str, float] | None = None

    @property
    def validation_predictions(self) -> pl.DataFrame:
        """Return validation predictions from the last successful run."""
        if self._validation_predictions is None:
            raise RuntimeError("The pipeline has no completed validation predictions.")
        return self._validation_predictions

    @property
    def feature_importance(self) -> dict[str, float] | None:
        """Return feature importance from the last successful run, if available."""
        return self._feature_importance

    def run(self) -> float:
        """Run a validation experiment and return its metric."""
        if self._config.fit_full_train:
            raise ValueError("Use run_final() for a full training configuration")
        score = self._run()
        assert score is not None
        return score

    def run_final(self) -> None:
        """Train on all labeled days and log test predictions without validation."""
        config = self._config
        if (
            not config.fit_full_train
            or not config.generate_submission
            or config.use_validation_for_fit
            or config.split.end_day is not None
            or config.split.sample_fraction != 1
            or not config.tracking.enabled
        ):
            raise ValueError(
                "Full training requires tracking, submission generation, all days and no validation"
            )
        self._run()

    def _run(self) -> float | None:
        self._validation_predictions = None
        self._feature_importance = None
        self._tracker.start_run(
            experiment_name=self._config.tracking.experiment_name,
            run_name=self._config.tracking.run_name,
        )
        try:
            feature_store = FeatureStore(
                config=self._config.features,
                seed=self._config.split.seed,
                cache_dir=self._config.data.cache_dir,
            )
            raw_data = self._loader.load_frame(self._config.data.train_path)
            recorder = ExperimentRecorder(self._config, self._adapter, self._tracker)
            recorder.log_configuration(feature_store, raw_data)

            val_score = None
            val_oof_df = None
            if self._config.fit_full_train:
                self._fit_full_train(feature_store, raw_data)
            else:
                prepared = self.prepare_data(feature_store, raw_data)
                val_score, val_oof_df = self.fit_prepared(prepared)
            for epoch_metrics in getattr(self._adapter, "training_history", []):
                self._tracker.log_metrics(
                    {key: value for key, value in epoch_metrics.items() if key != "epoch"},
                    step=int(epoch_metrics["epoch"]),
                )
            if val_score is not None:
                self._tracker.log_metrics({self._config.metric.mlflow_key: val_score})

            fi = recorder.log_fitted_artifacts(feature_store, val_oof_df)
            if self._config.generate_submission:
                submission = SubmissionWriter(self._config, self._adapter, self._loader)
                with TemporaryDirectory() as directory:
                    for artifact in submission.write(feature_store, Path(directory)):
                        self._tracker.log_artifact(artifact)

        except BaseException as error:
            try:
                self._tracker.end_run(failed=True)
            except Exception as tracking_error:
                error.add_note(f"Could not mark the tracking run as failed: {tracking_error}")
            raise

        self._tracker.end_run()
        self._validation_predictions = val_oof_df
        self._feature_importance = fi
        return val_score

    def _fit_full_train(self, feature_store: FeatureStore, raw_data: pl.DataFrame) -> None:
        train = (
            self._filter_zero_groups(raw_data)
            if self._config.split.filter_zero_train_groups
            else raw_data
        )
        features = feature_store.fit_transform(train).sort("search_id")
        self._adapter.fit(
            x_train=features.select(feature_store.feature_cols).to_numpy().astype(np.float64),
            y_train=features["target"].to_numpy().astype(np.float64),
            train_groups=self._compute_groups(features["search_id"]),
        )

    def prepare_data(
        self, feature_store: FeatureStore | None = None, raw_data: pl.DataFrame | None = None
    ) -> PreparedRankingData:
        """Build features for the configured split; fit transforms only on training data."""
        feature_store = feature_store or FeatureStore(
            config=self._config.features,
            seed=self._config.split.seed,
            cache_dir=self._config.data.cache_dir,
        )
        train_raw = (
            raw_data
            if raw_data is not None
            else self._loader.load_frame(self._config.data.train_path)
        )
        if self._config.split.end_day is not None:
            train_raw = train_raw.filter(pl.col("day") <= self._config.split.end_day)
        splitter = TimeGroupSplitter(
            val_days=self._config.split.val_days,
            sample_fraction=self._config.split.sample_fraction,
            seed=self._config.split.seed,
        )
        sampled = splitter.sample_searches(train_raw)
        if self._config.split.end_day is not None:
            actual_end_day = sampled.select(pl.col("day").max()).item()
            if actual_end_day != self._config.split.end_day:
                raise ValueError(
                    f"Requested end_day {self._config.split.end_day} is missing "
                    f"from the sampled data (last day: {actual_end_day})"
                )
        train_df, val_df = splitter.split(sampled)
        if self._config.split.filter_zero_train_groups:
            train_df = self._filter_zero_groups(train_df)
        train_df = feature_store.fit_transform(train_df)
        val_df = feature_store.transform(val_df)
        cols = feature_store.feature_cols
        train_sorted = train_df.sort("search_id")
        val_sorted = val_df.sort("search_id", "item_id")
        return PreparedRankingData(
            x_train=train_sorted.select(cols).to_numpy().astype(np.float64),
            y_train=train_sorted["target"].to_numpy().astype(np.float64),
            train_groups=self._compute_groups(train_sorted["search_id"]),
            x_val=val_sorted.select(cols).to_numpy().astype(np.float64),
            y_val=val_sorted["target"].to_numpy().astype(np.float64),
            val_groups=self._compute_groups(val_sorted["search_id"]),
            validation_keys=val_sorted.select(["search_id", "item_id", "target"]),
        )

    def fit_prepared(self, data: PreparedRankingData) -> tuple[float, pl.DataFrame]:
        """Fit this pipeline's adapter on prepared data and return NDCG and predictions."""
        self._adapter.fit(
            x_train=data.x_train,
            y_train=data.y_train,
            train_groups=data.train_groups,
            x_val=data.x_val if self._config.use_validation_for_fit else None,
            y_val=data.y_val if self._config.use_validation_for_fit else None,
            val_groups=data.val_groups if self._config.use_validation_for_fit else None,
        )
        val_preds = self._adapter.predict(data.x_val)

        score = self._evaluator.evaluate(
            search_ids=data.validation_keys["search_id"].to_numpy().astype(np.str_),
            item_ids=data.validation_keys["item_id"].to_numpy().astype(np.str_),
            targets=data.y_val,
            scores=val_preds,
        )
        oof_df = data.validation_keys.with_columns(pl.Series("score", val_preds))
        return score, oof_df

    @staticmethod
    def _filter_zero_groups(df: pl.DataFrame) -> pl.DataFrame:
        return df.filter(pl.col("target").max().over("search_id") > 0)

    @staticmethod
    def _compute_groups(search_ids: pl.Series) -> NDArray[np.int64]:
        counts = search_ids.rle().struct.field("len").to_numpy()
        return np.asarray(counts, dtype=np.int64)
