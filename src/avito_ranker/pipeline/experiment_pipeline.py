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
        self._evaluator = evaluator or NdcgEvaluator(k=10)

    def run(self) -> float:
        """Execute full experiment lifecycle and return validation NDCG@10."""
        self._tracker.start_run(
            experiment_name=self._config.tracking.experiment_name,
            run_name=self._config.tracking.run_name,
        )
        try:
            self._tracker.log_params(
                {
                    **self._adapter.get_params(),
                    "val_days": self._config.split.val_days,
                    "sample_fraction": self._config.split.sample_fraction,
                    "n_features": len(self._config.features.numeric_cols),
                }
            )

            train_raw = self._loader.load_frame(self._config.data.train_path)
            splitter = TimeGroupSplitter(
                val_days=self._config.split.val_days,
                sample_fraction=self._config.split.sample_fraction,
                seed=self._config.split.seed,
            )
            train_sampled = splitter.sample_searches(train_raw)
            train_df, val_df = splitter.split(train_sampled)

            val_score = self._fit_and_evaluate(train_df, val_df)
            self._tracker.log_metrics({"val_ndcg_at_10": val_score})

            with TemporaryDirectory() as tmp_dir:
                for artifact in self._adapter.save_artifacts(Path(tmp_dir)):
                    self._tracker.log_artifact(artifact)

            return val_score
        finally:
            self._tracker.end_run()

    def _fit_and_evaluate(self, train_df: pl.DataFrame, val_df: pl.DataFrame) -> float:
        train_sorted = train_df.sort("search_id")
        val_sorted = val_df.sort("search_id")

        cols = self._config.features.numeric_cols
        x_train = train_sorted.select(cols).to_numpy().astype(np.float64)
        y_train = train_sorted["target"].to_numpy().astype(np.float64)
        train_groups = self._compute_groups(train_sorted["search_id"])

        x_val = val_sorted.select(cols).to_numpy().astype(np.float64)
        y_val = val_sorted["target"].to_numpy().astype(np.float64)
        val_groups = self._compute_groups(val_sorted["search_id"])

        self._adapter.fit(
            x_train=x_train,
            y_train=y_train,
            train_groups=train_groups,
            x_val=x_val,
            y_val=y_val,
            val_groups=val_groups,
        )
        val_preds = self._adapter.predict(x_val)

        return self._evaluator.evaluate(
            search_ids=val_sorted["search_id"].to_numpy().astype(np.str_),
            item_ids=val_sorted["item_id"].to_numpy().astype(np.str_),
            targets=y_val,
            scores=val_preds,
        )

    @staticmethod
    def _compute_groups(search_ids: pl.Series) -> NDArray[np.int64]:
        counts = search_ids.value_counts(sort=False)["count"].to_numpy()
        return np.asarray(counts, dtype=np.int64)
