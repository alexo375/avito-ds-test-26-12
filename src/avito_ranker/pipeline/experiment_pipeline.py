import json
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

    def run(self) -> float:
        """Execute full experiment lifecycle and return validation metric."""
        self._tracker.start_run(
            experiment_name=self._config.tracking.experiment_name,
            run_name=self._config.tracking.run_name,
        )
        try:
            feature_store = FeatureStore(
                config=self._config.features,
                seed=self._config.split.seed,
            )
            self._tracker.log_params(
                {
                    **self._adapter.get_params(),
                    "val_days": self._config.split.val_days,
                    "sample_fraction": self._config.split.sample_fraction,
                    "filter_zero_train_groups": self._config.split.filter_zero_train_groups,
                    "feature_views": ",".join(self._config.features.views),
                    "n_features": len(feature_store.feature_cols),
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

            if self._config.split.filter_zero_train_groups:
                train_df = self._filter_zero_groups(train_df)

            train_feat = feature_store.fit_transform(train_df)
            val_feat = feature_store.transform(val_df)

            val_score, val_oof_df = self._fit_and_evaluate(
                train_feat, val_feat, feature_store.feature_cols
            )
            self._tracker.log_metrics({self._config.metric.mlflow_key: val_score})

            with TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                oof_path = tmp_path / "val_oof.parquet"
                val_oof_df.write_parquet(oof_path)
                self._tracker.log_artifact(oof_path)

                fi = self._adapter.get_feature_importance(feature_store.feature_cols)
                if fi is not None:
                    fi_path = tmp_path / "feature_importance.json"
                    fi_path.write_text(
                        json.dumps(fi, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
                    self._tracker.log_artifact(fi_path)

                for artifact in self._adapter.save_artifacts(tmp_path):
                    self._tracker.log_artifact(artifact)

                if self._config.generate_submission:
                    sub_path, preds_path = self._generate_submission(
                        feature_store, tmp_path
                    )
                    self._tracker.log_artifact(preds_path)
                    self._tracker.log_artifact(sub_path)

            return val_score
        finally:
            self._tracker.end_run()

    def _fit_and_evaluate(
        self,
        train_df: pl.DataFrame,
        val_df: pl.DataFrame,
        cols: list[str],
    ) -> tuple[float, pl.DataFrame]:
        train_sorted = train_df.sort("search_id")
        val_sorted = val_df.sort("search_id")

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
            x_val=x_val if self._config.use_validation_for_fit else None,
            y_val=y_val if self._config.use_validation_for_fit else None,
            val_groups=val_groups if self._config.use_validation_for_fit else None,
        )
        val_preds = self._adapter.predict(x_val)

        score = self._evaluator.evaluate(
            search_ids=val_sorted["search_id"].to_numpy().astype(np.str_),
            item_ids=val_sorted["item_id"].to_numpy().astype(np.str_),
            targets=y_val,
            scores=val_preds,
        )
        oof_df = val_sorted.select(["search_id", "item_id", "target"]).with_columns(
            pl.Series("score", val_preds)
        )
        return score, oof_df

    def _generate_submission(
        self, feature_store: FeatureStore, output_dir: Path
    ) -> tuple[Path, Path]:
        test_raw = self._loader.load_frame(self._config.data.test_path)
        test_feat = feature_store.transform(test_raw)
        x_test = test_feat.select(feature_store.feature_cols).to_numpy().astype(np.float64)
        test_preds = self._adapter.predict(x_test)

        preds_df = test_feat.select(["search_id", "item_id"]).with_columns(
            pl.Series("score", test_preds)
        )
        preds_path = output_dir / "test_preds.parquet"
        preds_df.write_parquet(preds_path)

        sample_sub = self._loader.load_frame(self._config.data.sample_submission_path)
        sub_df = sample_sub.select(["search_id", "item_id"]).join(
            preds_df, on=["search_id", "item_id"], how="left"
        )
        sub_path = output_dir / "submission.csv"
        sub_df.write_csv(sub_path)
        return sub_path, preds_path

    @staticmethod
    def _filter_zero_groups(df: pl.DataFrame) -> pl.DataFrame:
        return df.filter(pl.col("target").max().over("search_id") > 0)

    @staticmethod
    def _compute_groups(search_ids: pl.Series) -> NDArray[np.int64]:
        counts = search_ids.rle().struct.field("len").to_numpy()
        return np.asarray(counts, dtype=np.int64)
