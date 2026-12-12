import json
import pickle
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from numpy.typing import NDArray

from avito_ranker.core.experiment_config import ExperimentConfig
from avito_ranker.core.interfaces import ExperimentAdapter, ExperimentTracker
from avito_ranker.core.ndcg_evaluator import NdcgEvaluator
from avito_ranker.core.runtime_versions import runtime_versions
from avito_ranker.core.source_fingerprint import source_fingerprint
from avito_ranker.data.frame_fingerprint import frame_fingerprint
from avito_ranker.data.polars_data_loader import PolarsDataLoader
from avito_ranker.data.time_group_splitter import TimeGroupSplitter
from avito_ranker.features.feature_store import FeatureStore
from avito_ranker.pipeline.prepared_ranking_data import PreparedRankingData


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
        """Execute full experiment lifecycle and return validation metric."""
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
            params = {
                **self._adapter.get_params(),
                "val_days": self._config.split.val_days,
                "end_day": self._config.split.end_day,
                "sample_fraction": self._config.split.sample_fraction,
                "filter_zero_train_groups": self._config.split.filter_zero_train_groups,
                "feature_views": ",".join(self._config.features.views),
                "n_features": len(feature_store.feature_cols),
                "seed": self._config.split.seed,
                "use_validation_for_fit": self._config.use_validation_for_fit,
                "training_data_fingerprint": frame_fingerprint(raw_data),
                "source_code_fingerprint": source_fingerprint(Path(__file__).resolve().parents[1]),
            }
            if "embedder" in self._config.features.views:
                features = self._config.features
                params.update(
                    {
                        "embedder_model": features.embedder_model,
                        "embedder_revision": features.embedder_revision,
                        "embedder_batch_size": features.embedder_batch_size,
                        "embedder_chunk_rows": features.embedder_chunk_rows,
                        "embedder_device": features.embedder_device,
                        "embedder_query_prefix": features.embedder_query_prefix,
                        "embedder_title_prefix": features.embedder_title_prefix,
                    }
                )
                for package in (
                    "sentence-transformers",
                    "transformers",
                    "torch",
                    "numpy",
                    "polars",
                ):
                    try:
                        params[f"version_{package}"] = version(package)
                    except PackageNotFoundError:
                        params[f"version_{package}"] = "not-installed"
            if "embedding_cluster" in self._config.features.views:
                features = self._config.features
                params.update(
                    {
                        "embedding_cluster_model": features.embedder_model,
                        "embedding_cluster_revision": features.embedder_revision,
                        "embedding_cluster_title_prefix": features.embedder_title_prefix,
                        "embedding_cluster_k": features.cluster_k_list[0],
                    }
                )
            self._tracker.log_params(params)

            prepared = self.prepare_data(feature_store, raw_data)
            val_score, val_oof_df = self.fit_prepared(prepared)
            for epoch_metrics in getattr(self._adapter, "training_history", []):
                self._tracker.log_metrics(
                    {key: value for key, value in epoch_metrics.items() if key != "epoch"},
                    step=int(epoch_metrics["epoch"]),
                )
            self._tracker.log_metrics({self._config.metric.mlflow_key: val_score})

            with TemporaryDirectory() as tmp_dir:
                tmp_path = Path(tmp_dir)
                config_path = tmp_path / "experiment_config.json"
                config_path.write_text(self._config.model_dump_json(indent=2), encoding="utf-8")
                self._tracker.log_artifact(config_path)
                runtime = runtime_versions(
                    [
                        "catboost",
                        "scikit-learn",
                        "polars",
                        "numpy",
                        "sentence-transformers",
                        "transformers",
                        "torch",
                    ]
                )
                runtime["source_code_fingerprint"] = source_fingerprint(
                    Path(__file__).resolve().parents[1]
                )
                if "embedder" in self._config.features.views:
                    import torch

                    runtime["cuda"] = torch.version.cuda or "unavailable"
                    runtime["gpu"] = (
                        torch.cuda.get_device_name(self._config.features.embedder_device)
                        if self._config.features.embedder_device.startswith("cuda")
                        and torch.cuda.is_available()
                        else "not-used"
                    )
                runtime_path = tmp_path / "runtime_versions.json"
                runtime_path.write_text(json.dumps(runtime, indent=2), encoding="utf-8")
                self._tracker.log_artifact(runtime_path)
                feature_store_path = tmp_path / "feature_store.pkl"
                with feature_store_path.open("wb") as file:
                    pickle.dump(feature_store, file)
                self._tracker.log_artifact(feature_store_path)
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
                    sub_path, preds_path = self._generate_submission(feature_store, tmp_path)
                    self._tracker.log_artifact(preds_path)
                    self._tracker.log_artifact(sub_path)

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
