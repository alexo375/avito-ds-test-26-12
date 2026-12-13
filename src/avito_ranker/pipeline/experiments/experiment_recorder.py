import json
import pickle
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from avito_ranker.core.experiment_config import ExperimentConfig
from avito_ranker.core.interfaces import ExperimentAdapter, ExperimentTracker
from avito_ranker.core.runtime_versions import runtime_versions
from avito_ranker.core.source_fingerprint import source_fingerprint
from avito_ranker.data.frame_fingerprint import frame_fingerprint
from avito_ranker.features.feature_store import FeatureStore


class ExperimentRecorder:
    """Record experiment provenance and fitted artifacts through the tracking port."""

    def __init__(
        self, config: ExperimentConfig, adapter: ExperimentAdapter, tracker: ExperimentTracker
    ) -> None:
        self._config = config
        self._adapter = adapter
        self._tracker = tracker

    def log_configuration(self, feature_store: FeatureStore, raw_data: pl.DataFrame) -> None:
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
            "fit_full_train": self._config.fit_full_train,
            "training_data_fingerprint": frame_fingerprint(raw_data),
            "source_code_fingerprint": source_fingerprint(Path(__file__).resolve().parents[2]),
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

    def log_fitted_artifacts(
        self, feature_store: FeatureStore, val_oof_df: pl.DataFrame | None
    ) -> dict[str, float] | None:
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
                Path(__file__).resolve().parents[2]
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
            if val_oof_df is not None:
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

        return fi
