import json
import pickle
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostRanker

from avito_ranker.core.runtime_versions import runtime_versions
from avito_ranker.core.source_fingerprint import source_fingerprint
from avito_ranker.features.feature_store import FeatureStore


class CatBoostInferencePipeline:
    """Apply a saved fitted feature store and CatBoost model to candidate rows."""

    def __init__(self, feature_store: FeatureStore, model: CatBoostRanker) -> None:
        self._feature_store = feature_store
        self._model = model

    @classmethod
    def load(
        cls, artifact_dir: Path, cache_dir: Path, *, strict_environment: bool = True
    ) -> "CatBoostInferencePipeline":
        """Load trusted artifacts, checking runtime versions by default."""
        if strict_environment:
            recorded = json.loads((artifact_dir / "runtime_versions.json").read_text())
            config = json.loads((artifact_dir / "experiment_config.json").read_text())
            packages = ["catboost", "scikit-learn", "polars", "numpy"]
            if {"embedder", "embedding_cluster"} & set(config["features"]["views"]):
                packages.extend(["sentence-transformers", "transformers", "torch"])
            actual = runtime_versions(packages)
            actual["source_code_fingerprint"] = source_fingerprint(
                Path(__file__).resolve().parents[2]
            )
            differences = {
                name: (recorded.get(name), current)
                for name, current in actual.items()
                if recorded.get(name) != current
            }
            if differences:
                raise ValueError(f"Inference runtime versions differ from training: {differences}")
        with (artifact_dir / "feature_store.pkl").open("rb") as file:
            feature_store = pickle.load(file)
        if not isinstance(feature_store, FeatureStore):
            raise TypeError("Artifact does not contain a FeatureStore")
        feature_store.set_cache_dir(cache_dir)
        model = CatBoostRanker()
        model.load_model(str(artifact_dir / "catboost_ranker.cbm"))
        return cls(feature_store, model)

    def predict(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Return original candidate keys and scores in input order."""
        indexed = frame.with_row_index("_inference_row_id")
        features = self._feature_store.transform(indexed).sort("_inference_row_id")
        if (
            features.height != frame.height
            or features["_inference_row_id"].n_unique() != frame.height
        ):
            raise ValueError("Feature processing changed the candidate rows")
        matrix = features.select(self._feature_store.feature_cols).to_numpy().astype(np.float64)
        scores = np.asarray(self._model.predict(matrix), dtype=np.float64)
        return features.select("search_id", "item_id").with_columns(pl.Series("score", scores))
