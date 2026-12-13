import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from mlflow import MlflowClient

from avito_ranker.adapters.adapter_factory import AdapterFactory
from avito_ranker.core.experiment_config import ConfigLoader
from avito_ranker.data.frame_data_loader import FrameDataLoader
from avito_ranker.pipeline.experiments.experiment_pipeline import ExperimentPipeline
from avito_ranker.pipeline.inference.catboost_inference_pipeline import CatBoostInferencePipeline
from avito_ranker.tracking.mlflow_tracker import MlflowTracker


def test_saved_fitted_features_and_catboost_reproduce_validation_scores(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    config = ConfigLoader.load(root / "configs" / "champions" / "catboost.yaml")
    config.features.numeric_cols = ["pctr"]
    config.features.views = ["text_stats", "tfidf_sim", "bayesian_te"]
    config.model.params["iterations"] = 2
    config.tracking.tracking_uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    config.tracking.experiment_name = "inference-test"
    client = MlflowClient(tracking_uri=config.tracking.tracking_uri)
    client.create_experiment("inference-test", artifact_location=(tmp_path / "artifacts").as_uri())
    frame = pl.DataFrame(
        {
            "search_id": ["a", "a", "b", "b", "c", "c", "d", "d"],
            "item_id": ["1", "2", "3", "4", "5", "6", "7", "8"],
            "day": [1, 1, 1, 1, 2, 2, 2, 2],
            "query": ["phone", "phone", "bike", "bike", "phone", "phone", "bike", "bike"],
            "title": ["phone", "cover", "bike", "wheel", "phone 15", "case", "bike", "chair"],
            "pctr": [0.8, 0.1, 0.7, 0.2, 0.6, 0.3, 0.9, 0.4],
            "category": [1, 1, 2, 2, 1, 1, 2, 2],
            "location_id": [1, 1, 2, 2, 1, 1, 2, 2],
            "target": [1, 0, 3, 0, 1, 0, 3, 0],
        }
    )
    tracker = MlflowTracker(config.tracking.tracking_uri)
    pipeline = ExperimentPipeline(
        config, AdapterFactory.create(config.model), tracker, FrameDataLoader(frame)
    )
    pipeline.run()
    assert tracker.run_id is not None
    logged = client.get_run(tracker.run_id).data.params
    assert "embedder_model" not in logged
    assert logged["training_data_fingerprint"]
    (tmp_path / "download").mkdir()
    artifact_dir = Path(client.download_artifacts(tracker.run_id, "", str(tmp_path / "download")))
    inference = CatBoostInferencePipeline.load(artifact_dir, cache_dir=tmp_path / "cache")
    predictions = inference.predict(frame.filter(pl.col("day") == 2).reverse()).sort("item_id")
    expected = pipeline.validation_predictions.sort("item_id")
    assert predictions.select("search_id", "item_id").equals(
        expected.select("search_id", "item_id")
    )
    np.testing.assert_allclose(predictions["score"].to_numpy(), expected["score"].to_numpy())
    versions_path = artifact_dir / "runtime_versions.json"
    recorded = json.loads(versions_path.read_text())
    recorded["catboost"] = "different-version"
    versions_path.write_text(json.dumps(recorded))
    with pytest.raises(ValueError, match="runtime versions differ"):
        CatBoostInferencePipeline.load(artifact_dir, cache_dir=tmp_path / "cache")
    CatBoostInferencePipeline.load(
        artifact_dir, cache_dir=tmp_path / "cache", strict_environment=False
    )
