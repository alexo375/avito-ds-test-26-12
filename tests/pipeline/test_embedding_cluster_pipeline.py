from pathlib import Path

import numpy as np
import polars as pl
from mlflow import MlflowClient

from avito_ranker.adapters.adapter_factory import AdapterFactory
from avito_ranker.core.experiment_config import ConfigLoader
from avito_ranker.data.frame_data_loader import FrameDataLoader
from avito_ranker.features.embeddings.embedding_cache_identity import embedding_cache_identity
from avito_ranker.features.embeddings.title_embedding_cache import TitleEmbeddingCache
from avito_ranker.pipeline.experiments.experiment_pipeline import ExperimentPipeline
from avito_ranker.tracking.mlflow_tracker import MlflowTracker


class Encoder:
    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        return np.array([[float(len(t)), float(sum(map(ord, t)) % 50)] for t in texts])


def test_vector_clusters_fit_and_log_in_complete_experiment(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    cfg = ConfigLoader.load(root / "configs/champions/catboost.yaml")
    cfg.data.cache_dir = tmp_path / "cache"
    cfg.features.numeric_cols = ["pctr"]
    cfg.features.views = ["embedding_cluster"]
    cfg.features.cluster_k_list = [2]
    cfg.features.embedder_model = "model"
    cfg.features.embedder_revision = "revision"
    cfg.features.embedder_title_prefix = ""
    cfg.model.params["iterations"] = 2
    cfg.tracking.tracking_uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    cfg.tracking.experiment_name = "cluster-test"
    client = MlflowClient(tracking_uri=cfg.tracking.tracking_uri)
    client.create_experiment("cluster-test", artifact_location=(tmp_path / "artifacts").as_uri())
    frame = pl.DataFrame(
        {
            "search_id": ["a", "a", "b", "b", "c", "c"],
            "item_id": ["1", "2", "3", "4", "5", "6"],
            "day": [1, 1, 1, 1, 2, 2],
            "title": ["phone", "cover", "bike", "wheel", "phone 15", "case"],
            "pctr": [0.8, 0.1, 0.7, 0.2, 0.6, 0.3],
            "target": [1, 0, 3, 0, 1, 0],
        }
    )
    identity = embedding_cache_identity("model", "revision", "")
    cache = TitleEmbeddingCache(cfg.data.cache_dir / "title_embeddings.sqlite", identity)
    cache.encode_missing(frame["title"], Encoder(), prefix="", batch_size=2, chunk_size=2)
    tracker = MlflowTracker(cfg.tracking.tracking_uri)
    pipeline = ExperimentPipeline(
        cfg, AdapterFactory.create(cfg.model), tracker, FrameDataLoader(frame)
    )
    pipeline.run()
    assert pipeline.validation_predictions.height == 2
    assert tracker.run_id is not None
    run = client.get_run(tracker.run_id)
    assert run.data.params["embedding_cluster_k"] == "2"
    assert "val_ndcg_at_10" in run.data.metrics
