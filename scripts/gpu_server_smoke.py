"""Run a small tracked embedding and ranking experiment on synthetic data."""

from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import torch

from avito_ranker.adapters.adapter_factory import AdapterFactory
from avito_ranker.core.experiment_config import ConfigLoader
from avito_ranker.data.frame_data_loader import FrameDataLoader
from avito_ranker.pipeline.experiments.experiment_pipeline import ExperimentPipeline
from avito_ranker.tracking.mlflow_tracker import MlflowTracker

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Check GPU inference, model training and MLflow artifacts on synthetic data."""
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access CUDA")
    config = ConfigLoader.load(ROOT / "configs" / "champions" / "catboost.yaml")
    config.features.numeric_cols = ["pctr"]
    config.features.categorical_cols = []
    config.features.views = ["embedder"]
    config.features.embedder_batch_size = 4
    config.split.end_day = 2
    config.split.sample_fraction = 1.0
    config.model.params["iterations"] = 2
    config.tracking.experiment_name = "avito-search-infrastructure"
    config.tracking.run_name = "GPU · проверка пайплайна"
    config.tracking.enabled = True
    config.use_validation_for_fit = False
    config.generate_submission = False
    frame = pl.DataFrame(
        {
            "day": [0, 0, 1, 1, 2, 2],
            "search_id": ["a", "a", "b", "b", "c", "c"],
            "item_id": ["1", "2", "3", "4", "5", "6"],
            "query": ["телефон", "телефон", "велосипед", "велосипед", "ноутбук", "ноутбук"],
            "title": ["телефон", "чехол", "велосипед", "колесо", "ноутбук", "мышь"],
            "pctr": [0.8, 0.1, 0.7, 0.2, 0.6, 0.3],
            "target": [1, 0, 1, 0, 1, 0],
        }
    )
    with TemporaryDirectory(prefix="gpu-smoke-") as temporary:
        config.data.cache_dir = Path(temporary)
        pipeline = ExperimentPipeline(
            config,
            AdapterFactory.create(config.model),
            MlflowTracker(config.tracking.tracking_uri),
            FrameDataLoader(frame),
        )
        score = pipeline.run()
        if pipeline.validation_predictions.height != 2:
            raise RuntimeError("Unexpected validation predictions")
    print(f"Smoke test complete: NDCG@10={score:.4f}; MLflow: avito-search-infrastructure")


if __name__ == "__main__":
    main()
