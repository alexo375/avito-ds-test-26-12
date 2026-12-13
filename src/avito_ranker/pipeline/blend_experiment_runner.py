import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Literal

import polars as pl

from avito_ranker.analysis.prediction_blender import PredictionBlender
from avito_ranker.analysis.ranking_comparison import RankingComparison
from avito_ranker.tracking.mlflow_tracker import MlflowTracker
from avito_ranker.tracking.run_naming import ranking_run_name


class BlendExperimentRunner:
    """Track validation blends with source run IDs and reproducible predictions."""

    def __init__(self, tracking_uri: str, experiment_name: str) -> None:
        self._tracking_uri = tracking_uri
        self._experiment_name = experiment_name
        self._blender = PredictionBlender()
        self._comparison = RankingComparison()

    def run(
        self,
        day: int,
        label: str,
        predictions: dict[str, pl.DataFrame],
        run_ids: dict[str, str],
        weights: dict[str, float],
        method: Literal["rank", "standardized"],
    ) -> tuple[float, float, pl.DataFrame]:
        """Log one blend and return its NDCG, calculation time and predictions."""
        if set(weights) - set(run_ids):
            raise ValueError("Missing source run IDs")
        tracker = MlflowTracker(self._tracking_uri)
        tracker.start_run(self._experiment_name, ranking_run_name(day, "Ансамбль", label))
        try:
            start = perf_counter()
            result = self._blender.blend(predictions, weights, method)
            scores = self._comparison.query_scores(result)
            if scores.is_empty():
                raise ValueError("No queries with a positive target")
            metric = float(scores["ndcg"].to_numpy().mean())
            elapsed = perf_counter() - start
            tracker.log_params(
                {
                    "day": day,
                    "method": method,
                    "sources": json.dumps({k: run_ids[k] for k in weights}, ensure_ascii=False),
                    "weights": json.dumps(weights, ensure_ascii=False),
                }
            )
            tracker.log_metrics({"val_ndcg_at_10": metric, "blend_seconds": elapsed})
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "val_oof.parquet"
                result.write_parquet(path)
                tracker.log_artifact(path)
        except BaseException as error:
            try:
                tracker.end_run(failed=True)
            except Exception as tracking_error:
                error.add_note(f"Could not mark MLflow run as failed: {tracking_error}")
            raise
        tracker.end_run()
        return metric, elapsed, result
