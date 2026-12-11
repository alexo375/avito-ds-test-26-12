import mlflow
import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.optimize import minimize

from avito_ranker.core.ndcg_evaluator import NdcgEvaluator


class EnsembleAdapter:
    """Loads val_oof.parquet from MLflow runs and optimizes blend weights for NDCG@10."""

    def __init__(self, tracking_uri: str, run_ids: list[str], k: int = 10) -> None:
        self._tracking_uri = tracking_uri
        self._run_ids = run_ids
        self._evaluator = NdcgEvaluator(k=k)

    def load_oof_frames(self) -> tuple[pl.DataFrame, list[str]]:
        """Download and join val_oof.parquet artifacts from MLflow."""
        candidate_key = ["search_id", "item_id"]
        base_df: pl.DataFrame | None = None
        score_cols: list[str] = []

        for idx, run_id in enumerate(self._run_ids):
            local_path = mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path="val_oof.parquet", tracking_uri=self._tracking_uri
            )
            col_name = f"score_{idx}"
            score_cols.append(col_name)
            df = pl.read_parquet(local_path, columns=[*candidate_key, "target", "score"])
            df = df.sort(candidate_key).rename({"score": col_name})
            if df.is_empty() or df.select(candidate_key).n_unique() != df.height:
                raise ValueError(f"Run {run_id} must have one prediction per validation pair.")
            if df.select(pl.any_horizontal(pl.all().is_null()).any()).item():
                raise ValueError(f"Run {run_id} has null validation keys, targets, or scores.")
            if not df[col_name].is_finite().all():
                raise ValueError(f"Run {run_id} has non-finite validation scores.")
            if base_df is None:
                base_df = df
            else:
                if not base_df.select(candidate_key).equals(df.select(candidate_key)):
                    raise ValueError(f"Run {run_id} has a different set of validation pairs.")
                if not base_df["target"].equals(df["target"]):
                    raise ValueError(f"Run {run_id} has different validation targets.")
                base_df = base_df.with_columns(df[col_name])

        if base_df is None:
            raise ValueError("No run_ids provided to EnsembleAdapter.")
        return base_df, score_cols

    def optimize_weights(self, oof_df: pl.DataFrame, score_cols: list[str]) -> NDArray[np.float64]:
        """Optimize linear blend weights using Powell search on NDCG@10."""
        search_ids = oof_df["search_id"].to_numpy().astype(np.str_)
        item_ids = oof_df["item_id"].to_numpy().astype(np.str_)
        targets = oof_df["target"].to_numpy().astype(np.float64)
        preds_mat = oof_df.select(score_cols).to_numpy().astype(np.float64)

        def loss_fn(w: NDArray[np.float64]) -> float:
            blended = preds_mat @ w
            return -self._evaluator.evaluate(search_ids, item_ids, targets, blended)

        init_w = np.ones(len(score_cols), dtype=np.float64) / len(score_cols)
        res = minimize(loss_fn, init_w, method="Powell")
        return np.asarray(res.x, dtype=np.float64)
