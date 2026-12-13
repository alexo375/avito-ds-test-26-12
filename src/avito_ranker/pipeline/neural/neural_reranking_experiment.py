from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import polars as pl
import yaml

from avito_ranker.analysis.ranking.ranking_comparison import RankingComparison
from avito_ranker.pipeline.neural.fixed_reranker_evaluation import FixedRerankerEvaluation
from avito_ranker.pipeline.neural.top_k_reranker_study import TopKRerankerStudy
from avito_ranker.tracking.mlflow_tracker import MlflowTracker


class NeuralRerankingExperiment:
    """Run and track ListNet studies and fixed-epoch validation."""

    def __init__(
        self, settings_path: Path, comparison: RankingComparison, tracker: MlflowTracker
    ) -> None:
        self.settings_path = settings_path
        self.settings = yaml.safe_load(settings_path.read_text())
        self.comparison = comparison
        self.tracker = tracker

    def study(
        self, train: pl.DataFrame, valid: pl.DataFrame, raw: pl.DataFrame,
        *, mlp_weight: float, run_name: str, sources: dict[str, str], baseline_ndcg: float,
    ) -> tuple[pl.DataFrame, pl.DataFrame, int]:
        with self.tracker.run("avito-search-neural-reranking", run_name):
            self._log_params(sources, mlp_weight)
            study = TopKRerankerStudy(self.settings, self.comparison, mlp_weight=mlp_weight)
            history, predictions, epoch = study.run(train, valid, raw)
            self.tracker.log_params({"best_epoch": epoch})
            self.tracker.log_metrics({"baseline_ndcg": baseline_ndcg})
            self._log_results(history, predictions)
        return history, predictions, epoch

    def evaluate(
        self, train: pl.DataFrame, valid: pl.DataFrame, raw: pl.DataFrame,
        *, mlp_weight: float, run_name: str, sources: dict[str, str], baseline: str,
    ) -> tuple[pl.DataFrame, pl.DataFrame]:
        with self.tracker.run("avito-search-neural-reranking", run_name):
            self._log_params(sources, mlp_weight)
            evaluation = FixedRerankerEvaluation(self.settings, self.comparison)
            history, predictions, report = evaluation.run(train, valid, raw, mlp_weight=mlp_weight)
            for label, score in report.select("модель", "NDCG@10").iter_rows():
                key = "baseline_ndcg" if label == baseline else "reranker_ndcg"
                self.tracker.log_metrics({key: score})
            self._log_results(history, predictions)
        return history, report

    def _log_params(self, sources: dict[str, str], weight: float) -> None:
        params: dict[str, Any] = {
            **sources,
            "depth": self.settings["depth"],
            "mlp_weight": weight,
            **self.settings["model"]["params"],
        }
        self.tracker.log_params(params)

    def _log_results(self, history: pl.DataFrame, predictions: pl.DataFrame) -> None:
        for row in history.iter_rows(named=True):
            step = int(row.pop("epoch"))
            self.tracker.log_metrics(row, step=step)
        self.tracker.log_artifact(self.settings_path)
        with TemporaryDirectory() as directory:
            curve_path = Path(directory) / "learning_curve.csv"
            predictions_path = Path(directory) / "val_oof.parquet"
            history.write_csv(curve_path)
            predictions.write_parquet(predictions_path)
            self.tracker.log_artifact(curve_path)
            self.tracker.log_artifact(predictions_path)
