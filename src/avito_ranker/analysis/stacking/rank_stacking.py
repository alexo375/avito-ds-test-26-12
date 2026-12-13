import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from avito_ranker.analysis.ranking.candidate_scores import aligned_candidate_scores, fractional_rank


class RankStacking:
    """Pointwise logistic stacker of within-search ranks from aligned models."""

    def __init__(self, models: list[str], *, c: float = 1.0, seed: int = 42) -> None:
        if not models or len(set(models)) != len(models):
            raise ValueError("Model names must be nonempty and unique")
        self.models = models
        self._model = make_pipeline(
            StandardScaler(), LogisticRegression(C=c, max_iter=500, random_state=seed)
        )

    def features(self, predictions: dict[str, pl.DataFrame]) -> pl.DataFrame:
        """Align candidates and compute fractional ranks, with higher scores ranked higher."""
        if set(predictions) != set(self.models):
            raise ValueError("Predictions must match the configured models")
        keys = ["search_id", "item_id", "target"]
        reference = aligned_candidate_scores(self.models[0], predictions[self.models[0]])
        candidates = reference.select(keys)
        columns = [reference.select(fractional_rank().alias("rank_0"))]
        for index, name in enumerate(self.models[1:], start=1):
            frame = aligned_candidate_scores(name, predictions[name], candidates)
            columns.append(frame.select(fractional_rank().alias(f"rank_{index}")))
        return pl.concat([candidates, *columns], how="horizontal")

    def fit(self, predictions: dict[str, pl.DataFrame]) -> None:
        """Fit binary action prediction, weighting positive examples by target strength."""
        frame = self.features(predictions)
        y = frame["target"].to_numpy()
        if not np.isin(y, [0, 1, 3]).all():
            raise ValueError("Expected targets 0, 1 or 3")
        self._model.fit(
            frame.select(pl.exclude("search_id", "item_id", "target")).to_numpy(),
            (y > 0).astype(np.int32),
            logisticregression__sample_weight=np.maximum(y, 1),
        )

    def predict(self, predictions: dict[str, pl.DataFrame]) -> pl.DataFrame:
        """Predict scores for all candidates while retaining keys and targets."""
        frame = self.features(predictions)
        values = frame.select(pl.exclude("search_id", "item_id", "target")).to_numpy()
        return frame.select("search_id", "item_id", "target").with_columns(
            pl.Series("score", self._model.predict_proba(values)[:, 1])
        )

    def coefficients(self) -> dict[str, float]:
        """Return logistic coefficients for standardized rank inputs."""
        return dict(zip(self.models, self._model[-1].coef_[0].tolist(), strict=True))
