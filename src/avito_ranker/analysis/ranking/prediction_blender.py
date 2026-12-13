import math
from typing import Literal

import polars as pl

from avito_ranker.analysis.ranking.candidate_scores import aligned_candidate_scores, fractional_rank


class PredictionBlender:
    """Blend aligned validation predictions using within-query ranks or standardized scores."""

    def blend(
        self,
        predictions: dict[str, pl.DataFrame],
        weights: dict[str, float],
        method: Literal["rank", "standardized"],
    ) -> pl.DataFrame:
        """Return candidate scores; reject missing models, invalid weights and mismatched inputs."""
        if method not in ("rank", "standardized"):
            raise ValueError(f"Unknown blending method: {method}")
        if not weights or set(weights) - set(predictions):
            raise ValueError("Every weighted model must have predictions")
        total_weight = sum(weights.values())
        if (
            any(not math.isfinite(w) or w < 0 for w in weights.values())
            or not math.isfinite(total_weight)
            or total_weight <= 0
        ):
            raise ValueError("Weights must be finite, non-negative and sum to a positive value")
        keys = ["search_id", "item_id"]
        reference: pl.DataFrame | None = None
        terms = []
        for index, (name, weight) in enumerate(weights.items()):
            keys_and_targets = None if reference is None else reference.select(*keys, "target")
            frame = aligned_candidate_scores(name, predictions[name], keys_and_targets)
            if reference is None:
                reference = frame.select(*keys, "target")
            if method == "rank":
                expression = fractional_rank()
            else:
                mean = pl.col("score").mean().over("search_id")
                std = pl.col("score").std(ddof=0).over("search_id")
                expression = pl.when(std > 0).then((pl.col("score") - mean) / std).otherwise(0.0)
            column = f"_score_{index}"
            reference = reference.with_columns(frame.select(expression.alias(column))[column])
            terms.append(pl.col(column) * (weight / total_weight))
        assert reference is not None
        return reference.select(*keys, "target", pl.sum_horizontal(terms).alias("score"))
