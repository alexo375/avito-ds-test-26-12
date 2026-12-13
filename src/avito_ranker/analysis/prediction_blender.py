import math
from typing import Literal

import polars as pl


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
        reference = None
        terms = []
        for index, (name, weight) in enumerate(weights.items()):
            frame = predictions[name].select(*keys, "target", "score").sort(keys)
            if frame.is_empty() or frame.select(keys).n_unique() != frame.height:
                raise ValueError(f"{name}: candidate keys must be nonempty and unique")
            if (
                frame.null_count().row(0) != (0, 0, 0, 0)
                or not frame["score"].is_finite().all()
                or not frame["target"].is_finite().all()
            ):
                raise ValueError(f"{name}: missing or non-finite values")
            if reference is None:
                reference = frame.select(*keys, "target")
            elif not frame.select(*keys, "target").equals(reference.select(*keys, "target")):
                raise ValueError(f"{name}: candidate keys or labels differ")
            if method == "rank":
                expression = pl.col("score").rank(method="average").over("search_id")
                expression = (expression - 1) / (pl.len().over("search_id") - 1).clip(lower_bound=1)
            else:
                mean = pl.col("score").mean().over("search_id")
                std = pl.col("score").std(ddof=0).over("search_id")
                expression = pl.when(std > 0).then((pl.col("score") - mean) / std).otherwise(0.0)
            column = f"_score_{index}"
            reference = reference.with_columns(frame.select(expression.alias(column))[column])
            terms.append(pl.col(column) * (weight / total_weight))
        assert reference is not None
        return reference.select(*keys, "target", pl.sum_horizontal(terms).alias("score"))
