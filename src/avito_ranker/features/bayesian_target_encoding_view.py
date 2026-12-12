from typing import Self

import numpy as np
import polars as pl


class BayesianTargetEncodingView:
    """Smoothed Bayesian target encoding with leak-free OOF fit_transform by search_id."""

    _KEY_SPECS: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("cat", ("category",)),
        ("loc", ("location_id",)),
        ("cat_loc", ("category", "location_id")),
    )

    def __init__(self, smoothing: float = 20.0, n_folds: int = 5, seed: int = 42) -> None:
        self._smoothing = smoothing
        self._n_folds = n_folds
        self._seed = seed
        self._global_pos_prior: float = 0.0
        self._global_target_prior: float = 0.0
        self._tables: dict[str, pl.DataFrame] = {}

    @property
    def name(self) -> str:
        return "bayesian_te"

    @property
    def output_cols(self) -> list[str]:
        cols: list[str] = []
        for prefix, _ in self._KEY_SPECS:
            cols.extend([f"te_{prefix}_pos_rate", f"te_{prefix}_mean_target"])
        return cols

    def fit(self, df: pl.DataFrame) -> Self:
        """Fit full-train smoothed target encoding tables."""
        self._global_pos_prior = float((df["target"].to_numpy() > 0).mean())
        self._global_target_prior = float(df["target"].to_numpy().mean())
        self._tables = {
            prefix: self._compute_table(df, list(keys)) for prefix, keys in self._KEY_SPECS
        }
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Join fitted target encoding tables onto df, filling unseen keys with priors."""
        out = df
        for prefix, keys in self._KEY_SPECS:
            table = self._tables[prefix]
            out = out.join(table, on=list(keys), how="left").with_columns(
                pl.col(f"te_{prefix}_pos_rate").fill_null(self._global_pos_prior),
                pl.col(f"te_{prefix}_mean_target").fill_null(self._global_target_prior),
            )
        return out

    def fit_transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Fit full tables for inference while returning leak-free OOF encodings for train."""
        unique_searches = df.select("search_id").unique().sort("search_id")
        if unique_searches.height < 2:
            raise ValueError("Out-of-fold target encoding requires at least two searches")
        self.fit(df)
        n_folds = min(self._n_folds, unique_searches.height)
        rng = np.random.default_rng(self._seed)
        perm = rng.permutation(unique_searches.height)
        fold_ids = perm % n_folds
        search_folds = unique_searches.with_columns(pl.Series("_te_fold", fold_ids))
        staged = df.join(search_folds, on="search_id", how="left")

        fold_frames: list[pl.DataFrame] = []
        for fold in range(n_folds):
            oof_part = staged.filter(pl.col("_te_fold") == fold)
            train_part = staged.filter(pl.col("_te_fold") != fold)
            pos_prior = float((train_part["target"].to_numpy() > 0).mean())
            tgt_prior = float(train_part["target"].to_numpy().mean())

            for prefix, keys in self._KEY_SPECS:
                table = self._compute_table(train_part, list(keys), pos_prior, tgt_prior)
                oof_part = oof_part.join(table, on=list(keys), how="left").with_columns(
                    pl.col(f"te_{prefix}_pos_rate").fill_null(pos_prior),
                    pl.col(f"te_{prefix}_mean_target").fill_null(tgt_prior),
                )
            fold_frames.append(oof_part)

        return pl.concat(fold_frames).drop("_te_fold")

    def _compute_table(
        self,
        df: pl.DataFrame,
        keys: list[str],
        pos_prior: float | None = None,
        tgt_prior: float | None = None,
    ) -> pl.DataFrame:
        p_prior = self._global_pos_prior if pos_prior is None else pos_prior
        t_prior = self._global_target_prior if tgt_prior is None else tgt_prior
        alpha = self._smoothing
        prefix = next(p for p, k in self._KEY_SPECS if list(k) == keys)

        return df.group_by(keys).agg(
            (((pl.col("target") > 0).sum() + alpha * p_prior) / (pl.len() + alpha)).alias(
                f"te_{prefix}_pos_rate"
            ),
            ((pl.col("target").sum() + alpha * t_prior) / (pl.len() + alpha)).alias(
                f"te_{prefix}_mean_target"
            ),
        )
