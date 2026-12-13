import polars as pl

from avito_ranker.adapters.adapter_factory import AdapterFactory
from avito_ranker.core.experiment_config import ExperimentConfig
from avito_ranker.data.frame_data_loader import FrameDataLoader
from avito_ranker.data.polars_data_loader import PolarsDataLoader
from avito_ranker.data.time_group_splitter import TimeGroupSplitter
from avito_ranker.pipeline.experiments.experiment_pipeline import ExperimentPipeline
from avito_ranker.tracking.mlflow_tracker import MlflowTracker
from avito_ranker.tracking.null_tracker import NullTracker


class TemporalScoreGenerator:
    """Create candidate scores using models trained only on earlier days."""

    def __init__(self, config: ExperimentConfig) -> None:
        self._config = config

    def generate(self) -> pl.DataFrame:
        """Return sampled candidates from day 1 onward with out-of-time scores."""
        config = self._config
        raw = PolarsDataLoader().load_frame(config.data.train_path)
        if config.split.end_day is not None:
            raw = raw.filter(pl.col("day") <= config.split.end_day)
        sample = TimeGroupSplitter(
            val_days=1, sample_fraction=config.split.sample_fraction, seed=config.split.seed
        ).sample_searches(raw)
        days = sorted(sample["day"].unique().to_list())
        if len(days) < 2 or any(b != a + 1 for a, b in zip(days, days[1:], strict=False)):
            raise ValueError("Temporal score generation requires consecutive days.")

        predictions = []
        for day in days[1:]:
            fold_config = config.model_copy(deep=True)
            fold_config.split.end_day = day
            fold_config.fit_full_train = False
            fold_config.split.val_days = 1
            fold_config.split.sample_fraction = 1.0
            fold_config.use_validation_for_fit = False
            fold_config.generate_submission = False
            fold_config.tracking.run_name = f"CatBoost для MLP, день {day}"
            tracker = (
                MlflowTracker(fold_config.tracking.tracking_uri)
                if fold_config.tracking.enabled
                else NullTracker()
            )
            pipeline = ExperimentPipeline(
                fold_config,
                AdapterFactory.create(fold_config.model),
                tracker,
                loader=FrameDataLoader(sample.filter(pl.col("day") <= day)),
            )
            pipeline.run()
            predictions.append(
                pipeline.validation_predictions.select(
                    "search_id", "item_id", pl.col("score").alias("catboost_score")
                )
            )

        scores = pl.concat(predictions)
        if scores.select("search_id", "item_id").n_unique() != scores.height:
            raise ValueError("Duplicate candidate keys in temporal predictions.")
        result = sample.filter(pl.col("day") > days[0]).join(
            scores, on=["search_id", "item_id"], how="left", validate="1:1"
        )
        if result["catboost_score"].null_count() > 0:
            raise ValueError("Temporal predictions do not cover every candidate.")
        return result
