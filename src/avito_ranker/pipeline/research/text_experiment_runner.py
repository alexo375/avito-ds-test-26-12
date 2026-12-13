from pathlib import Path

import polars as pl

from avito_ranker.core.experiment_config import ConfigLoader, ExperimentConfig
from avito_ranker.data.polars_data_loader import PolarsDataLoader
from avito_ranker.pipeline.research.tabular_experiment_runner import TabularExperimentRunner
from avito_ranker.tracking.run_naming import ranking_run_name


class TextExperimentRunner:
    """Build and track text feature comparisons using saved champion configurations."""

    def __init__(
        self, config_dir: Path, experiment_name: str = "avito-search-text-features"
    ) -> None:
        self._config_dir = config_dir
        self._experiment_name = experiment_name
        self._runner = TabularExperimentRunner(config_dir, seed=42)

    def config(self, model: str, day: int, variant: str) -> ExperimentConfig:
        """Load a champion and select a feature variant for the specified validation day."""
        config = ConfigLoader.load(self._config_dir / "champions" / f"{model}.yaml")
        variants = {
            "baseline": (set(), [], "базовый набор"),
            "no_text": ({"text_stats", "tfidf_sim"}, [], "без текста"),
            "no_tfidf": ({"tfidf_sim"}, [], "без TF-IDF"),
            "normalized": (set(), ["normalized_text"], "нормализация"),
            "numbers": (set(), ["number_match"], "совпадение чисел"),
            "combined": (set(), ["normalized_text", "number_match"], "нормализация + числа"),
        }
        if variant not in variants:
            raise ValueError(f"Unknown text feature variant: {variant}")
        remove, add, variant_label = variants[variant]
        config.features.views = [view for view in config.features.views if view not in remove] + add
        config.split.end_day = day
        config.tracking.enabled = True
        config.tracking.experiment_name = self._experiment_name
        model_labels = {"catboost": "CatBoost", "lightgbm": "LightGBM", "xgboost": "XGBoost"}
        config.tracking.run_name = ranking_run_name(day, model_labels[model], variant_label)
        config.use_validation_for_fit = False
        config.generate_submission = False
        return config

    def run(
        self, config: ExperimentConfig, loader: PolarsDataLoader
    ) -> tuple[float, float, pl.DataFrame]:
        """Run a tracked experiment and return its score, duration, and predictions."""
        return self._runner.run(config, loader)
