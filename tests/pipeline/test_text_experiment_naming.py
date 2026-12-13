from pathlib import Path

import pytest

from avito_ranker.pipeline.research.text_experiment_runner import TextExperimentRunner


@pytest.mark.parametrize(
    ("model", "variant", "expected"),
    [
        ("catboost", "baseline", "День 3 · CatBoost · базовый набор"),
        ("catboost", "no_text", "День 3 · CatBoost · без текста"),
        ("catboost", "no_tfidf", "День 3 · CatBoost · без TF-IDF"),
        ("catboost", "normalized", "День 3 · CatBoost · нормализация"),
        ("catboost", "numbers", "День 3 · CatBoost · совпадение чисел"),
        ("lightgbm", "combined", "День 3 · LightGBM · нормализация + числа"),
    ],
)
def test_text_experiment_run_names(model: str, variant: str, expected: str) -> None:
    runner = TextExperimentRunner(Path(__file__).resolve().parents[2] / "configs")
    config = runner.config(model, day=3, variant=variant)
    assert config.tracking.experiment_name == "avito-search-text-features"
    assert config.tracking.run_name == expected


def test_text_variants_keep_champion_configuration_and_change_only_specified_views() -> None:
    runner = TextExperimentRunner(Path(__file__).resolve().parents[2] / "configs")
    base = runner.config("catboost", day=4, variant="baseline")
    no_text = runner.config("catboost", day=4, variant="no_text")
    no_tfidf = runner.config("catboost", day=4, variant="no_tfidf")
    combined = runner.config("catboost", day=4, variant="combined")
    assert set(base.features.views) - set(no_text.features.views) == {"text_stats", "tfidf_sim"}
    assert set(base.features.views) - set(no_tfidf.features.views) == {"tfidf_sim"}
    assert set(combined.features.views) - set(base.features.views) == {
        "normalized_text",
        "number_match",
    }
    assert all(config.model == base.model for config in (no_text, no_tfidf, combined))
    assert all(config.split.end_day == 4 for config in (base, no_text, no_tfidf, combined))
    assert all(not config.use_validation_for_fit for config in (base, no_text, no_tfidf, combined))
