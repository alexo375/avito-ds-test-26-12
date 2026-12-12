from pathlib import Path

from avito_ranker.core.experiment_config import ConfigLoader
from avito_ranker.features.feature_store import FeatureStore


def test_learned_models_use_the_same_feature_columns() -> None:
    columns = {}
    for name in ("ridge", "logistic_regression", "lightgbm", "catboost", "xgboost"):
        config = ConfigLoader.load(Path("configs/baselines") / f"{name}.yaml")
        columns[name] = FeatureStore(
            config.features, seed=config.split.seed, cache_dir=config.data.cache_dir
        ).feature_cols
    assert len(columns["catboost"]) == 65
    assert all(value == columns["catboost"] for value in columns.values())
    pctr = ConfigLoader.load(Path("configs/baselines/pctr.yaml"))
    assert FeatureStore(pctr.features).feature_cols == ["pctr"]
