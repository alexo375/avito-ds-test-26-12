import numpy as np

from avito_ranker.adapters.baselines.logistic_ranker_adapter import LogisticRankerAdapter
from avito_ranker.adapters.trees.catboost_ranker_adapter import CatBoostRankerAdapter
from avito_ranker.adapters.trees.lgbm_ranker_adapter import LgbRankerAdapter
from avito_ranker.adapters.trees.xgb_ranker_adapter import XgbRankerAdapter
from avito_ranker.core.interfaces import ExperimentAdapter


def test_ranker_adapters_fit_and_predict_smoke() -> None:
    rng = np.random.default_rng(42)
    x_train = rng.normal(size=(40, 4))
    y_train = np.array([3, 1, 0, 0] * 10, dtype=np.float64)
    train_groups = np.array([4] * 10, dtype=np.int64)

    x_val = rng.normal(size=(16, 4))
    y_val = np.array([3, 0, 1, 0] * 4, dtype=np.float64)
    val_groups = np.array([4] * 4, dtype=np.int64)

    adapters: list[ExperimentAdapter] = [
        LogisticRankerAdapter(),
        LgbRankerAdapter({"n_estimators": 10, "min_child_samples": 2}),
        CatBoostRankerAdapter({"iterations": 10, "verbose": 0}),
        XgbRankerAdapter({"n_estimators": 10}),
    ]
    for adapter in adapters:
        adapter.fit(x_train, y_train, train_groups, x_val, y_val, val_groups)
        preds = adapter.predict(x_val)
        assert preds.shape == (16,)
        assert np.all(np.isfinite(preds))


def test_xgboost_fits_without_a_validation_set() -> None:
    features = np.array([[0.9], [0.2], [0.4], [0.1]])
    targets = np.array([3.0, 0.0, 1.0, 0.0])
    groups = np.array([2, 2], dtype=np.int64)
    adapter = XgbRankerAdapter({"n_estimators": 2})

    adapter.fit(features, targets, groups)

    assert adapter.predict(features).shape == (4,)
