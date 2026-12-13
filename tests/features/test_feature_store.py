import polars as pl
import pytest

from avito_ranker.core.experiment_config import FeatureConfig
from avito_ranker.features.feature_store import FeatureStore
from avito_ranker.features.tabular.bayesian_target_encoding_view import BayesianTargetEncodingView


def _make_sample_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "search_id": ["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"],
            "item_id": ["i1", "i2", "i3", "i4", "i5", "i6", "i7", "i8"],
            "day": [1, 1, 1, 1, 2, 2, 2, 2],
            "pctr": [0.8, 0.2, 0.9, 0.1, 0.7, 0.3, 0.6, 0.4],
            "price": [100.0, 200.0, 150.0, 300.0, 120.0, 250.0, 110.0, 220.0],
            "item_age_days": [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0],
            "category": [10, 10, 20, 20, 10, 20, 10, 20],
            "location_id": [1, 1, 2, 2, 1, 2, 1, 2],
            "query": ["iphone", "iphone", "sofa", "sofa", "bike", "bike", "desk", "desk"],
            "title": [
                "iphone 15",
                "case [скрыто]",
                "sofa bed",
                "chair",
                "mountain bike",
                "scooter",
                "wood desk",
                "table",
            ],
            "user_views_7d": [10.0, 10.0, 5.0, 5.0, 8.0, 8.0, 4.0, 4.0],
            "user_item_views_7d": [1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0],
            "user_logcat_views_7d": [4.0, 4.0, 2.0, 2.0, 3.0, 3.0, 1.0, 1.0],
            "user_logcat_view_share_7d": [0.4, 0.4, 0.4, 0.4, 0.375, 0.375, 0.25, 0.25],
            "user_item_hours_since_view": [1.5, None, None, None, 2.0, None, None, None],
            "user_logcat_hours_since_view": [5.0, 5.0, None, None, 3.0, 3.0, None, None],
            "target": [3, 0, 1, 0, 3, 0, 0, 1],
        }
    )


def test_feature_store_generates_all_configured_columns() -> None:
    df = _make_sample_df()
    cfg = FeatureConfig(
        numeric_cols=["pctr", "price"],
        categorical_cols=["category", "location_id"],
        views=[
            "search_group",
            "text_stats",
            "tfidf_sim",
            "user_history",
            "category_price",
            "cluster",
            "bayesian_te",
        ],
        te_folds=2,
    )
    store = FeatureStore(cfg, seed=42)
    train_out = store.fit_transform(df)
    val_out = store.transform(df.drop("target"))

    for col in store.feature_cols:
        assert col in train_out.columns
        assert col in val_out.columns


def test_bayesian_te_oof_has_no_self_leakage() -> None:
    df = pl.DataFrame(
        {
            "search_id": ["s1", "s2"],
            "category": [10, 10],
            "location_id": [1, 1],
            "target": [3, 0],
        }
    )
    te = BayesianTargetEncodingView(smoothing=1.0, n_folds=2, seed=0)
    out = te.fit_transform(df).sort("search_id")
    # In 2-fold OOF with 2 searches, s1 (target=3) is encoded using only s2 (target=0) -> 0.0
    assert out["te_cat_pos_rate"][0] == pytest.approx(0.0)


def test_bayesian_te_rejects_a_single_search() -> None:
    df = pl.DataFrame(
        {"search_id": ["s1", "s1"], "category": [10, 10], "location_id": [1, 1], "target": [3, 0]}
    )
    with pytest.raises(ValueError, match="at least two searches"):
        BayesianTargetEncodingView().fit_transform(df)
