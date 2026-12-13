import polars as pl
import pytest

from avito_ranker.features.clustering.cluster_feature_view import ClusterFeatureView


def test_clustering_requires_fit_and_produces_features_for_new_titles() -> None:
    view = ClusterFeatureView(k_list=(2,), n_components=2, max_features=100)
    train = pl.DataFrame({'title': ['красное колесо', 'синее колесо', 'игровая приставка']})
    with pytest.raises(RuntimeError, match='fitted'):
        view.transform(train)
    view.fit(train)
    transformed = view.transform(pl.DataFrame({'title': ['колесо новое', 'приставка']}))
    assert transformed.height == 2
    assert transformed['title_cluster_k2'].is_between(0, 1).all()
    assert transformed['title_dist_k2'].is_finite().all()


def test_invalid_cluster_counts_are_rejected() -> None:
    with pytest.raises(ValueError):
        ClusterFeatureView(k_list=(1,))
