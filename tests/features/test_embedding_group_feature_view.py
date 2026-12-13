import polars as pl
import pytest

from avito_ranker.features.embeddings.embedding_group_feature_view import EmbeddingGroupFeatureView


def test_group_similarity_features_respect_query_boundaries_and_ties() -> None:
    view = EmbeddingGroupFeatureView('org/model-name')
    frame = pl.DataFrame({'search_id': ['a', 'a', 'b'], 'emb_model_name_cos': [0.2, 0.8, 0.5]})
    result = view.transform(frame)
    rank, mean, maximum = view.output_cols
    assert result[rank].to_list() == pytest.approx([1.0, 0.5, 1.0])
    assert result[mean].to_list() == pytest.approx([-0.3, 0.3, 0.0])
    assert result[maximum].to_list() == pytest.approx([-0.6, 0.0, 0.0])
