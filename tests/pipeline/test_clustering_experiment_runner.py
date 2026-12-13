from pathlib import Path

import pytest

from avito_ranker.pipeline.research.clustering_experiment_runner import ClusteringExperimentRunner


def test_variants_keep_base_model_and_separate_tracking() -> None:
    root = Path(__file__).resolve().parents[2]
    runner = ClusteringExperimentRunner(root / "configs")
    baseline = runner.config(3)
    clustered = runner.config(3, 8)
    assert clustered.model == baseline.model
    assert clustered.features.views == [*baseline.features.views, "cluster"]
    assert clustered.features.cluster_k_list == [8]
    assert clustered.tracking.experiment_name == "avito-search-clustering"
    assert clustered.split.end_day == 3
    assert not clustered.use_validation_for_fit
    with pytest.raises(ValueError, match="Cluster count"):
        runner.config(3, 1)


def test_embedding_clusters_use_pinned_encoder_and_matched_model() -> None:
    root = Path(__file__).resolve().parents[2]
    runner = ClusteringExperimentRunner(root / "configs")
    baseline = runner.config(3)
    config = runner.config(3, 5, embedding_model="bge")
    assert config.model == baseline.model
    assert config.features.views[-1] == "embedding_cluster"
    assert config.features.embedder_revision
    assert config.features.embedder_title_prefix == ""
    with pytest.raises(ValueError, match="requires a cluster count"):
        runner.config(3, embedding_model="bge")
