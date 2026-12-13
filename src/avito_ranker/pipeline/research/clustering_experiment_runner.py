from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from avito_ranker.core.experiment_config import ConfigLoader, ExperimentConfig
from avito_ranker.tracking.run_naming import ranking_run_name


class EmbeddingProbeSettings(BaseModel):
    model: str
    sample_size: int = Field(ge=2)
    output_path: Path


class EmbeddingTrainingSettings(BaseModel):
    model: str
    chunk_size: int = Field(ge=1)


class ClusteringSettings(BaseModel):
    base_config: str
    experiment_name: str
    n_components: int = Field(ge=1)
    max_features: int = Field(ge=1)
    embedding_probe: EmbeddingProbeSettings
    embedding_training: EmbeddingTrainingSettings


class ClusteringExperimentRunner:
    """Build matched CatBoost configurations for lexical clustering experiments."""

    def __init__(self, config_dir: Path) -> None:
        self._config_dir = config_dir.resolve()
        self.settings = ClusteringSettings.model_validate(
            yaml.safe_load((self._config_dir / "clustering" / "research.yaml").read_text())
        )
        self._base_path = (self._config_dir / self.settings.base_config).resolve()
        if not self._base_path.is_relative_to(self._config_dir):
            raise ValueError("Base config must be inside configs")

    def config(
        self, day: int, cluster_count: int | None = None, *, embedding_model: str | None = None
    ) -> ExperimentConfig:
        """Create a fixed-iteration configuration with an optional clustering view."""
        config = ConfigLoader.load(self._base_path)
        config.split.end_day = day
        config.tracking.enabled = True
        config.tracking.experiment_name = self.settings.experiment_name
        label = "базовый набор"
        if cluster_count is not None:
            if cluster_count < 2:
                raise ValueError("Cluster count must be at least two")
            label = f"кластеры k={cluster_count}"
            if embedding_model is not None:
                from avito_ranker.pipeline.research.embedding_experiment_runner import (
                    EmbeddingExperimentRunner,
                )

                encoder = EmbeddingExperimentRunner(self._config_dir).settings.models[
                    embedding_model
                ]
                config.features.views.append("embedding_cluster")
                config.features.embedder_model = encoder.name
                config.features.embedder_revision = encoder.revision
                config.features.embedder_title_prefix = encoder.title_prefix
                label = f"{encoder.label} · {label}"
            else:
                config.features.views.append("cluster")
            config.features.cluster_k_list = [cluster_count]
            config.features.cluster_n_components = self.settings.n_components
            config.features.cluster_max_features = self.settings.max_features
        if embedding_model is not None and cluster_count is None:
            raise ValueError("Embedding clustering requires a cluster count")
        config.tracking.run_name = ranking_run_name(day, "CatBoost", label)
        config.use_validation_for_fit = False
        config.generate_submission = False
        return config
