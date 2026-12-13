import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import dotenv_values
from pydantic import BaseModel, Field


class DataConfig(BaseModel):
    """Paths to raw datasets and submission template."""

    train_path: Path
    test_path: Path
    sample_submission_path: Path
    cache_dir: Path = Path("data/cache")


class SplitConfig(BaseModel):
    """Temporal split and search-level sampling configuration."""

    val_days: int = Field(ge=1)
    sample_fraction: float = Field(default=1.0, gt=0.0, le=1.0)
    filter_zero_train_groups: bool = True
    seed: int = 42
    end_day: int | None = None


class FeatureConfig(BaseModel):
    """Feature columns and active FeatureView names."""

    numeric_cols: list[str]
    categorical_cols: list[str] = Field(default_factory=list)
    views: list[str] = Field(default_factory=list)
    te_smoothing: float = Field(default=20.0, gt=0.0)
    te_folds: int = Field(default=5, ge=2)
    cluster_k_list: list[int] = Field(default_factory=lambda: [3, 8], min_length=1)
    cluster_n_components: int = Field(default=32, ge=1)
    cluster_max_features: int = Field(default=30000, ge=1)
    embedder_model: str = "intfloat/multilingual-e5-small"
    embedder_batch_size: int = Field(default=128, ge=1)
    embedder_revision: str | None = None
    embedder_device: str = "cuda"
    embedder_query_prefix: str | None = None
    embedder_title_prefix: str | None = None
    embedder_chunk_rows: int = Field(default=4096, ge=1)


class MetricConfig(BaseModel):
    """Evaluation metric configuration."""

    name: Literal["ndcg"] = "ndcg"
    k: int = Field(default=10, ge=1)
    mlflow_key: str = "val_ndcg_at_10"


class ModelConfig(BaseModel):
    """Adapter selection and model hyperparameters."""

    adapter: str
    params: dict[str, Any] = Field(default_factory=dict)


class TrackingConfig(BaseModel):
    """Experiment tracking configuration."""

    enabled: bool = True
    tracking_uri: str = "http://localhost:5000"
    experiment_name: str = "avito-search-ranking"
    run_name: str | None = None


class ExperimentConfig(BaseModel):
    """Top-level experiment configuration."""

    data: DataConfig
    split: SplitConfig
    features: FeatureConfig
    metric: MetricConfig = Field(default_factory=MetricConfig)
    model: ModelConfig
    tracking: TrackingConfig
    use_validation_for_fit: bool = True
    generate_submission: bool = False
    fit_full_train: bool = False


class ConfigLoader:
    """Loads and validates ExperimentConfig from a YAML file."""

    @staticmethod
    def project_dir(path: Path) -> Path:
        """Return the parent of the configs directory containing a configuration file."""
        for parent in path.resolve().parents:
            if parent.name == "configs":
                return parent.parent
        raise ValueError(f"Configuration must be inside a configs directory: {path}")

    @staticmethod
    def load(path: Path) -> ExperimentConfig:
        """Read YAML at path and return validated ExperimentConfig."""
        with path.open("r", encoding="utf-8") as file:
            raw = yaml.safe_load(file)
        config = ExperimentConfig.model_validate(raw)
        project_dir = ConfigLoader.project_dir(path)
        for field in ("train_path", "test_path", "sample_submission_path", "cache_dir"):
            setattr(config.data, field, project_dir / getattr(config.data, field))
        dotenv_path = project_dir / ".env"
        file_uri = dotenv_values(dotenv_path).get("MLFLOW_TRACKING_URI")
        config.tracking.tracking_uri = (
            os.getenv("MLFLOW_TRACKING_URI") or file_uri or config.tracking.tracking_uri
        )
        return config
