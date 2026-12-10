from pathlib import Path
from typing import Any

import yaml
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
    seed: int = 42


class FeatureConfig(BaseModel):
    """Feature columns and active extractors."""

    numeric_cols: list[str]
    categorical_cols: list[str] = Field(default_factory=list)
    extractors: list[str] = Field(default_factory=list)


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
    model: ModelConfig
    tracking: TrackingConfig
    generate_submission: bool = False


class ConfigLoader:
    """Loads and validates ExperimentConfig from a YAML file."""

    @staticmethod
    def load(path: Path) -> ExperimentConfig:
        """Read YAML at path and return validated ExperimentConfig."""
        with path.open("r", encoding="utf-8") as file:
            raw = yaml.safe_load(file)
        return ExperimentConfig.model_validate(raw)
