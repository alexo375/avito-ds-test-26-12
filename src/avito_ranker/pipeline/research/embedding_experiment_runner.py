import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import yaml
from mlflow import MlflowClient
from pydantic import BaseModel, Field

from avito_ranker.core.experiment_config import ConfigLoader, ExperimentConfig
from avito_ranker.core.runtime_versions import runtime_versions
from avito_ranker.core.source_fingerprint import source_fingerprint
from avito_ranker.data.frame_fingerprint import frame_fingerprint
from avito_ranker.data.polars_data_loader import PolarsDataLoader
from avito_ranker.pipeline.research.tabular_experiment_runner import TabularExperimentRunner
from avito_ranker.tracking.run_naming import ranking_run_name


class EmbeddingModelSettings(BaseModel):
    """Pinned encoder and inference settings."""

    name: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    label: str
    batch_size: int = Field(ge=1)
    query_prefix: str
    title_prefix: str


class EmbeddingResearchSettings(BaseModel):
    """Settings shared across embedding research runs."""

    base_config: str
    experiment_name: str
    cache_subdir: str
    chunk_rows: int = Field(ge=1)
    device: str
    models: dict[str, EmbeddingModelSettings]


class EmbeddingExperimentRunner:
    """Compare pretrained query-title embeddings using a saved CatBoost configuration."""

    def __init__(self, config_dir: Path) -> None:
        self._config_dir = config_dir.resolve()
        settings_path = self._config_dir / "embeddings" / "research.yaml"
        self.settings = EmbeddingResearchSettings.model_validate(
            yaml.safe_load(settings_path.read_text(encoding="utf-8"))
        )
        labels = [model.label for model in self.settings.models.values()]
        if (
            not labels
            or any(not label for label in labels)
            or len(set(labels)) != len(labels)
            or "Базовый набор" in labels
        ):
            raise ValueError("Embedding model labels must be nonempty and unique")
        base_path = (self._config_dir / self.settings.base_config).resolve()
        if not base_path.is_relative_to(self._config_dir):
            raise ValueError("Embedding base config must be inside configs/")
        if self.settings.cache_subdir in {".", ".."} or (
            Path(self.settings.cache_subdir).name != self.settings.cache_subdir
        ):
            raise ValueError("Embedding cache_subdir must be a single directory name")
        self._base_path = base_path
        self._runner = TabularExperimentRunner(config_dir, seed=42)

    def config(
        self, day: int, model: str | None = None, *, group_features: bool = False
    ) -> ExperimentConfig:
        """Load the champion and select the validation day and optional encoder."""
        if model is not None and model not in self.settings.models:
            raise ValueError(f"Unknown embedding model: {model}")
        config = ConfigLoader.load(self._base_path)
        config.data.cache_dir = config.data.cache_dir / self.settings.cache_subdir
        config.split.end_day = day
        config.tracking.enabled = True
        config.tracking.experiment_name = self.settings.experiment_name
        label = "базовый набор"
        if model is not None:
            settings = self.settings.models[model]
            label = settings.label
            config.features.views.append("embedder")
            config.features.embedder_model = settings.name
            config.features.embedder_revision = settings.revision
            config.features.embedder_batch_size = settings.batch_size
            config.features.embedder_query_prefix = settings.query_prefix
            config.features.embedder_title_prefix = settings.title_prefix
            config.features.embedder_chunk_rows = self.settings.chunk_rows
            config.features.embedder_device = self.settings.device
        if group_features:
            if model is None:
                raise ValueError("Group features require an embedding model")
            config.features.views.append("embedding_group")
            label += " · признаки выдачи"
        config.tracking.run_name = ranking_run_name(day, "CatBoost", label)
        config.use_validation_for_fit = False
        config.generate_submission = False
        return config

    def run(
        self, config: ExperimentConfig, loader: PolarsDataLoader
    ) -> tuple[float, float, pl.DataFrame]:
        """Train the ranker and return the score, duration and validation predictions."""
        result = self._runner.run(config, loader)
        if self._runner.last_run_id is None:
            raise RuntimeError("The completed embedding experiment has no MLflow run ID")
        print(f"MLflow run_id: {self._runner.last_run_id}", flush=True)
        return result

    @property
    def last_run_id(self) -> str | None:
        """Return the ID of the last successful tracked run."""
        return self._runner.last_run_id

    def restore(
        self,
        day: int,
        run_ids: dict[str, str],
        frame: pl.DataFrame,
        *,
        allow_code_mismatch: bool = False,
    ) -> dict[str, tuple[float, float, pl.DataFrame]]:
        """Load explicit finished runs after validating their experiment configuration."""
        labels: dict[str, tuple[str | None, bool]] = {"Базовый набор": (None, False)}
        for key, settings in self.settings.models.items():
            if settings.label in labels:
                raise ValueError(f"Duplicate embedding label: {settings.label}")
            labels[settings.label] = (key, False)
            labels[f"{settings.label} · признаки выдачи"] = (key, True)
        if set(run_ids) - set(labels):
            raise ValueError(f"Unknown result labels: {set(run_ids) - set(labels)}")
        client = MlflowClient(tracking_uri=self.config(day).tracking.tracking_uri)
        experiment = client.get_experiment_by_name(self.settings.experiment_name)
        if experiment is None:
            raise ValueError(f"MLflow experiment not found: {self.settings.experiment_name}")
        data_fingerprint = frame_fingerprint(frame)
        code_fingerprint = source_fingerprint(Path(__file__).resolve().parents[2])
        results = {}
        for label, run_id in run_ids.items():
            model_key, group_features = labels[label]
            expected = self.config(day, model_key, group_features=group_features)
            run = client.get_run(run_id)
            if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
                raise ValueError(f"Run {run_id} is unfinished or belongs to another experiment")
            if run.data.params.get("training_data_fingerprint") != data_fingerprint:
                raise ValueError(f"Run {run_id} was produced with different training data")
            if run.data.params.get("source_code_fingerprint") != code_fingerprint:
                if not allow_code_mismatch:
                    raise ValueError(f"Run {run_id} was produced with different source code")
                print(f"Warning: restoring {run_id} with different source code", flush=True)
            with TemporaryDirectory() as tmp:
                config_path = client.download_artifacts(run_id, "experiment_config.json", tmp)
                actual = ExperimentConfig.model_validate_json(Path(config_path).read_text())
                if any(
                    getattr(actual, key) != getattr(expected, key)
                    for key in (
                        "data",
                        "split",
                        "features",
                        "model",
                        "metric",
                        "use_validation_for_fit",
                    )
                ):
                    raise ValueError(
                        f"Run {run_id} configuration does not match {label}, day {day}"
                    )
                runtime_path = client.download_artifacts(run_id, "runtime_versions.json", tmp)
                recorded_runtime = json.loads(Path(runtime_path).read_text())
                packages = ["catboost", "scikit-learn", "polars", "numpy"]
                if model_key is not None:
                    packages.extend(["sentence-transformers", "transformers", "torch"])
                if any(
                    recorded_runtime.get(key) != value
                    for key, value in runtime_versions(packages).items()
                ):
                    raise ValueError(f"Run {run_id} was produced with different runtime versions")
                path = client.download_artifacts(run_id, "val_oof.parquet", tmp)
                predictions = pl.read_parquet(path)
            metric = run.data.metrics[expected.metric.mlflow_key]
            if run.info.start_time is None or run.info.end_time is None:
                raise ValueError(f"Run {run_id} has no recorded duration")
            elapsed = (run.info.end_time - run.info.start_time) / 1000
            results[label] = (metric, elapsed, predictions)
        return results
