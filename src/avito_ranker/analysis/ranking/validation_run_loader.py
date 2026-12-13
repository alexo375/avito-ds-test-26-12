import ast
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from mlflow import MlflowClient

from avito_ranker.adapters.adapter_factory import AdapterFactory
from avito_ranker.core.experiment_config import ExperimentConfig
from avito_ranker.data.frame_fingerprint import frame_fingerprint


class ValidationRunLoader:
    """Load finished MLflow validation runs and verify their protocol and candidate population."""

    def __init__(self, client: MlflowClient) -> None:
        self._client = client

    def load(
        self, run_ids: dict[str, str], day: int, candidates: pl.DataFrame
    ) -> tuple[dict[str, pl.DataFrame], pl.DataFrame]:
        """Return predictions and run provenance after validating against the requested day."""
        if not run_ids:
            raise ValueError("Provide at least one run ID")
        expected = candidates.filter(pl.col("day") == day).select("search_id", "item_id", "target")
        expected = expected.sort("search_id", "item_id")
        if (
            expected.is_empty()
            or expected.select("search_id", "item_id").n_unique() != expected.height
        ):
            raise ValueError(f"Day {day} has no candidates or contains duplicate keys")
        fingerprints = {
            frame_fingerprint(candidates),
            frame_fingerprint(candidates.filter(pl.col("day") <= day)),
        }
        predictions = {}
        provenance = []
        for label, run_id in run_ids.items():
            run = self._client.get_run(run_id)
            if run.info.status != "FINISHED" or run.info.lifecycle_stage != "active":
                raise ValueError(f"{label}: run {run_id} is not active and finished")
            recorded_fingerprint = run.data.params.get("training_data_fingerprint")
            if recorded_fingerprint is not None and recorded_fingerprint not in fingerprints:
                raise ValueError(f"{label}: training data fingerprint does not match")
            with TemporaryDirectory() as tmp:
                config_path = self._client.download_artifacts(run_id, "experiment_config.json", tmp)
                config = ExperimentConfig.model_validate_json(Path(config_path).read_text())
                path = self._client.download_artifacts(run_id, "val_oof.parquet", tmp)
                frame = pl.read_parquet(path).select("search_id", "item_id", "target", "score")
            if config.split.val_days != 1 or config.split.sample_fraction != 1:
                raise ValueError(f"{label}: expected a full single-day validation")
            if config.use_validation_for_fit:
                raise ValueError(f"{label}: validation was used during model fitting")
            if config.split.end_day is not None and config.split.end_day != day:
                raise ValueError(f"{label}: configured validation day differs from {day}")
            frame = frame.sort("search_id", "item_id")
            if not frame.select("search_id", "item_id", "target").equals(expected):
                raise ValueError(f"{label}: candidates or labels differ from day {day}")
            if frame.null_count().row(0) != (0, 0, 0, 0) or not frame["score"].is_finite().all():
                raise ValueError(f"{label}: missing or non-finite values")
            effective = AdapterFactory.create(config.model).get_params()
            params = {}
            for key in effective:
                if key not in run.data.params:
                    raise ValueError(f"{label}: missing logged model parameter {key}")
                value = run.data.params[key]
                try:
                    params[key] = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    params[key] = value
            signature_data = {
                "model": params,
                "features": config.features.model_dump(mode="json"),
                "metric": config.metric.model_dump(mode="json"),
                "seed": config.split.seed,
                "filter_zero_train_groups": config.split.filter_zero_train_groups,
            }
            signature = hashlib.sha256(
                json.dumps(signature_data, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
            predictions[label] = frame
            provenance.append(
                {
                    "модель": label,
                    "run_id": run_id,
                    "эксперимент": self._client.get_experiment(run.info.experiment_id).name,
                    "название": run.data.tags.get("mlflow.runName", ""),
                    "алгоритм": config.model.adapter,
                    "признаки": ", ".join(config.features.views),
                    "параметры модели": str(params),
                    "отпечаток обучающих данных": recorded_fingerprint or "не записан",
                    "конфигурация": signature,
                    "день": day,
                }
            )
        return predictions, pl.DataFrame(provenance)

    @staticmethod
    def validate_transfer(day3: pl.DataFrame, day4: pl.DataFrame, labels: list[str]) -> None:
        """Reject transfers whose source model settings differ between validation days."""
        for label in labels:
            first = day3.filter(pl.col("модель") == label)
            second = day4.filter(pl.col("модель") == label)
            if first.height != 1 or second.height != 1:
                raise ValueError(f"{label}: predictions are required for both days")
            if first["конфигурация"][0] != second["конфигурация"][0]:
                raise ValueError(f"{label}: configurations differ between days")
