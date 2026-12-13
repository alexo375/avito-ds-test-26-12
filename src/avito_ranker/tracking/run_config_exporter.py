import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from mlflow import MlflowClient

from avito_ranker.adapters.adapter_factory import AdapterFactory
from avito_ranker.core.experiment_config import ExperimentConfig


class RunConfigExporter:
    """Export a completed model run's configuration to a portable YAML file."""

    def __init__(self, client: MlflowClient, source_root: Path) -> None:
        self._client = client
        self._source_root = source_root.resolve()

    def export(
        self,
        run_id: str,
        output: Path,
        *,
        exist_ok: bool = False,
        final_experiment: str | None = None,
    ) -> bool:
        """Export a run configuration, optionally preparing it for full training."""
        run = self._client.get_run(run_id)
        if run.info.status != "FINISHED":
            raise ValueError(f"Run {run_id} has not finished successfully")
        with TemporaryDirectory() as directory:
            path = self._client.download_artifacts(run_id, "experiment_config.json", directory)
            raw = json.loads(Path(path).read_text(encoding="utf-8"))
        config = ExperimentConfig.model_validate(raw)
        if "adapter" not in run.data.params:
            raise ValueError("The run is not an individual model experiment")
        data = config.model_dump(mode="json")
        if "embedder" not in data["features"]["views"]:
            for key in list(data["features"]):
                if key.startswith("embedder_"):
                    del data["features"][key]
        if run.data.params["adapter"] != config.model.adapter:
            raise ValueError("The logged adapter does not match the run configuration")
        effective = AdapterFactory.create(config.model).get_params()
        for key in effective:
            if key != "adapter" and key in run.data.params:
                value = run.data.params[key]
                try:
                    data["model"]["params"][key] = ast.literal_eval(value)
                except (ValueError, SyntaxError):
                    data["model"]["params"][key] = value
        for field in ("train_path", "test_path", "sample_submission_path", "cache_dir"):
            path_value = Path(data["data"][field])
            if path_value.is_absolute():
                try:
                    path_value = path_value.relative_to(self._source_root)
                except ValueError as error:
                    raise ValueError(
                        f"{field} is outside source root {self._source_root}: {path_value}"
                    ) from error
            if ".." in path_value.parts:
                raise ValueError(f"{field} must stay within the project: {path_value}")
            data["data"][field] = path_value.as_posix()
        data["tracking"].pop("tracking_uri", None)
        if final_experiment is not None:
            data["split"].update(end_day=None, sample_fraction=1.0)
            data["tracking"].update(
                enabled=True, experiment_name=final_experiment, run_name=output.stem
            )
            data.update(fit_full_train=True, use_validation_for_fit=False, generate_submission=True)
        elif not config.fit_full_train:
            data.pop("fit_full_train")
        header = f"# MLflow run: {run_id}\n"
        if output.exists() and exist_ok:
            contents = output.read_text(encoding="utf-8")
            if contents.startswith(header) and yaml.safe_load(contents) == data:
                return False
            raise FileExistsError(f"Existing configuration differs from run {run_id}: {output}")
        with output.open("x", encoding="utf-8") as file:
            file.write(header)
            yaml.safe_dump(data, file, allow_unicode=True, sort_keys=False)
        return True
