from pathlib import Path

import mlflow
import pytest
from mlflow import MlflowClient

from avito_ranker.adapters.adapter_factory import AdapterFactory
from avito_ranker.core.experiment_config import ConfigLoader
from avito_ranker.tracking.run_config_exporter import RunConfigExporter


def test_exported_config_is_portable_and_does_not_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_root = Path(__file__).resolve().parents[2]
    config = ConfigLoader.load(source_root / "configs/baselines/catboost.yaml")
    config.model.params["iterations"] = 200
    config.use_validation_for_fit = False
    config.tracking.tracking_uri = "http://source-machine:5000"
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("export-test")
    with mlflow.start_run() as run:
        run_id = run.info.run_id
        mlflow.log_params(AdapterFactory.create(config.model).get_params())
        mlflow.log_dict(config.model_dump(mode="json"), "experiment_config.json")
    output = tmp_path / "configs/champions/catboost.yaml"
    output.parent.mkdir(parents=True)
    exporter = RunConfigExporter(MlflowClient(tracking_uri=uri), source_root)
    assert exporter.export(run_id, output) is True
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://destination:5000")
    loaded = ConfigLoader.load(output)
    assert loaded.model.params["iterations"] == 200
    assert loaded.model.params["random_seed"] == 42
    assert loaded.use_validation_for_fit is False
    assert loaded.data.train_path == tmp_path / "data/raw/train.csv.gz"
    assert loaded.tracking.tracking_uri == "http://destination:5000"
    assert run_id in output.read_text()
    assert "source-machine" not in output.read_text()
    assert exporter.export(run_id, output, exist_ok=True) is False
    with pytest.raises(FileExistsError):
        exporter.export(run_id, output)
    output.write_text(output.read_text().replace("iterations: 200", "iterations: 201"))
    with pytest.raises(FileExistsError, match="differs from run"):
        exporter.export(run_id, output, exist_ok=True)


def test_export_rejects_runs_from_a_different_source_root(tmp_path: Path) -> None:
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    config = ConfigLoader.load(Path("configs/baselines/catboost.yaml"))
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("wrong-root-test")
    with mlflow.start_run() as run:
        run_id = run.info.run_id
        mlflow.log_param("adapter", config.model.adapter)
        mlflow.log_dict(config.model_dump(mode="json"), "experiment_config.json")
    output = tmp_path / "model.yaml"
    with pytest.raises(ValueError, match="outside source root"):
        RunConfigExporter(MlflowClient(tracking_uri=uri), tmp_path).export(run_id, output)
    assert not output.exists()


def test_export_rejects_tuning_run(tmp_path: Path) -> None:
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    config = ConfigLoader.load(Path("configs/baselines/catboost.yaml"))
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("tuning-run-test")
    with mlflow.start_run() as run:
        run_id = run.info.run_id
        mlflow.log_param("model", "catboost")
        mlflow.log_dict(config.model_dump(mode="json"), "experiment_config.json")
    output = tmp_path / "model.yaml"
    with pytest.raises(ValueError, match="not an individual model experiment"):
        RunConfigExporter(MlflowClient(tracking_uri=uri), Path.cwd()).export(run_id, output)
    assert not output.exists()
