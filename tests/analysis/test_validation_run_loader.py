from pathlib import Path

import polars as pl
import pytest
from mlflow import MlflowClient

from avito_ranker.adapters.adapter_factory import AdapterFactory
from avito_ranker.analysis.ranking.validation_run_loader import ValidationRunLoader
from avito_ranker.core.experiment_config import ConfigLoader
from avito_ranker.data.frame_fingerprint import frame_fingerprint


def test_load_checks_real_mlflow_artifacts_and_validation_population(tmp_path: Path) -> None:
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    experiment = client.create_experiment(
        "runs", artifact_location=(tmp_path / "artifacts").as_uri()
    )
    run = client.create_run(experiment)
    config = ConfigLoader.load(Path("configs/champions/catboost.yaml"))
    config.split.end_day = 3
    config_path = tmp_path / "experiment_config.json"
    config_path.write_text(config.model_dump_json())
    predictions = pl.DataFrame(
        {"search_id": ["s", "s"], "item_id": ["a", "b"], "target": [1, 0], "score": [0.2, 0.1]}
    )
    predictions.write_parquet(tmp_path / "val_oof.parquet")
    candidates = predictions.drop("score").with_columns(pl.lit(3).alias("day"))
    client.log_param(run.info.run_id, "training_data_fingerprint", frame_fingerprint(candidates))
    for key, value in AdapterFactory.create(config.model).get_params().items():
        client.log_param(run.info.run_id, key, value)
    client.log_artifact(run.info.run_id, str(config_path))
    client.log_artifact(run.info.run_id, str(tmp_path / "val_oof.parquet"))
    client.set_terminated(run.info.run_id)
    loader = ValidationRunLoader(client)
    loaded, provenance = loader.load({"model": run.info.run_id}, 3, candidates)
    assert loaded["model"].equals(predictions)
    assert provenance["алгоритм"][0] == "catboost_ranker"
    with pytest.raises(ValueError, match="training data fingerprint"):
        loader.load({"model": run.info.run_id}, 3, candidates.head(1))
    bad_run = client.create_run(experiment)
    client.log_param(
        bad_run.info.run_id, "training_data_fingerprint", frame_fingerprint(candidates)
    )
    client.log_artifact(bad_run.info.run_id, str(config_path))
    predictions.with_columns(pl.lit(0).alias("target")).write_parquet(tmp_path / "val_oof.parquet")
    client.log_artifact(bad_run.info.run_id, str(tmp_path / "val_oof.parquet"))
    client.set_terminated(bad_run.info.run_id)
    with pytest.raises(ValueError, match="candidates or labels differ"):
        loader.load({"model": bad_run.info.run_id}, 3, candidates)
    old_run = client.create_run(experiment)
    client.log_artifact(old_run.info.run_id, str(config_path))
    predictions.write_parquet(tmp_path / "val_oof.parquet")
    client.log_artifact(old_run.info.run_id, str(tmp_path / "val_oof.parquet"))
    for key, value in AdapterFactory.create(config.model).get_params().items():
        client.log_param(old_run.info.run_id, key, value)
    client.set_terminated(old_run.info.run_id)
    _, old_provenance = loader.load({"model": old_run.info.run_id}, 3, candidates)
    assert old_provenance["отпечаток обучающих данных"][0] == "не записан"
    loader.validate_transfer(provenance, provenance, ["model"])
    with pytest.raises(ValueError, match="configurations differ"):
        loader.validate_transfer(
            provenance, provenance.with_columns(pl.lit("other").alias("конфигурация")), ["model"]
        )


def test_blend_runner_tracks_inputs_and_predictions(tmp_path: Path) -> None:
    from avito_ranker.pipeline.research.blend_experiment_runner import BlendExperimentRunner

    uri = f"sqlite:///{tmp_path / 'blends.db'}"
    frame = pl.DataFrame(
        {"search_id": ["s", "s"], "item_id": ["a", "b"], "target": [1, 0], "score": [2.0, 1.0]}
    )
    runner = BlendExperimentRunner(uri, "ensembles")
    score, _, result = runner.run(
        3, "pair", {"a": frame, "b": frame}, {"a": "run-a", "b": "run-b"}, {"a": 1, "b": 1}, "rank"
    )
    assert score == 1.0
    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("ensembles")
    assert experiment is not None
    run = client.search_runs([experiment.experiment_id])[0]
    assert run.info.status == "FINISHED"
    assert "run-a" in run.data.params["sources"]
    assert pl.read_parquet(client.download_artifacts(run.info.run_id, "val_oof.parquet")).equals(
        result
    )
