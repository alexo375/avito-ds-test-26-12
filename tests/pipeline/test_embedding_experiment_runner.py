import json
from pathlib import Path
from shutil import copy2

import polars as pl
import pytest
from mlflow import MlflowClient

from avito_ranker.core.runtime_versions import runtime_versions
from avito_ranker.core.source_fingerprint import source_fingerprint
from avito_ranker.data.frame_fingerprint import frame_fingerprint
from avito_ranker.pipeline.research.embedding_experiment_runner import EmbeddingExperimentRunner


def test_embedding_variants_keep_champion_features_and_use_fresh_cache() -> None:
    runner = EmbeddingExperimentRunner(Path(__file__).resolve().parents[2] / "configs")
    base = runner.config(3)
    e5 = runner.config(3, "e5")
    bge = runner.config(4, "bge")
    assert e5.features.views == [*base.features.views, "embedder"]
    assert e5.model == base.model
    assert e5.features.embedder_batch_size == 256
    assert bge.features.embedder_batch_size == 64
    assert e5.data.cache_dir.name == "embedding-research-v2"
    assert e5.features.embedder_revision == runner.settings.models["e5"].revision
    assert e5.tracking.experiment_name == "avito-search-embeddings"
    assert e5.tracking.run_name == "День 3 · CatBoost · E5"
    assert bge.split.end_day == 4
    assert not e5.use_validation_for_fit and not e5.generate_submission
    with pytest.raises(ValueError, match="Unknown embedding model"):
        runner.config(3, "unknown")


def test_restore_requires_explicit_matching_finished_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    root = Path(__file__).resolve().parents[2]
    for name in ("champions/catboost.yaml", "embeddings/research.yaml"):
        dest = tmp_path / "configs" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        copy2(root / "configs" / name, dest)
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    (tmp_path / ".env").write_text(f"MLFLOW_TRACKING_URI={uri}\n")
    runner = EmbeddingExperimentRunner(tmp_path / "configs")
    client = MlflowClient(tracking_uri=uri)
    experiment_id = client.create_experiment(
        runner.settings.experiment_name, artifact_location=(tmp_path / "artifacts").as_uri()
    )
    config = runner.config(3, "e5")
    frame = pl.DataFrame({"search_id": ["s"], "day": [3]})
    run = client.create_run(experiment_id)
    config_path = tmp_path / "experiment_config.json"
    config_path.write_text(config.model_dump_json())
    pred_path = tmp_path / "val_oof.parquet"
    pl.DataFrame(
        {"search_id": ["s"], "item_id": ["i"], "target": [1], "score": [0.2]}
    ).write_parquet(pred_path)
    client.log_artifact(run.info.run_id, str(config_path))
    client.log_artifact(run.info.run_id, str(pred_path))
    versions_path = tmp_path / "runtime_versions.json"
    versions = runtime_versions(
        [
            "catboost",
            "scikit-learn",
            "polars",
            "numpy",
            "sentence-transformers",
            "transformers",
            "torch",
        ]
    )
    versions_path.write_text(json.dumps(versions))
    client.log_artifact(run.info.run_id, str(versions_path))
    client.log_metric(run.info.run_id, config.metric.mlflow_key, 0.9)
    client.log_param(run.info.run_id, "training_data_fingerprint", frame_fingerprint(frame))
    client.log_param(
        run.info.run_id,
        "source_code_fingerprint",
        source_fingerprint(root / "src" / "avito_ranker"),
    )
    client.set_terminated(run.info.run_id)
    restored = runner.restore(3, {"E5": run.info.run_id}, frame)
    assert restored["E5"][0] == pytest.approx(0.9)
    assert restored["E5"][2]["item_id"].to_list() == ["i"]
    with pytest.raises(ValueError, match="configuration does not match"):
        runner.restore(4, {"E5": run.info.run_id}, frame)
    with pytest.raises(ValueError, match="configuration does not match"):
        runner.restore(3, {"Базовый набор": run.info.run_id}, frame)
    with pytest.raises(ValueError, match="different training data"):
        runner.restore(3, {"E5": run.info.run_id}, frame.with_columns(pl.lit(4).alias("day")))
    group_config = runner.config(3, "e5", group_features=True)
    group_run = client.create_run(experiment_id)
    config_path.write_text(group_config.model_dump_json())
    for artifact in (config_path, pred_path, versions_path):
        client.log_artifact(group_run.info.run_id, str(artifact))
    client.log_metric(group_run.info.run_id, group_config.metric.mlflow_key, 0.9)
    client.log_param(group_run.info.run_id, "training_data_fingerprint", frame_fingerprint(frame))
    client.log_param(group_run.info.run_id, "source_code_fingerprint", "old-code")
    client.set_terminated(group_run.info.run_id)
    group_ids = {"E5 · признаки выдачи": group_run.info.run_id}
    with pytest.raises(ValueError, match="different source code"):
        runner.restore(3, group_ids, frame)
    group_result = runner.restore(3, group_ids, frame, allow_code_mismatch=True)
    assert group_result["E5 · признаки выдачи"][2]["item_id"].to_list() == ["i"]
    with pytest.raises(ValueError, match="different training data"):
        runner.restore(
            3, group_ids, frame.with_columns(pl.lit(4).alias("day")), allow_code_mismatch=True
        )
    versions["catboost"] = "different"
    versions_path.write_text(json.dumps(versions))
    client.log_artifact(run.info.run_id, str(versions_path))
    with pytest.raises(ValueError, match="different runtime versions"):
        runner.restore(3, {"E5": run.info.run_id}, frame)
