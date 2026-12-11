from pathlib import Path

import polars as pl
import pytest
from mlflow import MlflowClient

from avito_ranker.adapters.ensemble_adapter import EnsembleAdapter


def test_ensemble_requires_the_same_validation_candidates_and_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    tracking_uri = (tmp_path / "runs").as_uri()
    client = MlflowClient(tracking_uri)
    experiment_id = client.create_experiment("ranking")
    parquet_path = tmp_path / "val_oof.parquet"
    reference = pl.DataFrame(
        {"search_id": ["s", "s"], "item_id": ["a", "b"], "target": [1, 0], "score": [0.8, 0.1]}
    )

    def log_predictions(frame: pl.DataFrame) -> str:
        frame.write_parquet(parquet_path)
        run = client.create_run(experiment_id)
        run_id = str(run.info.run_id)
        client.log_artifact(run_id, str(parquet_path))
        client.set_terminated(run_id)
        return run_id

    base = log_predictions(reference)
    reversed_run = log_predictions(reference.with_columns(pl.Series("score", [0.6, 0.3])).reverse())
    combined, columns = EnsembleAdapter(tracking_uri, [base, reversed_run]).load_oof_frames()
    assert combined.select(columns).rows() == [(0.8, 0.6), (0.1, 0.3)]

    mismatches = [
        (reference.head(1), "different set of validation pairs"),
        (reference.with_columns(pl.lit(3).alias("target")), "different validation targets"),
        (pl.concat([reference, reference.head(1)]), "one prediction per validation pair"),
    ]
    for frame, error_message in mismatches:
        invalid_run = log_predictions(frame)
        with pytest.raises(ValueError, match=error_message):
            EnsembleAdapter(tracking_uri, [base, invalid_run]).load_oof_frames()
