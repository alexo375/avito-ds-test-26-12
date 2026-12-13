from pathlib import Path

import pytest
from mlflow import MlflowClient

from avito_ranker.tracking.mlflow_tracker import MlflowTracker


def test_overlapping_runs_keep_metrics_and_status_separate(tmp_path: Path) -> None:
    uri = f"sqlite:///{tmp_path / 'tracking.db'}"
    first = MlflowTracker(uri)
    second = MlflowTracker(uri)

    with (
        first.run("ranking", "first"),
        pytest.raises(ValueError, match="training failed"),
        second.run("ranking", "second"),
    ):
        first.log_metrics({"ndcg": 0.3}, step=1)
        second.log_metrics({"ndcg": 0.2})
        raise ValueError("training failed")

    client = MlflowClient(tracking_uri=uri)
    assert first.run_id is not None
    assert second.run_id is not None
    first_run = client.get_run(first.run_id)
    second_run = client.get_run(second.run_id)
    assert first_run.info.status == "FINISHED"
    assert first_run.data.metrics == {"ndcg": 0.3}
    assert second_run.info.status == "FAILED"
    assert second_run.data.metrics == {"ndcg": 0.2}
