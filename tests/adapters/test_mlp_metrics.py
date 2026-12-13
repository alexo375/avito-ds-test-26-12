import numpy as np
import pytest

from avito_ranker.adapters.mlp_ranker_adapter import MlpRankerAdapter
from avito_ranker.core.ndcg_evaluator import NdcgEvaluator


@pytest.mark.parametrize("loss", ["mse", "listnet"])
def test_validation_metrics_match_official_ndcg_and_prefer_correct_order(loss: str) -> None:
    model = MlpRankerAdapter({"loss": loss})
    targets = np.array([3.0, 0.0, 1.0, 0.0, 0.0])
    groups = np.array([2, 3], dtype=np.int64)
    scores = np.array([0.9, 0.1, 0.8, 0.2, 0.1])
    metrics = model._validation_metrics(targets, scores, groups)
    official = NdcgEvaluator().evaluate(
        np.array(["a", "a", "b", "b", "b"]),
        np.array(["a", "b", "a", "b", "c"]),
        targets,
        scores,
    )
    worse = model._validation_metrics(targets, -scores, groups)
    assert metrics["validation_ndcg_at_10"] == pytest.approx(official)
    assert metrics["validation_loss"] < worse["validation_loss"]


def test_listnet_temperature_changes_positive_group_loss() -> None:
    targets = np.array([1.0, 0.0, 0.0, 0.0])
    scores = np.array([2.0, 0.0, 0.0, 0.0])
    groups = np.array([2, 2], dtype=np.int64)
    soft = MlpRankerAdapter({"loss": "listnet", "target_temperature": 1.0})
    sharp = MlpRankerAdapter({"loss": "listnet", "target_temperature": 0.25})
    assert (
        sharp._validation_metrics(targets, scores, groups)["validation_positive_loss"]
        < (soft._validation_metrics(targets, scores, groups)["validation_positive_loss"])
    )
    with pytest.raises(ValueError, match="temperature must be positive"):
        MlpRankerAdapter({"target_temperature": 0.0})
