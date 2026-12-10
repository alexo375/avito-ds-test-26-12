import numpy as np
import pytest

from avito_ranker.core.ndcg_evaluator import NdcgEvaluator


def test_perfect_ranking_returns_one() -> None:
    evaluator = NdcgEvaluator(k=10)
    search_ids = np.array(["s1", "s1", "s1"])
    item_ids = np.array(["a", "b", "c"])
    targets = np.array([3.0, 1.0, 0.0])
    scores = np.array([0.9, 0.5, 0.1])

    assert evaluator.evaluate(search_ids, item_ids, targets, scores) == pytest.approx(1.0)


def test_tie_breaking_uses_lexicographically_smaller_item_id() -> None:
    evaluator = NdcgEvaluator(k=10)
    search_ids = np.array(["s1", "s1"])
    item_ids = np.array(["b", "a"])
    targets = np.array([0.0, 3.0])
    scores = np.array([0.5, 0.5])

    # "a" < "b", so "a" (target=3) is placed at position 1 -> NDCG = 1.0
    assert evaluator.evaluate(search_ids, item_ids, targets, scores) == pytest.approx(1.0)


def test_all_zero_target_group_is_ignored() -> None:
    evaluator = NdcgEvaluator(k=10)
    search_ids = np.array(["s1", "s1", "s2", "s2"])
    item_ids = np.array(["a", "b", "c", "d"])
    targets = np.array([0.0, 0.0, 3.0, 0.0])
    scores = np.array([0.9, 0.1, 0.8, 0.2])

    assert evaluator.evaluate(search_ids, item_ids, targets, scores) == pytest.approx(1.0)
