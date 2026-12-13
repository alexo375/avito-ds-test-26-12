import polars as pl

from avito_ranker.adapters.baselines.pctr_baseline_adapter import PctrBaselineAdapter
from avito_ranker.pipeline.neural.top_k_reranker import TopKReranker


def test_reranker_preserves_candidates_and_tail_order() -> None:
    predictions = pl.DataFrame(
        {
            "search_id": ["q"] * 4,
            "item_id": ["tail2", "top2", "top1", "tail1"],
            "target": [0, 3, 0, 1],
            "score": [0.0, 2.0, 3.0, 1.0],
        }
    )
    reranker = TopKReranker(PctrBaselineAdapter(), [], depth=2)
    reranker.fit(predictions, predictions)
    reranked = reranker.predict(predictions, predictions)
    assert reranked.sort("score", descending=True)["item_id"].to_list() == [
        "top2",
        "top1",
        "tail1",
        "tail2",
    ]
    assert reranked.drop("score").sort("item_id").equals(predictions.drop("score").sort("item_id"))

    mixed = TopKReranker(PctrBaselineAdapter(), [], depth=2, mlp_weight=0.2)
    mixed.fit(predictions, predictions)
    assert mixed.predict(predictions, predictions).sort("score", descending=True)[
        "item_id"
    ].to_list() == ["top1", "top2", "tail1", "tail2"]
