import polars as pl
import pytest

from avito_ranker.analysis.ranking.model_diversity import ModelDiversity
from avito_ranker.analysis.ranking.ranking_comparison import RankingComparison


def test_query_wins_and_losses_are_paired() -> None:
    base = pl.DataFrame({
        "search_id": ["a", "a", "b", "b", "c", "c"],
        "item_id": ["1", "2", "1", "2", "1", "2"],
        "target": [1, 0, 1, 0, 0, 0],
        "score": [2.0, 1.0, 1.0, 2.0, 2.0, 1.0],
    })
    other = base.with_columns(pl.Series("score", [1.0, 2.0, 2.0, 1.0, 1.0, 2.0]))
    analyzer = ModelDiversity(RankingComparison())
    differences = analyzer.per_search({"base": base, "other": other}, "base")
    summary = analyzer.summary(differences).row(0, named=True)
    assert summary["выдачи с действием"] == 2
    assert summary["доля выигрышей"] == 0.5
    assert summary["доля проигрышей"] == 0.5
    assert summary["средняя разница NDCG"] == pytest.approx(0.0)
    with pytest.raises(ValueError, match="candidates or labels differ"):
        analyzer.per_search({"base": base, "other": other.head(5)}, "base")
