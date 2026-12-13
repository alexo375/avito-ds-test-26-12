import polars as pl
import pytest

from avito_ranker.analysis.ranking.ranking_comparison import RankingComparison
from avito_ranker.analysis.text.query_slice_analysis import QuerySliceAnalysis


def test_query_slices_use_paired_positive_searches() -> None:
    base = pl.DataFrame(
        {
            "search_id": ["a", "a", "b", "b", "c", "c"],
            "item_id": ["1", "2", "1", "2", "1", "2"],
            "target": [1, 0, 3, 0, 0, 0],
            "score": [1.0, 2.0, 2.0, 1.0, 2.0, 1.0],
        }
    )
    other = base.with_columns(pl.Series("score", [2.0, 1.0, 2.0, 1.0, 1.0, 2.0]))
    raw = pl.DataFrame({"search_id": ["a", "b", "c"], "query": ["ps 5", "стол", "нет"]})
    analysis = QuerySliceAnalysis(RankingComparison(seed=42, samples=100))
    result = analysis.per_search(base, other, raw)
    assert result.height == 2
    assert result.filter(pl.col("search_id") == "a")["с цифрами"].item() is True
    assert result.filter(pl.col("search_id") == "a")["разница"].item() > 0
    assert result.filter(pl.col("search_id") == "b")["длина запроса"].item() == "0-1"
    assert analysis.slices(result, "с цифрами")["выдачи с действием"].sum() == 2
    assert analysis.examples(result, limit=1)["search_id"].to_list() == ["a"]
    with pytest.raises(ValueError, match="candidates or labels differ"):
        analysis.per_search(base, other.head(5), raw)
    with pytest.raises(ValueError, match="more than one query"):
        analysis.per_search(
            base, other, pl.concat([raw, pl.DataFrame({"search_id": ["a"], "query": ["x"]})])
        )
