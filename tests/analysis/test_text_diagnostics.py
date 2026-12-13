import polars as pl
import pytest

from avito_ranker.analysis.ranking.ranking_comparison import RankingComparison
from avito_ranker.analysis.text.text_diagnostics import TextDiagnostics


def test_changed_examples_include_distinct_queries_and_targets() -> None:
    frame = pl.DataFrame(
        {
            "day": [3, 3, 3, 4],
            "search_id": ["a", "a", "b", "c"],
            "query": ["iphone 15", "iphone 15", "samsung s23", "iphone 15"],
            "title": ["iphone-15", "iphone-15 pro", "samsung-s23", "iphone-15"],
            "target": [3, 0, 1, 0],
        }
    )
    result = TextDiagnostics(RankingComparison()).changed_examples(frame, day=3)
    assert set(result["query"].to_list()) == {"iphone 15", "samsung s23"}
    assert result.height == 2
    assert set(result["target"].to_list()).issubset({0, 1, 3})
    assert (result["Δ покрытия"] > 0).all()


def test_number_segments_compare_paired_predictions() -> None:
    frame = pl.DataFrame({"day": [3, 3], "search_id": ["a", "b"], "query": ["phone 15", "phone"]})
    predictions = pl.DataFrame(
        {
            "search_id": ["a", "a", "b", "b"],
            "item_id": ["1", "2", "1", "2"],
            "target": [3, 0, 1, 0],
            "score": [1.0, 0.0, 1.0, 0.0],
        }
    )
    changed = predictions.with_columns((-pl.col("score")).alias("score"))
    results = {"base": (1.0, 1.0, predictions), "changed": (0.0, 1.0, changed)}
    table = TextDiagnostics(RankingComparison(samples=20)).compare_by_number(
        frame, 3, results, "base"
    )
    assert table.height == 4
    assert table.filter(pl.col("модель") == "changed")["Δ к base"].to_list() == [-0.36907] * 2
    with pytest.raises(ValueError, match="missing from the selected day"):
        TextDiagnostics(RankingComparison()).compare_by_number(frame, 4, results, "base")


def test_number_segments_reject_predictions_missing_an_entire_segment() -> None:
    frame = pl.DataFrame({"day": [3, 3], "search_id": ["a", "b"], "query": ["phone", "15"]})
    base = pl.DataFrame(
        {"search_id": ["a", "b"], "item_id": ["1", "1"], "target": [1, 1], "score": [1.0, 1.0]}
    )
    partial = base.filter(pl.col("search_id") == "a")
    results = {"base": (1.0, 1.0, base), "partial": (1.0, 1.0, partial)}
    with pytest.raises(ValueError, match="candidates or labels differ"):
        TextDiagnostics(RankingComparison()).compare_by_number(frame, 3, results, "base")
    extra = pl.concat(
        [
            base,
            base.filter(pl.col("search_id") == "b").with_columns(pl.lit("new").alias("search_id")),
        ]
    )
    results["partial"] = (1.0, 1.0, extra)
    with pytest.raises(ValueError, match="candidates or labels differ"):
        TextDiagnostics(RankingComparison()).compare_by_number(frame, 3, results, "base")
