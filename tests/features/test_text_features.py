import polars as pl
import pytest

from avito_ranker.features.text.normalized_text_feature_view import NormalizedTextFeatureView
from avito_ranker.features.text.number_match_feature_view import NumberMatchFeatureView
from avito_ranker.features.text.text_stats_feature_view import TextStatsFeatureView


def test_text_stats_handles_empty_and_repeated_spaces() -> None:
    frame = pl.DataFrame({"query": ["", None, "айфон  15"], "title": ["", "товар", "айфон 15"]})
    result = TextStatsFeatureView().transform(frame)
    assert result["query_word_len"].to_list() == [0.0, 0.0, 2.0]
    assert result["qt_exact_substring"].to_list()[:2] == [0.0, 0.0]
    assert result["qt_query_coverage"].to_list() == [0.0, 0.0, 1.0]
    assert result["qt_jaccard"].to_list() == [0.0, 0.0, 1.0]


def test_text_stats_does_not_match_whitespace_only_query() -> None:
    frame = pl.DataFrame({"query": [" ", "   ", "\t"], "title": [" товар", "   товар", "\tтовар"]})
    result = TextStatsFeatureView().transform(frame)
    assert result["qt_exact_substring"].to_list() == [0.0, 0.0, 0.0]


def test_normalized_overlap_handles_punctuation_and_duplicates() -> None:
    frame = pl.DataFrame({"query": ["АЙФОН, 15 15", ""], "title": ["айфон 15 pro", ""]})
    result = NormalizedTextFeatureView().transform(frame)
    assert result["norm_query_coverage"].to_list() == [1.0, 0.0]
    assert result["norm_title_coverage"].to_list()[0] == pytest.approx(2 / 3)
    assert result["norm_jaccard"].to_list()[0] == pytest.approx(2 / 3)


def test_number_matching_distinguishes_absent_and_mismatched() -> None:
    frame = pl.DataFrame(
        {
            "query": ["iphone 15", "iphone 15", "чехол", "15 256"],
            "title": ["iphone 15 pro", "iphone 14", "чехол 15", "15 128"],
        }
    )
    result = NumberMatchFeatureView().transform(frame)
    assert result["query_has_number"].to_list() == [1.0, 1.0, 0.0, 1.0]
    assert result["query_number_coverage"].to_list() == [1.0, 0.0, 0.0, 0.5]
    assert result["query_numbers_all_match"].to_list() == [1.0, 0.0, 0.0, 0.0]
