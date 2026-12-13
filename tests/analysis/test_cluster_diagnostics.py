import polars as pl
import pytest

from avito_ranker.analysis.clustering.cluster_diagnostics import ClusterDiagnostics


def test_diagnostics_use_unique_nonempty_past_titles_and_exclude_future() -> None:
    frame = pl.DataFrame(
        {
            "day": [0, 0, 1, 1, 1, 3],
            "title": [
                "колесо зимнее",
                "колесо зимнее",
                "летняя шина",
                "игровая консоль",
                "",
                "БУДУЩЕЕ",
            ],
        }
    )
    metrics, examples = ClusterDiagnostics(max_titles=20, silhouette_size=3).inspect(
        frame, day=3, k_values=[2], n_components=2, max_features=100
    )
    assert metrics["заголовки"].to_list() == [3]
    assert examples["заголовки"].sum() == 3
    assert "БУДУЩЕЕ" not in str(examples["примеры"].to_list())
    with pytest.raises(ValueError, match="Not enough distinct"):
        ClusterDiagnostics().inspect(frame, day=3, k_values=[3], n_components=2, max_features=100)
