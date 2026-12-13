import polars as pl

from avito_ranker.features.model_code_feature_view import ModelCodeFeatureView


def test_model_code_flags_distinguish_exact_conflicting_and_missing_codes() -> None:
    frame = pl.DataFrame(
        {
            "query": ["Sony PS5", "Sony PS5", "Sony PS5", "2020", "SM-G991B", "ддр4", None],
            "title": [
                "Приставка ps5",
                "Приставка PS50",
                "Приставка Sony",
                "A52",
                "Samsung sm-g991b",
                "память ддр5",
                "модель A52",
            ],
        }
    )
    view = ModelCodeFeatureView()
    assert view.transform(frame).select(view.output_cols).rows() == [
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 0.0),
    ]
