from pathlib import Path

import numpy as np
import polars as pl

from avito_ranker.core.experiment_config import ExperimentConfig
from avito_ranker.core.interfaces import ExperimentAdapter
from avito_ranker.data.polars_data_loader import PolarsDataLoader
from avito_ranker.features.feature_store import FeatureStore
from avito_ranker.pipeline.submission.submission_packer import align_predictions, pack_submission


class SubmissionWriter:
    """Score test candidates and write the full predictions and packed submission."""

    def __init__(
        self, config: ExperimentConfig, adapter: ExperimentAdapter, loader: PolarsDataLoader
    ) -> None:
        self._config = config
        self._adapter = adapter
        self._loader = loader

    def write(
        self, feature_store: FeatureStore, output_dir: Path
    ) -> tuple[Path, Path, Path]:
        test_raw = self._loader.load_frame(self._config.data.test_path)
        test_feat = feature_store.transform(test_raw)
        x_test = test_feat.select(feature_store.feature_cols).to_numpy().astype(np.float64)
        test_preds = self._adapter.predict(x_test)

        preds_df = test_feat.select(["search_id", "item_id"]).with_columns(
            pl.Series("score", test_preds)
        )
        preds_path = output_dir / "test_preds.parquet"
        preds_df.write_parquet(preds_path)

        sample_sub = self._loader.load_frame(self._config.data.sample_submission_path)
        sub_df = align_predictions(sample_sub, preds_df)
        sub_path = output_dir / "submission.csv"
        sub_df.write_csv(sub_path)
        packed_path = output_dir / "submission-top10.txt"
        packed_path.write_text(pack_submission(sub_df), encoding="ascii")
        return preds_path, sub_path, packed_path
