"""Blend test prediction artifacts from completed full-training MLflow runs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
from mlflow import MlflowClient
from pack_submission import align_predictions, pack_submission

from avito_ranker.analysis.prediction_blender import PredictionBlender
from avito_ranker.core.experiment_config import ConfigLoader
from avito_ranker.data.polars_data_loader import PolarsDataLoader
from avito_ranker.tracking.mlflow_tracker import MlflowTracker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--source", nargs=2, action="append", required=True, metavar=("RUN_ID", "WEIGHT")
    )
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    weights = {run_id: float(weight) for run_id, weight in args.source}
    if len(weights) < 2 or len(weights) != len(args.source):
        parser.error("Provide at least two distinct runs")

    config = ConfigLoader.load(args.config)
    client = MlflowClient(tracking_uri=config.tracking.tracking_uri)
    keys = ["search_id", "item_id"]
    candidates = PolarsDataLoader().load_frame(config.data.sample_submission_path).select(keys)
    canonical = candidates.to_pandas()
    tracker = MlflowTracker(config.tracking.tracking_uri)
    with TemporaryDirectory() as directory:
        predictions = {}
        for run_id in weights:
            run = client.get_run(run_id)
            if run.info.status != "FINISHED" or run.data.params.get("fit_full_train") != "True":
                raise ValueError(f"{run_id} must be a finished full-training run")
            source_dir = Path(directory) / run_id
            source_dir.mkdir()
            artifact = client.download_artifacts(run_id, "test_preds.parquet", str(source_dir))
            predictions[run_id] = pl.read_parquet(artifact).with_columns(pl.lit(0).alias("target"))
        blend = PredictionBlender().blend(predictions, weights, "rank").drop("target")
        aligned = align_predictions(canonical, blend.to_pandas())
        csv_path = Path(directory) / "submission.csv"
        packed_path = Path(directory) / "submission-top10.txt"
        aligned.to_csv(csv_path, index=False)
        packed_path.write_text(pack_submission(aligned), encoding="ascii")
        tracker.start_run(config.tracking.experiment_name, args.name)
        try:
            tracker.log_params({"method": "rank", "source_weights": json.dumps(weights)})
            tracker.log_artifact(csv_path)
            tracker.log_artifact(packed_path)
        except BaseException as error:
            try:
                tracker.end_run(failed=True)
            except Exception as tracking_error:
                error.add_note(f"Could not mark tracking run as failed: {tracking_error}")
            raise
        tracker.end_run()
    print(f"MLflow run_id: {tracker.run_id}")


if __name__ == "__main__":
    main()
