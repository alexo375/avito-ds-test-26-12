import argparse
from pathlib import Path

from avito_ranker.adapters.adapter_factory import AdapterFactory
from avito_ranker.core.experiment_config import ConfigLoader
from avito_ranker.core.interfaces import ExperimentTracker
from avito_ranker.pipeline.experiments.experiment_pipeline import ExperimentPipeline
from avito_ranker.tracking.mlflow_tracker import MlflowTracker
from avito_ranker.tracking.null_tracker import NullTracker


def main() -> None:
    """Run an experiment from a YAML configuration file."""
    parser = argparse.ArgumentParser(description="Run Avito search ranking experiment.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    args = parser.parse_args()

    config = ConfigLoader.load(args.config)
    adapter = AdapterFactory.create(config.model)
    tracker: ExperimentTracker = (
        MlflowTracker(config.tracking.tracking_uri)
        if config.tracking.enabled
        else NullTracker()
    )
    pipeline = ExperimentPipeline(config=config, adapter=adapter, tracker=tracker)
    if config.fit_full_train:
        pipeline.run_final()
        if isinstance(tracker, MlflowTracker):
            print(f"MLflow run_id: {tracker.run_id}")
        return
    val_score = pipeline.run()
    print(f"{config.metric.mlflow_key} = {val_score:.6f}")


if __name__ == "__main__":
    main()
