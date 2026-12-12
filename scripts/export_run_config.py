import argparse
from pathlib import Path

from mlflow import MlflowClient

from avito_ranker.core.experiment_config import ConfigLoader
from avito_ranker.tracking.run_config_exporter import RunConfigExporter


def main() -> None:
    """Export an MLflow model run to a portable YAML configuration."""
    parser = argparse.ArgumentParser(description="Export a model run configuration to YAML.")
    parser.add_argument("run_id", help="MLflow run ID of a completed model experiment")
    parser.add_argument("output", type=Path, help="New YAML file inside configs")
    parser.add_argument(
        "--source-root", type=Path, help="Project root on the machine that produced the run"
    )
    args = parser.parse_args()
    project_dir = ConfigLoader.project_dir(args.output)
    config = ConfigLoader.load(project_dir / "configs" / "baselines" / "catboost.yaml")
    client = MlflowClient(tracking_uri=config.tracking.tracking_uri)
    RunConfigExporter(client, args.source_root or project_dir).export(args.run_id, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
