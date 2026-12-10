import argparse
from pathlib import Path

from avito_ranker.adapters.linear_ranker_adapter import LinearRankerAdapter
from avito_ranker.adapters.pctr_baseline_adapter import PctrBaselineAdapter
from avito_ranker.core.experiment_config import ConfigLoader
from avito_ranker.core.interfaces import ExperimentAdapter, ExperimentTracker
from avito_ranker.pipeline.experiment_pipeline import ExperimentPipeline
from avito_ranker.tracking.mlflow_tracker import MlflowTracker
from avito_ranker.tracking.null_tracker import NullTracker


def build_adapter(name: str, params: dict[str, object]) -> ExperimentAdapter:
    """Instantiate an ExperimentAdapter by config name."""
    if name == "pctr_baseline":
        return PctrBaselineAdapter()
    if name == "linear_ridge":
        alpha = float(params.get("alpha", 1.0))  # type: ignore[arg-type]
        return LinearRankerAdapter(alpha=alpha)
    raise ValueError(f"Unknown adapter: {name}")


def main() -> None:
    """Run an experiment from a YAML configuration file."""
    parser = argparse.ArgumentParser(description="Run Avito search ranking experiment.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    args = parser.parse_args()

    config = ConfigLoader.load(args.config)
    adapter = build_adapter(config.model.adapter, config.model.params)
    tracker: ExperimentTracker = (
        MlflowTracker(config.tracking.tracking_uri)
        if config.tracking.enabled
        else NullTracker()
    )
    pipeline = ExperimentPipeline(config=config, adapter=adapter, tracker=tracker)
    val_ndcg = pipeline.run()
    print(f"val_ndcg@10 = {val_ndcg:.6f}")


if __name__ == "__main__":
    main()
