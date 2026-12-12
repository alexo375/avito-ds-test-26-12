from time import perf_counter
from typing import Any

import mlflow
import optuna
from mlflow import MlflowClient

from avito_ranker.adapters.adapter_factory import AdapterFactory
from avito_ranker.core.experiment_config import ExperimentConfig
from avito_ranker.data.polars_data_loader import PolarsDataLoader
from avito_ranker.pipeline.experiment_pipeline import ExperimentPipeline
from avito_ranker.tracking.mlflow_tracker import MlflowTracker
from avito_ranker.tracking.null_tracker import NullTracker


def tree_parameters(model: str, trial: optuna.Trial, *, extended: bool = False) -> dict[str, Any]:
    """Suggest CPU ranking parameters for a supported tree model."""
    rate = trial.suggest_float("learning_rate", 0.015 if extended else 0.02, 0.15, log=True)
    if model == "catboost":
        return {
            "learning_rate": rate,
            "depth": trial.suggest_int("depth", 3 if extended else 4, 8),
            "iterations": trial.suggest_int("iterations", 50 if extended else 150, 600, step=50),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1, 20, log=True),
        }
    if model == "lightgbm":
        return {
            "learning_rate": rate,
            "num_leaves": trial.suggest_int("num_leaves", 7 if extended else 15, 127, log=True),
            "n_estimators": trial.suggest_int(
                "n_estimators", 50 if extended else 150, 600, step=50
            ),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 20, 220 if extended else 150
            ),
            "reg_lambda": (
                trial.suggest_float("reg_lambda", 0, 20)
                if extended
                else trial.suggest_float("reg_lambda", 0.01, 20, log=True)
            ),
        }
    if model == "xgboost":
        return {
            "learning_rate": rate,
            "max_depth": trial.suggest_int("max_depth", 2 if extended else 3, 8),
            "n_estimators": trial.suggest_int(
                "n_estimators", 50 if extended else 150, 600, step=50
            ),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 30, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 20, log=True),
        }
    raise ValueError(f"Unsupported model: {model}")


class TreeTuning:
    """Run a sequential Optuna study and record its history in MLflow."""

    def __init__(
        self, config: ExperimentConfig, model: str, seed: int, *, extended: bool = False
    ) -> None:
        self.config = config
        self.model = model
        self.seed = seed
        self.extended = extended

    def run(
        self,
        n_trials: int,
        loader: PolarsDataLoader | None = None,
        initial_trials: list[dict[str, Any]] | None = None,
    ) -> optuna.Study:
        """Evaluate trials and return the study; propagate training and tracking errors."""
        if not self.config.tracking.enabled:
            raise ValueError("Optuna tuning requires MLflow tracking")
        tracker = MlflowTracker(self.config.tracking.tracking_uri)
        run_name = f"Optuna {'расширенный ' if self.extended else ''}· {self.model}"
        tracker.start_run(self.config.tracking.experiment_name, run_name)
        run = mlflow.active_run()
        if run is None:
            raise RuntimeError("MLflow study run was not created")
        run_id = run.info.run_id
        client = MlflowClient(tracking_uri=self.config.tracking.tracking_uri)
        try:
            tracker.log_params(
                {
                    "model": self.model,
                    "seed": self.seed,
                    "n_trials": n_trials,
                    "sample_fraction": self.config.split.sample_fraction,
                    "extended_search": self.extended,
                }
            )
            mlflow.log_dict(self.config.model_dump(mode="json"), "experiment_config.json")
            started_preparation = perf_counter()
            pipeline = ExperimentPipeline(
                self.config, AdapterFactory.create(self.config.model), NullTracker(), loader=loader
            )
            prepared = pipeline.prepare_data()
            tracker.log_metrics({"preparation_seconds": perf_counter() - started_preparation})
            study = optuna.create_study(
                direction="maximize", sampler=optuna.samplers.TPESampler(seed=self.seed)
            )
            for params in initial_trials or []:
                study.enqueue_trial(params)

            def objective(trial: optuna.Trial) -> float:
                config = self.config.model_copy(deep=True)
                is_baseline = (
                    initial_trials is not None
                    and trial.number < len(initial_trials)
                    and not initial_trials[trial.number]
                )
                if not is_baseline:
                    config.model.params.update(
                        tree_parameters(self.model, trial, extended=self.extended)
                    )
                trial.set_user_attr("baseline", is_baseline)
                if self.model == "catboost":
                    config.model.params["task_type"] = "CPU"
                elif self.model == "lightgbm":
                    config.model.params["device_type"] = "cpu"
                elif self.model == "xgboost":
                    config.model.params["device"] = "cpu"
                config.tracking.enabled = False
                started = perf_counter()
                trial_pipeline = ExperimentPipeline(
                    config, AdapterFactory.create(config.model), NullTracker()
                )
                score, _ = trial_pipeline.fit_prepared(prepared)
                elapsed = perf_counter() - started
                trial.set_user_attr("seconds", elapsed)
                client.log_metric(run_id, "trial_ndcg_at_10", score, step=trial.number)
                best = max([score, *(t.value for t in study.trials if t.value is not None)])
                client.log_metric(run_id, "best_ndcg_at_10", best, step=trial.number)
                client.log_metric(
                    run_id, "trial_seconds", perf_counter() - started, step=trial.number
                )
                records = [
                    {
                        "number": t.number,
                        "value": t.value,
                        "params": t.params,
                        "baseline": t.user_attrs.get("baseline", False),
                        "seconds": t.user_attrs.get("seconds"),
                    }
                    for t in study.trials
                    if t.value is not None
                ]
                records.append(
                    {
                        "number": trial.number,
                        "value": score,
                        "params": trial.params,
                        "baseline": is_baseline,
                        "seconds": elapsed,
                    }
                )
                client.log_dict(run_id, {"trials": records}, "trials.json")
                return score

            study.optimize(objective, n_trials=n_trials)
            client.log_dict(run_id, study.best_params, "best_params.json")
            tracker.end_run()
            return study
        except BaseException as error:
            try:
                if mlflow.active_run() is not None:
                    tracker.end_run(failed=True)
                else:
                    client.set_terminated(run_id, status="FAILED")
            except Exception as tracking_error:
                error.add_note(f"Could not mark the study run as failed: {tracking_error}")
            raise
