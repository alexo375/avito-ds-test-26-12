from avito_ranker.core.experiment_config import ModelConfig
from avito_ranker.core.interfaces import ExperimentAdapter


class AdapterFactory:
    """Create ranker adapters from experiment model configurations."""

    @staticmethod
    def create(config: ModelConfig) -> ExperimentAdapter:
        """Create the configured adapter or raise ValueError for an unknown name."""
        name = config.adapter
        params = config.params
        if name == "pctr_baseline":
            from avito_ranker.adapters.baselines.pctr_baseline_adapter import PctrBaselineAdapter

            return PctrBaselineAdapter()
        if name == "linear_ridge":
            from avito_ranker.adapters.baselines.linear_ranker_adapter import LinearRankerAdapter

            return LinearRankerAdapter(alpha=float(params.get("alpha", 1.0)))
        if name == "logistic_regression":
            from avito_ranker.adapters.baselines.logistic_ranker_adapter import (
                LogisticRankerAdapter,
            )

            return LogisticRankerAdapter(
                c=float(params.get("C", 1.0)),
                max_iter=int(params.get("max_iter", 500)),
                use_target_weights=bool(params.get("use_target_weights", True)),
            )
        if name == "lgbm_ranker":
            from avito_ranker.adapters.trees.lgbm_ranker_adapter import LgbRankerAdapter

            return LgbRankerAdapter(params=params)
        if name == "catboost_ranker":
            from avito_ranker.adapters.trees.catboost_ranker_adapter import CatBoostRankerAdapter

            return CatBoostRankerAdapter(params=params)
        if name == "xgb_ranker":
            from avito_ranker.adapters.trees.xgb_ranker_adapter import XgbRankerAdapter

            return XgbRankerAdapter(params=params)
        if name == "mlp_ranker":
            from avito_ranker.adapters.mlp_ranker_adapter import MlpRankerAdapter

            return MlpRankerAdapter(params=params)
        raise ValueError(f"Unknown adapter: {name}")
