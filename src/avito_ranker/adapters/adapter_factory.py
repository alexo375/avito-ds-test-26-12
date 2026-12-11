from avito_ranker.adapters.catboost_ranker_adapter import CatBoostRankerAdapter
from avito_ranker.adapters.lgbm_ranker_adapter import LgbRankerAdapter
from avito_ranker.adapters.linear_ranker_adapter import LinearRankerAdapter
from avito_ranker.adapters.logistic_ranker_adapter import LogisticRankerAdapter
from avito_ranker.adapters.pctr_baseline_adapter import PctrBaselineAdapter
from avito_ranker.adapters.xgb_ranker_adapter import XgbRankerAdapter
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
            return PctrBaselineAdapter()
        if name == "linear_ridge":
            return LinearRankerAdapter(alpha=float(params.get("alpha", 1.0)))
        if name == "logistic_regression":
            return LogisticRankerAdapter(
                c=float(params.get("C", 1.0)),
                max_iter=int(params.get("max_iter", 500)),
                use_target_weights=bool(params.get("use_target_weights", True)),
            )
        if name == "lgbm_ranker":
            return LgbRankerAdapter(params=params)
        if name == "catboost_ranker":
            return CatBoostRankerAdapter(params=params)
        if name == "xgb_ranker":
            return XgbRankerAdapter(params=params)
        raise ValueError(f"Unknown adapter: {name}")
