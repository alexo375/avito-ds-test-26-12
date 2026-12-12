import subprocess
import sys


def test_catboost_factory_does_not_import_other_ranker_libraries() -> None:
    code = """
import sys
from avito_ranker.adapters.adapter_factory import AdapterFactory
from avito_ranker.core.experiment_config import ModelConfig
AdapterFactory.create(ModelConfig(adapter='catboost_ranker'))
assert 'lightgbm' not in sys.modules
assert 'xgboost' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
