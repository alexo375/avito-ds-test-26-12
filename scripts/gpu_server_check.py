"""Check the remote project, GPU, data and tracking server without starting a run."""

import importlib
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Fail if the remote environment cannot run the GPU experiments."""
    print(f"Project: {ROOT}")
    print(f"Python: {sys.executable} ({sys.version.split()[0]})")
    package = importlib.import_module("avito_ranker")
    if package.__file__ is None:
        raise RuntimeError("Cannot determine the imported project location")
    package_path = Path(package.__file__).resolve()
    if not package_path.is_relative_to(ROOT / "src"):
        raise RuntimeError(f"Python imports the project from a different directory: {package_path}")
    print(f"Package: {package_path}")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch cannot access CUDA")
    print(f"CUDA: {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__})")
    subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader",
        ],
        check=True,
    )
    print("GPU compute processes (PID, process, memory):", flush=True)
    subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        check=True,
    )
    for dependency in ("catboost", "polars", "mlflow", "sentence_transformers"):
        importlib.import_module(dependency)
    print("Dependencies: OK")

    from avito_ranker.core.experiment_config import ConfigLoader

    config = ConfigLoader.load(ROOT / "configs" / "champions" / "catboost.yaml")
    if not config.data.train_path.is_file():
        raise FileNotFoundError(f"Training data not found: {config.data.train_path}")
    print("Training data: OK")
    with urlopen(f"{config.tracking.tracking_uri.rstrip('/')}/health", timeout=5) as response:
        if response.status != 200:
            raise RuntimeError(f"MLflow health check returned HTTP {response.status}")
    print("MLflow: OK")
    print("Jupyter kernel: select ~/ml_venv and restart it after changing imported code.")


if __name__ == "__main__":
    main()
