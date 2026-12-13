from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray


@dataclass(frozen=True)
class PreparedRankingData:
    """Feature matrices, labels and query groups for one temporal split."""

    x_train: NDArray[np.float64]
    y_train: NDArray[np.float64]
    train_groups: NDArray[np.int64]
    x_val: NDArray[np.float64]
    y_val: NDArray[np.float64]
    val_groups: NDArray[np.int64]
    validation_keys: pl.DataFrame
