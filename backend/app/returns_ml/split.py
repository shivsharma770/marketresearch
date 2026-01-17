from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class TimeSplit:
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def time_based_split(n: int, train_frac: float = 0.85) -> TimeSplit:
    """
    Chronological split (no shuffling):
      train: first 85% (split internally into 70% train / 15% val for DL tuning)
      test: last 15%
    """
    if n <= 0:
        raise ValueError("n must be > 0")
    if not (0 < train_frac < 1):
        raise ValueError("Invalid fraction.")
    
    n_train_total = int(n * train_frac)
    n_test = n - n_train_total
    
    # We use 15% of the TOTAL data for validation (to keep test set 15%)
    # So: 70% train, 15% validation, 15% test
    n_val = int(n * 0.15)
    n_train = n_train_total - n_val

    if n_train < 1 or n_val < 1 or n_test < 1:
        raise ValueError("Not enough samples for 70/15/15 split.")
        
    idx = np.arange(n)
    return TimeSplit(
        train_idx=idx[:n_train],
        val_idx=idx[n_train : n_train + n_val],
        test_idx=idx[n_train + n_val :],
    )


def walk_forward_splits(
    n: int,
    *,
    initial_train: int,
    val_size: int,
    test_size: int,
    step: int,
) -> Iterator[TimeSplit]:
    """
    Expanding-window walk-forward splits.
    Each split yields train/val/test ranges with chronological order preserved.
    """
    if initial_train <= 0 or val_size <= 0 or test_size <= 0 or step <= 0:
        raise ValueError("All sizes must be > 0")
    start_train = 0
    train_end = initial_train
    while True:
        val_end = train_end + val_size
        test_end = val_end + test_size
        if test_end > n:
            break
        idx = np.arange(n)
        yield TimeSplit(
            train_idx=idx[start_train:train_end],
            val_idx=idx[train_end:val_end],
            test_idx=idx[val_end:test_end],
        )
        train_end += step


