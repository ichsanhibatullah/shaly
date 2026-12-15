"""Internal helpers for array handling."""

from __future__ import annotations

from typing import Union

import numpy as np
import pandas as pd

ArrayLike = Union[float, np.ndarray, pd.Series]


def as_float_array(x: ArrayLike) -> np.ndarray:
    """Return ``x`` as a float ndarray (a 0-d array for scalars)."""
    if isinstance(x, pd.Series):
        return x.to_numpy(dtype=float)
    return np.asarray(x, dtype=float)


def restore_type(result: np.ndarray, like: ArrayLike, name: str | None = None) -> ArrayLike:
    """Give ``result`` the container type of ``like`` (Series, ndarray or float)."""
    if isinstance(like, pd.Series):
        return pd.Series(result, index=like.index, name=name)
    result = np.asarray(result, dtype=float)
    if result.ndim == 0:
        return float(result)
    return result


def first_series(*args: ArrayLike) -> ArrayLike:
    """Return the first pandas Series among ``args`` (to restore type/index), else ``args[0]``."""
    for a in args:
        if isinstance(a, pd.Series):
            return a
    return args[0]


def clip01(x: np.ndarray) -> np.ndarray:
    """Clip to [0, 1], keeping NaN."""
    return np.clip(x, 0.0, 1.0)
