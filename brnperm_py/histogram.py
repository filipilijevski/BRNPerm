from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable

import numpy as np # type: ignore


class TailMode(IntEnum):
    """
    Matches brnperm::TailMode
    """

    OneSidedPositive = 0
    TwoSidedAbs = 1


@dataclass(frozen=True)
class HistogramSpec:
    """
    Matches brnperm::HistogramSpec

    Uniform bins over [min_value, max_value]
    scale = num_bins / (max_value - min_value)
    """

    min_value: float
    max_value: float
    scale: float
    num_bins: int


def histogram_spec(tail_mode: TailMode, num_bins: int) -> HistogramSpec:
    nb = int(num_bins)
    if nb < 0:
        nb = 0

    if TailMode(tail_mode) == TailMode.OneSidedPositive:
        mn, mx = -1.0, 1.0
    else:
        mn, mx = 0.0, 1.0

    width = mx - mn
    scale = (float(nb) / width) if (nb > 0 and width > 0.0) else 0.0
    return HistogramSpec(min_value=mn, max_value=mx, scale=scale, num_bins=nb)


def histogram_bin_index_sample(value: float, spec: HistogramSpec) -> int:
    """
    Matches brnperm::histogram_bin_index_sample
    - Clamps to [0, num_bins-1]
    - NaN behaves like <= min (returns 0)
    """
    nb = int(spec.num_bins)
    if nb == 0:
        return 0

    v = float(value)
    if not (v > spec.min_value):  # includes NaN
        return 0
    if not (v < spec.max_value):  # includes NaN (but NaN already returned above)
        return nb - 1

    x = (v - spec.min_value) * spec.scale
    idx = int(x)
    if idx >= nb:
        idx = nb - 1
    if idx < 0:
        idx = 0
    return idx


def histogram_bin_index_threshold(t: float, spec: HistogramSpec) -> int:
    """
    Matches brnperm::histogram_bin_index_threshold
    - Returns num_bins as sentinel when t > max_value (empty tail)
    - NaN behaves like <= min (returns 0)
    """
    nb = int(spec.num_bins)
    if nb == 0:
        return 0

    tt = float(t)
    if not (tt > spec.min_value):  # includes NaN
        return 0
    if not (tt <= spec.max_value):  # includes NaN (but NaN returned above)
        return nb  # sentinel

    x = (tt - spec.min_value) * spec.scale
    idx = int(x)
    if idx >= nb:
        idx = nb - 1
    if idx < 0:
        idx = 0
    return idx


def histogram_bin_index_sample_array(values: np.ndarray, spec: HistogramSpec) -> np.ndarray:
    """
    Vectorized bin mapping for samples
    NaNs map to 0 (like <= min)
    """
    v = np.asarray(values, dtype=np.float64)
    nb = int(spec.num_bins)
    if nb <= 0:
        return np.zeros(v.shape, dtype=np.int64)

    idx = np.floor((v - spec.min_value) * spec.scale).astype(np.int64, copy=False)

    # NaNs and non-finite -> 0
    idx[~np.isfinite(v)] = 0

    # <= min -> 0 (C++ uses !(v > min))
    idx[~(v > spec.min_value)] = 0

    # >= max -> nb-1 (C++ uses !(v < max))
    idx[~(v < spec.max_value)] = nb - 1

    # clamp
    idx[idx < 0] = 0
    idx[idx >= nb] = nb - 1
    return idx