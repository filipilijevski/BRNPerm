from __future__ import annotations

from typing import Tuple

import numpy as np

from .histogram import TailMode, histogram_bin_index_threshold, histogram_spec


def histogram_tail_sums(hist_counts: np.ndarray) -> np.ndarray:
    """
    Matches brnperm::histogram_tail_sums_into
    out_tail[b] = sum_{k=b..num_bins-1} hist[k]
    """
    h = np.asarray(hist_counts, dtype=np.uint64)
    if h.ndim != 1:
        raise ValueError("hist_counts must be 1D")
    nb = int(h.shape[0])
    out = np.zeros(nb, dtype=np.uint64)
    acc = np.uint64(0)
    for b in range(nb - 1, -1, -1):
        acc = acc + h[b]
        out[b] = acc
    return out


def pooled_null_prob_geq_from_tail_sums(
    t: float,
    tail_mode: TailMode,
    tail_sums: np.ndarray,
    num_bins: int,
    total_count: int,
) -> float:
    """
    Matches brnperm::pooled_null_prob_geq_from_tail_sums
    """
    nb = int(num_bins)
    if nb == 0 or int(total_count) == 0:
        return 0.0
    ts = np.asarray(tail_sums, dtype=np.uint64)
    if ts.ndim != 1 or int(ts.shape[0]) != nb:
        raise ValueError("tail_sums must be 1D length num_bins")
    spec = histogram_spec(TailMode(tail_mode), nb)
    idx = histogram_bin_index_threshold(float(t), spec)
    if idx >= nb:
        return 0.0
    tail_count = int(ts[idx])
    return float(tail_count) / float(int(total_count))


def fdr_curve_from_pooled_null_tail_sums(
    r_obs: np.ndarray,
    *,
    tail_mode: TailMode,
    null_tail_sums: np.ndarray,
    num_bins: int,
    K: int,
    thresholds: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Matches brnperm::fdr_curve_from_pooled_null_tail_sums_into

    Returns:
      N_t, FP_t, TP_t, FDR_t
    """
    robs = np.asarray(r_obs, dtype=np.float64)
    thr = np.asarray(thresholds, dtype=np.float64)

    nb = int(num_bins)
    if nb < 0:
        nb = 0

    tail = np.asarray(null_tail_sums, dtype=np.uint64)
    if tail.ndim != 1 or int(tail.shape[0]) != nb:
        raise ValueError("null_tail_sums must be 1D length num_bins")

    num_edges = int(robs.shape[0])
    Q = int(thr.shape[0])

    N_t = np.zeros(Q, dtype=np.uint64)
    FP_t = np.zeros(Q, dtype=np.float64)
    TP_t = np.zeros(Q, dtype=np.float64)
    FDR_t = np.zeros(Q, dtype=np.float64)

    spec = histogram_spec(TailMode(tail_mode), nb)

    tm = TailMode(tail_mode)

    for qi in range(Q):
        t = float(thr[qi])

        # N_t = count of observed edges with stat >= t
        if tm == TailMode.TwoSidedAbs:
            stat_obs = np.abs(robs)
        else:
            stat_obs = robs

        N = int(np.sum(stat_obs >= t))
        N_t[qi] = np.uint64(N)

        # FP_t from pooled null
        FP = 0.0
        if int(K) > 0 and nb > 0:
            idx = histogram_bin_index_threshold(t, spec)
            tail_count = int(tail[idx]) if idx < nb else 0
            FP = float(tail_count) / float(int(K))  # matches C++ tail_count / K
        FP_t[qi] = FP

        TP = float(N) - FP
        if TP < 0.0:
            TP = 0.0
        TP_t[qi] = TP

        FDR = 0.0
        if N > 0:
            FDR = FP / float(N)
            if FDR > 1.0:
                FDR = 1.0
        FDR_t[qi] = FDR

    return N_t, FP_t, TP_t, FDR_t


def fdr_curve_from_pooled_null_histogram(
    r_obs: np.ndarray,
    hist_counts: np.ndarray,
    K: int,
    tail_mode: TailMode,
    thresholds: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    wrapper matching brnperm python API:
    fdr_curve_from_pooled_null_histogram(r_obs, hist, K, tail_mode, thresholds)
    """
    h = np.asarray(hist_counts, dtype=np.uint64)
    nb = int(h.shape[0])
    tail = histogram_tail_sums(h)
    return fdr_curve_from_pooled_null_tail_sums(
        r_obs,
        tail_mode=TailMode(tail_mode),
        null_tail_sums=tail,
        num_bins=nb,
        K=int(K),
        thresholds=thresholds,
    )