from __future__ import annotations

import numpy as np

from . import _brnperm_ext


TailMode = _brnperm_ext.TailMode
NullMode = _brnperm_ext.NullMode


def version() -> str:
    """brnperm version from C++ extension to make sure this works """
    return str(_brnperm_ext.version())


def openmp_info(verbose: bool = True) -> dict:
    """return OpenMP and threading info from the C++ extension """
    return dict(_brnperm_ext.openmp_info(bool(verbose)))


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation between 1D arrays (float64) """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(_brnperm_ext.pearson_corr(x, y))


def make_permutation(n: int, seed: int) -> np.ndarray:
    """deterministic permutation of range(n) as uint32"""
    return np.asarray(_brnperm_ext.make_permutation(int(n), int(seed)), dtype=np.uint32)


def center_and_normalize_rows(x: np.ndarray) -> np.ndarray:
    """center and L2-normalize each row of 2D array (float64)"""
    x = np.asarray(x, dtype=np.float64)
    return np.asarray(_brnperm_ext.center_and_normalize_rows(x), dtype=np.float64)


def permutation_test_pearson_candidates(
    Z: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    K: int,
    seed: int,
    tail_mode: TailMode = TailMode.OneSidedPositive,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ pairwise permutation p-values for candidate edges """
    Z = np.asarray(Z, dtype=np.float64)
    edges_i = np.asarray(edges_i, dtype=np.uint32)
    edges_j = np.asarray(edges_j, dtype=np.uint32)
    r_obs, exceed, p_values = _brnperm_ext.permutation_test_pearson_candidates(
        Z, edges_i, edges_j, int(K), int(seed), tail_mode
    )
    return (
        np.asarray(r_obs, dtype=np.float64),
        np.asarray(exceed, dtype=np.uint32),
        np.asarray(p_values, dtype=np.float64),
    )


def pooled_null_histogram_pearson_candidates(
    Z: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    K: int,
    seed: int,
    tail_mode: TailMode = TailMode.OneSidedPositive,
    num_bins: int = 2001,
) -> tuple[np.ndarray, np.ndarray]:
    """pooled null histogram from permuted correlations across candidate edges

    returns:
      r_obs: float64 shape (E,)
      hist_counts: uint64 shape (num_bins,)
    """
    Z = np.asarray(Z, dtype=np.float64)
    edges_i = np.asarray(edges_i, dtype=np.uint32)
    edges_j = np.asarray(edges_j, dtype=np.uint32)
    r_obs, hist = _brnperm_ext.pooled_null_histogram_pearson_candidates(
        Z, edges_i, edges_j, int(K), int(seed), tail_mode, int(num_bins)
    )
    return (np.asarray(r_obs, dtype=np.float64), np.asarray(hist, dtype=np.uint64))


def fdr_curve_from_pooled_null_histogram(
    r_obs: np.ndarray,
    hist_counts: np.ndarray,
    K: int,
    tail_mode: TailMode,
    thresholds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """ N_t, FP_t, TP_t, FDR_t for a list of thresholds"""
    r_obs = np.asarray(r_obs, dtype=np.float64)
    hist_counts = np.asarray(hist_counts, dtype=np.uint64)
    thresholds = np.asarray(thresholds, dtype=np.float64)

    N_t, FP_t, TP_t, FDR_t = _brnperm_ext.fdr_curve_from_pooled_null_histogram(
        r_obs, hist_counts, int(K), tail_mode, thresholds
    )
    return (
        np.asarray(N_t, dtype=np.uint64),
        np.asarray(FP_t, dtype=np.float64),
        np.asarray(TP_t, dtype=np.float64),
        np.asarray(FDR_t, dtype=np.float64),
    )
