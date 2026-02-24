from __future__ import annotations

import numpy as np

from . import _brnperm_ext

TailMode = _brnperm_ext.TailMode
NullMode = _brnperm_ext.NullMode
CorrelationMode = _brnperm_ext.CorrelationMode


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson correlation between 1D arrays (float64)"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(_brnperm_ext.pearson_corr(x, y))


def make_permutation(n: int, seed: int) -> np.ndarray:
    """Deterministic permutation of range(n) as uint32"""
    return np.asarray(_brnperm_ext.make_permutation(int(n), int(seed)), dtype=np.uint32)


def center_and_normalize_rows(x: np.ndarray) -> np.ndarray:
    """Center and L2-normalize each row of a 2D array (float64)"""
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
    """Pairwise permutation p-values for candidate edges (Pearson)

    Returns:
      r_obs: float64 shape (E,)
      exceed: uint32 shape (E,)
      p_values: float64 shape (E,)
    """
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
    """Pooled null histogram from permuted correlations across candidate edges (Pearson)

    Returns:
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
    """Compute (N_t, FP_t, TP_t, FDR_t) for a list of thresholds"""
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


def bayesian_grouped_preprocess(
    counts: np.ndarray,
    group_offsets: np.ndarray,
    group_samples: np.ndarray,
    totals: np.ndarray | None = None,
    prior_mass: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Grouped Bayesian preprocessing for Bayesian correlation

    Inputs:
      counts: uint32 array shape (m_entities, n_samples)
      group_offsets: uint32 array shape (G+1,)
      group_samples: uint32 array shape (group_offsets[G],)
      totals: optional uint64 array shape (n_samples,) (if None, computed in C++)
      prior_mass: Dirichlet total prior mass (symmetric prior alpha0_i = prior_mass / m)

    Returns:
      Eu: float64 shape (m, G)
      varu: float64 shape (m, G)
      mean_Eu: float64 shape (m,)
      var_g_Eu: float64 shape (m,)
      Eg_varu: float64 shape (m,)
      var_gu: float64 shape (m,)
    """
    counts = np.asarray(counts, dtype=np.uint32)
    group_offsets = np.asarray(group_offsets, dtype=np.uint32)
    group_samples = np.asarray(group_samples, dtype=np.uint32)
    if totals is None:
        totals_arg = None
    else:
        totals_arg = np.asarray(totals, dtype=np.uint64)

    Eu, varu, mean_Eu, var_g_Eu, Eg_varu, var_gu = _brnperm_ext.bayesian_grouped_preprocess(
        counts, group_offsets, group_samples, totals_arg, float(prior_mass)
    )
    return (
        np.asarray(Eu, dtype=np.float64),
        np.asarray(varu, dtype=np.float64),
        np.asarray(mean_Eu, dtype=np.float64),
        np.asarray(var_g_Eu, dtype=np.float64),
        np.asarray(Eg_varu, dtype=np.float64),
        np.asarray(var_gu, dtype=np.float64),
    )


def bayesian_corr_candidates_fast(
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    var_gu: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
) -> np.ndarray:
    """Bayesian correlation (fast mode) for candidate edges

    Fast mode omits the within-group covariance term

    Returns:
      r_fast: float64 shape (E,)
    """
    Eu = np.asarray(Eu, dtype=np.float64)
    mean_Eu = np.asarray(mean_Eu, dtype=np.float64)
    var_gu = np.asarray(var_gu, dtype=np.float64)
    edges_i = np.asarray(edges_i, dtype=np.uint32)
    edges_j = np.asarray(edges_j, dtype=np.uint32)

    r = _brnperm_ext.bayesian_corr_candidates_fast(Eu, mean_Eu, var_gu, edges_i, edges_j)
    return np.asarray(r, dtype=np.float64)


def bayesian_corr_candidates_exact(
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    var_gu: np.ndarray,
    counts: np.ndarray,
    group_offsets: np.ndarray,
    group_samples: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    totals: np.ndarray | None = None,
    prior_mass: float = 1.0,
) -> np.ndarray:
    """Bayesian correlation (exact mode) for candidate edges

    Exact mode includes the within-group covariance term

    Returns:
      r_exact: float64 shape (E,)
    """
    Eu = np.asarray(Eu, dtype=np.float64)
    mean_Eu = np.asarray(mean_Eu, dtype=np.float64)
    var_gu = np.asarray(var_gu, dtype=np.float64)

    counts = np.asarray(counts, dtype=np.uint32)
    group_offsets = np.asarray(group_offsets, dtype=np.uint32)
    group_samples = np.asarray(group_samples, dtype=np.uint32)

    edges_i = np.asarray(edges_i, dtype=np.uint32)
    edges_j = np.asarray(edges_j, dtype=np.uint32)

    if totals is None:
        totals_arg = None
    else:
        totals_arg = np.asarray(totals, dtype=np.uint64)

    r = _brnperm_ext.bayesian_corr_candidates_exact(
        Eu,
        mean_Eu,
        var_gu,
        counts,
        group_offsets,
        group_samples,
        edges_i,
        edges_j,
        totals_arg,
        float(prior_mass),
    )
    return np.asarray(r, dtype=np.float64)


# ---------------------------------------------------------------------------
# Bayesian permutation testing bindings
# ---------------------------------------------------------------------------


def permutation_test_bayesian_candidates_fast(
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    var_gu: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    K: int,
    seed: int,
    tail_mode: TailMode = TailMode.OneSidedPositive,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairwise permutation p-values for candidate edges (BayesianFast)

    Permutes group indices in the cross-group covariance term only

    Returns:
      r_obs: float64 shape (E,)
      exceed: uint32 shape (E,)
      p_values: float64 shape (E,)
    """
    Eu = np.asarray(Eu, dtype=np.float64)
    mean_Eu = np.asarray(mean_Eu, dtype=np.float64)
    var_gu = np.asarray(var_gu, dtype=np.float64)
    edges_i = np.asarray(edges_i, dtype=np.uint32)
    edges_j = np.asarray(edges_j, dtype=np.uint32)

    r_obs, exceed, p_values = _brnperm_ext.permutation_test_bayesian_candidates_fast(
        Eu, mean_Eu, var_gu, edges_i, edges_j, int(K), int(seed), tail_mode
    )
    return (
        np.asarray(r_obs, dtype=np.float64),
        np.asarray(exceed, dtype=np.uint32),
        np.asarray(p_values, dtype=np.float64),
    )


def pooled_null_histogram_bayesian_candidates_fast(
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    var_gu: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    K: int,
    seed: int,
    tail_mode: TailMode = TailMode.OneSidedPositive,
    num_bins: int = 2001,
) -> tuple[np.ndarray, np.ndarray]:
    """Pooled null histogram from permuted correlations across candidate edges (BayesianFast)

    Returns:
      r_obs: float64 shape (E,)
      hist_counts: uint64 shape (num_bins,)
    """
    Eu = np.asarray(Eu, dtype=np.float64)
    mean_Eu = np.asarray(mean_Eu, dtype=np.float64)
    var_gu = np.asarray(var_gu, dtype=np.float64)
    edges_i = np.asarray(edges_i, dtype=np.uint32)
    edges_j = np.asarray(edges_j, dtype=np.uint32)

    r_obs, hist = _brnperm_ext.pooled_null_histogram_bayesian_candidates_fast(
        Eu, mean_Eu, var_gu, edges_i, edges_j, int(K), int(seed), tail_mode, int(num_bins)
    )
    return (np.asarray(r_obs, dtype=np.float64), np.asarray(hist, dtype=np.uint64))


def permutation_test_bayesian_candidates_exact(
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    var_gu: np.ndarray,
    counts: np.ndarray,
    group_offsets: np.ndarray,
    group_samples: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    K: int,
    seed: int,
    tail_mode: TailMode = TailMode.OneSidedPositive,
    totals: np.ndarray | None = None,
    prior_mass: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pairwise permutation p-values for candidate edges (BayesianExact)

    Permutes group indices in the cross-group covariance term only
    The within-sample covariance term Eg(covu(i,j,g)) not permuted

    Returns:
      r_obs: float64 shape (E,)
      exceed: uint32 shape (E,)
      p_values: float64 shape (E,)
    """
    Eu = np.asarray(Eu, dtype=np.float64)
    mean_Eu = np.asarray(mean_Eu, dtype=np.float64)
    var_gu = np.asarray(var_gu, dtype=np.float64)

    counts = np.asarray(counts, dtype=np.uint32)
    group_offsets = np.asarray(group_offsets, dtype=np.uint32)
    group_samples = np.asarray(group_samples, dtype=np.uint32)

    edges_i = np.asarray(edges_i, dtype=np.uint32)
    edges_j = np.asarray(edges_j, dtype=np.uint32)

    if totals is None:
        totals_arg = None
    else:
        totals_arg = np.asarray(totals, dtype=np.uint64)

    r_obs, exceed, p_values = _brnperm_ext.permutation_test_bayesian_candidates_exact(
        Eu,
        mean_Eu,
        var_gu,
        counts,
        group_offsets,
        group_samples,
        edges_i,
        edges_j,
        int(K),
        int(seed),
        tail_mode,
        totals_arg,
        float(prior_mass),
    )
    return (
        np.asarray(r_obs, dtype=np.float64),
        np.asarray(exceed, dtype=np.uint32),
        np.asarray(p_values, dtype=np.float64),
    )


def pooled_null_histogram_bayesian_candidates_exact(
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    var_gu: np.ndarray,
    counts: np.ndarray,
    group_offsets: np.ndarray,
    group_samples: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    K: int,
    seed: int,
    tail_mode: TailMode = TailMode.OneSidedPositive,
    num_bins: int = 2001,
    totals: np.ndarray | None = None,
    prior_mass: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Pooled null histogram from permuted correlations across candidate edges (BayesianExact)"""
    Eu = np.asarray(Eu, dtype=np.float64)
    mean_Eu = np.asarray(mean_Eu, dtype=np.float64)
    var_gu = np.asarray(var_gu, dtype=np.float64)

    counts = np.asarray(counts, dtype=np.uint32)
    group_offsets = np.asarray(group_offsets, dtype=np.uint32)
    group_samples = np.asarray(group_samples, dtype=np.uint32)

    edges_i = np.asarray(edges_i, dtype=np.uint32)
    edges_j = np.asarray(edges_j, dtype=np.uint32)

    if totals is None:
        totals_arg = None
    else:
        totals_arg = np.asarray(totals, dtype=np.uint64)

    r_obs, hist = _brnperm_ext.pooled_null_histogram_bayesian_candidates_exact(
        Eu,
        mean_Eu,
        var_gu,
        counts,
        group_offsets,
        group_samples,
        edges_i,
        edges_j,
        int(K),
        int(seed),
        tail_mode,
        int(num_bins),
        totals_arg,
        float(prior_mass),
    )
    return (np.asarray(r_obs, dtype=np.float64), np.asarray(hist, dtype=np.uint64))


def permutation_test_candidates(
    *,
    correlation_mode: CorrelationMode,
    null_mode: NullMode,
    tail_mode: TailMode,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    K: int,
    seed: int,
    num_bins: int = 2001,
    Z: np.ndarray | None = None,
    Eu: np.ndarray | None = None,
    mean_Eu: np.ndarray | None = None,
    var_gu: np.ndarray | None = None,
    counts: np.ndarray | None = None,
    group_offsets: np.ndarray | None = None,
    group_samples: np.ndarray | None = None,
    totals: np.ndarray | None = None,
    prior_mass: float = 1.0,
):
    """Unified permutation API for enums

    If null_mode == PairwisePvalues:
      returns (r_obs, exceed, p_values)

    If null_mode == PooledNull:
      returns (r_obs, hist_counts)
    """
    if correlation_mode == CorrelationMode.Pearson:
        if Z is None:
            raise ValueError("Z must be provided for CorrelationMode.Pearson")
        if null_mode == NullMode.PairwisePvalues:
            return permutation_test_pearson_candidates(
                Z, edges_i, edges_j, K=int(K), seed=int(seed), tail_mode=tail_mode
            )
        if null_mode == NullMode.PooledNull:
            return pooled_null_histogram_pearson_candidates(
                Z,
                edges_i,
                edges_j,
                K=int(K),
                seed=int(seed),
                tail_mode=tail_mode,
                num_bins=int(num_bins),
            )
        raise ValueError(f"Unknown NullMode: {null_mode}")

    if correlation_mode == CorrelationMode.BayesianFast:
        if Eu is None or mean_Eu is None or var_gu is None:
            raise ValueError("Eu, mean_Eu, and var_gu must be provided for CorrelationMode.BayesianFast")
        if null_mode == NullMode.PairwisePvalues:
            return permutation_test_bayesian_candidates_fast(
                Eu, mean_Eu, var_gu, edges_i, edges_j, K=int(K), seed=int(seed), tail_mode=tail_mode
            )
        if null_mode == NullMode.PooledNull:
            return pooled_null_histogram_bayesian_candidates_fast(
                Eu,
                mean_Eu,
                var_gu,
                edges_i,
                edges_j,
                K=int(K),
                seed=int(seed),
                tail_mode=tail_mode,
                num_bins=int(num_bins),
            )
        raise ValueError(f"Unknown NullMode: {null_mode}")

    if correlation_mode == CorrelationMode.BayesianExact:
        if Eu is None or mean_Eu is None or var_gu is None:
            raise ValueError("Eu, mean_Eu, and var_gu must be provided for CorrelationMode.BayesianExact")
        if counts is None or group_offsets is None or group_samples is None:
            raise ValueError("counts, group_offsets, and group_samples must be provided for CorrelationMode.BayesianExact")

        if null_mode == NullMode.PairwisePvalues:
            return permutation_test_bayesian_candidates_exact(
                Eu,
                mean_Eu,
                var_gu,
                counts,
                group_offsets,
                group_samples,
                edges_i,
                edges_j,
                K=int(K),
                seed=int(seed),
                tail_mode=tail_mode,
                totals=totals,
                prior_mass=float(prior_mass),
            )
        if null_mode == NullMode.PooledNull:
            return pooled_null_histogram_bayesian_candidates_exact(
                Eu,
                mean_Eu,
                var_gu,
                counts,
                group_offsets,
                group_samples,
                edges_i,
                edges_j,
                K=int(K),
                seed=int(seed),
                tail_mode=tail_mode,
                num_bins=int(num_bins),
                totals=totals,
                prior_mass=float(prior_mass),
            )
        raise ValueError(f"Unknown NullMode: {null_mode}")

    raise ValueError(f"Unknown CorrelationMode: {correlation_mode}")


def openmp_info() -> dict:
    """Return OpenMP runtime information for this brnperm build"""
    if not hasattr(_brnperm_ext, "openmp_info"):
        return {"enabled": False}
    d = _brnperm_ext.openmp_info()
    return dict(d)


def openmp_enabled() -> bool:
    """True if this brnperm build was compiled with OpenMP support"""
    info = openmp_info()
    return bool(info.get("enabled", False))


def set_num_threads(n: int) -> None:
    """Set the number of OpenMP threads used by brnperm"""
    if not hasattr(_brnperm_ext, "openmp_set_num_threads"):
        raise RuntimeError("OpenMP thread control is not available in this build")
    _brnperm_ext.openmp_set_num_threads(int(n))
