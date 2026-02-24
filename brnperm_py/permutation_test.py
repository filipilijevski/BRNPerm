from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .bayesian_grouped import bayesian_grouped_preprocess
from .deterministic_rng import SplitMix64, fill_identity_permutation, shuffle_inplace
from .enums import CorrelationMode, NullMode
from .histogram import TailMode, histogram_bin_index_sample_array, histogram_spec


def _as_u32_1d(x: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(x)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1D")
    if a.dtype != np.uint32:
        a = a.astype(np.uint32, copy=False)
    return a


def _as_u64_1d(x: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(x)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1D")
    if a.dtype != np.uint64:
        a = a.astype(np.uint64, copy=False)
    return a


def _validate_edges(edges_i: np.ndarray, edges_j: np.ndarray, rows: int) -> None:
    if edges_i.shape != edges_j.shape:
        raise ValueError("edges_i and edges_j must have the same shape")
    if edges_i.size == 0:
        return
    ei = edges_i.astype(np.int64, copy=False)
    ej = edges_j.astype(np.int64, copy=False)
    if np.any(ei < 0) or np.any(ej < 0) or np.any(ei >= rows) or np.any(ej >= rows):
        raise ValueError("edge index out of range for rows")


def _bayesian_denom_inv_candidates(var_gu: np.ndarray, edges_i: np.ndarray, edges_j: np.ndarray) -> np.ndarray:
    v = np.asarray(var_gu, dtype=np.float64)
    vi = v[edges_i.astype(np.int64, copy=False)]
    vj = v[edges_j.astype(np.int64, copy=False)]
    denom = np.sqrt(vi * vj)
    out = np.zeros_like(denom, dtype=np.float64)
    good = denom > 0.0
    out[good] = 1.0 / denom[good]
    return out


def _precompute_inv_arrays_exact(
    totals_u64: np.ndarray, prior_mass: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Matches precompute_inv_arrays_exact in permutation_test.cpp
    inv_denom[s] = 1 / (alpha0^2 * (alpha0 + 1))
    """
    totals = np.asarray(totals_u64, dtype=np.uint64)
    alpha0 = totals.astype(np.float64) + float(prior_mass)

    inv0 = np.zeros_like(alpha0, dtype=np.float64)
    good0 = alpha0 > 0.0
    inv0[good0] = 1.0 / alpha0[good0]

    alpha0p1 = alpha0 + 1.0
    invp1 = np.zeros_like(alpha0p1, dtype=np.float64)
    goodp1 = alpha0p1 > 0.0
    invp1[goodp1] = 1.0 / alpha0p1[goodp1]

    inv_denom = inv0 * inv0 * invp1
    return inv0, inv_denom


def _bayesian_Eg_covu_candidates(
    counts: np.ndarray,
    totals_u64: np.ndarray,
    group_offsets: np.ndarray,
    group_samples: np.ndarray,
    prior_mass: float,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    inv_denom: np.ndarray,
) -> np.ndarray:
    """
    Matches bayesian_Eg_covu_candidates_into in permutation_test.cpp
    Produces Eg_covu per edge (not permuted)
    Handles i==j variance case as in C++.
    """
    c = np.asarray(counts)
    if c.dtype != np.uint32:
        c = c.astype(np.uint32, copy=False)
    rows, cols = int(c.shape[0]), int(c.shape[1])

    go = np.asarray(group_offsets, dtype=np.uint32)
    gs = np.asarray(group_samples, dtype=np.uint32)
    num_groups = int(go.size) - 1

    if edges_i.size == 0 or rows == 0 or cols == 0 or num_groups == 0:
        return np.zeros(edges_i.shape[0], dtype=np.float64)

    inv_G = 1.0 / float(num_groups)
    a0 = float(prior_mass) / float(rows)

    totals_f = np.asarray(totals_u64, dtype=np.uint64).astype(np.float64)

    Eg = np.zeros(edges_i.shape[0], dtype=np.float64)

    # loop edges
    for e in range(int(edges_i.shape[0])):
        i = int(edges_i[e])
        j = int(edges_j[e])

        row_i = c[i, :]
        row_j = c[j, :]

        sum_covu_over_g = 0.0

        for g in range(num_groups):
            start = int(go[g])
            end = int(go[g + 1])
            if end <= start:
                continue

            ng = float(end - start)
            inv_ng2 = 1.0 / (ng * ng)

            sidx = gs[start:end].astype(np.int64, copy=False)

            alpha_i = row_i[sidx].astype(np.float64) + a0

            if i == j:
                alpha0 = totals_f[sidx] + float(prior_mass)
                alpha0_minus_alpha = alpha0 - alpha_i
                sum_cov_samples = np.sum(alpha_i * alpha0_minus_alpha * inv_denom[sidx], dtype=np.float64)
            else:
                alpha_j = row_j[sidx].astype(np.float64) + a0
                sum_cov_samples = np.sum(-(alpha_i * alpha_j) * inv_denom[sidx], dtype=np.float64)

            sum_covu_over_g += float(sum_cov_samples) * inv_ng2

        Eg[e] = sum_covu_over_g * inv_G

    return Eg


def _bayesian_r_obs_fast(
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    denom_inv: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
) -> np.ndarray:
    """
    Observed BayesianFast correlations for candidate edges matching permutation_test.cpp
    r_obs = cov_g(Eu_i, Eu_j) / sqrt(var_gu[i]*var_gu[j])
    Here denom_inv is precomputed as 1/sqrt(var_gu[i]*var_gu[j]).
    """
    E = int(edges_i.shape[0])
    if E == 0:
        return np.zeros(0, dtype=np.float64)

    Eu_f = np.asarray(Eu, dtype=np.float64)
    mean_f = np.asarray(mean_Eu, dtype=np.float64)
    G = int(Eu_f.shape[1])
    inv_G = 1.0 / float(G)

    idx_i = edges_i.astype(np.int64, copy=False)
    idx_j = edges_j.astype(np.int64, copy=False)

    # compute dot across groups for each edge
    xi = Eu_f[idx_i, :]
    xj = Eu_f[idx_j, :]

    exy = np.sum(xi * xj, axis=1, dtype=np.float64) * inv_G
    cov = exy - (mean_f[idx_i] * mean_f[idx_j])

    r = cov * denom_inv
    r[~(denom_inv > 0.0)] = 0.0
    return r


def _bayesian_r_obs_exact(
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    denom_inv: np.ndarray,
    Eg_covu: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
) -> np.ndarray:
    E = int(edges_i.shape[0])
    if E == 0:
        return np.zeros(0, dtype=np.float64)

    Eu_f = np.asarray(Eu, dtype=np.float64)
    mean_f = np.asarray(mean_Eu, dtype=np.float64)
    G = int(Eu_f.shape[1])
    inv_G = 1.0 / float(G)

    idx_i = edges_i.astype(np.int64, copy=False)
    idx_j = edges_j.astype(np.int64, copy=False)

    xi = Eu_f[idx_i, :]
    xj = Eu_f[idx_j, :]

    exy = np.sum(xi * xj, axis=1, dtype=np.float64) * inv_G
    cov_g = exy - (mean_f[idx_i] * mean_f[idx_j])

    numerator = cov_g + np.asarray(Eg_covu, dtype=np.float64)
    r = numerator * denom_inv
    r[~(denom_inv > 0.0)] = 0.0

    # enforce r(i,i)=1 like C++ when i==j (rare since candidate edges should usually be i<j)
    same = idx_i == idx_j
    r[same & (denom_inv > 0.0)] = 1.0
    return r


def permutation_test_bayesian_candidates_fast(
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    var_gu: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    *,
    K: int,
    seed: int,
    tail_mode: TailMode,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pure Python version of permutation_test_bayesian_candidates_fast_into
    Returns (r_obs, exceed, p_values)
    """
    Eu_f = np.asarray(Eu, dtype=np.float64)
    mean_f = np.asarray(mean_Eu, dtype=np.float64)
    var_f = np.asarray(var_gu, dtype=np.float64)

    if Eu_f.ndim != 2:
        raise ValueError("Eu must be 2D (rows x groups)")
    rows, num_groups = int(Eu_f.shape[0]), int(Eu_f.shape[1])

    ei = _as_u32_1d(edges_i, "edges_i")
    ej = _as_u32_1d(edges_j, "edges_j")
    _validate_edges(ei, ej, rows)

    E = int(ei.shape[0])
    if E == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.float64)

    if rows == 0 or num_groups == 0:
        r_obs = np.zeros(E, dtype=np.float64)
        exceed = np.zeros(E, dtype=np.uint32)
        pvals = np.ones(E, dtype=np.float64)
        return r_obs, exceed, pvals

    denom_inv = _bayesian_denom_inv_candidates(var_f, ei, ej)
    r_obs = _bayesian_r_obs_fast(Eu_f, mean_f, denom_inv, ei, ej)

    exceed = np.zeros(E, dtype=np.uint32)

    tm = TailMode(tail_mode)
    if tm == TailMode.TwoSidedAbs:
        thresh = np.abs(r_obs)
    else:
        thresh = r_obs.copy()

    # permutation buffer is a list for deterministic shuffle
    perm = fill_identity_permutation(num_groups)
    rng = SplitMix64(int(seed) & ((1 << 64) - 1))

    inv_G = 1.0 / float(num_groups)

    # Block over edges to reduce peak memory
    block = 100_000

    idx_i_all = ei.astype(np.int64, copy=False)
    idx_j_all = ej.astype(np.int64, copy=False)

    good = denom_inv > 0.0

    for _k in range(int(K)):
        shuffle_inplace(perm, rng)
        perm_idx = np.asarray(perm, dtype=np.int64)

        # Permute xj only (dot_perm_gather)
        Eu_perm = Eu_f[:, perm_idx]

        for s in range(0, E, block):
            t = min(E, s + block)
            idx_i = idx_i_all[s:t]
            idx_j = idx_j_all[s:t]

            good_blk = good[s:t]
            if not np.any(good_blk):
                continue

            xi = Eu_f[idx_i, :]  # (B, G)
            xj_p = Eu_perm[idx_j, :]  # (B, G) == xj[:, perm]

            exy = np.sum(xi * xj_p, axis=1, dtype=np.float64) * inv_G
            cov = exy - (mean_f[idx_i] * mean_f[idx_j])
            r_perm = cov * denom_inv[s:t]

            if tm == TailMode.TwoSidedAbs:
                hit = np.abs(r_perm) >= thresh[s:t]
            else:
                hit = r_perm >= r_obs[s:t]

            # skip denom_inv==0.0 edges (C++ continues)
            hit = hit & good_blk
            exceed[s:t] += hit.astype(np.uint32)

    denom = float(K) + 1.0
    pvals = (1.0 + exceed.astype(np.float64)) / denom
    return r_obs, exceed, pvals


def pooled_null_histogram_bayesian_candidates_fast(
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    var_gu: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    *,
    K: int,
    seed: int,
    tail_mode: TailMode,
    num_bins: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pure Python version of pooled_null_histogram_bayesian_candidates_fast_into
    Returns (r_obs, hist_counts)
    """
    Eu_f = np.asarray(Eu, dtype=np.float64)
    mean_f = np.asarray(mean_Eu, dtype=np.float64)
    var_f = np.asarray(var_gu, dtype=np.float64)

    if Eu_f.ndim != 2:
        raise ValueError("Eu must be 2D (rows x groups)")
    rows, num_groups = int(Eu_f.shape[0]), int(Eu_f.shape[1])

    ei = _as_u32_1d(edges_i, "edges_i")
    ej = _as_u32_1d(edges_j, "edges_j")
    _validate_edges(ei, ej, rows)

    E = int(ei.shape[0])
    nb = int(num_bins)
    if E == 0 or nb <= 0:
        return np.zeros(E, dtype=np.float64), np.zeros(nb, dtype=np.uint64)

    if rows == 0 or num_groups == 0:
        return np.zeros(E, dtype=np.float64), np.zeros(nb, dtype=np.uint64)

    denom_inv = _bayesian_denom_inv_candidates(var_f, ei, ej)
    r_obs = _bayesian_r_obs_fast(Eu_f, mean_f, denom_inv, ei, ej)

    hist = np.zeros(nb, dtype=np.uint64)
    spec = histogram_spec(TailMode(tail_mode), nb)

    perm = fill_identity_permutation(num_groups)
    rng = SplitMix64(int(seed) & ((1 << 64) - 1))

    inv_G = 1.0 / float(num_groups)

    block = 100_000
    idx_i_all = ei.astype(np.int64, copy=False)
    idx_j_all = ej.astype(np.int64, copy=False)

    good = denom_inv > 0.0

    for _k in range(int(K)):
        shuffle_inplace(perm, rng)
        perm_idx = np.asarray(perm, dtype=np.int64)
        Eu_perm = Eu_f[:, perm_idx]

        for s in range(0, E, block):
            t = min(E, s + block)
            idx_i = idx_i_all[s:t]
            idx_j = idx_j_all[s:t]

            xi = Eu_f[idx_i, :]
            xj_p = Eu_perm[idx_j, :]

            exy = np.sum(xi * xj_p, axis=1, dtype=np.float64) * inv_G
            cov = exy - (mean_f[idx_i] * mean_f[idx_j])

            r_perm_full = cov * denom_inv[s:t]
            # denom_inv==0 -> r_perm treated as 0.0 in histogram (matches C++)
            r_perm_full[~good[s:t]] = 0.0

            tm = TailMode(tail_mode)
            stat = np.abs(r_perm_full) if tm == TailMode.TwoSidedAbs else r_perm_full

            bins = histogram_bin_index_sample_array(stat, spec)
            hist += np.bincount(bins.astype(np.int64, copy=False), minlength=nb).astype(np.uint64)

    return r_obs, hist


def permutation_test_bayesian_candidates_exact(
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    var_gu: np.ndarray,
    counts: np.ndarray,
    totals: np.ndarray,
    group_offsets: np.ndarray,
    group_samples: np.ndarray,
    *,
    prior_mass: float,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    K: int,
    seed: int,
    tail_mode: TailMode,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Pure Python version of permutation_test_bayesian_candidates_exact_into
    Returns (r_obs, exceed, p_values)
    """
    Eu_f = np.asarray(Eu, dtype=np.float64)
    mean_f = np.asarray(mean_Eu, dtype=np.float64)
    var_f = np.asarray(var_gu, dtype=np.float64)

    if Eu_f.ndim != 2:
        raise ValueError("Eu must be 2D (rows x groups)")
    rows, num_groups = int(Eu_f.shape[0]), int(Eu_f.shape[1])

    ei = _as_u32_1d(edges_i, "edges_i")
    ej = _as_u32_1d(edges_j, "edges_j")
    _validate_edges(ei, ej, rows)

    E = int(ei.shape[0])
    if E == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.float64)

    c = np.asarray(counts, dtype=np.uint32)
    if c.ndim != 2:
        raise ValueError("counts must be 2D")
    cols = int(c.shape[1])
    if int(c.shape[0]) != rows:
        raise ValueError("counts rows must match Eu rows")

    go = _as_u32_1d(group_offsets, "group_offsets")
    gs = _as_u32_1d(group_samples, "group_samples")
    if int(go.size) != num_groups + 1:
        raise ValueError("group_offsets length must be num_groups + 1")

    totals_u64 = _as_u64_1d(totals, "totals")
    if int(totals_u64.size) != cols:
        raise ValueError("totals length must be cols")

    if rows == 0 or cols == 0 or num_groups == 0:
        r_obs = np.zeros(E, dtype=np.float64)
        exceed = np.zeros(E, dtype=np.uint32)
        pvals = np.ones(E, dtype=np.float64)
        return r_obs, exceed, pvals

    denom_inv = _bayesian_denom_inv_candidates(var_f, ei, ej)

    # precompute inv_denom
    _inv_alpha0, inv_denom = _precompute_inv_arrays_exact(totals_u64, float(prior_mass))

    # precompute Eg_covu per edge (not permuted)
    Eg_covu = _bayesian_Eg_covu_candidates(
        c, totals_u64, go, gs, float(prior_mass), ei, ej, inv_denom
    )

    r_obs = _bayesian_r_obs_exact(Eu_f, mean_f, denom_inv, Eg_covu, ei, ej)

    exceed = np.zeros(E, dtype=np.uint32)

    tm = TailMode(tail_mode)
    if tm == TailMode.TwoSidedAbs:
        thresh = np.abs(r_obs)
    else:
        thresh = r_obs.copy()

    perm = fill_identity_permutation(num_groups)
    rng = SplitMix64(int(seed) & ((1 << 64) - 1))

    inv_G = 1.0 / float(num_groups)

    block = 50_000  # exact is heavier

    idx_i_all = ei.astype(np.int64, copy=False)
    idx_j_all = ej.astype(np.int64, copy=False)

    good = denom_inv > 0.0

    for _k in range(int(K)):
        shuffle_inplace(perm, rng)
        perm_idx = np.asarray(perm, dtype=np.int64)
        Eu_perm = Eu_f[:, perm_idx]

        for s in range(0, E, block):
            t = min(E, s + block)
            idx_i = idx_i_all[s:t]
            idx_j = idx_j_all[s:t]

            good_blk = good[s:t]
            if not np.any(good_blk):
                continue

            xi = Eu_f[idx_i, :]
            xj_p = Eu_perm[idx_j, :]

            exy = np.sum(xi * xj_p, axis=1, dtype=np.float64) * inv_G
            cov_g = exy - (mean_f[idx_i] * mean_f[idx_j])
            numerator = cov_g + Eg_covu[s:t]

            r_perm = numerator * denom_inv[s:t]

            if tm == TailMode.TwoSidedAbs:
                hit = np.abs(r_perm) >= thresh[s:t]
            else:
                hit = r_perm >= r_obs[s:t]

            hit = hit & good_blk
            exceed[s:t] += hit.astype(np.uint32)

    denom = float(K) + 1.0
    pvals = (1.0 + exceed.astype(np.float64)) / denom
    return r_obs, exceed, pvals


def pooled_null_histogram_bayesian_candidates_exact(
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    var_gu: np.ndarray,
    counts: np.ndarray,
    totals: np.ndarray,
    group_offsets: np.ndarray,
    group_samples: np.ndarray,
    *,
    prior_mass: float,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    K: int,
    seed: int,
    tail_mode: TailMode,
    num_bins: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pure Python version of pooled_null_histogram_bayesian_candidates_exact_into
    Returns (r_obs, hist_counts)
    """
    Eu_f = np.asarray(Eu, dtype=np.float64)
    mean_f = np.asarray(mean_Eu, dtype=np.float64)
    var_f = np.asarray(var_gu, dtype=np.float64)

    if Eu_f.ndim != 2:
        raise ValueError("Eu must be 2D (rows x groups)")
    rows, num_groups = int(Eu_f.shape[0]), int(Eu_f.shape[1])

    ei = _as_u32_1d(edges_i, "edges_i")
    ej = _as_u32_1d(edges_j, "edges_j")
    _validate_edges(ei, ej, rows)

    E = int(ei.shape[0])
    nb = int(num_bins)
    if E == 0 or nb <= 0:
        return np.zeros(E, dtype=np.float64), np.zeros(nb, dtype=np.uint64)

    c = np.asarray(counts, dtype=np.uint32)
    if c.ndim != 2:
        raise ValueError("counts must be 2D")
    cols = int(c.shape[1])
    if int(c.shape[0]) != rows:
        raise ValueError("counts rows must match Eu rows")

    go = _as_u32_1d(group_offsets, "group_offsets")
    gs = _as_u32_1d(group_samples, "group_samples")
    if int(go.size) != num_groups + 1:
        raise ValueError("group_offsets length must be num_groups + 1")

    totals_u64 = _as_u64_1d(totals, "totals")
    if int(totals_u64.size) != cols:
        raise ValueError("totals length must be cols")

    if rows == 0 or cols == 0 or num_groups == 0:
        return np.zeros(E, dtype=np.float64), np.zeros(nb, dtype=np.uint64)

    denom_inv = _bayesian_denom_inv_candidates(var_f, ei, ej)

    _inv_alpha0, inv_denom = _precompute_inv_arrays_exact(totals_u64, float(prior_mass))
    Eg_covu = _bayesian_Eg_covu_candidates(
        c, totals_u64, go, gs, float(prior_mass), ei, ej, inv_denom
    )

    r_obs = _bayesian_r_obs_exact(Eu_f, mean_f, denom_inv, Eg_covu, ei, ej)

    hist = np.zeros(nb, dtype=np.uint64)
    spec = histogram_spec(TailMode(tail_mode), nb)

    perm = fill_identity_permutation(num_groups)
    rng = SplitMix64(int(seed) & ((1 << 64) - 1))

    inv_G = 1.0 / float(num_groups)

    block = 50_000
    idx_i_all = ei.astype(np.int64, copy=False)
    idx_j_all = ej.astype(np.int64, copy=False)

    good = denom_inv > 0.0

    for _k in range(int(K)):
        shuffle_inplace(perm, rng)
        perm_idx = np.asarray(perm, dtype=np.int64)
        Eu_perm = Eu_f[:, perm_idx]

        for s in range(0, E, block):
            t = min(E, s + block)
            idx_i = idx_i_all[s:t]
            idx_j = idx_j_all[s:t]

            xi = Eu_f[idx_i, :]
            xj_p = Eu_perm[idx_j, :]

            exy = np.sum(xi * xj_p, axis=1, dtype=np.float64) * inv_G
            cov_g = exy - (mean_f[idx_i] * mean_f[idx_j])
            numerator = cov_g + Eg_covu[s:t]

            r_perm_full = numerator * denom_inv[s:t]
            r_perm_full[~good[s:t]] = 0.0

            tm = TailMode(tail_mode)
            stat = np.abs(r_perm_full) if tm == TailMode.TwoSidedAbs else r_perm_full

            bins = histogram_bin_index_sample_array(stat, spec)
            hist += np.bincount(bins.astype(np.int64, copy=False), minlength=nb).astype(np.uint64)

    return r_obs, hist


def permutation_test_candidates(
    *,
    correlation_mode: CorrelationMode,
    null_mode: NullMode,
    tail_mode: TailMode,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    K: int,
    seed: int,
    num_bins: Optional[int] = None,
    # Bayesian inputs
    Eu: Optional[np.ndarray] = None,
    mean_Eu: Optional[np.ndarray] = None,
    var_gu: Optional[np.ndarray] = None,
    counts: Optional[np.ndarray] = None,
    totals: Optional[np.ndarray] = None,
    group_offsets: Optional[np.ndarray] = None,
    group_samples: Optional[np.ndarray] = None,
    prior_mass: float = 1.0,
    # Pearson input placeholder (not implemented yet)
    Z: Optional[np.ndarray] = None,
):
    """
    API resembling brnperm.permutation_test_candidates from C++ wrapper
    Supports:
      - BayesianFast: PairwisePvalues or PooledNull
      - BayesianExact: PairwisePvalues or PooledNull (requires counts/group_offsets/group_samples/totals/prior_mass)
    """
    cm = CorrelationMode(correlation_mode)
    nm = NullMode(null_mode)

    if cm == CorrelationMode.Pearson:
        raise NotImplementedError("Pearson mode not implemented in brnperm_py yet")

    if Eu is None or mean_Eu is None or var_gu is None:
        raise ValueError("Bayesian modes require Eu, mean_Eu, var_gu")

    if cm == CorrelationMode.BayesianFast:
        if nm == NullMode.PairwisePvalues:
            return permutation_test_bayesian_candidates_fast(
                Eu=Eu,
                mean_Eu=mean_Eu,
                var_gu=var_gu,
                edges_i=edges_i,
                edges_j=edges_j,
                K=int(K),
                seed=int(seed),
                tail_mode=TailMode(tail_mode),
            )
        if nm == NullMode.PooledNull:
            if num_bins is None:
                raise ValueError("num_bins must be provided for pooled null mode")
            return pooled_null_histogram_bayesian_candidates_fast(
                Eu=Eu,
                mean_Eu=mean_Eu,
                var_gu=var_gu,
                edges_i=edges_i,
                edges_j=edges_j,
                K=int(K),
                seed=int(seed),
                tail_mode=TailMode(tail_mode),
                num_bins=int(num_bins),
            )
        raise ValueError(f"Unknown null_mode: {null_mode}")

    if cm == CorrelationMode.BayesianExact:
        if counts is None or totals is None or group_offsets is None or group_samples is None:
            raise ValueError(
                "BayesianExact requires counts, totals, group_offsets, and group_samples"
            )

        if nm == NullMode.PairwisePvalues:
            return permutation_test_bayesian_candidates_exact(
                Eu=Eu,
                mean_Eu=mean_Eu,
                var_gu=var_gu,
                counts=counts,
                totals=totals,
                group_offsets=group_offsets,
                group_samples=group_samples,
                prior_mass=float(prior_mass),
                edges_i=edges_i,
                edges_j=edges_j,
                K=int(K),
                seed=int(seed),
                tail_mode=TailMode(tail_mode),
            )
        if nm == NullMode.PooledNull:
            if num_bins is None:
                raise ValueError("num_bins must be provided for pooled null mode")
            return pooled_null_histogram_bayesian_candidates_exact(
                Eu=Eu,
                mean_Eu=mean_Eu,
                var_gu=var_gu,
                counts=counts,
                totals=totals,
                group_offsets=group_offsets,
                group_samples=group_samples,
                prior_mass=float(prior_mass),
                edges_i=edges_i,
                edges_j=edges_j,
                K=int(K),
                seed=int(seed),
                tail_mode=TailMode(tail_mode),
                num_bins=int(num_bins),
            )
        raise ValueError(f"Unknown null_mode: {null_mode}")

    raise ValueError(f"Unknown correlation_mode: {correlation_mode}")


def bayesian_grouped_preprocess_api(
    counts: np.ndarray,
    group_offsets: np.ndarray,
    group_samples: np.ndarray,
    *,
    totals: Optional[np.ndarray] = None,
    prior_mass: float = 1.0,
):
    """
    helper to match brnperm.bayesian_grouped_preprocess behavior
    """
    return bayesian_grouped_preprocess(
        counts,
        group_offsets,
        group_samples,
        totals=totals,
        prior_mass=float(prior_mass),
    )