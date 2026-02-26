from __future__ import annotations

from typing import Optional, Tuple

import numpy as np # type: ignore


def compute_sample_totals(counts: np.ndarray) -> np.ndarray:
    """
    Compute per-sample totals (column sums), matching compute_sample_totals_into
    counts: uint32 array shape (rows, cols)
    returns: uint64 array shape (cols,)
    """
    c = np.asarray(counts)
    if c.ndim != 2:
        raise ValueError("counts must be 2D")
    return np.sum(c, axis=0, dtype=np.uint64)


def bayesian_grouped_scratch_len(cols: int) -> int:
    return int(cols) * 2


def _precompute_inv_arrays(
    totals_u64: np.ndarray,
    prior_mass: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Matches precompute_inv_arrays in bayesian_grouped.cpp
    inv_alpha0[s] = 1 / (totals[s] + prior_mass)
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


def bayesian_grouped_preprocess(
    counts: np.ndarray,
    group_offsets: np.ndarray,
    group_samples: np.ndarray,
    *,
    totals: Optional[np.ndarray] = None,
    prior_mass: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    implementation matching bayesian_grouped_preprocess_into

    Inputs:
      counts: uint32 matrix shape (rows=m, cols=S samples)
      group_offsets: uint32 array length G+1
      group_samples: uint32 array length group_offsets[-1], with sample indices in [0, S)

    Outputs:
      Eu: float64 shape (m, G)
      varu: float64 shape (m, G)
      mean_Eu: float64 shape (m,)
      var_g_Eu: float64 shape (m,)
      Eg_varu: float64 shape (m,)
      var_gu: float64 shape (m,)
    """
    c = np.asarray(counts)
    if c.ndim != 2:
        raise ValueError("counts must be 2D")
    if c.dtype != np.uint32:
        c = c.astype(np.uint32, copy=False)

    rows, cols = int(c.shape[0]), int(c.shape[1])

    go = np.asarray(group_offsets, dtype=np.uint32)
    gs = np.asarray(group_samples, dtype=np.uint32)

    if go.ndim != 1 or gs.ndim != 1:
        raise ValueError("group_offsets and group_samples must be 1D")
    if go.size < 2:
        raise ValueError("group_offsets must have length >= 2")
    num_groups = int(go.size) - 1

    if rows == 0 or cols == 0 or num_groups == 0:
        Eu = np.zeros((rows, num_groups), dtype=np.float64)
        varu = np.zeros((rows, num_groups), dtype=np.float64)
        mean_Eu = np.zeros(rows, dtype=np.float64)
        var_g_Eu = np.zeros(rows, dtype=np.float64)
        Eg_varu = np.zeros(rows, dtype=np.float64)
        var_gu = np.zeros(rows, dtype=np.float64)
        return Eu, varu, mean_Eu, var_g_Eu, Eg_varu, var_gu

    if not (float(prior_mass) > 0.0):
        raise ValueError("prior_mass must be > 0")

    if totals is None:
        totals_u64 = compute_sample_totals(c)
    else:
        totals_u64 = np.asarray(totals, dtype=np.uint64)
        if totals_u64.ndim != 1 or int(totals_u64.shape[0]) != cols:
            raise ValueError("totals must be 1D length = cols")

    a0 = float(prior_mass) / float(rows) if rows > 0 else 0.0

    inv_alpha0, inv_denom = _precompute_inv_arrays(totals_u64, float(prior_mass))

    Eu = np.zeros((rows, num_groups), dtype=np.float64)
    varu = np.zeros((rows, num_groups), dtype=np.float64)

    # compute Eu and varu for each (i,g)
    for g in range(num_groups):
        start = int(go[g])
        end = int(go[g + 1])
        if end < start:
            start = end
        ng = end - start
        inv_ng = (1.0 / float(ng)) if ng > 0 else 0.0
        inv_ng2 = inv_ng * inv_ng

        if ng <= 0:
            continue

        sidx = gs[start:end].astype(np.int64, copy=False)
        if sidx.size != ng:
            raise ValueError("group_offsets/group_samples mismatch for group")

        # alpha = counts[:, s] + a0
        # sum_E += alpha * inv_alpha0[s]
        # sum_V += alpha * (alpha0 - alpha) * inv_denom[s]
        alpha = c[:, sidx].astype(np.float64, copy=False) + a0

        sum_E = (alpha * inv_alpha0[sidx]).sum(axis=1, dtype=np.float64)

        alpha0_minus_alpha = (totals_u64[sidx].astype(np.float64) + float(prior_mass)) - alpha
        sum_V = (alpha * alpha0_minus_alpha * inv_denom[sidx]).sum(axis=1, dtype=np.float64)

        Eu[:, g] = sum_E * inv_ng
        varu[:, g] = sum_V * inv_ng2

    # per-entity scalars across groups
    inv_G = 1.0 / float(num_groups)

    mean_Eu = Eu.sum(axis=1, dtype=np.float64) * inv_G
    ex2 = (Eu * Eu).sum(axis=1, dtype=np.float64) * inv_G

    var_g_Eu = ex2 - (mean_Eu * mean_Eu)
    var_g_Eu[var_g_Eu < 0.0] = 0.0  # guard tiny negative due to rounding

    Eg_varu = varu.sum(axis=1, dtype=np.float64) * inv_G
    var_gu = var_g_Eu + Eg_varu

    return Eu, varu, mean_Eu, var_g_Eu, Eg_varu, var_gu