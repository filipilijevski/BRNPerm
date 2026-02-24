import math

import numpy as np

import brnperm


def test_version():
    assert isinstance(brnperm.__version__, str)


def test_pearson_corr_identity():
    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    r = brnperm.pearson_corr(x, x)
    assert abs(r - 1.0) < 1e-12


def test_make_permutation_deterministic():
    p1 = brnperm.make_permutation(10, 123)
    p2 = brnperm.make_permutation(10, 123)
    assert np.array_equal(p1, p2)
    assert sorted(p1.tolist()) == list(range(10))


def test_center_and_normalize_rows_and_permutation_test():
    A = np.array(
        [
            [1, 2, 3, 4, 5],
            [2, 4, 6, 8, 10],
            [5, 4, 3, 2, 1],
        ],
        dtype=np.float64,
    )

    Z = brnperm.center_and_normalize_rows(A)

    edges_i = np.array([0, 0, 1], dtype=np.uint32)
    edges_j = np.array([1, 2, 2], dtype=np.uint32)

    K = 200
    seed = 123

    r_obs, exceed, p_values = brnperm.permutation_test_pearson_candidates(
        Z, edges_i, edges_j, K, seed, brnperm.TailMode.OneSidedPositive
    )

    assert abs(float(r_obs[0]) - 1.0) < 1e-12
    assert abs(float(r_obs[1]) + 1.0) < 1e-12
    assert abs(float(r_obs[2]) + 1.0) < 1e-12

    assert int(exceed[1]) == K
    assert int(exceed[2]) == K
    assert abs(float(p_values[1]) - 1.0) < 1e-12
    assert abs(float(p_values[2]) - 1.0) < 1e-12

    r_obs2, exceed2, p_values2 = brnperm.permutation_test_pearson_candidates(
        Z, edges_i, edges_j, K, seed, brnperm.TailMode.OneSidedPositive
    )
    assert np.array_equal(r_obs2, r_obs)
    assert np.array_equal(exceed2, exceed)
    assert np.allclose(p_values2, p_values)


def test_pooled_null_histogram_and_fdr_curve():
    A = np.array(
        [
            [1, 2, 3, 4, 5],
            [2, 4, 6, 8, 10],
            [5, 4, 3, 2, 1],
        ],
        dtype=np.float64,
    )

    Z = brnperm.center_and_normalize_rows(A)

    edges_i = np.array([0, 0, 1], dtype=np.uint32)
    edges_j = np.array([1, 2, 2], dtype=np.uint32)

    K = 200
    seed = 999
    num_bins = 201

    r_obs, hist = brnperm.pooled_null_histogram_pearson_candidates(
        Z, edges_i, edges_j, K, seed, brnperm.TailMode.OneSidedPositive, num_bins=num_bins
    )

    assert hist.shape == (num_bins,)
    assert int(hist.sum()) == K * len(edges_i)

    r_obs2, hist2 = brnperm.pooled_null_histogram_pearson_candidates(
        Z, edges_i, edges_j, K, seed, brnperm.TailMode.OneSidedPositive, num_bins=num_bins
    )
    assert np.array_equal(r_obs2, r_obs)
    assert np.array_equal(hist2, hist)

    thresholds = np.array([0.0, 0.9, 1.0], dtype=np.float64)
    N_t, FP_t, TP_t, FDR_t = brnperm.fdr_curve_from_pooled_null_histogram(
        r_obs, hist, K, brnperm.TailMode.OneSidedPositive, thresholds
    )

    assert N_t.shape == thresholds.shape
    assert FP_t.shape == thresholds.shape
    assert TP_t.shape == thresholds.shape
    assert FDR_t.shape == thresholds.shape

    assert np.all(FDR_t >= 0.0)
    assert np.all(FDR_t <= 1.0)


def test_openmp_info_and_thread_setter():
    info = brnperm.openmp_info()
    assert isinstance(info, dict)
    assert "enabled" in info

    if bool(info.get("enabled", False)):
        assert int(info.get("max_threads", 1)) >= 1
        brnperm.set_num_threads(1)

def _python_ref_preprocess(
    counts_u32: np.ndarray,
    group_offsets_u32: np.ndarray,
    group_samples_u32: np.ndarray,
    totals_u64: np.ndarray,
    prior_mass: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    counts = np.asarray(counts_u32, dtype=np.uint32)
    totals = np.asarray(totals_u64, dtype=np.uint64)

    m, S = counts.shape
    G = int(group_offsets_u32.shape[0] - 1)

    a0 = float(prior_mass) / float(m)

    # Per-sample alpha0 and denom
    alpha0 = totals.astype(np.float64) + float(prior_mass)
    inv_alpha0 = 1.0 / alpha0
    inv_denom = (1.0 / (alpha0 * alpha0 * (alpha0 + 1.0))).astype(np.float64)

    Eu = np.zeros((m, G), dtype=np.float64)
    varu = np.zeros((m, G), dtype=np.float64)

    for g in range(G):
        start = int(group_offsets_u32[g])
        end = int(group_offsets_u32[g + 1])
        idx = group_samples_u32[start:end].astype(np.int64)
        ng = int(end - start)
        if ng <= 0:
            continue

        inv_ng = 1.0 / float(ng)
        inv_ng2 = inv_ng * inv_ng

        for i in range(m):
            c = counts[i, idx].astype(np.float64)
            a = c + a0

            Eu[i, g] = float(np.sum(a * inv_alpha0[idx]) * inv_ng)

            alpha0_minus_a = (alpha0[idx] - a)
            v = a * alpha0_minus_a * inv_denom[idx]
            varu[i, g] = float(np.sum(v) * inv_ng2)

    mean_Eu = Eu.mean(axis=1)
    var_g_Eu = (Eu * Eu).mean(axis=1) - mean_Eu * mean_Eu
    var_g_Eu[var_g_Eu < 0.0] = 0.0
    Eg_varu = varu.mean(axis=1)
    var_gu = var_g_Eu + Eg_varu

    return Eu, varu, mean_Eu, var_g_Eu, Eg_varu, var_gu


def _python_ref_corr_fast(
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    var_gu: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
) -> np.ndarray:
    Eu = np.asarray(Eu, dtype=np.float64)
    mean_Eu = np.asarray(mean_Eu, dtype=np.float64)
    var_gu = np.asarray(var_gu, dtype=np.float64)

    edges_i = np.asarray(edges_i, dtype=np.uint32)
    edges_j = np.asarray(edges_j, dtype=np.uint32)

    G = Eu.shape[1]
    invG = 1.0 / float(G)
    out = np.zeros(edges_i.shape[0], dtype=np.float64)

    for k in range(edges_i.shape[0]):
        i = int(edges_i[k])
        j = int(edges_j[k])

        denom = float(np.sqrt(var_gu[i] * var_gu[j]))
        if not (denom > 0.0):
            out[k] = 0.0
            continue

        exy = float(np.dot(Eu[i, :], Eu[j, :]) * invG)
        cov = exy - float(mean_Eu[i] * mean_Eu[j])
        out[k] = cov / denom

    return out


def _python_ref_corr_exact(
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    var_gu: np.ndarray,
    counts_u32: np.ndarray,
    totals_u64: np.ndarray,
    group_offsets_u32: np.ndarray,
    group_samples_u32: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    prior_mass: float,
) -> np.ndarray:
    counts = np.asarray(counts_u32, dtype=np.uint32)
    totals = np.asarray(totals_u64, dtype=np.uint64)
    Eu = np.asarray(Eu, dtype=np.float64)
    mean_Eu = np.asarray(mean_Eu, dtype=np.float64)
    var_gu = np.asarray(var_gu, dtype=np.float64)

    edges_i = np.asarray(edges_i, dtype=np.uint32)
    edges_j = np.asarray(edges_j, dtype=np.uint32)

    m, S = counts.shape
    G = Eu.shape[1]

    a0 = float(prior_mass) / float(m)
    alpha0 = totals.astype(np.float64) + float(prior_mass)
    inv_denom = 1.0 / (alpha0 * alpha0 * (alpha0 + 1.0))

    invG = 1.0 / float(G)

    out = np.zeros(edges_i.shape[0], dtype=np.float64)

    for k in range(edges_i.shape[0]):
        i = int(edges_i[k])
        j = int(edges_j[k])

        denom = float(np.sqrt(var_gu[i] * var_gu[j]))
        if not (denom > 0.0):
            out[k] = 0.0
            continue

        if i == j:
            out[k] = 1.0
            continue

        exy = float(np.dot(Eu[i, :], Eu[j, :]) * invG)
        cov_g = exy - float(mean_Eu[i] * mean_Eu[j])

        sum_covu_over_g = 0.0
        for g in range(G):
            start = int(group_offsets_u32[g])
            end = int(group_offsets_u32[g + 1])
            idx = group_samples_u32[start:end].astype(np.int64)
            ng = int(end - start)
            if ng <= 0:
                continue

            inv_ng2 = 1.0 / (float(ng) * float(ng))

            ai = counts[i, idx].astype(np.float64) + a0
            aj = counts[j, idx].astype(np.float64) + a0
            cov_s = -(ai * aj) * inv_denom[idx]
            sum_covu_over_g += float(np.sum(cov_s) * inv_ng2)

        Eg_covu = sum_covu_over_g * invG
        out[k] = (cov_g + Eg_covu) / denom

    return out


def test_bayesian_grouped_preprocess_and_correlation_matches_python_reference():
    # Small counts: 3 entities, 4 samples, 2 groups (2 samples each)
    counts = np.array(
        [
            [2, 1, 0, 3],
            [3, 1, 2, 0],
            [5, 1, 1, 7],
        ],
        dtype=np.uint32,
    )
    totals = counts.sum(axis=0).astype(np.uint64)

    group_offsets = np.array([0, 2, 4], dtype=np.uint32)
    group_samples = np.array([0, 1, 2, 3], dtype=np.uint32)

    prior_mass = 1.0

    Eu, varu, mean_Eu, var_g_Eu, Eg_varu, var_gu = brnperm.bayesian_grouped_preprocess(
        counts, group_offsets, group_samples, totals=totals, prior_mass=prior_mass
    )

    Eu_r, varu_r, mean_Eu_r, var_g_Eu_r, Eg_varu_r, var_gu_r = _python_ref_preprocess(
        counts, group_offsets, group_samples, totals, prior_mass
    )

    assert np.allclose(Eu, Eu_r, atol=1e-15, rtol=0.0)
    assert np.allclose(varu, varu_r, atol=1e-15, rtol=0.0)
    assert np.allclose(mean_Eu, mean_Eu_r, atol=1e-15, rtol=0.0)
    assert np.allclose(var_g_Eu, var_g_Eu_r, atol=1e-15, rtol=0.0)
    assert np.allclose(Eg_varu, Eg_varu_r, atol=1e-15, rtol=0.0)
    assert np.allclose(var_gu, var_gu_r, atol=1e-15, rtol=0.0)

    # Candidate edges include self edges to test exact diagonal property
    edges_i = np.array([0, 1, 0, 2], dtype=np.uint32)
    edges_j = np.array([0, 1, 2, 2], dtype=np.uint32)

    r_fast = brnperm.bayesian_corr_candidates_fast(Eu, mean_Eu, var_gu, edges_i, edges_j)
    r_exact = brnperm.bayesian_corr_candidates_exact(
        Eu,
        mean_Eu,
        var_gu,
        counts,
        group_offsets,
        group_samples,
        edges_i,
        edges_j,
        totals=totals,
        prior_mass=prior_mass,
    )

    r_fast_r = _python_ref_corr_fast(Eu_r, mean_Eu_r, var_gu_r, edges_i, edges_j)
    r_exact_r = _python_ref_corr_exact(
        Eu_r,
        mean_Eu_r,
        var_gu_r,
        counts,
        totals,
        group_offsets,
        group_samples,
        edges_i,
        edges_j,
        prior_mass,
    )

    assert np.allclose(r_fast, r_fast_r, atol=1e-15, rtol=0.0)
    assert np.allclose(r_exact, r_exact_r, atol=1e-15, rtol=0.0)

    # Exact diagonal must be 1 when var_gu > 0.
    assert abs(float(r_exact[0]) - 1.0) < 1e-15
    assert abs(float(r_exact[1]) - 1.0) < 1e-15


def test_bayesian_edge_cases_zero_counts_and_ng1_are_finite():
    # Zero counts, two groups, ng=1 each
    counts = np.zeros((4, 2), dtype=np.uint32)
    totals = counts.sum(axis=0).astype(np.uint64)

    group_offsets = np.array([0, 1, 2], dtype=np.uint32)
    group_samples = np.array([0, 1], dtype=np.uint32)

    Eu, varu, mean_Eu, var_g_Eu, Eg_varu, var_gu = brnperm.bayesian_grouped_preprocess(
        counts, group_offsets, group_samples, totals=totals, prior_mass=1.0
    )

    assert np.isfinite(Eu).all()
    assert np.isfinite(varu).all()
    assert np.isfinite(mean_Eu).all()
    assert np.isfinite(var_g_Eu).all()
    assert np.isfinite(Eg_varu).all()
    assert np.isfinite(var_gu).all()

    edges_i = np.array([0, 0], dtype=np.uint32)
    edges_j = np.array([0, 1], dtype=np.uint32)

    r_fast = brnperm.bayesian_corr_candidates_fast(Eu, mean_Eu, var_gu, edges_i, edges_j)
    r_exact = brnperm.bayesian_corr_candidates_exact(
        Eu, mean_Eu, var_gu, counts, group_offsets, group_samples, edges_i, edges_j, totals=totals, prior_mass=1.0
    )

    assert np.isfinite(r_fast).all()
    assert np.isfinite(r_exact).all()

    # Exact diagonal 1, fast diagonal 0 (no across-group variance)
    assert abs(float(r_exact[0]) - 1.0) < 1e-15
    assert abs(float(r_fast[0]) - 0.0) < 1e-15


# ---------------------------------------------------------------------------
# Bayesian permutation testing tests (match Python reference)
# ---------------------------------------------------------------------------

_MASK64 = (1 << 64) - 1
_MASK32 = (1 << 32) - 1


class _SplitMix64Py:
    def __init__(self, seed: int):
        self.state = seed & _MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK64
        z = self.state
        z = (z ^ (z >> 30)) & _MASK64
        z = (z * 0xBF58476D1CE4E5B9) & _MASK64
        z = (z ^ (z >> 27)) & _MASK64
        z = (z * 0x94D049BB133111EB) & _MASK64
        z = (z ^ (z >> 31)) & _MASK64
        return z

    def next_u32(self) -> int:
        return (self.next_u64() >> 32) & _MASK32


def _rand_bounded(rng: _SplitMix64Py, bound: int) -> int:
    bound_u32 = int(bound) & _MASK32
    if bound_u32 == 0:
        return 0

    # Match C++: threshold = uint32(-bound) % bound
    threshold = ((0x100000000 - bound_u32) & _MASK32) % bound_u32

    while True:
        x = rng.next_u32()
        m = (int(x) * int(bound_u32)) & _MASK64
        l = int(m) & _MASK32
        if l < threshold:
            continue
        return (int(m) >> 32) & _MASK32


def _shuffle_inplace(perm: np.ndarray, rng: _SplitMix64Py) -> None:
    # Fisher-Yates shuffle matching C++
    n = int(perm.shape[0])
    for i in range(n, 1, -1):
        j = _rand_bounded(rng, i)
        a = int(perm[i - 1])
        perm[i - 1] = np.uint32(int(perm[j]))
        perm[j] = np.uint32(a)


def _dot_contiguous_ref(a: np.ndarray, b: np.ndarray) -> float:
    # Match brnperm::dot_contiguous unrolling
    n = int(a.shape[0])
    acc0 = 0.0
    acc1 = 0.0
    acc2 = 0.0
    acc3 = 0.0
    k = 0
    while k + 3 < n:
        acc0 += float(a[k + 0]) * float(b[k + 0])
        acc1 += float(a[k + 1]) * float(b[k + 1])
        acc2 += float(a[k + 2]) * float(b[k + 2])
        acc3 += float(a[k + 3]) * float(b[k + 3])
        k += 4
    acc = (acc0 + acc1) + (acc2 + acc3)
    while k < n:
        acc += float(a[k]) * float(b[k])
        k += 1
    return float(acc)


def _dot_perm_gather_ref(a: np.ndarray, b: np.ndarray, perm: np.ndarray) -> float:
    acc = 0.0
    n = int(a.shape[0])
    for k in range(n):
        acc += float(a[k]) * float(b[int(perm[k])])
    return float(acc)


def _hist_bin_index_sample(value: float, tail_mode: brnperm.TailMode, num_bins: int) -> int:
    nb = int(num_bins)
    if nb <= 0:
        return 0

    if tail_mode == brnperm.TailMode.OneSidedPositive:
        min_val = -1.0
        max_val = 1.0
    else:
        min_val = 0.0
        max_val = 1.0

    # Match C++ NaN behavior via comparisons
    if not (value > min_val):
        return 0
    if not (value < max_val):
        return nb - 1

    scale = float(nb) / (max_val - min_val)
    x = (value - min_val) * scale
    idx = int(x)
    if idx < 0:
        idx = 0
    if idx >= nb:
        idx = nb - 1
    return idx


def _python_ref_bayes_perm_test_fast(
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    var_gu: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    K: int,
    seed: int,
    tail_mode: brnperm.TailMode,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Eu = np.asarray(Eu, dtype=np.float64)
    mean_Eu = np.asarray(mean_Eu, dtype=np.float64)
    var_gu = np.asarray(var_gu, dtype=np.float64)

    edges_i = np.asarray(edges_i, dtype=np.uint32)
    edges_j = np.asarray(edges_j, dtype=np.uint32)

    m, G = Eu.shape
    E = int(edges_i.shape[0])
    invG = 1.0 / float(G)

    denom_inv = np.zeros(E, dtype=np.float64)
    r_obs = np.zeros(E, dtype=np.float64)
    for e in range(E):
        i = int(edges_i[e])
        j = int(edges_j[e])
        denom = math.sqrt(float(var_gu[i] * var_gu[j]))
        denom_inv[e] = 0.0 if not (denom > 0.0) else (1.0 / denom)
        if denom_inv[e] > 0.0:
            exy = _dot_contiguous_ref(Eu[i, :], Eu[j, :]) * invG
            cov = exy - float(mean_Eu[i] * mean_Eu[j])
            r_obs[e] = float(cov * denom_inv[e])

    exceed = np.zeros(E, dtype=np.uint32)
    perm = np.arange(G, dtype=np.uint32)
    rng = _SplitMix64Py(int(seed))

    if tail_mode == brnperm.TailMode.TwoSidedAbs:
        thr = np.abs(r_obs)
        for _ in range(int(K)):
            _shuffle_inplace(perm, rng)
            for e in range(E):
                if not (denom_inv[e] > 0.0):
                    continue
                i = int(edges_i[e])
                j = int(edges_j[e])
                exy = _dot_perm_gather_ref(Eu[i, :], Eu[j, :], perm) * invG
                cov = exy - float(mean_Eu[i] * mean_Eu[j])
                r_perm = float(cov * denom_inv[e])
                if abs(r_perm) >= float(thr[e]):
                    exceed[e] = np.uint32(int(exceed[e]) + 1)
    else:
        for _ in range(int(K)):
            _shuffle_inplace(perm, rng)
            for e in range(E):
                if not (denom_inv[e] > 0.0):
                    continue
                i = int(edges_i[e])
                j = int(edges_j[e])
                exy = _dot_perm_gather_ref(Eu[i, :], Eu[j, :], perm) * invG
                cov = exy - float(mean_Eu[i] * mean_Eu[j])
                r_perm = float(cov * denom_inv[e])
                if r_perm >= float(r_obs[e]):
                    exceed[e] = np.uint32(int(exceed[e]) + 1)

    p_values = (1.0 + exceed.astype(np.float64)) / (float(K) + 1.0)
    return r_obs, exceed, p_values


def _python_ref_bayes_pooled_hist_fast(
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    var_gu: np.ndarray,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    K: int,
    seed: int,
    tail_mode: brnperm.TailMode,
    num_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    Eu = np.asarray(Eu, dtype=np.float64)
    mean_Eu = np.asarray(mean_Eu, dtype=np.float64)
    var_gu = np.asarray(var_gu, dtype=np.float64)

    edges_i = np.asarray(edges_i, dtype=np.uint32)
    edges_j = np.asarray(edges_j, dtype=np.uint32)

    m, G = Eu.shape
    E = int(edges_i.shape[0])
    invG = 1.0 / float(G)

    denom_inv = np.zeros(E, dtype=np.float64)
    r_obs = np.zeros(E, dtype=np.float64)
    for e in range(E):
        i = int(edges_i[e])
        j = int(edges_j[e])
        denom = math.sqrt(float(var_gu[i] * var_gu[j]))
        denom_inv[e] = 0.0 if not (denom > 0.0) else (1.0 / denom)
        if denom_inv[e] > 0.0:
            exy = _dot_contiguous_ref(Eu[i, :], Eu[j, :]) * invG
            cov = exy - float(mean_Eu[i] * mean_Eu[j])
            r_obs[e] = float(cov * denom_inv[e])

    hist = np.zeros(int(num_bins), dtype=np.uint64)
    perm = np.arange(G, dtype=np.uint32)
    rng = _SplitMix64Py(int(seed))

    for _ in range(int(K)):
        _shuffle_inplace(perm, rng)
        for e in range(E):
            if denom_inv[e] > 0.0:
                i = int(edges_i[e])
                j = int(edges_j[e])
                exy = _dot_perm_gather_ref(Eu[i, :], Eu[j, :], perm) * invG
                cov = exy - float(mean_Eu[i] * mean_Eu[j])
                r_perm = float(cov * denom_inv[e])
            else:
                r_perm = 0.0

            stat = abs(r_perm) if tail_mode == brnperm.TailMode.TwoSidedAbs else r_perm
            b = _hist_bin_index_sample(float(stat), tail_mode, int(num_bins))
            hist[b] = np.uint64(int(hist[b]) + 1)

    return r_obs, hist


def test_week6_bayesian_fast_permutation_test_and_pooled_null_match_python_reference():
    counts = np.array(
        [
            [2, 1, 0, 3],
            [3, 1, 2, 0],
            [5, 1, 1, 7],
        ],
        dtype=np.uint32,
    )
    totals = counts.sum(axis=0).astype(np.uint64)

    group_offsets = np.array([0, 2, 4], dtype=np.uint32)
    group_samples = np.array([0, 1, 2, 3], dtype=np.uint32)

    Eu, varu, mean_Eu, var_g_Eu, Eg_varu, var_gu = brnperm.bayesian_grouped_preprocess(
        counts, group_offsets, group_samples, totals=totals, prior_mass=1.0
    )

    edges_i = np.array([0, 0, 1], dtype=np.uint32)
    edges_j = np.array([1, 2, 2], dtype=np.uint32)

    K = 200
    seed = 123
    tail_mode = brnperm.TailMode.OneSidedPositive

    r_obs, exceed, pvals = brnperm.permutation_test_bayesian_candidates_fast(
        Eu, mean_Eu, var_gu, edges_i, edges_j, K, seed, tail_mode
    )
    r_obs_r, exceed_r, pvals_r = _python_ref_bayes_perm_test_fast(
        Eu, mean_Eu, var_gu, edges_i, edges_j, K, seed, tail_mode
    )

    assert np.allclose(r_obs, r_obs_r, atol=1e-15, rtol=0.0)
    assert np.array_equal(exceed, exceed_r)
    assert np.allclose(pvals, pvals_r, atol=1e-15, rtol=0.0)

    # pooled null histogram
    num_bins = 101
    r_obs2, hist = brnperm.pooled_null_histogram_bayesian_candidates_fast(
        Eu, mean_Eu, var_gu, edges_i, edges_j, K, seed, tail_mode, num_bins=num_bins
    )
    r_obs2_r, hist_r = _python_ref_bayes_pooled_hist_fast(
        Eu, mean_Eu, var_gu, edges_i, edges_j, K, seed, tail_mode, num_bins=num_bins
    )

    assert np.allclose(r_obs2, r_obs2_r, atol=1e-15, rtol=0.0)
    assert np.array_equal(hist, hist_r)
    assert int(hist.sum()) == K * int(edges_i.shape[0])

    # Deterministic repeated run
    r_obs3, exceed3, pvals3 = brnperm.permutation_test_bayesian_candidates_fast(
        Eu, mean_Eu, var_gu, edges_i, edges_j, K, seed, tail_mode
    )
    assert np.array_equal(r_obs3, r_obs)
    assert np.array_equal(exceed3, exceed)
    assert np.allclose(pvals3, pvals)


def test_week6_unified_api_permutation_test_candidates_smoke():
    counts = np.array(
        [
            [2, 1, 0, 3],
            [3, 1, 2, 0],
            [5, 1, 1, 7],
        ],
        dtype=np.uint32,
    )
    totals = counts.sum(axis=0).astype(np.uint64)

    group_offsets = np.array([0, 2, 4], dtype=np.uint32)
    group_samples = np.array([0, 1, 2, 3], dtype=np.uint32)

    Eu, varu, mean_Eu, var_g_Eu, Eg_varu, var_gu = brnperm.bayesian_grouped_preprocess(
        counts, group_offsets, group_samples, totals=totals, prior_mass=1.0
    )

    edges_i = np.array([0, 0, 1], dtype=np.uint32)
    edges_j = np.array([1, 2, 2], dtype=np.uint32)

    K = 50
    seed = 7

    # BayesianFast + PairwisePvalues
    r_obs, exceed, pvals = brnperm.permutation_test_candidates(
        correlation_mode=brnperm.CorrelationMode.BayesianFast,
        null_mode=brnperm.NullMode.PairwisePvalues,
        tail_mode=brnperm.TailMode.OneSidedPositive,
        edges_i=edges_i,
        edges_j=edges_j,
        K=K,
        seed=seed,
        Eu=Eu,
        mean_Eu=mean_Eu,
        var_gu=var_gu,
    )
    assert r_obs.shape == (3,)
    assert exceed.shape == (3,)
    assert pvals.shape == (3,)

    # BayesianFast + PooledNull
    r_obs2, hist = brnperm.permutation_test_candidates(
        correlation_mode=brnperm.CorrelationMode.BayesianFast,
        null_mode=brnperm.NullMode.PooledNull,
        tail_mode=brnperm.TailMode.OneSidedPositive,
        edges_i=edges_i,
        edges_j=edges_j,
        K=K,
        seed=seed,
        num_bins=101,
        Eu=Eu,
        mean_Eu=mean_Eu,
        var_gu=var_gu,
    )
    assert r_obs2.shape == (3,)
    assert hist.shape == (101,)
    assert int(hist.sum()) == K * 3
