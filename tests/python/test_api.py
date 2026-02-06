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

    # observed correlations in this constructed example are +/- 1
    assert abs(float(r_obs[0]) - 1.0) < 1e-12
    assert abs(float(r_obs[1]) + 1.0) < 1e-12
    assert abs(float(r_obs[2]) + 1.0) < 1e-12

    # for r_obs = -1 in a one-sided positive test, r_perm >= -1 always holds,
    # so exceed should equal K and p should equal 1
    assert int(exceed[1]) == K
    assert int(exceed[2]) == K
    assert abs(float(p_values[1]) - 1.0) < 1e-12
    assert abs(float(p_values[2]) - 1.0) < 1e-12

    # re-run should match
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

    # rerun should match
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

    # FDR must be in [0,1]
    assert np.all(FDR_t >= 0.0)
    assert np.all(FDR_t <= 1.0)
