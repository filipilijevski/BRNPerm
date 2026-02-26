from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union

import numpy as np # type: ignore

from .bayesian_grouped import bayesian_grouped_preprocess as _bayes_preprocess
from .enums import CorrelationMode, NullMode
from .histogram import TailMode
from .multiple_testing import (
    fdr_curve_from_pooled_null_histogram as _fdr_curve_from_hist,
    histogram_tail_sums as _hist_tail_sums,
    pooled_null_prob_geq_from_tail_sums as _pooled_prob_from_tail,
)
from .permutation_test import permutation_test_candidates as _perm_test_candidates


def openmp_info() -> Dict[str, Any]:
    """
    This function exists only so the demo script can keep the same steps/printing for reference
    otherwise it does nothing since we are not using C++ here
    """
    return {"enabled": False}


def set_num_threads(_n: int) -> None:
    """
    This function exists only so the demo script can keep the same options for reference
    otherwise it does nothing since we are not using C++ here
    """
    return


def bayesian_grouped_preprocess(
    counts: np.ndarray,
    group_offsets: np.ndarray,
    group_samples: np.ndarray,
    *,
    totals: Optional[np.ndarray] = None,
    prior_mass: float = 1.0,
):
    """
    Public API mirroring brnperm.bayesian_grouped_preprocess
    """
    return _bayes_preprocess(
        counts,
        group_offsets,
        group_samples,
        totals=totals,
        prior_mass=float(prior_mass),
    )


def permutation_test_candidates(**kwargs):
    """
    Public API mirroring brnperm.permutation_test_candidates

    This supports:
      - correlation_mode: BayesianFast / BayesianExact
      - null_mode: PooledNull or PairwisePvalues
    """
    return _perm_test_candidates(**kwargs)


def fdr_curve_from_pooled_null_histogram(
    r_obs: np.ndarray,
    hist_counts: np.ndarray,
    K: int,
    tail_mode: TailMode,
    thresholds: np.ndarray,
):
    """
    Mirrors brnperm.fdr_curve_from_pooled_null_histogram
    """
    return _fdr_curve_from_hist(
        r_obs=r_obs,
        hist_counts=hist_counts,
        K=int(K),
        tail_mode=TailMode(tail_mode),
        thresholds=thresholds,
    )


def histogram_tail_sums(hist_counts: np.ndarray) -> np.ndarray:
    return _hist_tail_sums(hist_counts)


def pooled_null_prob_geq_from_histogram(
    t: float,
    hist_counts: np.ndarray,
    *,
    tail_mode: TailMode,
    K: int,
) -> float:
    """
    Helper:
      - computes tail sums
      - returns pooled null tail probability P(stat >= t)

    This mirrors the C++ logic in pooled_null_prob_geq_from_tail_sums
    """
    h = np.asarray(hist_counts, dtype=np.uint64)
    tail = _hist_tail_sums(h)
    total_count = int(K) * int(h.shape[0])  # this is NOT used by our demo kept for completeness
    # demo uses fdr_curve_from_pooled_null_histogram instead
    # conservative fallback if used incorrectly
    if total_count <= 0:
        total_count = 1
    return _pooled_prob_from_tail(
        float(t),
        TailMode(tail_mode),
        tail,
        int(h.shape[0]),
        total_count,
    )