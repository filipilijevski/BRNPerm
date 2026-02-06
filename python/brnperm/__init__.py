from __future__ import annotations

from ._version import __version__
from .api import (
    NullMode,
    TailMode,
    center_and_normalize_rows,
    fdr_curve_from_pooled_null_histogram,
    make_permutation,
    openmp_info,
    pearson_corr,
    permutation_test_pearson_candidates,
    pooled_null_histogram_pearson_candidates,
)

__all__ = [
    "__version__",
    "NullMode",
    "TailMode",
    "openmp_info",
    "pearson_corr",
    "make_permutation",
    "center_and_normalize_rows",
    "permutation_test_pearson_candidates",
    "pooled_null_histogram_pearson_candidates",
    "fdr_curve_from_pooled_null_histogram",
]
