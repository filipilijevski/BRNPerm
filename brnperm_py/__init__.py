"""
brnperm_py

Pure Python + NumPy reference implementation of the Bayesian correlation / permutation
engine implemented in the brnperm C++ extension

This package:
- Implements SplitMix64 + Lemire bounded integer sampling (matching C++)
- Implements Bayesian grouped preprocessing (Eu/varu/etc)
- Implements Bayesian fast/exact candidate correlations and permutation tests
- Implements pooled-null histogram and pooled-null FDR curve calculations

This file mirrors public_matrix_demo.py but runs the Bayesian core in Python for timing comparisons
"""

from .enums import CorrelationMode, NullMode
from .histogram import TailMode
from .api import (
    openmp_info,
    set_num_threads,
    bayesian_grouped_preprocess,
    permutation_test_candidates,
    fdr_curve_from_pooled_null_histogram,
    pooled_null_prob_geq_from_histogram,
    histogram_tail_sums,
)

__all__ = [
    "CorrelationMode",
    "NullMode",
    "TailMode",
    "openmp_info",
    "set_num_threads",
    "bayesian_grouped_preprocess",
    "permutation_test_candidates",
    "fdr_curve_from_pooled_null_histogram",
    "pooled_null_prob_geq_from_histogram",
    "histogram_tail_sums",
]