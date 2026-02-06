# brnperm

High-performance Bayesian relevance network computations with pair-specific permutation p-values.

The core computation is implemented in C++20 and exposed to Python.

Key goals:
- Efficient computation of grouped Bayesian correlations for sequencing count data
- Pair-specific permutation p-values (adaptive, reproducible)
- Multiple testing correction (BH q-values) for selected hypothesis sets
- Reproducible pipeline for figures and benchmarking

Build and install instructions are in docs/DEVELOPMENT.md.
