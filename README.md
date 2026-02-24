# brnperm

**Permutation-calibrated relevance networks** (Pearson or grouped Bayesian) with:
- **pooled-null FDR curves** for threshold selection
- optional **pair-specific permutation p-values** for selected edges
- a **C++20 core** (OpenMP-capable) exposed to Python
- a **pure Python / NumPy Bayesian reference** implementation for correctness + timing comparisons

> If you just want to run the demos, jump to **Quickstart** below.
> For the full option-by-option CLI reference, see `scripts/README.md`.

---

## What this solves

Relevance networks typically compute an association score for each entity pair
(e.g., gene–gene or miRNA–miRNA), then apply multiple testing correction.

This project focuses on:

1. Computing an observed correlation statistic for each candidate edge.
2. Using permutations to estimate a null distribution.
3. Using a **pooled null histogram** (across many edges) to estimate:
   - expected false positives as a function of threshold
   - an empirical **FDR(t)** curve
4. Optionally computing **pair-specific** permutation p-values (only for the top edges).

This produces a practical thresholding workflow:
- pick a statistic threshold `t`
- read off the estimated FDR for `stat ≥ t`
- inspect and report top edges with their estimated FDR (and optionally p-values)

---

## Two correlation families

### Pearson (continuous-valued data)
Use Pearson mode for:
- normalized expression values
- transformed counts (e.g., `log1p`)
- group means or already-grouped matrices

Pearson workflow in the demo script:
- optional transform (`none`, `log1p`, `rpm`)
- optional sample-group mapping to compute group means
- row-wise centering + normalization for fast dot-product correlation

### Bayesian grouped correlation (count data with replicates)
Use Bayesian modes for:
- **non-negative integer count matrices**
- replicate samples grouped into conditions/groups (via metadata)

Two implementations:
- **BayesianFast**: faster approximation (default for Bayesian)
- **BayesianExact**: includes additional exact terms, slower

Both Bayesian implementations are controlled by a Dirichlet prior mass (`--prior-mass`).

---

## Two implementations (same high-level API)

### 1) `brnperm` — C++ extension (fast, recommended)
Used by:
- `scripts/public_matrix_demo.py`

Pros:
- much faster for large matrices / many edges / large K
- may use OpenMP if enabled in the build

### 2) `brnperm_py` — pure Python / NumPy (Bayesian reference)
Used by:
- `scripts/public_matrix_demo_pybayes.py`

Pros:
- no compilation
- mirrors the Bayesian kernels and deterministic RNG logic for correctness reference

Cons:
- significantly slower than the C++ extension on large runs

---

## Quickstart

### 1) Create an environment and install dependencies

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
````

#### If you want the fast C++ path

Build/install the extension (first check build details in `docs/DEVELOPMENT.md`):

```bash
python -m pip install -e .
python -c "import brnperm; print(brnperm)"
```

#### If you want just the pure Python Bayesian reference

Install NumPy:

```bash
python -m pip install numpy
python -c "import brnperm_py; print(brnperm_py)"
```

---

## Running the demo scripts

### C++ extension demo (Pearson or Bayesian)

Pearson example (sample-level matrix + metadata to group means):

```bash
python scripts/public_matrix_demo.py \
  --matrix data/expression.tsv \
  --metadata data/metadata.csv \
  --sample-col sample \
  --group-col group \
  --transform log1p \
  --min-group-size 2 \
  --K 200 \
  --max-entities 500 \
  --max-edges 200000 \
  --top-edges 25 \
  --plot-fdr \
  --timing
```

Bayesian example (count matrix + metadata):

```bash
python scripts/public_matrix_demo.py \
  --matrix data/counts.tsv \
  --metadata data/metadata.csv \
  --corr-mode bayesian-fast \
  --prior-mass 1.0 \
  --min-group-size 2 \
  --K 200 \
  --top-edges 25 \
  --plot-fdr \
  --timing
```

### Pure Python Bayesian demo (Bayesian only)

```bash
python scripts/public_matrix_demo_pybayes.py \
  --matrix data/counts.tsv \
  --metadata data/metadata.csv \
  --corr-mode bayesian-fast \
  --prior-mass 1.0 \
  --K 200 \
  --top-edges 25 \
  --plot-fdr \
  --timing
```

---

## Interpreting the key outputs

Both scripts print:

* **Matrix loaded** and **After filtering** summaries
  (how many entities and columns remain, for Bayesian group sizes too).

* **Observed statistic summary**
  Min/max/mean/std and quantiles of the statistic across tested edges.

* **Pooled-null FDR curve**
  A table over thresholds `t`:

  * `N_t`: number of observed edges with statistic ≥ t
  * `FP_t`: expected false positives from the pooled null
  * `TP_t`: estimated true positives (≈ max(N_t − FP_t, 0))
  * `FDR_t`: estimated FDR at that threshold

* **Top edges**
  Printed edges include:

  * observed correlation statistic
  * estimated FDR at that statistic threshold
  * optional pair-specific permutation p-values (if enabled)

---

## Input file formats

### Matrix file

* TSV/CSV (optionally gzipped `.gz`)
* Can be local path or URL
* Default assumption:

  * **rows = entities**
  * **columns = samples** (Pearson may aggregate to group means; Bayesian requires grouping)

Helpful parsing flags:

* `--no-header` / `--no-row-names` for “raw numeric” matrices
* `--transpose` if samples are rows
* `--no-header-col-start 1` if metadata expects `col1..` instead of `col0..`

### Metadata file (sample - group)

* TSV/CSV
* Must contain sample IDs that match the matrix column names
* Default column names: `sample` and `group` (configurable)

---

## Reproducibility

The pipeline is designed to be reproducible:

* `--seed` controls permutation randomness
* `--edge-seed` controls candidate edge sampling (when max-edges applies)
* `--seed-top` controls top-edge p-value permutations

The pure Python Bayesian reference (`brnperm_py`) mirrors deterministic RNG behavior used in the kernels to make comparisons meaningful.

---

## Project layout (high level)

* `src/` and `include/` C++20 implementation of correlation + permutation kernels
* `bindings/python/` Python bindings for the C++ extension
* `python/brnperm/` Python package wrapper around the extension (`import brnperm`)
* `brnperm_py/` Pure Python Bayesian reference implementation (`import brnperm_py`)
* `scripts/` End-to-end scripts (start here)
* `tests/` C++ and Python tests

---

## Where to look next

* **Full CLI documentation:** `scripts/README.md`
* **Build instructions:** `docs/DEVELOPMENT.md`
* **Examples:** run `python scripts/public_matrix_demo.py --help` (or the PyBayes variant)

---

## License

See `LICENSE`.