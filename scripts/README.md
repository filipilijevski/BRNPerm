# brnperm Scripts

This folder contains runnable scripts for demos and figure generation.

There are **two main entry points**:

- **`public_matrix_demo.py`**  
  Uses the **compiled C++ extension** (`import brnperm`).  
  Supports:
  - Pearson correlation on real-valued matrices
  - Grouped Bayesian correlation on **non-negative integer count** matrices (fast / exact)
  - Optional OpenMP info / thread control (if enabled in the build)

- **`public_matrix_demo_pybayes.py`**  
  Uses the **pure Python / NumPy reference implementation** (`import brnperm_py as brnperm`).  
  Supports:
  - Bayesian correlation modes only (fast / exact)
  - Intended for correctness reference + timing comparisons vs the C++ extension
  - OpenMP controls are **no-ops** (prints “disabled” info)

Both scripts run the same high-level pipeline:
1. Load a matrix (TSV/CSV, optionally `.gz`, optionally URL download with caching)
2. Optional transpose
3. Grouping:
   - Pearson: optional sample-group mapping to compute **group means**
   - Bayesian: requires sample-group structure (unless `--already-grouped`)
4. Sanitize/filter rows (missingness, constants, variance cap)
5. Build candidate edges (all pairs or uniform sampled subset)
6. Run permutations to build a **pooled-null histogram**
7. Convert pooled null into an **FDR(t) curve**
8. Print top edges ranked by observed statistic
9. Optional: plots + pair-specific permutation p-values for top edges

---

## Installation / Setup

### Option A — C++ extension (fast path, recommended)
You need `brnperm` importable.

Typical workflow (from repo root):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip

# Build/install the extension (exact command depends on your build system,
# but these are common patterns):
python -m pip install -e .
# or:
python -m pip install .
```

Typical workflow (from repo root):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip

# Build/install the extension (exact command depends on your build system,
# but these are common patterns):
python -m pip install -e .
# or:
python -m pip install .
```

Sanity check:

```bash
python -c "import brnperm; print(brnperm)"
```

If that import fails, see `docs/DEVELOPMENT.md`.

### Option B — Pure Python Bayesian reference (no compilation)

You need `numpy`. The script also tries to make the repo root importable, so it should work when run from the repo.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip numpy
```

Sanity check:

```bash
python -c "import brnperm_py; print(brnperm_py)"
```

If that fails, ensure:

* the folder `brnperm_py/` exists and contains `__init__.py`
* you are running the script from within the repo (or set `PYTHONPATH` to the repo root)

---

## Quickstart Examples

### 1) Pearson (C++ extension): sample-level matrix + metadata to group means

Use this for continuous/normalized data (or transformed counts), where Pearson makes sense.

```bash
python scripts/public_matrix_demo.py \
  --matrix data/expression.tsv \
  --metadata data/metadata.csv \
  --sample-col sample \
  --group-col group \
  --transform log1p \
  --min-group-size 2 \
  --tail one-sided \
  --K 200 \
  --max-entities 500 \
  --max-edges 200000 \
  --top-edges 25 \
  --plot-fdr \
  --timing
```

### 2) Pearson (C++ extension): matrix already contains groups (no metadata)

If columns already represent groups:

```bash
python scripts/public_matrix_demo.py \
  --matrix data/group_means.tsv \
  --already-grouped \
  --tail two-sided \
  --K 500 \
  --top-edges 25
```

### 3) Bayesian (C++ extension): count matrix + metadata (fast)

Use this for **non-negative integer counts** where grouping/replicates matter.

```bash
python scripts/public_matrix_demo.py \
  --matrix data/counts.tsv \
  --metadata data/metadata.csv \
  --corr-mode bayesian-fast \
  --prior-mass 1.0 \
  --min-group-size 2 \
  --tail one-sided \
  --K 200 \
  --max-entities 500 \
  --max-edges 200000 \
  --top-edges 25 \
  --plot-fdr \
  --timing
```

### 4) Bayesian (pure Python): count matrix + metadata (fast / exact)

Pure Python version mirrors the Bayesian paths for timing/correctness.

```bash
python scripts/public_matrix_demo_pybayes.py \
  --matrix data/counts.tsv \
  --metadata data/metadata.csv \
  --corr-mode bayesian-fast \
  --prior-mass 1.0 \
  --min-group-size 2 \
  --tail one-sided \
  --K 200 \
  --max-entities 500 \
  --max-edges 200000 \
  --top-edges 25 \
  --plot-fdr \
  --timing
```

Exact Bayesian mode (more expensive, more exact terms):

```bash
python scripts/public_matrix_demo_pybayes.py \
  --matrix data/counts.tsv \
  --metadata data/metadata.csv \
  --corr-mode bayesian-exact \
  --prior-mass 1.0 \
  --K 200
```

---

## What the scripts print (outputs)

You’ll typically see:

* **Matrix loaded** + basic stats (rows/cols/finite fraction)
* **After filtering** + remaining entity count and (Bayesian) group size stats
* **Edges tested** and **Permutations K**
* **Observed statistic summary** (min/max/mean/std/quantiles)
* **Pooled-null FDR curve** table:

  * `t` = statistic threshold
  * `N_t` = number of observed edges with statistic ≥ t
  * `FP_t` = expected false positives from pooled null
  * `TP_t` = max(N_t − FP_t, 0)
  * `FDR_t` = FP_t / max(N_t, 1) (conceptually)
* **Top edges**: ranked by observed statistic with an estimated FDR at that statistic

Optional plots are written to PNG files.

---

## CLI Reference (every option)

> Notes:
>
> * Options labeled **(C++ only)** exist only in `public_matrix_demo.py`.
> * Options labeled **(PyBayes only)** exist only in `public_matrix_demo_pybayes.py`.
> * If an option appears in both scripts, the meaning is the same unless stated otherwise.

### Input matrix and parsing

* `--matrix PATH_OR_URL` (required)
  Matrix file path (TSV/CSV, optionally `.gz`) or URL (`http://` / `https://`).
  **Rows = entities**, **columns = samples or groups** depending on mode.

* `--delimiter {",","\t"}`
  Force delimiter. If omitted, scripts auto-detect from the first data line.

* `--no-header`
  Treat the matrix as having **no header row**.
  Column names will be generated as `col0, col1, ...` (configurable).

* `--no-header-col-prefix PREFIX`
  Prefix for generated column names when `--no-header` is set (default: `col`).

* `--no-header-col-start N`
  Starting index for generated column names (default: `0`).
  Useful when metadata uses `col1..` naming: set `--no-header-col-start 1`.

* `--no-row-names`
  Matrix does **not** have a row-name (entity ID) column.
  Entities will be named `row0, row1, ...`.

* `--transpose`
  Transpose matrix after loading (swap rows/cols).
  Useful if your file is samples×entities instead of entities×samples.

* `--cache-dir DIR`
  Where URL downloads are cached (default: `scripts/.cache`).
  If the cached file exists and is non-empty, it is reused.

### Correlation mode selection

**`public_matrix_demo.py` (C++ extension):**

* `--corr-mode pearson` (default)
  Pearson correlation on **group columns** (either already grouped or computed as group means).
  Works on float matrices and supports transforms.

* `--corr-mode bayesian-fast`
  Bayesian grouped correlation using precomputed Bayesian moments, faster approximation.

* `--corr-mode bayesian-exact`
  Bayesian grouped correlation including additional exact terms, slower.

**`public_matrix_demo_pybayes.py` (pure Python):**

* `--corr-mode bayesian-fast` (default)
* `--corr-mode bayesian-exact`

### Bayesian prior control (Bayesian modes only)

* `--prior-mass FLOAT` (default: `1.0`)
  Dirichlet **total prior mass** used in Bayesian preprocessing.

  * Larger prior mass → more smoothing/shrinkage toward the prior
  * Smaller prior mass → less smoothing; more driven by observed counts
    Must be `> 0`.

### Metadata (sample - group mapping)

* `--metadata PATH`
  TSV/CSV mapping samples to groups. Required for:

  * Pearson when `--already-grouped` is NOT set (to compute group means)
  * Bayesian when `--already-grouped` is NOT set (to define groups)

* `--metadata-delimiter {",","\t"}`
  Force metadata delimiter. If omitted, auto-detect.

* `--metadata-no-header`
  Metadata has no header row; scripts assume first two columns are sample/group.

* `--sample-col NAME` (default: `sample`)
  Column name in metadata representing sample IDs.

* `--group-col NAME` (default: `group`)
  Column name in metadata representing group IDs.

* `--min-group-size INT` (default: `1`)
  Groups with fewer than this many samples are dropped.

  * In Pearson: affects which groups remain when computing group means.
  * In Bayesian: affects which groups remain for grouped Bayesian correlation.

### `--already-grouped`

* `--already-grouped`
  Interpretation depends on mode:

  **Pearson:**
  Columns are already groups: skip metadata and group-mean aggregation.

  **Bayesian:**
  Treat each column as its own “group” (group size = 1).
  This is useful if your data is already aggregated, but note:

  * Some Bayesian “replicate within group” benefits are lost
  * Fold plots are incompatible with `--already-grouped`

### Pearson-only preprocessing (C++ script only)

* `--transform {none,log1p,rpm}` (default: `none`) **(C++ only)**
  Applied before group means are computed:

  * `none`: no transform
  * `log1p`: log(1+x) with negatives set to NaN (warns)
  * `rpm`: reads-per-million normalization per column (negatives set to NaN, warns)

  **Bayesian modes require `--transform none`.**

### Missing values and row filtering

* `--min-groups-nonmissing INT` (default: `2`)
  Drop any entity row that has fewer than this many finite values after grouping/selection.

* `--missing ...`
  Handling for remaining missing values after filtering:

  * C++ script (`public_matrix_demo.py`): `impute-rowmean`, `impute-zero`, `drop`

    * default: `impute-rowmean`
    * Bayesian overrides `impute-rowmean` to `impute-zero` (counts must remain integers)
  * PyBayes script: `impute-zero`, `drop`

    * default: `impute-zero`

  Meanings:

  * `drop`: drop any row containing any NaN
  * `impute-zero`: replace NaNs with 0
  * `impute-rowmean`: replace NaNs with that row’s mean (Pearson-friendly)

* Constant row removal
  Both scripts automatically drop rows with zero variance (after missing handling).

* `--max-entities INT` (default: `500`)
  Keep only the top-N rows by variance (0 disables).
  This is a *major* runtime control because edges scale as O(m²).

### Edge construction / sampling

* `--max-edges INT` (default: `200000`)
  Maximum number of candidate edges (pairs of entities) to test.

  * If `m*(m-1)/2 <= max_edges`: use all pairs
  * Else: sample edges uniformly without replacement (approx) using `--edge-seed`

* `--edge-seed INT` (default: `777`)
  RNG seed for edge sampling when `--max-edges` limits the total.

### Permutations, pooled null, and FDR

* `--K INT` (default: `200`)
  Number of permutations used for the pooled-null histogram.
  Larger K → smoother/more stable pooled null and FDR curve; more runtime.

* `--seed INT` (default: `123`)
  RNG seed for permutations (reproducibility).

* `--num-bins INT` (default: `2001`)
  Number of histogram bins over the statistic domain.
  More bins → higher resolution pooled null (slightly more memory).

* `--tail {one-sided,two-sided}` (default: `one-sided`)
  Which tail is used for null calibration and FDR:

  * `one-sided`: focuses on positive correlations (r in [-1, 1], thresholding uses r ≥ t)
  * `two-sided`: uses |r| (thresholding uses |r| ≥ t)

* `--fdr-points INT` (default: `200`)
  Number of threshold points t evaluated when printing the FDR curve.

### Top edges and optional pairwise p-values

* `--top-edges INT` (default: `25`)
  Print the top edges ranked by the observed statistic (r or |r|).

* `--top-edges-pvalues`
  Additionally compute **pair-specific** permutation p-values for the printed top edges.
  This is extra work, but only for the top edges (not all edges).

* `--K-top INT` (default: `200`)
  Permutations used for those pair-specific p-values.

* `--seed-top INT` (default: `999`)
  RNG seed for the top-edge p-value permutations.

### Plots (matplotlib required)

* `--plot-fdr`
  Save the pooled-null calibration figure (counts + FDR curve).

* `--plot-fdr-out PATH`
  Output path for FDR plot (default: `pooled_null_fdr.png`).

* `--plot-corr-dists`
  Save correlation distribution plot comparing observed vs permutation.
  Works in both scripts:

  * Pearson: distribution over Pearson r
  * Bayesian: distribution over Bayesian r

* `--plot-corr-dists-out PATH`
  Output path for corr distribution plot:

  * C++ default depends on mode (`pearson_corr_dists.png` or `bayesian_corr_dists.png`)
  * PyBayes default: `bayesian_corr_dists.png`

* `--plot-fold-corr-dists`
  Split samples within each group into two folds and plot fold-specific distributions.
  Requirements:

  * must provide `--metadata`
  * must NOT use `--already-grouped`
  * groups must have at least 2 samples (and at least `max(2, min_group_size)`)

* `--plot-fold-corr-dists-out PATH`
  Output path for fold distribution plot:

  * C++ default depends on mode (`pearson_fold_corr_dists.png` or `bayesian_fold_corr_dists.png`)
  * PyBayes default: `bayesian_fold_corr_dists.png`

* `--plot-dpi INT` (default: `150`)
  DPI for plot outputs.

### Entropy filtering and distribution performance controls (plots)

These are used only for distribution plots (`--plot-corr-dists` / `--plot-fold-corr-dists`):

* `--entropy-drop-percent FLOAT` (default: `10.0`)
  For “high entropy” subset curves, drop the lowest X% entropy entities.

  * `0` keeps all rows
  * Larger values make the subset smaller and “more variable” by this heuristic

* `--dist-max-edges INT` (default: `0`)
  Distribution plots ideally use all pairs, but that can be O(m²).

  * `0`: use all pairs
  * `>0`: sample that many pairs uniformly and **scale** histogram counts to approximate all-pairs

### Performance / observability

* `--timing`
  Print a per-stage timing breakdown + total runtime.

* `--progress`
  Print a stage-based progress log to stderr.

* `--openmp-info`
  Print OpenMP runtime info.

  * C++ script: prints real OpenMP info if available
  * PyBayes script: prints “disabled” (pure Python)

* `--omp-threads INT`
  Request a specific OpenMP thread count.

  * C++ script: sets thread count if OpenMP is enabled
  * PyBayes script: no-op (warns)

---

## Troubleshooting (common failures)

### “No module named brnperm”

The C++ extension is not installed/built in your environment.

* Build/install from repo root (see `docs/DEVELOPMENT.md`)
* Verify: `python -c "import brnperm"`

### “No module named brnperm_py”

The pure Python package isn’t importable.

* Ensure `brnperm_py/` exists and contains `__init__.py`
* Run from the repo (or set `PYTHONPATH` to repo root)
* Verify: `python -c "import brnperm_py"`

### “No matrix columns matched metadata sample IDs”

Usually a naming mismatch:

* If matrix has no header, add `--no-header`
* If metadata uses `col1..` but your generated names start at `col0`, set `--no-header-col-start 1`
* If samples are rows, use `--transpose`
* If matrix has no row-name column, add `--no-row-names`

### Bayesian mode errors about non-integers or negatives

Bayesian modes require:

* finite values
* non-negative
* integer-valued (exact integers, even if stored as floats in the file)

If you have normalized data, use `--corr-mode pearson` instead.