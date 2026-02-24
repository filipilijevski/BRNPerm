# Development

This repository contains:

- A **C++20** core (permutation testing, Bayesian grouped correlation, pooled-null histograms)
- A **Python extension module** `brnperm` built from the C++ core
- A pure-Python reference implementation `brnperm_py` used for correctness checks and timing comparisons
- End-to-end scripts in `scripts/` (C++ extension pipeline and pure-Python pipeline)

---

## Prerequisites

### Required
- **Python** 3.10+ (3.11+ recommended)
- **CMake** 3.20+ (3.24+ recommended)
- A **C++20 compiler**
  - Linux: GCC 11+ or Clang 14+
  - macOS: Apple Clang (Xcode) with C++20 support
  - Windows: MSVC 2022

### Strongly recommended
- **Ninja** build system (faster builds than Make)
- A fresh virtual environment (`venv`)

### Linux build dependencies (common)
On Debian/Ubuntu, you typically need:
- `build-essential`
- `cmake`
- `ninja-build` (recommended)
- `python3-dev` (headers)
- `libomp-dev` (if you want OpenMP via LLVM toolchain; exact package name varies)

Exact packages vary by distro/toolchain.

---

## Repository layout (high-level)

- `src/brnperm/` and `include/brnperm/` - C++ core
- `bindings/python/` - Python bindings (C++ extension)
- `python/brnperm/` - Python package wrapper for the C++ extension (`import brnperm`)
- `brnperm_py/` - pure-Python reference implementation (`import brnperm_py`)
- `scripts/` - demo pipelines
- `tests/cpp/` and `tests/python/` - unit tests

---

## Recommended developer workflow (Python-first)

This is the simplest way to build and use the C++ extension from Python.

### 1) Create and activate a virtual environment
```bash
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\Activate.ps1 # Windows PowerShell
````

### 2) Upgrade pip and install editable package

From the repo root:

```bash
python -m pip install -U pip
python -m pip install -e .
```

This will build the C++ extension and install the Python package `brnperm`
into the active environment.

### 3) Verify install

```bash
python -c "import brnperm; print('brnperm version:', brnperm.__version__)"
```

---

## Manual CMake build (C++ tests / CLI / benchmarking)

If you want to run the C++ test suite via `ctest` or build C++ targets directly:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build
```

Notes:

* `-DCMAKE_BUILD_TYPE=Release` matters a lot for performance.
* You can remove the build directory to force a clean rebuild:

  ```bash
  rm -rf build
  ```

---

## Running Python tests

Install dev requirements (if you use the repo’s `requirements-dev.txt`):

```bash
python -m pip install -r requirements-dev.txt
pytest -q
```

---

## Running the demo scripts

### C++ extension version (fast): `public_matrix_demo.py`

This script uses `import brnperm` (the compiled extension package).

From the repo root:

```bash
python scripts/public_matrix_demo.py --help
```

Typical usage requires:

* `--matrix PATH_OR_URL`
* for Pearson mode:

  * either `--already-grouped` (columns already represent groups)
  * or `--metadata` to aggregate samples into group means
* for Bayesian modes:

  * integer non-negative counts
  * `--metadata` (unless `--already-grouped`, which treats each column as group size 1)

### Pure Python reference version: `public_matrix_demo_pybayes.py`

This script uses `import brnperm_py` (pure Python reference kernels).
It supports Bayesian modes only.

```bash
python scripts/public_matrix_demo_pybayes.py --help
```

Important:

* `brnperm_py/` is a repo module. The script adds the repo root to `sys.path`,
  so running it from the repo root is recommended.

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'brnperm'`

You haven’t built/installed the extension into the active Python environment.

Fix:

```bash
source .venv/bin/activate
python -m pip install -e .
python -c "import brnperm; print(brnperm.__version__)"
```

### `ModuleNotFoundError: No module named 'brnperm_py'`

You are likely not running from the repo root, or the `brnperm_py/` directory
is missing.

Fix:

* Run from repo root, e.g.:

  ```bash
  python scripts/public_matrix_demo_pybayes.py --help
  ```
* Ensure the repo contains `brnperm_py/__init__.py`

### OpenMP issues

The C++ extension may be built with or without OpenMP depending on compiler/toolchain.
If OpenMP is disabled, `--omp-threads` will be ignored and `--openmp-info` may report disabled.

### Performance tips

* Use Release builds (`-DCMAKE_BUILD_TYPE=Release`)
* Prefer the C++ script (`public_matrix_demo.py`) for large matrices
* Use `--max-entities` / `--max-edges` to limit workload when needed