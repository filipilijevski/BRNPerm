# Development

## Prerequisites
- CMake (3.20+ recommended)
- A C++20 compiler (GCC, Clang, or MSVC)
- Python (3.10+ recommended) with pip

## Configure and build (C++ only)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build
```

## Install Python package (editable)
```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

python -m pip install -U pip
python -m pip install -e .
python -c "import brnperm; print(brnperm.__version__)"
```

## Run Python tests
```bash
python -m pip install -r requirements-dev.txt
pytest -q
```
