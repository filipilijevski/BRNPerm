#!/usr/bin/env python3
"""
public_matrix_demo_pybayes.py

Pure-Python (NumPy) Bayesian reference implementation of the brnperm pipeline,
designed to mirror the Bayesian flow of public_matrix_demo.py for timing comparisons

Key differences from public_matrix_demo.py:
- Uses brnperm_py (pure Python) instead of the C++ extension
- Only supports Bayesian correlation modes for now:
    --corr-mode bayesian-fast
    --corr-mode bayesian-exact

Everything else (data loading, cleaning, edge construction, pooled-null FDR curve,
top edges printing, optional pairwise p-values, optional plots) mirrors the original public_matrix_demo.py

Deterministic RNG matches C++ SplitMix64 + Lemire bounded sampling
Histogram binning matches C++ clamping rules
Permutation logic matches the C++ kernels (including exact mode's Eg(covu) term)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import os
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# make repo root importable when running as 'python scripts/...'
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, os.pardir))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import brnperm_py as brnperm


@dataclass
class MatrixData:
    row_names: List[str]
    col_names: List[str]
    values: np.ndarray  # float64, shape (rows, cols)


@dataclass
class RunTimer:
    enabled: bool
    t0: float = field(default_factory=time.perf_counter)
    last: float = field(default_factory=time.perf_counter)
    phases: List[Tuple[str, float]] = field(default_factory=list)

    def mark(self, name: str) -> None:
        if not self.enabled:
            return
        now = time.perf_counter()
        self.phases.append((name, now - self.last))
        self.last = now

    def report(self) -> None:
        if not self.enabled:
            return
        total = time.perf_counter() - self.t0
        print("")
        print("Timing")
        for name, secs in self.phases:
            print(f"  {name}: {secs:.6g} s")
        print(f"  total: {total:.6g} s")
        print("")


class ProgressBar:
    """
    Stage-based progress reporter
    """

    def __init__(self, enabled: bool, total: int) -> None:
        self.enabled = bool(enabled)
        self.total = int(total) if int(total) > 0 else 1
        self.current = 0

    def step(self, stage_name: str) -> None:
        if not self.enabled:
            return
        self.current += 1
        if self.current > self.total:
            self.current = self.total
        msg = f"[progress {self.current}/{self.total}] {stage_name}"
        print(msg, file=sys.stderr)

    def done(self) -> None:
        if not self.enabled:
            return
        print("[progress done]", file=sys.stderr)


def _progress_stage_list(args: argparse.Namespace) -> List[str]:
    stages: List[str] = []

    stages.append("openmp_config")
    stages.append("download_or_cache")
    stages.append("load_matrix_table")
    stages.append("transpose")
    stages.append("apply_transform_or_validate")
    stages.append("load_metadata_and_grouping")
    stages.append("sanitize_and_print_stats")
    stages.append("filter_rows")
    stages.append("build_candidate_edges")

    # isolate correlation-prep kernels from Python setup/printing
    stages.append("prep_corr_inputs")

    stages.append("bayesian_validate_cast_counts")
    stages.append("bayesian_compute_totals")
    stages.append("bayesian_grouped_preprocess_py")

    # isolate pooled-null kernel from Python kwarg construction
    stages.append("prepare_pooled_null_kwargs")
    stages.append("pooled_null_histogram_py")
    stages.append("pooled_null_postprocess")
    stages.append("compute_fdr_curve")
    stages.append("print_fdr_curve")

    if bool(args.plot_fdr):
        stages.append("plot_fdr")

    if bool(args.plot_corr_dists):
        stages.append("corr_dists_entropy")
        stages.append("corr_dists_edges_all")
        stages.append("corr_dists_compute_all")
        stages.append("corr_dists_edges_high_entropy")
        stages.append("corr_dists_compute_high_entropy")
        stages.append("corr_dists_plot")

    if bool(args.plot_fold_corr_dists):
        stages.append("fold_build_offsets_samples")
        stages.append("fold1_bayesian_preprocess_py")
        stages.append("fold2_bayesian_preprocess_py")
        stages.append("fold_entropy")
        stages.append("fold_edges_all")
        stages.append("fold1_corr_dist_all")
        stages.append("fold2_corr_dist_all")
        stages.append("fold_edges_high_entropy")
        stages.append("fold1_corr_dist_high_entropy")
        stages.append("fold2_corr_dist_high_entropy")
        stages.append("fold_plot")

    stages.append("top_edges_select")
    if bool(args.top_edges_pvalues):
        stages.append("prepare_top_edge_pvalues_kwargs")
        stages.append("top_edge_pvalues_py")
    stages.append("top_edges_print")
    stages.append("timing_report")
    return stages


def _mark(timer: RunTimer, progress: ProgressBar, stage_name: str) -> None:
    timer.mark(stage_name)
    progress.step(stage_name)


def _is_url(s: str) -> bool:
    try:
        u = urllib.parse.urlparse(s)
        return u.scheme in ("http", "https")
    except Exception:
        return False


def _download_to_cache(url: str, cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    basename = os.path.basename(urllib.parse.urlparse(url).path)
    if not basename:
        basename = "downloaded_matrix"
    out_path = os.path.join(cache_dir, basename)

    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return out_path

    with urllib.request.urlopen(url) as resp:
        data = resp.read()

    with open(out_path, "wb") as f:
        f.write(data)

    return out_path


def open_text_maybe_gz(path: str) -> io.TextIOBase:
    if path.endswith(".gz"):
        f = gzip.open(path, "rb")
        return io.TextIOWrapper(f, encoding="utf-8", newline="")
    return open(path, "r", encoding="utf-8", newline="")


def detect_delimiter(path: str) -> str:
    # peek at first non-empty, non-comment line
    with open_text_maybe_gz(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if "\t" in s and "," not in s:
                return "\t"
            if "," in s and "\t" not in s:
                return ","
            # default to tab
            return "\t"
    return "\t"


def _looks_numeric(s: str) -> bool:
    t = s.strip()
    if t == "":
        return False
    try:
        float(t)
        return True
    except Exception:
        return False


def _parse_float(s: str) -> float:
    t = s.strip()
    if t == "" or t.lower() in ("na", "nan", "null", "none"):
        return float("nan")
    return float(t)


def load_matrix_table(
    path: str,
    delimiter: Optional[str],
    has_header: bool = True,
    has_row_names: bool = True,
    no_header_col_prefix: str = "col",
    no_header_col_start: int = 0,
) -> MatrixData:
    """
    Load a matrix table from TSV/CSV (optionally gz)

    Parse line-by-line into a growable NumPy buffer

    When has_header is False, we generate column names:
      f"{no_header_col_prefix}{j + no_header_col_start}"
    useful when metadata uses col1 naming rather than col0
    """
    if delimiter is None:
        delimiter = detect_delimiter(path)

    row_names: List[str] = []
    col_names: List[str] = []

    data: Optional[np.ndarray] = None
    ncols: Optional[int] = None
    cap = 0
    nrows = 0

    with open_text_maybe_gz(path) as f:
        reader = csv.reader(f, delimiter=delimiter)
        header: Optional[List[str]] = None

        for raw in reader:
            if not raw:
                continue
            if len(raw) == 1 and raw[0].strip().startswith("#"):
                continue

            if header is None and has_header:
                header = raw

                # warnings for various cases we want to avoid
                check = header[1:] if has_row_names else header
                if check:
                    k = min(32, len(check))
                    num_numeric = sum(1 for x in check[:k] if _looks_numeric(x))
                    frac = float(num_numeric) / float(k)
                    if frac >= 0.9:
                        print(
                            "WARNING: matrix header row appears numeric. "
                            "This file may have no header. Consider adding --no-header "
                            "(and possibly --no-row-names).",
                            file=sys.stderr,
                        )
                if has_row_names and header and _looks_numeric(header[0]):
                    print(
                        "WARNING: first header field appears numeric. "
                        "This file may have no row name column. Consider --no-row-names.",
                        file=sys.stderr,
                    )

                if has_row_names:
                    col_names = [c.strip() for c in header[1:]]
                else:
                    col_names = [c.strip() for c in header]
                continue

            if header is None:
                # no header then infer generic column names from the first data row
                if has_row_names:
                    ncols_in = len(raw) - 1
                else:
                    ncols_in = len(raw)
                if ncols_in <= 0:
                    raise RuntimeError("Could not infer column count from first row")

                start = int(no_header_col_start)
                prefix = str(no_header_col_prefix)

                col_names = [f"{prefix}{j + start}" for j in range(ncols_in)]
                header = col_names

                if has_row_names and raw and _looks_numeric(raw[0]):
                    print(
                        "WARNING: first field of the first data row appears numeric, "
                        "but --no-row-names was not set. If your matrix has no row names, "
                        "add --no-row-names.",
                        file=sys.stderr,
                    )

            if has_row_names:
                row_names.append(raw[0].strip())
                vals = raw[1:]
            else:
                row_names.append(f"row{len(row_names)}")
                vals = raw

            if ncols is None:
                ncols = len(vals)
                if ncols <= 0:
                    raise RuntimeError("Matrix has zero columns")
                cap = 1024
                data = np.empty((cap, ncols), dtype=np.float64)
            else:
                if len(vals) != ncols:
                    raise RuntimeError(
                        f"Row has wrong number of columns: got {len(vals)}, expected {ncols}"
                    )

            if nrows >= cap:
                new_cap = cap * 2
                assert data is not None
                grown = np.empty((new_cap, ncols), dtype=np.float64)
                grown[:nrows, :] = data[:nrows, :]
                data = grown
                cap = new_cap

            try:
                row_vec = np.asarray(vals, dtype=np.float64)
            except ValueError:
                row_vec = np.array([_parse_float(x) for x in vals], dtype=np.float64)

            assert data is not None
            data[nrows, :] = row_vec
            nrows += 1

    if nrows == 0 or data is None or ncols is None:
        raise RuntimeError(f"Matrix file is empty: {path}")

    X = data[:nrows, :]
    if X.ndim != 2:
        raise RuntimeError("Parsed matrix is not 2D")

    if len(row_names) != X.shape[0]:
        raise RuntimeError("Row name count mismatch")

    if len(col_names) != X.shape[1]:
        raise RuntimeError("Column name count mismatch")

    return MatrixData(row_names=row_names, col_names=col_names, values=X)


def load_sample_to_group_mapping(
    path: str,
    delimiter: Optional[str],
    has_header: bool,
    sample_col: str,
    group_col: str,
) -> Dict[str, str]:
    if delimiter is None:
        delimiter = detect_delimiter(path)

    sample_to_group: Dict[str, str] = {}

    with open_text_maybe_gz(path) as f:
        reader = csv.reader(f, delimiter=delimiter)
        header: Optional[List[str]] = None
        sample_idx = -1
        group_idx = -1

        for raw in reader:
            if not raw:
                continue
            if len(raw) == 1 and raw[0].strip().startswith("#"):
                continue

            if header is None and has_header:
                header = [x.strip() for x in raw]
                try:
                    sample_idx = header.index(sample_col)
                    group_idx = header.index(group_col)
                except ValueError as e:
                    raise RuntimeError(
                        f"Metadata header missing required columns: sample_col={sample_col}, group_col={group_col}"
                    ) from e
                continue

            if header is None:
                # no header then assume first two columns
                header = ["sample", "group"]
                sample_idx = 0
                group_idx = 1

            if sample_idx >= len(raw) or group_idx >= len(raw):
                continue

            s = raw[sample_idx].strip()
            g = raw[group_idx].strip()
            if s == "" or g == "":
                continue

            if s in sample_to_group:
                prev = sample_to_group[s]
                if prev != g:
                    print(
                        "WARNING: duplicate sample ID in metadata with conflicting groups: "
                        f"sample='{s}' prev_group='{prev}' new_group='{g}'. Using last.",
                        file=sys.stderr,
                    )
                else:
                    print(
                        f"WARNING: duplicate sample ID in metadata: sample='{s}' group='{g}'. Using last.",
                        file=sys.stderr,
                    )

            sample_to_group[s] = g

    if not sample_to_group:
        raise RuntimeError(f"No sample->group mappings found: {path}")

    return sample_to_group


def filter_and_order_columns_by_group_for_bayesian(
    mat: MatrixData,
    sample_to_group: Dict[str, str],
    min_group_size: int,
) -> Tuple[MatrixData, List[str], np.ndarray, np.ndarray]:
    """
    Bayesian modes require explicit sample-group structure

    This function:
      - Keeps only columns (samples) that appear in sample_to_group
      - Drops groups with size < min_group_size
      - Reorders columns to be contiguous by group (groups sorted by name)
      - Returns (mat2, group_names, group_offsets, group_samples)

    group_offsets/group_samples are for brnperm_py.bayesian_grouped_preprocess
    """
    groups: Dict[str, List[int]] = {}
    missing_samples: List[str] = []

    for j, sample in enumerate(mat.col_names):
        g = sample_to_group.get(sample)
        if g is None:
            missing_samples.append(sample)
            continue
        groups.setdefault(g, []).append(j)

    if missing_samples:
        print(
            f"WARNING: {len(missing_samples)} columns not found in metadata mapping",
            file=sys.stderr,
        )

    if not groups:
        ex_cols = ", ".join(mat.col_names[:5])
        ex_meta = ", ".join(list(sample_to_group.keys())[:5])
        raise RuntimeError(
            "No matrix columns matched metadata sample IDs. "
            f"Example matrix columns: [{ex_cols}]. "
            f"Example metadata samples: [{ex_meta}]. "
            "If your matrix file has no header row, add --no-header. "
            "If your metadata uses col1.. naming and your matrix is --no-header, "
            "set --no-header-col-start 1. "
            "If your matrix has no row name column, add --no-row-names. "
            "If your matrix is transposed (samples are rows), add --transpose."
        )

    items: List[Tuple[str, List[int]]] = []
    for g, idx in groups.items():
        if len(idx) >= int(min_group_size):
            items.append((g, idx))

    if not items:
        sizes = sorted((len(v) for v in groups.values()), reverse=True)
        top_sizes = ", ".join(str(x) for x in sizes[:10])
        raise RuntimeError(
            "All groups were filtered out by min_group_size. "
            f"min_group_size={int(min_group_size)}. "
            f"Top group sizes (largest first): [{top_sizes}]."
        )

    items.sort(key=lambda t: t[0])

    ordered_col_idx: List[int] = []
    group_names: List[str] = []
    group_offsets_list: List[int] = [0]

    for g, idx in items:
        # deterministic within-group ordering
        idx_sorted = sorted(idx, key=lambda j: mat.col_names[int(j)])
        ordered_col_idx.extend(idx_sorted)
        group_names.append(g)
        group_offsets_list.append(group_offsets_list[-1] + len(idx_sorted))

    if len(ordered_col_idx) == 0:
        raise RuntimeError("No columns remain after Bayesian group filtering")

    X2 = np.asarray(mat.values[:, ordered_col_idx], dtype=np.float64)
    col2 = [mat.col_names[int(j)] for j in ordered_col_idx]
    mat2 = MatrixData(row_names=mat.row_names, col_names=col2, values=X2)

    group_offsets = np.asarray(group_offsets_list, dtype=np.uint32)
    group_samples = np.arange(int(X2.shape[1]), dtype=np.uint32)

    if int(group_offsets[-1]) != int(group_samples.shape[0]):
        raise RuntimeError("Internal error: group_offsets/group_samples mismatch")

    return mat2, group_names, group_offsets, group_samples


def _validate_and_cast_counts_uint32(X: np.ndarray) -> np.ndarray:
    """
    Validate that X is a finite non-negative integer matrix and cast to uint32

    Bayesian modes require integer non-negative counts. Counts can be stored
    as float64 in the input file as long as all values are exact integers.
    """
    Y = np.asarray(X, dtype=np.float64)

    if Y.ndim != 2:
        raise RuntimeError("Counts matrix must be 2D")

    if not np.isfinite(Y).all():
        raise RuntimeError(
            "Bayesian modes require finite count values. "
            "Handle missing values via --missing impute-zero or --missing drop."
        )

    min_v = float(np.min(Y)) if Y.size else 0.0
    if min_v < 0.0:
        raise RuntimeError(
            f"Bayesian modes require non-negative counts. Found min value: {min_v}"
        )

    flo = np.floor(Y)
    if not np.array_equal(Y, flo):
        bad = np.where(Y != flo)
        ex_n = min(8, int(bad[0].size))
        examples: List[str] = []
        for k in range(ex_n):
            i = int(bad[0][k])
            j = int(bad[1][k])
            examples.append(f"(row={i}, col={j}, value={float(Y[i, j])})")
        ex = ", ".join(examples)
        raise RuntimeError(
            "Bayesian modes require integer counts (no decimals). "
            f"Examples of non-integer entries: {ex}"
        )

    max_v = float(np.max(Y)) if Y.size else 0.0
    max_u32 = float(np.iinfo(np.uint32).max)
    if max_v > max_u32:
        raise RuntimeError(
            "Counts exceed uint32 range required by the Bayesian kernels. "
            f"Found max value: {max_v}, max uint32: {max_u32}"
        )

    return Y.astype(np.uint32, copy=False)


def _corr_mode_to_enum(corr_mode: str) -> brnperm.CorrelationMode:
    cm = str(corr_mode).strip().lower()
    if cm == "bayesian-fast":
        return brnperm.CorrelationMode.BayesianFast
    if cm == "bayesian-exact":
        return brnperm.CorrelationMode.BayesianExact
    raise RuntimeError(f"Unknown --corr-mode: {corr_mode}")


def _corr_mode_label(corr_mode_enum: brnperm.CorrelationMode) -> str:
    if corr_mode_enum == brnperm.CorrelationMode.BayesianFast:
        return "BayesianFast"
    if corr_mode_enum == brnperm.CorrelationMode.BayesianExact:
        return "BayesianExact"
    return str(corr_mode_enum)


def _split_groups_two_folds(
    col_names: List[str],
    sample_to_group: Dict[str, str],
    seed: int,
    min_group_size: int,
) -> Tuple[Dict[str, List[int]], Dict[str, List[int]]]:
    """
    Deterministically split sample indices into two folds within each group
    Groups with < max(2, min_group_size) samples are skipped
    """
    groups: Dict[str, List[int]] = {}
    for j, sample in enumerate(col_names):
        g = sample_to_group.get(sample)
        if g is None:
            continue
        groups.setdefault(g, []).append(j)

    rng = np.random.default_rng(int(seed))

    fold1: Dict[str, List[int]] = {}
    fold2: Dict[str, List[int]] = {}

    req = max(2, int(min_group_size))

    for g in sorted(groups.keys()):
        idx = groups[g]
        if len(idx) < req:
            continue
        perm = rng.permutation(len(idx))
        half = len(idx) // 2
        i1 = [idx[int(k)] for k in perm[:half].tolist()]
        i2 = [idx[int(k)] for k in perm[half:].tolist()]
        if len(i1) == 0 or len(i2) == 0:
            continue
        fold1[g] = sorted(i1)
        fold2[g] = sorted(i2)

    return fold1, fold2


def apply_transform_or_validate_bayesian(X: np.ndarray) -> np.ndarray:
    # Bayesian-only script - no transform, just ensure float64 container
    return np.asarray(X, dtype=np.float64)


def sanitize_nonfinite_to_nan(mat: MatrixData) -> MatrixData:
    X = mat.values
    if np.isfinite(X).all():
        return mat
    Y = np.array(X, dtype=np.float64, copy=True)
    Y[~np.isfinite(Y)] = np.nan
    return MatrixData(row_names=mat.row_names, col_names=mat.col_names, values=Y)


def drop_bad_rows(mat: MatrixData, min_cols_nonmissing: int) -> MatrixData:
    X = mat.values
    finite = np.isfinite(X)
    good_counts = finite.sum(axis=1)
    keep = good_counts >= int(min_cols_nonmissing)

    if not np.any(keep):
        raise RuntimeError("All rows removed due to missingness filter")

    X2 = X[keep, :]
    row2 = [rn for rn, k in zip(mat.row_names, keep.tolist()) if k]
    return MatrixData(row_names=row2, col_names=mat.col_names, values=X2)


def impute_or_drop_missing(mat: MatrixData, mode: str) -> MatrixData:
    X = np.array(mat.values, dtype=np.float64, copy=True)
    X[~np.isfinite(X)] = np.nan

    if not np.isnan(X).any():
        return MatrixData(row_names=mat.row_names, col_names=mat.col_names, values=X)

    if mode == "drop":
        keep = ~np.isnan(X).any(axis=1)
        if not np.any(keep):
            raise RuntimeError("All rows removed due to missing values (mode=drop)")
        X2 = X[keep, :]
        row2 = [rn for rn, k in zip(mat.row_names, keep.tolist()) if k]
        return MatrixData(row_names=row2, col_names=mat.col_names, values=X2)

    if mode == "impute-zero":
        X[np.isnan(X)] = 0.0
        return MatrixData(row_names=mat.row_names, col_names=mat.col_names, values=X)

    raise RuntimeError(f"Unknown missing mode: {mode}")


def drop_constant_rows(mat: MatrixData, eps: float = 0.0) -> MatrixData:
    X = mat.values
    v = np.var(X, axis=1)
    keep = np.isfinite(v) & (v > float(eps))

    if not np.any(keep):
        raise RuntimeError("All rows removed as constant/zero-variance")

    X2 = X[keep, :]
    row2 = [rn for rn, k in zip(mat.row_names, keep.tolist()) if k]
    return MatrixData(row_names=row2, col_names=mat.col_names, values=X2)


def variance_filter_rows(mat: MatrixData, max_entities: int) -> MatrixData:
    if int(max_entities) <= 0:
        return mat

    X = mat.values
    if X.shape[0] <= int(max_entities):
        return mat

    v = np.var(X, axis=1)
    order = np.argsort(-v)
    keep_idx = order[: int(max_entities)]

    X2 = X[keep_idx, :]
    row2 = [mat.row_names[int(i)] for i in keep_idx.tolist()]
    return MatrixData(row_names=row2, col_names=mat.col_names, values=X2)


def make_all_pairs_edges(num_rows: int) -> Tuple[np.ndarray, np.ndarray]:
    if int(num_rows) < 2:
        raise RuntimeError("Need at least 2 rows for edges")

    E = (int(num_rows) * (int(num_rows) - 1)) // 2
    ei = np.empty(E, dtype=np.uint32)
    ej = np.empty(E, dtype=np.uint32)

    j_all = np.arange(int(num_rows), dtype=np.uint32)

    k = 0
    for i in range(int(num_rows) - 1):
        count = int(num_rows) - i - 1
        end = k + count
        ei[k:end] = np.uint32(i)
        ej[k:end] = j_all[i + 1 :]
        k = end

    if k != E:
        raise RuntimeError("Internal error building all-pairs edges")

    return ei, ej


def build_candidate_edges(num_rows: int, max_edges: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if int(num_rows) < 2:
        raise RuntimeError("Need at least 2 rows for edges")

    total_pairs = (int(num_rows) * (int(num_rows) - 1)) // 2
    if int(max_edges) <= 0 or total_pairs <= int(max_edges):
        return make_all_pairs_edges(int(num_rows))

    rng = np.random.default_rng(int(seed))

    E = int(max_edges)
    ei = np.empty(E, dtype=np.uint32)
    ej = np.empty(E, dtype=np.uint32)

    seen: set[int] = set()
    filled = 0

    while filled < E:
        need = E - filled
        batch = max(1024, 4 * need)

        ii = rng.integers(0, int(num_rows), size=batch, dtype=np.uint32)
        jj = rng.integers(0, int(num_rows), size=batch, dtype=np.uint32)

        for a, b in zip(ii.tolist(), jj.tolist()):
            if a == b:
                continue
            if a > b:
                a, b = b, a

            key = int(a) * int(num_rows) + int(b)
            if key in seen:
                continue
            seen.add(key)

            ei[filled] = np.uint32(a)
            ej[filled] = np.uint32(b)
            filled += 1
            if filled >= E:
                break

    return ei, ej


def print_basic_matrix_stats(mat: MatrixData) -> None:
    X = mat.values
    print("Matrix loaded")
    print(f"  rows (entities) : {X.shape[0]}")
    print(f"  cols            : {X.shape[1]}")
    print(f"  finite frac     : {float(np.isfinite(X).mean()):.6g}")
    print("")


def compute_fdr_curve(
    r_obs: np.ndarray,
    hist: np.ndarray,
    K: int,
    tail_mode: brnperm.TailMode,
    num_points: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if int(num_points) <= 1:
        num_points = 200

    if tail_mode == brnperm.TailMode.TwoSidedAbs:
        lo, hi = 0.0, 1.0
    else:
        lo, hi = -1.0, 1.0

    thresholds = np.linspace(lo, hi, int(num_points), dtype=np.float64)

    N_t, FP_t, TP_t, FDR_t = brnperm.fdr_curve_from_pooled_null_histogram(
        r_obs, hist, int(K), tail_mode, thresholds
    )

    return thresholds, N_t, FP_t, TP_t, FDR_t


def fdr_at_threshold(thresholds: np.ndarray, fdr: np.ndarray, t: float) -> float:
    idx = int(np.searchsorted(thresholds, t, side="right") - 1)
    if idx < 0:
        return float(fdr[0])
    if idx >= len(fdr):
        return float(fdr[-1])
    return float(fdr[idx])


def save_pooled_null_plot(
    out_path: str,
    thresholds: np.ndarray,
    N_t: np.ndarray,
    FP_t: np.ndarray,
    TP_t: np.ndarray,
    FDR_t: np.ndarray,
    tail_mode: brnperm.TailMode,
    corr_mode_label: str,
    dpi: int = 150,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        raise RuntimeError(
            "Plotting requires matplotlib. Install with: python -m pip install matplotlib"
        ) from e

    title = f"Pooled-null calibration ({corr_mode_label})"
    if tail_mode == brnperm.TailMode.TwoSidedAbs:
        xlab = "Threshold t (|r|)"
    else:
        xlab = "Threshold t (r)"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.0, 8.0), sharex=True)

    ax1.plot(thresholds, N_t, label="Observed edges N(t)")
    ax1.plot(thresholds, FP_t, label="Expected false positives FP(t) from pooled null")
    ax1.plot(thresholds, TP_t, label="Estimated true positives TP(t) = max(N - FP, 0)")
    ax1.set_ylabel("Count")
    ax1.grid(True)
    ax1.legend()

    ax2.plot(thresholds, FDR_t, label="FDR(t)")
    ax2.set_xlabel(xlab)
    ax2.set_ylabel("FDR")
    ax2.set_ylim(0.0, 1.0)
    ax2.grid(True)
    ax2.legend()

    fig.suptitle(title)
    fig.tight_layout()

    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)


def _entropy_scores_binned_mle(
    counts: np.ndarray,
    num_bins: int = 10,
) -> np.ndarray:
    """
    Entropy filter scores (binned MLE expression)

    counts: shape (rows, samples), only non-negative values should be inputs
    """
    X = np.asarray(counts, dtype=np.float64)
    X = np.array(X, copy=True)
    X[~np.isfinite(X)] = 0.0

    totals = np.sum(X, axis=0)
    totals = np.asarray(totals, dtype=np.float64)
    totals[~np.isfinite(totals) | (totals <= 0.0)] = 1.0

    m, n = X.shape
    out = np.zeros(m, dtype=np.float64)

    nb = int(num_bins)
    if nb <= 1:
        raise RuntimeError("num_bins for entropy must be >= 2")

    for i in range(m):
        v = X[i, :] / totals
        H = float(np.min(v))
        F = float(np.max(v))

        if not np.isfinite(H) or not np.isfinite(F) or F <= H:
            out[i] = 0.0
            continue

        scaled = (v - H) / (F - H)
        idx = np.floor(scaled * float(nb)).astype(np.int64)
        idx[idx < 0] = 0
        idx[idx >= nb] = nb - 1

        bc = np.bincount(idx, minlength=nb).astype(np.float64)
        u = bc / float(n)

        nz = u > 0.0
        out[i] = float(-np.sum(u[nz] * np.log2(u[nz])))

    return out


def _high_entropy_mask(entropy: np.ndarray, drop_percent: float) -> np.ndarray:
    e = np.asarray(entropy, dtype=np.float64)
    if e.size == 0:
        return np.zeros(0, dtype=bool)

    p = float(drop_percent)
    if p <= 0.0:
        return np.ones(e.shape[0], dtype=bool)
    if p >= 100.0:
        return np.zeros(e.shape[0], dtype=bool)

    cutoff = float(np.percentile(e, p))
    return e >= cutoff


def _hist_counts_match_cpp_bins(values: np.ndarray, num_bins: int) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    nb = int(num_bins)
    if nb <= 0:
        raise RuntimeError("num_bins must be > 0")

    min_val = -1.0
    max_val = 1.0
    width = max_val - min_val
    scale = float(nb) / width

    idx = np.floor((v - min_val) * scale).astype(np.int64, copy=False)
    idx[~np.isfinite(v)] = 0
    idx[idx < 0] = 0
    idx[idx >= nb] = nb - 1

    counts = np.bincount(idx, minlength=nb).astype(np.float64)
    return counts


def _bin_centers_one_sided(num_bins: int) -> np.ndarray:
    nb = int(num_bins)
    min_val = -1.0
    max_val = 1.0
    width = (max_val - min_val) / float(nb)
    return min_val + (np.arange(nb, dtype=np.float64) + 0.5) * width


def _compute_corr_dist_from_bayesian(
    corr_mode: brnperm.CorrelationMode,
    *,
    edges_i: np.ndarray,
    edges_j: np.ndarray,
    K: int,
    seed: int,
    num_bins: int,
    scale_pairs: float,
    Eu: np.ndarray,
    mean_Eu: np.ndarray,
    var_gu: np.ndarray,
    counts: Optional[np.ndarray] = None,
    group_offsets: Optional[np.ndarray] = None,
    group_samples: Optional[np.ndarray] = None,
    totals: Optional[np.ndarray] = None,
    prior_mass: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if corr_mode not in (
        brnperm.CorrelationMode.BayesianFast,
        brnperm.CorrelationMode.BayesianExact,
    ):
        raise RuntimeError(f"non-Bayesian mode: {corr_mode}")

    tail_mode = brnperm.TailMode.OneSidedPositive

    perm_kwargs: Dict[str, object] = {
        "correlation_mode": corr_mode,
        "null_mode": brnperm.NullMode.PooledNull,
        "tail_mode": tail_mode,
        "edges_i": edges_i,
        "edges_j": edges_j,
        "K": int(K),
        "seed": int(seed),
        "num_bins": int(num_bins),
        "Eu": Eu,
        "mean_Eu": mean_Eu,
        "var_gu": var_gu,
    }

    if corr_mode == brnperm.CorrelationMode.BayesianExact:
        if counts is None or group_offsets is None or group_samples is None:
            raise RuntimeError("BayesianExact corr dist requires counts/group_offsets/group_samples")
        perm_kwargs["counts"] = counts
        perm_kwargs["group_offsets"] = group_offsets
        perm_kwargs["group_samples"] = group_samples
        perm_kwargs["totals"] = totals
        perm_kwargs["prior_mass"] = float(prior_mass)

    r_obs, hist_perm = brnperm.permutation_test_candidates(**perm_kwargs)

    obs_counts = _hist_counts_match_cpp_bins(r_obs, int(num_bins))
    perm_counts = (hist_perm.astype(np.float64) / float(K)) if int(K) > 0 else np.zeros(int(num_bins), dtype=np.float64)

    s = float(scale_pairs)
    if s != 1.0:
        obs_counts *= s
        perm_counts *= s

    x = _bin_centers_one_sided(int(num_bins))
    return x, obs_counts, perm_counts


def _edges_for_distribution(
    num_rows: int,
    dist_max_edges: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    total_pairs = (int(num_rows) * (int(num_rows) - 1)) // 2
    if int(dist_max_edges) <= 0 or total_pairs <= int(dist_max_edges):
        ei, ej = make_all_pairs_edges(int(num_rows))
        return ei, ej, 1.0, int(ei.shape[0])

    ei, ej = build_candidate_edges(int(num_rows), int(dist_max_edges), int(seed))
    num_edges = int(ei.shape[0])
    if num_edges <= 0:
        raise RuntimeError("dist_max_edges produced zero edges")
    scale = float(total_pairs) / float(num_edges)
    return ei, ej, scale, num_edges


def save_fold_corr_distribution_plot(
    out_path: str,
    x: np.ndarray,
    curves: List[Tuple[str, np.ndarray, str, str]],
    title: str,
    dpi: int = 150,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        raise RuntimeError(
            "Plotting requires matplotlib. Install with: python -m pip install matplotlib"
        ) from e

    fig, ax = plt.subplots(1, 1, figsize=(7.2, 5.4))

    for label, y, color, linestyle in curves:
        yy = np.array(y, dtype=np.float64, copy=True)
        yy[yy <= 0.0] = np.nan
        ax.plot(x, yy, label=label, color=color, linestyle=linestyle)

    ax.set_title(title)
    ax.set_xlabel("correlation")
    ax.set_ylabel("number of miRNA pairs")
    ax.set_xlim(-1.0, 1.0)
    ax.set_yscale("log")
    ax.set_ylim(1.0e-2, None)
    ax.grid(True)
    ax.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=int(dpi))
    plt.close(fig)


def _configure_openmp(threads: Optional[int], print_info: bool) -> None:
    info = brnperm.openmp_info()
    enabled = bool(info.get("enabled", False))

    if print_info:
        print("OpenMP")
        print(f"  enabled      : {1 if enabled else 0}")
        for k in sorted(info.keys()):
            if k == "enabled":
                continue
            print(f"  {k:12s}: {info[k]}")
        print("")

    if threads is None:
        return

    t_req = int(threads)
    if t_req <= 0:
        raise RuntimeError("--omp-threads must be > 0")

    cpu = os.cpu_count()
    if cpu is not None and t_req > int(cpu):
        print(
            f"WARNING: requested omp threads ({t_req}) exceeds os.cpu_count() ({cpu}). "
            f"Clamping to {cpu}.",
            file=sys.stderr,
        )
        t_req = int(cpu)

    if not enabled:
        print(
            "WARNING: OpenMP is not enabled in brnperm_py; --omp-threads ignored.",
            file=sys.stderr,
        )
        return

    brnperm.set_num_threads(t_req)


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Permutation + pooled-null FDR demo on a matrix (Bayesian-only, pure Python reference) (brnperm_py)."
    )

    p.add_argument("--matrix", required=True, help="Path or URL to matrix (rows=entities). Bayesian modes require integer counts.")
    p.add_argument(
        "--corr-mode",
        choices=["bayesian-fast", "bayesian-exact"],
        default="bayesian-fast",
        help="Correlation mode: bayesian-fast or bayesian-exact (default: bayesian-fast).",
    )
    p.add_argument("--prior-mass", type=float, default=1.0, help="Dirichlet total prior mass for Bayesian modes (default: 1.0). Must be > 0.")
    p.add_argument("--metadata", default=None, help="Sample-to-group mapping file (TSV/CSV). Required unless --already-grouped.")
    p.add_argument("--already-grouped", action="store_true", help="Bayesian: treat each column as its own group (group size 1).")
    p.add_argument("--transpose", action="store_true", help="Transpose the loaded matrix before any processing (swap rows and columns).")
    p.add_argument("--delimiter", default=None, help="Matrix delimiter: ',' or '\\t'. If omitted, auto-detect.")
    p.add_argument("--no-header", action="store_true", help="Matrix has no header row.")
    p.add_argument("--no-header-col-prefix", default="col", help="Prefix for generated column names when --no-header is set (default: col).")
    p.add_argument("--no-header-col-start", type=int, default=0, help="Starting index for generated column names when --no-header is set (default: 0). Use 1 if metadata uses col1.. naming.")
    p.add_argument("--no-row-names", action="store_true", help="Matrix has no row name column (entity IDs).")
    p.add_argument("--metadata-delimiter", default=None, help="Metadata delimiter: ',' or '\\t'. If omitted, auto-detect.")
    p.add_argument("--metadata-no-header", action="store_true", help="Metadata has no header row; assume first two columns are sample and group.")
    p.add_argument("--sample-col", default="sample", help="Metadata column name for sample ID (default: sample).")
    p.add_argument("--group-col", default="group", help="Metadata column name for group ID (default: group).")
    p.add_argument("--min-group-size", type=int, default=1, help="Minimum number of samples per group to keep (default: 1).")
    p.add_argument("--min-groups-nonmissing", type=int, default=2, help="Minimum number of non-missing columns required per entity row after grouping/selection (default: 2).")
    p.add_argument("--missing", choices=["impute-zero", "drop"], default="impute-zero", help="How to handle remaining missing values after filtering (default: impute-zero).")
    p.add_argument("--max-entities", type=int, default=500, help="Keep at most this many entities by variance (0 disables) (default: 500).")
    p.add_argument("--max-edges", type=int, default=200000, help="Maximum candidate edges to test; if all pairs exceed this, sample edges (default: 200000).")
    p.add_argument("--edge-seed", type=int, default=777, help="Seed for candidate edge sampling when --max-edges applies (default: 777).")
    p.add_argument("--tail", choices=["one-sided", "two-sided"], default="one-sided", help="Tail mode for pooled null and FDR curve (default: one-sided).")
    p.add_argument("--K", type=int, default=200, help="Number of permutations for pooled null histogram (default: 200).")
    p.add_argument("--seed", type=int, default=123, help="Permutation RNG seed (default: 123).")
    p.add_argument("--num-bins", type=int, default=2001, help="Histogram bins for pooled null (default: 2001).")
    p.add_argument("--fdr-points", type=int, default=200, help="Number of thresholds to evaluate for FDR curve (default: 200).")
    p.add_argument("--top-edges", type=int, default=25, help="Number of top edges (by observed statistic) to print (default: 25).")
    p.add_argument("--top-edges-pvalues", action="store_true", help="Also compute pair-specific p-values for printed top edges (extra cost).")
    p.add_argument("--K-top", type=int, default=200, help="Permutations for top-edge pair-specific p-values (default: 200).")
    p.add_argument("--seed-top", type=int, default=999, help="Seed for top-edge p-values (when --top-edge-pvalues is set)")
    p.add_argument("--cache-dir", default=os.path.join("scripts", ".cache"), help="Download cache directory (for URL matrix inputs)")
    p.add_argument("--plot-fdr", action="store_true", help="Write a pooled-null plot to a file (requires matplotlib).")
    p.add_argument("--plot-fdr-out", default=None, help="Output path for pooled-null plot (default: pooled_null_fdr.png).")
    p.add_argument("--plot-dpi", type=int, default=150, help="DPI for plot outputs (default: 150).")
    p.add_argument("--timing", action="store_true", help="Print total runtime and a per-stage timing breakdown.")
    p.add_argument("--openmp-info", action="store_true", help="Print OpenMP runtime info (brnperm_py reports disabled).")
    p.add_argument("--omp-threads", type=int, default=None, help="Set the OpenMP thread count (no-op in brnperm_py).")
    p.add_argument("--progress", action="store_true", help="Print stage-based progress to stderr (minimal overhead).")

    p.add_argument(
        "--plot-fold-corr-dists",
        action="store_true",
        help="Write fold correlation distributions (empirical vs permutation) to a file (requires matplotlib). "
        "Requires sample-level matrix + --metadata (cannot be used with --already-grouped).",
    )
    p.add_argument("--plot-fold-corr-dists-out", default=None, help="Output path for fold correlation distribution plot (default: bayesian_fold_corr_dists.png).")
    p.add_argument("--fold-seed", type=int, default=123, help="Seed for splitting samples into Fold 1 and Fold 2 within each group (default: 123).")
    p.add_argument("--entropy-drop-percent", type=float, default=10.0, help="Discard the lowest X percent entropy entities for the 'high entropy' subset (default: 10.0).")
    p.add_argument("--dist-max-edges", type=int, default=0, help="Max edges for correlation distribution plots. 0 means use all pairs; otherwise sample pairs uniformly and scale histograms (default: 0).")

    p.add_argument(
        "--plot-corr-dists",
        action="store_true",
        help="Write correlation distributions (observed vs permutation) from the final correlation statistic to a file (requires matplotlib). Works with --already-grouped.",
    )
    p.add_argument("--plot-corr-dists-out", default=None, help="Output path for correlation distribution plot (default: bayesian_corr_dists.png).")

    return p.parse_args(argv)


def _fold_groups_to_offsets_samples(
    fold_groups: Dict[str, List[int]],
    keys: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    offs: List[int] = [0]
    samples: List[int] = []
    for g in keys:
        idx = fold_groups.get(g)
        if idx is None:
            raise RuntimeError(f"Missing fold group key: {g}")
        if len(idx) == 0:
            raise RuntimeError(f"Fold group has zero samples: {g}")
        samples.extend(int(x) for x in idx)
        offs.append(len(samples))

    group_offsets = np.asarray(offs, dtype=np.uint32)
    group_samples = np.asarray(samples, dtype=np.uint32)
    if int(group_offsets[-1]) != int(group_samples.shape[0]):
        raise RuntimeError("Internal error: fold group_offsets/group_samples mismatch")
    return group_offsets, group_samples


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    timer = RunTimer(enabled=bool(args.timing))

    stages = _progress_stage_list(args)
    progress = ProgressBar(enabled=bool(args.progress), total=len(stages))

    _configure_openmp(args.omp_threads, bool(args.openmp_info))
    _mark(timer, progress, "openmp_config")

    corr_mode_enum = _corr_mode_to_enum(str(args.corr_mode))
    corr_label = _corr_mode_label(corr_mode_enum)
    is_bayes_exact = corr_mode_enum == brnperm.CorrelationMode.BayesianExact

    pm = float(args.prior_mass)
    if not (pm > 0.0):
        raise RuntimeError("--prior-mass must be > 0 for Bayesian modes")

    matrix_path = args.matrix
    if _is_url(matrix_path):
        matrix_path = _download_to_cache(matrix_path, args.cache_dir)
    _mark(timer, progress, "download_or_cache")

    mat0 = load_matrix_table(
        matrix_path,
        delimiter=args.delimiter,
        has_header=not args.no_header,
        has_row_names=not args.no_row_names,
        no_header_col_prefix=str(args.no_header_col_prefix),
        no_header_col_start=int(args.no_header_col_start),
    )
    _mark(timer, progress, "load_matrix_table")

    if bool(args.transpose):
        mat0 = MatrixData(
            row_names=list(mat0.col_names),
            col_names=list(mat0.row_names),
            values=np.asarray(mat0.values.T, dtype=np.float64),
        )
    _mark(timer, progress, "transpose")

    mat = MatrixData(
        row_names=mat0.row_names,
        col_names=mat0.col_names,
        values=apply_transform_or_validate_bayesian(mat0.values),
    )
    _mark(timer, progress, "apply_transform_or_validate")

    fold1_groups: Optional[Dict[str, List[int]]] = None
    fold2_groups: Optional[Dict[str, List[int]]] = None

    group_names: Optional[List[str]] = None
    group_offsets: Optional[np.ndarray] = None
    group_samples: Optional[np.ndarray] = None

    if bool(args.already_grouped):
        if int(args.min_group_size) > 1:
            print(
                "WARNING: --min-group-size > 1 has no effect with --already-grouped in Bayesian modes "
                "(each column is treated as its own group with group size 1).",
                file=sys.stderr,
            )
        num_cols = int(mat.values.shape[1])
        if num_cols < 2:
            raise RuntimeError("Need at least 2 columns for Bayesian correlation with --already-grouped")
        group_names = list(mat.col_names)
        group_offsets = np.arange(num_cols + 1, dtype=np.uint32)
        group_samples = np.arange(num_cols, dtype=np.uint32)
    else:
        if args.metadata is None:
            raise RuntimeError("Provide --metadata or set --already-grouped (Bayesian modes require grouping)")

        sample_to_group = load_sample_to_group_mapping(
            args.metadata,
            delimiter=args.metadata_delimiter,
            has_header=not args.metadata_no_header,
            sample_col=args.sample_col,
            group_col=args.group_col,
        )

        mat, group_names, group_offsets, group_samples = filter_and_order_columns_by_group_for_bayesian(
            mat, sample_to_group, min_group_size=int(args.min_group_size)
        )

        if bool(args.plot_fold_corr_dists):
            fold1_groups_tmp, fold2_groups_tmp = _split_groups_two_folds(
                mat.col_names,
                sample_to_group,
                seed=int(args.fold_seed),
                min_group_size=int(args.min_group_size),
            )
            fold1_groups = fold1_groups_tmp
            fold2_groups = fold2_groups_tmp

            kept_groups = set(group_names) if group_names is not None else set()
            splittable = set(fold1_groups.keys()) & set(fold2_groups.keys())
            skipped = len(kept_groups) - len(splittable)
            if skipped > 0:
                print(
                    f"WARNING: {skipped} groups could not be split into two folds "
                    "(group size < max(2, min_group_size) after filtering). "
                    f"Fold plot will use {len(splittable)} groups.",
                    file=sys.stderr,
                )

    assert group_offsets is not None
    num_groups = int(group_offsets.shape[0]) - 1
    if num_groups < 2:
        raise RuntimeError("Need at least 2 groups for Bayesian correlation")

    _mark(timer, progress, "load_metadata_and_grouping")

    mat = sanitize_nonfinite_to_nan(mat)
    print_basic_matrix_stats(mat)
    _mark(timer, progress, "sanitize_and_print_stats")

    mat = drop_bad_rows(mat, min_cols_nonmissing=args.min_groups_nonmissing)
    mat = impute_or_drop_missing(mat, mode=str(args.missing))
    mat = drop_constant_rows(mat)
    mat = variance_filter_rows(mat, max_entities=args.max_entities)
    _mark(timer, progress, "filter_rows")

    X = mat.values
    m, ncols = X.shape

    print("After filtering")
    print(f"  rows (entities) : {m}")
    print(f"  cols (samples)  : {ncols}")
    print(f"  groups          : {num_groups}")
    gsizes = (group_offsets[1:] - group_offsets[:-1]).astype(np.int64, copy=False)
    if gsizes.size > 0:
        print(f"  group size min  : {int(np.min(gsizes))}")
        print(f"  group size max  : {int(np.max(gsizes))}")
        print(f"  group size mean : {float(np.mean(gsizes)):.6g}")
    print("")

    if m < 2:
        raise RuntimeError("Not enough entities after filtering")

    edges_i, edges_j = build_candidate_edges(int(m), args.max_edges, args.edge_seed)
    num_edges = int(edges_i.shape[0])
    _mark(timer, progress, "build_candidate_edges")

    print(f"Edges tested: {num_edges}")
    print(f"Permutations K: {int(args.K)}")
    print(f"Bayesian prior_mass: {float(args.prior_mass):.6g}")
    print("")

    tail_mode = (
        brnperm.TailMode.OneSidedPositive
        if args.tail == "one-sided"
        else brnperm.TailMode.TwoSidedAbs
    )

    _mark(timer, progress, "prep_corr_inputs")

    counts_u32 = _validate_and_cast_counts_uint32(X)
    _mark(timer, progress, "bayesian_validate_cast_counts")

    totals_u64 = np.sum(counts_u32, axis=0, dtype=np.uint64)
    _mark(timer, progress, "bayesian_compute_totals")

    Eu0, varu0, mean_Eu0, var_g_Eu0, Eg_varu0, var_gu0 = brnperm.bayesian_grouped_preprocess(
        counts_u32,
        group_offsets,
        group_samples,
        totals=totals_u64,
        prior_mass=float(args.prior_mass),
    )
    Eu = Eu0
    mean_Eu = mean_Eu0
    var_gu = var_gu0
    _mark(timer, progress, "bayesian_grouped_preprocess_py")

    perm_kwargs: Dict[str, object] = {
        "correlation_mode": corr_mode_enum,
        "null_mode": brnperm.NullMode.PooledNull,
        "tail_mode": tail_mode,
        "edges_i": edges_i,
        "edges_j": edges_j,
        "K": int(args.K),
        "seed": int(args.seed),
        "num_bins": int(args.num_bins),
        "Eu": Eu,
        "mean_Eu": mean_Eu,
        "var_gu": var_gu,
    }
    if is_bayes_exact:
        perm_kwargs["counts"] = counts_u32
        perm_kwargs["group_offsets"] = group_offsets
        perm_kwargs["group_samples"] = group_samples
        perm_kwargs["totals"] = totals_u64
        perm_kwargs["prior_mass"] = float(args.prior_mass)

    _mark(timer, progress, "prepare_pooled_null_kwargs")
    r_obs, hist = brnperm.permutation_test_candidates(**perm_kwargs)
    _mark(timer, progress, "pooled_null_histogram_py")

    expected = int(args.K) * num_edges
    got = int(np.sum(hist))
    if got != expected:
        print(f"WARNING: pooled histogram count mismatch: got {got}, expected {expected}", file=sys.stderr)

    stat_obs = np.abs(r_obs) if tail_mode == brnperm.TailMode.TwoSidedAbs else r_obs

    print("Observed statistic summary")
    print(f"  stat min/max    : {float(np.min(stat_obs))} / {float(np.max(stat_obs))}")
    print(f"  stat mean/std   : {float(np.mean(stat_obs))} / {float(np.std(stat_obs))}")
    qs = np.quantile(stat_obs, [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0])
    q_str = ", ".join(f"{q:.6g}" for q in qs)
    print(f"  stat quantiles  : {q_str}")
    print("")
    _mark(timer, progress, "pooled_null_postprocess")

    thresholds, N_t, FP_t, TP_t, FDR_t = compute_fdr_curve(
        r_obs=r_obs,
        hist=hist,
        K=int(args.K),
        tail_mode=tail_mode,
        num_points=int(args.fdr_points),
    )
    _mark(timer, progress, "compute_fdr_curve")

    print("Pooled-null FDR curve")
    print("t\tN_t\tFP_t\tTP_t\tFDR_t")
    for t, N, FP, TP, FDR in zip(thresholds, N_t, FP_t, TP_t, FDR_t):
        print(f"{float(t):.6g}\t{int(N)}\t{float(FP):.6g}\t{float(TP):.6g}\t{float(FDR):.6g}")
    print("")
    _mark(timer, progress, "print_fdr_curve")

    if bool(args.plot_fdr):
        out_path = str(args.plot_fdr_out) if args.plot_fdr_out else "pooled_null_fdr.png"
        save_pooled_null_plot(
            out_path=out_path,
            thresholds=thresholds,
            N_t=N_t,
            FP_t=FP_t,
            TP_t=TP_t,
            FDR_t=FDR_t,
            tail_mode=tail_mode,
            corr_mode_label=corr_label,
            dpi=int(args.plot_dpi),
        )
        print(f"Wrote pooled-null plot: {out_path}")
        print("")
        _mark(timer, progress, "plot_fdr")

    if bool(args.plot_corr_dists):
        ent = _entropy_scores_binned_mle(X, num_bins=10)
        he_mask = _high_entropy_mask(ent, float(args.entropy_drop_percent))
        num_he = int(np.sum(he_mask))
        _mark(timer, progress, "corr_dists_entropy")

        ei_all, ej_all, scale_all, num_edges_all = _edges_for_distribution(
            num_rows=int(m),
            dist_max_edges=int(args.dist_max_edges),
            seed=int(args.edge_seed),
        )
        _mark(timer, progress, "corr_dists_edges_all")

        x_dist, obs_all, perm_all = _compute_corr_dist_from_bayesian(
            corr_mode_enum,
            edges_i=ei_all,
            edges_j=ej_all,
            K=int(args.K),
            seed=int(args.seed),
            num_bins=int(args.num_bins),
            scale_pairs=scale_all,
            Eu=Eu,
            mean_Eu=mean_Eu,
            var_gu=var_gu,
            counts=counts_u32,
            group_offsets=group_offsets,
            group_samples=group_samples,
            totals=totals_u64,
            prior_mass=float(args.prior_mass),
        )
        _mark(timer, progress, "corr_dists_compute_all")

        curves_b: List[Tuple[str, np.ndarray, str, str]] = []
        curves_b.append(("All groups", obs_all, "blue", "-"))
        curves_b.append(("All groups perm", perm_all, "red", "-"))

        if num_he >= 2:
            idx_he = np.nonzero(he_mask)[0].astype(np.uint32, copy=False)

            ei_sub, ej_sub, scale_he, _ = _edges_for_distribution(
                num_rows=int(num_he),
                dist_max_edges=int(args.dist_max_edges),
                seed=int(args.edge_seed) + 1,
            )

            ei_he = idx_he[ei_sub]
            ej_he = idx_he[ej_sub]
            _mark(timer, progress, "corr_dists_edges_high_entropy")

            _, obs_he, perm_he = _compute_corr_dist_from_bayesian(
                corr_mode_enum,
                edges_i=ei_he,
                edges_j=ej_he,
                K=int(args.K),
                seed=int(args.seed),
                num_bins=int(args.num_bins),
                scale_pairs=scale_he,
                Eu=Eu,
                mean_Eu=mean_Eu,
                var_gu=var_gu,
                counts=counts_u32,
                group_offsets=group_offsets,
                group_samples=group_samples,
                totals=totals_u64,
                prior_mass=float(args.prior_mass),
            )
            _mark(timer, progress, "corr_dists_compute_high_entropy")

            curves_b.append(("High entropy", obs_he, "green", "--"))
            curves_b.append(("High entropy perm", perm_he, "orange", "--"))
        else:
            _mark(timer, progress, "corr_dists_edges_high_entropy")
            _mark(timer, progress, "corr_dists_compute_high_entropy")

        out_path = str(args.plot_corr_dists_out) if args.plot_corr_dists_out else "bayesian_corr_dists.png"
        save_fold_corr_distribution_plot(
            out_path=out_path,
            x=x_dist,
            curves=curves_b,
            title=f"{corr_label} correlation distributions (all groups)",
            dpi=int(args.plot_dpi),
        )
        print(f"Wrote correlation distribution plot: {out_path}")
        print("")
        _mark(timer, progress, "corr_dists_plot")

    if bool(args.plot_fold_corr_dists):
        if args.already_grouped:
            raise RuntimeError("--plot-fold-corr-dists requires sample-level data and --metadata (cannot be used with --already-grouped)")
        if fold1_groups is None or fold2_groups is None:
            raise RuntimeError("Fold groups were not computed. Provide --metadata and ensure groups have at least 2 samples.")

        keys = sorted(set(fold1_groups.keys()) & set(fold2_groups.keys()))
        if len(keys) < 2:
            raise RuntimeError("Need at least 2 groups that can be split into folds for Bayesian fold plot.")

        fold1_offsets, fold1_samples = _fold_groups_to_offsets_samples(fold1_groups, keys)
        fold2_offsets, fold2_samples = _fold_groups_to_offsets_samples(fold2_groups, keys)
        _mark(timer, progress, "fold_build_offsets_samples")

        Eu1, _, mean1, _, _, var1 = brnperm.bayesian_grouped_preprocess(
            counts_u32,
            fold1_offsets,
            fold1_samples,
            totals=totals_u64,
            prior_mass=float(args.prior_mass),
        )
        _mark(timer, progress, "fold1_bayesian_preprocess_py")
        Eu2, _, mean2, _, _, var2 = brnperm.bayesian_grouped_preprocess(
            counts_u32,
            fold2_offsets,
            fold2_samples,
            totals=totals_u64,
            prior_mass=float(args.prior_mass),
        )
        _mark(timer, progress, "fold2_bayesian_preprocess_py")

        ent = _entropy_scores_binned_mle(X, num_bins=10)
        he_mask = _high_entropy_mask(ent, float(args.entropy_drop_percent))
        num_he = int(np.sum(he_mask))
        _mark(timer, progress, "fold_entropy")

        ei_all, ej_all, scale_all, _ = _edges_for_distribution(
            num_rows=int(m),
            dist_max_edges=int(args.dist_max_edges),
            seed=int(args.edge_seed),
        )
        _mark(timer, progress, "fold_edges_all")

        x, obs1_all, perm1_all = _compute_corr_dist_from_bayesian(
            corr_mode_enum,
            edges_i=ei_all,
            edges_j=ej_all,
            K=int(args.K),
            seed=int(args.seed),
            num_bins=int(args.num_bins),
            scale_pairs=scale_all,
            Eu=Eu1,
            mean_Eu=mean1,
            var_gu=var1,
            counts=counts_u32 if is_bayes_exact else None,
            group_offsets=fold1_offsets if is_bayes_exact else None,
            group_samples=fold1_samples if is_bayes_exact else None,
            totals=totals_u64,
            prior_mass=float(args.prior_mass),
        )
        _mark(timer, progress, "fold1_corr_dist_all")
        _, obs2_all, perm2_all = _compute_corr_dist_from_bayesian(
            corr_mode_enum,
            edges_i=ei_all,
            edges_j=ej_all,
            K=int(args.K),
            seed=int(args.seed),
            num_bins=int(args.num_bins),
            scale_pairs=scale_all,
            Eu=Eu2,
            mean_Eu=mean2,
            var_gu=var2,
            counts=counts_u32 if is_bayes_exact else None,
            group_offsets=fold2_offsets if is_bayes_exact else None,
            group_samples=fold2_samples if is_bayes_exact else None,
            totals=totals_u64,
            prior_mass=float(args.prior_mass),
        )
        _mark(timer, progress, "fold2_corr_dist_all")

        curves2b: List[Tuple[str, np.ndarray, str, str]] = []
        curves2b.append(("Fold 1", obs1_all, "blue", "-"))
        curves2b.append(("Fold 2", obs2_all, "navy", "-"))
        curves2b.append(("Fold 1 perm", perm1_all, "red", "-"))
        curves2b.append(("Fold 2 perm", perm2_all, "darkred", "-"))

        if num_he >= 2:
            idx_he = np.nonzero(he_mask)[0].astype(np.uint32, copy=False)

            ei_sub, ej_sub, scale_he, _ = _edges_for_distribution(
                num_rows=int(num_he),
                dist_max_edges=int(args.dist_max_edges),
                seed=int(args.edge_seed) + 1,
            )

            ei_he = idx_he[ei_sub]
            ej_he = idx_he[ej_sub]
            _mark(timer, progress, "fold_edges_high_entropy")

            _, obs1_he, perm1_he = _compute_corr_dist_from_bayesian(
                corr_mode_enum,
                edges_i=ei_he,
                edges_j=ej_he,
                K=int(args.K),
                seed=int(args.seed),
                num_bins=int(args.num_bins),
                scale_pairs=scale_he,
                Eu=Eu1,
                mean_Eu=mean1,
                var_gu=var1,
                counts=counts_u32 if is_bayes_exact else None,
                group_offsets=fold1_offsets if is_bayes_exact else None,
                group_samples=fold1_samples if is_bayes_exact else None,
                totals=totals_u64,
                prior_mass=float(args.prior_mass),
            )
            _mark(timer, progress, "fold1_corr_dist_high_entropy")
            _, obs2_he, perm2_he = _compute_corr_dist_from_bayesian(
                corr_mode_enum,
                edges_i=ei_he,
                edges_j=ej_he,
                K=int(args.K),
                seed=int(args.seed),
                num_bins=int(args.num_bins),
                scale_pairs=scale_he,
                Eu=Eu2,
                mean_Eu=mean2,
                var_gu=var2,
                counts=counts_u32 if is_bayes_exact else None,
                group_offsets=fold2_offsets if is_bayes_exact else None,
                group_samples=fold2_samples if is_bayes_exact else None,
                totals=totals_u64,
                prior_mass=float(args.prior_mass),
            )
            _mark(timer, progress, "fold2_corr_dist_high_entropy")

            curves2b.append(("Fold 1 high entr", obs1_he, "blue", "--"))
            curves2b.append(("Fold 2 high entr", obs2_he, "navy", "--"))
            curves2b.append(("Fold 1 high entr perm", perm1_he, "red", "--"))
            curves2b.append(("Fold 2 high entr perm", perm2_he, "darkred", "--"))
        else:
            _mark(timer, progress, "fold_edges_high_entropy")
            _mark(timer, progress, "fold1_corr_dist_high_entropy")
            _mark(timer, progress, "fold2_corr_dist_high_entropy")

        out_path = str(args.plot_fold_corr_dists_out) if args.plot_fold_corr_dists_out else "bayesian_fold_corr_dists.png"
        save_fold_corr_distribution_plot(
            out_path=out_path,
            x=x,
            curves=curves2b,
            title=f"{corr_label}",
            dpi=int(args.plot_dpi),
        )
        print(f"Wrote fold correlation distribution plot: {out_path}")
        print("")
        _mark(timer, progress, "fold_plot")

    top_k = int(args.top_edges)
    if top_k < 1:
        _mark(timer, progress, "top_edges_select")
        if bool(args.top_edges_pvalues):
            _mark(timer, progress, "prepare_top_edge_pvalues_kwargs")
            _mark(timer, progress, "top_edge_pvalues_py")
        _mark(timer, progress, "top_edges_print")
        timer.report()
        _mark(timer, progress, "timing_report")
        progress.done()
        return 0

    order = np.argsort(-stat_obs)
    top_idx = order[: min(top_k, len(order))]

    print("Top edges")
    if tail_mode == brnperm.TailMode.TwoSidedAbs:
        print("rank\tentity_i\tentity_j\tr_obs\t|r_obs|\tFDR(|r|>=t)")
    else:
        print("rank\tentity_i\tentity_j\tr_obs\tFDR(r>=t)")

    top_edges_i = edges_i[top_idx]
    top_edges_j = edges_j[top_idx]

    pvals_top: Optional[np.ndarray] = None
    exceed_top: Optional[np.ndarray] = None

    _mark(timer, progress, "top_edges_select")

    if bool(args.top_edges_pvalues):
        perm_top_kwargs: Dict[str, object] = {
            "correlation_mode": corr_mode_enum,
            "null_mode": brnperm.NullMode.PairwisePvalues,
            "tail_mode": tail_mode,
            "edges_i": top_edges_i,
            "edges_j": top_edges_j,
            "K": int(args.K_top),
            "seed": int(args.seed_top),
            "Eu": Eu,
            "mean_Eu": mean_Eu,
            "var_gu": var_gu,
        }
        if is_bayes_exact:
            perm_top_kwargs["counts"] = counts_u32
            perm_top_kwargs["group_offsets"] = group_offsets
            perm_top_kwargs["group_samples"] = group_samples
            perm_top_kwargs["totals"] = totals_u64
            perm_top_kwargs["prior_mass"] = float(args.prior_mass)

        _mark(timer, progress, "prepare_top_edge_pvalues_kwargs")
        _, exceed_top_arr, pvals_top_arr = brnperm.permutation_test_candidates(**perm_top_kwargs)
        _mark(timer, progress, "top_edge_pvalues_py")
        exceed_top = np.asarray(exceed_top_arr, dtype=np.uint32)
        pvals_top = np.asarray(pvals_top_arr, dtype=np.float64)

    for rank, e in enumerate(top_idx.tolist(), start=1):
        i = int(edges_i[int(e)])
        j = int(edges_j[int(e)])
        name_i = mat.row_names[i]
        name_j = mat.row_names[j]
        r = float(r_obs[int(e)])
        stat = float(abs(r) if tail_mode == brnperm.TailMode.TwoSidedAbs else r)
        fdr_here = fdr_at_threshold(thresholds, FDR_t, stat)

        if tail_mode == brnperm.TailMode.TwoSidedAbs:
            line = f"{rank}\t{name_i}\t{name_j}\t{r:.6g}\t{stat:.6g}\t{fdr_here:.6g}"
        else:
            line = f"{rank}\t{name_i}\t{name_j}\t{r:.6g}\t{fdr_here:.6g}"

        if pvals_top is not None and exceed_top is not None:
            p = float(pvals_top[rank - 1])
            ex = int(exceed_top[rank - 1])
            line += f"\tp={p:.6g}\texceed={ex}"

        print(line)

    _mark(timer, progress, "top_edges_print")
    timer.report()
    _mark(timer, progress, "timing_report")
    progress.done()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(2)