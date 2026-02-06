#!/usr/bin/env python3
"""
End-to-end Pearson permutation + pooled-null FDR demo on a public matrix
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

import brnperm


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
) -> MatrixData:
    """
    Load a matrix table from TSV/CSV 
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
                if has_row_names:
                    col_names = [c.strip() for c in header[1:]]
                else:
                    col_names = [c.strip() for c in header]
                continue

            if header is None:
                # infer generic column names from the first data row if no header
                if has_row_names:
                    ncols_in = len(raw) - 1
                else:
                    ncols_in = len(raw)
                if ncols_in <= 0:
                    raise RuntimeError("Could not infer column count from first row")
                col_names = [f"col{j}" for j in range(ncols_in)]
                header = col_names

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

            # convert tokens directly to float64
            # this will fail if vals contains NA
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
                # assume first two columns if no header
                header = ["sample", "group"]
                sample_idx = 0
                group_idx = 1

            if sample_idx >= len(raw) or group_idx >= len(raw):
                continue

            s = raw[sample_idx].strip()
            g = raw[group_idx].strip()
            if s == "" or g == "":
                continue
            sample_to_group[s] = g

    if not sample_to_group:
        raise RuntimeError(f"No sample->group mappings found: {path}")

    return sample_to_group


def aggregate_group_means(
    mat: MatrixData, sample_to_group: Dict[str, str], min_group_size: int
) -> MatrixData:
    # map each column name to a group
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

    # filter groups by size and keep ordering the same by sorting group name
    items: List[Tuple[str, List[int]]] = []
    for g, idx in groups.items():
        if len(idx) >= min_group_size:
            items.append((g, idx))

    if not items:
        raise RuntimeError("All groups were filtered out by min_group_size")

    items.sort(key=lambda t: t[0])
    kept_group_names = [g for g, _ in items]
    group_indices = [idx for _, idx in items]

    out = np.zeros((mat.values.shape[0], len(group_indices)), dtype=np.float64)

    # mean across sample columns within each group (ignore NaN)
    for k, idx in enumerate(group_indices):
        vals = mat.values[:, idx]
        with np.errstate(invalid="ignore"):
            out[:, k] = np.nanmean(vals, axis=1)

    return MatrixData(row_names=mat.row_names, col_names=kept_group_names, values=out)


def apply_transform(X: np.ndarray, transform: str) -> np.ndarray:
    if transform == "none":
        return X
    if transform == "log1p":
        # log(1+x) for x >= 0, for negative values warn and set to NaN
        Y = X.copy()
        bad = np.where(np.isfinite(Y) & (Y < 0.0))
        if bad[0].size > 0:
            print(
                "WARNING: negative values encountered in log1p transform; setting to NaN",
                file=sys.stderr,
            )
            Y[bad] = np.nan
        with np.errstate(invalid="ignore"):
            Y = np.log1p(Y)
        return Y
    raise RuntimeError(f"Unknown transform: {transform}")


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
    keep = good_counts >= min_cols_nonmissing

    if not np.any(keep):
        raise RuntimeError("All rows removed due to missingness filter")

    X2 = X[keep, :]
    row2 = [rn for rn, k in zip(mat.row_names, keep.tolist()) if k]
    return MatrixData(row_names=row2, col_names=mat.col_names, values=X2)


def impute_or_drop_missing(mat: MatrixData, mode: str) -> MatrixData:
    # ensure all remaining missingness is handled before variance, normalization,
    # and any C++ code that assumes finite inputs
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

    if mode == "impute-rowmean":
        with np.errstate(invalid="ignore"):
            row_means = np.nanmean(X, axis=1)

        # drop_bad_rows should have already removed these rows
        # but keep this safe.
        bad = ~np.isfinite(row_means)
        if np.any(bad):
            row_means[bad] = 0.0

        nan_pos = np.where(np.isnan(X))
        if nan_pos[0].size > 0:
            X[nan_pos] = row_means[nan_pos[0]]

        return MatrixData(row_names=mat.row_names, col_names=mat.col_names, values=X)

    raise RuntimeError(f"Unknown missing mode: {mode}")


def drop_constant_rows(mat: MatrixData, eps: float = 0.0) -> MatrixData:
    X = mat.values
    v = np.var(X, axis=1)
    keep = np.isfinite(v) & (v > eps)

    if not np.any(keep):
        raise RuntimeError("All rows removed as constant/zero-variance")

    X2 = X[keep, :]
    row2 = [rn for rn, k in zip(mat.row_names, keep.tolist()) if k]
    return MatrixData(row_names=row2, col_names=mat.col_names, values=X2)


def variance_filter_rows(mat: MatrixData, max_entities: int) -> MatrixData:
    if max_entities <= 0:
        return mat

    X = mat.values
    if X.shape[0] <= max_entities:
        return mat

    v = np.var(X, axis=1)
    order = np.argsort(-v)
    keep_idx = order[:max_entities]

    X2 = X[keep_idx, :]
    row2 = [mat.row_names[i] for i in keep_idx.tolist()]
    return MatrixData(row_names=row2, col_names=mat.col_names, values=X2)


def make_all_pairs_edges(num_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """
    build all pairs (i < j) as uint32 arrays
    fill slices using vectorized NumPy assignments (C-speed), with only an outer loop over i
    """
    if num_rows < 2:
        raise RuntimeError("Need at least 2 rows for edges")

    E = (num_rows * (num_rows - 1)) // 2
    ei = np.empty(E, dtype=np.uint32)
    ej = np.empty(E, dtype=np.uint32)

    j_all = np.arange(num_rows, dtype=np.uint32)

    k = 0
    for i in range(num_rows - 1):
        count = num_rows - i - 1
        end = k + count
        ei[k:end] = np.uint32(i)
        ej[k:end] = j_all[i + 1 :]
        k = end

    if k != E:
        raise RuntimeError("Internal error building all-pairs edges")

    return ei, ej


def build_candidate_edges(num_rows: int, max_edges: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if num_rows < 2:
        raise RuntimeError("Need at least 2 rows for edges")

    total_pairs = (num_rows * (num_rows - 1)) // 2
    if max_edges <= 0 or total_pairs <= max_edges:
        return make_all_pairs_edges(num_rows)

    rng = np.random.default_rng(int(seed))

    E = int(max_edges)
    ei = np.empty(E, dtype=np.uint32)
    ej = np.empty(E, dtype=np.uint32)

    seen: set[int] = set()
    filled = 0

    while filled < E:
        need = E - filled
        batch = max(1024, 4 * need)

        ii = rng.integers(0, num_rows, size=batch, dtype=np.uint32)
        jj = rng.integers(0, num_rows, size=batch, dtype=np.uint32)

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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # set of thresholds based on the statistic domain
    if num_points <= 1:
        num_points = 200

    if tail_mode == brnperm.TailMode.TwoSidedAbs:
        lo, hi = 0.0, 1.0
    else:
        lo, hi = -1.0, 1.0

    thresholds = np.linspace(lo, hi, num_points, dtype=np.float64)

    N_t, FP_t, TP_t, FDR_t = brnperm.fdr_curve_from_pooled_null_histogram(
        r_obs, hist, int(K), tail_mode, thresholds
    )

    return thresholds, N_t, FP_t, TP_t, FDR_t


def fdr_at_threshold(thresholds: np.ndarray, fdr: np.ndarray, t: float) -> float:
    # thresholds sorted increasing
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

    title = "Pooled-null calibration"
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


def parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pearson pooled-null permutation demo on a public matrix (brnperm)."
    )

    p.add_argument(
        "--matrix",
        required=True,
        help="Path or URL to expression matrix (rows=entities, cols=samples or groups).",
    )

    p.add_argument(
        "--metadata",
        default=None,
        help="Sample-to-group mapping file (TSV/CSV). Required unless --already-grouped.",
    )

    p.add_argument(
        "--already-grouped",
        action="store_true",
        help="Matrix columns are already groups (skip group means).",
    )

    p.add_argument(
        "--delimiter",
        default=None,
        help="Matrix delimiter: ',' or '\\t'. If omitted, auto-detect.",
    )

    p.add_argument(
        "--no-header",
        action="store_true",
        help="Matrix has no header row.",
    )

    p.add_argument(
        "--no-row-names",
        action="store_true",
        help="Matrix has no row name column (entity IDs).",
    )

    p.add_argument(
        "--metadata-delimiter",
        default=None,
        help="Metadata delimiter: ',' or '\\t'. If omitted, auto-detect.",
    )

    p.add_argument(
        "--metadata-no-header",
        action="store_true",
        help="Metadata has no header row; assume first two columns are sample and group.",
    )

    p.add_argument(
        "--sample-col",
        default="sample",
        help="Metadata column name for sample ID (default: sample).",
    )

    p.add_argument(
        "--group-col",
        default="group",
        help="Metadata column name for group ID (default: group).",
    )

    p.add_argument(
        "--min-group-size",
        type=int,
        default=1,
        help="Minimum number of samples per group to keep (default: 1).",
    )

    p.add_argument(
        "--min-groups-nonmissing",
        type=int,
        default=2,
        help="Minimum number of non-missing group values required per entity row (default: 2).",
    )

    p.add_argument(
        "--missing",
        choices=["impute-rowmean", "impute-zero", "drop"],
        default="impute-rowmean",
        help="How to handle remaining missing values after filtering (default: impute-rowmean).",
    )

    p.add_argument(
        "--transform",
        choices=["none", "log1p"],
        default="none",
        help="Optional transform applied before group means (default: none).",
    )

    p.add_argument(
        "--max-entities",
        type=int,
        default=500,
        help="Keep at most this many entities by variance (0 disables) (default: 500).",
    )

    p.add_argument(
        "--max-edges",
        type=int,
        default=200000,
        help="Maximum candidate edges to test; if all pairs exceed this, sample edges (default: 200000).",
    )

    p.add_argument(
        "--edge-seed",
        type=int,
        default=777,
        help="Seed for candidate edge sampling when --max-edges applies (default: 777).",
    )

    p.add_argument(
        "--tail",
        choices=["one-sided", "two-sided"],
        default="one-sided",
        help="Tail mode for pooled null and FDR curve (default: one-sided).",
    )

    p.add_argument(
        "--K",
        type=int,
        default=200,
        help="Number of permutations for pooled null histogram (default: 200).",
    )

    p.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Permutation RNG seed (default: 123).",
    )

    p.add_argument(
        "--num-bins",
        type=int,
        default=2001,
        help="Histogram bins for pooled null (default: 2001).",
    )

    p.add_argument(
        "--fdr-points",
        type=int,
        default=200,
        help="Number of thresholds to evaluate for FDR curve (default: 200).",
    )

    p.add_argument(
        "--top-edges",
        type=int,
        default=25,
        help="Number of top edges (by observed statistic) to print (default: 25).",
    )

    p.add_argument(
        "--top-edge-pvalues",
        action="store_true",
        help="Also compute pair-specific p-values for printed top edges (extra cost).",
    )

    p.add_argument(
        "--K-top",
        type=int,
        default=200,
        help="Permutations for top-edge pair-specific p-values (default: 200).",
    )

    p.add_argument(
        "--seed-top",
        type=int,
        default=999,
        help="Seed for top-edge p-values (when --top-edge-pvalues is set)",
    )

    p.add_argument(
        "--cache-dir",
        default=os.path.join("scripts", ".cache"),
        help="Download cache directory (for URL matrix inputs)",
    )

    p.add_argument(
        "--plot-fdr",
        action="store_true",
        help="Write a pooled-null plot to a file (requires matplotlib).",
    )

    p.add_argument(
        "--plot-fdr-out",
        default=None,
        help="Output path for pooled-null plot (default: pooled_null_fdr.png).",
    )

    p.add_argument(
        "--plot-dpi",
        type=int,
        default=150,
        help="DPI for plot outputs (default: 150).",
    )

    p.add_argument(
        "--timing",
        action="store_true",
        help="Print total runtime and a per-stage timing breakdown.",
    )

    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    timer = RunTimer(enabled=bool(args.timing))

    # print threading/OpenMP info at the start of every run
    brnperm.openmp_info(verbose=True)
    print("")

    matrix_path = args.matrix
    if _is_url(matrix_path):
        matrix_path = _download_to_cache(matrix_path, args.cache_dir)
    timer.mark("download_or_cache")

    mat = load_matrix_table(
        matrix_path,
        delimiter=args.delimiter,
        has_header=not args.no_header,
        has_row_names=not args.no_row_names,
    )
    timer.mark("load_matrix_table")

    mat = MatrixData(
        row_names=mat.row_names,
        col_names=mat.col_names,
        values=apply_transform(mat.values, args.transform),
    )
    timer.mark("apply_transform")

    if not args.already_grouped:
        if args.metadata is None:
            raise RuntimeError("Provide --metadata or set --already-grouped")
        sample_to_group = load_sample_to_group_mapping(
            args.metadata,
            delimiter=args.metadata_delimiter,
            has_header=not args.metadata_no_header,
            sample_col=args.sample_col,
            group_col=args.group_col,
        )
        timer.mark("load_metadata_mapping")

        mat = aggregate_group_means(mat, sample_to_group, min_group_size=args.min_group_size)
        timer.mark("aggregate_group_means")

    if mat.values.shape[1] < 2:
        raise RuntimeError("Need at least 2 group columns")

    mat = sanitize_nonfinite_to_nan(mat)
    print_basic_matrix_stats(mat)
    timer.mark("sanitize_and_print_stats")

    mat = drop_bad_rows(mat, min_cols_nonmissing=args.min_groups_nonmissing)
    mat = impute_or_drop_missing(mat, mode=str(args.missing))
    mat = drop_constant_rows(mat)
    mat = variance_filter_rows(mat, max_entities=args.max_entities)
    timer.mark("filter_rows")

    X = mat.values.astype(np.float64, copy=False)
    m, n = X.shape

    print("After filtering")
    print(f"  rows (entities) : {m}")
    print(f"  cols (groups)   : {n}")
    print("")

    if m < 2:
        raise RuntimeError("Not enough entities after filtering")

    edges_i, edges_j = build_candidate_edges(m, args.max_edges, args.edge_seed)
    num_edges = int(edges_i.shape[0])
    timer.mark("build_candidate_edges")

    print(f"Edges tested: {num_edges}")
    print(f"Permutations K (pooled null): {int(args.K)}")
    if bool(args.top_edge_pvalues):
        print(f"Top-edge p-values: enabled (K_top={int(args.K_top)} seed_top={int(args.seed_top)})")
    else:
        print("Top-edge p-values: disabled")
    print("")

    Z = brnperm.center_and_normalize_rows(X)
    timer.mark("center_and_normalize_rows")

    tail_mode = (
        brnperm.TailMode.OneSidedPositive
        if args.tail == "one-sided"
        else brnperm.TailMode.TwoSidedAbs
    )

    r_obs, hist = brnperm.pooled_null_histogram_pearson_candidates(
        Z,
        edges_i,
        edges_j,
        int(args.K),
        int(args.seed),
        tail_mode,
        num_bins=int(args.num_bins),
    )
    timer.mark("pooled_null_histogram_pearson_candidates")

    # sanity check for histogram
    expected = int(args.K) * num_edges
    got = int(hist.sum())
    if got != expected:
        print(
            f"WARNING: pooled histogram count mismatch: got {got}, expected {expected}",
            file=sys.stderr,
        )

    # observed correlation distribution summary
    stat_obs = np.abs(r_obs) if tail_mode == brnperm.TailMode.TwoSidedAbs else r_obs

    print("Observed correlation summary")
    print(f"  stat min/max    : {float(np.min(stat_obs))} / {float(np.max(stat_obs))}")
    print(f"  stat mean/std   : {float(np.mean(stat_obs))} / {float(np.std(stat_obs))}")

    qs = np.quantile(stat_obs, [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0])
    q_str = ", ".join(f"{q:.6g}" for q in qs)
    print(f"  stat quantiles  : {q_str}")
    print("")

    thresholds, N_t, FP_t, TP_t, FDR_t = compute_fdr_curve(
        r_obs=r_obs,
        hist=hist,
        K=int(args.K),
        tail_mode=tail_mode,
        num_points=int(args.fdr_points),
    )
    timer.mark("compute_fdr_curve")

    # mandatory output - pooled-null FDR curve
    print("Pooled-null FDR curve")
    print("t\tN_t\tFP_t\tTP_t\tFDR_t")
    for t, N, FP, TP, FDR in zip(thresholds, N_t, FP_t, TP_t, FDR_t):
        print(
            f"{float(t):.6g}\t{int(N)}\t{float(FP):.6g}\t{float(TP):.6g}\t{float(FDR):.6g}"
        )
    print("")
    timer.mark("print_fdr_curve")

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
            dpi=int(args.plot_dpi),
        )
        print(f"Wrote pooled-null plot: {out_path}")
        print("")
        timer.mark("plot_fdr")

    # top edges by observed statistic
    top_k = int(args.top_edges)
    if top_k < 1:
        timer.report()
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

    # compute pair-specific p-values for the printed edges (optional)
    pvals_top: Optional[np.ndarray] = None
    exceed_top: Optional[np.ndarray] = None
    if bool(args.top_edge_pvalues):
        _, exceed_top, pvals_top = brnperm.permutation_test_pearson_candidates(
            Z,
            top_edges_i,
            top_edges_j,
            int(args.K_top),
            int(args.seed_top),
            tail_mode,
        )
        timer.mark("top_edge_pairwise_pvalues")

    for rank, e in enumerate(top_idx.tolist(), start=1):
        i = int(edges_i[e])
        j = int(edges_j[e])
        name_i = mat.row_names[i]
        name_j = mat.row_names[j]
        r = float(r_obs[e])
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

    timer.mark("print_top_edges")
    timer.report()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main(sys.argv[1:]))
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(2)
