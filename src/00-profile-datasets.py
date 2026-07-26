#!/usr/bin/env python3
"""
00-profile-datasets.py
======================
Inspect and profile baseline datasets:
  - data/derived/causal_substrate_analytical_dataset.parquet  (primary target)
  - data/speed_restrictions/sr_2024.csv
  - data/travel_times/mbta_slow_zones_2024.csv
  - data/travel_times/heavy_rail_tt_2024.csv.gz  (if non-empty)
  - data/travel_times/travel_times_2024.csv.gz   (if non-empty)

Prints column definitions, dtypes, memory usage, null counts, and
class balances for potential target variables.  Read-only — no files
are written or modified.
"""

import sys
import os
import gzip
import pathlib
import textwrap

import pandas as pd
import numpy as np

# ── Path resolution ────────────────────────────────────────────────────────────
ROOT = pathlib.Path(__file__).resolve().parent.parent   # project root
DERIVED = ROOT / "data" / "derived"
SPEED_DIR = ROOT / "data" / "speed_restrictions"
TT_DIR = ROOT / "data" / "travel_times"

SEP = "=" * 72

def separator(title: str) -> None:
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)

# ── Generic profiler ───────────────────────────────────────────────────────────
def profile_dataframe(df: pd.DataFrame, label: str) -> None:
    separator(f"PROFILE: {label}")

    # ── Shape ─────────────────────────────────────────────────────────────────
    print(f"\nShape : {df.shape[0]:,} rows × {df.shape[1]} columns")

    # ── Memory ────────────────────────────────────────────────────────────────
    mem_bytes = df.memory_usage(deep=True).sum()
    mem_mb = mem_bytes / (1024 ** 2)
    print(f"Memory: {mem_mb:.3f} MB  ({mem_bytes:,} bytes)")

    # ── Column definitions (dtype + null count + null %) ──────────────────────
    print(f"\n{'Column':<40} {'Dtype':<20} {'Nulls':>8} {'Null%':>7}")
    print("-" * 79)
    null_counts = df.isnull().sum()
    for col in df.columns:
        n_null = null_counts[col]
        pct = (n_null / len(df) * 100) if len(df) > 0 else 0.0
        print(f"{col:<40} {str(df[col].dtype):<20} {n_null:>8,} {pct:>7.2f}%")

    total_nulls = null_counts.sum()
    total_cells = df.shape[0] * df.shape[1]
    print(f"\nTotal missing cells : {total_nulls:,} / {total_cells:,} "
          f"({total_nulls / total_cells * 100:.2f}%)")

    # ── Descriptive stats for numeric columns ──────────────────────────────────
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        print(f"\nNumeric summary ({len(num_cols)} columns):")
        pd.set_option("display.float_format", "{:.4f}".format)
        pd.set_option("display.max_columns", 20)
        pd.set_option("display.width", 120)
        print(df[num_cols].describe().T.to_string())

    # ── Class-balance analysis for likely target / binary columns ─────────────
    candidate_targets = [
        c for c in df.columns
        if any(kw in c.lower() for kw in [
            "track_restriction", "treated", "target", "label",
            "restricted", "slow_zone", "flag", "binary", "has_"
        ])
    ]

    # Also auto-detect low-cardinality boolean / int columns
    for col in df.columns:
        if col in candidate_targets:
            continue
        n_unique = df[col].nunique(dropna=True)
        if n_unique <= 5 and df[col].dtype in [bool, np.bool_, "boolean",
                                                np.int8, np.int16, np.int32,
                                                np.int64, np.uint8, "Int8",
                                                "Int16", "Int32", "Int64"]:
            candidate_targets.append(col)

    if candidate_targets:
        print(f"\n{'─'*72}")
        print("CLASS BALANCE for candidate target / binary columns:")
        print(f"{'─'*72}")
        for col in candidate_targets:
            vc = df[col].value_counts(dropna=False)
            print(f"\n  [{col}]  (dtype={df[col].dtype}, "
                  f"nunique={df[col].nunique(dropna=True)})")
            for val, cnt in vc.items():
                pct = cnt / len(df) * 100
                bar = "█" * int(pct / 2)
                print(f"    {str(val):<20} {cnt:>8,}  {pct:>6.2f}%  {bar}")
    else:
        print("\nNo obvious binary/target columns detected for class balance.")

    # ── Object/string column cardinality ──────────────────────────────────────
    obj_cols = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    if obj_cols:
        print(f"\n{'─'*72}")
        print("CARDINALITY for categorical / string columns:")
        print(f"{'─'*72}")
        print(f"  {'Column':<35} {'Unique':>8}  {'Top-5 values'}")
        print(f"  {'─'*35} {'─'*8}  {'─'*25}")
        for col in obj_cols:
            n_unique = df[col].nunique(dropna=True)
            top5 = df[col].value_counts(dropna=True).head(5).index.tolist()
            top5_str = ", ".join(str(v) for v in top5)[:60]
            print(f"  {col:<35} {n_unique:>8}  {top5_str}")


# ── Safe CSV loader (handles .gz transparently) ────────────────────────────────
def safe_read_csv(path: pathlib.Path, nrows: int = None, **kwargs):
    """Return a DataFrame or None if file is empty / unreadable."""
    if not path.exists():
        print(f"  [SKIP] Not found: {path}")
        return None
    size = path.stat().st_size
    if size == 0:
        print(f"  [SKIP] Empty file (0 bytes): {path.name}")
        return None
    # For .gz, verify the magic bytes before attempting read
    if str(path).endswith(".gz"):
        try:
            with gzip.open(path, "rb") as fh:
                peek = fh.read(4)
            if len(peek) == 0:
                print(f"  [SKIP] Compressed file has no content: {path.name}")
                return None
        except (gzip.BadGzipFile, OSError) as gz_err:
            print(f"  [SKIP] {path.name} is not a valid gzip file "
                  f"(likely a placeholder): {gz_err}")
            return None
    try:
        kwargs_use = dict(kwargs)
        if nrows is not None:
            kwargs_use["nrows"] = nrows
        df = pd.read_csv(path, **kwargs_use)
        return df
    except Exception as exc:
        print(f"  [ERROR] Could not read {path.name}: {exc}")
        return None


# ── Main ──────────────────────────────────────────────────────────────────────
def main() -> None:
    print(SEP)
    print("  GEOTECHNICAL TIME TAX  —  Baseline Dataset Profiler")
    print("  (read-only; no files written)")
    print(SEP)
    print(f"\nProject root : {ROOT}")
    print(f"Python       : {sys.version.split()[0]}")
    print(f"Pandas       : {pd.__version__}")
    print(f"NumPy        : {np.__version__}")

    # ── 1. Primary analytical dataset ─────────────────────────────────────────
    parquet_path = DERIVED / "causal_substrate_analytical_dataset.parquet"
    separator("LOADING: causal_substrate_analytical_dataset.parquet")
    if parquet_path.exists():
        df_main = pd.read_parquet(parquet_path)
        print(f"  Loaded {parquet_path.name}  ({parquet_path.stat().st_size:,} bytes on disk)")
        profile_dataframe(df_main, "causal_substrate_analytical_dataset.parquet")
    else:
        print(f"  [ERROR] File not found: {parquet_path}")

    # ── 2. Speed restrictions (sr_2024.csv) ────────────────────────────────────
    sr_path = SPEED_DIR / "sr_2024.csv"
    separator("LOADING: sr_2024.csv (speed restrictions)")
    df_sr = safe_read_csv(sr_path)
    if df_sr is not None:
        print(f"  Loaded {sr_path.name}  ({sr_path.stat().st_size:,} bytes on disk)")
        profile_dataframe(df_sr, "sr_2024.csv")

    # ── 3. MBTA slow zones ─────────────────────────────────────────────────────
    sz_path = TT_DIR / "mbta_slow_zones_2024.csv"
    separator("LOADING: mbta_slow_zones_2024.csv")
    df_sz = safe_read_csv(sz_path)
    if df_sz is not None:
        print(f"  Loaded {sz_path.name}  ({sz_path.stat().st_size:,} bytes on disk)")
        profile_dataframe(df_sz, "mbta_slow_zones_2024.csv")

    # ── 4. Heavy-rail travel times ─────────────────────────────────────────────
    hrt_path = TT_DIR / "heavy_rail_tt_2024.csv.gz"
    separator("LOADING: heavy_rail_tt_2024.csv.gz")
    df_hrt = safe_read_csv(hrt_path)
    if df_hrt is not None:
        print(f"  Loaded {hrt_path.name}  ({hrt_path.stat().st_size:,} bytes on disk)")
        profile_dataframe(df_hrt, "heavy_rail_tt_2024.csv.gz")

    # ── 5. General travel times ────────────────────────────────────────────────
    tt_path = TT_DIR / "travel_times_2024.csv.gz"
    separator("LOADING: travel_times_2024.csv.gz")
    df_tt = safe_read_csv(tt_path)
    if df_tt is not None:
        print(f"  Loaded {tt_path.name}  ({tt_path.stat().st_size:,} bytes on disk)")
        profile_dataframe(df_tt, "travel_times_2024.csv.gz")

    # ── Summary ────────────────────────────────────────────────────────────────
    separator("PROFILING COMPLETE — awaiting your review")
    print(textwrap.dedent("""
        All datasets have been profiled above.
        No modeling files have been written.
        Review the output, then give the green light to proceed.
    """))


if __name__ == "__main__":
    main()
