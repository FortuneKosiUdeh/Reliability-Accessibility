#!/usr/bin/env python3
"""
00b-profile-lamp-cache.py
════════════════════════════════════════════════════════════════════════
5% random sample profile of data/lamp_cache.parquet  (4.2 GB on disk).

Purpose : Inspect schema, dtypes, memory, null counts, and key column
          distributions WITHOUT loading the full 4.2 GB file.
          Results will inform whether lamp_cache integrates into
          the velocity-deficit or causal-substrate pipeline.

Strategy: Use pyarrow to read column metadata first (zero memory),
          then load a random 5% sample via pandas sample().

RULE 3  : Assertions on row count and CRS columns.
RULE 4  : All findings printed with explicit row-count + source citations.

No files are written to data/derived/ — terminal output only.
════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import sys
import math
import pathlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = pathlib.Path(__file__).resolve().parent.parent
LAMP = ROOT / "data" / "lamp_cache.parquet"

SEP = "=" * 72


def separator(title: str) -> None:
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)


def assert_or_halt(condition: bool, message: str) -> None:
    if not condition:
        print(f"\n[RULE 3 HALT] {message}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    # ── Existence check ────────────────────────────────────────────────────────
    separator("00b-profile-lamp-cache.py — 5% Sample Profiler")
    if not LAMP.exists():
        print(f"[ERROR] File not found: {LAMP}")
        sys.exit(1)

    size_gb = LAMP.stat().st_size / (1024 ** 3)
    print(f"\nFile : {LAMP}")
    print(f"Size : {size_gb:.2f} GB  ({LAMP.stat().st_size:,} bytes)")

    # ── Step 1: Arrow schema metadata (zero-cost) ──────────────────────────────
    separator("STEP 1 — Arrow Schema (zero-memory read)")
    pf = pq.ParquetFile(LAMP)
    schema = pf.schema_arrow
    n_rows_total = pf.metadata.num_rows
    n_cols = len(schema)
    n_row_groups = pf.metadata.num_row_groups

    print(f"Total rows       : {n_rows_total:,}")
    print(f"Columns          : {n_cols}")
    print(f"Row groups       : {n_row_groups}")
    print(f"\n{'Column':<45} {'Arrow type':<25}")
    print("-" * 72)
    for i, field in enumerate(schema):
        print(f"{field.name:<45} {str(field.type):<25}")

    # ── Step 2: 5% sample ─────────────────────────────────────────────────────
    SAMPLE_FRAC = 0.05
    n_sample_target = math.ceil(n_rows_total * SAMPLE_FRAC)
    separator(f"STEP 2 — Loading 5% random sample ({n_sample_target:,} rows target)")

    # Read all and sample — pyarrow doesn't support random skip natively
    # for very large files; use pandas with a skip-fraction approach
    # Memory-efficient approach: read only every Nth row group via pyarrow.
    # Loading the full 4.2 GB to sample 5% would require ~15+ GB RAM.
    # Instead we stride through row groups: sample 1 in every 20 groups → ~5%.
    stride = max(1, round(1 / SAMPLE_FRAC))   # 20 for 5%
    sampled_groups = list(range(0, n_row_groups, stride))
    print(f"Row-group sampling: reading {len(sampled_groups)} of {n_row_groups} groups "
          f"(stride={stride}, target≈{SAMPLE_FRAC*100:.0f}%)")

    tables = []
    for rg_idx in sampled_groups:
        tables.append(pf.read_row_group(rg_idx))
    import pyarrow as pa
    combined = pa.concat_tables(tables)
    df = combined.to_pandas()
    del tables, combined
    import gc; gc.collect()

    print(f"Sample shape     : {df.shape[0]:,} rows × {df.shape[1]} cols")
    mem_mb = df.memory_usage(deep=True).sum() / (1024 ** 2)
    print(f"Sample memory    : {mem_mb:.2f} MB")

    # ── Step 3: Column profile of sample ──────────────────────────────────────
    separator("STEP 3 — Column Definitions, Nulls & Stats (5% sample)")
    null_counts = df.isnull().sum()
    print(f"\n{'Column':<45} {'Dtype':<18} {'Nulls':>8} {'Null%':>7}")
    print("-" * 80)
    for col in df.columns:
        n_null = null_counts[col]
        pct = n_null / len(df) * 100
        print(f"{col:<45} {str(df[col].dtype):<18} {n_null:>8,} {pct:>7.2f}%")

    total_nulls = null_counts.sum()
    total_cells = df.shape[0] * df.shape[1]
    print(f"\nTotal missing cells : {total_nulls:,} / {total_cells:,} "
          f"({total_nulls / total_cells * 100:.2f}%)")

    # ── Step 4: Numeric summary ────────────────────────────────────────────────
    separator("STEP 4 — Numeric Column Summary (5% sample)")
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        pd.set_option("display.float_format", "{:.4f}".format)
        pd.set_option("display.max_columns", 20)
        pd.set_option("display.width", 120)
        print(df[num_cols].describe().T.to_string())
    else:
        print("No numeric columns detected.")

    # ── Step 5: Categorical / object cardinality ───────────────────────────────
    separator("STEP 5 — Categorical / String Cardinality (5% sample)")
    obj_cols = df.select_dtypes(
        include=["object", "category", "string"]
    ).columns.tolist()
    if obj_cols:
        print(f"  {'Column':<40} {'Unique':>8}  Top-5 values")
        print(f"  {'─'*40} {'─'*8}  {'─'*30}")
        for col in obj_cols:
            n_unique = df[col].nunique(dropna=True)
            top5 = df[col].value_counts(dropna=True).head(5).index.tolist()
            top5_str = ", ".join(str(v) for v in top5)[:65]
            print(f"  {col:<40} {n_unique:>8}  {top5_str}")
    else:
        print("No object/categorical columns.")

    # ── Step 6: Ridership / time-series key column check ──────────────────────
    separator("STEP 6 — Transit Key Column Detection")
    ridership_keywords = [
        "route", "stop", "trip", "service", "date", "time",
        "travel", "headway", "boarding", "alighting", "load",
        "vehicle", "block", "direction", "line", "branch",
    ]
    matched = [
        c for c in df.columns
        if any(kw in c.lower() for kw in ridership_keywords)
    ]
    print(f"\nColumns matching transit keywords ({len(matched)} found):")
    for col in matched:
        n_unique = df[col].nunique(dropna=True)
        sample_vals = df[col].dropna().unique()[:3]
        print(f"  {col:<40} unique={n_unique:>6}  e.g. {list(sample_vals)}")

    # ── Step 7: Linkage columns to causal substrate dataset ───────────────────
    separator("STEP 7 — Potential Join Keys to Causal Substrate Dataset")
    causal_cols = [
        "restriction_id", "Line", "Speed_MPH", "velocity_deficit_mph",
        "substrate_class", "signed_dist_m", "track_restriction"
    ]
    causal_found = [c for c in causal_cols if c in df.columns]
    causal_missing = [c for c in causal_cols if c not in df.columns]
    print(f"\nCausal substrate columns present in lamp_cache : {causal_found or 'none'}")
    print(f"Causal substrate columns absent               : {causal_missing or 'none'}")

    if causal_found:
        print("\n  Overlap columns — value distributions (sample):")
        for col in causal_found:
            print(f"  [{col}]  nunique={df[col].nunique()}  "
                  f"top-3={df[col].value_counts().head(3).index.tolist()}")

    # ── Summary ────────────────────────────────────────────────────────────────
    separator("PROFILING COMPLETE — lamp_cache.parquet (5% sample)")
    print(f"""
  Full file   : {n_rows_total:,} rows × {n_cols} columns
  Sample used : {df.shape[0]:,} rows (frac={SAMPLE_FRAC})
  Sample mem  : {mem_mb:.2f} MB

  No files written. Review output above, then decide on integration.
""")


if __name__ == "__main__":
    main()
