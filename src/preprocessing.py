"""Stage-1 cleaning pipeline producing lossless Parquet datasets with Treasury rates."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from src.colab_env import find_project_root
from src.data_audit import (
    DEFAULT_STATUSES,
    EVALUATION_ONLY_COLS,
    LC_PRICING_COLS,
    MATURE_RESOLVED_STATUSES,
    ORIGINATION_STAGE1_DROP_CANDIDATES,
    ORIGINATION_STATELESS_MERGE_COLS,
    ORIGINATION_UNINTRODUCED_COLS,
    PLAN_A_SPLIT_BOUNDS,
    POST_ORIGINATION_LEAKAGE_DROP_COLS,
    identify_banner_rows,
    identify_non_policy_rows,
    parse_issue_d,
    parse_percent_col,
    parse_term_months,
)
from src.data_loader import (
    SHARED_DATASET_FILES,
    SHARED_PROCESSED_FILES,
    ensure_shared_datasets,
    get_cache_meta_path,
    read_cache_meta,
)

RAW_LOAN_FILENAMES: tuple[str, str] = (
    "lending_club_2020_train.csv",
    "lending_club_2020_test.csv",
)
TREASURY_FILENAME: str = "us_treasury_3y_5y_monthly.csv"

PLAN_A_START_YM = PLAN_A_SPLIT_BOUNDS[0][1]
PLAN_A_END_YM = PLAN_A_SPLIT_BOUNDS[-1][2]
PLAN_A_DEV_END_YM = PLAN_A_SPLIT_BOUNDS[1][2]
OOT_36M_START_YM = "2015-05"
OOT_36M_END_YM = "2017-03"

# Bump whenever the resolved/default label rule, pre-modeling drop/merge schema, or MIRR inputs change.
LABEL_RULE_VERSION = (
    "v4: resolved={Fully Paid, Charged Off, Default}; "
    "stage1_audit_drops+unintroduced_drops+fico_avg+credit_history_months"
)

# Feature-governance switch:
#   False (default) -> Pure Borrower Scorecard: excludes LC pricing/rating outputs
#                      (grade, sub_grade, int_rate, installment) from model features X,
#                      while preserving them in Parquet for MIRR, diagnostics, and lc_subgrade benchmark.
#   True            -> Investor Pricing-Augmented mode: includes sub_grade, int_rate, installment in X
#                      (grade remains excluded as a deterministic coarsening of sub_grade).
INCLUDE_LC_PRICING_FEATURES: bool = False

STAGE1_DROP_COLS: frozenset[str] = (
    frozenset(POST_ORIGINATION_LEAKAGE_DROP_COLS)
    | frozenset(ORIGINATION_STAGE1_DROP_CANDIDATES)
    | frozenset(ORIGINATION_UNINTRODUCED_COLS)
)

# Columns added during Stage-1 preprocessing that belong strictly to evaluation/metadata.
DERIVED_EVAL_ONLY_COLS: frozenset[str] = frozenset(
    {
        "issue_ym",
        "target_default",
        "split_plan_a",
        "rf_rate",
    }
)

BASE_EVAL_ONLY_COLS: frozenset[str] = frozenset(EVALUATION_ONLY_COLS) | DERIVED_EVAL_ONLY_COLS
ALL_EVAL_ONLY_COLS: frozenset[str] = (
    BASE_EVAL_ONLY_COLS | frozenset({"grade"})
    if INCLUDE_LC_PRICING_FEATURES
    else BASE_EVAL_ONLY_COLS | frozenset(LC_PRICING_COLS)
)

# Low-cardinality categorical columns converted to pandas 'category' without numeric downcasting.
LOW_CARDINALITY_CATEGORY_COLS: tuple[str, ...] = (
    "grade",
    "sub_grade",
    "emp_length",
    "home_ownership",
    "verification_status",
    "loan_status",
    "purpose",
    "split_plan_a",
)

FORBIDDEN_DOWNCAST_DTYPES: frozenset[str] = frozenset(
    {"float16", "float32", "int8", "int16", "int32", "Int8", "Int16", "Int32", "uint8", "uint16", "uint32"}
)


@dataclass(frozen=True)
class PreprocessingSummary:
    """Audit counts and output metadata from Stage-1 Parquet generation."""

    plan_a_path: Path
    oot_36m_path: Path
    raw_rows_read: int
    banner_rows_dropped: int
    non_policy_rows_dropped: int
    unresolved_rows_dropped: int
    plan_a_rows: int
    plan_a_duplicates_dropped: int
    oot_36m_rows: int
    oot_36m_duplicates_dropped: int
    n_columns: int
    n_feature_columns: int
    n_eval_only_columns: int


def assert_no_leakage_columns(columns: Iterable[str]) -> None:
    """Raise ValueError if any pure post-origination leakage column is present."""
    present = sorted(set(columns) & set(POST_ORIGINATION_LEAKAGE_DROP_COLS))
    if present:
        raise ValueError(f"Post-origination leakage columns detected: {present}")


def assert_no_downcast_numeric_dtypes(df: pd.DataFrame) -> None:
    """Verify no numeric column was downcast below float64 / int64 / Int64."""
    offenders: dict[str, str] = {}
    for col in df.columns:
        dtype_name = str(df[col].dtype)
        if dtype_name in FORBIDDEN_DOWNCAST_DTYPES:
            offenders[col] = dtype_name
    if offenders:
        raise ValueError(
            f"Forbidden downcast numeric dtypes found (must preserve float64/int64/Int64): {offenders}"
        )


def _active_eval_only_cols(include_lc_pricing: bool | None = None) -> frozenset[str]:
    use_pricing = INCLUDE_LC_PRICING_FEATURES if include_lc_pricing is None else include_lc_pricing
    if use_pricing:
        return BASE_EVAL_ONLY_COLS | frozenset({"grade"})
    return BASE_EVAL_ONLY_COLS | frozenset(LC_PRICING_COLS)


def get_eval_columns(
    columns: Iterable[str],
    *,
    include_lc_pricing: bool | None = None,
) -> list[str]:
    """Return evaluation/benchmark-only columns present in ``columns`` (never feed to ML models)."""
    eval_set = _active_eval_only_cols(include_lc_pricing)
    return [c for c in columns if c in eval_set]


def get_feature_columns(
    columns: Iterable[str],
    *,
    include_lc_pricing: bool | None = None,
) -> list[str]:
    """Return origination-time allowed model feature columns, strictly excluding leakage & eval-only."""
    col_list = list(columns)
    assert_no_leakage_columns(col_list)
    excluded = _active_eval_only_cols(include_lc_pricing) | STAGE1_DROP_COLS | frozenset(
        ORIGINATION_STATELESS_MERGE_COLS
    )
    return [c for c in col_list if c not in excluded]


def load_treasury_rates(treasury_path: Path) -> pd.DataFrame:
    """Load US Treasury 3y/5y monthly yields and return long table keyed by (issue_ym, term_m).

    ``rf_rate`` is stored as an annualized decimal (e.g. 2.51% -> 0.0251, float64).
    """
    raw = pd.read_csv(treasury_path)
    required = {"3y", "5y"}
    if not required.issubset(raw.columns):
        raise ValueError(f"Treasury file {treasury_path} missing required columns: {required}")

    if "date" in raw.columns:
        dt = pd.to_datetime(raw["date"], errors="coerce")
    elif "issue_d" in raw.columns:
        dt = parse_issue_d(raw["issue_d"])
    else:
        raise ValueError(f"Treasury file {treasury_path} must contain 'date' or 'issue_d'.")

    if dt.isna().any():
        raise ValueError(f"Unparseable dates found in Treasury file {treasury_path}.")

    base = pd.DataFrame(
        {
            "issue_ym": dt.dt.to_period("M").astype(str),
            "3y": pd.to_numeric(raw["3y"], errors="raise").astype("float64") / 100.0,
            "5y": pd.to_numeric(raw["5y"], errors="raise").astype("float64") / 100.0,
        }
    )
    if base["issue_ym"].duplicated().any():
        raise ValueError(f"Duplicate issue_ym entries in Treasury file {treasury_path}.")

    long_36 = pd.DataFrame(
        {
            "issue_ym": base["issue_ym"],
            "term_m": pd.Series(36, index=base.index, dtype="Int64"),
            "rf_rate": base["3y"].astype("float64"),
        }
    )
    long_60 = pd.DataFrame(
        {
            "issue_ym": base["issue_ym"],
            "term_m": pd.Series(60, index=base.index, dtype="Int64"),
            "rf_rate": base["5y"].astype("float64"),
        }
    )
    out = pd.concat([long_36, long_60], ignore_index=True)
    if out["rf_rate"].isna().any():
        raise ValueError(f"Missing Treasury rates detected in {treasury_path}.")
    return out


def assign_plan_a_split(issue_ym: pd.Series) -> pd.Series:
    """Assign chronological Plan A split label ('Train', 'Validation', 'Test')."""
    split = pd.Series(pd.NA, index=issue_ym.index, dtype="string")
    for label, start_ym, end_ym in PLAN_A_SPLIT_BOUNDS:
        mask = (issue_ym >= start_ym) & (issue_ym <= end_ym)
        split = split.mask(mask, label)
    return split


def _parse_month_year_lossless(series: pd.Series, col_name: str) -> pd.Series:
    """Parse '%b-%Y' month strings to datetime64[ns], failing if any non-null value fails."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    non_null_mask = series.notna() & (series.astype("string").str.strip() != "")
    parsed = pd.to_datetime(series.astype("string").str.strip(), format="%b-%Y", errors="coerce")
    bad_count = int((non_null_mask & parsed.isna()).sum())
    if bad_count > 0:
        samples = series[non_null_mask & parsed.isna()].head(5).tolist()
        raise ValueError(
            f"Lossless date parsing failed for {col_name!r}: {bad_count} unparseable values (e.g. {samples})."
        )
    return parsed


def _parse_percent_lossless(series: pd.Series, col_name: str) -> pd.Series:
    """Parse percentage strings into float64, failing if any non-null value becomes NaN."""
    non_null_mask = series.notna() & (series.astype("string").str.strip() != "")
    parsed = parse_percent_col(series).astype("float64")
    bad_count = int((non_null_mask & parsed.isna()).sum())
    if bad_count > 0:
        samples = series[non_null_mask & parsed.isna()].head(5).tolist()
        raise ValueError(
            f"Lossless percent parsing failed for {col_name!r}: {bad_count} unparseable values (e.g. {samples})."
        )
    return parsed


def clean_and_enrich_chunk(
    chunk: pd.DataFrame,
    treasury_long: pd.DataFrame,
    *,
    split_mode: str,
) -> pd.DataFrame:
    """Drop leakage/non-predictive columns, parse fields losslessly, and join Treasury rf_rate."""
    if chunk.empty:
        return chunk.copy()

    drop_cols = [c for c in chunk.columns if c in STAGE1_DROP_COLS]
    df = chunk.drop(columns=drop_cols).copy()

    # Ensure ID is clean string
    df["id"] = df["id"].astype("string").str.strip()

    # Lossless parsing of core date, percent, and term columns
    df["issue_d"] = _parse_month_year_lossless(df["issue_d"], "issue_d")
    df["issue_ym"] = df["issue_d"].dt.to_period("M").astype("string")

    if "earliest_cr_line" in df.columns:
        ecl = _parse_month_year_lossless(df["earliest_cr_line"], "earliest_cr_line")
        df["credit_history_months"] = (
            (df["issue_d"].dt.year - ecl.dt.year) * 12
            + (df["issue_d"].dt.month - ecl.dt.month)
        ).astype("float64")
        df = df.drop(columns=["earliest_cr_line"])

    if "fico_range_low" in df.columns and "fico_range_high" in df.columns:
        df["fico_avg"] = (
            (
                pd.to_numeric(df["fico_range_low"], errors="raise").astype("float64")
                + pd.to_numeric(df["fico_range_high"], errors="raise").astype("float64")
            )
            / 2.0
        ).astype("float64")
        df = df.drop(columns=["fico_range_low", "fico_range_high"])

    if "last_pymnt_d" in df.columns:
        df["last_pymnt_d"] = _parse_month_year_lossless(df["last_pymnt_d"], "last_pymnt_d")

    if "int_rate" in df.columns:
        df["int_rate"] = _parse_percent_lossless(df["int_rate"], "int_rate")
    if "revol_util" in df.columns:
        df["revol_util"] = _parse_percent_lossless(df["revol_util"], "revol_util")

    if "term_m" not in df.columns:
        df["term_m"] = parse_term_months(df["term"])
    else:
        df["term_m"] = df["term_m"].astype("Int64")
    if df["term_m"].isna().any():
        raise ValueError("Missing term_m values after parsing 'term'.")
    if "term" in df.columns:
        df = df.drop(columns=["term"])

    # Target default indicator (eval-only, int64)
    df["target_default"] = df["loan_status"].astype("string").isin(DEFAULT_STATUSES).astype("int64")

    # Split label
    if split_mode == "plan_a":
        df["split_plan_a"] = assign_plan_a_split(df["issue_ym"])
        if df["split_plan_a"].isna().any():
            raise ValueError("Found Plan A rows outside canonical PLAN_A_SPLIT_BOUNDS.")
    elif split_mode == "oot_36m":
        df["split_plan_a"] = pd.Series("OOT_36m", index=df.index, dtype="string")
    else:
        raise ValueError(f"Unsupported split_mode: {split_mode!r}")

    # Join matched US Treasury rate (rf_rate in annualized decimal, float64)
    treasury_lookup = treasury_long.copy()
    treasury_lookup["issue_ym"] = treasury_lookup["issue_ym"].astype("string")
    df = df.merge(treasury_lookup, on=["issue_ym", "term_m"], how="left", validate="many_to_one")
    if df["rf_rate"].isna().any():
        missing_keys = (
            df.loc[df["rf_rate"].isna(), ["issue_ym", "term_m"]]
            .drop_duplicates()
            .to_dict(orient="records")
        )
        raise ValueError(f"Treasury rate join produced missing rf_rate for keys: {missing_keys[:10]}")
    df["rf_rate"] = df["rf_rate"].astype("float64")

    # Ensure numeric precision is preserved (no downcasting)
    for col in df.select_dtypes(include=["float"]).columns:
        if str(df[col].dtype) != "float64":
            df[col] = df[col].astype("float64")

    assert_no_leakage_columns(df.columns)
    assert_no_downcast_numeric_dtypes(df)
    return df


def _finalize_cohort_dataframe(parts: list[pd.DataFrame]) -> tuple[pd.DataFrame, int]:
    """Concatenate cohort chunks, deduplicate by id, sort chronologically, and apply categories."""
    if not parts:
        raise ValueError("No rows remained for target cohort.")

    df = pd.concat(parts, ignore_index=True)
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["id"], keep="first")
    duplicates_dropped = before_dedup - len(df)

    df = df.sort_values(["issue_d", "id"], kind="mergesort").reset_index(drop=True)

    # Convert low-cardinality string columns to category (lossless, memory-efficient)
    for col in LOW_CARDINALITY_CATEGORY_COLS:
        if col in df.columns:
            df[col] = df[col].astype("category")

    # Convert remaining plain object/str columns to pandas string dtype for clean Parquet schema
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype) == "str":
            df[col] = df[col].astype("string")

    assert_no_leakage_columns(df.columns)
    assert_no_downcast_numeric_dtypes(df)
    if df["id"].duplicated().any():
        raise AssertionError("Duplicate loan IDs remain after deduplication.")
    if df["rf_rate"].isna().any():
        raise AssertionError("Missing rf_rate values remain after Treasury join.")

    return df, duplicates_dropped


def _expected_parquet_meta(raw_sources: dict[str, str | None]) -> dict[str, object]:
    """Provenance a cached Parquet must match: raw source IDs, split bounds, and label rule version."""
    return {
        "raw_sources": dict(raw_sources),
        "plan_a_split_bounds": [list(b) for b in PLAN_A_SPLIT_BOUNDS],
        "oot_36m_bounds": [OOT_36M_START_YM, OOT_36M_END_YM],
        "label_rule_version": LABEL_RULE_VERSION,
    }


BUILD_META_SUFFIX = ".build_meta.json"


def _meta_fingerprint(expected_meta: dict[str, object]) -> str:
    payload = json.dumps(expected_meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _write_parquet_meta(parquet_path: Path, expected_meta: dict[str, object]) -> None:
    meta = {**expected_meta, "size_bytes": parquet_path.stat().st_size}
    payload = json.dumps(meta, indent=2) + "\n"
    get_cache_meta_path(parquet_path).write_text(payload, encoding="utf-8")
    parquet_path.with_name(f"{parquet_path.name}{BUILD_META_SUFFIX}").write_text(
        payload, encoding="utf-8"
    )


def _parquet_cache_valid(parquet_path: Path, expected_meta: dict[str, object]) -> bool:
    """Reuse a cached Parquet only if its sidecar matches provenance and file size (else rebuild)."""
    if not parquet_path.is_file():
        return False
    meta = read_cache_meta(parquet_path)
    if not meta or meta.get("size_bytes") != parquet_path.stat().st_size:
        return False
    return all(meta.get(k) == v for k, v in expected_meta.items())


def _purge_raw_cache(path: Path, root: Path) -> None:
    """Remove a cached raw-dir file and its sidecar without touching fixtures outside data/raw/."""
    if path.resolve().parent == (root / "data" / "raw").resolve():
        path.unlink(missing_ok=True)
        get_cache_meta_path(path).unlink(missing_ok=True)


def _fetch_shared_parquets(
    parquet_paths: Sequence[Path], expected_meta: dict[str, object], root: Path
) -> bool:
    """Download shared Stage-1 Parquets and use them only if their build provenance matches; else False."""
    fingerprint = _meta_fingerprint(expected_meta)
    try:
        for path in parquet_paths:
            meta_name = path.name + BUILD_META_SUFFIX
            _purge_raw_cache(root / "data" / "raw" / meta_name, root)
            meta_versions = (
                {meta_name: f"{SHARED_PROCESSED_FILES[meta_name]}@{fingerprint}"}
                if meta_name in SHARED_PROCESSED_FILES
                else None
            )
            meta_resolved = ensure_shared_datasets(
                [meta_name], project_root=root, expected_versions=meta_versions
            )
            meta_path = meta_resolved[meta_name][0]
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                not all(meta.get(k) == v for k, v in expected_meta.items())
                or not isinstance(meta.get("size_bytes"), int)
                or isinstance(meta.get("size_bytes"), bool)
                or meta["size_bytes"] <= 0
            ):
                _purge_raw_cache(meta_path, root)
                print(f"[stage1] Shared {path.name} provenance does not match current code; rebuilding from raw CSV.")
                return False

            pq_versions = (
                {path.name: f"{SHARED_PROCESSED_FILES[path.name]}@{fingerprint}:{meta['size_bytes']}"}
                if path.name in SHARED_PROCESSED_FILES
                else None
            )
            pq_resolved = ensure_shared_datasets(
                [path.name], project_root=root, expected_versions=pq_versions
            )
            src_path = pq_resolved[path.name][0]
            if meta.get("size_bytes") != src_path.stat().st_size:
                _purge_raw_cache(src_path, root)
                _purge_raw_cache(meta_path, root)
                print(f"[stage1] Shared {path.name} size does not match build_meta; rebuilding from raw CSV.")
                return False

            shutil.copyfile(src_path, path)
            _write_parquet_meta(path, expected_meta)
    except Exception as exc:  # shortcut: any download failure falls back to the verified raw-CSV rebuild
        print(f"[stage1] Shared Parquet unavailable ({exc}); rebuilding from raw CSV.")
        return False
    return True


def build_stage1_parquets(
    *,
    raw_loan_paths: Sequence[Path] | None = None,
    treasury_path: Path | None = None,
    output_dir: Path | None = None,
    project_root: Path | None = None,
    chunksize: int = 250_000,
    force_rebuild: bool = False,
) -> PreprocessingSummary:
    """Stream raw LendingClub CSVs and write Plan A and OOT 36m Stage-1 Parquet files.

    When ``raw_loan_paths`` / ``treasury_path`` are omitted, resolves official shared Drive
    datasets strictly via ``src.data_loader.ensure_shared_datasets`` (no Drive mount, no fallback).
    """
    root = find_project_root(project_root)
    out_dir = Path(output_dir) if output_dir is not None else root / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_a_path = out_dir / "lendingclub_plan_a.parquet"
    oot_36m_path = out_dir / "lendingclub_oot_36m.parquet"

    default_sources = raw_loan_paths is None or treasury_path is None
    if default_sources:
        raw_names = [*RAW_LOAN_FILENAMES, TREASURY_FILENAME]
        expected_meta = _expected_parquet_meta({n: SHARED_DATASET_FILES[n] for n in raw_names})
    else:
        loan_paths = [Path(p) for p in raw_loan_paths]
        t_path = Path(treasury_path)
        expected_meta = _expected_parquet_meta(
            {p.name: (read_cache_meta(p) or {}).get("source_version") for p in [*loan_paths, t_path]}
        )
    cache_ok = (
        not force_rebuild
        and _parquet_cache_valid(plan_a_path, expected_meta)
        and _parquet_cache_valid(oot_36m_path, expected_meta)
    )
    if not cache_ok and default_sources and not force_rebuild:
        cache_ok = _fetch_shared_parquets([plan_a_path, oot_36m_path], expected_meta, root)
    if cache_ok:
        df_a = pd.read_parquet(plan_a_path)
        df_oot = pd.read_parquet(oot_36m_path)
    if cache_ok:
        assert_no_leakage_columns(df_a.columns)
        assert_no_downcast_numeric_dtypes(df_a)
        assert_no_leakage_columns(df_oot.columns)
        assert_no_downcast_numeric_dtypes(df_oot)
        return PreprocessingSummary(
            plan_a_path=plan_a_path,
            oot_36m_path=oot_36m_path,
            raw_rows_read=0,
            banner_rows_dropped=0,
            non_policy_rows_dropped=0,
            unresolved_rows_dropped=0,
            plan_a_rows=len(df_a),
            plan_a_duplicates_dropped=0,
            oot_36m_rows=len(df_oot),
            oot_36m_duplicates_dropped=0,
            n_columns=df_a.shape[1],
            n_feature_columns=len(get_feature_columns(df_a.columns)),
            n_eval_only_columns=len(get_eval_columns(df_a.columns)),
        )

    if default_sources:
        resolved = ensure_shared_datasets(raw_names, project_root=root)
        loan_paths = [resolved[name][0] for name in RAW_LOAN_FILENAMES]
        t_path = resolved[TREASURY_FILENAME][0]

    treasury_long = load_treasury_rates(t_path)

    raw_rows_read = 0
    banner_rows_dropped = 0
    non_policy_rows_dropped = 0
    unresolved_rows_dropped = 0

    plan_a_parts: list[pd.DataFrame] = []
    oot_36m_parts: list[pd.DataFrame] = []

    for csv_path in loan_paths:
        # Read header first to exclude pure leakage & Stage-1 drop columns at read time
        header_cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
        keep_cols = [c for c in header_cols if c not in STAGE1_DROP_COLS]

        reader = pd.read_csv(
            csv_path,
            usecols=keep_cols,
            chunksize=chunksize,
            low_memory=False,
            dtype={"id": "string"},
        )
        for chunk in reader:
            raw_rows_read += len(chunk)

            banner_mask = identify_banner_rows(chunk)
            banner_rows_dropped += int(banner_mask.sum())
            if banner_mask.any():
                chunk = chunk.loc[~banner_mask]

            non_policy_mask = identify_non_policy_rows(chunk)
            non_policy_rows_dropped += int(non_policy_mask.sum())
            if non_policy_mask.any():
                chunk = chunk.loc[~non_policy_mask]

            resolved_mask = chunk["loan_status"].isin(MATURE_RESOLVED_STATUSES)
            unresolved_rows_dropped += int((~resolved_mask).sum())
            chunk = chunk.loc[resolved_mask]
            if chunk.empty:
                continue

            issue_dt = parse_issue_d(chunk["issue_d"])
            issue_ym = issue_dt.dt.to_period("M").astype("string")
            term_m = parse_term_months(chunk["term"])

            mask_plan_a = (
                (issue_ym >= PLAN_A_START_YM)
                & (issue_ym <= PLAN_A_END_YM)
                & (term_m.isin([36, 60]))
            )
            if mask_plan_a.any():
                sub_a = chunk.loc[mask_plan_a].copy()
                sub_a["term_m"] = term_m.loc[mask_plan_a]
                plan_a_parts.append(
                    clean_and_enrich_chunk(sub_a, treasury_long, split_mode="plan_a")
                )

            mask_oot = (
                (issue_ym >= OOT_36M_START_YM)
                & (issue_ym <= OOT_36M_END_YM)
                & (term_m == 36)
            )
            if mask_oot.any():
                sub_oot = chunk.loc[mask_oot].copy()
                sub_oot["term_m"] = term_m.loc[mask_oot]
                oot_36m_parts.append(
                    clean_and_enrich_chunk(sub_oot, treasury_long, split_mode="oot_36m")
                )

    df_plan_a, dup_a = _finalize_cohort_dataframe(plan_a_parts)
    df_oot_36m, dup_oot = _finalize_cohort_dataframe(oot_36m_parts)

    df_plan_a.to_parquet(plan_a_path, index=False, compression="snappy")
    df_oot_36m.to_parquet(oot_36m_path, index=False, compression="snappy")
    _write_parquet_meta(plan_a_path, expected_meta)
    _write_parquet_meta(oot_36m_path, expected_meta)

    return PreprocessingSummary(
        plan_a_path=plan_a_path,
        oot_36m_path=oot_36m_path,
        raw_rows_read=raw_rows_read,
        banner_rows_dropped=banner_rows_dropped,
        non_policy_rows_dropped=non_policy_rows_dropped,
        unresolved_rows_dropped=unresolved_rows_dropped,
        plan_a_rows=len(df_plan_a),
        plan_a_duplicates_dropped=dup_a,
        oot_36m_rows=len(df_oot_36m),
        oot_36m_duplicates_dropped=dup_oot,
        n_columns=df_plan_a.shape[1],
        n_feature_columns=len(get_feature_columns(df_plan_a.columns)),
        n_eval_only_columns=len(get_eval_columns(df_plan_a.columns)),
    )


def load_plan_a_development(plan_a_path: Path) -> pd.DataFrame:
    """Load ONLY the Development portion (PLAN_A_START_YM ~ PLAN_A_DEV_END_YM) of Plan A, keeping Test sealed."""
    # Filter at read time so sealed Test rows are never loaded into memory.
    dev = pd.read_parquet(plan_a_path, filters=[("split_plan_a", "in", ["Train", "Validation"])])
    if (dev["split_plan_a"].astype(str) == "Test").any() or (dev["issue_ym"] > PLAN_A_DEV_END_YM).any():
        raise AssertionError("Sealed Test period rows leaked into Development slice.")
    return dev.reset_index(drop=True)


def load_plan_a_test(plan_a_path: Path) -> pd.DataFrame:
    """Load ONLY the sealed Plan A Test rows. Call once, after the final policy is frozen."""
    test = pd.read_parquet(plan_a_path, filters=[("split_plan_a", "in", ["Test"])])
    if not (test["issue_ym"] > PLAN_A_DEV_END_YM).all():
        raise AssertionError("Development-period rows found in the Test slice.")
    return test.reset_index(drop=True)


def load_oot_36m(oot_36m_path: Path) -> pd.DataFrame:
    """Load the OOT-36m period (36-month loans only). Call once, after the final policy is frozen."""
    oot = pd.read_parquet(oot_36m_path)
    in_range = oot["issue_ym"].between(OOT_36M_START_YM, OOT_36M_END_YM)
    if not in_range.all() or not (oot["term_m"] == 36).all():
        raise AssertionError("OOT-36m slice has rows outside 2015-05 ~ 2017-03 or non-36m terms.")
    return oot.reset_index(drop=True)


def count_excluded_unresolved_by_split(
    raw_loan_paths: Sequence[Path] | None = None,
    *,
    project_root: Path | None = None,
    chunksize: int = 250_000,
) -> pd.DataFrame:
    """Count loans excluded as unresolved (Current / In Grace / Late) per Plan A split and OOT-36m.

    Structural counts only (no target / return statistics). Same banner, non-policy, and id-dedup
    rules as ``build_stage1_parquets``. Returns a split x loan_status count table.
    """
    if raw_loan_paths is None:
        resolved = ensure_shared_datasets(list(RAW_LOAN_FILENAMES), project_root=find_project_root(project_root))
        raw_loan_paths = [resolved[name][0] for name in RAW_LOAN_FILENAMES]

    parts: list[pd.DataFrame] = []
    for csv_path in raw_loan_paths:
        reader = pd.read_csv(
            csv_path, usecols=["id", "loan_amnt", "issue_d", "term", "loan_status"], chunksize=chunksize,
            low_memory=False, dtype={"id": "string"},
        )
        for chunk in reader:
            chunk = chunk.loc[~identify_banner_rows(chunk)]
            chunk = chunk.loc[~identify_non_policy_rows(chunk)]
            chunk = chunk.loc[~chunk["loan_status"].isin(MATURE_RESOLVED_STATUSES)]
            if chunk.empty:
                continue
            ym = parse_issue_d(chunk["issue_d"]).dt.to_period("M").astype("string")
            term_m = parse_term_months(chunk["term"])
            split = assign_plan_a_split(ym).where(term_m.isin([36, 60]))
            in_oot = (ym >= OOT_36M_START_YM) & (ym <= OOT_36M_END_YM) & (term_m == 36)
            split = split.mask(in_oot, "OOT_36m")
            keep = split.notna()
            parts.append(pd.DataFrame({"id": chunk["id"][keep], "split": split[keep], "loan_status": chunk["loan_status"][keep]}))

    df = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["id"], keep="first")
    order = [b[0] for b in PLAN_A_SPLIT_BOUNDS] + ["OOT_36m"]
    table = pd.crosstab(df["split"], df["loan_status"]).reindex(order, fill_value=0)
    table["total_excluded"] = table.sum(axis=1)
    return table
