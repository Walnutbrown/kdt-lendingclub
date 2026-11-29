"""Unit tests for Stage-1 Parquet preprocessing pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_audit import (
    EVALUATION_ONLY_COLS,
    LC_PRICING_COLS,
    ORIGINATION_STAGE1_DROP_CANDIDATES,
    ORIGINATION_STATELESS_MERGE_COLS,
    ORIGINATION_UNINTRODUCED_COLS,
    POST_ORIGINATION_LEAKAGE_DROP_COLS,
)
from src.preprocessing import (
    ALL_EVAL_ONLY_COLS,
    assert_no_downcast_numeric_dtypes,
    assert_no_leakage_columns,
    build_stage1_parquets,
    count_excluded_unresolved_by_split,
    get_eval_columns,
    get_feature_columns,
    load_oot_36m,
    load_plan_a_development,
    load_plan_a_test,
    load_treasury_rates,
    LABEL_RULE_VERSION,
)
from src.data_loader import get_cache_meta_path


def _make_raw_row(
    loan_id: str,
    issue_d: str,
    term: str,
    loan_status: str,
    *,
    int_rate: str = "12.50%",
    revol_util: str = "45.2%",
    earliest_cr_line: str = "Jan-2005",
    last_pymnt_d: str | None = "Jan-2016",
    funded_amnt: float = 10000.0,
    total_pymnt: float = 11500.0,
    grade: str = "B",
) -> dict[str, object]:
    row: dict[str, object] = {
        "id": loan_id,
        "loan_amnt": funded_amnt,
        "funded_amnt": funded_amnt,
        "funded_amnt_inv": funded_amnt,
        "term": term,
        "int_rate": int_rate,
        "installment": 334.54,
        "grade": grade,
        "sub_grade": f"{grade}2",
        "emp_title": "Engineer",
        "emp_length": "5 years",
        "home_ownership": "MORTGAGE",
        "annual_inc": 85000.0,
        "verification_status": "Verified",
        "issue_d": issue_d,
        "loan_status": loan_status,
        "url": f"https://lendingclub.com/loan/{loan_id}",
        "purpose": "debt_consolidation",
        "title": "Debt consolidation",
        "zip_code": "100xx",
        "addr_state": "NY",
        "dti": 14.2,
        "earliest_cr_line": earliest_cr_line,
        "fico_range_low": 700.0,
        "fico_range_high": 704.0,
        "open_acc": 8.0,
        "num_sats": 8.0,
        "num_actv_rev_tl": 4.0,
        "num_rev_tl_bal_gt_0": 4.0,
        "revol_util": revol_util,
        "initial_list_status": "w",
        "total_pymnt": total_pymnt,
        "total_pymnt_inv": total_pymnt,
        "total_rec_prncp": 10000.0,
        "total_rec_int": 1500.0,
        "total_rec_late_fee": 0.0,
        "recoveries": 0.0,
        "collection_recovery_fee": 0.0,
        "last_pymnt_d": last_pymnt_d,
        "last_pymnt_amnt": 334.54,
        "policy_code": 1.0,
        "application_type": "Individual",
        "verification_status_joint": np.nan,
    }
    # Add all 23 leakage columns to verify they are strictly dropped
    for leak_col in POST_ORIGINATION_LEAKAGE_DROP_COLS:
        row[leak_col] = "LEAK_VALUE"
    return row


def _write_synthetic_inputs(tmp_path: Path) -> tuple[list[Path], Path]:
    train_rows = [
        # Banner row (must be dropped)
        {
            **_make_raw_row("Total amount funded in policy code 1: 100", "", "", ""),
            "loan_amnt": np.nan,
            "issue_d": np.nan,
            "loan_status": np.nan,
        },
        # Non-policy row (must be dropped)
        _make_raw_row(
            "100001",
            "Sep-2013",
            " 36 months",
            "Does not meet the credit policy. Status:Fully Paid",
        ),
        # Unresolved Current row (must be dropped)
        _make_raw_row("100002", "Sep-2013", " 36 months", "Current"),
        # Plan A Train 36m Fully Paid
        _make_raw_row("100003", "Sep-2012", " 36 months", "Fully Paid", int_rate="10.25%", revol_util="31.5%"),
        # Before PLAN_A_START_YM (bureau features structurally absent): must NOT be in Plan A
        _make_raw_row("100007", "Aug-2012", " 36 months", "Fully Paid"),
        # Plan A Train 60m Charged Off with missing last_pymnt_d
        _make_raw_row(
            "100004",
            "Nov-2013",
            " 60 months",
            "Charged Off",
            int_rate="18.75%",
            revol_util="78.0%",
            last_pymnt_d=None,
            total_pymnt=2500.0,
            grade="D",
        ),
        # Plan A Validation 36m
        _make_raw_row("100005", "Oct-2014", " 36 months", "Fully Paid"),
        # Plan A Validation 60m "Default" status: resolved AND target_default = 1 (P2-1)
        _make_raw_row("100008", "Oct-2014", " 60 months", "Default", total_pymnt=3000.0),
        # Late (31-120 days): still excluded as unresolved
        _make_raw_row("100009", "Oct-2014", " 36 months", "Late (31-120 days)"),
        # OOT 36m
        _make_raw_row("200001", "Jun-2015", " 36 months", "Fully Paid"),
        # OOT 60m (must NOT be in OOT 36m parquet!)
        _make_raw_row("200002", "Jun-2015", " 60 months", "Fully Paid"),
    ]
    test_rows = [
        # Duplicate of 100003 across train/test CSVs (must be deduplicated)
        _make_raw_row("100003", "Sep-2012", " 36 months", "Fully Paid", int_rate="10.25%", revol_util="31.5%"),
        # Plan A Test (sealed) 60m
        _make_raw_row("100006", "Feb-2015", " 60 months", "Charged Off", grade="E"),
        # OOT 36m Charged Off
        _make_raw_row("200003", "Mar-2017", " 36 months", "Charged Off", grade="C"),
    ]

    train_csv = tmp_path / "lending_club_2020_train.csv"
    test_csv = tmp_path / "lending_club_2020_test.csv"
    pd.DataFrame(train_rows).to_csv(train_csv, index=False)
    pd.DataFrame(test_rows).to_csv(test_csv, index=False)

    treasury_csv = tmp_path / "us_treasury_3y_5y_monthly.csv"
    pd.DataFrame(
        [
            {"date": "2012-09-01", "issue_d": "Sep-2012", "3y": 0.40, "5y": 0.71},
            {"date": "2013-11-01", "issue_d": "Nov-2013", "3y": 0.58, "5y": 1.37},
            {"date": "2014-10-01", "issue_d": "Oct-2014", "3y": 0.88, "5y": 1.55},
            {"date": "2015-02-01", "issue_d": "Feb-2015", "3y": 0.99, "5y": 1.47},
            {"date": "2015-06-01", "issue_d": "Jun-2015", "3y": 1.07, "5y": 1.68},
            {"date": "2017-03-01", "issue_d": "Mar-2017", "3y": 1.59, "5y": 2.01},
        ]
    ).to_csv(treasury_csv, index=False)

    return [train_csv, test_csv], treasury_csv


def test_build_stage1_parquets_end_to_end(tmp_path: Path) -> None:
    loan_paths, treasury_path = _write_synthetic_inputs(tmp_path)
    out_dir = tmp_path / "processed"

    summary = build_stage1_parquets(
        raw_loan_paths=loan_paths,
        treasury_path=treasury_path,
        output_dir=out_dir,
        chunksize=3,
        force_rebuild=True,
    )

    assert summary.banner_rows_dropped == 1
    assert summary.non_policy_rows_dropped == 1
    assert summary.unresolved_rows_dropped == 2
    assert summary.plan_a_rows == 5
    assert summary.plan_a_duplicates_dropped == 1
    assert summary.oot_36m_rows == 2
    assert summary.oot_36m_duplicates_dropped == 0

    df_a = pd.read_parquet(summary.plan_a_path)
    df_oot = pd.read_parquet(summary.oot_36m_path)

    # 1. Zero leakage columns, zero Stage-1/2 drop columns, and raw stateless-merge sources removed
    assert len(set(df_a.columns) & set(POST_ORIGINATION_LEAKAGE_DROP_COLS)) == 0
    assert len(set(df_a.columns) & set(ORIGINATION_STAGE1_DROP_CANDIDATES)) == 0
    assert len(set(df_a.columns) & set(ORIGINATION_UNINTRODUCED_COLS)) == 0
    assert len(set(df_a.columns) & set(ORIGINATION_STATELESS_MERGE_COLS)) == 0
    assert {"fico_avg", "credit_history_months", "open_acc", "num_actv_rev_tl"} <= set(df_a.columns)
    assert {"num_sats", "num_rev_tl_bal_gt_0", "initial_list_status", "addr_state", "zip_code"}.isdisjoint(
        set(df_a.columns)
    )
    assert_no_leakage_columns(df_a.columns)
    assert_no_leakage_columns(df_oot.columns)

    assert "100007" not in set(df_a["id"]) and "100007" not in set(df_oot["id"])
    assert "100009" not in set(df_a["id"])
    labels = df_a.set_index("id")["target_default"]
    assert labels["100008"] == 1 and labels["100004"] == 1 and labels["100003"] == 0

    # 2. Zero duplicate IDs
    assert df_a["id"].duplicated().sum() == 0
    assert df_oot["id"].duplicated().sum() == 0

    # 3. Zero missing Treasury rates and exact 3y/5y decimal mapping
    assert df_a["rf_rate"].isna().sum() == 0
    assert df_oot["rf_rate"].isna().sum() == 0
    r_36 = df_a.loc[df_a["id"] == "100003", "rf_rate"].iloc[0]
    r_60 = df_a.loc[df_a["id"] == "100004", "rf_rate"].iloc[0]
    assert np.isclose(r_36, 0.0040)
    assert np.isclose(r_60, 0.0137)

    # 4. Lossless parsing and float64 / Int64 / int64 preservation (no downcasting)
    assert_no_downcast_numeric_dtypes(df_a)
    assert_no_downcast_numeric_dtypes(df_oot)
    assert str(df_a["int_rate"].dtype) == "float64"
    assert str(df_a["revol_util"].dtype) == "float64"
    assert str(df_a["rf_rate"].dtype) == "float64"
    assert str(df_a["fico_avg"].dtype) == "float64"
    assert str(df_a["credit_history_months"].dtype) == "float64"
    assert str(df_a["term_m"].dtype) == "Int64"
    assert str(df_a["target_default"].dtype) == "int64"
    assert pd.api.types.is_datetime64_any_dtype(df_a["issue_d"])
    assert pd.api.types.is_datetime64_any_dtype(df_a["last_pymnt_d"])
    assert np.isclose(df_a.loc[df_a["id"] == "100003", "int_rate"].iloc[0], 10.25)
    assert np.isclose(df_a.loc[df_a["id"] == "100003", "revol_util"].iloc[0], 31.5)
    assert np.isclose(df_a.loc[df_a["id"] == "100003", "fico_avg"].iloc[0], 702.0)
    assert np.isclose(df_a.loc[df_a["id"] == "100003", "credit_history_months"].iloc[0], 92.0)  # Sep-2012 - Jan-2005

    # 5. Schema separation: Pure-Borrower default excludes LC pricing from features, toggle restores them
    feat_cols = get_feature_columns(df_a.columns)
    eval_cols = get_eval_columns(df_a.columns)
    assert set(feat_cols).isdisjoint(set(eval_cols))
    assert set(feat_cols) | set(eval_cols) == set(df_a.columns)
    assert set(EVALUATION_ONLY_COLS).issubset(set(eval_cols))
    assert set(ALL_EVAL_ONLY_COLS).issubset(set(eval_cols))
    assert set(LC_PRICING_COLS).isdisjoint(set(feat_cols))
    assert set(LC_PRICING_COLS).issubset(set(eval_cols))

    feat_with_pricing = get_feature_columns(df_a.columns, include_lc_pricing=True)
    assert {"sub_grade", "int_rate", "installment"} <= set(feat_with_pricing)
    assert "grade" not in set(feat_with_pricing)

    # 6. OOT 36m contains only 36-month loans
    assert set(df_oot["term_m"].dropna().unique()) == {36}

    # 7. load_plan_a_development keeps Test (2015-01 ~ 2015-04) sealed
    dev = load_plan_a_development(summary.plan_a_path)
    assert len(dev) == 4
    assert "Test" not in set(dev["split_plan_a"].astype(str))
    assert (dev["issue_ym"] <= "2014-12").all()


def test_assert_no_downcast_numeric_dtypes_catches_float32_and_int16() -> None:
    df_bad_float = pd.DataFrame({"a": np.array([1.0, 2.0], dtype="float32")})
    with pytest.raises(ValueError, match="Forbidden downcast"):
        assert_no_downcast_numeric_dtypes(df_bad_float)

    df_bad_int = pd.DataFrame({"b": pd.Series([1, 2], dtype="Int16")})
    with pytest.raises(ValueError, match="Forbidden downcast"):
        assert_no_downcast_numeric_dtypes(df_bad_int)


def test_treasury_join_missing_month_raises(tmp_path: Path) -> None:
    loan_paths, treasury_path = _write_synthetic_inputs(tmp_path)
    # Remove 2014-10 from Treasury CSV to force a missing match
    t_df = pd.read_csv(treasury_path)
    t_df = t_df[t_df["issue_d"] != "Oct-2014"]
    t_df.to_csv(treasury_path, index=False)

    with pytest.raises(ValueError, match="missing rf_rate"):
        build_stage1_parquets(
            raw_loan_paths=loan_paths,
            treasury_path=treasury_path,
            output_dir=tmp_path / "processed",
            force_rebuild=True,
        )


def test_load_treasury_rates_decimal_conversion(tmp_path: Path) -> None:
    treasury_csv = tmp_path / "treasury.csv"
    pd.DataFrame(
        [{"date": "2014-01-01", "issue_d": "Jan-2014", "3y": 0.78, "5y": 1.65}]
    ).to_csv(treasury_csv, index=False)

    out = load_treasury_rates(treasury_csv)
    assert len(out) == 2
    assert np.isclose(out.loc[out["term_m"] == 36, "rf_rate"].iloc[0], 0.0078)
    assert np.isclose(out.loc[out["term_m"] == 60, "rf_rate"].iloc[0], 0.0165)
    assert str(out["rf_rate"].dtype) == "float64"


def test_parquet_cache_reused_only_when_sidecar_provenance_matches(tmp_path: Path) -> None:
    loan_paths, treasury_path = _write_synthetic_inputs(tmp_path)
    out_dir = tmp_path / "processed"
    kwargs = dict(raw_loan_paths=loan_paths, treasury_path=treasury_path, output_dir=out_dir, chunksize=3)

    first = build_stage1_parquets(force_rebuild=True, **kwargs)
    meta_path = get_cache_meta_path(first.plan_a_path)
    meta = json.loads(meta_path.read_text())
    assert meta["label_rule_version"] == LABEL_RULE_VERSION
    assert meta["plan_a_split_bounds"][-1] == ["Test", "2015-01", "2015-04"]
    assert set(meta["raw_sources"]) == {p.name for p in [*loan_paths, treasury_path]}
    assert build_stage1_parquets(**kwargs).raw_rows_read == 0  # valid cache reused

    # Stale label rule -> rebuild
    meta_path.write_text(json.dumps({**meta, "label_rule_version": "v1"}))
    assert build_stage1_parquets(**kwargs).raw_rows_read > 0

    # Raw source ID changed (sidecar of a raw CSV now records a different version) -> rebuild
    assert build_stage1_parquets(**kwargs).raw_rows_read == 0
    get_cache_meta_path(loan_paths[0]).write_text(json.dumps({"source_version": "new-file-id"}))
    assert build_stage1_parquets(**kwargs).raw_rows_read > 0

    # Missing sidecar (provenance unknown) -> rebuild
    get_cache_meta_path(first.oot_36m_path).unlink()
    assert build_stage1_parquets(**kwargs).raw_rows_read > 0


def test_count_excluded_unresolved_by_split(tmp_path: Path) -> None:
    loan_paths, _ = _write_synthetic_inputs(tmp_path)
    table = count_excluded_unresolved_by_split(loan_paths, chunksize=3)
    assert list(table.index) == ["Train", "Validation", "Test", "OOT_36m"]
    assert table.loc["Train", "Current"] == 1  # 100002 (Sep-2013)
    assert table.loc["Validation", "Late (31-120 days)"] == 1  # 100009 (Oct-2014)
    assert "Default" not in table.columns  # Default is resolved, never excluded
    assert int(table["total_excluded"].sum()) == 2


def test_shared_parquets_used_only_when_build_provenance_matches(tmp_path: Path, monkeypatch) -> None:
    import src.preprocessing as prep
    from src.data_loader import SHARED_DATASET_FILES

    loan_paths, treasury_path = _write_synthetic_inputs(tmp_path)
    built = build_stage1_parquets(
        raw_loan_paths=loan_paths, treasury_path=treasury_path, output_dir=tmp_path / "built", chunksize=3
    )
    raw_names = [*prep.RAW_LOAN_FILENAMES, prep.TREASURY_FILENAME]
    served: dict[str, Path] = {}
    for path in (built.plan_a_path, built.oot_36m_path):
        meta = json.loads(get_cache_meta_path(path).read_text())
        meta["raw_sources"] = {n: SHARED_DATASET_FILES[n] for n in raw_names}
        meta_file = tmp_path / f"{path.name}.build_meta.json"
        meta_file.write_text(json.dumps(meta))
        served[path.name] = path
        served[meta_file.name] = meta_file

    def fake_ensure(names, project_root=None, **_):
        if any(n in raw_names for n in names):
            raise RuntimeError("raw CSV requested")
        return {n: (served[n], "gdrive_public_gdown", "") for n in names}

    monkeypatch.setattr(prep, "ensure_shared_datasets", fake_ensure)

    # Matching provenance -> shared Parquets reused, raw CSVs never requested
    summary = build_stage1_parquets(output_dir=tmp_path / "colab", project_root=tmp_path)
    assert summary.raw_rows_read == 0
    assert summary.plan_a_rows == built.plan_a_rows

    # Stale label rule in the shared build meta -> falls back to the raw-CSV rebuild
    stale = served["lendingclub_plan_a.parquet.build_meta.json"]
    stale.write_text(json.dumps({**json.loads(stale.read_text()), "label_rule_version": "v1"}))
    with pytest.raises(RuntimeError, match="raw CSV requested"):
        build_stage1_parquets(output_dir=tmp_path / "colab2", project_root=tmp_path)


def test_sealed_loaders_return_only_their_period(tmp_path: Path) -> None:
    loan_paths, treasury_path = _write_synthetic_inputs(tmp_path)
    summary = build_stage1_parquets(raw_loan_paths=loan_paths, treasury_path=treasury_path,
                                    output_dir=tmp_path / "processed", chunksize=3, force_rebuild=True)
    df_a = pd.read_parquet(summary.plan_a_path)
    test = load_plan_a_test(summary.plan_a_path)
    assert len(test) == int((df_a["split_plan_a"] == "Test").sum())
    assert (test["split_plan_a"] == "Test").all()
    oot = load_oot_36m(summary.oot_36m_path)
    assert len(oot) == summary.oot_36m_rows
