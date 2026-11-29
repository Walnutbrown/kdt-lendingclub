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
    BUILD_META_SUFFIX,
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
    _write_parquet_meta,
)
from src.data_loader import (
    SHARED_DATASET_FILES,
    SHARED_PROCESSED_FILES,
    get_cache_meta_path,
    write_cache_meta,
)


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


def test_write_parquet_meta_writes_identical_source_and_build_meta(tmp_path: Path) -> None:
    pq_path = tmp_path / "sample.parquet"
    pd.DataFrame({"id": ["A-1"], "target_default": [0]}).to_parquet(pq_path, index=False)
    expected_meta: dict[str, object] = {
        "raw_sources": {"a.csv": "id1"},
        "plan_a_split_bounds": [["Train", "2012-09", "2013-12"]],
        "oot_36m_bounds": ["2015-05", "2017-03"],
        "label_rule_version": LABEL_RULE_VERSION,
    }

    _write_parquet_meta(pq_path, expected_meta)

    source_meta_path = get_cache_meta_path(pq_path)
    build_meta_path = pq_path.with_name(f"{pq_path.name}{BUILD_META_SUFFIX}")
    assert source_meta_path.is_file()
    assert build_meta_path.is_file()
    assert source_meta_path.read_text(encoding="utf-8") == build_meta_path.read_text(encoding="utf-8")
    parsed = json.loads(build_meta_path.read_text(encoding="utf-8"))
    assert parsed["size_bytes"] == pq_path.stat().st_size
    assert parsed["label_rule_version"] == LABEL_RULE_VERSION


def test_shared_parquet_inplace_drive_overwrite_refreshes_same_file_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    import src.data_loader as dl
    import src.preprocessing as prep

    monkeypatch.delenv("LENDINGCLUB_DATA_PATH", raising=False)
    (tmp_path / "src").mkdir()
    (tmp_path / "requirements.txt").write_text("pandas\n")

    loan_paths, treasury_path = _write_synthetic_inputs(tmp_path)
    built_v4 = build_stage1_parquets(
        raw_loan_paths=loan_paths,
        treasury_path=treasury_path,
        output_dir=tmp_path / "v4_built",
        chunksize=3,
        force_rebuild=True,
    )

    raw_names = [*prep.RAW_LOAN_FILENAMES, prep.TREASURY_FILENAME]
    remote_by_id: dict[str, Path] = {}
    v4_staging = tmp_path / "drive_v4"
    v4_staging.mkdir()

    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)

    for pq_src in (built_v4.plan_a_path, built_v4.oot_36m_path):
        pq_name = pq_src.name
        meta_name = f"{pq_name}{BUILD_META_SUFFIX}"
        pq_fid = SHARED_PROCESSED_FILES[pq_name]
        meta_fid = SHARED_PROCESSED_FILES[meta_name]

        # Prepare valid v4 artifacts served by the exact same Drive file IDs
        v4_meta = json.loads(get_cache_meta_path(pq_src).read_text(encoding="utf-8"))
        v4_meta["raw_sources"] = {n: SHARED_DATASET_FILES[n] for n in raw_names}
        v4_meta_path = v4_staging / meta_name
        v4_meta_path.write_text(json.dumps(v4_meta, indent=2) + "\n", encoding="utf-8")
        remote_by_id[pq_fid] = pq_src
        remote_by_id[meta_fid] = v4_meta_path

        # Pre-populate data/raw/ with stale v3 Parquet + build_meta under the exact same file IDs
        stale_pq = raw_dir / pq_name
        pd.DataFrame({"id": ["STALE-V3"], "target_default": [0]}).to_parquet(stale_pq, index=False)
        write_cache_meta(stale_pq, gdrive_file_id=pq_fid, source_version=pq_fid)

        stale_meta = raw_dir / meta_name
        stale_meta.write_text(
            json.dumps({**v4_meta, "label_rule_version": "v3", "size_bytes": stale_pq.stat().st_size}),
            encoding="utf-8",
        )
        write_cache_meta(stale_meta, gdrive_file_id=meta_fid, source_version=meta_fid)

    downloaded_fids: list[str] = []

    def fake_gdown(fid: str, dest: Path) -> Path:
        downloaded_fids.append(fid)
        if fid not in remote_by_id:
            raise AssertionError(f"Unexpected download request for file id {fid!r} ({dest})")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(remote_by_id[fid], dest)
        return dest

    monkeypatch.setattr(dl, "_default_gdown_downloader", fake_gdown)

    out_dir = tmp_path / "out"
    summary = build_stage1_parquets(output_dir=out_dir, project_root=tmp_path)

    assert summary.raw_rows_read == 0
    assert set(downloaded_fids) == set(SHARED_PROCESSED_FILES.values())
    assert len(downloaded_fids) == 4

    for pq_name, built_src in (
        ("lendingclub_plan_a.parquet", built_v4.plan_a_path),
        ("lendingclub_oot_36m.parquet", built_v4.oot_36m_path),
    ):
        out_pq = out_dir / pq_name
        pd.testing.assert_frame_equal(pd.read_parquet(out_pq), pd.read_parquet(built_src))
        out_source_meta = get_cache_meta_path(out_pq)
        out_build_meta = out_pq.with_name(f"{pq_name}{BUILD_META_SUFFIX}")
        assert out_source_meta.is_file()
        assert out_build_meta.is_file()
        assert out_source_meta.read_text(encoding="utf-8") == out_build_meta.read_text(encoding="utf-8")
        assert json.loads(out_build_meta.read_text(encoding="utf-8"))["label_rule_version"] == LABEL_RULE_VERSION
        assert (raw_dir / pq_name).stat().st_size == built_src.stat().st_size


def test_shared_parquet_stale_build_meta_skips_parquet_download_and_purges_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import shutil
    import src.data_loader as dl
    import src.preprocessing as prep

    monkeypatch.delenv("LENDINGCLUB_DATA_PATH", raising=False)
    (tmp_path / "src").mkdir()
    (tmp_path / "requirements.txt").write_text("pandas\n")

    loan_paths, treasury_path = _write_synthetic_inputs(tmp_path)
    raw_names = [*prep.RAW_LOAN_FILENAMES, prep.TREASURY_FILENAME]
    raw_sources_by_id = {
        SHARED_DATASET_FILES[prep.RAW_LOAN_FILENAMES[0]]: loan_paths[0],
        SHARED_DATASET_FILES[prep.RAW_LOAN_FILENAMES[1]]: loan_paths[1],
        SHARED_DATASET_FILES[prep.TREASURY_FILENAME]: treasury_path,
    }

    stale_meta_file = tmp_path / "stale_plan_a.build_meta.json"
    stale_meta_file.write_text(
        json.dumps(
            {
                **prep._expected_parquet_meta({n: SHARED_DATASET_FILES[n] for n in raw_names}),
                "label_rule_version": "v1",
                "size_bytes": 12345,
            }
        ),
        encoding="utf-8",
    )

    downloaded_fids: list[str] = []
    parquet_fids = {
        SHARED_PROCESSED_FILES["lendingclub_plan_a.parquet"],
        SHARED_PROCESSED_FILES["lendingclub_oot_36m.parquet"],
    }

    def fake_gdown(fid: str, dest: Path) -> Path:
        downloaded_fids.append(fid)
        assert fid not in parquet_fids, f"Large .parquet {fid} must not be downloaded when build_meta is stale"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if fid == SHARED_PROCESSED_FILES["lendingclub_plan_a.parquet.build_meta.json"]:
            shutil.copyfile(stale_meta_file, dest)
            return dest
        if fid in raw_sources_by_id:
            shutil.copyfile(raw_sources_by_id[fid], dest)
            return dest
        raise AssertionError(f"Unexpected download request for file id {fid!r}")

    monkeypatch.setattr(dl, "_default_gdown_downloader", fake_gdown)

    summary = build_stage1_parquets(output_dir=tmp_path / "out", project_root=tmp_path, chunksize=3)

    assert summary.raw_rows_read > 0
    assert downloaded_fids[0] == SHARED_PROCESSED_FILES["lendingclub_plan_a.parquet.build_meta.json"]
    assert set(downloaded_fids).isdisjoint(parquet_fids)
    raw_meta = tmp_path / "data" / "raw" / "lendingclub_plan_a.parquet.build_meta.json"
    assert not raw_meta.exists()
    assert not get_cache_meta_path(raw_meta).exists()
