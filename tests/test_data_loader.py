"""Unit tests for simplified no-mount dataset loading and ID-verified caching."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.colab_env import ensure_project_on_sys_path, find_project_root
from src.data_loader import (
    SHARED_DATASET_FILES,
    DataSourceConfig,
    ensure_shared_datasets,
    extract_gdrive_file_id,
    get_cache_meta_path,
    get_shared_dataset_config,
    is_cache_valid,
    load_dataset,
    write_cache_meta,
)


def _make_sample_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["T-1", "T-2"],
            "loan_amnt": [10000, 20000],
            "int_rate": [11.5, 14.2],
        }
    )


def test_extract_gdrive_file_id_formats() -> None:
    sample_id = "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"
    assert extract_gdrive_file_id(sample_id) == sample_id
    assert extract_gdrive_file_id(f"https://drive.google.com/file/d/{sample_id}/view?usp=sharing") == sample_id
    assert extract_gdrive_file_id(f"https://drive.google.com/open?id={sample_id}") == sample_id
    assert extract_gdrive_file_id(f"https://drive.google.com/uc?id={sample_id}&export=download") == sample_id
    assert extract_gdrive_file_id("") is None
    assert extract_gdrive_file_id(None) is None
    assert extract_gdrive_file_id("YOUR_GDRIVE_FILE_ID") is None

    with pytest.raises(ValueError):
        extract_gdrive_file_id("https://example.com/not-a-drive-link")


def test_env_var_takes_precedence_and_fails_loudly_if_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_csv = tmp_path / "override.csv"
    _make_sample_df().to_csv(env_csv, index=False)
    monkeypatch.setenv("LENDINGCLUB_DATA_PATH", str(env_csv))

    cfg = DataSourceConfig(filename="missing.csv", allow_sample_fallback=False)
    result = load_dataset(cfg, project_root=tmp_path)
    assert result.source_kind == "env_var"
    assert result.resolved_path == env_csv
    assert len(result.df) == 2

    monkeypatch.setenv("LENDINGCLUB_DATA_PATH", str(tmp_path / "nonexistent.csv"))
    with pytest.raises(FileNotFoundError):
        load_dataset(cfg, project_root=tmp_path)


def test_verified_local_cache_reused_without_redownload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LENDINGCLUB_DATA_PATH", raising=False)
    (tmp_path / "src").mkdir()
    (tmp_path / "requirements.txt").write_text("pandas\n")
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    pq_path = raw_dir / "accepted.parquet"
    _make_sample_df().to_parquet(pq_path, index=False)

    file_id = "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"
    write_cache_meta(pq_path, gdrive_file_id=file_id)
    assert is_cache_valid(pq_path, file_id) is True

    download_called = False

    def fail_if_downloaded(fid: str, dest: Path) -> Path:
        nonlocal download_called
        download_called = True
        return dest

    cfg = DataSourceConfig(filename="accepted.parquet", gdrive_file_id_or_url=file_id)
    result = load_dataset(
        cfg,
        usecols=["id", "int_rate"],
        project_root=tmp_path,
        downloader=fail_if_downloaded,
    )
    assert download_called is False
    assert result.source_kind == "local_cache_verified"
    assert list(result.df.columns) == ["id", "int_rate"]


def test_stale_or_unverified_cache_triggers_redownload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LENDINGCLUB_DATA_PATH", raising=False)
    (tmp_path / "src").mkdir()
    (tmp_path / "requirements.txt").write_text("pandas\n")
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    csv_path = raw_dir / "lending_club_2020_train.csv"
    pd.DataFrame({"id": ["OLD-1"], "loan_amnt": [5000]}).to_csv(csv_path, index=False)
    write_cache_meta(csv_path, gdrive_file_id="1OldStaleFileId00000000000000000")

    download_calls: list[tuple[str, Path]] = []

    def fake_download(fid: str, dest: Path) -> Path:
        download_calls.append((fid, dest))
        _make_sample_df().to_csv(dest, index=False)
        return dest

    new_id = "1NewFreshFileId11111111111111111"
    cfg = DataSourceConfig(
        filename="lending_club_2020_train.csv",
        gdrive_file_id_or_url=f"https://drive.google.com/file/d/{new_id}/view?usp=sharing",
    )
    result = load_dataset(cfg, project_root=tmp_path, downloader=fake_download)

    assert download_calls == [(new_id, csv_path)]
    assert result.source_kind == "gdrive_public_gdown"
    assert "stale/unverified" in result.notes.lower()
    assert list(result.df["id"]) == ["T-1", "T-2"]
    assert is_cache_valid(csv_path, new_id) is True
    assert get_cache_meta_path(csv_path).is_file()


def test_html_download_is_rejected_and_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LENDINGCLUB_DATA_PATH", raising=False)
    (tmp_path / "src").mkdir()
    (tmp_path / "requirements.txt").write_text("pandas\n")

    def fake_html_download(fid: str, dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("<!DOCTYPE html><html><body>Quota exceeded</body></html>", encoding="utf-8")
        return dest

    cfg = DataSourceConfig(
        filename="us_treasury_3y_5y_monthly.csv",
        gdrive_file_id_or_url="19BwGVDSGkIwFbP3IbsKQpgIJhivRHNGe",
    )
    with pytest.raises(RuntimeError, match="HTML"):
        load_dataset(cfg, project_root=tmp_path, downloader=fake_html_download)
    assert not (tmp_path / "data" / "raw" / "us_treasury_3y_5y_monthly.csv").exists()


def test_ensure_shared_datasets_downloads_and_caches_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LENDINGCLUB_DATA_PATH", raising=False)
    (tmp_path / "src").mkdir()
    (tmp_path / "requirements.txt").write_text("pandas\n")

    calls: list[str] = []

    def fake_download(fid: str, dest: Path) -> Path:
        calls.append(fid)
        dest.parent.mkdir(parents=True, exist_ok=True)
        _make_sample_df().to_csv(dest, index=False)
        return dest

    first = ensure_shared_datasets(project_root=tmp_path, downloader=fake_download)
    assert len(calls) == len(SHARED_DATASET_FILES)
    assert all(kind == "gdrive_public_gdown" for _, kind, _ in first.values())

    second = ensure_shared_datasets(project_root=tmp_path, downloader=fake_download)
    assert len(calls) == len(SHARED_DATASET_FILES)
    assert all(kind == "local_cache_verified" for _, kind, _ in second.values())

    with pytest.raises(KeyError):
        get_shared_dataset_config("unknown_file.csv")


def test_ensure_shared_datasets_refreshes_same_file_id_when_expected_version_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LENDINGCLUB_DATA_PATH", raising=False)
    (tmp_path / "src").mkdir()
    (tmp_path / "requirements.txt").write_text("pandas\n")

    target = "us_treasury_3y_5y_monthly.csv"
    expected_fid = SHARED_DATASET_FILES[target]
    payload_version = {"v": 1}
    download_calls: list[str] = []

    def fake_download(fid: str, dest: Path) -> Path:
        download_calls.append(fid)
        dest.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"id": [f"ver-{payload_version['v']}"]}).to_csv(dest, index=False)
        return dest

    v1_res = ensure_shared_datasets(
        [target],
        project_root=tmp_path,
        downloader=fake_download,
        expected_versions={target: f"{expected_fid}@v1"},
    )
    assert v1_res[target][1] == "gdrive_public_gdown"
    assert download_calls == [expected_fid]

    v1_cached = ensure_shared_datasets(
        [target],
        project_root=tmp_path,
        downloader=fake_download,
        expected_versions={target: f"{expected_fid}@v1"},
    )
    assert v1_cached[target][1] == "local_cache_verified"
    assert download_calls == [expected_fid]

    payload_version["v"] = 2
    v2_res = ensure_shared_datasets(
        [target],
        project_root=tmp_path,
        downloader=fake_download,
        expected_versions={target: f"{expected_fid}@v2"},
    )
    assert v2_res[target][1] == "gdrive_public_gdown"
    assert "stale/unverified" in v2_res[target][2].lower()
    assert download_calls == [expected_fid, expected_fid]
    assert pd.read_csv(v2_res[target][0])["id"].tolist() == ["ver-2"]


def test_sample_fallback_requires_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LENDINGCLUB_DATA_PATH", raising=False)
    repo_root = find_project_root(Path(__file__).resolve())
    ensure_project_on_sys_path(repo_root)

    strict_cfg = DataSourceConfig(filename="does_not_exist.parquet", allow_sample_fallback=False)
    with pytest.raises(FileNotFoundError):
        load_dataset(strict_cfg, project_root=repo_root)

    smoke_cfg = DataSourceConfig(filename="does_not_exist.parquet", allow_sample_fallback=True)
    smoke_res = load_dataset(smoke_cfg, project_root=repo_root)
    assert smoke_res.source_kind == "sample_fallback"
    assert len(smoke_res.df) == 10
