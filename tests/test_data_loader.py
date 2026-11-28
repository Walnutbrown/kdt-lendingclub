"""Unit tests for Colab/local environment resolution and dataset fallback logic."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.colab_env import ensure_project_on_sys_path, find_project_root
from src.data_loader import DataSourceConfig, extract_gdrive_file_id, load_dataset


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

    cfg = DataSourceConfig(filename="missing.csv", allow_sample_fallback=True)
    result = load_dataset(cfg, project_root=tmp_path)
    assert result.source_kind == "env_var"
    assert result.resolved_path == env_csv
    assert len(result.df) == 2

    monkeypatch.setenv("LENDINGCLUB_DATA_PATH", str(tmp_path / "nonexistent.csv"))
    with pytest.raises(FileNotFoundError):
        load_dataset(cfg, project_root=tmp_path)


def test_local_raw_cache_precedence_and_parquet_projection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LENDINGCLUB_DATA_PATH", raising=False)
    (tmp_path / "src").mkdir()
    (tmp_path / "requirements.txt").write_text("pandas\n")
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    pq_path = raw_dir / "accepted.parquet"
    _make_sample_df().to_parquet(pq_path, index=False)

    cfg = DataSourceConfig(filename="accepted.parquet", gdrive_file_id_or_url="1AbCdEfGhIjKlMnOpQrStUvWxYz012345")
    result = load_dataset(cfg, usecols=["id", "int_rate"], project_root=tmp_path)
    assert result.source_kind == "local_raw"
    assert list(result.df.columns) == ["id", "int_rate"]


def test_non_owner_skips_drive_mount_and_falls_back_to_gdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LENDINGCLUB_DATA_PATH", raising=False)
    (tmp_path / "src").mkdir()
    (tmp_path / "requirements.txt").write_text("pandas\n")

    mount_called = False
    download_calls: list[tuple[str, Path]] = []

    def fake_mount() -> bool:
        nonlocal mount_called
        mount_called = True
        return True

    def fake_download(file_id: str, dest: Path) -> Path:
        download_calls.append((file_id, dest))
        dest.parent.mkdir(parents=True, exist_ok=True)
        _make_sample_df().to_parquet(dest, index=False)
        return dest

    sample_id = "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"
    cfg = DataSourceConfig(
        filename="accepted.parquet",
        drive_path="/content/drive/MyDrive/kdt-lendingclub/accepted.parquet",
        gdrive_file_id_or_url=f"https://drive.google.com/file/d/{sample_id}/view?usp=sharing",
        use_my_drive=False,
    )
    result = load_dataset(
        cfg,
        project_root=tmp_path,
        downloader=fake_download,
        drive_mounter=fake_mount,
        colab_checker=lambda: True,
        mounted_checker=lambda: False,
    )
    assert mount_called is False
    assert download_calls == [(sample_id, tmp_path / "data" / "raw" / "accepted.parquet")]
    assert result.source_kind == "gdrive_public_gdown"
    assert result.df.shape == (2, 3)


def test_owner_already_mounted_or_opted_in_uses_drive_without_gdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LENDINGCLUB_DATA_PATH", raising=False)
    (tmp_path / "src").mkdir()
    (tmp_path / "requirements.txt").write_text("pandas\n")
    drive_file = tmp_path / "MyDrive" / "accepted.csv"
    drive_file.parent.mkdir(parents=True)
    _make_sample_df().to_csv(drive_file, index=False)

    download_called = False

    def fail_if_downloaded(file_id: str, dest: Path) -> Path:
        nonlocal download_called
        download_called = True
        return dest

    cfg = DataSourceConfig(
        filename="accepted.csv",
        drive_path=drive_file,
        gdrive_file_id_or_url="1AbCdEfGhIjKlMnOpQrStUvWxYz012345",
        use_my_drive=True,
    )
    result = load_dataset(
        cfg,
        project_root=tmp_path,
        downloader=fail_if_downloaded,
        drive_mounter=lambda: True,
        colab_checker=lambda: True,
        mounted_checker=lambda: True,
    )
    assert download_called is False
    assert result.source_kind == "google_drive_mount"
    assert result.resolved_path == drive_file


def test_sample_fallback_requires_explicit_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
