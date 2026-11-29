"""Data path resolution and loading with ID-verified local cache and public gdown download."""

from __future__ import annotations

import importlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import parse_qs, urlparse

import pandas as pd

from src.colab_env import find_project_root

SHARED_GDRIVE_FOLDER_ID = "1YVagLoBJV08AF5SZ2u6N74tg1RMJIIEJ"
SHARED_DATASET_FILES: dict[str, str] = {
    "lending_club_2020_train.csv": "1l_C0yOjuU-QLLNxJCAmFnZ-BjDM8o37g",
    "lending_club_2020_test.csv": "1CGTnUEXVjE2O510XQeIccONkcRVQaLsI",
    "us_treasury_3y_5y_monthly.csv": "19BwGVDSGkIwFbP3IbsKQpgIJhivRHNGe",
}
# Stage-1 Parquet outputs and their build provenance, shared so Colab can skip the raw CSV rebuild.
SHARED_PROCESSED_FILES: dict[str, str] = {
    "lendingclub_plan_a.parquet": "1x9VQLSIRge9DkTjm3NOdCxLjwk2fwqUl",
    "lendingclub_oot_36m.parquet": "1D-A-ix0-MDT8qCLgcUhRCyPk7NcZVJLJ",
    "lendingclub_plan_a.parquet.build_meta.json": "1DZm8CLfT7hoxgePdg-QbFmDV79tHYJRx",
    "lendingclub_oot_36m.parquet.build_meta.json": "1VQQvds2VpvQB-EAhwFHayuDU4qahhqu7",
}

_PLACEHOLDER_VALUES = {
    "",
    "none",
    "null",
    "your_gdrive_file_id",
    "<gdrive_file_id>",
}
_DRIVE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{15,}$")
_META_SUFFIX = ".source_meta.json"


@dataclass(frozen=True)
class DataSourceConfig:
    """Configuration controlling dataset path resolution without Google Drive mounting."""

    filename: str = "lending_club_2020_train.csv"
    gdrive_file_id_or_url: str | None = None
    expected_source_version: str | None = None
    env_var: str = "LENDINGCLUB_DATA_PATH"
    local_raw_dir: Path | None = None
    sample_path: Path | None = None
    allow_sample_fallback: bool = False


@dataclass(frozen=True)
class DataLoadResult:
    """Loaded DataFrame together with explicit source provenance."""

    df: pd.DataFrame
    source_kind: str
    resolved_path: Path
    notes: str


DownloaderFn = Callable[[str, Path], Path]


def get_shared_dataset_config(
    filename: str,
    *,
    local_raw_dir: Path | None = None,
    env_var: str = "LENDINGCLUB_DATA_PATH",
    expected_source_version: str | None = None,
) -> DataSourceConfig:
    """Return a strict DataSourceConfig for one of the official shared Drive datasets."""
    shared = {**SHARED_DATASET_FILES, **SHARED_PROCESSED_FILES}
    if filename not in shared:
        supported = ", ".join(sorted(shared))
        raise KeyError(
            f"Unknown shared dataset {filename!r}. Supported files: {supported}"
        )
    return DataSourceConfig(
        filename=filename,
        gdrive_file_id_or_url=shared[filename],
        expected_source_version=expected_source_version,
        env_var=env_var,
        local_raw_dir=local_raw_dir,
        allow_sample_fallback=False,
    )


def extract_gdrive_file_id(id_or_url: str | None) -> str | None:
    """Parse a Google Drive file ID from a raw ID or sharing URL, or return None."""
    if id_or_url is None:
        return None
    text = id_or_url.strip()
    if text.lower() in _PLACEHOLDER_VALUES:
        return None
    if _DRIVE_ID_RE.match(text):
        return text

    parsed = urlparse(text)
    if parsed.scheme in {"http", "https"} and "drive.google.com" in parsed.netloc:
        match = re.search(r"/file/d/([A-Za-z0-9_-]{15,})", parsed.path)
        if match:
            return match.group(1)
        query_id = parse_qs(parsed.query).get("id", [None])[0]
        if query_id and _DRIVE_ID_RE.match(query_id):
            return query_id

    raise ValueError(f"Unrecognized Google Drive file ID or URL: {id_or_url!r}")


def get_cache_meta_path(data_path: Path) -> Path:
    """Return the sidecar metadata path storing source file ID and size."""
    return data_path.with_name(f"{data_path.name}{_META_SUFFIX}")


def read_cache_meta(data_path: Path) -> dict[str, Any] | None:
    """Read sidecar provenance metadata if present and valid JSON."""
    meta_path = get_cache_meta_path(data_path)
    if not meta_path.is_file():
        return None
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def write_cache_meta(
    data_path: Path,
    *,
    gdrive_file_id: str | None = None,
    source_version: str | None = None,
    folder_id: str | None = SHARED_GDRIVE_FOLDER_ID,
) -> Path:
    """Write sidecar provenance metadata for a cached dataset file."""
    meta_path = get_cache_meta_path(data_path)
    meta = {
        "filename": data_path.name,
        "gdrive_file_id": gdrive_file_id,
        "source_version": source_version or gdrive_file_id,
        "gdrive_folder_id": folder_id,
        "size_bytes": data_path.stat().st_size,
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta_path


def is_cache_valid(data_path: Path, expected_id_or_version: str) -> bool:
    """Return True iff cached file exists and matches expected source ID/version and size."""
    if not data_path.is_file():
        return False
    meta = read_cache_meta(data_path)
    if not meta:
        return False
    recorded_id = meta.get("gdrive_file_id")
    recorded_version = meta.get("source_version")
    recorded_size = meta.get("size_bytes")
    if expected_id_or_version not in {recorded_id, recorded_version}:
        return False
    return recorded_size == data_path.stat().st_size


def _validate_not_html(path: Path) -> None:
    """Reject Google Drive HTML interstitial/error pages saved as data files."""
    head = path.read_bytes()[:256].lstrip().lower()
    if head.startswith(b"<!doctype html") or head.startswith(b"<html"):
        path.unlink(missing_ok=True)
        get_cache_meta_path(path).unlink(missing_ok=True)
        raise RuntimeError(
            "Google Drive returned an HTML page instead of dataset bytes. "
            "Check public sharing permissions or download quota limits."
        )


def _default_gdown_downloader(file_id: str, destination: Path) -> Path:
    """Download a publicly shared Google Drive file using ``gdown``."""
    try:
        gdown = importlib.import_module("gdown")
    except ImportError as exc:
        raise ImportError(
            "gdown is required for public Google Drive download. "
            "Install it with `pip install gdown`."
        ) from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    downloaded = gdown.download(id=file_id, output=str(destination), quiet=False)
    if not downloaded or not destination.exists():
        raise RuntimeError(
            f"gdown failed to download file id={file_id!r} to {destination}."
        )
    _validate_not_html(destination)
    return destination


def resolve_data_path(
    config: DataSourceConfig,
    project_root: Path | None = None,
    downloader: DownloaderFn | None = None,
) -> tuple[Path, str, str]:
    """Resolve dataset file path across env var, ID-verified local cache, gdown, or test sample."""
    root = find_project_root(project_root)
    raw_dir = Path(config.local_raw_dir) if config.local_raw_dir else root / "data" / "raw"
    sample_file = (
        Path(config.sample_path)
        if config.sample_path
        else root / "data" / "sample" / "lendingclub_smoke_sample.csv"
    )
    active_downloader = downloader or _default_gdown_downloader

    # 1. Explicit environment override fails loudly if misconfigured.
    env_override = os.environ.get(config.env_var, "").strip()
    if env_override:
        env_path = Path(env_override).expanduser()
        if not env_path.exists():
            raise FileNotFoundError(
                f"{config.env_var} is set to {env_path}, but that file does not exist."
            )
        return env_path, "env_var", f"Loaded from environment variable {config.env_var}."

    file_id = extract_gdrive_file_id(config.gdrive_file_id_or_url)
    expected_version = config.expected_source_version or file_id
    local_candidate = raw_dir / config.filename

    # 2. Local cache: when a remote file ID or version is specified, verify provenance before reuse.
    stale_cache_detected = False
    if local_candidate.exists():
        if expected_version is None:
            return local_candidate, "local_raw", "Loaded from local raw directory."
        if is_cache_valid(local_candidate, expected_version):
            return (
                local_candidate,
                "local_cache_verified",
                f"Loaded from local cache verified against source ID/version {expected_version}.",
            )
        stale_cache_detected = True
        if file_id is None:
            raise RuntimeError(
                f"Cached file {local_candidate} failed version check for {expected_version!r} "
                "and no Google Drive file ID was provided to refresh it."
            )

    # 3. Public Google Drive link/ID download via gdown (no login / Drive mount required).
    if file_id:
        downloaded_path = active_downloader(file_id, local_candidate)
        _validate_not_html(downloaded_path)
        write_cache_meta(
            downloaded_path,
            gdrive_file_id=file_id,
            source_version=expected_version,
        )
        reason = (
            f"Refreshed stale/unverified cache from shared Google Drive ID {file_id}."
            if stale_cache_detected
            else f"Downloaded from shared Google Drive ID {file_id} without Drive mount."
        )
        return downloaded_path, "gdrive_public_gdown", reason

    # 4. Optional smoke-test sample fallback (explicit opt-in for unit tests only; forbidden in notebooks).
    if config.allow_sample_fallback and sample_file.exists():
        return (
            sample_file,
            "sample_fallback",
            "No real dataset found; loaded synthetic smoke-test sample (allow_sample_fallback=True).",
        )

    raise FileNotFoundError(
        "Dataset not found via any configured source. Checked:\n"
        f"  - env var {config.env_var} (unset)\n"
        f"  - local file {local_candidate}\n"
        f"  - gdrive_file_id_or_url={config.gdrive_file_id_or_url!r}\n"
        f"  - sample fallback enabled={config.allow_sample_fallback}"
    )


def ensure_shared_datasets(
    filenames: Sequence[str] | None = None,
    *,
    project_root: Path | None = None,
    local_raw_dir: Path | None = None,
    downloader: DownloaderFn | None = None,
    expected_versions: dict[str, str] | None = None,
) -> dict[str, tuple[Path, str, str]]:
    """Ensure official shared Drive datasets exist locally with verified file IDs."""
    targets = list(filenames) if filenames is not None else list(SHARED_DATASET_FILES.keys())
    resolved: dict[str, tuple[Path, str, str]] = {}
    for name in targets:
        expected_version = (
            expected_versions[name] if expected_versions and name in expected_versions else None
        )
        cfg = get_shared_dataset_config(
            name,
            local_raw_dir=local_raw_dir,
            expected_source_version=expected_version,
        )
        resolved[name] = resolve_data_path(
            config=cfg,
            project_root=project_root,
            downloader=downloader,
        )
    return resolved


def read_tabular(
    path: Path,
    usecols: list[str] | None = None,
    nrows: int | None = None,
    dtype: dict[str, Any] | str | None = None,
) -> pd.DataFrame:
    """Read a ``.parquet`` or ``.csv``/``.csv.gz`` file with optional column projection."""
    suffixes = [s.lower() for s in path.suffixes]
    if ".parquet" in suffixes:
        df = pd.read_parquet(path, columns=usecols)
        return df.head(nrows) if nrows is not None else df
    if ".csv" in suffixes:
        return pd.read_csv(
            path,
            usecols=usecols,
            nrows=nrows,
            dtype=dtype,
            low_memory=False,
        )
    raise ValueError(f"Unsupported file format for {path}")


def load_dataset(
    config: DataSourceConfig,
    usecols: list[str] | None = None,
    nrows: int | None = None,
    dtype: dict[str, Any] | str | None = None,
    project_root: Path | None = None,
    **resolver_kwargs,
) -> DataLoadResult:
    """Resolve dataset location and load it along with provenance metadata."""
    resolved_path, source_kind, notes = resolve_data_path(
        config=config,
        project_root=project_root,
        **resolver_kwargs,
    )
    df = read_tabular(resolved_path, usecols=usecols, nrows=nrows, dtype=dtype)
    return DataLoadResult(
        df=df,
        source_kind=source_kind,
        resolved_path=resolved_path,
        notes=notes,
    )
