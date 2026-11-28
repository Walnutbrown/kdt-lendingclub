"""Data path resolution and loading with owner-Drive to public-gdown fallback."""

from __future__ import annotations

import importlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs, urlparse

import pandas as pd

from src.colab_env import (
    find_project_root,
    is_colab,
    is_drive_mounted,
    mount_google_drive,
)

_PLACEHOLDER_VALUES = {
    "",
    "none",
    "null",
    "your_gdrive_file_id",
    "<gdrive_file_id>",
}
_DRIVE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{15,}$")


@dataclass(frozen=True)
class DataSourceConfig:
    """Configuration controlling multi-environment dataset path resolution."""

    filename: str = "accepted.parquet"
    drive_path: str | Path | None = None
    gdrive_file_id_or_url: str | None = None
    use_my_drive: bool = False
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


def _default_gdown_downloader(file_id: str, destination: Path) -> Path:
    """Download a publicly shared Google Drive file using ``gdown``."""
    try:
        gdown = importlib.import_module("gdown")
    except ImportError as exc:
        raise ImportError(
            "gdown is required for public Google Drive fallback. "
            "Install it with `pip install gdown`."
        ) from exc

    destination.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://drive.google.com/uc?id={file_id}"
    downloaded = gdown.download(url=url, output=str(destination), quiet=False, fuzzy=True)
    if not downloaded or not destination.exists():
        raise RuntimeError(
            f"gdown failed to download file id={file_id!r} to {destination}."
        )
    return destination


def _try_resolve_drive_path(
    drive_path: Path,
    use_my_drive: bool,
    drive_mounter: Callable[[], bool],
    colab_checker: Callable[[], bool],
    mounted_checker: Callable[[], bool],
) -> Path | None:
    """Return ``drive_path`` only if Drive is already mounted or explicitly requested."""
    if mounted_checker():
        return drive_path if drive_path.exists() else None
    if colab_checker() and use_my_drive:
        if drive_mounter() and drive_path.exists():
            return drive_path
    return None


def resolve_data_path(
    config: DataSourceConfig,
    project_root: Path | None = None,
    downloader: DownloaderFn | None = None,
    drive_mounter: Callable[[], bool] | None = None,
    colab_checker: Callable[[], bool] | None = None,
    mounted_checker: Callable[[], bool] | None = None,
) -> tuple[Path, str, str]:
    """Resolve dataset file path across env var, local cache, owner Drive, gdown, or sample."""
    root = find_project_root(project_root)
    raw_dir = Path(config.local_raw_dir) if config.local_raw_dir else root / "data" / "raw"
    sample_file = (
        Path(config.sample_path)
        if config.sample_path
        else root / "data" / "sample" / "lendingclub_smoke_sample.csv"
    )
    active_colab = colab_checker or is_colab
    active_mounted = mounted_checker or is_drive_mounted
    active_mounter = drive_mounter or mount_google_drive
    active_downloader = downloader or _default_gdown_downloader

    # 1. Explicit environment override fails loudly if misconfigured instead of falling back silently.
    env_override = os.environ.get(config.env_var, "").strip()
    if env_override:
        env_path = Path(env_override).expanduser()
        if not env_path.exists():
            raise FileNotFoundError(
                f"{config.env_var} is set to {env_path}, but that file does not exist."
            )
        return env_path, "env_var", f"Loaded from environment variable {config.env_var}."

    # 2. Local raw cache (or previously downloaded Colab file).
    local_candidate = raw_dir / config.filename
    if local_candidate.exists():
        return local_candidate, "local_raw", "Loaded from local raw directory."

    # 3. Owner Google Drive path (only mounts Drive if explicitly enabled; otherwise zero-prompt fallback).
    if config.drive_path:
        resolved_drive = _try_resolve_drive_path(
            drive_path=Path(config.drive_path),
            use_my_drive=config.use_my_drive,
            drive_mounter=active_mounter,
            colab_checker=active_colab,
            mounted_checker=active_mounted,
        )
        if resolved_drive is not None:
            return resolved_drive, "google_drive_mount", "Loaded from mounted Google Drive."

    # 4. Public Google Drive link/ID fallback via gdown (no OAuth / Drive mount required).
    file_id = extract_gdrive_file_id(config.gdrive_file_id_or_url)
    if file_id:
        downloaded_path = active_downloader(file_id, local_candidate)
        return (
            downloaded_path,
            "gdrive_public_gdown",
            f"Downloaded from shared Google Drive ID {file_id} without mounting Drive.",
        )

    # 5. Optional smoke-test sample fallback (must be explicitly enabled by caller).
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
        f"  - drive_path={config.drive_path} (use_my_drive={config.use_my_drive})\n"
        f"  - gdrive_file_id_or_url={config.gdrive_file_id_or_url!r}\n"
        f"  - sample fallback enabled={config.allow_sample_fallback}"
    )


def read_tabular(path: Path, usecols: list[str] | None = None) -> pd.DataFrame:
    """Read a ``.parquet`` or ``.csv``/``.csv.gz`` file with optional column projection."""
    suffixes = [s.lower() for s in path.suffixes]
    if ".parquet" in suffixes:
        return pd.read_parquet(path, columns=usecols)
    if ".csv" in suffixes:
        return pd.read_csv(path, usecols=usecols, low_memory=False)
    raise ValueError(f"Unsupported file format for {path}")


def load_dataset(
    config: DataSourceConfig,
    usecols: list[str] | None = None,
    project_root: Path | None = None,
    **resolver_kwargs,
) -> DataLoadResult:
    """Resolve dataset location and load it along with provenance metadata."""
    resolved_path, source_kind, notes = resolve_data_path(
        config=config,
        project_root=project_root,
        **resolver_kwargs,
    )
    df = read_tabular(resolved_path, usecols=usecols)
    return DataLoadResult(
        df=df,
        source_kind=source_kind,
        resolved_path=resolved_path,
        notes=notes,
    )
