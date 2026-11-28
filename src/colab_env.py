"""Environment detection, project-root discovery, and optional Google Drive mounting."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path


def is_colab() -> bool:
    """Return True when executing inside a Google Colab kernel."""
    return "google.colab" in sys.modules


def find_project_root(start: Path | None = None) -> Path:
    """Locate repository root by walking upward for a directory containing ``src/``."""
    origin = (start or Path.cwd()).resolve()
    for candidate in (origin, *origin.parents):
        if (candidate / "src").is_dir() and (
            (candidate / ".git").exists() or (candidate / "requirements.txt").is_file()
        ):
            return candidate
    return origin


def ensure_project_on_sys_path(project_root: Path | None = None) -> Path:
    """Add the resolved project root to ``sys.path`` if absent and return it."""
    root = find_project_root(project_root)
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def is_drive_mounted(mount_point: str | Path = "/content/drive") -> bool:
    """Return True when Google Drive ``MyDrive`` is already mounted at ``mount_point``."""
    return (Path(mount_point) / "MyDrive").exists()


def mount_google_drive(
    mount_point: str | Path = "/content/drive",
    force_remount: bool = False,
) -> bool:
    """Mount Google Drive in Colab when explicitly requested; return mount success."""
    if not is_colab():
        return False
    if is_drive_mounted(mount_point) and not force_remount:
        return True
    drive_mod = importlib.import_module("google.colab.drive")
    drive_mod.mount(str(mount_point), force_remount=force_remount)
    return is_drive_mounted(mount_point)
