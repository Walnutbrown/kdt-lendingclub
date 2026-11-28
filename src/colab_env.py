"""Environment detection and project-root discovery for Colab and local runs."""

from __future__ import annotations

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
