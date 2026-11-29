"""Regression tests for Colab module-cache purging and notebook bootstrap guards."""

from __future__ import annotations

import ast
import importlib
import json
import sys
from pathlib import Path

from src.colab_env import clear_src_module_cache

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_clear_src_module_cache_reloads_updated_symbol(tmp_path, monkeypatch):
    pkg_dir = tmp_path / "dummy_src"
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    mod_file = pkg_dir / "mod.py"
    mod_file.write_text("ORIGINAL_VAL = 1\n", encoding="utf-8")

    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()

    try:
        mod = importlib.import_module("dummy_src.mod")
        assert mod.ORIGINAL_VAL == 1
        assert not hasattr(mod, "LC_PRICING_COLS")

        mod_file.write_text(
            'ORIGINAL_VAL = 1\nLC_PRICING_COLS = {"grade": "test"}\n',
            encoding="utf-8",
        )

        # Without purging sys.modules, re-importing returns the stale cached module.
        stale_mod = importlib.import_module("dummy_src.mod")
        assert not hasattr(stale_mod, "LC_PRICING_COLS")

        removed = clear_src_module_cache("dummy_src")
        assert removed == ["dummy_src", "dummy_src.mod"]

        fresh_mod = importlib.import_module("dummy_src.mod")
        assert fresh_mod.LC_PRICING_COLS == {"grade": "test"}
    finally:
        for name in [m for m in list(sys.modules) if m == "dummy_src" or m.startswith("dummy_src.")]:
            del sys.modules[name]
        importlib.invalidate_caches()


def test_notebooks_purge_src_cache_before_src_imports():
    nb_paths = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
    assert len(nb_paths) == 4

    for nb_path in nb_paths:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cell1 = nb["cells"][1]
        assert cell1["cell_type"] == "code", f"{nb_path.name} cell 1 is not a code cell"
        source = "".join(cell1["source"])
        tree = ast.parse(source, filename=str(nb_path))

        has_importlib = any(
            isinstance(node, ast.Import) and any(a.name == "importlib" for a in node.names)
            for node in ast.walk(tree)
        )
        assert has_importlib, f"{nb_path.name} cell 1 missing 'import importlib'"

        del_lines = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Delete)
            and any(
                isinstance(t, ast.Subscript)
                and isinstance(t.value, ast.Attribute)
                and isinstance(t.value.value, ast.Name)
                and t.value.value.id == "sys"
                and t.value.attr == "modules"
                for t in node.targets
            )
        ]
        invalidate_lines = [
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "importlib"
            and node.func.attr == "invalidate_caches"
        ]
        src_import_lines = [
            node.lineno
            for node in ast.walk(tree)
            if (
                isinstance(node, ast.ImportFrom)
                and node.module is not None
                and (node.module == "src" or node.module.startswith("src."))
            )
            or (
                isinstance(node, ast.Import)
                and any(a.name == "src" or a.name.startswith("src.") for a in node.names)
            )
        ]

        assert del_lines, f"{nb_path.name} cell 1 missing sys.modules purge"
        assert invalidate_lines, f"{nb_path.name} cell 1 missing importlib.invalidate_caches()"
        assert src_import_lines, f"{nb_path.name} cell 1 missing src.* import"
        assert "src." in source and 'm == "src"' in source
        assert "GIT_SHA=" in source, f"{nb_path.name} cell 1 missing GIT_SHA print"

        first_src_import = min(src_import_lines)
        assert min(del_lines) < first_src_import, (
            f"{nb_path.name}: sys.modules purge must precede first src import"
        )
        assert min(invalidate_lines) < first_src_import, (
            f"{nb_path.name}: importlib.invalidate_caches() must precede first src import"
        )


def test_notebooks_src_imports_exist():
    nb_paths = sorted((REPO_ROOT / "notebooks").glob("*.ipynb"))
    assert len(nb_paths) == 4

    for nb_path in nb_paths:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for cell_idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            tree = ast.parse(source, filename=f"{nb_path.name}#cell{cell_idx}")
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module is not None
                    and (node.module == "src" or node.module.startswith("src."))
                ):
                    mod = importlib.import_module(node.module)
                    for alias in node.names:
                        assert hasattr(mod, alias.name), (
                            f"{nb_path.name} cell {cell_idx}: {node.module}.{alias.name} does not exist"
                        )
