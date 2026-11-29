"""Regression tests for Colab module-cache purging and notebook bootstrap guards."""

from __future__ import annotations

import ast
import importlib
import json
import sys
from pathlib import Path

import pytest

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
    assert len(nb_paths) >= 4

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
    assert len(nb_paths) >= 4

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


def test_nb01_contract_guards_match_stage2():
    nb_path = REPO_ROOT / "notebooks" / "01_eda_and_data_audit.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    required_contract_names = {
        "ORIGINATION_UNINTRODUCED_COLS",
        "ORIGINATION_STAGE1_DROP_CANDIDATES",
        "ORIGINATION_STATELESS_MERGE_COLS",
        "LC_PRICING_COLS",
    }

    # Cell 1: imports all Stage-2 contract constants from src.data_audit
    cell1_src = "".join(nb["cells"][1]["source"])
    cell1_tree = ast.parse(cell1_src, filename="01#cell1")
    imported_from_audit = {
        alias.name
        for node in ast.walk(cell1_tree)
        if isinstance(node, ast.ImportFrom) and node.module == "src.data_audit"
        for alias in node.names
    }
    assert required_contract_names.issubset(imported_from_audit)

    # Cell 13: asserts every contract constant count in schema_df
    cell13_src = "".join(nb["cells"][13]["source"])
    cell13_tree = ast.parse(cell13_src, filename="01#cell13")
    asserted_names_13 = {
        node.id
        for stmt in ast.walk(cell13_tree)
        if isinstance(stmt, ast.Assert)
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name)
    }
    assert required_contract_names.issubset(asserted_names_13)

    # Cell 17: inspects all allowed_cols (numeric + non-numeric) against ORIGINATION_UNINTRODUCED_COLS
    cell17_src = "".join(nb["cells"][17]["source"])
    cell17_tree = ast.parse(cell17_src, filename="01#cell17")
    assert_names_17 = {
        node.id
        for stmt in ast.walk(cell17_tree)
        if isinstance(stmt, ast.Assert)
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name)
    }
    all_names_17 = {node.id for node in ast.walk(cell17_tree) if isinstance(node, ast.Name)}
    assert "allowed_cols" in all_names_17
    assert "ORIGINATION_UNINTRODUCED_COLS" in assert_names_17

    # No stale "비예측 4개" wording anywhere in notebook 01
    for idx, cell in enumerate(nb["cells"]):
        cell_text = "".join(cell["source"])
        assert "비예측 4개" not in cell_text, f"Stale '비예측 4개' found in 01 cell {idx}"

    # Cell 22: installment_to_monthly_inc is explicitly marked as excluded ('제외')
    cell22_src = "".join(nb["cells"][22]["source"])
    cell22_tree = ast.parse(cell22_src, filename="01#cell22")
    installment_dicts = [
        node
        for node in ast.walk(cell22_tree)
        if isinstance(node, ast.Dict)
        and any(
            isinstance(v, ast.Constant) and v.value == "installment_to_monthly_inc"
            for v in node.values
        )
    ]
    assert installment_dicts, "Cell 22 missing installment_to_monthly_inc entry"
    status_values = [
        v.value
        for d in installment_dicts
        for k, v in zip(d.keys, d.values)
        if isinstance(k, ast.Constant) and k.value == "status" and isinstance(v, ast.Constant)
    ]
    assert status_values and any("제외" in str(s) for s in status_values)


def test_nb03b_uses_lc_pricing_and_isolated_model_dir():
    nb_path = REPO_ROOT / "notebooks" / "03b_modeling_with_lc_pricing.ipynb"
    if not nb_path.is_file():
        pytest.skip("Optional Track B notebook 03b not present")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    code_sources: list[str] = []
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        assert cell.get("outputs", []) == [], f"03b cell {idx} must have empty outputs"
        assert cell.get("execution_count") is None, f"03b cell {idx} must have execution_count=None"
        src = "".join(cell["source"])
        ast.parse(src, filename=f"{nb_path.name}#cell{idx}")
        code_sources.append(src)

    # Cell 1 purges src cache before any src.* import
    cell1_src = "".join(nb["cells"][1]["source"])
    cell1_tree = ast.parse(cell1_src, filename="03b#cell1")
    del_lines = [
        node.lineno
        for node in ast.walk(cell1_tree)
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
    src_import_lines = [
        node.lineno
        for node in ast.walk(cell1_tree)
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
    assert del_lines and src_import_lines and min(del_lines) < min(src_import_lines)

    full_code = "\n".join(code_sources)
    full_tree = ast.parse(full_code, filename="03b#all")

    # Sets INCLUDE_LC_PRICING = True
    has_pricing_flag = any(
        isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "INCLUDE_LC_PRICING" for t in node.targets)
        and isinstance(node.value, ast.Constant)
        and node.value.value is True
        for node in ast.walk(full_tree)
    )
    assert has_pricing_flag, "03b must set INCLUDE_LC_PRICING = True"

    # Passes include_lc_pricing=INCLUDE_LC_PRICING to build_model_frame, run_cv, fit_final_policy, evaluate_frozen_policy
    calls_with_kw: dict[str, bool] = {
        fn: False for fn in ("build_model_frame", "run_cv", "fit_final_policy", "evaluate_frozen_policy")
    }
    for node in ast.walk(full_tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in calls_with_kw:
            for kw in node.keywords:
                if (
                    kw.arg == "include_lc_pricing"
                    and isinstance(kw.value, ast.Name)
                    and kw.value.id == "INCLUDE_LC_PRICING"
                ):
                    calls_with_kw[node.func.id] = True
    assert all(calls_with_kw.values()), f"Missing include_lc_pricing=INCLUDE_LC_PRICING in calls: {calls_with_kw}"

    # Saves under "lc_pricing" subdir
    save_calls = [
        node
        for node in ast.walk(full_tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "save_final_policy"
    ]
    assert save_calls, "03b missing save_final_policy call"
    assert any(
        isinstance(c, ast.Constant) and c.value == "lc_pricing"
        for call in save_calls
        for c in ast.walk(call)
    ), "03b save_final_policy must save under 'lc_pricing' subdirectory"

