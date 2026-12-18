"""AST import-hygiene guard ensuring cross-package imports only depend on contracts/."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STRICT_ISOLATED_PACKAGES = (
    "contracts",
    "spatial_cortex",
    "motor_policy",
    "orchestrator",
    "executive",
    "body_client",
    "memory",
)
# Only the unified composition root orchestrator/main.py may wire sibling packages.
COMPOSITION_ROOTS = {("orchestrator", "main.py")}
ALL_PROJECT_PACKAGES = (
    "contracts",
    "spatial_cortex",
    "motor_policy",
    "orchestrator",
    "mock_env",
    "dashboard",
    "executive",
    "body_client",
    "memory",
)


def test_strict_cross_package_import_isolation() -> None:
    """Core packages may only import stdlib, third-party libs, themselves, or contracts/."""
    for pkg in STRICT_ISOLATED_PACKAGES:
        pkg_dir = ROOT / pkg
        for py_file in pkg_dir.glob("*.py"):
            if (pkg, py_file.name) in COMPOSITION_ROOTS:
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                imported_top = None
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        imported_top = alias.name.split(".")[0]
                        _assert_allowed(pkg, py_file.name, imported_top)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported_top = node.module.split(".")[0]
                    _assert_allowed(pkg, py_file.name, imported_top)


def _assert_allowed(current_pkg: str, filename: str, imported_top: str) -> None:
    if imported_top in ALL_PROJECT_PACKAGES and imported_top not in (current_pkg, "contracts"):
        raise AssertionError(
            f"{current_pkg}/{filename} violates contract-first rule by importing '{imported_top}'"
        )
