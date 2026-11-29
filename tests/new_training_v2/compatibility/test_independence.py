"""Structural independence from the legacy training implementation.

The mandate is that the new pipeline must not import, subclass, copy or shell out
to ``frigate_learn.training``. That is a property of the source tree, so it is
tested against the source tree rather than against runtime behaviour: an import
added later is caught here even if no test happens to exercise that code path.

The shared-dependency allowlist is read from ``new_training.SHARED_DEPENDENCIES``
so the audited surface is declared in exactly one place.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import new_training

REPO_ROOT = Path(__file__).resolve().parents[3]
PACKAGE = REPO_ROOT / "new_training"
FORBIDDEN_PREFIXES = (
    "frigate_learn.training",
    "frigate_learn.training.",
)


def _python_files() -> list[Path]:
    return sorted(PACKAGE.rglob("*.py"))


def _imported_modules(tree: ast.AST) -> list[str]:
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                continue
            if node.module:
                found.append(node.module)
                found.extend(f"{node.module}.{alias.name}" for alias in node.names)
    return found


def test_package_has_python_files():
    assert _python_files(), "new_training package is empty"


@pytest.mark.parametrize("path", _python_files(), ids=lambda p: p.name)
def test_no_legacy_training_import(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    offenders = [
        module
        for module in _imported_modules(tree)
        if any(module == prefix.rstrip(".") or module.startswith(prefix) for prefix in FORBIDDEN_PREFIXES)
    ]
    assert not offenders, f"{path.relative_to(REPO_ROOT)} imports legacy training: {offenders}"


@pytest.mark.parametrize("path", _python_files(), ids=lambda p: p.name)
def test_no_subprocess_of_legacy_trainer(path: Path):
    source = path.read_text(encoding="utf-8")
    assert "frigate-learn train" not in source or "train-v2" in source
    assert "training.trainer" not in source


@pytest.mark.parametrize("path", _python_files(), ids=lambda p: p.name)
def test_no_dynamic_import_of_legacy_training(path: Path):
    source = path.read_text(encoding="utf-8")
    for needle in ("import_module", "__import__"):
        if needle in source:
            assert "frigate_learn.training" not in source, (
                f"{path.relative_to(REPO_ROOT)} dynamically imports legacy training"
            )


def test_shared_dependency_allowlist_is_declared():
    assert new_training.SHARED_DEPENDENCIES
    for name, reason in new_training.SHARED_DEPENDENCIES.items():
        assert name.startswith("frigate_learn.")
        assert reason.strip()


@pytest.mark.parametrize("path", _python_files(), ids=lambda p: p.name)
def test_every_shared_dependency_is_allowlisted(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    allowed = set(new_training.SHARED_DEPENDENCIES)
    used = {
        module
        for module in _imported_modules(tree)
        if module.startswith("frigate_learn")
    }
    undeclared = sorted(
        module
        for module in used
        if module != "frigate_learn"
        and not any(module == entry or module.startswith(f"{entry}.") for entry in allowed)
    )
    assert not undeclared, (
        f"{path.relative_to(REPO_ROOT)} uses undeclared frigate_learn modules: "
        f"{undeclared}. Add them to new_training.SHARED_DEPENDENCIES with a reason."
    )


def test_no_inline_comments_in_new_package():
    """The repo's convention: no inline comments, docstrings only."""
    offenders: list[str] = []
    for path in _python_files():
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") and not stripped.startswith("#!"):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {stripped[:60]}")
    assert not offenders, "inline comments found:\n" + "\n".join(offenders)
