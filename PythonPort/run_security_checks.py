"""Enforce repository-specific Python source security invariants locally.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import ast
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

PYTHON_ROOT = Path(__file__).resolve().parent
SOURCE_ROOTS = (
    *sorted((PYTHON_ROOT / "packages").glob("*/src")),
    PYTHON_ROOT / "tooling",
    PYTHON_ROOT / "apps" / "designopt-xray" / "src",
)
ROOT_SCRIPTS = (
    "noxfile.py",
    "prepare_release.py",
    "publish_qualified_artifacts.py",
    "run_all_tests.py",
    "run_local_quality_checks.py",
    "run_performance_checks.py",
    "run_pre_release_checks.py",
    "run_security_checks.py",
)
FORBIDDEN_CALLS = frozenset(
    {
        "eval",
        "exec",
        "marshal.load",
        "marshal.loads",
        "pickle.load",
        "pickle.loads",
        "yaml.load",
    }
)
SECRET_NAMES = frozenset(
    {
        "api_key",
        "apikey",
        "access_token",
        "auth_token",
        "password",
        "passwd",
        "private_key",
        "secret",
        "secret_key",
    }
)


def _call_name(function: ast.expr) -> str:
    """Return the dotted static name of one call target when it is knowable.

    Parameters
    ----------
    function : ast.expr
        Parsed call target expression.

    Returns
    -------
    str
        Dotted name, or an empty string for dynamic targets.
    """

    if isinstance(function, ast.Name):
        return function.id
    if isinstance(function, ast.Attribute):
        owner = _call_name(function.value)
        return f"{owner}.{function.attr}" if owner else function.attr
    return ""


def _assignment_names(target: ast.expr) -> tuple[str, ...]:
    """Return simple names bound by an assignment target.

    Parameters
    ----------
    target : ast.expr
        Assignment target, including tuple/list destructuring.

    Returns
    -------
    tuple of str
        Statically named bindings.
    """

    if isinstance(target, ast.Name):
        return (target.id,)
    if isinstance(target, (ast.Tuple, ast.List)):
        return tuple(name for child in target.elts for name in _assignment_names(child))
    return ()


def _literal_secret_errors(node: ast.AST, path: Path) -> list[str]:
    """Return hard-coded credential diagnostics for one assignment node.

    Parameters
    ----------
    node : ast.AST
        Candidate assignment statement.
    path : pathlib.Path
        Source path used in diagnostics.

    Returns
    -------
    list of str
        Credential assignment errors.
    """

    value: ast.expr | None
    if isinstance(node, ast.Assign):
        names = tuple(name for target in node.targets for name in _assignment_names(target))
        value = node.value
    elif isinstance(node, ast.AnnAssign):
        names = _assignment_names(node.target)
        value = node.value
    else:
        return []
    if not isinstance(value, ast.Constant) or not isinstance(value.value, str) or not value.value:
        return []
    return [
        f"{path}:{node.lineno}: hard-coded value assigned to credential-like name {name!r}"
        for name in names
        if name.casefold() in SECRET_NAMES
    ]


def source_security_errors(source: str, path: Path = Path("<memory>")) -> list[str]:
    """Return unsafe-call and embedded-credential findings for Python source.

    Parameters
    ----------
    source : str
        Python source text to inspect.
    path : pathlib.Path, optional
        Display path used in findings.

    Returns
    -------
    list of str
        Stable human-readable findings; empty when policy passes.
    """

    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as error:
        return [f"{path}:{error.lineno or 0}: source could not be parsed: {error.msg}"]
    errors: list[str] = []
    for node in ast.walk(tree):
        errors.extend(_literal_secret_errors(node, path))
        if not isinstance(node, ast.Call):
            continue
        name = _call_name(node.func)
        if name in FORBIDDEN_CALLS:
            errors.append(f"{path}:{node.lineno}: forbidden dynamic/deserialization call {name}")
        if name.startswith("subprocess.") and any(
            keyword.arg == "shell"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is True
            for keyword in node.keywords
        ):
            errors.append(f"{path}:{node.lineno}: subprocess shell=True is forbidden")
    return errors


def _source_files() -> Iterable[Path]:
    """Yield every production and local-qualification Python source in policy scope.

    Yields
    ------
    pathlib.Path
        Unique source files in deterministic order.
    """

    files = {
        *(path for root in SOURCE_ROOTS for path in root.rglob("*.py")),
        *(PYTHON_ROOT / name for name in ROOT_SCRIPTS),
    }
    yield from sorted(files)


def main(argv: Sequence[str] | None = None) -> int:
    """Scan the production Python boundary and return a shell-friendly status.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Arguments without the executable name. Only ``--help`` is accepted.

    Returns
    -------
    int
        Zero when every source passes, otherwise one.
    """

    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    errors = [
        error
        for path in _source_files()
        for error in source_security_errors(path.read_text(encoding="utf-8"), path)
    ]
    for error in errors:
        print(f"FAIL {error}", file=sys.stderr)
    if errors:
        return 1
    print("Production Python source security policy passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
