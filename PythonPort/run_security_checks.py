"""Check Python source for unsafe calls and embedded credentials.

Apply repository-specific syntax rules locally. Other qualification sessions provide
dependency
and static-analysis checks.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import argparse
import ast
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path

from tooling.workspace import discover_workspace

PYTHON_ROOT = Path(__file__).resolve().parent
SOURCE_ROOTS = (
    *(
        project.root / "src"
        for project in discover_workspace(PYTHON_ROOT)
        if (project.root / "src").is_dir()
    ),
    PYTHON_ROOT / "tooling",
    PYTHON_ROOT / "policy",
)
ROOT_SCRIPTS = tuple(path.name for path in sorted(PYTHON_ROOT.glob("*.py")))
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
    """Return the statically known dotted name of a call target.

    Parameters
    ----------
    function : ast.expr
        Parsed call target expression.

    Returns
    -------
    str
        Dotted name, or an empty string for dynamic targets.

    Notes
    -----
    Walk name and attribute expressions. Dynamic expressions have no reliable static
    call name.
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
        Assignment target, including tuple or list unpacking.

    Returns
    -------
    tuple of str
        Statically named bindings.

    Notes
    -----
    Traverse unpacked targets and retain only statically named bindings.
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
        Candidate assignment from the abstract syntax tree (AST).
    path : pathlib.Path
        Source path used in diagnostics.

    Returns
    -------
    list of str
        Credential assignment errors.

    Notes
    -----
    Check secret-like variable names and literal assigned values. The syntax check
    reports
    embedded credentials without executing the source.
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
        Readable findings. Return an empty list when the source passes the policy.

    Notes
    -----
    Parse an abstract syntax tree (AST) and inspect call targets and assignments. This
    source
    policy checks explicit syntax patterns and does not execute the code.

    An abstract syntax tree represents parsed source statements and expressions as
    structured nodes.
    Static checks inspect those nodes without executing the supplied program.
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
    """Yield production and local-qualification Python files within the security policy scope.

    Yields
    ------
    pathlib.Path
        Unique source files in deterministic (reproducible for the same inputs) order.

    Notes
    -----
    Use declared workspace projects and local tooling directories. Exclude duplicate
    paths.
    """

    files = {
        *(path for root in SOURCE_ROOTS for path in root.rglob("*.py")),
        *(PYTHON_ROOT / name for name in ROOT_SCRIPTS),
    }
    yield from sorted(files)


def main(argv: Sequence[str] | None = None) -> int:
    """Scan Python files in the declared security scope and return a process status.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Arguments without the executable name. Only ``--help`` is accepted.

    Returns
    -------
    int
        Zero when every source passes, otherwise one.

    Notes
    -----
    Print findings for each source file and fail when any policy error is present.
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
