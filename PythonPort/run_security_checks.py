# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Run the security checks of the Python workspace.

The command runs three checks and fails when any of them fails:

1. Bandit scans the Python source for common security problems, such as ``eval``,
   ``exec``, unsafe deserialization with ``pickle``, ``marshal``, or ``yaml.load``,
   ``subprocess`` calls with ``shell=True``, and hard-coded passwords.
2. A credential-name check rejects a nonempty string literal assigned to ``api_key``,
   ``apikey``, or ``private_key`` in any letter case.
3. pip-audit compares the exact third-party requirements in ``uv.lock`` with published
   vulnerability advisories. It needs network access.

Without arguments, the scan covers the source of every workspace project, ``tooling``, and
the root scripts, and the dependency audit runs. With file or folder arguments, only those
paths are scanned. The dependency audit does not run, because the lock belongs to the
workspace, not to the selected paths.

Bandit's hard-coded password rules (B105, B106, and B107) match names that contain
``password``, ``pass``, ``pwd``, ``token``, or ``secret``. They do not match the three names
of check 2, so that check closes the gap. The reviewed Bandit exclusions are B101 (``assert``
statements), B404 (importing ``subprocess``), and B603 (``subprocess`` without a shell).
Changing them requires security review. A pass shows that these rules and the advisory data
found nothing. It does not show that the code or its dependencies have no vulnerabilities.
"""

from __future__ import annotations

import argparse
import ast
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from tooling.workspace import discover_workspace

PYTHON_ROOT = Path(__file__).resolve().parent
EXTRA_CREDENTIAL_NAMES = frozenset({"api_key", "apikey", "private_key"})
BANDIT_EXCLUSIONS = "B101,B404,B603"


def workspace_scope() -> tuple[Path, ...]:
    """Return project source folders, the tooling folder, and the root scripts.

    No inputs.

    Returns
    -------
    tuple[Path, ...]
        Current project src folders, tooling, and sorted authored root Python scripts, as
        absolute paths.
    """
    return (
        *(
            project.root / "src"
            for project in discover_workspace(PYTHON_ROOT)
            if (project.root / "src").is_dir()
        ),
        PYTHON_ROOT / "tooling",
        *sorted(PYTHON_ROOT.glob("*.py")),
    )


def credential_errors(source: str, path: Path) -> list[str]:
    """Return one finding for each string literal assigned to an extra credential name.

    Parse the source into an abstract syntax tree (AST) and inspect plain and annotated
    assignments to simple names; the source is not executed. An empty string and a value
    read at run time, such as ``os.environ["API_KEY"]``, are allowed.

    Parameters
    ----------
    source : str
        Python source text inspected without execution.
    path : Path
        Source label included in parse-error and credential-assignment diagnostics.

    Returns
    -------
    list[str]
        Credential-assignment findings with path and line number, or a parse-error finding
        when source is invalid.
    """
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as error:
        return [f"{path}:{error.lineno or 0}: source could not be parsed: {error.msg}"]
    errors: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        value = node.value
        if not (isinstance(value, ast.Constant) and isinstance(value.value, str) and value.value):
            continue
        errors.extend(
            f"{path}:{node.lineno}: hard-coded string assigned to credential name {target.id!r}"
            for target in targets
            if isinstance(target, ast.Name) and target.id.casefold() in EXTRA_CREDENTIAL_NAMES
        )
    return errors


def _python_files(paths: Sequence[Path]) -> list[Path]:
    """Return the Python files of the given files and folders, in path order.

    Parameters
    ----------
    paths : Sequence[Path]
        Files or directories to select. Directories are searched recursively for *.py files.

    Returns
    -------
    list[Path]
        Unique selected paths in sorted order. Explicit files are retained without suffix
        filtering.
    """
    return sorted(
        {file for path in paths for file in (path.rglob("*.py") if path.is_dir() else [path])}
    )


def _dependency_audit() -> int:
    """Audit the hashed third-party requirements of ``uv.lock`` and return pip-audit's status.

    No inputs.

    ``uv export`` writes the locked requirements of every extra and dependency group, without
    the workspace projects themselves, because pip-audit checks published packages.

    Returns
    -------
    int
        uv's nonzero export status, or pip-audit's status after export succeeds.
        The status is one when uv is missing. A zero audit status describes the checked
        advisory data only.
    """
    uv = shutil.which("uv")
    if uv is None:
        print("FAIL uv is required to export the locked requirements.", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory(prefix="designopt-audit-") as folder:
        requirements = Path(folder) / "requirements.txt"
        export = (uv, "export", "--locked", "--all-extras", "--all-groups", "--no-emit-workspace")
        exported = subprocess.run(
            (*export, "--no-annotate", "--quiet", "--output-file", str(requirements)),
            cwd=PYTHON_ROOT,
            check=False,
        )
        if exported.returncode != 0:
            return exported.returncode
        audit = (sys.executable, "-m", "pip_audit", "--strict", "--disable-pip", "--require-hashes")
        options = ("--progress-spinner=off", "-r", str(requirements))
        return subprocess.run((*audit, *options), check=False).returncode


def main(argv: Sequence[str] | None = None) -> int:
    """Run Bandit, the credential-name check, and, for the workspace scope, pip-audit.

    Parameters
    ----------
    argv : sequence of str or None, optional
        Files or folders to scan. None reads the process arguments; no paths selects the
        workspace scope.

    Returns
    -------
    int
        Zero when every check passes, otherwise one.
    """
    parser = argparse.ArgumentParser(description="Run the DesignOpt Python security checks.")
    parser.add_argument("paths", nargs="*", type=Path, help="Files or folders to scan.")
    options = parser.parse_args(argv)
    paths = tuple(options.paths) or workspace_scope()

    print("--- Bandit ---", flush=True)
    bandit = (sys.executable, "-m", "bandit", "-q", "-s", BANDIT_EXCLUSIONS, "-r")
    failed = subprocess.run((*bandit, *map(str, paths)), check=False).returncode != 0

    print("--- Credential names ---", flush=True)
    errors = [
        error
        for path in _python_files(paths)
        for error in credential_errors(path.read_text(encoding="utf-8"), path)
    ]
    for error in errors:
        print(f"FAIL {error}", file=sys.stderr)
    failed = failed or bool(errors)

    if not options.paths:
        print("--- Dependency advisories ---", flush=True)
        failed = _dependency_audit() != 0 or failed
    print("Security checks failed." if failed else "Security checks passed.", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
