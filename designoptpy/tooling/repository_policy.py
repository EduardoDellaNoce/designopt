# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the declared build inputs, source licenses, and Markdown documentation.

These checks enforce repository rules, not product behavior, so they stay separate from the
behavior tests. They discover the current workspace projects, so a new project needs no
inventory update. ``python -m tooling.repository_policy`` prints the diagnostics as JSON
(JavaScript Object Notation); ``--publication`` adds the source license check.
"""

from __future__ import annotations

import argparse
import json
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from tooling import documentation_policy
from tooling.workspace import discover_workspace


@dataclass(frozen=True)
class Diagnostic:
    """Store one rule violation: the rule, the input path, and an actionable message.

    Parameters
    ----------
    rule : str
        Rule identifier, such as ``"license-file"`` or ``"documentation"``.
    path : str
        File or folder that violates the rule.
    message : str
        What is wrong.
    """

    rule: str
    path: str
    message: str


def source_license_errors(root: Path, identifier: str) -> list[Diagnostic]:
    """Return the Python source files that lack the declared license identifier.

    Publication identifies licenses with Software Package Data Exchange (SPDX) headers. The
    check does not establish copyright ownership or replace legal review.

    Parameters
    ----------
    root : pathlib.Path
        Folder searched recursively for ``*.py`` files.
    identifier : str
        Expected SPDX license expression. A file passes when it contains
        ``SPDX-License-Identifier: <identifier>`` as literal text.

    Returns
    -------
    list of Diagnostic
        One diagnostic per file without that text, in path order.
    """
    return [
        Diagnostic("source-license", str(path), f"Missing SPDX identifier {identifier}")
        for path in sorted(root.rglob("*.py"))
        if f"SPDX-License-Identifier: {identifier}" not in path.read_text(encoding="utf-8")
    ]


def metadata_errors(root: Path) -> list[Diagnostic]:
    """Return the declared license files and build inputs of a project that do not exist.

    A missing input can produce an incomplete distribution archive. The function matches each
    ``license-files`` pattern and each Hatch build-target ``packages`` and ``include`` entry
    against the project folder.

    Parameters
    ----------
    root : pathlib.Path
        Project folder that holds ``pyproject.toml``.

    Returns
    -------
    list of Diagnostic
        One diagnostic per pattern or entry that matches no file.
    """
    errors: list[Diagnostic] = []
    document = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    for pattern in document["project"].get("license-files", ()):
        if not any(root.glob(pattern)):
            errors.append(Diagnostic("license-file", str(root), f"No file matches {pattern}"))
    targets = document.get("tool", {}).get("hatch", {}).get("build", {}).get("targets", {})
    for target in targets.values():
        for entry in (*target.get("packages", ()), *target.get("include", ())):
            if not any(root.glob(entry.lstrip("/"))):
                errors.append(Diagnostic("build-input", str(root), f"No input matches {entry}"))
    return errors


def check_repository(root: Path, *, publication: bool = False) -> list[Diagnostic]:
    """Return the build, documentation, and optional license diagnostics of a workspace.

    The function checks the declared build inputs of every project and the Markdown
    documentation (see :mod:`tooling.documentation_policy`). It does not check the declared
    Python support; the runtime checks do that.

    Parameters
    ----------
    root : pathlib.Path
        Workspace root.
    publication : bool, default=False
        True also checks the source licenses of the buildable projects.

    Returns
    -------
    list of Diagnostic
        All diagnostics. An empty list means that every rule passed.
    """
    root = root.resolve()
    errors: list[Diagnostic] = []
    for project in discover_workspace(root):
        errors.extend(metadata_errors(project.root))
        if publication and project.buildable:
            metadata = tomllib.loads((project.root / "pyproject.toml").read_text(encoding="utf-8"))
            errors.extend(
                source_license_errors(project.root / "src", metadata["project"]["license"])
            )
    for check in (
        documentation_policy.check_python_markdown_local_links_and_anchors_resolve,
        documentation_policy.check_python_docs_are_utf8_without_known_mojibake,
    ):
        try:
            check(root)
        except (AssertionError, ValueError, OSError) as error:
            errors.append(Diagnostic("documentation", str(root), str(error)))
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    """Print the diagnostics as a JSON list and return a status.

    Parameters
    ----------
    argv : sequence of str or None, default=None
        Command-line arguments without the executable name. ``--root`` selects the workspace;
        its default is the folder that contains ``tooling``. ``--publication`` adds the
        license check. None reads the process arguments.

    Returns
    -------
    int
        0 when no diagnostic exists, otherwise 1.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--publication", action="store_true", help="Also check source licenses")
    options = parser.parse_args(argv)
    errors = check_repository(options.root, publication=options.publication)
    print(json.dumps([asdict(error) for error in errors], indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
