# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the repository rules of the workspace: layout, names, build inputs, and conventions.

These checks enforce repository rules, not product behavior, so they stay separate from the
behavior tests. They discover the current workspace projects and files, so a new project or
file needs no inventory update. ``python -m tooling.repository_policy`` prints the
diagnostics as JSON (JavaScript Object Notation); ``--publication`` adds the source license
check. Each rule has an identifier, which each diagnostic names:

- ``implementation-file``: the workspace root holds ``README.md``, ``CHANGELOG.md``,
  ``LICENSE-MIT``, ``LICENSE-APACHE``, and ``NOTICE``, and no other changelog exists.
- ``distribution-name``: a buildable project has a PyPI name that starts with ``designoptpy``.
- ``coverage-threshold``: no configuration file sets a coverage threshold (``fail_under``).
  Coverage reports measure the exercised source; they do not decide a pass.
- ``test-name``: a module-level function or class of a test file does not have the name of a
  public module-level function or class in the production source of its project. A test
  module that imports the production object would otherwise replace it with the test.
- ``compatibility-shim``: production source keeps no shim for an older interface: no
  ``warnings.warn`` call with a deprecation category, no ``deprecated`` decorator, and no
  module-level ``__getattr__``, the usual mechanism that keeps a removed name importable.
- ``terminology``: Python and Markdown text writes the nouns "solution spaces" and "physical
  feasibility" without a hyphen. A compound adjective keeps the hyphen ("solution-space
  study"), and a quoted or code name keeps its spelling. The check reads the word after the
  term, across a line break: a plural term, no word, or a word in ``NOUN_FOLLOWERS`` marks a
  noun. It does not find a noun followed by another word, such as a verb.
- ``license-file`` and ``build-input``: each declared license file and build input exists.
- ``documentation``: the Markdown rules of :mod:`tooling.documentation_policy`.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from tooling import documentation_policy
from tooling.repository import workspace_source_files
from tooling.workspace import WorkspaceProject, discover_workspace

#: Files that each implementation folder holds at its root.
IMPLEMENTATION_FILES = ("README.md", "CHANGELOG.md", "LICENSE-MIT", "LICENSE-APACHE", "NOTICE")
#: Warning categories that mark a deprecated interface.
DEPRECATION_CATEGORIES = frozenset(
    {"DeprecationWarning", "PendingDeprecationWarning", "FutureWarning"}
)
# A coverage threshold in Coverage.py, pytest-cov, or a command line.
_COVERAGE_THRESHOLD = re.compile(r"fail[_-]under", re.IGNORECASE)
#: Words that follow a noun but never a compound adjective.
NOUN_FOLLOWERS = frozenset(
    {"a", "an", "are", "as", "at", "be", "by", "for", "from", "in", "is", "of", "on"}
    | {"that", "the", "to", "was", "were", "which", "with"}
)
# A hyphenated term outside a quoted name, a code span, an option, a path, or a file name.
_HYPHENATED_TERM = re.compile(
    r"(?<![\w\-\"'`/])(solution\-spaces?|physical\-feasibility)(?![\w\-\"'`]|\.\w)",
    re.IGNORECASE,
)
# The next word of letters after the term, past white space and comment markers.
_NEXT_WORD = re.compile(r"[\s#/*>!]*([^\W\d_]+)")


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


def implementation_file_errors(root: Path, sources: Sequence[Path]) -> list[Diagnostic]:
    """Return a diagnostic per missing implementation file and per extra changelog.

    Parameters
    ----------
    root : pathlib.Path
        Resolved workspace root.
    sources : sequence of pathlib.Path
        Selected workspace source files (see :func:`tooling.repository.workspace_source_files`).

    Returns
    -------
    list of Diagnostic
        ``implementation-file`` diagnostics.
    """
    errors = [
        Diagnostic("implementation-file", str(root / name), "Missing implementation file")
        for name in IMPLEMENTATION_FILES
        if not (root / name).is_file()
    ]
    errors.extend(
        Diagnostic("implementation-file", str(path), "Keep one CHANGELOG.md, at the root")
        for path in sources
        if path.name.casefold().startswith("changelog") and path != root / "CHANGELOG.md"
    )
    return errors


def distribution_name_errors(projects: Sequence[WorkspaceProject]) -> list[Diagnostic]:
    """Return a diagnostic per buildable project whose name does not start with ``designoptpy``.

    Parameters
    ----------
    projects : sequence of WorkspaceProject
        Discovered workspace projects. Their names are canonical.

    Returns
    -------
    list of Diagnostic
        ``distribution-name`` diagnostics.
    """
    return [
        Diagnostic("distribution-name", str(project.root), f"{project.name} lacks designoptpy")
        for project in projects
        if project.buildable and not project.name.startswith("designoptpy")
    ]


def coverage_threshold_errors(sources: Sequence[Path]) -> list[Diagnostic]:
    """Return a diagnostic per configuration file that sets a coverage threshold.

    The configuration files are the TOML, INI, and CFG files, ``.coveragerc``, and
    ``noxfile.py``. Full-line comments are not read.

    Parameters
    ----------
    sources : sequence of pathlib.Path
        Selected workspace source files.

    Returns
    -------
    list of Diagnostic
        ``coverage-threshold`` diagnostics.
    """
    return [
        Diagnostic("coverage-threshold", str(path), "Remove the coverage threshold (fail_under)")
        for path in sources
        if (path.suffix in {".toml", ".ini", ".cfg"} or path.name in {".coveragerc", "noxfile.py"})
        and any(
            _COVERAGE_THRESHOLD.search(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            # A full-line comment can explain the absence of a threshold.
            if not line.lstrip().startswith(("#", ";"))
        )
    ]


def terminology_errors(root: Path, sources: Sequence[Path]) -> list[Diagnostic]:
    """Return a diagnostic per hyphenated noun "solution space" or "physical feasibility".

    Parameters
    ----------
    root : pathlib.Path
        Workspace root.
    sources : sequence of pathlib.Path
        Selected workspace source files. Only Python and Markdown files are read.

    Returns
    -------
    list of Diagnostic
        ``terminology`` diagnostics with the line number.
    """
    errors = []
    for path in sources:
        if path.suffix not in {".py", ".pyi", ".md"}:
            continue
        text = path.read_text(encoding="utf-8")
        for match in _HYPHENATED_TERM.finditer(text):
            term = match.group(1)
            word = _NEXT_WORD.match(text, match.end())
            if term.lower().endswith("s") or word is None or word[1].lower() in NOUN_FOLLOWERS:
                line = text.count("\n", 0, match.start()) + 1
                errors.append(
                    Diagnostic(
                        "terminology",
                        f"{path.relative_to(root).as_posix()}:{line}",
                        f"Write the noun {term!r} without a hyphen",
                    )
                )
    return errors


def _owner(path: Path, projects: Sequence[WorkspaceProject]) -> WorkspaceProject:
    """Return the project with the deepest root that contains ``path``.

    The umbrella project at the workspace root contains every path, so an owner always exists.
    """
    return max(
        (project for project in projects if path.is_relative_to(project.root)),
        key=lambda project: len(project.root.parts),
    )


def _is_test_file(path: Path, root: Path, project: WorkspaceProject) -> bool:
    """Return whether ``path`` is a pytest test file in a test folder of its project.

    The file names are those that pytest collects by default: ``test_*.py`` and ``*_test.py``.
    """
    return (path.name.startswith("test_") or path.stem.endswith("_test")) and any(
        path.is_relative_to(root / test_root) for test_root in project.test_roots
    )


def _public_names(module: ast.Module) -> set[str]:
    """Return the public module-level function and class names of one module."""
    return {
        node.name
        for node in module.body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        and not node.name.startswith("_")
    }


def _deprecation_shims(module: ast.Module, source: str) -> list[tuple[int, str]]:
    """Return the line and a description of each compatibility shim in one module.

    See the ``compatibility-shim`` rule in the module docstring. ``source`` is the text of the
    module.
    """
    shims: list[tuple[int, str]] = [
        (node.lineno, "module-level __getattr__")
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "__getattr__"
    ]

    def scan(scope: ast.AST, enclosing: tuple[dict[str, str], ...]) -> None:
        """Record the shims of one lexical scope, then scan its nested scopes."""
        nodes = list(_scope_nodes(scope))
        # Map each name that this scope imports to its full name, so an alias, such as
        # ``import warnings as w``, resolves to ``warnings``. An inner scope hides outer names.
        imported: dict[str, str] = {}
        # Apply the imports in source order, so a later import replaces an earlier binding.
        for statement in sorted(
            (node for node in nodes if isinstance(node, ast.Import | ast.ImportFrom)),
            key=lambda statement: (statement.lineno, statement.col_offset),
        ):
            if isinstance(statement, ast.Import):
                imported.update(
                    {alias.asname or alias.name: alias.name for alias in statement.names}
                )
            elif statement.module:
                imported.update(
                    {
                        alias.asname or alias.name: f"{statement.module}.{alias.name}"
                        for alias in statement.names
                    }
                )
        scopes = (imported, *enclosing)

        def full_name(expression: ast.expr) -> str:
            """Return the dotted name of a name or attribute chain, with imports resolved."""
            if isinstance(expression, ast.Name):
                return next(
                    (names[expression.id] for names in scopes if expression.id in names),
                    expression.id,
                )
            if isinstance(expression, ast.Attribute):
                return f"{full_name(expression.value)}.{expression.attr}"
            return ""

        for node in nodes:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                # Decorators run in the enclosing scope.
                for decorator in node.decorator_list:
                    target = decorator.func if isinstance(decorator, ast.Call) else decorator
                    if full_name(target).rpartition(".")[2] == "deprecated":
                        shims.append((node.lineno, "deprecated decorator"))
            if isinstance(node, _SCOPE_TYPES):
                scan(node, scopes)
            elif isinstance(node, ast.Call) and full_name(node.func) in {"warn", "warnings.warn"}:
                arguments = [
                    *node.args[1:2],
                    *(keyword.value for keyword in node.keywords if keyword.arg == "category"),
                ]
                if any(
                    full_name(argument).rpartition(".")[2] in DEPRECATION_CATEGORIES
                    for argument in arguments
                ):
                    shims.append((node.lineno, "warnings.warn with a deprecation category"))

    # Each call and decorator form names "warn" or "deprecated" in the source, also through an
    # import alias. The scope scan is the slow part of the policy, so a module without these
    # words skips it. Python normalizes non-ASCII identifiers (NFKC), so such a module is
    # always scanned.
    if not source.isascii() or "warn" in source or "deprecated" in source:
        scan(module, ())
    return sorted(shims)


# Nodes that open a lexical scope for the names that they import.
_SCOPE_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def _scope_nodes(scope: ast.AST) -> list[ast.AST]:
    """Return the nodes of one lexical scope, with each nested scope node but not its content."""
    nodes: list[ast.AST] = []
    pending = list(ast.iter_child_nodes(scope))
    while pending:
        node = pending.pop()
        nodes.append(node)
        if not isinstance(node, _SCOPE_TYPES):
            pending.extend(ast.iter_child_nodes(node))
    return nodes


def python_source_errors(
    root: Path, projects: Sequence[WorkspaceProject], sources: Sequence[Path]
) -> list[Diagnostic]:
    """Return the ``test-name`` and ``compatibility-shim`` diagnostics.

    The function parses each selected Python file once. A file belongs to the project with
    the deepest root that contains it. Production source is every other Python file of that
    project, except ``conftest.py`` files.

    Parameters
    ----------
    root : pathlib.Path
        Resolved workspace root.
    projects : sequence of WorkspaceProject
        Discovered workspace projects.
    sources : sequence of pathlib.Path
        Selected workspace source files.

    Returns
    -------
    list of Diagnostic
        Diagnostics in path order.
    """
    public: dict[Path, set[str]] = {}
    test_modules: list[tuple[Path, WorkspaceProject, ast.Module]] = []
    errors: list[Diagnostic] = []
    for path in sources:
        if path.suffix != ".py" or path.name == "conftest.py":
            continue
        project = _owner(path, projects)
        source = path.read_text(encoding="utf-8")
        module = ast.parse(source, filename=str(path))
        if _is_test_file(path, root, project):
            test_modules.append((path, project, module))
            continue
        public.setdefault(project.root, set()).update(_public_names(module))
        errors.extend(
            Diagnostic("compatibility-shim", f"{path}:{line}", f"Remove the {description}")
            for line, description in _deprecation_shims(module, source)
        )
    for path, project, module in test_modules:
        for name in sorted(_public_names(module) & public.get(project.root, set())):
            errors.append(Diagnostic("test-name", str(path), f"{name} shadows a production name"))
    return errors


def check_repository(root: Path, *, publication: bool = False) -> list[Diagnostic]:
    """Return the repository diagnostics of a workspace, with optional license diagnostics.

    The function checks every rule of the module docstring. It does not check the declared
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
    projects = discover_workspace(root)
    sources = workspace_source_files(root)
    errors = implementation_file_errors(root, sources)
    errors.extend(distribution_name_errors(projects))
    errors.extend(coverage_threshold_errors(sources))
    errors.extend(python_source_errors(root, projects, sources))
    errors.extend(terminology_errors(root, sources))
    for project in projects:
        errors.extend(metadata_errors(project.root))
        if publication and project.buildable:
            metadata = tomllib.loads((project.root / "pyproject.toml").read_text(encoding="utf-8"))
            errors.extend(
                source_license_errors(project.root / "src", metadata["project"]["license"])
            )
    for check in (
        documentation_policy.check_python_markdown_local_links_and_anchors_resolve,
        documentation_policy.check_python_docs_are_utf8_without_known_mojibake,
        documentation_policy.check_python_readme_images,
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
