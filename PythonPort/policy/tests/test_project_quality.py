"""Workspace architecture, typing, documentation, and license checks.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

PYTHON_ROOT = Path(__file__).resolve().parents[2]
APP_ROOT = PYTHON_ROOT / "apps" / "designopt-xray"
LIBRARY_ROOT = PYTHON_ROOT
PACKAGE_SPECS = {
    "core": ("designopt.core", set()),
    "point": ("designopt.point", {"designopt.core"}),
    "surrogate": ("designopt.surrogate", {"designopt.core"}),
    "sso": ("designopt.sso", {"designopt.core"}),
    "truss": ("designopt.truss", {"designopt.core"}),
}
SNAKE_CASE = re.compile(r"^_*[a-z][a-z0-9_]*$|^_+$")
FRAMEWORK_METHODS = {
    "setUp",
    "setUpClass",
    "startElement",
    "tearDown",
    "tearDownClass",
}
NUMPY_PARAMETER_ENTRY = re.compile(
    r"^(?P<names>\*{0,2}[A-Za-z_]\w*"
    r"(?:\s*,\s*\*{0,2}[A-Za-z_]\w*)*)\s*:\s*(?P<type>\S.*)$"
)
DOCSTRING_PLACEHOLDERS = (
    "Additional named options merged into the validated operation configuration",
    "Algorithm or rendering options; defaults are used when omitted",
    "Array described above, with one row or entry per input sample where applicable",
    "Boolean result indicating where the documented condition holds",
    "Candidate-space measure or aligned measure history",
    "Canonical assignment, commonality, or grouping result",
    "Computed result described above",
    "Canonical zero-based assignment data",
    "Canonical assignment data using zero-based group labels",
    "Commonality pattern using the package's canonical group encoding",
    "Computed decision or resolved value",
    "Created Matplotlib artists, axes, figures, or plotted evaluation data",
    "Completed optimization or evaluation result",
    "Component-specific data in component/layout order",
    "Count or limit controlling number samples",
    "Generated sample-major designs and any documented sampling diagnostics",
    "Generated samples or sampling diagnostics with sample-major rows",
    "Implement the documented",
    "Implement the internal",
    "Input interpreted according",
    "Input used by the documented operation",
    "Invoke this callable according",
    "Nonnegative numerical tolerance used by the documented test",
    "Optimization result containing the recorded history",
    "Result of the documented operation",
    "Result containing the selected designs, responses, status, and recorded history",
    "Result produced by the documented operation",
    "Resolved count or index described above",
    "Row-aligned classification or evaluation result",
    "Requested values in canonical domain order",
    "Sample data or count following the sample-major convention",
    "Scalar value described above",
    "Scalar value controlling or recording",
    "Scoped keyword options forwarded to the corresponding strategy",
    "Scoped options for the selected operation",
    "Tuple containing the component arrays, scalars, or status values described above",
    "The mutated domain/session object when the API is fluent; otherwise no value",
    "Validate validated",
    "Value computed by this method",
    "Value described by this callable's summary",
    "Value to normalize, validate, or evaluate",
    "Value supplied for the ``",
    "Value controlling or recording",
    "Value controlling or supplying",
    "Value interpreted according",
    "Whether the corresponding optional diagnostic is retained",
    " policy is enabled",
    "Zero-based ordering or enumeration policy for the operation",
    "Values to transform or aggregate",
)


def _library_source_files() -> tuple[Path, ...]:
    """Return every source file shipped by a library or application distribution."""

    roots = (PYTHON_ROOT / "src", APP_ROOT / "src")
    return tuple(path for root in roots for path in sorted(root.rglob("*.py")))


def _documented_source_files() -> tuple[Path, ...]:
    """Return production modules and executable scripts covered by docstring policy."""

    script_roots = (PYTHON_ROOT / "examples", PYTHON_ROOT / "policy")
    scripts = tuple(
        path
        for root in script_roots
        for path in sorted(root.rglob("*.py"))
        if "tests" not in path.parts
    )
    local_check_scripts = (
        PYTHON_ROOT / "run_all_tests.py",
        PYTHON_ROOT / "run_local_quality_checks.py",
        PYTHON_ROOT / "run_pre_release_checks.py",
        PYTHON_ROOT / "prepare_release.py",
    )
    return (
        *_library_source_files(),
        PYTHON_ROOT / "noxfile.py",
        *local_check_scripts,
        *scripts,
    )


def _is_dunder(name: str) -> bool:
    """Return whether a definition name follows Python's double-underscore form."""

    return name.startswith("__") and name.endswith("__")


def _callable_parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, ...]:
    """Return caller-supplied parameter names from a function syntax node."""

    arguments = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
    names = [argument.arg for argument in arguments if argument.arg not in {"self", "cls"}]
    if node.args.vararg is not None:
        names.append(f"*{node.args.vararg.arg}")
    if node.args.kwarg is not None:
        names.append(f"**{node.args.kwarg.arg}")
    return tuple(names)


def _numpy_section(docstring: str, name: str) -> tuple[str, ...] | None:
    """Extract one NumPy-style section without consuming the next section.

    Parameters
    ----------
    docstring : str
        Cleaned definition docstring returned by :func:`ast.get_docstring`.
    name : str
        Exact section heading to locate, such as ``"Parameters"``.

    Returns
    -------
    tuple of str or None
        Lines below the heading and underline, excluding the next NumPy-style
        section. ``None`` indicates that the requested section is absent.
    """

    lines = docstring.splitlines()
    start: int | None = None
    for index in range(len(lines) - 1):
        if lines[index] == name and re.fullmatch(r"-{3,}", lines[index + 1]):
            start = index + 2
            break
    if start is None:
        return None
    end = len(lines)
    for index in range(start, len(lines) - 1):
        if (
            lines[index]
            and not lines[index].startswith((" ", "\t"))
            and re.fullmatch(r"-{3,}", lines[index + 1])
        ):
            end = index
            break
    return tuple(lines[start:end])


def _numpy_parameter_entries(
    lines: tuple[str, ...],
) -> tuple[dict[str, bool], tuple[str, ...]]:
    """Parse typed NumPy parameter entries and their descriptions.

    Parameters
    ----------
    lines : tuple of str
        Content of a ``Parameters`` section returned by
        :func:`_numpy_section`.

    Returns
    -------
    entries : dict of str to bool
        Explicit parameter names mapped to whether their shared entry has a
        nonempty indented description.
    invalid_headers : tuple of str
        Nonempty unindented lines that are not valid ``name : type`` entries.
    """

    parsed: list[tuple[tuple[str, ...], bool]] = []
    invalid: list[str] = []
    follows_completed_entry = False
    for line in lines:
        if not line.strip():
            follows_completed_entry = bool(parsed and parsed[-1][1])
            continue
        if line.startswith((" ", "\t")):
            if parsed:
                names, _described = parsed[-1]
                parsed[-1] = (names, True)
            follows_completed_entry = False
            continue
        match = NUMPY_PARAMETER_ENTRY.fullmatch(line)
        if match is None:
            if follows_completed_entry:
                break
            invalid.append(line)
            continue
        names = tuple(name.strip() for name in match.group("names").split(","))
        parsed.append((names, False))
        follows_completed_entry = False
    entries = {name: described for names, described in parsed for name in names}
    return entries, tuple(invalid)


def _numpy_output_entries(lines: tuple[str, ...]) -> tuple[tuple[str, bool], ...]:
    """Parse typed NumPy return or yield entries and descriptions.

    Parameters
    ----------
    lines : tuple of str
        Content of a ``Returns`` or ``Yields`` section returned by
        :func:`_numpy_section`.

    Returns
    -------
    tuple of tuple
        ``(type_text, has_description)`` pairs. Named ``name : type`` and
        unnamed ``type`` entries are both accepted.
    """

    parsed: list[tuple[str, bool]] = []
    follows_completed_entry = False
    for line in lines:
        if not line.strip():
            follows_completed_entry = bool(parsed and parsed[-1][1])
            continue
        if line.startswith((" ", "\t")):
            if parsed:
                type_text, _described = parsed[-1]
                parsed[-1] = (type_text, True)
            follows_completed_entry = False
            continue
        match = NUMPY_PARAMETER_ENTRY.fullmatch(line)
        if parsed and follows_completed_entry:
            break
        type_text = match.group("type") if match is not None else line.strip()
        parsed.append((type_text, False))
        follows_completed_entry = False
    return tuple(parsed)


def _has_return_value(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return whether an annotated callable promises a value to its caller."""

    annotation = node.returns
    is_none = isinstance(annotation, ast.Constant) and annotation.value is None
    return not (annotation is None or is_none)


def _imports(path: Path) -> set[str]:
    """Return absolute DesignOpt module imports found in one Python file."""

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(
                alias.name for alias in node.names if alias.name.startswith("designopt")
            )
        elif (
            isinstance(node, ast.ImportFrom)
            and node.level == 0
            and node.module
            and node.module.startswith("designopt")
        ):
            imported.add(node.module)
    return imported


def test_workspace_uses_strong_internal_module_boundaries() -> None:
    """The library owns five module subtrees without collapsing their boundaries."""

    source = PYTHON_ROOT / "src"
    for component, (module, _allowed) in PACKAGE_SPECS.items():
        package = source.joinpath(*module.split("."))
        assert package.is_dir()
        assert (package / "__init__.py").is_file()
        assert not (source / "designopt" / "__init__.py").exists()
        assert (PYTHON_ROOT / "tests" / component).is_dir()
    app_source = APP_ROOT / "src"
    assert (app_source / "designopt" / "xray" / "__init__.py").is_file()
    assert not (app_source / "designopt" / "__init__.py").exists()
    assert not (app_source / "designopt_xray").exists()
    assert (APP_ROOT / "tests").is_dir()


def test_declared_dependency_direction_matches_runtime_imports() -> None:
    """Source imports may point only inward according to the package layering."""

    roots = {module for module, _allowed in PACKAGE_SPECS.values()}
    violations: list[str] = []
    source = PYTHON_ROOT / "src"
    for _component, (module, allowed) in PACKAGE_SPECS.items():
        module_root = source.joinpath(*module.split("."))
        for path in module_root.rglob("*.py"):
            for imported in _imports(path):
                owner = next(
                    (
                        candidate
                        for candidate in roots
                        if imported == candidate or imported.startswith(candidate + ".")
                    ),
                    None,
                )
                if owner is not None and owner != module and owner not in allowed:
                    violations.append(f"{path.relative_to(PYTHON_ROOT)} imports {imported}")
    assert violations == []


def test_library_and_application_have_independent_release_metadata() -> None:
    """The library and application are independently buildable and documented."""

    expected_names = {"designopt", "designopt-xray"}
    roots = [LIBRARY_ROOT, APP_ROOT]
    found: set[str] = set()
    for root in roots:
        with (root / "pyproject.toml").open("rb") as stream:
            project = tomllib.load(stream)["project"]
        found.add(project["name"])
        assert project["license"] == "MIT OR Apache-2.0"
        assert project["requires-python"] == ">=3.12,<3.15"
        assert (root / "LICENSE-MIT").is_file()
        assert (root / "LICENSE-APACHE").is_file()
        assert (root / "NOTICE").is_file()
        assert (root / "README.md").is_file()
        assert (root / "CHANGELOG.md").is_file()
    assert found == expected_names
    assert (PYTHON_ROOT / "src" / "designopt").is_dir()
    with (APP_ROOT / "pyproject.toml").open("rb") as stream:
        application = tomllib.load(stream)
    assert "designopt[io]>=0.1.0.dev0,<0.2" in application["project"]["dependencies"]
    assert application["tool"]["hatch"]["build"]["targets"]["sdist"]["include"] == [
        "/src/designopt",
        "/tests",
        "/README.md",
        "/LICENSE-MIT", "/LICENSE-APACHE",
        "/NOTICE",
        "/CHANGELOG.md",
        "/pyproject.toml",
    ]
    assert application["tool"]["hatch"]["build"]["targets"]["sdist"]["exclude"] == [
        "**/.mpl-cache",
        "**/__pycache__",
        "**/*.pyc",
    ]


def test_legacy_package_and_compatibility_aliases_are_absent() -> None:
    """The workspace exposes only DesignOpt package paths and idiomatic SSO entry names."""

    forbidden_text = (
        "designopt_xray",
        "designopt.solution_spaces",
        "designopt.surrogates",
        "designopt.product_family",
        "designopt[",
        "transparent_optimization",
    )
    offenders: list[str] = []
    for path in _library_source_files():
        source = path.read_text(encoding="utf-8")
        if any(name in source for name in forbidden_text):
            offenders.append(str(path.relative_to(PYTHON_ROOT)))
    assert offenders == []
    from designopt import sso

    assert not hasattr(sso, "sso_box_stochastic")
    assert not hasattr(sso, "sso_component_stochastic")


def test_every_source_callable_is_fully_annotated() -> None:
    """Shipped functions retain the strict typing contract during the move."""

    missing: list[str] = []
    for path in _library_source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            arguments = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            for argument in arguments:
                if argument.arg not in {"self", "cls"} and argument.annotation is None:
                    missing.append(f"{path}:{node.lineno} argument {argument.arg}")
            if node.args.vararg is not None and node.args.vararg.annotation is None:
                missing.append(f"{path}:{node.lineno} variadic argument")
            if node.args.kwarg is not None and node.args.kwarg.annotation is None:
                missing.append(f"{path}:{node.lineno} keyword variadic argument")
            if node.returns is None:
                missing.append(f"{path}:{node.lineno} return")
    assert missing == []


def test_public_definitions_are_documented_and_snake_case() -> None:
    """Public callables remain discoverable and Python-native after re-homing."""

    invalid: list[str] = []
    for path in _library_source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and not node.name.startswith("_")
                and ast.get_docstring(node) is None
            ):
                invalid.append(f"{path}:{node.lineno} undocumented {node.name}")
        for node in ast.walk(tree):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name not in FRAMEWORK_METHODS
                and not SNAKE_CASE.fullmatch(node.name)
            ):
                invalid.append(f"{path}:{node.lineno} function {node.name}")
    assert invalid == []


def test_all_shipped_definitions_have_docstrings() -> None:
    """Document modules and every non-dunder definition shipped to Python users."""

    missing: list[str] = []
    for path in _documented_source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        if ast.get_docstring(tree) is None:
            missing.append(f"{path}:1 module")
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if not _is_dunder(node.name) and ast.get_docstring(node) is None:
                missing.append(f"{path}:{node.lineno} {node.name}")
    assert missing == []


def test_public_function_docstrings_describe_inputs_and_outputs() -> None:
    """Require complete NumPy-style interfaces on every public callable."""

    incomplete: list[str] = []
    for path in _documented_source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name.startswith("_") or _is_dunder(node.name):
                continue
            docstring = ast.get_docstring(node) or ""
            problems: list[str] = []
            parameters = _callable_parameters(node)
            parameter_lines = _numpy_section(docstring, "Parameters")
            if parameters and parameter_lines is None:
                problems.append("missing Parameters")
            elif parameter_lines is not None:
                entries, invalid_headers = _numpy_parameter_entries(parameter_lines)
                if invalid_headers:
                    problems.append(f"invalid parameter entries {invalid_headers!r}")
                for parameter in parameters:
                    if parameter not in entries:
                        problems.append(f"undocumented parameter {parameter}")
                    elif not entries[parameter]:
                        problems.append(f"undescribed parameter {parameter}")
            if _has_return_value(node):
                output_lines = _numpy_section(docstring, "Returns")
                output_name = "Returns"
                if output_lines is None:
                    output_lines = _numpy_section(docstring, "Yields")
                    output_name = "Yields"
                if output_lines is None:
                    problems.append("missing Returns/Yields")
                else:
                    outputs = _numpy_output_entries(output_lines)
                    if not outputs:
                        problems.append(f"empty {output_name}")
                    elif any(not type_text or not described for type_text, described in outputs):
                        problems.append(f"untyped or undescribed {output_name} entry")
            if problems:
                incomplete.append(f"{path}:{node.lineno} {node.name}: {', '.join(problems)}")
    assert incomplete == []


def test_docstrings_do_not_use_generated_placeholder_language() -> None:
    """Reject tautological filler that gives users no implementation-specific contract."""

    offenders: list[str] = []
    for path in _documented_source_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(
                node,
                (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ):
                continue
            docstring = ast.get_docstring(node) or ""
            for phrase in DOCSTRING_PLACEHOLDERS:
                if phrase in docstring:
                    line = getattr(node, "lineno", 1)
                    offenders.append(f"{path}:{line} contains {phrase!r}")
    assert offenders == []


def test_source_files_carry_the_spdx_header() -> None:
    """All library and application implementation files retain file-scoped SPDX notices."""

    for path in _library_source_files():
        source = path.read_text(encoding="utf-8")
        assert "Copyright 2026 Eduardo Rodrigues Della Noce" in source
        assert "SPDX-License-Identifier: MIT OR Apache-2.0" in source


def test_examples_are_a_separate_project() -> None:
    """Tutorials and integration examples carry their own project metadata and license files."""

    with (PYTHON_ROOT / "examples" / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)["project"]
    assert project["name"] == "designopt-examples"
    assert project["license"] == "MIT OR Apache-2.0"
    assert (PYTHON_ROOT / "examples" / "LICENSE-MIT").is_file()
    assert (PYTHON_ROOT / "examples" / "LICENSE-APACHE").is_file()


def test_python_verification_remains_local() -> None:
    """Hosted workflows must not replace the local check scripts."""

    repository_root = PYTHON_ROOT.parent
    assert not (repository_root / ".gitlab-ci.yml").exists()
    assert not (repository_root / ".github" / "workflows").exists()
    for script in (
        "run_all_tests.py",
        "run_local_quality_checks.py",
        "run_pre_release_checks.py",
        "prepare_release.py",
    ):
        assert (PYTHON_ROOT / script).is_file()
