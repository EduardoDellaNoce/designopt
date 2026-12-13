# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the repository-policy diagnostics with controlled project sources."""

from __future__ import annotations

from pathlib import Path
from types import MappingProxyType

from tooling.repository import workspace_source_files
from tooling.repository_policy import (
    coverage_threshold_errors,
    distribution_name_errors,
    implementation_file_errors,
    metadata_errors,
    python_source_errors,
    source_license_errors,
    terminology_errors,
)
from tooling.workspace import WorkspaceProject


def test_missing_declared_build_input_is_diagnosed(tmp_path: Path) -> None:
    """A declared build input that does not exist gives a build-input diagnostic."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nlicense="MIT"\n[tool.hatch.build.targets.wheel]\npackages=["missing"]\n',
        encoding="utf-8",
    )
    assert any(error.rule == "build-input" for error in metadata_errors(tmp_path))


def test_license_diagnostic_names_the_offending_source(tmp_path: Path) -> None:
    """The license diagnostic names a source without a license header and not a compliant one."""
    (tmp_path / "valid.py").write_text("# SPDX-License-Identifier: MIT\n", encoding="utf-8")
    invalid = tmp_path / "invalid.py"
    invalid.write_text("VALUE = 1\n", encoding="utf-8")
    errors = source_license_errors(tmp_path, "MIT")
    assert any(error.rule == "source-license" and Path(error.path) == invalid for error in errors)
    assert all(Path(error.path).name != "valid.py" for error in errors)


def _project(root: Path, *, name: str = "designoptpy-demo") -> WorkspaceProject:
    """Return a buildable controlled project at ``root`` with a ``tests`` folder."""
    return WorkspaceProject(
        name=name,
        version="1.0",
        root=root,
        buildable=True,
        role="library",
        import_roots=("demo",),
        test_roots=("tests",),
        extras=MappingProxyType({}),
        dependencies=(),
    )


def test_layout_rules_name_missing_files_extra_changelogs_names_and_thresholds(
    tmp_path: Path,
) -> None:
    """Layout rules report a missing file, a second changelog, a name, and a coverage threshold."""
    for name in ("README.md", "CHANGELOG.md", "LICENSE-MIT", "LICENSE-APACHE"):
        (tmp_path / name).write_text("text\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "CHANGELOG.md").write_text("text\n", encoding="utf-8")
    (tmp_path / "setup.cfg").write_text("[coverage:report]\nfail_under = 90\n", encoding="utf-8")
    (tmp_path / "tox.ini").write_text("# No fail_under threshold.\n", encoding="utf-8")
    sources = workspace_source_files(tmp_path)
    layout = implementation_file_errors(tmp_path.resolve(), sources)
    assert sorted(Path(error.path).name for error in layout) == ["CHANGELOG.md", "NOTICE"]
    assert [
        error.rule for error in distribution_name_errors([_project(tmp_path, name="demo")])
    ] == ["distribution-name"]
    assert [Path(error.path).name for error in coverage_threshold_errors(sources)] == ["setup.cfg"]


def test_source_rules_name_shadowing_tests_and_shims(tmp_path: Path) -> None:
    """Source rules report a shadowing test name and each shim form."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "demo.py").write_text(
        "import logging as w\n"
        "import warnings as w\n"
        "def solve():\n    w.warn('old', category=DeprecationWarning)\n"
        "def __getattr__(name):\n    return solve\n"
        "def other():\n    import logging as w\n",
        encoding="utf-8",
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_demo.py").write_text(
        'def solve():\n    """Help."""\n',
        encoding="utf-8",
    )
    errors = python_source_errors(tmp_path, [_project(tmp_path)], workspace_source_files(tmp_path))
    assert sorted(error.rule for error in errors) == [
        "compatibility-shim",
        "compatibility-shim",
        "test-name",
    ]


def test_subprocess_limits_are_diagnosed_only_for_tests_and_checks(tmp_path: Path) -> None:
    """A nested test run must finish even when product deadlines and cleanup waits exist."""
    (tmp_path / "tests").mkdir()
    test = tmp_path / "tests" / "test_demo.py"
    test.write_text(
        "import subprocess\n"
        "subprocess.run(['pytest'], timeout=60)\n"
        "subprocess.run(['pytest'], timeout=None)\n"
        "subprocess.run(['pytest'])\n"
        "worker.join(timeout=10)\n"
        "model.run(timeout=3)\n"
        "limit = 60\n"
        "subprocess.run(['pytest'], timeout=limit)\n"
        "subprocess.run(['pytest'], timeout=5 * 60)\n",
        encoding="utf-8",
    )
    runner = tmp_path / "run_checks.py"
    command = "from subprocess import check_call as run\nrun(['check'], timeout=1.5)\n"
    runner.write_text(command, encoding="utf-8")
    (tmp_path / "product.py").write_text(command, encoding="utf-8")
    errors = python_source_errors(tmp_path, [_project(tmp_path)], workspace_source_files(tmp_path))
    assert sorted((error.rule, error.path) for error in errors) == [
        ("subprocess-timeout", f"{runner}:2"),
        ("subprocess-timeout", f"{test}:2"),
        ("subprocess-timeout", f"{test}:8"),
        ("subprocess-timeout", f"{test}:9"),
    ]


def test_local_callbacks_hide_subprocess_imports_only_in_their_scope(tmp_path: Path) -> None:
    """A callback deadline must not block a commit or hide a real subprocess timeout elsewhere."""
    runner = tmp_path / "run_checks.py"
    runner.write_text(
        "from subprocess import run\n"
        "import subprocess\n"
        "def invoke(run):\n"
        "    run(timeout=1)\n"
        "def other(worker):\n"
        "    subprocess = worker\n"
        "    subprocess.run(timeout=1)\n"
        "def capture(callback):\n"
        "    [(run := callback) for _ in range(1)]\n"
        "    run(timeout=1)\n"
        "def original(callbacks):\n"
        "    [run(timeout=1) for run in callbacks]\n"
        "    run(['pytest'], timeout=1)\n",
        encoding="utf-8",
    )
    errors = python_source_errors(tmp_path, [_project(tmp_path)], [runner])
    assert [(error.rule, error.path) for error in errors] == [
        ("subprocess-timeout", f"{runner}:13")
    ]


def test_default_expressions_bind_names_in_the_defining_scope(tmp_path: Path) -> None:
    """A default can hide an outer subprocess import but cannot hide a local import."""
    runner = tmp_path / "run_checks.py"
    runner.write_text(
        "from subprocess import run\n"
        "def invoke(callback):\n"
        "    def inner(default=[(run := callback) for _ in range(1)]): pass\n"
        "    run(timeout=1)\n"
        "def check(*, default=[(command := None) for _ in range(1)]):\n"
        "    from subprocess import run as command\n"
        "    command(['pytest'], timeout=1)\n",
        encoding="utf-8",
    )
    errors = python_source_errors(tmp_path, [_project(tmp_path)], [runner])
    assert [(error.rule, error.path) for error in errors] == [("subprocess-timeout", f"{runner}:7")]


def test_terminology_rule_names_hyphenated_nouns_only(tmp_path: Path) -> None:
    """The terminology rule reports hyphenated nouns and keeps adjectives and names."""
    # "~" stands for the hyphen, so that this test file does not violate the rule itself.
    text = (
        "A solution~space\u00a0study, a physical~feasibility\nrequirement, `solution~spaces`,\n"
        'measure_choice="physical~feasibility", --physical~feasibility-weight, and\n'
        "solution~spaces.png are allowed. The solution~space of a problem, its\n"
        "physical~feasibility.\nThe solution~spaces fit.\n"
    )
    (tmp_path / "notes.md").write_text(text.replace("~", "-"), encoding="utf-8")
    errors = terminology_errors(tmp_path, workspace_source_files(tmp_path))
    assert [error.path for error in errors] == ["notes.md:4", "notes.md:5", "notes.md:6"]
