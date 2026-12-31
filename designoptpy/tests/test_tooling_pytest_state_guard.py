# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the global-state guard with isolated controlled pytest suites."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tooling.qualification import qualification_environment


def _run_guard(root: Path, source: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    """Run pytest with the guard plugin on one controlled test file below ``root``.

    The configuration file in ``root`` makes ``root`` the workspace whose source the guard
    compares.
    """
    (root / "test_controlled.py").write_text(source, encoding="utf-8")
    config = root / "pytest.ini"
    config.write_text("[pytest]\n", encoding="utf-8")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            *arguments,
            "-p",
            "tooling.pytest_state_guard",
            "-p",
            "no:cacheprovider",
            "-q",
            "-c",
            str(config),
            "--rootdir",
            str(root),
            "--confcutdir",
            str(root),
            str(root / "test_controlled.py"),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=qualification_environment(root),
        text=True,
        capture_output=True,
        check=False,
    )


def test_unrestored_environment_variable_fails_the_test_and_names_it(tmp_path: Path) -> None:
    """A test that leaves a new environment variable fails, and a restoring test passes."""
    result = _run_guard(
        tmp_path,
        "import os\n"
        "def test_leaks():\n    os.environ['GUARD_LEAK'] = '1'\n"
        "def test_restores(monkeypatch):\n    monkeypatch.setenv('GUARD_KEPT', '1')\n",
    )
    assert result.returncode == 1, result.stdout
    assert "2 passed, 1 error" in result.stdout  # The teardown error follows a passed call.
    assert "environment variables changed: GUARD_LEAK" in result.stdout


def test_written_source_file_fails_a_passing_run(tmp_path: Path) -> None:
    """A run whose tests pass but write a source file into the workspace fails and names it."""
    result = _run_guard(
        tmp_path,
        "from pathlib import Path\n"
        f"def test_writes():\n    Path({str(tmp_path)!r}, 'written.py').write_text('')\n",
    )
    assert result.returncode == 1, result.stdout
    assert "wrote into the workspace source: written.py" in result.stdout


@pytest.mark.parametrize("arguments", [(), ("-n", "2")])
def test_module_fixture_leak_fails_a_passing_run(
    tmp_path: Path, arguments: tuple[str, ...]
) -> None:
    """A module fixture that changes state in its teardown fails a run whose tests pass."""
    result = _run_guard(
        tmp_path,
        "import os\nimport pytest\n"
        "@pytest.fixture(scope='module')\n"
        "def leaky():\n    yield\n    os.environ['GUARD_LATE'] = '1'\n"
        "    os.chdir(os.path.dirname(os.getcwd()))\n"
        "def test_uses(leaky):\n    pass\n",
        *arguments,
    )
    assert result.returncode != 0, result.stdout
    assert "The test run left global state changed" in result.stdout
    assert "environment variables changed: GUARD_LATE" in result.stdout
    assert "current folder changed" in result.stdout
