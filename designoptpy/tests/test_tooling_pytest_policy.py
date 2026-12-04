# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the strict test-completeness policy with isolated controlled pytest suites."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tooling.qualification import qualification_environment


def _run_policy(root: Path, source: str, arguments: tuple[str, ...], *, qualification: bool) -> int:
    """Run pytest with the policy plugin on one controlled test file and return its status.

    Parameters
    ----------
    arguments : tuple[str, ...]
        Extra pytest arguments, such as ``--fail-on-skips`` or ``--collect-only``.
    qualification : bool
        Whether the child environment keeps ``DESIGNOPTPY_QUALIFICATION``, which enables
        the strict policy without an argument.
    """
    controlled = root / "test_controlled.py"
    controlled.write_text(source, encoding="utf-8")
    # An isolated configuration keeps the workspace collection settings out of the outcome.
    config = root / "pytest.ini"
    config.write_text("[pytest]\n", encoding="utf-8")
    environment = qualification_environment(root)
    if not qualification:
        environment.pop("DESIGNOPTPY_QUALIFICATION", None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "tooling.pytest_policy",
            "-p",
            "no:cacheprovider",
            "-q",
            "-c",
            str(config),
            "--confcutdir",
            str(root),
            *arguments,
            str(controlled),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    return result.returncode


@pytest.mark.parametrize(
    ("source", "strict", "qualification", "expected"),
    [
        (
            "import pytest\ndef test_case(): pytest.skip('controlled prerequisite')\n",
            True,
            False,
            1,
        ),
        (
            "import pytest\npytest.skip('controlled prerequisite', allow_module_level=True)\n",
            True,
            False,
            1,
        ),
        (
            "import pytest\ndef test_case(): pytest.skip('controlled prerequisite')\n",
            False,
            True,
            1,
        ),
        (
            "import pytest\ndef test_case(): pytest.skip('controlled prerequisite')\n",
            False,
            False,
            0,
        ),
        ("def test_case(): pass\n", True, False, 0),
        ("def test_case(): assert False\n", True, False, 1),
        ('raise ModuleNotFoundError("controlled prerequisite")\n', True, False, 2),
    ],
)
def test_completeness_policy_preserves_test_outcomes(
    tmp_path: Path, source: str, strict: bool, qualification: bool, expected: int
) -> None:
    """Strict mode fails on skips and keeps the pass, failure, and collection-error statuses."""
    arguments = ("--fail-on-skips",) if strict else ()
    assert _run_policy(tmp_path, source, arguments, qualification=qualification) == expected


@pytest.mark.parametrize(("strict", "expected"), [(False, 0), (True, 1)])
def test_collection_without_execution_cannot_pass_strict_policy(
    tmp_path: Path, strict: bool, expected: int
) -> None:
    """A collection-only run passes ordinarily but fails under the strict policy."""
    arguments = ("--collect-only", *(("--fail-on-skips",) if strict else ()))
    source = "def test_case(): assert False\n"
    assert _run_policy(tmp_path, source, arguments, qualification=False) == expected
