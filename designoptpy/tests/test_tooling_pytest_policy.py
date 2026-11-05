# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check strict test completeness using isolated controlled pytest suites.

The tests compare ordinary runs with explicit strict mode and qualification-environment
activation.
"""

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
    root : Path
        Controlled temporary root used to create or read the fixture files.
    source : str
        Controlled Python source for the parameterized accepted or rejected case.
    arguments : tuple[str, ...]
        Extra pytest command-line tokens, such as strict mode or collection-only selection.
    qualification : bool
        Whether the child environment enables qualification completeness implicitly.

    Returns
    -------
    int
        The subprocess exit status; zero means the selected policy accepted the suite.

    Notes
    -----
    An isolated configuration prevents workspace collection settings from changing the
    controlled outcomes.
    """
    controlled = root / "test_controlled.py"
    controlled.write_text(source, encoding="utf-8")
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
    """Check strict skip rejection while preserving ordinary and collection-failure outcomes.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    source : str
        Controlled Python source for the parameterized accepted or rejected case.
    strict : bool
        Whether the request explicitly enables strict execution completeness.
    qualification : bool
        Whether the child environment enables qualification completeness implicitly.
    expected : int
        Expected integer subprocess exit status for the selected controlled suite.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Strict qualification requires execution; ordinary runs retain normal skip and collection
    semantics.

    Regression: strict completeness accepting skips or replacing existing pytest failures.
    """
    arguments = ("--fail-on-skips",) if strict else ()
    assert _run_policy(tmp_path, source, arguments, qualification=qualification) == expected


@pytest.mark.parametrize(("strict", "expected"), [(False, 0), (True, 1)])
def test_collection_without_execution_cannot_pass_strict_policy(
    tmp_path: Path, strict: bool, expected: int
) -> None:
    """Reject collection-only success under strict completeness.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    strict : bool
        Whether the request explicitly enables strict execution completeness.
    expected : int
        Expected integer subprocess exit status for the selected controlled suite.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Collection discovers tests but supplies no call-phase outcome.

    Regression: collected but unexecuted tests qualifying a behavior run.
    """
    arguments = ("--collect-only", *(("--fail-on-skips",) if strict else ()))
    source = "def test_case(): assert False\n"
    assert _run_policy(tmp_path, source, arguments, qualification=False) == expected
