"""Check strict test completeness using isolated controlled pytest suites.

Compare ordinary runs with explicit strict mode and qualification-environment
activation.

pytest.mark.parametrize runs a test once for each specified input case.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tooling.qualification import qualification_environment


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
    """Check strict skip rejection while preserving ordinary and collection-failure outcomes."""
    controlled = tmp_path / "test_controlled.py"
    controlled.write_text(source, encoding="utf-8")
    config = tmp_path / "pytest.ini"
    config.write_text("[pytest]\n", encoding="utf-8")
    environment = qualification_environment(tmp_path)
    if not qualification:
        environment.pop("DESIGNOPT_QUALIFICATION", None)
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
            str(tmp_path),
            *(["--fail-on-skips"] if strict else []),
            str(controlled),
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == expected, result.stdout + result.stderr
