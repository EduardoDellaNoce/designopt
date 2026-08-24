"""Regression tests for the repository-specific Python security policy.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

import run_security_checks


def test_current_production_sources_pass_the_security_policy() -> None:
    """The complete production and qualification-script boundary remains clean."""

    assert run_security_checks.main(()) == 0


def test_security_runner_is_inside_its_own_policy_boundary() -> None:
    """The local substitute cannot exempt its own implementation from review."""

    assert run_security_checks.PYTHON_ROOT / "run_security_checks.py" in set(
        run_security_checks._source_files()
    )


def test_dynamic_execution_and_unsafe_deserialization_are_rejected() -> None:
    """Known code-execution primitives produce line-addressable findings."""

    source = "import pickle\neval('1 + 1')\npickle.loads(payload)\n"
    assert run_security_checks.source_security_errors(source, Path("unsafe.py")) == [
        "unsafe.py:2: forbidden dynamic/deserialization call eval",
        "unsafe.py:3: forbidden dynamic/deserialization call pickle.loads",
    ]


def test_shell_subprocess_and_literal_credentials_are_rejected() -> None:
    """Shell expansion and embedded credential-like strings fail closed."""

    source = "import subprocess\napi_key = 'embedded'\nsubprocess.run('tool', shell=True)\n"
    assert run_security_checks.source_security_errors(source, Path("unsafe.py")) == [
        "unsafe.py:2: hard-coded value assigned to credential-like name 'api_key'",
        "unsafe.py:3: subprocess shell=True is forbidden",
    ]


def test_environment_credential_lookup_and_argument_lists_are_allowed() -> None:
    """Runtime credential injection and shell-free argument vectors stay supported."""

    source = (
        "import os\nimport subprocess\n"
        "api_key = os.environ['API_KEY']\n"
        "subprocess.run(['tool', '--check'], check=False)\n"
    )
    assert run_security_checks.source_security_errors(source) == []
