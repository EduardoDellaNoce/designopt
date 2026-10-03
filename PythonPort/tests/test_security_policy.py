"""Check repository-specific source security rules with controlled Python text.

Unsafe syntax produces findings without executing the supplied source.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from pathlib import Path

import run_security_checks


def test_dynamic_execution_and_unsafe_deserialization_are_rejected() -> None:
    """Verify that known code-execution primitives produce line-addressable findings."""

    source = "import pickle\neval('1 + 1')\npickle.loads(payload)\n"
    errors = run_security_checks.source_security_errors(source, Path("unsafe.py"))
    assert any("unsafe.py:2:" in error and "eval" in error for error in errors)
    assert any("unsafe.py:3:" in error and "pickle.loads" in error for error in errors)


def test_shell_subprocess_and_literal_credentials_are_rejected() -> None:
    """Verify that shell expansion and embedded credential-like strings reject incomplete or
    invalid inputs."""

    source = "import subprocess\napi_key = 'embedded'\nsubprocess.run('tool', shell=True)\n"
    errors = run_security_checks.source_security_errors(source, Path("unsafe.py"))
    assert any("unsafe.py:2:" in error and "api_key" in error for error in errors)
    assert any("unsafe.py:3:" in error and "shell=True" in error for error in errors)


def test_environment_credential_lookup_and_argument_lists_are_allowed() -> None:
    """Verify that runtime credential injection and shell-free argument vectors stay supported."""

    source = (
        "import os\nimport subprocess\n"
        "api_key = os.environ['API_KEY']\n"
        "subprocess.run(['tool', '--check'], check=False)\n"
    )
    assert run_security_checks.source_security_errors(source) == []
