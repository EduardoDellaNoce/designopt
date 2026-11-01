# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the security entry point and its credential-name rule with controlled source files."""

from __future__ import annotations

from pathlib import Path

import pytest

import run_security_checks


@pytest.mark.parametrize(
    "source",
    ['api_key = "embedded"\n', 'APIKEY = "embedded"\n', 'private_key: str = "embedded"\n'],
)
def test_string_assigned_to_extra_credential_name_is_reported(source: str) -> None:
    """Report literal credentials with their source location.

    Parameters
    ----------
    source : str
        Controlled Python source for the parameterized accepted or rejected case.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The controlled assignments exercise credential names beyond the external scanner's
    rules.

    Regression: literal API and private keys escaping credential detection.
    """
    errors = run_security_checks.credential_errors(source, Path("unsafe.py"))
    assert len(errors) == 1
    assert errors[0].startswith("unsafe.py:1:")


@pytest.mark.parametrize(
    "source",
    [
        'import os\napi_key = os.environ["API_KEY"]\n',
        'api_key = ""\n',
        'api_key_name = "header"\n',
    ],
)
def test_runtime_or_empty_credential_values_are_allowed(source: str) -> None:
    """Allow runtime credentials, empty values, and unrelated names.

    Parameters
    ----------
    source : str
        Controlled Python source for the parameterized accepted or rejected case.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Only embedded nonempty credential values expose a stored secret.

    Regression: credential checks flagging environment lookups or harmless names.
    """
    assert run_security_checks.credential_errors(source, Path("safe.py")) == []


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("def total(values):\n    return sum(values)\n", 0),
        ('eval("1 + 1")\n', 1),
        ('password = "embedded"\n', 1),
        ('api_key = "embedded"\n', 1),
    ],
    ids=["clean", "bandit-eval", "bandit-password", "credential-name"],
)
def test_security_entry_point_fails_on_any_finding(
    tmp_path: Path, source: str, expected: int
) -> None:
    """Return failure when either security checker reports a finding.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for this test's controlled files.
    source : str
        Controlled Python source for the parameterized accepted or rejected case.
    expected : int
        Expected integer subprocess exit status for the selected controlled suite.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Each source fixture isolates a clean case or one finding category.

    Regression: security findings being lost at the command exit status.
    """
    sample = tmp_path / "sample.py"
    sample.write_text(source, encoding="utf-8")
    assert run_security_checks.main([str(sample)]) == expected
