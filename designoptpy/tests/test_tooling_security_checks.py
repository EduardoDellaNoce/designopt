# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the security entry point and its credential-name rule with controlled source files."""

from __future__ import annotations

from pathlib import Path

import pytest

import run_security_checks


# These credential names lie outside the rules of the external scanner.
@pytest.mark.parametrize(
    "source",
    ['api_key = "embedded"\n', 'APIKEY = "embedded"\n', 'private_key: str = "embedded"\n'],
)
def test_string_assigned_to_extra_credential_name_is_reported(source: str) -> None:
    """A string literal assigned to an API or private key name is reported with its location."""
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
    """Environment lookups, empty values, and unrelated names are not reported as credentials."""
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
    """The security entry point fails when Bandit or the credential-name rule reports a finding."""
    sample = tmp_path / "sample.py"
    sample.write_text(source, encoding="utf-8")
    assert run_security_checks.main([str(sample)]) == expected


def test_default_scope_covers_development_member_sources_but_not_their_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A development member without ``src`` adds its import-root folders, not its tests."""
    examples = tmp_path / "examples"
    (examples / "lessons").mkdir(parents=True)
    (examples / "tests").mkdir()
    (examples / "pyproject.toml").write_text(
        '[project]\nname = "examples"\nversion = "0.1.0"\n', encoding="utf-8"
    )
    (examples / "lessons" / "lesson.py").write_text("", encoding="utf-8")
    (examples / "tests" / "test_lesson.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(run_security_checks, "PYTHON_ROOT", tmp_path)
    scope = run_security_checks.workspace_scope()
    assert examples.resolve() / "lessons" in scope
    assert not any(path.is_relative_to(examples.resolve() / "tests") for path in scope)
