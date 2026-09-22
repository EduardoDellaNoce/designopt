"""Behavioral checks for supported release archive identities and completeness.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pytest

from tooling.distributions import artifact_identity, complete_artifact_set


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("designopt-1.2-py3-none-any.whl", ("designopt", "wheel")),
        ("designopt_xray-1.2.tar.gz", ("designopt-xray", "sdist")),
    ],
)
def test_artifact_identity_normalizes_supported_projects(
    filename: str, expected: tuple[str, str]
) -> None:
    """Wheel and sdist naming conventions yield the supported project identity."""
    assert artifact_identity(filename) == expected


@pytest.mark.parametrize(
    "filename",
    ["other-1.0-py3-none-any.whl", "designopt-1.0.zip", "designopt-1.0.whl"],
)
def test_foreign_or_malformed_artifact_is_rejected(filename: str) -> None:
    """An archive cannot silently inherit the library's release policy."""
    with pytest.raises(ValueError):
        artifact_identity(filename)


def test_release_requires_a_wheel_and_sdist_for_each_project() -> None:
    """Duplicates, missing pairs, foreign archives and extras fail completeness."""
    complete = (
        "designopt-1.0-py3-none-any.whl",
        "designopt-1.0.tar.gz",
        "designopt_xray-1.0-py3-none-any.whl",
        "designopt_xray-1.0.tar.gz",
    )
    assert complete_artifact_set(reversed(complete))
    assert not complete_artifact_set(complete[:-1])
    assert not complete_artifact_set((*complete[:-1], complete[0]))
    assert not complete_artifact_set((*complete, "designopt-2.0.tar.gz"))
    assert not complete_artifact_set((*complete[:-1], "other-1.0.tar.gz"))
