"""Exercise numerical work and discovery through the deferred SSO facade.

Public exports load when requested. Their numerical contracts remain unchanged.
Solution Space Optimization (SSO) searches for acceptable design regions.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import pytest
from numpy.testing import assert_allclose

import designopt.sso as sso


def test_public_box_measure_uses_the_requested_numerical_export() -> None:
    """A two-by-three box has volume six through the package's public exports."""
    box = sso.Box([0.0, 0.0], [2.0, 3.0])
    assert_allclose(sso.box_measure_volume(box), 6.0, rtol=1e-12)


def test_public_schema_rejects_an_unavailable_validity_column() -> None:
    """The public schema validates its final-column role without model work."""
    with pytest.raises(ValueError, match="performance"):
        sso.EvaluationSchema(performance_width=1, performance_validity_column=1)


def test_interactive_discovery_lists_requested_capabilities() -> None:
    """Completion can discover numerical and plotting names before requesting values."""
    assert {"Box", "EvaluationSchema"}.issubset(dir(sso))


def test_unknown_public_export_reports_the_requested_name() -> None:
    """An unavailable capability raises AttributeError with its stable name token."""
    name = "unavailable_export"
    with pytest.raises(AttributeError, match="unavailable_export"):
        getattr(sso, name)
