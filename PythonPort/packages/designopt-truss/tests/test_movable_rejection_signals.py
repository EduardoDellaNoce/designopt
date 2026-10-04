"""Check movable-truss rejection and unavailable-property response signals.

One axial bar has an analytic extension, mass, and stress. Collapsed and unsupported geometry
reject only their design rows. Numerical range errors remain explicit failures.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.core import CallableMapping, deficit_to_label_score, measure_to_deficit
from designopt.truss import (
    TrussApplicationDefinition,
    TrussDesignRejectedError,
    TrussModel,
    analyze_truss,
    evaluate_movable_node_truss,
)


def _movable_bar() -> TrussApplicationDefinition:
    """Create one movable axial bar with its transverse coordinate supported."""
    return TrussApplicationDefinition(
        [[0.0, 0.0], [np.nan, np.nan]],
        [[True, True], [False, True]],
        [[0.0, 0.0], [10.0, 0.0]],
        [[0, 1]],
    )


def test_mixed_movable_truss_batch_rejects_only_bad_geometry() -> None:
    """Analytic bar responses coexist with collapsed and mechanism rejection rows."""
    definition = _movable_bar()

    def responses(designs: np.ndarray) -> np.ndarray:
        """Evaluate the controlled two-unit-area, hundred-unit-modulus bar."""
        return evaluate_movable_node_truss(
            designs, definition, cross_section_areas=2.0, young_moduli=100.0, density=3.0
        )

    mapped = CallableMapping(responses).response([[2.0, 0.0], [0.0, 0.0], [0.0, 2.0]])
    np.testing.assert_allclose(mapped.performance[0, :3], [0.1, 12.0, 5.0], atol=1e-12)
    assert np.isneginf(mapped.performance[0, 3])
    assert np.isposinf(mapped.performance[1:]).all()
    deficits, _ = measure_to_deficit(mapped.performance, upper_limit=[0.2, 20.0, 6.0, 1.0])
    labels, scores = deficit_to_label_score(deficits)
    np.testing.assert_array_equal(labels, [True, False, False])
    assert scores[0] < 0.0
    assert np.isposinf(scores[1:]).all()


def test_available_only_layout_still_preserves_rejection_rows() -> None:
    """Omitting unavailable properties does not erase explicit geometry rejection."""
    responses = evaluate_movable_node_truss(
        [[2.0, 0.0], [0.0, 0.0]],
        _movable_bar(),
        cross_section_areas=2.0,
        young_moduli=100.0,
        available_measures_only=True,
    )
    np.testing.assert_allclose(responses[0], [0.1, 5.0], atol=1e-12)
    assert np.isposinf(responses[1]).all()


def test_empty_movable_truss_keeps_default_column_layout() -> None:
    """An empty batch declares displacement, mass, stress, and buckling columns."""
    responses = evaluate_movable_node_truss(
        np.empty((0, 2)), _movable_bar(), cross_section_areas=2.0, young_moduli=100.0
    )
    assert responses.shape == (0, 4)


def test_structural_failure_has_a_typed_rejection_reason() -> None:
    """The low-level solver identifies collapsed geometry without relying on message parsing."""
    model = TrussModel(
        [[0.0, 0.0], [0.0, 0.0]],
        [[0, 1]],
        2.0,
        100.0,
        [[0.0, 0.0], [10.0, 0.0]],
        [[True, True], [False, True]],
    )
    with pytest.raises(TrussDesignRejectedError):
        analyze_truss(model)


def test_unrepresentable_mass_is_not_a_structural_rejection() -> None:
    """A valid geometry with overflowing mass raises a range error instead of returning infinity."""
    with pytest.raises(ValueError, match="mass") as failure:
        evaluate_movable_node_truss(
            [[2.0, 0.0]],
            _movable_bar(),
            cross_section_areas=2.0,
            young_moduli=100.0,
            density=1e308,
        )
    assert not isinstance(failure.value, TrussDesignRejectedError)


def test_unrepresentable_displacement_is_not_a_structural_rejection() -> None:
    """A rigid bar with an unrepresentable extension raises a numeric range diagnostic."""
    definition = TrussApplicationDefinition(
        [[0.0, 0.0], [np.nan, np.nan]],
        [[True, True], [False, True]],
        [[0.0, 0.0], [1e308, 0.0]],
        [[0, 1]],
    )
    with np.errstate(over="ignore"), pytest.raises(ValueError, match="displacement") as failure:
        evaluate_movable_node_truss(
            [[1.0, 0.0]], definition, cross_section_areas=1.0, young_moduli=1e-308
        )
    assert not isinstance(failure.value, TrussDesignRejectedError)
