"""Test component shape augmentation within current bounds.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pytest

from designopt.sso import (
    Box,
    ComponentLayout,
    ComponentSsoOptions,
    DesignEvaluation,
    PlanarRegion,
    RegionDefinition,
    SamplingResult,
    ShapeSamplingControls,
    ShapeType,
    optimize_components,
)
from designopt.sso.component import sample_component_shapes


def _regions_with_excluded_shapes() -> tuple[PlanarRegion, PlanarRegion]:
    """Supply inside and excluded boundary evidence in noncontiguous coordinates."""
    membership = np.array([False, True, True, False, False])
    shape = np.ones(5, dtype=bool)
    return (
        PlanarRegion(
            Box([0], [1]),
            definition=RegionDefinition(
                np.array([[0.1], [0.25], [0.5], [0.75], [0.9]]), membership, shape
            ),
            sampling_bounds=Box([0.25], [0.75]),
        ),
        PlanarRegion(
            Box([0, 0], [1, 1]),
            definition=RegionDefinition(
                np.array([[0.1, 0.1], [0.2, 0.3], [0.4, 0.5], [0.6, 0.7], [0.9, 0.9]]),
                membership,
                shape,
            ),
            sampling_bounds=Box([0.2, 0.3], [0.6, 0.7]),
        ),
    )


@pytest.mark.parametrize("shape_type, row_limit", [(ShapeType.SIMPLE, 3), (ShapeType.ADVANCED, 6)])
def test_default_shapes_preserve_eligible_evidence_within_component_bounds(
    shape_type: ShapeType, row_limit: int
) -> None:
    """Omit excluded extrema beyond the box while retaining in-box outside evidence."""
    box = Box([0.2, 0.25, 0.3], [0.6, 0.75, 0.7])
    shapes = sample_component_shapes(
        _regions_with_excluded_shapes(),
        ComponentLayout(([1], [0, 2]), 3),
        box,
        shape_type,
        np.random.default_rng(19),
        controls=ShapeSamplingControls(maximum_shape_samples=row_limit),
    ).samples
    assert shapes.shape == (row_limit, 3)
    assert np.all(np.isfinite(shapes))
    assert np.all(shapes >= box.lower) and np.all(shapes <= box.upper)
    np.testing.assert_allclose(shapes.min(axis=0), [0.2, 0.25, 0.3], atol=1e-12)
    np.testing.assert_allclose(shapes.max(axis=0), [0.6, 0.75, 0.7], atol=1e-12)


@pytest.mark.parametrize("shape_type, row_limit", [(ShapeType.SIMPLE, 2), (ShapeType.ADVANCED, 5)])
def test_shape_budget_applies_to_total_eligible_augmentation_rows(
    shape_type: ShapeType, row_limit: int
) -> None:
    """The combined inside/outside or component rows must fit one total budget."""
    with pytest.raises(ValueError, match="maximum_shape_samples"):
        sample_component_shapes(
            _regions_with_excluded_shapes(),
            ComponentLayout(([1], [0, 2]), 3),
            Box([0.2, 0.25, 0.3], [0.6, 0.75, 0.7]),
            shape_type,
            np.random.default_rng(19),
            controls=ShapeSamplingControls(maximum_shape_samples=row_limit),
        )


@pytest.mark.parametrize("shape_type", [ShapeType.SIMPLE, ShapeType.ADVANCED])
def test_excluded_shapes_outside_the_box_do_not_consume_shape_budget(shape_type: ShapeType) -> None:
    """A region with no eligible boundary evidence returns no augmentation rows."""
    region = PlanarRegion(
        Box([0], [1]),
        definition=RegionDefinition([[0.1], [0.9]], [False, False], [True, True]),
        sampling_bounds=Box([0.4], [0.6]),
    )
    shapes = sample_component_shapes(
        (region,),
        ComponentLayout(([0],), 1),
        Box([0.4], [0.6]),
        shape_type,
        np.random.default_rng(1),
        controls=ShapeSamplingControls(maximum_shape_samples=0),
    ).samples
    assert shapes.shape == (0, 1)


def _strictly_good(points: np.ndarray) -> DesignEvaluation:
    """Label every evaluated controlled design acceptable and useful."""
    return DesignEvaluation(-np.ones((len(points), 1)), np.empty((len(points), 0)))


def _fixed_shape_sampler(rows: list[list[float]]) -> object:
    """Return a custom shape sampler that reports fixed rows and no sampling work."""

    def sampler(*args: object, controls: ShapeSamplingControls) -> SamplingResult:
        points = np.asarray(rows, dtype=float)
        return SamplingResult(points, np.empty((0, points.shape[1])), 0, 0)

    return sampler


@pytest.mark.parametrize("outside", [0.3, np.nextafter(0.4, -np.inf)])
def test_custom_shape_sampler_rows_outside_current_box_are_rejected(outside: float) -> None:
    """Custom augmentation cannot exceed the current box, even by one representable step."""
    with pytest.raises(ValueError, match="shape_sampler"):
        optimize_components(
            _strictly_good,
            [0.5],
            Box([0], [1]),
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                maximum_exploration_iterations=1,
                maximum_consolidation_iterations=0,
                number_samples=1,
                growth_rate=0.1,
                adaptive_growth=False,
                shape_sampler=_fixed_shape_sampler([[outside]]),
            ),
            rng=np.random.default_rng(2),
        )


def test_custom_shape_sampler_cannot_exceed_total_row_budget() -> None:
    """Valid custom coordinates remain subject to the total shape row cap."""
    with pytest.raises(ValueError, match="maximum_shape_samples"):
        optimize_components(
            _strictly_good,
            [0.5],
            Box([0], [1]),
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                maximum_exploration_iterations=1,
                maximum_consolidation_iterations=0,
                number_samples=1,
                growth_rate=0.1,
                adaptive_growth=False,
                maximum_shape_samples=2,
                shape_sampler=_fixed_shape_sampler([[0.45], [0.5], [0.55]]),
            ),
            rng=np.random.default_rng(2),
        )


def test_custom_advanced_complements_outside_current_box_are_rejected() -> None:
    """Complement coordinates must satisfy the current box before boundary assembly."""
    with pytest.raises(ValueError, match="shape complements"):
        sample_component_shapes(
            _regions_with_excluded_shapes(),
            ComponentLayout(([1], [0, 2]), 3),
            Box([0.2, 0.25, 0.3], [0.6, 0.75, 0.7]),
            ShapeType.ADVANCED,
            np.random.default_rng(1),
            controls=ShapeSamplingControls(
                candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                    np.tile([0.1, 0.5, 0.5], (count, 1)), np.empty((0, 3)), count, 1
                ),
            ),
        )
