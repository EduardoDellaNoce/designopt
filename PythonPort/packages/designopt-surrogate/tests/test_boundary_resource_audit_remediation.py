"""Check bounded boundary extraction without changing scientific grid resolution.

An affine score field gives a plane with known position and area.
A densely crossed field exercises explicit screening and retained-triangle limits.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from designopt.core.arrays import FloatArray
from designopt.core.geometry import Box
from designopt.core.resources import ResourceBudgetPolicy
from designopt.surrogate import plot_surrogate_boundary, plot_top_down_iteration_progress
from designopt.surrogate.classifier_plotting import (
    plot_classifier_decision_boundary_2d,
    plot_classifier_decision_boundary_3d,
)
from designopt.surrogate.models import Prediction
from designopt.surrogate.plotting_geometry import _marching_tetrahedra
from designopt.surrogate.top_down import (
    CandidateMode,
    TopDownActiveLearningResult,
    TopDownIteration,
)


@pytest.fixture
def agg_figure() -> Iterator[Figure]:
    """Provide an invisible figure and release its artists after success or failure."""
    figure = Figure()
    FigureCanvasAgg(figure)
    try:
        yield figure
    finally:
        figure.clear()
        plt.close(figure)


@dataclass
class GridField:
    """Provide an affine plane or a checkerboard of positive and negative responses."""

    design_samples: FloatArray
    dense: bool = False

    def decision_function(self, designs: FloatArray) -> FloatArray:
        """Return the first coordinate or alternating signs on the five-node grid."""
        if self.dense:
            parity = np.sum(np.rint(4 * designs).astype(int), axis=1) % 2
            return np.asarray(1 - 2 * parity, dtype=np.float64)
        return designs[:, 0]

    def predict(self, designs: FloatArray) -> Prediction:
        """Return one prediction column with the same controlled decision score."""
        return Prediction(self.decision_function(designs)[:, None])

    def fit(self, designs: FloatArray, measures: FloatArray) -> GridField:
        """Retain the fixture's supplied designs without changing its analytic field."""
        del measures
        self.design_samples = designs.copy()
        return self

    def copy(self) -> GridField:
        """Return an independent retained-data model for the progress snapshot."""
        return GridField(self.design_samples.copy(), self.dense)


def test_marching_tetrahedra_preserves_analytic_plane_position_and_area() -> None:
    """A complete extracted plane has unit area and x=0.25 for every vertex."""
    grids = np.meshgrid([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], [0.0, 0.5, 1.0], indexing="ij")
    faces = _marching_tetrahedra(
        *grids,
        grids[0],
        0.25,
        resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=10000),
    )
    assert faces
    vertices = np.asarray(faces)
    np.testing.assert_allclose(vertices[..., 0], 0.25, atol=1e-12)
    assert np.all(vertices >= -1e-12) and np.all(vertices <= 1 + 1e-12)
    areas = (
        np.linalg.norm(
            np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]), axis=1
        )
        / 2
    )
    np.testing.assert_allclose(np.sum(areas), 1, atol=1e-12)


def test_marching_tetrahedra_checks_screening_storage_before_extraction() -> None:
    """Even a coarse crossed field must account for its screening workspace."""
    grids = np.meshgrid([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], [0.0, 0.5, 1.0], indexing="ij")
    with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
        _marching_tetrahedra(
            *grids,
            grids[0],
            0.25,
            resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=2000),
        )


def test_marching_tetrahedra_stops_dense_triangle_retention_at_the_byte_limit() -> None:
    """A grid that fits screening storage must still reject excessive triangle payload."""
    grids = np.meshgrid(*([np.linspace(0, 1, 5)] * 3), indexing="ij")
    scores = 1 - 2 * (np.indices((5, 5, 5)).sum(axis=0) % 2)
    policy = ResourceBudgetPolicy(maximum_memory_estimate_bytes=20000)
    with pytest.raises(OverflowError, match="boundary triangle storage"):
        _marching_tetrahedra(*grids, scores.astype(float), 0.0, resource_policy=policy)


@pytest.mark.parametrize("route", ["surrogate", "classifier"])
def test_public_three_dimensional_boundary_uses_the_scoped_geometry_allowance(
    route: str, agg_figure: Figure
) -> None:
    """Both public routes admit the same dense grid only with sufficient byte allowance.

    The allowance covers screening arrays and retained triangles.
    The five nodes per axis stay fixed while the permitted storage changes.
    """
    axes = agg_figure.add_subplot(projection="3d")
    field = GridField(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]), dense=True)
    for allowance, succeeds in ((20000, False), (200000, True)):
        policy = ResourceBudgetPolicy(maximum_memory_estimate_bytes=allowance)
        if route == "surrogate":

            def draw(policy: ResourceBudgetPolicy) -> object:
                """Draw the retained-model boundary with the selected policy."""
                return plot_surrogate_boundary(
                    axes, field, 0.0, interpolation_points=5, resource_policy=policy
                )
        else:

            def draw(policy: ResourceBudgetPolicy) -> object:
                """Draw the decision-score boundary with the selected policy."""
                return plot_classifier_decision_boundary_3d(
                    axes, field, field.design_samples, resolution=5, resource_policy=policy
                )

        if succeeds:
            surface = draw(policy)
            assert surface is not None
            agg_figure.canvas.draw()
        else:
            with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
                draw(policy)


def test_classifier_two_dimensional_policy_can_limit_and_admit_the_same_grid(
    agg_figure: Figure,
) -> None:
    """An eight-row allowance rejects the same three-by-three grid admitted by nine rows.

    The sample limit controls grid admission while the scientific resolution stays fixed.
    """
    axes = agg_figure.subplots()
    field = GridField(np.array([[0.0, 0.0], [1.0, 1.0]]))
    with pytest.raises(OverflowError, match="maximum_samples"):
        plot_classifier_decision_boundary_2d(
            axes,
            field,
            field.design_samples,
            resolution=3,
            level=0.25,
            resource_policy=ResourceBudgetPolicy(maximum_samples=8),
        )
    contour = plot_classifier_decision_boundary_2d(
        axes,
        field,
        field.design_samples,
        resolution=3,
        level=0.25,
        resource_policy=ResourceBudgetPolicy(maximum_samples=9),
    )
    assert contour
    segments = contour[0].allsegs[0]  # type: ignore[attr-defined]
    assert segments
    np.testing.assert_allclose(np.concatenate(segments)[:, 0], 0.25, atol=1e-12)


def test_progress_boundaries_share_the_cache_and_extraction_allowance() -> None:
    """Progress plotting rejects dense geometry and restores the caller's existing figures."""
    field = GridField(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]), dense=True)
    iteration = TopDownIteration(
        iteration=1,
        mode=CandidateMode.LIMIT,
        selected_designs=np.array([[0.5, 0.5, 0.5]]),
        selected_measures=np.array([[1.0]]),
        acquisition=np.array([1.0]),
        candidate_selections=(),
        model_before_update=field,
    )
    result = TopDownActiveLearningResult(
        model=field,
        design_samples=field.design_samples,
        measures=np.array([[1.0], [1.0]]),
        lower_limits=np.array([0.0]),
        upper_limits=np.array([np.inf]),
        initial_rng_state={},
        iterations=(iteration,),
        design_space=Box(np.zeros(3), np.ones(3)),
    )
    existing = set(plt.get_fignums())
    try:
        with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
            plot_top_down_iteration_progress(
                result,
                isosurface_points=5,
                resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=20000),
            )
        assert set(plt.get_fignums()) == existing
    finally:
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)
