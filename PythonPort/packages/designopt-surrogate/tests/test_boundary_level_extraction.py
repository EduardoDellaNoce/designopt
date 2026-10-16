"""Check level-set extraction against affine fields with known boundary position and area.

An affine score field gives a plane or a line at a known coordinate.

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
from designopt.surrogate.classifier_plotting import plot_classifier_decision_boundary_2d
from designopt.surrogate.plotting_geometry import _marching_tetrahedra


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
class AffineScore:
    """Provide the first coordinate as the decision score."""

    design_samples: FloatArray

    def decision_function(self, designs: FloatArray) -> FloatArray:
        """Return the first coordinate of every design."""
        return designs[:, 0]


def test_marching_tetrahedra_preserves_analytic_plane_position_and_area() -> None:
    """A complete extracted plane has unit area and x=0.25 for every vertex."""
    grids = np.meshgrid([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], [0.0, 0.5, 1.0], indexing="ij")
    faces = _marching_tetrahedra(*grids, grids[0], 0.25)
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


def test_classifier_two_dimensional_contour_lies_on_the_affine_level(
    agg_figure: Figure,
) -> None:
    """A three-by-three grid of the score x places the 0.25 contour at x=0.25."""
    axes = agg_figure.subplots()
    field = AffineScore(np.array([[0.0, 0.0], [1.0, 1.0]]))
    contour = plot_classifier_decision_boundary_2d(
        axes,
        field,
        field.design_samples,
        resolution=3,
        level=0.25,
    )
    assert contour
    segments = contour[0].allsegs[0]  # type: ignore[attr-defined]
    assert segments
    np.testing.assert_allclose(np.concatenate(segments)[:, 0], 0.25, atol=1e-12)
