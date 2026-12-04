# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the display surface of an xy component region times a z component interval."""

from __future__ import annotations

import warnings
from collections import Counter

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.sso.plotting import component_product_mesh

_RECTANGLE = [[-1.0, -2.0], [1.0, -2.0], [1.0, 2.0], [-1.0, 2.0]]


def _signed_volume(vertices: FloatArray, faces: IntArray) -> float:
    """Return the signed volume that outward-oriented triangles enclose."""
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)


def test_component_product_mesh_encloses_the_accepted_rectangle_times_interval() -> None:
    """The closed prism over accepted samples encloses area times length and drops rejected rows."""
    # Accepted rows: a 2 by 4 rectangle (area 8) times z in [-3, 3] (length 6), so volume 48.
    # Integer labels must act as a mask, not as row indices. This is the ``rectangle`` case of
    # the reference vector file ``G252-component-product-mesh.json``.
    mesh = component_product_mesh(
        [*_RECTANGLE, [100.0, 100.0]], [1, 1, 1, 1, 0], [[-3.0], [3.0], [100.0]], [1, 1, 0]
    )
    assert mesh.has_definition
    assert mesh.product_dimension == 3
    assert mesh.faces.shape == (12, 3)  # A 4-vertex hull gives 4 * 4 - 4 triangles.
    assert mesh.vertices.shape == (8, 3)
    assert not np.any(mesh.vertices == 100.0)
    assert_allclose(_signed_volume(mesh.vertices, mesh.faces), 48.0, rtol=0.0, atol=1e-12)
    # A closed, consistently oriented surface holds each directed edge and its reverse once.
    edges = Counter((int(face[i]), int(face[(i + 1) % 3])) for face in mesh.faces for i in range(3))
    assert all(count == 1 for count in edges.values())
    assert all((end, start) in edges for start, end in edges)


@pytest.mark.parametrize(
    ("xy_samples", "z_samples", "dimension"),
    [
        ([[2.0, 0.0]], [[0.0]], 0),
        ([[2.0, 0.0]], [[-1.0], [1.0]], 1),
        (_RECTANGLE, [[3.0]], 2),
    ],
    ids=["point", "line", "plane"],
)
def test_component_product_mesh_reports_lower_dimensional_products_without_faces(
    xy_samples: list[list[float]], z_samples: list[list[float]], dimension: int
) -> None:
    """A defined point, line, or plane product reports its dimension and has no faces."""
    mesh = component_product_mesh(
        xy_samples, [True] * len(xy_samples), z_samples, [True] * len(z_samples)
    )
    assert mesh.has_definition
    assert mesh.product_dimension == dimension
    assert mesh.faces.shape == (0, 3)


@pytest.mark.parametrize(
    ("xy_samples", "xy_inside", "z_samples", "z_inside", "flags"),
    [
        (_RECTANGLE, [1, 1, 1, 1], np.empty((0, 1)), [], (True, False)),
        (_RECTANGLE, [0, 0, 0, 0], [[-3.0], [3.0]], [1, 1], (False, True)),
        (np.empty((0, 2)), [], np.empty((0, 1)), [], (False, False)),
    ],
    ids=["xy-only", "z-only", "empty"],
)
def test_component_product_mesh_keeps_each_available_projection(
    xy_samples: ArrayLike,
    xy_inside: list[int],
    z_samples: ArrayLike,
    z_inside: list[int],
    flags: tuple[bool, bool],
) -> None:
    """One missing component keeps the other projection flag and defines no product."""
    mesh = component_product_mesh(xy_samples, xy_inside, z_samples, z_inside)
    assert mesh.projection_defined == flags
    assert mesh.has_definition is False
    assert mesh.vertices.shape == (0, 3)
    assert mesh.faces.shape == (0, 3)
    assert mesh.product_dimension is None


def test_component_product_mesh_reports_overflowing_orientation_as_unavailable() -> None:
    """An overflowed hull orientation gives an unavailable dimension and no faces, silently."""
    # The coordinate differences reach 2e308, beyond the float64 maximum.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mesh = component_product_mesh(
            [[-1e308, 0.0], [1e308, 0.0], [0.0, 1e308]], [1, 1, 1], [[0.0], [1.0]], [1, 1]
        )
    assert mesh.has_definition
    assert mesh.product_dimension is None
    assert mesh.faces.shape == (0, 3)
    assert mesh.vertices.shape == (6, 3)


@pytest.mark.parametrize(
    ("xy_samples", "xy_inside", "z_samples", "z_inside", "message"),
    [
        ([[0.0, 0.0, 0.0]], [1], [[0.0]], [1], "xy_samples"),
        ([[0.0, 0.0]], [1, 1], [[0.0]], [1], "xy_inside"),
        ([[0.0, 0.0]], [1], [[0.0, 1.0]], [1], "z_samples"),
        ([[0.0, 0.0]], [1], [[0.0]], [1, 0], "z_inside"),
        ([[0.0, 0.0], [np.nan, 1.0]], [1, 0], [[0.0]], [1], "xy_samples"),
    ],
    ids=["xy-columns", "xy-labels", "z-columns", "z-labels", "nan-in-rejected-row"],
)
def test_component_product_mesh_rejects_malformed_samples(
    xy_samples: list[list[float]],
    xy_inside: list[int],
    z_samples: list[list[float]],
    z_inside: list[int],
    message: str,
) -> None:
    """Malformed samples or labels, also a NaN in a rejected row, raise a named ``ValueError``."""
    with pytest.raises(ValueError, match=f"^{message} must"):
        component_product_mesh(xy_samples, xy_inside, z_samples, z_inside)
