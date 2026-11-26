# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test the display surface of an xy component region times a z component interval.

``component_product_mesh`` extrudes the accepted xy samples between the smallest and the
largest accepted z value and closes them with a prism over their convex hull. Small hand-checked
fixtures give the volumes, the dimensions, and the per-projection flags. The function draws no
figure.
"""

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
    """Return the signed volume that the triangles enclose, by the divergence theorem.

    Parameters
    ----------
    vertices : FloatArray, shape (n_vertices, 3)
        Triangle corners.
    faces : IntArray, shape (n_faces, 3)
        Zero-based vertex rows of each triangle.

    Returns
    -------
    float
        ``sum(a . (b x c)) / 6`` over the triangles ``(a, b, c)``. It is positive when every
        triangle is ordered so that its normal points outward.
    """
    a, b, c = (vertices[faces[:, k]] for k in range(3))
    return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)


def test_component_product_mesh_encloses_the_accepted_rectangle_times_interval() -> None:
    """Verify that the closed prism over an accepted rectangle encloses area times length.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The accepted xy rows are a 2 by 4 rectangle (area 8). The accepted z values are -3 and 3
    (length 6), so the prism volume is 48. The rejected xy outlier ``[100, 100]`` and the
    rejected z value 100 must not enter the vertices. The labels are integer lists, so the
    test also checks that numeric labels act as a mask: read as row indices, ``[1, 1, 1, 1, 0]``
    would select rows 1, 1, 1, 1, and 0. A rectangle hull has four vertices, so the surface
    has ``4 * 4 - 4 = 12`` triangles. A closed, consistently oriented surface holds every
    directed edge once and its reverse once. This is the ``rectangle`` case of the reference
    vector file ``G252-component-product-mesh.json``.

    Regression: Prevent rejected outliers, numeric labels read as row indices, or misoriented
    or missing faces from changing the product surface.
    """
    mesh = component_product_mesh(
        [*_RECTANGLE, [100.0, 100.0]], [1, 1, 1, 1, 0], [[-3.0], [3.0], [100.0]], [1, 1, 0]
    )
    assert mesh.has_definition
    assert mesh.product_dimension == 3
    assert mesh.faces.shape == (12, 3)
    assert mesh.vertices.shape == (8, 3)
    assert not np.any(mesh.vertices == 100.0)
    assert_allclose(_signed_volume(mesh.vertices, mesh.faces), 48.0, rtol=0.0, atol=1e-12)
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
    """Verify that a defined point, line, or plane has its dimension and no faces.

    Parameters
    ----------
    xy_samples : list of list of float
        Accepted xy rows of the case.
    z_samples : list of list of float
        Accepted z rows of the case.
    dimension : int
        Expected affine dimension of the sampled product.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    One xy point at one z value is a point (0). One xy point over a z range is a vertical line
    (1). A rectangle at one z value is a plane (2). None of them spans a volume, so none has a
    closed surface, but each product is defined.

    Regression: Prevent a defined point, line, or plane from being presented as a solid.
    """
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
    """Verify that one missing component keeps the other flag and defines no product.

    Parameters
    ----------
    xy_samples, xy_inside : array_like, list of int
        xy rows and their labels.
    z_samples, z_inside : array_like, list of int
        z rows and their labels.
    flags : tuple of bool
        Expected ``projection_defined``.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A projection is defined by its own accepted samples. A product needs both, so each case
    has no definition, empty vertices and faces, and an unavailable dimension.

    Regression: Prevent one missing component from erasing the other projection, or empty
    evidence from being presented as a product.
    """
    mesh = component_product_mesh(xy_samples, xy_inside, z_samples, z_inside)
    assert mesh.projection_defined == flags
    assert mesh.has_definition is False
    assert mesh.vertices.shape == (0, 3)
    assert mesh.faces.shape == (0, 3)
    assert mesh.product_dimension is None


def test_component_product_mesh_reports_overflowing_orientation_as_unavailable() -> None:
    """Verify that an overflowed orientation value gives an unavailable dimension, silently.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The coordinate differences reach ``2e308``, beyond the float64 maximum, so the orientation
    value of the hull is not finite. The function then cannot decide a hull or a dimension. It
    keeps the six extruded vertices, draws no face, and emits no ``RuntimeWarning``.

    Regression: Prevent an overflowed orientation from deciding a hull or a dimension.
    """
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
    """Verify that malformed samples or labels raise ``ValueError`` with the named input.

    Parameters
    ----------
    xy_samples, xy_inside, z_samples, z_inside : list
        Inputs of the case; exactly one of them is malformed.
    message : str
        Name of the input that the error text starts with.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The five cases cover the four error texts: three xy columns, one xy label too many, two
    z columns, one z label too many, and a NaN in a rejected xy row. A rejected row must still
    be finite, because NaN evidence is malformed data.

    Regression: Prevent malformed evidence from being accepted silently.
    """
    with pytest.raises(ValueError, match=f"^{message} must"):
        component_product_mesh(xy_samples, xy_inside, z_samples, z_inside)
