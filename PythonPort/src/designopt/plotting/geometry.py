"""Convex-hull, ellipse, and ellipsoid plotting helpers.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D

from designopt.core._arrays import FloatArray, IntArray, as_samples, as_vector
from designopt.geometry.ellipsoid import Ellipsoid, ellipsoid_3d


def _indices(value: object, dimension: int) -> IntArray:
    indices = np.asarray(value, dtype=np.int64)
    if indices.ndim == 1:
        indices = indices[:, None]
    if indices.ndim != 2 or indices.shape[1] != dimension:
        raise ValueError("hull indices must have one column per dimension")
    return indices


def plot_convex_hull_1d(
    axes: Axes,
    hull_samples: object,
    hull_indices: object,
    **line_options: object,
) -> Line2D:
    """Plot a one-dimensional convex hull on a horizontal axis."""

    samples = as_samples(hull_samples)
    indices = _indices(hull_indices, 1).reshape(-1)
    selected = samples[indices, 0]
    options: dict[str, Any] = {"marker": "o"}
    options.update(cast(dict[str, Any], line_options))
    (line,) = axes.plot(selected, np.zeros(selected.size), **options)
    return line


def plot_convex_hull_2d(
    axes: Axes,
    hull_samples: object,
    hull_indices: object,
    **collection_options: object,
) -> LineCollection:
    """Plot two-dimensional convex-hull edges."""

    samples = as_samples(hull_samples)
    indices = _indices(hull_indices, 2)
    options = cast(dict[str, Any], collection_options)
    collection = LineCollection(list(samples[indices]), **options)
    axes.add_collection(collection)
    axes.autoscale_view()
    return collection


def plot_convex_hull_3d(
    axes: Axes3D,
    hull_samples: object,
    hull_indices: object,
    **collection_options: object,
) -> Poly3DCollection:
    """Plot triangular facets of a three-dimensional convex hull."""

    samples = as_samples(hull_samples)
    indices = _indices(hull_indices, 3)
    options: dict[str, Any] = {"alpha": 0.25}
    options.update(cast(dict[str, Any], collection_options))
    collection = Poly3DCollection(list(samples[indices]), **options)
    axes.add_collection3d(collection)
    axes.auto_scale_xyz(samples[:, 0], samples[:, 1], samples[:, 2])
    return collection


def plot_circle_2d(
    axes: Axes,
    center: object,
    radius: float,
    **patch_options: object,
) -> Circle:
    """Plot a circle and return its Matplotlib patch."""

    center_value = as_vector(center, name="center", size=2)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    options = cast(dict[str, Any], patch_options)
    patch = Circle((float(center_value[0]), float(center_value[1])), radius, **options)
    axes.add_patch(patch)
    axes.autoscale_view()
    return patch


def plot_ellipse_2d(
    axes: Axes,
    center: object,
    semi_axes: object,
    theta: float = 0.0,
    **patch_options: object,
) -> Ellipse:
    """Plot a counterclockwise-rotated ellipse and return its patch."""

    center_value = as_vector(center, name="center", size=2)
    axes_value = as_vector(semi_axes, name="semi_axes", size=2)
    if np.any(axes_value <= 0) or not np.isfinite(theta):
        raise ValueError("semi axes must be positive and theta finite")
    options = cast(dict[str, Any], patch_options)
    patch = Ellipse(
        (float(center_value[0]), float(center_value[1])),
        width=2 * axes_value[0],
        height=2 * axes_value[1],
        angle=float(np.degrees(theta)),
        **options,
    )
    axes.add_patch(patch)
    axes.autoscale_view()
    return patch


def plot_ellipsoid_3d(
    axes: Axes3D,
    center: object,
    semi_axes: object,
    alpha: float = 0.0,
    beta: float = 0.0,
    gamma: float = 0.0,
    *,
    resolution: int = 40,
    **surface_options: object,
) -> object:
    """Plot a rotated ellipsoid as a Matplotlib 3-D surface."""

    if resolution < 4:
        raise ValueError("resolution must be at least four")
    geometry = ellipsoid_3d(center, semi_axes, alpha, beta, gamma)
    if not isinstance(geometry, Ellipsoid):
        raise TypeError("ellipsoid geometry construction returned response values")
    u = np.linspace(0.0, 2 * np.pi, 2 * resolution)
    v = np.linspace(0.0, np.pi, resolution)
    unit = np.stack(
        (
            np.outer(np.cos(u), np.sin(v)),
            np.outer(np.sin(u), np.sin(v)),
            np.outer(np.ones_like(u), np.cos(v)),
        ),
        axis=-1,
    )
    points: FloatArray = unit @ np.diag(geometry.semi_axes) @ geometry.rotation.T
    points += geometry.center
    options = cast(dict[str, Any], surface_options)
    return axes.plot_surface(points[..., 0], points[..., 1], points[..., 2], **options)


def plot_sphere_3d(
    axes: Axes,
    center: object,
    radius: float,
    *,
    resolution: int = 40,
    **surface_options: object,
) -> object:
    """Plot a sphere as a Matplotlib 3-D surface."""

    options = cast(dict[str, Any], surface_options)
    return plot_ellipsoid_3d(
        axes,
        center,
        np.full(3, radius, dtype=np.float64),
        resolution=resolution,
        **options,
    )


def shaded_region_polygon(
    x: object,
    lower: object,
    upper: object,
) -> FloatArray:
    """Build a closed polygon for a line-wise shaded interval."""

    x_values = as_vector(x, name="x")
    lower_values = as_vector(lower, name="lower", size=x_values.size)
    upper_values = as_vector(upper, name="upper", size=x_values.size)
    return np.column_stack(
        (
            np.concatenate((x_values, x_values[::-1])),
            np.concatenate((lower_values, upper_values[::-1])),
        )
    )


def plot_line_with_shaded_region(
    axes: Axes,
    x: object,
    line: object,
    upper_difference: object,
    lower_difference: object | None = None,
    *,
    line_options: dict[str, Any] | None = None,
    region_options: dict[str, Any] | None = None,
) -> tuple[Line2D, PolyCollection]:
    """Plot a line with upper/lower difference bands."""

    x_values = as_vector(x, name="x")
    y_values = as_vector(line, name="line", size=x_values.size)
    upper_delta = as_vector(upper_difference, name="upper_difference", size=x_values.size)
    lower_delta = (
        upper_delta
        if lower_difference is None
        else as_vector(lower_difference, name="lower_difference", size=x_values.size)
    )
    polygon = shaded_region_polygon(x_values, y_values - lower_delta, y_values + upper_delta)
    region_defaults: dict[str, Any] = {"alpha": 0.25}
    region_defaults.update(region_options or {})
    region = PolyCollection([polygon], **region_defaults)
    axes.add_collection(region)
    (line_artist,) = axes.plot(x_values, y_values, **(line_options or {}))
    axes.autoscale_view()
    return line_artist, region
