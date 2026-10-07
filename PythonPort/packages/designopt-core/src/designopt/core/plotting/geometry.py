"""Plot convex hulls, circles, ellipses, ellipsoids, and shaded line intervals.

Return Matplotlib graphics objects, called artists, attached to the supplied axes. Resolution
controls determine the number of sampled vertices or surface points. Parametric coordinates and
rotation matrices preserve the geometry during plotting.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D

from designopt.core.arrays import FloatArray, IntArray, as_integer_array, as_samples, as_vector
from designopt.core.geometry.ellipsoid import Ellipsoid, ellipsoid_3d
from designopt.core.resources import ResourceBudgetPolicy


def _indices(value: object, dimension: int) -> IntArray:
    """Validate hull indices and return a facet-index matrix of the required width.

    Parameters
    ----------
    value : array_like
        Nonnegative integer point indices. A vector is interpreted as one-column facets.
    dimension : int
        Required number of point indices per facet.

    Returns
    -------
    ndarray of int
        Matrix of shape (n_facets, dimension).

    Raises
    ------
    ValueError
        If entries are not supported integers or the facet matrix has an invalid width.

    Notes
    -----
    Check original values before integer conversion so fractions or complex parts cannot alter
    the selected vertices. Converting a vector to one column preserves one-dimensional endpoints.
    """
    indices = as_integer_array(value, name="hull_indices", minimum=0)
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
    """Plot the endpoint interval of a one-dimensional convex hull on the supplied axes.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    hull_samples, hull_indices : array_like
        One-dimensional samples and hull indices starting at zero for the first point.
    **line_options : object
        Options forwarded to ``axes.plot``.

    Returns
    -------
    matplotlib.lines.Line2D
        Created line graphics object (Matplotlib artist).

    Raises
    ------
    ValueError
        If samples or integer hull indices are invalid.
    IndexError
        If a hull index is outside the sample rows.

    Notes
    -----
    Place the selected one-dimensional endpoints on y=0. Their x coordinates retain the hull's
    interval. The caller supplies its endpoints; this function does not calculate a convex hull.

    ``hull_indices`` contains point indices starting at zero with one column. Keyword options
    are forwarded to :meth:`Axes.plot`; markers default to circles. Returns the created
    :class:`~matplotlib.lines.Line2D`.
    """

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
    """Plot indexed edges of a two-dimensional convex hull on the supplied axes.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    hull_samples, hull_indices : array_like
        Two-dimensional vertices and two-column edge indices starting at zero for the first
        vertex.
    **collection_options : object
        Line-collection properties.

    Returns
    -------
    matplotlib.collections.LineCollection
        Collection added to ``axes``.

    Raises
    ------
    ValueError
        If samples or integer hull indices are invalid.
    IndexError
        If a hull index is outside the sample rows.

    Notes
    -----
    Gather two vertices per edge and create a line collection. Rendering these supplied facets
    preserves their boundary geometry without recalculating the convex hull.

    Each row of ``hull_indices`` selects two vertices using indices starting at zero from the
    ``hull_samples`` matrix, with one sample per row. Collection options are forwarded to
    :class:`~matplotlib.collections.LineCollection`.
    """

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
    """Plot indexed triangular facets of a three-dimensional convex hull on the supplied axes.

    Parameters
    ----------
    axes : Axes3D
        Destination 3-D axes.
    hull_samples, hull_indices : array_like
        Three-dimensional vertices and triangular facet indices starting at zero for the
        first vertex.
    **collection_options : object
        Surface-collection properties.

    Returns
    -------
    Poly3DCollection
        Collection added to ``axes``.

    Raises
    ------
    ValueError
        If samples or integer hull indices are invalid.
    IndexError
        If a hull index is outside the sample rows.

    Notes
    -----
    Gather three vertices per supplied facet. A polygon collection draws those triangles;
    this function does not calculate hull facets from the points.

    Each index row selects three vertices using indices starting at zero. The collection
    defaults to alpha (opacity) 0.25, is added to ``axes``, and the view limits are autoscaled.
    """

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
    *,
    number_points: int = 1_000,
    resource_policy: ResourceBudgetPolicy | None = None,
    **patch_options: object,
) -> Polygon:
    """Plot a circle using the requested number of sampled vertices.

    Equal semi-axis lengths specialize the ellipse parameterization to a circle.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    center : array_like
        Two-value center.
    radius : float
        Positive finite radius.
    number_points : int, default=1000
        Polygon vertex count.
    resource_policy : ResourceBudgetPolicy, optional
        Limit generated vertices and estimated NumPy bytes allocated here before allocation;
        forwarded to :func:`plot_ellipse_2d`.
    **patch_options : object
        Polygon properties.

    Returns
    -------
    matplotlib.patches.Polygon
        Circle patch added to ``axes``.

    Raises
    ------
    ValueError
        If center, radius, or point count is invalid.
    OverflowError
        If generated vertices or known arrays exceed resource_policy.

    ``center`` contains x/y coordinates, ``radius`` is positive and finite, and
    ``number_points`` is at least three. Patch options are forwarded to :func:`plot_ellipse_2d`.
    """

    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be finite and positive")
    options = cast(dict[str, Any], patch_options)
    return plot_ellipse_2d(
        axes,
        center,
        radius,
        0.0,
        number_points=number_points,
        resource_policy=resource_policy,
        **options,
    )


def plot_ellipse_2d(
    axes: Axes,
    center: object,
    semi_axes: object,
    theta: float = 0.0,
    *,
    rotation_angle: float | None = None,
    number_points: int = 1_000,
    resource_policy: ResourceBudgetPolicy | None = None,
    **patch_options: object,
) -> Polygon:
    """Plot a counterclockwise-rotated ellipse and return the polygon attached to the supplied
    axes.

    Rotate parametric semi-axis coordinates around the center. The requested point count
    includes the repeated closing endpoint.

    Scaling unit-circle coordinates, rotating them, and adding the center forms an affine
    transformation: a linear map followed by translation. This map creates the ellipse without
    changing the meaning of its semi-axis lengths.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    center : array_like
        Two finite center coordinates.
    semi_axes : float or array_like
        Positive scalar radius or two positive semi-axis lengths.
    theta : float, default=0.0
        Counterclockwise rotation in radians.
    rotation_angle : float, optional
        Compatibility alias for ``theta``.
    number_points : int, default=1000
        Exact generated vertex count, including coincident first/last points.
    resource_policy : ResourceBudgetPolicy, optional
        Limits vertex count with ``maximum_samples`` and a conservative estimate for NumPy
        arrays allocated here with ``maximum_memory_estimate_bytes``. Matplotlib artist and
        renderer allocations are excluded. Pass an explicitly larger policy for trusted
        high-resolution work.
    **patch_options : object
        Polygon properties. Aliases such as ``FaceColor`` map to Matplotlib names.

    Returns
    -------
    matplotlib.patches.Polygon
        Created patch already added to ``axes``.

    Raises
    ------
    ValueError
        If center, semi_axes, rotation, or point count is invalid, or aliases conflict.
    OverflowError
        If generated vertices or known arrays exceed resource_policy.

    Notes
    -----
    A scalar ``semi_axes`` value creates a circle.
    ``RotationAngle``/``NumberPoints`` keys are compatibility aliases; ``theta`` and
    ``number_points`` remain the usual Python option names.
    """

    center_value = as_vector(center, name="center", size=2)
    raw_axes = np.asarray(semi_axes)
    axes_value = (
        np.full(2, float(raw_axes), dtype=np.float64)
        if raw_axes.ndim == 0
        else as_vector(semi_axes, name="semi_axes", size=2)
    )
    if np.any(~np.isfinite(axes_value)):
        raise ValueError("semi_axes must be finite")
    options = dict(patch_options)
    alias_rotation = options.pop("RotationAngle", None)
    alias_points = options.pop("NumberPoints", None)
    if rotation_angle is not None and alias_rotation is not None:
        raise ValueError("provide only one rotation-angle compatibility alias")
    selected_rotation = rotation_angle if rotation_angle is not None else alias_rotation
    if selected_rotation is not None:
        if theta != 0.0:
            raise ValueError("provide theta or rotation_angle, not both")
        rotation_value = np.asarray(selected_rotation)
        if rotation_value.ndim != 0 or np.iscomplexobj(rotation_value):
            raise ValueError("rotation_angle must be a finite scalar")
        theta = float(rotation_value)
    if alias_points is not None:
        if number_points != 1_000:
            raise ValueError("provide number_points or NumberPoints, not both")
        number_points = _number_points(alias_points, minimum=3)
    else:
        number_points = _number_points(number_points, minimum=3)
    if np.any(axes_value <= 0) or not np.isfinite(theta):
        raise ValueError("semi axes must be positive and theta finite")
    policy = resource_policy or ResourceBudgetPolicy()
    policy.require_at_most(number_points, "maximum_samples", "ellipse vertices")
    policy.estimate_allocation(number_points, copies=12, operation="ellipse vertices")
    angle = np.linspace(0.0, 2.0 * np.pi, number_points)
    local = np.column_stack((axes_value[0] * np.cos(angle), axes_value[1] * np.sin(angle)))
    cosine, sine = np.cos(theta), np.sin(theta)
    rotation = np.asarray([[cosine, -sine], [sine, cosine]], dtype=np.float64)
    points = local @ rotation.T + center_value
    normalized_options = _matplotlib_artist_options(options)
    # The generated endpoints coincide.
    # Use ``closed=False`` to prevent Matplotlib from adding another closing point.
    patch = Polygon(
        points,
        closed=False,
        **cast(dict[str, Any], normalized_options),
    )
    axes.add_patch(patch)
    axes.autoscale_view()
    return patch


def plot_ellipsoid_3d(
    axes: Axes3D,
    center: object,
    semi_axes: object,
    alpha: object = 0.0,
    beta: float = 0.0,
    gamma: float = 0.0,
    *,
    rotation_angle: object | None = None,
    number_points: int = 100,
    resolution: int | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
    **surface_options: object,
) -> object:
    """Plot a rotated ellipsoid using an ``N``-by-``N`` angular grid.

    Scale spherical coordinates by the semi-axes, then apply the rotation and center
    translation.

    Scaling, rotating, and translating sphere coordinates forms an affine transformation. A
    linear map followed by translation sends the unit sphere to the requested ellipsoid.

    Parameters
    ----------
    axes : mpl_toolkits.mplot3d.axes3d.Axes3D
        Destination 3-D axes.
    center : array_like
        Three finite center coordinates.
    semi_axes : float or array_like
        Positive scalar radius or three positive semi-axis lengths.
    alpha, beta, gamma : float
        x/y/z rotation angles in radians.
    rotation_angle : array_like, optional
        Three-value compatibility alias for the separate angles.
    number_points : int, default=100
        Exact azimuth and polar grid size.
    resolution : int, optional
        Deprecated compatibility alias for ``number_points``.
    resource_policy : ResourceBudgetPolicy, optional
        Limits ``number_points ** 2`` grid samples and a conservative estimate for NumPy
        grids allocated here before allocation. Matplotlib artist, renderer, and user
        surface-option allocations are excluded. Explicitly larger policies permit trusted
        high-resolution work.
    **surface_options : object
        Surface properties forwarded to :meth:`Axes3D.plot_surface`.

    Returns
    -------
    matplotlib.collections.Collection
        Surface graphics object returned by Matplotlib.

    Raises
    ------
    ValueError
        If geometry, angles, or point count is invalid, or aliases conflict.
    OverflowError
        If generated grid samples or known arrays exceed resource_policy.

    Notes
    -----
    ``rotation_angle`` accepts an x/y/z angle vector. For positional compatibility, a
    three-value ``alpha`` argument is interpreted the same way when ``beta`` and ``gamma``
    retain their defaults. ``resolution`` is retained as a deprecated Python alias for
    ``number_points``.

    The regular point count accepts at least two points per angular axis. The deprecated
    resolution alias requires at least four. These limits validate the selected existing route;
    they do not change the requested sampling resolution.
    """

    options = dict(surface_options)
    alias_rotation = options.pop("RotationAngle", None)
    alias_points = options.pop("NumberPoints", None)
    aliases = tuple(value is not None for value in (rotation_angle, alias_rotation))
    if sum(aliases) > 1:
        raise ValueError("provide only one rotation-angle compatibility alias")
    selected_rotation = rotation_angle if rotation_angle is not None else alias_rotation
    alpha_array = np.asarray(alpha)
    alpha_is_vector = alpha_array.ndim == 1 and alpha_array.size == 3
    if selected_rotation is not None and alpha_is_vector:
        raise ValueError("provide a positional rotation vector or rotation_angle, not both")
    if selected_rotation is None and alpha_is_vector:
        if beta != 0.0 or gamma != 0.0:
            raise ValueError("a rotation vector cannot be combined with beta or gamma")
        selected_rotation = alpha_array
    if selected_rotation is not None:
        alpha_is_default = alpha_is_vector or (alpha_array.ndim == 0 and float(alpha_array) == 0.0)
        if not alpha_is_default or beta != 0.0 or gamma != 0.0:
            raise ValueError("provide separate angles or rotation_angle, not both")
        angles = as_vector(selected_rotation, name="rotation_angle", size=3)
        alpha_value, beta_value, gamma_value = (float(value) for value in angles)
    else:
        alpha_value = float(np.asarray(alpha))
        beta_value = float(beta)
        gamma_value = float(gamma)
    if alias_points is not None:
        if number_points != 100 or resolution is not None:
            raise ValueError("provide only one surface-resolution option")
        count = _number_points(alias_points, minimum=2)
    elif resolution is not None:
        if number_points != 100:
            raise ValueError("provide number_points or resolution, not both")
        count = _number_points(resolution, minimum=4, name="resolution")
    else:
        count = _number_points(number_points, minimum=2)
    policy = resource_policy or ResourceBudgetPolicy()
    policy.require_at_most(count * count, "maximum_samples", "ellipsoid grid samples")
    policy.estimate_allocation(20 * count * count + 2 * count, operation="ellipsoid surface grid")
    raw_axes = np.asarray(semi_axes)
    axes_value = np.full(3, float(raw_axes), dtype=np.float64) if raw_axes.ndim == 0 else semi_axes
    geometry = ellipsoid_3d(
        center,
        axes_value,
        alpha_value,
        beta_value,
        gamma_value,
    )
    if not isinstance(geometry, Ellipsoid):
        raise TypeError("ellipsoid geometry construction returned response values")
    azimuth = np.linspace(0.0, 2 * np.pi, count)
    polar = np.linspace(0.0, np.pi, count)
    polar_grid, azimuth_grid = np.meshgrid(polar, azimuth)
    unit = np.stack(
        (
            np.sin(polar_grid) * np.cos(azimuth_grid),
            np.sin(polar_grid) * np.sin(azimuth_grid),
            np.cos(polar_grid),
        ),
        axis=-1,
    )
    points: FloatArray = unit @ np.diag(geometry.semi_axes) @ geometry.rotation.T
    points += geometry.center
    normalized_options = _matplotlib_artist_options(options)
    return axes.plot_surface(
        points[..., 0],
        points[..., 1],
        points[..., 2],
        **cast(dict[str, Any], normalized_options),
    )


def plot_sphere_3d(
    axes: Axes,
    center: object,
    radius: float,
    *,
    number_points: int = 100,
    resolution: int | None = None,
    resource_policy: ResourceBudgetPolicy | None = None,
    **surface_options: object,
) -> object:
    """Plot a sphere as a Matplotlib three-dimensional surface.

    Equal ellipsoid semi-axes produce a spherical angular grid.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Three-dimensional destination axes modified in place.
    center : array_like
        Finite three-value sphere center.
    radius : float
        Positive finite sphere radius.
    number_points, resolution : int, optional
        Surface grid size and compatibility alias.
    resource_policy : ResourceBudgetPolicy, optional
        Grid-sample limits and known array-allocation limits passed to
        :func:`plot_ellipsoid_3d`.
    **surface_options : object
        Options forwarded to :func:`plot_ellipsoid_3d`.

    Returns
    -------
    object
        Matplotlib surface graphics object.

    Raises
    ------
    ValueError
        If center, radius, or point count is invalid, or resolution aliases conflict.
    OverflowError
        If generated grid samples or known arrays exceed resource_policy.

    This convenience wrapper passes three equal semi-axes to :func:`plot_ellipsoid_3d`;
    resolution and surface options are unchanged.
    """

    options = cast(dict[str, Any], surface_options)
    return plot_ellipsoid_3d(
        axes,
        center,
        np.full(3, radius, dtype=np.float64),
        number_points=number_points,
        resolution=resolution,
        resource_policy=resource_policy,
        **options,
    )


def _number_points(value: object, *, minimum: int, name: str = "number_points") -> int:
    """Validate an integer plotting resolution and require it to be at least ``minimum``."""

    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    count = int(value)
    if count < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return count


def _matplotlib_artist_options(options: dict[str, object]) -> dict[str, object]:
    """Translate supported CamelCase patch and surface option names to Matplotlib properties."""

    aliases = {
        "FaceColor": "facecolor",
        "EdgeColor": "edgecolor",
        "FaceAlpha": "alpha",
        "LineWidth": "linewidth",
        "LineStyle": "linestyle",
    }
    return {aliases.get(name, name): value for name, value in options.items()}


def shaded_region_polygon(
    x: object,
    lower: object,
    upper: object,
) -> FloatArray:
    """Build boundary vertices from the lower and upper interval bounds along a line.

    Traverse the lower bound forward and the upper bound backward to form the boundary.

    Parameters
    ----------
    x, lower, upper : array_like
        Equal-length finite vectors.

    Returns
    -------
    numpy.ndarray
        ``(2 * n_points, 2)`` vertices: lower curve forward followed by upper curve in
        reverse.

    Raises
    ------
    ValueError
        If the coordinate and bound vectors differ in length or contain invalid real values.

    Notes
    -----
    Opposite traversal directions connect both bounds around the shaded interval. The returned
    vertices omit a repeated closing endpoint; a Matplotlib polygon closes the final edge.
    """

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
    """Plot a line and shade its upper and lower difference bounds.

    The boundary polygon joins forward lower values with reversed upper values.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        Destination axes.
    x, line, upper_difference, lower_difference : array_like
        Equal-length coordinates, center line, and difference bands. ``lower_difference``
        defaults to ``upper_difference``.
    line_options, region_options : dict, optional
        Properties for the line and filled collection.

    Returns
    -------
    line_artist : matplotlib.lines.Line2D
        Center-line graphics object.
    region : matplotlib.collections.PolyCollection
        Shaded-band collection.

    Raises
    ------
    ValueError
        If coordinate, line, or difference vectors have invalid lengths or real values.

    ``x``, ``line``, and differences are equal-length finite vectors. When ``lower_difference``
    is omitted, the upper difference is used symmetrically. The region defaults to alpha
    (opacity) 0.25. Returns the line and filled-region collection after adding both to ``axes``.
    """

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
