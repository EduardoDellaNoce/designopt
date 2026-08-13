"""Matplotlib visualization of truss geometry and element responses.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection

from designopt.core._arrays import FloatArray, as_samples


def _segments(node_positions: object, connectivity: object) -> FloatArray:
    positions = as_samples(node_positions, name="node_positions")
    indices = np.asarray(connectivity, dtype=np.int64)
    if (
        indices.ndim != 2
        or indices.shape[1] != 2
        or np.any(indices < 0)
        or np.any(indices >= positions.shape[0])
    ):
        raise ValueError("connectivity must contain valid zero-based node pairs")
    return np.asarray(positions[indices], dtype=np.float64)


def plot_truss_deformation(
    axes: Axes,
    node_positions: object,
    connectivity: object,
    *,
    node_displacements: object | None = None,
    deformation_scale: float = 1.0,
    undeformed_options: dict[str, Any] | None = None,
    deformed_options: dict[str, Any] | None = None,
) -> tuple[LineCollection, LineCollection | None]:
    """Plot undeformed and optionally scaled deformed truss elements."""

    if not np.isfinite(deformation_scale):
        raise ValueError("deformation_scale must be finite")
    positions = as_samples(node_positions, name="node_positions")
    base_options: dict[str, Any] = {"colors": "0.6", "linestyles": "--"}
    base_options.update(undeformed_options or {})
    undeformed = LineCollection(list(_segments(positions, connectivity)), **base_options)
    axes.add_collection(undeformed)
    deformed: LineCollection | None = None
    all_positions = positions
    if node_displacements is not None:
        displacement = as_samples(node_displacements, name="node_displacements")
        if displacement.shape != positions.shape:
            raise ValueError("node_displacements must match node_positions")
        displaced = positions + deformation_scale * displacement
        current_options: dict[str, Any] = {"colors": "C0"}
        current_options.update(deformed_options or {})
        deformed = LineCollection(list(_segments(displaced, connectivity)), **current_options)
        axes.add_collection(deformed)
        all_positions = np.vstack((positions, displaced))
    axes.update_datalim(all_positions[:, :2])
    axes.autoscale_view()
    return undeformed, deformed


def plot_truss_element_response(
    axes: Axes,
    node_positions: object,
    connectivity: object,
    element_response: object,
    **collection_options: object,
) -> LineCollection:
    """Color truss elements by a scalar response and return the collection."""

    segments = _segments(node_positions, connectivity)
    response = np.asarray(element_response, dtype=np.float64).reshape(-1)
    if response.size != segments.shape[0] or np.any(~np.isfinite(response)):
        raise ValueError("element_response must be finite with one value per element")
    options = cast(dict[str, Any], collection_options)
    collection = LineCollection(list(segments), **options)
    collection.set_array(response)
    axes.add_collection(collection)
    axes.update_datalim(segments.reshape(-1, segments.shape[-1])[:, :2])
    axes.autoscale_view()
    return collection
