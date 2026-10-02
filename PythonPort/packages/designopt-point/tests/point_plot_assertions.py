"""Public Matplotlib data assertions for controlled point-workflow fixtures.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Iterable

import numpy as np
from matplotlib.axes import Axes
from matplotlib.contour import QuadContourSet
from mpl_toolkits.mplot3d import proj3d


def assert_xy_data(axes: Iterable[Axes], identifier: str, expected: object) -> None:
    """Require a caller-tagged line or scatter to carry the expected associated rows."""
    expected = np.asarray(expected, dtype=float).reshape(-1, 2)
    line_candidates = []
    scatter_candidates = []
    for axis in axes:
        offsets = []
        for artist in (*axis.lines, *axis.collections):
            if artist.get_gid() != identifier:
                continue
            if hasattr(artist, "get_xdata"):
                line_candidates.append(np.column_stack((artist.get_xdata(), artist.get_ydata())))
            elif hasattr(artist, "get_offsets"):
                offsets.append(np.asarray(artist.get_offsets()))
        if offsets:
            scatter_candidates.append(np.vstack(offsets))
    assert line_candidates or scatter_candidates, f"missing tagged series {identifier}"
    expected_sorted = expected[np.lexsort((expected[:, 1], expected[:, 0]))]
    chronological_match = any(
        actual.shape == expected.shape
        and np.allclose(actual, expected, rtol=1e-9, atol=1e-12, equal_nan=True)
        for actual in line_candidates
    )
    # Marker grouping and insertion order can change without changing a displayed population.
    marker_match = any(
        actual.shape == expected.shape
        and np.allclose(
            actual[np.lexsort((actual[:, 1], actual[:, 0]))],
            expected_sorted,
            rtol=1e-9,
            atol=1e-12,
            equal_nan=True,
        )
        for actual in scatter_candidates
    )
    assert chronological_match or marker_match, f"wrong data for {identifier}"


def contour_vertices(axes: Iterable[Axes], identifier: str | None = None) -> np.ndarray:
    """Require nonempty public contour paths and return their two-dimensional vertices."""
    paths = [
        path.vertices
        for axis in axes
        for artist in axis.collections
        if isinstance(artist, QuadContourSet)
        and (identifier is None or artist.get_gid() == identifier)
        for path in artist.get_paths()
        if path.vertices.size
    ]
    assert paths, f"missing contour geometry {identifier}"
    return np.vstack(paths)


def assert_projected_vector(axis: Axes, identifier: str, start: object, delta: object) -> None:
    """Check the visible shaft against the public projection of its controlled 3-D endpoints."""
    start = np.asarray(start, dtype=float)
    end = start + np.asarray(delta, dtype=float)
    projected = np.column_stack(
        proj3d.proj_transform(*np.vstack((start, end)).T, axis.get_proj())[:2]
    )
    segments = [
        np.asarray(segment)
        for artist in axis.collections
        if artist.get_gid() == identifier and hasattr(artist, "get_segments")
        for segment in artist.get_segments()
    ]
    assert segments, f"missing projected vector {identifier}"
    assert any(
        segment.shape == (2, 2)
        and (
            np.allclose(segment, projected, rtol=1e-8, atol=1e-10)
            or np.allclose(segment, projected[::-1], rtol=1e-8, atol=1e-10)
        )
        for segment in segments
    ), f"wrong projected shaft for {identifier}"
