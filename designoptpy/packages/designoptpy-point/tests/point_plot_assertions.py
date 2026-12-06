# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Compare rendered Matplotlib data with controlled optimization test data.

The helpers find artists through caller-supplied identifiers and inspect public coordinate data.
Line comparisons preserve chronology. Scatter comparisons allow grouping and row-order changes.
Spatial vector checks project known endpoints through the axes' public projection.
"""

from collections.abc import Iterable

import numpy as np
from matplotlib.axes import Axes
from matplotlib.contour import QuadContourSet
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray


def assert_xy_data(axes: Iterable[Axes], identifier: str, expected: ArrayLike) -> None:
    """Check expected coordinate rows in a line or scatter with the supplied artist identifier.

    Parameters
    ----------
    axes : Iterable[Axes]
        Matplotlib axes to search for the caller-tagged numerical series.
    identifier : str
        Artist identifier to match exactly with ``get_gid()``.
    expected : ArrayLike
        Real coordinates convertible to a matrix with two columns; repeated rows remain
        significant.

    Returns
    -------
    None
        No return value. The helper raises AssertionError if no tagged series matches the
        coordinates.

    Notes
    -----
    The helper compares lines in chronological order. It compares scatter rows as a multiset,
    independent of grouping.

    A multiset retains duplicate coordinate rows but ignores their order. This permits
    equivalent scatter grouping while detecting missing or repeated points.
    """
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
    # The same displayed population can use different marker groups and insertion orders.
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


def contour_vertices(axes: Iterable[Axes], identifier: str | None = None) -> FloatArray:
    """Return vertices from matching, nonempty public contour paths.

    Parameters
    ----------
    axes : Iterable[Axes]
        Matplotlib axes to search for the caller-tagged numerical series.
    identifier : str | None, optional
        Artist identifier to match with ``get_gid()``. None selects all contour sets.

    Returns
    -------
    FloatArray
        Stacked two-column coordinate vertices from nonempty matching contour paths.

    Notes
    -----
    The helper combines the vertices of each matching contour path. It requires at least one
    nonempty path. Filled contour sets are skipped: their paths enclose bands between levels,
    so their vertices do not lie on one level.
    """
    paths = [
        path.vertices
        for axis in axes
        for artist in axis.collections
        if isinstance(artist, QuadContourSet)
        and not artist.filled
        and (identifier is None or artist.get_gid() == identifier)
        for path in artist.get_paths()
        if path.vertices.size
    ]
    assert paths, f"missing contour geometry {identifier}"
    return np.vstack(paths)


def assert_projected_vector(
    axis: Axes, identifier: str, start: ArrayLike, delta: ArrayLike
) -> None:
    """Compare a plotted vector shaft with the projected endpoints of a controlled three-
    dimensional vector.

    Parameters
    ----------
    axis : Axes
        Matplotlib axes containing the artists or projection inspected by this helper.
    identifier : str
        Artist identifier of the three-dimensional arrow to inspect.
    start : ArrayLike
        Finite three-component spatial origin of the vector.
    delta : ArrayLike
        Finite three-component displacement of the known spatial vector.

    Returns
    -------
    None
        No return value. The helper raises AssertionError if the tagged vector shaft does not
        match.

    Notes
    -----
    The helper projects the known spatial endpoints with the axes projection. It accepts either
    shaft orientation.
    """
    start = np.asarray(start, dtype=float)
    end = start + np.asarray(delta, dtype=float)
    projected = np.column_stack(
        proj3d.proj_transform(*np.vstack((start, end)).T, axis.get_proj())[:2]
    )
    # A three-dimensional arrow is a FancyArrowPatch whose ends are its projected positions.
    segments = [
        np.asarray(artist._posA_posB, dtype=float)  # type: ignore[attr-defined]
        for artist in axis.get_children()
        if artist.get_gid() == identifier and isinstance(artist, FancyArrowPatch)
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
