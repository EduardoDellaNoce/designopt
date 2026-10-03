"""Check plotting and palette resource limits before allocation or capture.

Small explicit budgets reject known excessive work. Larger explicit budgets permit the same
valid requests.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.artist import Artist
from numpy.typing import NDArray

from designopt.core.plotting import (
    colormap_cmocean,
    colormap_viridis,
    plot_circle_2d,
    plot_convex_hull_2d,
    plot_ellipse_2d,
    plot_ellipsoid_3d,
    plot_sphere_3d,
    save_gif_video_3d_azimuth_rotation,
)
from designopt.core.resources import ResourceBudgetPolicy


@pytest.mark.parametrize("plotter", [plot_circle_2d, plot_ellipse_2d])
def test_vertex_limit_rejects_before_adding_artist(plotter: Callable[..., object]) -> None:
    """Both two-dimensional entry points enforce their explicit sample cap."""
    figure, axes = plt.subplots()
    try:
        line = axes.plot([0.0, 1.0], [0.0, 1.0])[0]
        with pytest.raises(OverflowError, match="maximum_samples"):
            plotter(
                axes,
                [0.0, 0.0],
                1.0,
                number_points=10,
                resource_policy=ResourceBudgetPolicy(maximum_samples=9),
            )
        assert line in axes.lines
        assert not axes.patches
    finally:
        plt.close(figure)


@pytest.mark.parametrize("plotter", [plot_sphere_3d, plot_ellipsoid_3d])
def test_surface_limit_rejects_before_adding_artist(plotter: Callable[..., object]) -> None:
    """The sphere wrapper applies the same initial resource checks as the ellipsoid."""
    figure = plt.figure()
    axes = figure.add_subplot(projection="3d")
    try:
        with pytest.raises(OverflowError, match="maximum_samples"):
            plotter(
                axes,
                [0.0, 0.0, 0.0],
                1.0,
                number_points=4,
                resource_policy=ResourceBudgetPolicy(maximum_samples=15),
            )
        assert not axes.collections
    finally:
        plt.close(figure)


def test_plot_memory_limit_and_explicit_override() -> None:
    """A small byte cap rejects ordinary work and a trusted larger cap allows it."""
    figure, axes = plt.subplots()
    try:
        with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
            plot_ellipse_2d(
                axes,
                [0.0, 0.0],
                1.0,
                number_points=9,
                resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=100),
            )
        patch = plot_ellipse_2d(
            axes,
            [0.0, 0.0],
            1.0,
            number_points=9,
            resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=1_024),
        )
        vertices = patch.get_xy()
        np.testing.assert_allclose(np.sum(vertices**2, axis=1), 1.0, atol=1e-12)
    finally:
        plt.close(figure)


@pytest.mark.parametrize("palette", [colormap_viridis, colormap_cmocean])
def test_palette_resolution_is_budgeted(palette: Callable[..., NDArray[np.float64]]) -> None:
    """Enforce color-sample limits and known byte-allocation limits during red, green, and blue
    (RGB) resampling.
    """
    with pytest.raises(OverflowError, match="maximum_samples"):
        palette(number_levels=10, resource_policy=ResourceBudgetPolicy(maximum_samples=9))
    with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
        palette(
            number_levels=10,
            resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=100),
        )
    colors = palette(
        number_levels=10,
        resource_policy=ResourceBudgetPolicy(maximum_samples=10),
    )
    assert np.all(np.isfinite(colors))
    assert np.all((colors >= 0.0) & (colors <= 1.0))


class CaptureForbidden(Artist):
    """Raise if frame capture occurs after a rejection caused by resource limits."""

    def draw(self, renderer: object) -> None:
        """Raise if frame capture occurs despite rejected storage requirements."""
        raise AssertionError("capture must not run")


def test_gif_storage_limit_rejects_before_capture(tmp_path: Path) -> None:
    """Initial frame-storage checks reject oversized requests without changing the caller's view."""
    figure = plt.figure(figsize=(1.0, 1.0), dpi=20)
    axes = figure.add_subplot(projection="3d")
    axes.view_init(elev=15.0, azim=25.0)
    figure.add_artist(CaptureForbidden())
    output = tmp_path / "rotation.gif"
    output.write_bytes(b"old gif")
    try:
        with pytest.raises(OverflowError, match="maximum_memory_estimate_bytes"):
            save_gif_video_3d_azimuth_rotation(
                figure,
                output,
                duration=0.4,
                frames_per_second=5.0,
                save_video=False,
                resource_policy=ResourceBudgetPolicy(maximum_memory_estimate_bytes=100),
            )
        assert output.read_bytes() == b"old gif"
        assert axes.elev == pytest.approx(15.0)
        assert axes.azim == pytest.approx(25.0)
    finally:
        plt.close(figure)


def test_hull_indices_reject_complex_object_values() -> None:
    """Reject complex object indices with the shared argument-validation diagnostic."""
    figure, axes = plt.subplots()
    try:
        with pytest.raises(ValueError, match="hull_indices"):
            plot_convex_hull_2d(
                axes, [[0.0, 0.0], [1.0, 1.0]], np.asarray([[0, 1 + 0j]], dtype=object)
            )
    finally:
        plt.close(figure)
