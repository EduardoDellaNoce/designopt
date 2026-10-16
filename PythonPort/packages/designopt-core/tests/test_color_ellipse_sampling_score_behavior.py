"""Check color interpolation, geometric plots, sampling controls, and requirement scores.

Color interpolation invariants, geometric anchors, and controlled collaborators provide independent
expected results.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np
import pytest
from matplotlib.figure import Figure
from numpy.testing import assert_allclose, assert_array_equal

from designopt.core import deficit_to_label_score
from designopt.core.geometry import Box
from designopt.core.plotting import (
    colormap_cmocean,
    colormap_viridis,
    plot_circle_2d,
    plot_ellipse_2d,
    plot_ellipsoid_3d,
    plot_sphere_3d,
)
from designopt.core.sampling import (
    LatinHypercubeBackendOptions,
    RandomBackendOptions,
    _latin_hypercube_quality,
    latin_hypercube_sample,
    random_sample,
)

_UNIT_BOX = Box(np.zeros(2), np.ones(2))


def _rng() -> np.random.Generator:
    """Return a fixed-seed generator for a sampling call."""
    return np.random.default_rng(1)


def test_colormap_interpolation_preserves_endpoints_and_normalized_channels() -> None:
    """Color interpolation preserves normalized channels and requested sample counts."""

    for name in ("rocket", "mako"):
        native = colormap_viridis(name)
        sampled = colormap_viridis(name, 17)
        assert sampled.shape == (17, 3)
        assert np.all(np.isfinite(sampled))
        assert np.all((sampled >= 0.0) & (sampled <= 1.0))
        assert_allclose(sampled[[0, -1]], native[[0, -1]], atol=1e-12)
        # Both sequential maps progress from dark to light. Palette storage resolution
        # and individual intermediate color rows are not part of this requirement.
        assert np.mean(sampled[0]) < np.mean(sampled[-1])
    base = colormap_viridis("viridis")
    nearest = colormap_viridis(
        "viridis",
        4,
        interpolation_options=("nearest",),
    )
    # Four equally spaced samples select the endpoints and the one-third positions.
    indices = np.rint(np.linspace(0, len(base) - 1, 4)).astype(int)
    assert_allclose(nearest, base[indices], atol=1e-12)


def test_inverted_colormap_reverses_dark_to_light_direction() -> None:
    """Inversion changes the sequential color direction and preserves normalized RGB channels."""

    base_algae = colormap_cmocean("algae", 11)
    inverse = colormap_cmocean("algae", 11, invert=True)
    assert inverse.shape == (11, 3)
    assert np.all(np.isfinite(inverse))
    assert np.all((inverse >= 0.0) & (inverse <= 1.0))
    assert np.mean(base_algae[0]) > np.mean(base_algae[-1])
    assert np.mean(inverse[0]) < np.mean(inverse[-1])
    interpolated = colormap_cmocean(
        "balance",
        9,
        interpolation_options={"method": "linear"},
    )
    base = colormap_cmocean("balance")
    assert interpolated.shape == (9, 3)
    assert_allclose(interpolated[[0, -1]], base[[0, -1]], atol=1e-12)


@dataclass
class _SurfaceAxes:
    """Record coordinate arrays passed to ``plot_surface``."""

    values: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    options: dict[str, object] = field(default_factory=dict)

    def plot_surface(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        **options: object,
    ) -> _SurfaceAxes:
        """Retain generated surface coordinates for independent geometric checks."""
        self.values = (x, y, z)
        self.options = options
        return self


@pytest.fixture
def plotting_figure() -> Iterator[Figure]:
    """Release the local figure's artists after each plot check, including assertion failures."""
    figure = Figure()
    try:
        yield figure
    finally:
        figure.clear()


def test_ellipse_plotting_honors_scalar_axes_rotation_and_exact_point_count(
    plotting_figure: Figure,
) -> None:
    """The polygon uses the requested point count and follows its geometric equation."""

    axes = plotting_figure.subplots()
    circle = plot_circle_2d(axes, [2.0, 3.0], 2.0, number_points=9, facecolor="none")
    ellipse = plot_ellipse_2d(
        axes,
        [0.0, 0.0],
        [2.0, 1.0],
        np.pi / 2,
        number_points=9,
        facecolor="none",
    )
    scalar = plot_ellipse_2d(axes, [0.0, 0.0], 2.0, number_points=9)
    assert circle.get_xy().shape == (9, 2)
    assert ellipse.get_xy().shape == (9, 2)
    assert scalar.get_xy().shape == (9, 2)
    assert_allclose(np.min(circle.get_xy(), axis=0), [0.0, 1.0], atol=1e-12)
    assert_allclose(np.max(circle.get_xy(), axis=0), [4.0, 5.0], atol=1e-12)
    assert_allclose(np.min(ellipse.get_xy(), axis=0), [-1.0, -2.0], atol=1e-12)
    assert_allclose(np.max(ellipse.get_xy(), axis=0), [1.0, 2.0], atol=1e-12)


def test_ellipsoid_plotting_produces_n_by_n_surfaces_on_the_rotated_boundary() -> None:
    """Sphere/ellipsoid grids use N points in both angular dimensions."""

    sphere_axes = _SurfaceAxes()
    plot_sphere_3d(
        sphere_axes,  # type: ignore[arg-type]
        [1.0, 2.0, 3.0],
        2.0,
        number_points=7,
        facecolor="none",
    )
    assert sphere_axes.values is not None
    x, y, z = sphere_axes.values
    assert x.shape == y.shape == z.shape == (7, 7)
    assert_allclose((x - 1) ** 2 + (y - 2) ** 2 + (z - 3) ** 2, 4.0, atol=1e-10)
    assert sphere_axes.options["facecolor"] == "none"

    rotated_axes = _SurfaceAxes()
    plot_ellipsoid_3d(
        rotated_axes,  # type: ignore[arg-type]
        np.zeros(3),
        [2.0, 3.0, 4.0],
        0.0,
        0.0,
        np.arctan2(0.8, 0.6),
        number_points=7,
    )
    assert rotated_axes.values is not None
    x, y, z = rotated_axes.values
    # Use a 3-4-5 planar rotation with the independently calculated inverse axes below.
    radius_squared = ((0.6 * x + 0.8 * y) / 2) ** 2 + ((-0.8 * x + 0.6 * y) / 3) ** 2
    radius_squared += (z / 4) ** 2
    assert_allclose(radius_squared, 1.0, rtol=1e-12, atol=1e-12)


def test_random_backend_dtype_controls_precision_and_advances_generator() -> None:
    """Single precision controls numeric rounding and advancement of the generator's stored
    state, through the typed record or a mapping.
    """

    box = Box(np.zeros(2), np.ones(2))
    actual_rng = np.random.default_rng(19)
    actual = random_sample(
        box,
        8,
        rng=actual_rng,
        backend_options=RandomBackendOptions(dtype=np.float32),
    )
    assert actual.dtype == np.float64
    assert actual.shape == (8, 2)
    assert np.all(box.classify(actual)[0])
    assert_allclose(actual, actual.astype(np.float32).astype(np.float64), rtol=1e-12, atol=0.0)
    subsequent = random_sample(
        box,
        8,
        rng=actual_rng,
        backend_options=RandomBackendOptions(dtype=np.float32),
    )
    assert not np.allclose(subsequent, actual, rtol=1e-12, atol=1e-12)

    mapped = random_sample(
        box,
        8,
        rng=np.random.default_rng(19),
        backend_options={"dtype": np.float32},
    )
    assert_allclose(mapped, actual, atol=0.0)


def test_latin_hypercube_backend_options_accept_typed_and_named_controls() -> None:
    """Typed controls and mapping keys in any letter case configure SciPy sampling."""

    box = Box(np.zeros(2), np.ones(2))
    typed = latin_hypercube_sample(
        box,
        8,
        rng=np.random.default_rng(29),
        backend_options=LatinHypercubeBackendOptions(
            scramble=False,
            criterion="maximin",
        ),
    )
    mapped = latin_hypercube_sample(
        box,
        8,
        rng=np.random.default_rng(29),
        backend_options={"Scramble": False, "Criterion": "maximin"},
    )
    assert_allclose(mapped, typed, atol=0.0)
    for dimension in range(2):
        strata = np.floor(8 * typed[:, dimension]).astype(int)
        assert_array_equal(np.sort(strata), np.arange(8))
    with pytest.raises(ValueError, match="unsupported"):
        random_sample(
            box,
            1,
            rng=np.random.default_rng(1),
            backend_options={"unknown": 1},
        )


@pytest.mark.parametrize(
    ("call", "name"),
    [
        (lambda: random_sample(_UNIT_BOX, 1, rng=_rng(), backend_options={"Like": 0.0}), "like"),
        (
            lambda: latin_hypercube_sample(
                _UNIT_BOX, 1, rng=_rng(), backend_options={"Smooth": "off"}
            ),
            "smooth",
        ),
        (lambda: colormap_viridis("viridis", 4, interpolation_options="spline"), "spline"),
        (lambda: colormap_viridis("viridis", 4, interpolation_options={"kind": "cubic"}), "kind"),
    ],
)
def test_removed_option_spellings_raise(call: Callable[[], object], name: str) -> None:
    """Each option has one spelling; a removed spelling names itself in the error."""

    with pytest.raises(ValueError, match=name):
        call()


def test_latin_maximin_quality_ranks_manual_designs() -> None:
    """Manual nearest-pair lengths rank a separated Latin design above a clustered design."""
    clustered = np.array([[0.125, 0.125], [0.375, 0.375], [0.625, 0.625], [0.875, 0.875]])
    separated = np.array([[0.125, 0.375], [0.375, 0.875], [0.625, 0.125], [0.875, 0.625]])
    assert_allclose(_latin_hypercube_quality(clustered, "maximin"), np.sqrt(2) / 4, atol=1e-12)
    assert_allclose(_latin_hypercube_quality(separated, "maximin"), np.sqrt(5) / 4, atol=1e-12)


def test_latin_hypercube_iterations_preserve_strata_and_maximin_quality() -> None:
    """More candidate designs preserve strata and cannot reduce the best maximin quality."""

    box = Box(np.zeros(3), np.ones(3))
    single = latin_hypercube_sample(
        box,
        12,
        rng=np.random.default_rng(47),
        backend_options={"Criterion": "maximin", "Iterations": 1},
    )
    repeated = latin_hypercube_sample(
        box,
        12,
        rng=np.random.default_rng(47),
        backend_options={"Criterion": "maximin", "Iterations": 8},
    )

    single_distances = np.linalg.norm(single[:, None, :] - single[None, :, :], axis=2)
    repeated_distances = np.linalg.norm(
        repeated[:, None, :] - repeated[None, :, :],
        axis=2,
    )
    np.fill_diagonal(single_distances, np.inf)
    np.fill_diagonal(repeated_distances, np.inf)
    single_distance = np.min(single_distances)
    repeated_distance = np.min(repeated_distances)
    assert repeated_distance >= single_distance
    for dimension in range(3):
        strata = np.floor(12 * repeated[:, dimension]).astype(int)
        assert_array_equal(np.sort(strata), np.arange(12))


def test_deficit_score_callbacks_receive_positional_and_keyword_options() -> None:
    """Good and bad scorers receive their configured options and return independent scores."""

    calls: dict[str, tuple[np.ndarray, np.ndarray, object]] = {}

    def good(
        deficits: np.ndarray,
        weights: np.ndarray,
        *,
        offset: float,
    ) -> np.ndarray:
        calls["good"] = (deficits.copy(), weights.copy(), offset)
        return np.sum(deficits * weights, axis=1) + offset

    def bad(deficits: np.ndarray, weights: np.ndarray, multiplier: float) -> np.ndarray:
        calls["bad"] = (deficits.copy(), weights.copy(), multiplier)
        return multiplier * np.sum(deficits * weights, axis=1)

    labels, scores = deficit_to_label_score(
        [[-1.0, -2.0], [3.0, -1.0]],
        [1.0, 2.0],
        score_good=good,
        score_good_options={"offset": 0.5},
        score_bad=bad,
        score_bad_options=(2.0,),
    )
    assert_array_equal(labels, [True, False])
    assert_allclose(scores, [-4.5, 6.0])
    assert_allclose(calls["good"][0], [[-1.0, -2.0]])
    assert_allclose(calls["bad"][0], [[3.0, 0.0]])
    assert_allclose(calls["good"][2], 0.5, rtol=1e-12, atol=1e-12)
    assert_allclose(calls["bad"][2], 2.0, rtol=1e-12, atol=1e-12)

    _, backward_compatible = deficit_to_label_score(
        [[-1.0, -2.0]],
        score_good=lambda deficits, weights: np.sum(deficits * weights, axis=1),
    )
    assert_allclose(backward_compatible, [-3.0])
