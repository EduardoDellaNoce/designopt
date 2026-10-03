"""Check colors, ellipse plots, sampling controls, and requirement scores.

Literal palette rows, geometric anchors, and controlled collaborators provide independent
expected results.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest
from matplotlib.figure import Figure
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import qmc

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
    latin_hypercube_sample,
    random_sample,
)


def test_first_party_colormap_data_and_interpolation_options_are_exact() -> None:
    """Bundled maps and nearest-neighbor interpolation give exact reference values."""

    rocket = colormap_viridis("rocket")
    mako = colormap_viridis("mako")
    assert rocket.shape == (256, 3)
    assert mako.shape == (256, 3)
    assert_allclose(
        rocket[[0, 85, 127, 170, 255]],
        [
            [0.01060815, 0.01808215, 0.10018654],
            [0.51728314, 0.11795580, 0.35453252],
            [0.79085854, 0.10184672, 0.31339100],
            [0.94291042, 0.37549479, 0.26369821],
            [0.98137749, 0.92061729, 0.86536915],
        ],
        atol=0.0,
    )
    assert_allclose(
        mako[[0, 85, 127, 170, 255]],
        [
            [0.04503935, 0.01482344, 0.02092227],
            [0.24958205, 0.28556371, 0.55701246],
            [0.20722876, 0.47763224, 0.63711608],
            [0.22066800, 0.66594665, 0.67485792],
            [0.87218969, 0.95960708, 0.89725384],
        ],
        atol=0.0,
    )
    base = colormap_viridis("viridis")
    nearest = colormap_viridis(
        "viridis",
        4,
        interpolation_options=("nearest",),
    )
    assert_allclose(nearest, base[[0, 85, 170, 255]], atol=1e-15)


def test_inverted_cmocean_uses_dedicated_512_level_scale() -> None:
    """Invert loads cmocean's dedicated high-resolution inverse dataset."""

    inverse = colormap_cmocean("algae", invert=True)
    assert inverse.shape == (512, 3)
    assert_allclose(
        inverse[0],
        [0.041750729820119, 0.154471101508079, 0.049222033617868],
        atol=1e-15,
    )
    assert_allclose(
        inverse[-1],
        [0.906342617557534, 1.0, 0.894834195272105],
        atol=1e-15,
    )
    interpolated = colormap_cmocean(
        "balance",
        9,
        interpolation_options={"method": "linear"},
    )
    base = colormap_cmocean("balance")
    assert interpolated.shape == (9, 3)
    assert_allclose(interpolated[[0, -1]], base[[0, -1]], atol=1e-15)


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
        self.values = (x, y, z)
        self.options = options
        return self


def test_ellipse_plotting_honors_scalar_axes_rotation_and_exact_point_count() -> None:
    """The polygon retains exactly N parameter points."""

    figure = Figure()
    axes = figure.subplots()
    circle = plot_circle_2d(
        axes,
        [2.0, 3.0],
        2.0,
        **{"NumberPoints": 9, "FaceColor": "none"},
    )
    ellipse = plot_ellipse_2d(
        axes,
        [0.0, 0.0],
        [2.0, 1.0],
        rotation_angle=np.pi / 2,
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


def test_ellipsoid_plotting_produces_n_by_n_surfaces_and_rotation_aliases() -> None:
    """Sphere/ellipsoid grids use N points in both angular dimensions."""

    sphere_axes = _SurfaceAxes()
    plot_sphere_3d(
        sphere_axes,  # type: ignore[arg-type]
        [1.0, 2.0, 3.0],
        2.0,
        **{"NumberPoints": 7, "FaceColor": "none"},
    )
    assert sphere_axes.values is not None
    x, y, z = sphere_axes.values
    assert x.shape == y.shape == z.shape == (7, 7)
    assert_allclose((x - 1) ** 2 + (y - 2) ** 2 + (z - 3) ** 2, 4.0, atol=1e-10)
    assert sphere_axes.options["facecolor"] == "none"

    vector_axes = _SurfaceAxes()
    alias_axes = _SurfaceAxes()
    angles = np.asarray([0.2, -0.3, 0.4])
    plot_ellipsoid_3d(
        vector_axes,  # type: ignore[arg-type]
        np.zeros(3),
        [2.0, 3.0, 4.0],
        angles,
        number_points=7,
    )
    plot_ellipsoid_3d(
        alias_axes,  # type: ignore[arg-type]
        np.zeros(3),
        [2.0, 3.0, 4.0],
        rotation_angle=angles,
        number_points=7,
    )
    assert vector_axes.values is not None and alias_axes.values is not None
    for vector_value, alias_value in zip(vector_axes.values, alias_axes.values, strict=True):
        assert_allclose(vector_value, alias_value, atol=1e-15)

    rotated_axes = _SurfaceAxes()
    plot_ellipsoid_3d(
        rotated_axes,  # type: ignore[arg-type]
        np.zeros(3),
        [2.0, 3.0, 4.0],
        rotation_angle=[0.0, 0.0, np.arctan2(0.8, 0.6)],
        number_points=7,
    )
    assert rotated_axes.values is not None
    x, y, z = rotated_axes.values
    # Use a 3-4-5 planar rotation with the independently calculated inverse axes below.
    radius_squared = ((0.6 * x + 0.8 * y) / 2) ** 2 + ((-0.8 * x + 0.6 * y) / 3) ** 2
    radius_squared += (z / 4) ** 2
    assert_allclose(radius_squared, 1.0, rtol=1e-12, atol=1e-12)


def test_random_backend_dtype_matches_like_semantics_and_advances_generator() -> None:
    """Single precision controls numeric rounding, option aliases, and advancement of the
    generator's stored state.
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
    assert_array_equal(actual, actual.astype(np.float32).astype(np.float64))
    subsequent = random_sample(
        box,
        8,
        rng=actual_rng,
        backend_options=RandomBackendOptions(dtype=np.float32),
    )
    assert not np.array_equal(subsequent, actual)

    mapped = random_sample(
        box,
        8,
        rng=np.random.default_rng(19),
        backend_options={"Like": np.float32(0)},
    )
    assert_allclose(mapped, actual, atol=0.0)


def test_latin_hypercube_backend_options_accept_typed_controls_and_name_aliases() -> None:
    """Typed controls and Criterion/Smooth aliases configure SciPy sampling."""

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
        backend_options={"Smooth": "off", "Criterion": "maximin"},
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


def test_latin_hypercube_iterations_rank_independent_maximin_designs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The iterations option selects the best design while preserving one point per equal
    coordinate interval.
    """

    clustered = np.array([[0.125, 0.125], [0.375, 0.375], [0.625, 0.625], [0.875, 0.875]])
    separated = np.array([[0.125, 0.375], [0.375, 0.875], [0.625, 0.125], [0.875, 0.625]])
    candidates = iter(())

    class ControlledLatinHypercube:
        """Provide two independently specified valid Latin-hypercube designs through an external
        sampler controlled test data.
        """

        def __init__(self, **_: object) -> None:
            """Accept sampler configuration without using its random number generator (RNG)."""

        def random(self, n: int) -> np.ndarray:
            """Return the supplied designs in order, then repeat the better candidate."""
            if n != 4:
                raise ValueError("controlled Latin fixture requires four samples")
            return next(candidates, separated).copy()

    controlled_box = Box(np.zeros(2), np.ones(2))
    # The public sampling interface provides no sampler injection option.
    # Substitute the controlled sampler for this ranking check, then restore the
    # original sampler.
    with monkeypatch.context() as fixture_patch:
        fixture_patch.setattr(qmc, "LatinHypercube", ControlledLatinHypercube)
        candidates = iter((clustered, separated))
        single_fixture = latin_hypercube_sample(
            controlled_box,
            4,
            rng=np.random.default_rng(0),
            backend_options={"Criterion": "maximin", "Iterations": 1},
        )
        candidates = iter((clustered, separated))
        repeated_fixture = latin_hypercube_sample(
            controlled_box,
            4,
            rng=np.random.default_rng(0),
            backend_options={"Criterion": "maximin", "Iterations": 8},
        )
    assert_allclose(
        sorted(map(tuple, single_fixture)), sorted(map(tuple, clustered)), rtol=1e-12, atol=1e-12
    )
    assert_allclose(
        sorted(map(tuple, repeated_fixture)), sorted(map(tuple, separated)), rtol=1e-12, atol=1e-12
    )
    distances = np.linalg.norm(repeated_fixture[:, None, :] - repeated_fixture[None, :, :], axis=2)
    np.fill_diagonal(distances, np.inf)
    assert_allclose(np.min(distances), np.sqrt(5) / 4, rtol=1e-12, atol=1e-12)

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
    """Good and bad score callbacks receive their positional and keyword options in order."""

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
    assert calls["good"][2] == 0.5
    assert calls["bad"][2] == 2.0

    _, backward_compatible = deficit_to_label_score(
        [[-1.0, -2.0]],
        score_good=lambda deficits, weights: np.sum(deficits * weights, axis=1),
    )
    assert_allclose(backward_compatible, [-3.0])
