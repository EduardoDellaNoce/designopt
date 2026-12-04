# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the restriction curves of the hollow bar, its requirement flags, and its figure."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from examples.application_examples.truss_bar_restrictions import (
    REQUIREMENT_NAMES,
    compute_bar_restrictions,
    plot_bar_restrictions,
    requirement_flags,
    thickness_boundaries,
)

_NAN = np.nan
# Rows: radius in metres; columns: stiffness, mass, yield, global buckling, local buckling.
_BOUNDARY_TABLE = {
    0.001: [_NAN, _NAN, _NAN, _NAN, _NAN],
    0.02: [0.010871290708247236, _NAN, 0.0069303067385775765, _NAN, 0.0012453743766875308],
    0.03: [
        0.005847705423017602,
        0.009384471871911701,
        0.004099867144208107,
        0.00422428052599446,
        0.0012386870087521722,
    ],
    0.05: [
        0.003273847437079376,
        0.0049999999999999975,
        0.002346911097519909,
        0.0007540655112839717,
        0.001233464895956449,
    ],
    0.1: [
        0.0015960705391632468,
        0.00240389352028432,
        0.0011525575346146288,
        9.227488249606564e-05,
        0.0012296198541546126,
    ],
    0.15: [
        0.001059295915007391,
        0.0015917792034416955,
        0.0007658990647657904,
        2.731034393624321e-05,
        0.0012283514388139326,
    ],
}
# Section [R, t] in metres: flags (stiffness, mass, yield, global, local).
_SECTION_FLAGS = [
    ((0.05, 0.004), (True, True, True, True, True)),
    # At R = 50 mm, 6 mm is heavier than the 5 mm reference; 3 mm is more flexible than 1.5 times
    # the reference.
    ((0.05, 0.006), (True, False, True, True, True)),
    ((0.05, 0.003), (False, True, True, True, True)),
    ((0.03, 0.006), (True, True, True, True, True)),
    ((0.025, 0.012), (True, True, True, False, True)),
    ((0.1, 0.001), (False, True, False, True, False)),
    # A solid bar (t == R) and a wall thicker than the radius are invalid samples.
    ((0.05, 0.05), (False, False, False, False, False)),
    ((0.01, 0.012), (False, False, False, False, False)),
]


def test_thickness_boundaries_match_the_closed_forms_and_the_cubic_root() -> None:
    """The five thickness boundaries match their reference values at six radii, NaN included."""
    boundaries = thickness_boundaries(list(_BOUNDARY_TABLE))
    # At R = 0.05 m the mass boundary is the 5 mm reference thickness, because the mass limit is the
    # reference mass. The NaN entries lie below the start radii: about 17.8 mm (stiffness), 21.8 mm
    # (mass), 15.1 mm (yield), 24.6 mm (global), and 1.73 mm (local).
    assert boundaries.shape == (5, 6)
    assert_allclose(boundaries, np.array(list(_BOUNDARY_TABLE.values())).T, rtol=1e-12)


def test_requirement_flags_follow_each_accepted_side() -> None:
    """Each hand-checked section gets the flags of its accepted sides; invalid walls fail all."""
    sections = [section for section, _ in _SECTION_FLAGS]
    expected = [flags for _, flags in _SECTION_FLAGS]
    assert_array_equal(requirement_flags(sections), expected)


def test_restriction_samples_are_reproducible_and_inside_the_sampled_box() -> None:
    """A seed repeats the samples inside the sampled box, with the radius grid and combined flag."""
    first = compute_bar_restrictions(number_samples=50, radius_count=7, rng=0)
    second = compute_bar_restrictions(number_samples=50, radius_count=7, rng=0)
    assert_array_equal(first.samples, second.samples)
    assert first.samples.shape == (50, 2)
    assert np.all((first.samples[:, 0] >= 0.01) & (first.samples[:, 0] <= 0.15))
    assert np.all((first.samples[:, 1] >= 0.0) & (first.samples[:, 1] <= 0.014))
    assert_array_equal(first.radius, np.linspace(0.001, 0.15, 7))
    assert_array_equal(first.satisfies_all, first.satisfies.all(axis=1))
    # One grid radius is the upper end of the radius range.
    assert_array_equal(compute_bar_restrictions(number_samples=5, radius_count=1).radius, [0.15])
    with pytest.raises(ValueError, match="number_samples"):
        compute_bar_restrictions(number_samples=0)


def test_restriction_plot_draws_five_boundaries_in_centimetres_and_millimetres() -> None:
    """The figure draws the five boundaries and the valid sections in cm and mm, with the legend."""
    result = compute_bar_restrictions(number_samples=200, radius_count=20, rng=1)
    figure, axes = plt.subplots()
    try:
        lines = plot_bar_restrictions(axes, result)
        assert [line.get_gid() for line in lines] == [
            f"boundary-{name.replace(' ', '-')}" for name in REQUIREMENT_NAMES
        ]
        for line, boundary in zip(lines, result.thickness_boundaries, strict=True):
            assert_allclose(line.get_xdata(), result.radius * 100.0, rtol=1e-15)
            assert_allclose(line.get_ydata(), boundary * 1000.0, rtol=1e-15)
        (scatter,) = [item for item in axes.collections if item.get_gid() == "valid-sections"]
        accepted = result.samples[result.satisfies_all]
        assert accepted.shape[0] > 0
        assert_allclose(scatter.get_offsets(), accepted * [100.0, 1000.0], rtol=1e-15)
        legend = axes.get_legend()
        assert legend is not None
        assert [text.get_text() for text in legend.get_texts()] == [
            "Sections that meet every requirement",
            "Stiffness",
            "Mass",
            "Yield",
            "Global buckling",
            "Local buckling",
        ]
    finally:
        plt.close(figure)
