# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the restriction curves of the hollow bar, its requirement flags, and its figure.

The boundaries are closed forms and one cubic root, so they have exact reference values. The
hand-checked sections cover each accepted side and the invalid geometries. The boundary
table and the sections are also the reference vector ``G287-bar-restriction-boundaries.json``
of the plan.
"""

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
    ((0.05, 0.006), (True, False, True, True, True)),
    ((0.05, 0.003), (False, True, True, True, True)),
    ((0.03, 0.006), (True, True, True, True, True)),
    ((0.025, 0.012), (True, True, True, False, True)),
    ((0.1, 0.001), (False, True, False, True, False)),
    ((0.05, 0.05), (False, False, False, False, False)),
    ((0.01, 0.012), (False, False, False, False, False)),
]


def test_thickness_boundaries_match_the_closed_forms_and_the_cubic_root() -> None:
    """Verify the five boundaries at six radii, NaN positions included.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    At ``R = 0.05`` m the mass boundary is the reference thickness 5 mm, because the mass
    limit is the reference mass. The NaN entries follow the start radii of the boundaries:
    about 17.8 mm (stiffness), 21.8 mm (mass), 15.1 mm (yield), 24.6 mm (global buckling), and
    1.73 mm (local buckling). ``assert_allclose`` treats equal NaN positions as equal.

    Regression: a wrong root branch (``R + sqrt``), a wrong accepted area, NaN replaced by
    zero, or a lost local root.
    """
    boundaries = thickness_boundaries(list(_BOUNDARY_TABLE))
    assert boundaries.shape == (5, 6)
    assert_allclose(boundaries, np.array(list(_BOUNDARY_TABLE.values())).T, rtol=1e-12)


def test_requirement_flags_follow_each_accepted_side() -> None:
    """Verify the flags of eight hand-checked sections.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    At ``R = 50`` mm a 6 mm wall is heavier than the 5 mm reference, and a 3 mm wall is more
    flexible than 1.5 times the reference displacement. A 12 mm wall at 25 mm buckles
    globally. A 1 mm wall at 100 mm is too flexible, too highly stressed, and buckles
    locally. A solid bar (``t == R``) and a wall thicker than the radius are invalid samples,
    so every flag is False.

    Regression: a strict and an inclusive comparison swapped, a solid bar or a too-thick wall
    counted as valid.
    """
    sections = [section for section, _ in _SECTION_FLAGS]
    expected = [flags for _, flags in _SECTION_FLAGS]
    assert_array_equal(requirement_flags(sections), expected)


def test_restriction_samples_are_reproducible_and_inside_the_sampled_box() -> None:
    """Verify the seeded samples, the radius grid, and the combined flag.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An integer seed creates a new generator, so two calls draw the same sections. The
    sections lie in the sampled box ``[0.01, 0.15] x [0, 0.014]`` m. One grid radius is the
    upper end of the radius range.

    Regression: a global random state, a wrong grid, or an inconsistent combined flag.
    """
    first = compute_bar_restrictions(number_samples=50, radius_count=7, rng=0)
    second = compute_bar_restrictions(number_samples=50, radius_count=7, rng=0)
    assert_array_equal(first.samples, second.samples)
    assert first.samples.shape == (50, 2)
    assert np.all((first.samples[:, 0] >= 0.01) & (first.samples[:, 0] <= 0.15))
    assert np.all((first.samples[:, 1] >= 0.0) & (first.samples[:, 1] <= 0.014))
    assert_array_equal(first.radius, np.linspace(0.001, 0.15, 7))
    assert_array_equal(first.satisfies_all, first.satisfies.all(axis=1))
    assert_array_equal(compute_bar_restrictions(number_samples=5, radius_count=1).radius, [0.15])
    with pytest.raises(ValueError, match="number_samples"):
        compute_bar_restrictions(number_samples=0)


def test_restriction_plot_draws_five_boundaries_in_centimetres_and_millimetres() -> None:
    """Verify the boundary lines, the valid sections, and the legend of the figure.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The plot multiplies radii by 100 (cm) and thicknesses by 1000 (mm). Only the sections that
    meet every requirement are drawn. The figure is closed at the end; the examples
    ``conftest.py`` also closes it after a failure.

    Regression: unit conversion lost, rows out of order, or invalid samples drawn.
    """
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
