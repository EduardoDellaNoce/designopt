# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the results of the numerical tool lessons and the truss-cases lesson."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from designoptpy.core.arrays import ImmutableArrayRecord
from designoptpy.core.evaluation import DeficitScoringPolicy
from designoptpy.core.plotting.style import SIGNED_ZERO_COLOR
from examples.application_examples.truss_analysis_cases import run as truss_cases_lesson
from examples.simple_examples.bounding_box_samples import run as bounding_box_lesson
from examples.simple_examples.coefficient_extraction import run as coefficient_lesson
from examples.simple_examples.color_gallery import run as color_gallery_lesson
from examples.simple_examples.convex_hull_membership import run as hull_lesson
from examples.simple_examples.ellipse_classification import run as ellipse_lesson
from examples.simple_examples.performance_score_contour import run as score_contour_lesson
from examples.simple_examples.runge_kutta_oscillator import run as oscillator_lesson
from examples.simple_examples.sampling_methods import narrow_corner, outside_circle
from examples.simple_examples.sampling_methods import run as sampling_lesson
from examples.simple_examples.signal_filtering import run as filtering_lesson

LESSONS_WITH_FIGURES: dict[
    str, Callable[..., ImmutableArrayRecord | tuple[ImmutableArrayRecord, ...]]
] = {
    "convex_hull_membership": hull_lesson,
    "ellipse_classification": ellipse_lesson,
    "bounding_box_samples": bounding_box_lesson,
    "sampling_methods": sampling_lesson,
    "runge_kutta_oscillator": oscillator_lesson,
    "signal_filtering": filtering_lesson,
    "color_gallery": color_gallery_lesson,
    "performance_score_contour": score_contour_lesson,
    "truss_analysis_cases": truss_cases_lesson,
}
"""Entry functions of the nine lessons with figures, keyed by script stem."""


@pytest.mark.parametrize("switch", ["show_figures", "keep_figures"])
@pytest.mark.parametrize("stem", list(LESSONS_WITH_FIGURES))
def test_tool_demos_reject_a_display_switch_that_is_not_a_boolean(
    stem: str, switch: str, tmp_path: Path
) -> None:
    """A non-Boolean display switch raises ``TypeError`` before the run folder exists."""
    # The empty text is false as a truth value, so only a type check rejects it.
    switches: dict[str, bool | str] = {"show_figures": False, "keep_figures": False, switch: ""}
    with pytest.raises(TypeError, match=f"{switch} must be a Boolean"):
        LESSONS_WITH_FIGURES[stem](results_folder=tmp_path, **switches)
    assert list(tmp_path.iterdir()) == []


def test_hull_demo_facet_and_linear_programming_labels_agree() -> None:
    """Both membership methods label the rectangle queries alike; the segment has no hull."""
    comparison = hull_lesson(results_folder=None, show_figures=False)
    # The hull is the rectangle [0, 2] x [0, 1]; the first two queries lie inside it.
    assert comparison.area == pytest.approx(2.0, abs=1e-12)
    assert_array_equal(comparison.facet_inside, [True, True, False, False])
    assert_array_equal(comparison.linear_programming_inside, [True, True, False, False])
    # The linear program scores -1 for a feasible convex combination and 1 for a certified
    # infeasible one.
    assert_array_equal(comparison.linear_programming_score, [-1.0, -1.0, 1.0, 1.0])
    # The segment points have affine rank one, so only the linear program classifies them.
    assert comparison.segment_rank_error != ""
    assert_array_equal(comparison.segment_inside, [True, False])


def test_ellipse_demo_labels_follow_the_normalized_radius() -> None:
    """Each label follows the radius rule, every sample lies in its box, and a seed repeats."""
    first = ellipse_lesson(number_samples=64, rng=3, results_folder=None, show_figures=False)
    second = ellipse_lesson(number_samples=64, rng=3, results_folder=None, show_figures=False)
    assert first == second
    for samples, radius, inside, lower, upper in (
        (
            first.samples_2d,
            first.normalized_radius_squared_2d,
            first.inside_2d,
            [-3.0, -3.0],
            [7.0, 5.0],
        ),
        (
            first.samples_3d,
            first.normalized_radius_squared_3d,
            first.inside_3d,
            [-3.0, -3.0, -3.0],
            [7.0, 5.0, 9.0],
        ),
    ):
        assert samples.shape == (64, len(lower))
        assert np.all((samples >= lower) & (samples <= upper))
        assert_array_equal(inside, radius <= 1.0)
        # The shapes fill about 47 % and 26 % of their boxes, so 64 samples hold both labels.
        assert np.any(inside) and not np.all(inside)


def test_bounding_box_demo_boxes_enclose_the_included_samples() -> None:
    """The strict box is the extrema of the included rows, and the relaxed box contains it."""
    evidence = bounding_box_lesson(
        number_included=40, number_excluded=30, rng=5, results_folder=None, show_figures=False
    )
    included = evidence.samples[:40]
    assert_array_equal(evidence.labels, np.arange(70) < 40)
    assert np.all(evidence.strict_box.contains(included))
    assert_array_equal(evidence.strict_box.lower, included.min(axis=0))
    assert_array_equal(evidence.strict_box.upper, included.max(axis=0))
    assert np.all(evidence.relaxed_box.lower <= evidence.strict_box.lower)
    assert np.all(evidence.relaxed_box.upper >= evidence.strict_box.upper)
    assert np.any(evidence.is_shape)
    # Each label has a nearest sample of the other label, so both labels appear on the boundary.
    assert np.any(evidence.is_boundary & evidence.labels)
    assert np.any(evidence.is_boundary & ~evidence.labels)


def test_bounding_box_demo_needs_three_samples_before_the_run_folder(tmp_path: Path) -> None:
    """Two samples in total are rejected before the run folder; three samples run."""
    # Two samples in two coordinates give a singular covariance for the Mahalanobis boundary
    # distance.
    with pytest.raises(ValueError, match="at least 3"):
        bounding_box_lesson(
            number_included=1, number_excluded=1, results_folder=tmp_path, show_figures=False
        )
    assert list(tmp_path.iterdir()) == []
    evidence = bounding_box_lesson(
        number_included=1, number_excluded=2, results_folder=None, show_figures=False
    )
    assert evidence.samples.shape == (3, 2)


def test_sampling_demo_rows_stay_in_their_regions(tmp_path: Path) -> None:
    """Every method returns its rows inside its region; an invalid count leaves no folder."""
    regions = sampling_lesson(
        number_samples=4,
        burn_in_steps=5,
        thinning_steps=(2, 2, 2),
        rng=1,
        results_folder=None,
        show_figures=False,
    )
    assert [region.name for region in regions] == ["box", "outside-circle", "corner"]
    criteria = {"outside-circle": outside_circle, "corner": narrow_corner}
    for region in regions:
        for rows in (region.random, region.latin_hypercube, region.hit_and_run):
            assert rows.shape == (4, 2)
            assert np.all(region.bounds.contains(rows))
            if region.name in criteria:
                assert np.all(criteria[region.name](rows))
    assert regions[0].full_factorial is not None
    # A 2-level full factorial grid holds the four corners, the first coordinate varying fastest.
    assert_array_equal(
        regions[0].full_factorial, [[-2.0, -2.0], [1.0, -2.0], [-2.0, 3.0], [1.0, 3.0]]
    )
    assert regions[1].full_factorial is None and regions[2].full_factorial is None
    # The count 5 is not a perfect square.
    with pytest.raises(ValueError, match="perfect square"):
        sampling_lesson(number_samples=5, results_folder=tmp_path, show_figures=False)
    assert list(tmp_path.iterdir()) == []


def test_sampling_demo_saves_the_one_cell_sequence_comparison(tmp_path: Path) -> None:
    """Two grid edges define one cell on each axis for the smallest valid sample."""
    sampling_lesson(
        number_samples=1,
        burn_in_steps=0,
        thinning_steps=(1, 1, 1),
        rng=1,
        results_folder=tmp_path,
        show_figures=False,
    )
    assert any(tmp_path.rglob("sampling_sequences.png"))


def test_runge_kutta_demo_shows_euler_energy_growth_and_rk4_accuracy() -> None:
    """RK4 follows the analytic oscillator; Forward Euler gains the predicted energy."""
    comparison = oscillator_lesson(results_folder=None, show_figures=False)
    assert comparison.times.size == 21
    assert comparison.methods == ("4thOrder", "ForwardEuler")
    assert_array_equal(comparison.exact_states[:, 0], np.cos(comparison.times))
    # RK4 has a local error of order five; Forward Euler is first order.
    assert comparison.maximum_position_errors[0] < 1e-7
    assert comparison.maximum_position_errors[1] > 1e-2
    # One Euler step multiplies the energy exactly by 1 + h^2.
    expected_ratio = float(np.prod(1.0 + np.diff(comparison.times) ** 2))
    assert comparison.energy_ratios[1] == pytest.approx(expected_ratio, rel=1e-12)
    # A time step larger than the end time gives a grid of one time.
    with pytest.raises(ValueError, match="at least two times"):
        oscillator_lesson(time_step=2.0, end_time=1.0, results_folder=None, show_figures=False)


@pytest.mark.parametrize("scale", [1.0, 1e308, 5e-324])
def test_runge_kutta_demo_energy_ratio_ignores_a_common_scale_of_the_constants(
    scale: float,
) -> None:
    """Equal mass and stiffness give the same Euler energy ratio from 5e-324 to 1e308."""
    comparison = oscillator_lesson(
        time_step=1.0,
        end_time=2.0,
        mass=scale,
        spring_stiffness=scale,
        methods=("ForwardEuler",),
        results_folder=None,
        show_figures=False,
    )
    # omega = sqrt(k / m) = 1, so two unit Euler steps from [1, 0] reach [1, -1] and then [0, -2],
    # with the energy ratio (1 + 1^2)^2 = 4. The direct energy (m v^2 + k x^2) / 2 overflows at
    # 1e308 and underflows to zero at 5e-324.
    assert_array_equal(comparison.states[0][-1], [0.0, -2.0])
    assert comparison.energy_ratios[0] == 4.0


def test_runge_kutta_demo_handles_a_stiffness_to_mass_quotient_outside_the_float64_range() -> None:
    """Unequal constant scales give energy ratios of 1, or ``ValueError`` when omega^2 overflows."""
    comparison = oscillator_lesson(
        mass=1e200, spring_stiffness=1e-200, results_folder=None, show_figures=False
    )
    # k / m = 1e-400 underflows to zero, but omega = 1e-200 is representable; the motion is below
    # the float64 resolution.
    assert_array_equal(comparison.energy_ratios, [1.0, 1.0])
    for trajectory in comparison.states:
        assert_array_equal(trajectory[-1], [1.0, 0.0])
    # Swapped constants give omega^2 = 1e400, which overflows.
    with pytest.raises(ValueError, match="finite"):
        oscillator_lesson(
            mass=1e-200, spring_stiffness=1e200, results_folder=None, show_figures=False
        )


def test_signal_filtering_demo_chunked_filter_equals_the_complete_run() -> None:
    """The chunked filter equals the complete run, and both time-constant policies act."""
    comparison = filtering_lesson(time_step=0.05, results_folder=None, show_figures=False)
    largest_interval = float(np.max(np.diff(comparison.times)))
    # The continuation state carries the last output, input, time, and effective time constant.
    assert np.array_equal(comparison.chunked_filtered_signal, comparison.filtered_signal)
    assert comparison.clamped_time_constant == largest_interval
    assert comparison.time_constant_policy_error != ""
    # The clamp policy raises the request time_step / 10 to the largest interval; the requested 0.1
    # is larger, so it stays.
    assert comparison.filter_state.time_constant == max(0.1, largest_interval)
    # A grid of 7 times is too short for Spencer smoothing.
    with pytest.raises(ValueError, match="nine times"):
        filtering_lesson(end_time=0.3, time_step=0.05, results_folder=None, show_figures=False)


def test_coefficient_demo_recovers_both_polynomials_and_saves_them(tmp_path: Path) -> None:
    """Probes recover both polynomials exactly, H equals 2 Q, and the archive matches."""
    result = coefficient_lesson(results_folder=tmp_path)
    expected_q = [
        [1.0, 2.5, 3.0, 3.5],
        [2.5, 2.0, 4.0, 4.5],
        [3.0, 4.0, 3.0, 5.0],
        [3.5, 4.5, 5.0, 4.0],
    ]
    assert_allclose(result.affine.linear, [[-1.0, 2.0, -3.0, 4.0]], atol=1e-10)
    assert_allclose(result.affine.constant, [-5.0], atol=1e-10)
    assert_allclose(result.quadratic.quadratic, [expected_q], atol=1e-10)
    assert_allclose(result.quadratic.linear, [[11.0, 12.0, 13.0, 14.0]], atol=1e-10)
    assert_allclose(result.quadratic.constant, [15.0], atol=1e-10)
    assert result.symbolic is not None and result.symbolic.quadratic is not None
    # The model x^T Q x has no one-half factor, while the program form (1/2) x^T H x has it,
    # so H = 2 Q. The symbolic route needs SymPy from designoptpy-point[symbolic].
    assert_array_equal(result.symbolic.quadratic, 2.0 * result.quadratic.quadratic[0])
    assert result.archive_path is not None
    assert result.archive_path.is_relative_to(tmp_path)
    archive = json.loads(result.archive_path.read_text(encoding="utf-8"))
    assert_array_equal(archive["affine"]["linear"], result.affine.linear)
    assert_array_equal(archive["affine"]["constant"], result.affine.constant)
    assert_array_equal(archive["quadratic"]["quadratic"], result.quadratic.quadratic)
    assert_array_equal(archive["quadratic"]["linear"], result.quadratic.linear)
    assert archive["affine"]["probe_rows"] == 5
    assert archive["quadratic"]["probe_rows"] == 15
    assert_array_equal(archive["symbolic"]["hessian"], result.symbolic.quadratic)


def test_truss_cases_demo_matches_hand_statics_and_equilibrium() -> None:
    """The two-bar case matches hand statics, and every case is in equilibrium."""
    cases = truss_cases_lesson(results_folder=None, show_figures=False)
    assert [case.name for case in cases] == [
        "two-bar-planar",
        "six-bar-planar",
        "three-bar-spatial",
        "twelve-bar-spatial",
        "six-bar-spatial",
    ]
    root3 = math.sqrt(3.0)
    two_bar = cases[0].result
    # Free-node equilibrium gives T2 = 2000 / sqrt(3) N and T1 = -T2 / 2. The extensions T L / (E A)
    # give the displacement, and T / A gives the stresses in MPa.
    assert_allclose(two_bar.axial_force, [-1000.0 / root3, 2000.0 / root3], rtol=1e-9)
    assert_allclose(two_bar.displacements[2], [-1.0 / (21.0 * root3), -1.0 / 7.0], rtol=1e-9)
    assert_allclose(two_bar.stress, [-10.0 / root3, 20.0 / root3], rtol=1e-9)
    for case in cases:
        forces = case.model.node_forces
        residual = case.result.reactions.sum(axis=0) + forces.sum(axis=0)
        assert np.all(np.abs(residual) <= 1e-9 * np.abs(forces).sum())


def test_color_gallery_lists_every_palette_and_colormap() -> None:
    """The gallery holds 21 palettes and 54 colormaps in order, with channels in [0, 1]."""
    gallery = color_gallery_lesson(number_levels=3, results_folder=None, show_figures=False)
    families = [palette.family for palette in gallery.palettes]
    # The cmocean maps need the optional cmocean package of designoptpy-core[colors].
    assert families == ["roles", "ibm", "okabe-ito"] + ["tol"] * 18
    # Good, bad, the eight item colors, neutral, and phase.
    assert gallery.palettes[0].colors.shape == (12, 3)
    assert len({palette.name for palette in gallery.palettes}) == 21
    maps = [(entry.family, entry.invert) for entry in gallery.colormaps]
    assert maps == (
        [("roles", False)] * 2
        + [("viridis", False)] * 8
        + [("cmocean", False)] * 22
        + [("cmocean", True)] * 22
    )
    assert [entry.name for entry in gallery.colormaps[:2]] == ["signed", "magnitude"]
    for colors in [palette.colors for palette in gallery.palettes]:
        assert np.all((colors >= 0.0) & (colors <= 1.0))
    for entry in gallery.colormaps:
        assert entry.colors.shape == (3, 3)
        assert np.all((entry.colors >= 0.0) & (entry.colors <= 1.0))
    # The signed map has 257 table entries, so its middle level is the zero color within one byte
    # step.
    zero = [int(SIGNED_ZERO_COLOR[index : index + 2], 16) / 255.0 for index in (1, 3, 5)]
    assert_allclose(gallery.colormaps[0].colors[1], zero, atol=1.0 / 255.0)


def test_score_contour_demo_labels_come_from_deficits() -> None:
    """Labels follow the deficits under both policies; the policy changes only the scores."""
    default = score_contour_lesson(results_folder=None, show_figures=False)
    worst = score_contour_lesson(
        scoring_policy=DeficitScoringPolicy(score_good="worst-case", score_bad="worst-case"),
        results_folder=None,
        show_figures=False,
    )
    assert default.grid_shape == (21, 21)
    # Per measure, 7 of the 21 grid values (2.05 to 2.95) lie inside the limits [2, 3].
    assert int(np.count_nonzero(default.labels)) == 49
    for grid in (default, worst):
        assert_array_equal(grid.labels, np.all(grid.deficits <= 0.0, axis=1))
    assert_array_equal(default.labels, worst.labels)
    # Row r is [c[r // 21], c[r % 21]], with c = linspace(1, 4, 21): c[10] = 2.5 and c[20] = 4.
    assert_array_equal(default.measures[10 * 21 + 10], [2.5, 2.5])
    assert_allclose(default.measures[1], [1.0, 1.15], rtol=0.0, atol=1e-12)
    # The default score of a good design is the negative geometric mean of its margins, and of a bad
    # one the Euclidean norm of its deficits.
    assert default.scores[10 * 21 + 10] == pytest.approx(-0.5, abs=1e-12)
    assert default.scores[-1] == pytest.approx(math.sqrt(2.0), abs=1e-12)
    assert worst.scores.min() == pytest.approx(-0.5, abs=1e-12)
    assert worst.scores.max() == pytest.approx(1.0, abs=1e-12)
