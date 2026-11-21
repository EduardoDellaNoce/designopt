# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test samplers that draw designs inside component candidate regions.

Rejection samplers draw proposals in a box and keep the designs inside the regions. The
hit-and-run sampler moves along chords inside the regions; a chord is the segment of a line that
lies inside a region. Proposal budgets and cancellation stop sampling work.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np
import pytest
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray, IntArray
from designoptpy.core.geometry import Box
from designoptpy.sso import (
    AnalyticalRegion,
    BoundingBoxRegion,
    CandidateRegion,
    ComponentLayout,
    PlanarCut,
    PlanarRegion,
    RegionClassification,
    RegionDefinition,
    SamplingControls,
    SamplingResult,
    sample_all_feasible,
    sample_individual_feasible,
    sample_set_hit_and_run,
)
from designoptpy.sso.regions import SamplingLimitError


def test_component_sampling() -> None:
    """Return the requested feasible row counts from all three component sampler families.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Joint rejection, individual assembly, and chord walks must all retain feasible sample rows.

    Regression: Feasible sampler families returning wrong-width or outside-region designs.
    """
    regions = (
        BoundingBoxRegion(
            Box(np.zeros(2), np.ones(2)), Box(np.array([0.0, 0.0]), np.array([0.5, 1.0]))
        ),
    )
    layout = ComponentLayout((np.array([0, 1]),), 2)
    result = sample_all_feasible(regions, layout, 30, np.random.default_rng(1))
    assert result.samples.shape == (30, 2)
    assert np.all(regions[0].classify(result.samples).is_inside)
    individual = sample_individual_feasible(regions, layout, 20, np.random.default_rng(2))
    assert individual.samples.shape == (20, 2)
    assert np.all(regions[0].classify(individual.samples).is_inside)
    hit_and_run = sample_set_hit_and_run(regions, layout, 15, np.random.default_rng(4))
    assert hit_and_run.samples.shape == (15, 2)
    assert np.all(regions[0].classify(hit_and_run.samples).is_inside)


def test_all_and_individual_sampler_options_are_forwarded() -> None:
    """Forward one read-only-style option mapping at every sampling call.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both samplers count one proposal per component-region membership test. Three complete
    designs of two components therefore cost six units in either sampler.

    Regression: Preserve scoped base-sampler options and component-membership proposal counts.
    """

    calls: list[tuple[int, int, float]] = []

    def fixed_sampler(
        box: Box,
        number_samples: int,
        rng: np.random.Generator,
        **options: float,
    ) -> FloatArray:
        """Repeat the configured coordinate value and record sampler options and request
        dimensions.

        Parameters
        ----------
        box : Box
            Box that defines the coordinate bounds of the requested samples.
        number_samples : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.
        **options : float
            Scoped keyword options forwarded by the calling workflow.

        Returns
        -------
        ndarray of float
            Matrix of shape (number_samples, box.dimension) filled with the configured value
            option.

        Notes
        -----
        Three complete two-component designs cost six membership tests in either rejection
        sampler.
        """
        del rng
        value = float(options["value"])
        calls.append((box.dimension, number_samples, value))
        return np.full((number_samples, box.dimension), value)

    regions = (
        BoundingBoxRegion(Box(np.zeros(1), np.ones(1))),
        BoundingBoxRegion(Box(np.zeros(1), np.ones(1))),
    )
    layout = ComponentLayout((np.array([0]), np.array([1])), 2)
    options: Mapping[str, object] = {"value": 0.25}
    all_result = sample_all_feasible(
        regions,
        layout,
        3,
        np.random.default_rng(1),
        sampler=fixed_sampler,
        sampling_method_options=options,
    )
    individual = sample_individual_feasible(
        regions,
        layout,
        3,
        np.random.default_rng(2),
        sampler=fixed_sampler,
        sampling_method_options=options,
    )
    np.testing.assert_allclose(all_result.samples, 0.25)
    np.testing.assert_allclose(individual.samples, 0.25)
    assert all_result.attempted_count == individual.attempted_count == 6
    assert calls
    np.testing.assert_allclose([value for _, _, value in calls], 0.25, atol=1e-12)


def test_feasible_sampler_families_use_the_supplied_base_sampler() -> None:
    """Both feasible sampler families retain the controlled three-quarter point.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Repeated interior points make sampler forwarding visible without random-draw assumptions.

    Regression: Prevent feasible samplers from bypassing a configured base sampler.
    """
    region = BoundingBoxRegion(Box(np.zeros(1), np.ones(1)))
    layout = ComponentLayout((np.array([0]),), 1)
    base_calls: list[int] = []

    def base_sampler(
        box: Box,
        count: int,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Repeat the three-quarter point so the forwarded sampler is observable.

        Parameters
        ----------
        box : Box
            Box that defines the coordinate bounds of the requested samples.
        count : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.

        Returns
        -------
        ndarray of float
            Matrix of shape (count, box.dimension) repeating box.lower + 0.75 * box.lengths.

        Notes
        -----
        Repeated three-quarter points make forwarding observable without assumptions about
        random draws.
        """

        base_calls.append(count)
        del rng
        return np.broadcast_to(box.lower + 0.75 * box.lengths, (count, box.dimension)).copy()

    all_result = sample_all_feasible(
        (region,),
        layout,
        4,
        np.random.default_rng(1),
        controls=SamplingControls(maximum_evaluations=4, maximum_padding=0),
        sample_design_space=True,
        sampler=base_sampler,
    )
    individual_result = sample_individual_feasible(
        (region,),
        layout,
        4,
        np.random.default_rng(2),
        controls=SamplingControls(maximum_evaluations=4, maximum_padding=0),
        sample_design_space=True,
        sampler=base_sampler,
    )
    assert all_result.samples.shape == (4, 1)
    assert individual_result.samples.shape == (4, 1)
    np.testing.assert_allclose(all_result.samples, 0.75, rtol=0, atol=1e-12)
    np.testing.assert_allclose(individual_result.samples, 0.75, rtol=0, atol=1e-12)
    assert base_calls


@pytest.mark.parametrize("sample", [sample_all_feasible, sample_individual_feasible])
def test_sampler_rejects_outside_proposals_for_uninitialized_regions(
    sample: Callable[..., SamplingResult],
) -> None:
    """Initialization semantics cannot bypass the declared proposal box.

    Parameters
    ----------
    sample : callable
        Feasible sampler selected by the parameterized case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A proposal must satisfy its sampling bounds before region membership can accept it.

    Regression: Uninitialized-region semantics admitting proposals outside the declared box.
    """
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    with pytest.raises(ValueError, match="proposal box"):
        sample(
            [BoundingBoxRegion(bounds)],
            ComponentLayout((np.array([0, 1]),), 2),
            2,
            np.random.default_rng(1),
            sampler=lambda box, n, rng: np.full((n, 2), 2.0),
        )


@pytest.mark.parametrize("sampler_function", [sample_all_feasible, sample_individual_feasible])
def test_refill_uses_only_needed_rows_within_remaining_allowance(
    sampler_function: Callable[..., SamplingResult],
) -> None:
    """Three then one feasible points fill four rows using only five proposals.

    Parameters
    ----------
    sampler_function : callable
        Joint or individual rejection sampler selected for the controlled refill case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Three accepted initial rows need one additional proposal to reach four rows within a
    five-proposal cap.

    Regression: Refills requesting excess rows or exceeding the remaining proposal allowance.
    """
    region = AnalyticalRegion(Box([0], [1]), score_function=lambda x: 0.1 - x[:, 0])
    layout = ComponentLayout((np.array([0]),), 1)

    def sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Put one rejected point in the initial four-point proposal.

        Parameters
        ----------
        box : Box
            Box that defines the coordinate bounds of the requested samples. Ignored by this
            controlled callback.
        count : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.

        Returns
        -------
        ndarray of float
            For count four, column [0, 0.5, 0.5, 0.5]; otherwise a (count, 1) column filled with
            0.5.

        Notes
        -----
        Three accepted initial rows need one additional proposal to reach four rows within a
        five-proposal cap.
        """
        return np.array([[0], [0.5], [0.5], [0.5]]) if count == 4 else np.full((count, 1), 0.5)

    result = sampler_function(
        [region],
        layout,
        4,
        np.random.default_rng(4),
        controls=SamplingControls(maximum_evaluations=5),
        sampler=sampler,
    )
    assert result.attempted_count == 5
    np.testing.assert_allclose(result.samples, np.full((4, 1), 0.5), atol=1e-12)


def test_individual_sampler_obeys_global_total_and_optional_component_caps() -> None:
    """Two independent components cannot double a four-proposal operation cap.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The first component uses all four proposals, so the second component stops with no rows. The
    typed error keeps that completed work.

    Regression: Prevent individual components from each reusing the full operation proposal budget.
    """
    regions = [BoundingBoxRegion(Box([0], [1])) for _ in range(2)]
    layout = ComponentLayout((np.array([0]), np.array([1])), 2)
    with pytest.raises(SamplingLimitError, match="sampling limit") as stopped:
        sample_individual_feasible(
            regions,
            layout,
            4,
            np.random.default_rng(1),
            controls=SamplingControls(maximum_evaluations=4),
        )
    assert stopped.value.limit == "maximum_evaluations"
    assert stopped.value.component == 1
    assert (stopped.value.attempted_count, stopped.value.accepted_count) == (4, 0)
    assert stopped.value.requested_count == 4
    result = sample_individual_feasible(
        regions,
        layout,
        4,
        np.random.default_rng(1),
        controls=SamplingControls(maximum_evaluations=8),
        maximum_evaluations_per_component=4,
    )
    assert result.attempted_count == 8
    assert np.all(result.samples >= 0) and np.all(result.samples <= 1)


def test_sampling_proposal_budget_and_cancellation_stop_sampling() -> None:
    """Five membership tests cannot supply three designs of two components.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each complete design costs two tests, so the cap admits two designs (four tests). The typed
    error reports that work. Cancellation stops before any proposal with a plain RuntimeError.

    Regression: Stop at proposal limits and distinguish exhaustion from cancellation.
    """
    regions = [BoundingBoxRegion(Box([0], [1])), BoundingBoxRegion(Box([0], [1]))]
    layout = ComponentLayout((np.array([0]), np.array([1])), 2)
    with pytest.raises(SamplingLimitError, match="sampling limit") as stopped:
        sample_all_feasible(
            regions,
            layout,
            3,
            np.random.default_rng(1),
            controls=SamplingControls(maximum_evaluations=5, maximum_padding=0),
        )
    assert stopped.value.limit == "maximum_evaluations"
    assert (stopped.value.attempted_count, stopped.value.accepted_count) == (4, 2)
    assert stopped.value.requested_count == 3
    assert stopped.value.component is None
    with pytest.raises(RuntimeError, match="cancelled") as cancelled:
        sample_all_feasible(regions, layout, 1, np.random.default_rng(1), cancellation=lambda: True)
    assert not isinstance(cancelled.value, SamplingLimitError)


@pytest.mark.parametrize("sample", [sample_individual_feasible, sample_set_hit_and_run])
def test_empty_sampling_validates_component_width_and_options(
    sample: Callable[..., SamplingResult],
) -> None:
    """Zero requested rows retain their column layout and validation without invoking a sampler.

    Parameters
    ----------
    sample : callable
        Feasible sampler selected by the parameterized case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An empty sample still has a defined layout width and consumes no membership tests.

    Regression: Prevent zero-row requests from bypassing dimension or option validation.
    """
    layout = ComponentLayout((np.array([0, 1]),), 2)
    with pytest.raises(ValueError, match="dimension"):
        sample([BoundingBoxRegion(Box([0], [1]))], layout, 0, np.random.default_rng(1))
    with pytest.raises(TypeError, match="options"):
        sample(
            [BoundingBoxRegion(Box([0, 0], [1, 1]))],
            layout,
            0,
            np.random.default_rng(1),
            sampling_method_options={1: 2},
        )
    result = sample([BoundingBoxRegion(Box([0, 0], [1, 1]))], layout, 0, np.random.default_rng(1))
    assert result.samples.shape == (0, 2)
    assert result.attempted_count == 0


def test_individual_sampler_returns_finite_padding_in_layout_order() -> None:
    """Assemble full padding designs for noncontiguous component indices.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Full padding rows assemble local proposals in the declared global coordinate layout.

    Regression: Keep finite full-design padding aligned with noncontiguous component indices.
    """

    layout = ComponentLayout((np.array([2, 0]), np.array([1])), 3)
    regions = (
        BoundingBoxRegion(
            Box(np.zeros(2), np.ones(2)),
            Box(np.zeros(2), np.array([0.2, 0.3])),
            sampling_box_slack=1.0,
        ),
        BoundingBoxRegion(
            Box(np.zeros(1), np.ones(1)),
            Box(np.array([0.4]), np.array([0.6])),
            sampling_box_slack=1.0,
        ),
    )
    sampled = sample_individual_feasible(
        regions,
        layout,
        12,
        np.random.default_rng(8),
        controls=SamplingControls(maximum_padding=None),
    )
    assert np.all(sampled.samples[:, 2] <= 0.2)
    assert np.all(sampled.samples[:, 0] <= 0.3)
    assert np.all((sampled.samples[:, 1] >= 0.4) & (sampled.samples[:, 1] <= 0.6))
    assert sampled.padding_samples.shape[0] > 0
    assert np.all(np.isfinite(sampled.padding_samples))


def test_individual_sampler_can_preserve_an_explicit_partial_partition() -> None:
    """The opt-out retains unassigned columns as unavailable not-a-number (NaN) values.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The explicit opt-out preserves unassigned coordinates as NaN rather than inventing values.

    Regression: Partial layouts being accepted implicitly or losing unavailable-column markers.
    """

    layout = ComponentLayout((np.array([0]),), 2, require_complete=False)
    region = BoundingBoxRegion(Box(np.zeros(1), np.ones(1)))
    with pytest.raises(ValueError, match="complete zero-based partition"):
        sample_individual_feasible(
            (region,),
            layout,
            3,
            np.random.default_rng(1),
        )
    sampled = sample_individual_feasible(
        (region,),
        layout,
        3,
        np.random.default_rng(1),
        require_complete_component_partition=False,
    )
    assert np.all(np.isfinite(sampled.samples[:, 0]))
    assert np.all(np.isnan(sampled.samples[:, 1]))


def test_hit_and_run_direction_options_are_forwarded_and_reproducible() -> None:
    """Pass scoped options to the direction sampler; a repeated seed repeats the walk.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A fixed direction callback and identical generator states must produce the same walk.

    Regression: Preserve scoped direction options and seeded hit-and-run reproducibility.
    """

    option_values: list[float] = []

    def directions(
        box: Box,
        number_samples: int,
        rng: np.random.Generator,
        **options: float,
    ) -> FloatArray:
        """Repeat the configured direction value and record the forwarded direction option.

        Parameters
        ----------
        box : Box
            Box that defines the coordinate bounds of the requested samples. Ignored by this
            controlled callback.
        number_samples : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.
        **options : float
            Scoped keyword options forwarded by the calling workflow.

        Returns
        -------
        ndarray of float
            Direction matrix of shape (number_samples, 1) filled with the configured direction
            option.

        Notes
        -----
        A fixed direction callback and identical generator states must produce the same walk.
        """
        del box, rng
        value = float(options["direction"])
        option_values.append(value)
        return np.full((number_samples, 1), value)

    region = BoundingBoxRegion(Box(np.zeros(1), np.ones(1))).generated([[0.2], [0.8]])
    layout = ComponentLayout((np.array([0]),), 1)
    first = sample_set_hit_and_run(
        (region,),
        layout,
        3,
        np.random.default_rng(17),
        number_candidate_samples=6,
        sampler=directions,
        sampling_method_options={"direction": 1.0},
    )
    second = sample_set_hit_and_run(
        (region,),
        layout,
        3,
        np.random.default_rng(17),
        number_candidate_samples=6,
        sampler=directions,
        sampling_method_options={"direction": 1.0},
    )
    np.testing.assert_allclose(first.samples, second.samples, rtol=0.0, atol=1e-15)
    assert option_values
    np.testing.assert_allclose(option_values, 1.0, atol=1e-12)


def test_hit_and_run_honors_padding_caps_and_rejects_a_proposal_cap() -> None:
    """Hit-and-run returns no padding, and its walk budgets replace a proposal cap.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Chord walks have separate work controls and do not generate rejected-proposal padding.

    Regression: Hit-and-run fabricating padding or accepting an unsupported rejection-proposal cap.
    """

    region = BoundingBoxRegion(Box(np.zeros(1), np.ones(1))).generated([[0.2], [0.8]])
    layout = ComponentLayout((np.array([0]),), 1)
    sampled = sample_set_hit_and_run(
        (region,),
        layout,
        2,
        np.random.default_rng(3),
        controls=SamplingControls(maximum_padding=0),
        number_candidate_samples=4,
    )
    assert sampled.samples.shape == (2, 1)
    assert sampled.padding_samples.shape == (0, 1)
    with pytest.raises(ValueError, match="maximum_evaluations"):
        sample_set_hit_and_run(
            (region,),
            layout,
            2,
            np.random.default_rng(3),
            controls=SamplingControls(maximum_evaluations=100),
        )


def test_hit_and_run_accepts_coordinate_directions() -> None:
    """A zero direction component leaves that coordinate unchanged.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A zero component contributes no coordinate displacement along the sampled line.

    Regression: Zero direction coordinates moving or invalidating an otherwise valid chord.
    """
    bounds = Box([0.0, 0.0], [1.0, 1.0])
    region = BoundingBoxRegion(
        bounds,
        Box([0.2, 0.2], [0.8, 0.8]),
        RegionDefinition([[0.2, 0.5], [0.8, 0.5]], [True, True]),
    )
    result = sample_set_hit_and_run(
        [region],
        ComponentLayout((np.array([0, 1]),), 2),
        2,
        np.random.default_rng(1),
        sampler=lambda box, n, rng: np.tile([1.0, 0.0], (n, 1)),
        number_candidate_samples=2,
    )
    assert result.samples.shape == (2, 2)
    np.testing.assert_allclose(result.samples[:, 1], [0.5, 0.5], rtol=0, atol=1e-12)
    assert np.all(region.classify(result.samples).is_inside)


@pytest.mark.parametrize("magnitude", [1.0, 1e-310])
def test_set_walk_moves_only_in_free_coordinates(magnitude: float) -> None:
    """Move inside a horizontal interval for ordinary and tiny directions.

    Parameters
    ----------
    magnitude : float
        Direction magnitude: one or the subnormal value 1e-310.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both supplied direction coordinates are nonzero. The fixed coordinate must be masked before
    normalization and bounded chord construction.

    Regression: Fixed coordinates or tiny direction magnitudes disabling valid set-walk motion.
    """
    region = BoundingBoxRegion(Box([0, 0], [1, 1])).generated([[0.2, 0.4], [0.8, 0.4]])

    def directions(box: Box, number_samples: int, rng: np.random.Generator) -> FloatArray:
        """Return controlled equal direction components for each requested row.

        Parameters
        ----------
        box : Box
            Box that defines the coordinate bounds of the requested samples. Ignored by this
            controlled callback.
        number_samples : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.

        Returns
        -------
        ndarray of float
            Direction matrix of shape (number_samples, 2) with both components equal to the
            captured magnitude.

        Notes
        -----
        Mask fixed coordinates before normalizing direction and intersecting the chord with the
        proposal box.
        """
        del box, rng
        return np.full((number_samples, 2), magnitude)

    result = sample_set_hit_and_run(
        (region,),
        ComponentLayout(([0, 1],), 2),
        8,
        np.random.default_rng(31),
        sampler=directions,
        steps_per_sample=1,
        selection="random",
    )
    np.testing.assert_allclose(result.samples[:, 1], 0.4, atol=1e-12)
    assert np.all((result.samples[:, 0] > 0.2) & (result.samples[:, 0] < 0.8))
    assert np.ptp(result.samples[:, 0]) > 0.1
    assert region.classify(result.samples).is_inside.all()


def test_set_walk_preserves_a_single_point_candidate() -> None:
    """Return a fixed candidate point when its proposal box has no free coordinate.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A zero-dimensional proposal box has no chord direction. Its retained seed remains the only
    valid chain state.

    Regression: A zero-dimensional candidate failing or moving away from its only point.
    """
    region = BoundingBoxRegion(Box([0, 0], [1, 1])).generated([[0.3, 0.4]])
    result = sample_set_hit_and_run(
        (region,),
        ComponentLayout(([0, 1],), 2),
        3,
        np.random.default_rng(31),
        selection="random",
    )
    np.testing.assert_allclose(result.samples, [[0.3, 0.4]] * 3, atol=1e-12)


def test_hit_and_run_uses_supplied_direction_boundary_and_selection() -> None:
    """Selected hit-and-run points remain feasible under the supplied chord and selection rules.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The containing interval gives an analytic chord. Callback observations identify the supplied
    refinement depth and candidate pool size without requiring internal invocation counts.

    Regression: Use configured direction, boundary-refinement, and selection callbacks.
    """
    region = BoundingBoxRegion(Box(np.zeros(1), np.ones(1)))
    layout = ComponentLayout((np.array([0]),), 1)
    base_calls: list[int] = []

    def base_sampler(
        box: Box,
        count: int,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Repeat the three-quarter point so the forwarded sampler is observable.

        Parameters
        ----------
        box : Box
            Box that defines the coordinate bounds of the requested samples.
        count : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.

        Returns
        -------
        ndarray of float
            Matrix of shape (count, box.dimension) repeating box.lower + 0.75 * box.lengths.

        Notes
        -----
        The one-dimensional containing interval gives an analytic chord and selected rows must
        remain feasible.
        """

        base_calls.append(count)
        del rng
        return np.broadcast_to(box.lower + 0.75 * box.lengths, (count, box.dimension)).copy()

    selection_calls: list[int] = []
    boundary_calls: list[int] = []

    def boundary(
        candidate: CandidateRegion,
        current: FloatArray,
        direction: FloatArray,
        box: Box,
        steps: int,
    ) -> tuple[float, float]:
        """Return the containing box chord and record refinement options.

        Parameters
        ----------
        candidate : CandidateRegion
            Candidate region whose membership the containing-box chord approximates. Ignored by
            this controlled callback.
        current : ndarray of float
            Finite current design vector through which the sampled line passes.
        direction : ndarray of float
            Direction vector used to parameterize a line through the current design.
        box : Box
            Box that defines the coordinate bounds of the requested samples.
        steps : int
            Configured boundary-refinement depth, recorded for forwarding checks.

        Returns
        -------
        tuple[float, float]
            Lower and upper line parameters of the containing-box chord through current in
            direction.

        Notes
        -----
        The one-dimensional containing interval gives an analytic chord and selected rows must
        remain feasible.
        """

        del candidate
        boundary_calls.append(steps)
        with np.errstate(divide="ignore"):
            first = np.where(
                direction > 0,
                (box.lower - current) / direction,
                (box.upper - current) / direction,
            )
            second = np.where(
                direction > 0,
                (box.upper - current) / direction,
                (box.lower - current) / direction,
            )
        return float(np.max(first)), float(np.min(second))

    def selection(
        reference: FloatArray,
        candidates: FloatArray,
        count: int,
        rng: np.random.Generator,
    ) -> IntArray:
        """Select the leading candidate rows and record their pool size.

        Parameters
        ----------
        reference : ndarray of float
            Reference sample rows supplied to the candidate-selection callback. Ignored by this
            controlled callback.
        candidates : ndarray of float
            Candidate sample matrix from which the callback selects rows.
        count : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.

        Returns
        -------
        ndarray of int
            Zero-based integer indices from zero through count - 1; these identify candidate
            rows rather than containing sample coordinates.

        Notes
        -----
        The one-dimensional containing interval gives an analytic chord and selected rows must
        remain feasible.
        """

        del reference, rng
        selection_calls.append(candidates.shape[0])
        return np.arange(count)

    hit_result = sample_set_hit_and_run(
        (region,),
        layout,
        4,
        np.random.default_rng(3),
        number_candidate_samples=8,
        boundary_refinement_steps=5,
        boundary_locator=boundary,  # type: ignore[arg-type]
        sampler=base_sampler,
        selection_strategy=selection,
        sample_design_space=True,
    )
    assert hit_result.samples.shape == (4, 1)
    assert region.classify(hit_result.samples).is_inside.all()
    assert selection_calls
    assert set(selection_calls) == {8}
    assert boundary_calls
    assert all(value == 5 for value in boundary_calls)
    assert base_calls


def test_hit_and_run_rejects_fractional_selection_indices() -> None:
    """Indices [0.9, 1.9] raise; an integer cast would truncate them to the rows [0, 1].

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A valid selection names exact candidate rows; 0.9 and 1.9 do not identify rows.

    Regression: Fractional selection results being silently truncated to integer row indices.
    """
    with pytest.raises(ValueError, match="selection_strategy"):
        sample_set_hit_and_run(
            (BoundingBoxRegion(Box([0], [1])),),
            ComponentLayout(([0],), 1),
            2,
            np.random.default_rng(3),
            number_candidate_samples=4,
            selection_strategy=lambda seeds, chains, count, rng: np.array([0.9, 1.9]),
        )


def test_hit_and_run_accepts_scoped_line_search_and_distance_options() -> None:
    """Scoped refinement and distance choices return the requested feasible sample rows.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The configured refinement and city-block distance must remain compatible with the supplied
    base sampler.

    Regression: Preserve feasible sampling with scoped boundary and distance options.
    """
    region = BoundingBoxRegion(Box(np.zeros(1), np.ones(1)))
    layout = ComponentLayout((np.array([0]),), 1)
    base_calls: list[int] = []

    def base_sampler(
        box: Box,
        count: int,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Repeat the three-quarter point so the forwarded sampler is observable.

        Parameters
        ----------
        box : Box
            Box that defines the coordinate bounds of the requested samples.
        count : int
            Requested sample count, a nonnegative integer.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.

        Returns
        -------
        ndarray of float
            Matrix of shape (count, box.dimension) repeating box.lower + 0.75 * box.lengths.

        Notes
        -----
        The configured refinement and city-block distance must remain compatible with the
        supplied base sampler.
        """

        base_calls.append(count)
        del rng
        return np.broadcast_to(box.lower + 0.75 * box.lengths, (count, box.dimension)).copy()

    configured_hit_result = sample_set_hit_and_run(
        (region,),
        layout,
        3,
        np.random.default_rng(4),
        number_candidate_samples=6,
        boundary_refinement_steps=4,
        selection_distance_options={
            "NormalizeDimensions": False,
            "Distance": "cityblock",
        },
        sampler=base_sampler,
    )
    assert configured_hit_result.samples.shape == (3, 1)
    assert region.classify(configured_hit_result.samples).is_inside.all()
    assert base_calls


def test_hit_and_run_rejects_a_box_side_length_outside_the_float_range() -> None:
    """The side length 1e308 - (-1e308) = 2e308 exceeds the float64 maximum of 1.8e308.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Subtracting -1e308 from 1e308 exceeds float64 range despite finite endpoints.

    Regression: Reject finite box endpoints whose difference exceeds float64 range.
    """
    domain = Box([-1e308], [1e308])
    region = BoundingBoxRegion(domain, domain, RegionDefinition([[0.0]], [True], [True]))
    with pytest.raises(ValueError, match="side length"):
        sample_set_hit_and_run((region,), ComponentLayout(([0],), 1), 4, np.random.default_rng(114))


def test_hit_and_run_cancellation_stops_sampling() -> None:
    """Seeded chains respect the cooperative stop.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Cancellation interrupts owned walk work through RuntimeError rather than a sampling-limit
    result.

    Regression: Prevent a seeded hit-and-run chain from continuing after cooperative cancellation.
    """
    region = BoundingBoxRegion.fit(Box([0], [1]), [[0.5]], [1])
    layout = ComponentLayout((np.array([0]),), 1)
    with pytest.raises(RuntimeError, match="cancelled"):
        sample_set_hit_and_run(
            [region],
            layout,
            1,
            np.random.default_rng(1),
            cancellation=lambda: True,
        )


def _proposal_stream(rows: list[float]) -> Callable[..., FloatArray]:
    """Return a sampler that hands out fixed rows in order, for any batch size.

    Parameters
    ----------
    rows : list of float
        One-dimensional proposals in drawing order.

    Returns
    -------
    callable
        Sampler ``sampler(box, count, rng)`` with the next ``count`` rows of the stream.
    """
    remaining = list(rows)

    def sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Return the next rows of the stream.

        Parameters
        ----------
        box : Box
            Proposal box; unused.
        count : int
            Number of rows.
        rng : numpy.random.Generator
            Generator; unused.

        Returns
        -------
        FloatArray
            Rows with shape ``(count, 1)``. An exhausted stream repeats an outside row.
        """
        del box, rng
        taken = [remaining.pop(0) if remaining else 0.9 for _ in range(count)]
        return np.asarray(taken, dtype=float)[:, None]

    return sampler


def _lower_half() -> tuple[AnalyticalRegion, ...]:
    """Return one region that accepts coordinates at or below 0.5.

    No inputs.

    Returns
    -------
    tuple of AnalyticalRegion
        One analytical region on ``[0, 1]``.
    """
    return (
        AnalyticalRegion(
            Box([0.0], [1.0]), lambda points: points[:, 0] - 0.5, consider_sampling_box=False
        ),
    )


def test_refill_batch_holds_the_requested_rows_and_keeps_a_proposal_prefix() -> None:
    """A refill holds ``number_samples`` rows, and rows after the last needed row are unused.

    No inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents refills of only the rows still needed, which exhaust near acceptance
    ``ln(N)/1000``, and prevents padding that drops rejected rows of earlier batches.
    """
    # Batch 1 is (in, out, out). Batch 2 holds three rows, in spite of two missing rows.
    rows = [0.1, 0.7, 0.8, 0.2, 0.9, 0.3, 0.95]
    layout = ComponentLayout((np.array([0]),), 1)
    result = sample_individual_feasible(
        _lower_half(),
        layout,
        3,
        np.random.default_rng(0),
        sampler=_proposal_stream(rows),
    )
    np.testing.assert_array_equal(result.samples[:, 0], [0.1, 0.2, 0.3])
    np.testing.assert_array_equal(result.padding_samples[:, 0], [0.7, 0.8, 0.9])
    assert result.attempted_count == 6
    assert result.batches == 2


@pytest.mark.parametrize("batch_size", [1, 2, 3, 7])
def test_padding_count_does_not_depend_on_the_batch_size(batch_size: int) -> None:
    """Every batch size keeps the same accepted rows and the same padding rows.

    Parameters
    ----------
    batch_size : int
        Cap on the proposals of one batch.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents padding that changes with the division of the stream into batches.
    """
    rows = [0.7, 0.1, 0.8, 0.9, 0.2, 0.3, 0.95, 0.4]
    result = sample_individual_feasible(
        _lower_half(),
        ComponentLayout((np.array([0]),), 1),
        3,
        np.random.default_rng(0),
        maximum_refill_batch_size=batch_size,
        sampler=_proposal_stream(rows),
    )
    np.testing.assert_array_equal(result.samples[:, 0], [0.1, 0.2, 0.3])
    np.testing.assert_array_equal(result.padding_samples[:, 0], [0.7, 0.8, 0.9])


def test_joint_sampler_refill_cap_splits_batches_without_changing_samples() -> None:
    """Split the joint sampler's request into capped batches of one proposal stream.

    No inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Each of the two one-coordinate components is fitted to its whole domain, so every proposal
    is accepted. Twenty designs with a cap of seven need the batches 7, 7, and 6, and each
    design costs one membership test per component, 40 in all. The uniform sampler draws the
    rows of one stream in order, so the capped batches return the designs of one uncapped
    batch. The cap accepts only positive integers.

    Regression: Prevents a refill cap that does not bound each batch or that changes the
    returned designs.
    """
    domain = Box(np.zeros(1), np.ones(1))
    regions = (BoundingBoxRegion(domain, domain), BoundingBoxRegion(domain, domain))
    layout = ComponentLayout((np.array([0]), np.array([1])), 2)
    capped = sample_all_feasible(
        regions, layout, 20, np.random.default_rng(3), maximum_refill_batch_size=7
    )
    uncapped = sample_all_feasible(regions, layout, 20, np.random.default_rng(3))
    assert capped.batches == 3
    assert capped.attempted_count == 40
    assert uncapped.batches == 1
    np.testing.assert_array_equal(capped.samples, uncapped.samples)
    with pytest.raises(ValueError, match="maximum_refill_batch_size"):
        sample_all_feasible(
            regions, layout, 20, np.random.default_rng(3), maximum_refill_batch_size=0
        )
    with pytest.raises(TypeError, match="maximum_refill_batch_size"):
        sample_all_feasible(
            regions,
            layout,
            20,
            np.random.default_rng(3),
            maximum_refill_batch_size=True,  # type: ignore[arg-type]
        )


def test_adaptive_batch_size_sizes_later_batches_by_the_remaining_need() -> None:
    """Check that ``adaptive_batch_size`` sizes later rejection batches from the observed need.

    Regression: the option leaves the batch sizes unchanged, returns rows outside a region,
    or lets a later batch exceed the first batch.

    Notes
    -----
    The individual sampler draws from the unit square, and its box region accepts 90 percent.
    The default refill batch holds all 1000 requested rows again, so about 2000 rows are tested.
    The adaptive batch holds about the 100 rows still missing divided by 0.9, so far fewer rows
    are tested. The joint sampler has two components that each accept 9 percent of the square,
    so the joint acceptance is about 0.8 percent. Its default batches hold only the designs
    still needed, so many small batches follow; the adaptive batches hold the designs expected
    to fill the need, up to ``number_samples``, so fewer batches are needed.
    """
    bounds = Box(np.zeros(2), np.ones(2))
    high = BoundingBoxRegion(bounds, Box(np.zeros(2), np.array([1.0, 0.9])))
    low = BoundingBoxRegion(bounds, Box(np.zeros(2), np.array([0.3, 0.3])))
    one = ComponentLayout((np.array([0, 1]),), 2)
    two = ComponentLayout((np.array([0, 1]), np.array([2, 3])), 4)
    individual = [
        sample_individual_feasible(
            (high,),
            one,
            1000,
            np.random.default_rng(1),
            sample_design_space=True,
            adaptive_batch_size=flag,
        )
        for flag in (False, True)
    ]
    joint = [
        sample_all_feasible(
            (low, low),
            two,
            200,
            np.random.default_rng(1),
            sample_design_space=True,
            adaptive_batch_size=flag,
        )
        for flag in (False, True)
    ]
    assert individual[0].attempted_count == 2000
    assert individual[1].attempted_count < 1500
    assert joint[1].batches < joint[0].batches / 2
    for result in (*individual, *joint):
        assert np.all(high.contains(result.samples[:, :2]))
    for result in joint:
        assert np.all(low.contains(result.samples[:, :2]) & low.contains(result.samples[:, 2:]))


def test_batch_chains_walks_all_chains_together_with_the_same_counts() -> None:
    """Check that ``batch_chains`` returns feasible walks with the counts of the default walk.

    Regression: the batched walk returns rows outside a region, changes the meaning of
    ``attempted_count`` or ``batches``, is not reproducible from a seed, or accepts a custom
    boundary locator that takes one point per call.

    Notes
    -----
    In the box region, every chord lies inside the region, so every proposal is accepted. Each
    of the 40 chains then makes its 3 transitions with one direction each: 120 attempts and
    40 chains in both modes. The octagon of eight planar cuts in the unit square has chords
    that end inside the box, so its walks also bisect toward the cut planes. Equal seeds give
    equal batched walks, and every returned row lies inside its region.
    """
    layout = ComponentLayout((np.array([0, 1]),), 2)
    box_region = BoundingBoxRegion(Box(np.zeros(2), np.ones(2))).generated([[0.1, 0.2], [0.4, 0.9]])
    counts = [
        sample_set_hit_and_run(
            (box_region,),
            layout,
            4,
            np.random.default_rng(3),
            batch_chains=flag,
        )
        for flag in (False, True)
    ]
    for result in counts:
        assert (result.attempted_count, result.batches) == (120, 40)
        assert np.all(box_region.contains(result.samples))

    angles = np.arange(8) * np.pi / 4
    outward = np.column_stack((np.cos(angles), np.sin(angles)))
    octagon = PlanarRegion(Box(np.zeros(2), np.ones(2))).generated(
        [[0.5, 0.5], [0.4, 0.6]],
        tuple(PlanarCut(0.5 + 0.3 * row, -row, np.ones(2)) for row in outward),
        envelope=Box(np.zeros(2), np.ones(2)),
    )
    first, second = (
        sample_set_hit_and_run((octagon,), layout, 10, np.random.default_rng(5), batch_chains=True)
        for _ in range(2)
    )
    np.testing.assert_array_equal(first.samples, second.samples)
    assert np.all(octagon.contains(first.samples))
    assert first.batches == 100

    def fixed_chord(
        region: CandidateRegion, point: FloatArray, direction: FloatArray, box: Box, steps: int
    ) -> tuple[float, float]:
        """Return a fixed chord; the batched walk must reject this locator before a call.

        Parameters
        ----------
        region : CandidateRegion
            Region of the chord; unused.
        point, direction : FloatArray
            Chain point and unit direction; unused.
        box : Box
            Proposal bounds; unused.
        steps : int
            Bisection depth; unused.

        Returns
        -------
        tuple of float and float
            The chord limits ``(0, 0)``.
        """
        del region, point, direction, box, steps
        return 0.0, 0.0

    with pytest.raises(ValueError, match="batch_chains"):
        sample_set_hit_and_run(
            (box_region,),
            layout,
            2,
            np.random.default_rng(1),
            boundary_locator=fixed_chord,
            batch_chains=True,
        )


class _BelowCallMeanRegion(BoundingBoxRegion):
    """Box region whose label also depends on the other rows of a call.

    A row is inside when it lies in the box and its first coordinate is at most the mean first
    coordinate of the call. A call with one row therefore labels exactly the box.
    """

    def classify(self, samples: ArrayLike) -> RegionClassification:
        """Label the rows in the box and at most at the mean first coordinate of the call.

        Parameters
        ----------
        samples : array_like
            Finite rows with two columns.

        Returns
        -------
        RegionClassification
            Labels, and the score -1 inside and +1 outside.
        """
        points = np.asarray(samples, dtype=float)
        in_box = BoundingBoxRegion.classify(self, points).is_inside
        inside = in_box & (points[:, 0] <= np.mean(points[:, 0]))
        return RegionClassification(inside, np.where(inside, -1.0, 1.0))


def test_batch_chains_keeps_chains_independent_for_a_custom_region() -> None:
    """Check that ``batch_chains`` gives a custom region one row per membership call.

    No call-time inputs.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents the batched walk from grouping the membership rows of a region whose
    labels can depend on the other rows of a call, which couples the chains and changes the
    transition distribution.

    The custom region labels one row by the unit square alone. Every chain starts at the seed
    ``(0.5, 0.5)`` and walks one transition along ``(1, 0)``. With one row per call, the chord
    spans the square, and every first proposal is accepted, in both walk modes: 200 drawn
    directions for 200 chains, and no unchanged seed. A grouped proposal test labels a row
    outside when it lies above the mean of its companions, so many chains would need a second
    attempt or keep their seed.
    """
    unit = Box(np.zeros(2), np.ones(2))
    region = _BelowCallMeanRegion(
        unit, unit, definition=RegionDefinition(np.array([[0.5, 0.5]]), np.array([True]))
    )
    layout = ComponentLayout((np.array([0, 1]),), 2)

    def along_first_axis(
        box: Box, count: int, rng: np.random.Generator, **options: object
    ) -> FloatArray:
        """Return ``count`` copies of the direction ``(1, 0)``.

        Parameters
        ----------
        box : Box
            Centered direction box; unused.
        count : int
            Number of direction rows.
        rng : numpy.random.Generator
            Generator; unused.
        **options : object
            Sampler options; none are expected.

        Returns
        -------
        FloatArray, shape (count, 2)
            Rows ``(1, 0)``.
        """
        del box, rng, options
        return np.tile([1.0, 0.0], (count, 1))

    for flag in (False, True):
        result = sample_set_hit_and_run(
            (region,),
            layout,
            200,
            np.random.default_rng(3),
            number_candidate_samples=200,
            steps_per_sample=1,
            maximum_direction_attempts=2,
            sampler=along_first_axis,
            selection="random",
            batch_chains=flag,
        )
        assert result.attempted_count == 200
        assert not np.any(np.all(result.samples == [0.5, 0.5], axis=1))
