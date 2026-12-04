# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test rejection and hit-and-run samplers that draw designs inside component regions.

Cover proposal budgets, refill batches, batched chains, and cancellation.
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
    """All three component sampler families return feasible rows of the requested count."""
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
    """Both rejection samplers forward options and count one proposal per membership test."""

    calls: list[tuple[int, int, float]] = []

    def fixed_sampler(
        box: Box,
        number_samples: int,
        rng: np.random.Generator,
        **options: float,
    ) -> FloatArray:
        """Repeat the ``value`` option and record the options and request dimensions."""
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
    # Three designs of two components cost six membership tests in either sampler.
    assert all_result.attempted_count == individual.attempted_count == 6
    assert calls
    np.testing.assert_allclose([value for _, _, value in calls], 0.25, atol=1e-12)


def test_feasible_sampler_families_use_the_supplied_base_sampler() -> None:
    """Both feasible sampler families use the supplied base sampler."""
    region = BoundingBoxRegion(Box(np.zeros(1), np.ones(1)))
    layout = ComponentLayout((np.array([0]),), 1)
    base_calls: list[int] = []

    def base_sampler(
        box: Box,
        count: int,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Repeat the three-quarter point so the forwarded sampler is observable."""

        base_calls.append(count)
        del rng
        # A repeated interior point shows the forwarding without random-draw assumptions.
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
    """Samplers reject proposals outside the box, also for uninitialized regions."""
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
    """A refill requests only the needed rows within the remaining proposal allowance."""
    region = AnalyticalRegion(Box([0], [1]), score_function=lambda x: 0.1 - x[:, 0])
    layout = ComponentLayout((np.array([0]),), 1)

    def sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Return one rejected row among four initial rows, and accepted rows after that."""
        return np.array([[0], [0.5], [0.5], [0.5]]) if count == 4 else np.full((count, 1), 0.5)

    result = sampler_function(
        [region],
        layout,
        4,
        np.random.default_rng(4),
        controls=SamplingControls(maximum_evaluations=5),
        sampler=sampler,
    )
    # Three accepted initial rows need one more proposal to reach four rows within the cap.
    assert result.attempted_count == 5
    np.testing.assert_allclose(result.samples, np.full((4, 1), 0.5), atol=1e-12)


def test_individual_sampler_obeys_global_total_and_optional_component_caps() -> None:
    """Individual components share one operation proposal cap and keep completed work."""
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
    # The first component uses all four proposals, so the second component stops with no rows.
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
    """Proposal budgets stop sampling with a typed error; cancellation raises RuntimeError."""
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
    # Each design costs two tests, so the cap of five admits two designs (four tests).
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
    """Zero requested rows keep the column layout and still validate width and options."""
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
    """Finite padding rows follow the layout order of noncontiguous component indices."""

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
    """An explicit partial partition keeps unassigned columns as not-a-number (NaN)."""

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
    """Hit-and-run forwards direction options, and a repeated seed repeats the walk."""

    option_values: list[float] = []

    def directions(
        box: Box,
        number_samples: int,
        rng: np.random.Generator,
        **options: float,
    ) -> FloatArray:
        """Repeat the ``direction`` option and record it."""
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
    """Hit-and-run returns no padding and rejects a rejection-proposal cap."""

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
    """A zero direction component leaves that coordinate unchanged."""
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
    """The set walk moves only in free coordinates, for ordinary and subnormal directions."""
    region = BoundingBoxRegion(Box([0, 0], [1, 1])).generated([[0.2, 0.4], [0.8, 0.4]])

    def directions(box: Box, number_samples: int, rng: np.random.Generator) -> FloatArray:
        """Return equal direction components of the captured magnitude."""
        del box, rng
        # Both components are nonzero, so the walk must mask the fixed coordinate before it
        # normalizes the direction and intersects the chord with the proposal box.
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
    """The set walk keeps a zero-dimensional candidate at its only point."""
    # A zero-dimensional proposal box has no chord direction, so the seed is the only state.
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
    """Hit-and-run uses the supplied direction, boundary, and selection callbacks."""
    region = BoundingBoxRegion(Box(np.zeros(1), np.ones(1)))
    layout = ComponentLayout((np.array([0]),), 1)
    base_calls: list[int] = []

    def base_sampler(
        box: Box,
        count: int,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Repeat the three-quarter point so the forwarded sampler is observable."""

        base_calls.append(count)
        del rng
        return np.broadcast_to(box.lower + 0.75 * box.lengths, (count, box.dimension)).copy()

    # The one-dimensional containing interval gives an analytic chord.
    selection_calls: list[int] = []
    boundary_calls: list[int] = []

    def boundary(
        candidate: CandidateRegion,
        current: FloatArray,
        direction: FloatArray,
        box: Box,
        steps: int,
    ) -> tuple[float, float]:
        """Return the containing-box chord and record the refinement depth."""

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
        """Select the leading candidate rows and record their pool size."""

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
    """Fractional selection indices raise instead of truncating to integer rows."""
    with pytest.raises(ValueError, match="selection_strategy"):
        sample_set_hit_and_run(
            (BoundingBoxRegion(Box([0], [1])),),
            ComponentLayout(([0],), 1),
            2,
            np.random.default_rng(3),
            number_candidate_samples=4,
            # An integer cast would truncate these indices to the rows [0, 1].
            selection_strategy=lambda seeds, chains, count, rng: np.array([0.9, 1.9]),
        )


def test_hit_and_run_accepts_scoped_line_search_and_distance_options() -> None:
    """Scoped line-search and city-block distance options return feasible rows."""
    region = BoundingBoxRegion(Box(np.zeros(1), np.ones(1)))
    layout = ComponentLayout((np.array([0]),), 1)
    base_calls: list[int] = []

    def base_sampler(
        box: Box,
        count: int,
        rng: np.random.Generator,
    ) -> FloatArray:
        """Repeat the three-quarter point so the forwarded sampler is observable."""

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
    """Hit-and-run rejects a box whose side length overflows float64."""
    # The side length 1e308 - (-1e308) = 2e308 exceeds the float64 maximum of 1.8e308.
    domain = Box([-1e308], [1e308])
    region = BoundingBoxRegion(domain, domain, RegionDefinition([[0.0]], [True], [True]))
    with pytest.raises(ValueError, match="side length"):
        sample_set_hit_and_run((region,), ComponentLayout(([0],), 1), 4, np.random.default_rng(114))


def test_hit_and_run_cancellation_stops_sampling() -> None:
    """Cooperative cancellation stops a seeded hit-and-run chain."""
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
    """Return a sampler that hands out the fixed ``rows`` in order, for any batch size."""
    remaining = list(rows)

    def sampler(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Return the next ``count`` rows; an exhausted stream repeats an outside row."""
        del box, rng
        taken = [remaining.pop(0) if remaining else 0.9 for _ in range(count)]
        return np.asarray(taken, dtype=float)[:, None]

    return sampler


def _lower_half() -> tuple[AnalyticalRegion, ...]:
    """Return one analytical region on ``[0, 1]`` that accepts coordinates at most 0.5."""
    return (
        AnalyticalRegion(
            Box([0.0], [1.0]), lambda points: points[:, 0] - 0.5, consider_sampling_box=False
        ),
    )


def test_refill_batch_holds_the_requested_rows_and_keeps_a_proposal_prefix() -> None:
    """A refill holds ``number_samples`` rows, and rows after the last needed row stay unused."""
    # Batch 1 is (in, out, out). Batch 2 holds three rows, in spite of two missing rows.
    # A refill of only the missing rows would exhaust near the acceptance ln(N)/1000.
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
    """Accepted and padding rows do not depend on the batch size."""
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
    """A refill cap splits joint batches without changing the returned designs."""
    domain = Box(np.zeros(1), np.ones(1))
    regions = (BoundingBoxRegion(domain, domain), BoundingBoxRegion(domain, domain))
    layout = ComponentLayout((np.array([0]), np.array([1])), 2)
    # Each component is fitted to its whole domain, so every proposal is accepted. Twenty
    # designs with a cap of seven need the batches 7, 7, and 6, and each design costs one test
    # per component, 40 in all. The capped batches draw the rows of one uncapped stream.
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
    """``adaptive_batch_size`` sizes later rejection batches by the remaining need."""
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
    # The box region accepts 90 percent. The default refill holds all 1000 rows again, so
    # about 2000 rows are tested; the adaptive refill holds about 100 / 0.9 rows.
    assert individual[0].attempted_count == 2000
    assert individual[1].attempted_count < 1500
    # Each joint component accepts 9 percent, so the joint acceptance is about 0.8 percent.
    # Default batches hold only the designs still needed, so many small batches follow.
    assert joint[1].batches < joint[0].batches / 2
    for result in (*individual, *joint):
        assert np.all(high.contains(result.samples[:, :2]))
    for result in joint:
        assert np.all(low.contains(result.samples[:, :2]) & low.contains(result.samples[:, 2:]))


def test_batch_chains_walks_all_chains_together_with_the_same_counts() -> None:
    """``batch_chains`` returns feasible, reproducible walks with the default counts."""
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
    # Every chord of the box region lies inside it, so every proposal is accepted. Each of the
    # 40 chains makes 3 transitions with one direction each: 120 attempts in both modes.
    for result in counts:
        assert (result.attempted_count, result.batches) == (120, 40)
        assert np.all(box_region.contains(result.samples))

    # The chords of the octagon end inside the box, so its walks also bisect toward the cuts.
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
        """Return a fixed chord; the batched walk must reject this locator."""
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
    """Box region whose labels depend on the other rows of a membership call."""

    def classify(self, samples: ArrayLike) -> RegionClassification:
        """Label rows inside the box and at most the mean first coordinate of the call."""
        points = np.asarray(samples, dtype=float)
        in_box = BoundingBoxRegion.classify(self, points).is_inside
        inside = in_box & (points[:, 0] <= np.mean(points[:, 0]))
        return RegionClassification(inside, np.where(inside, -1.0, 1.0))


def test_batch_chains_keeps_chains_independent_for_a_custom_region() -> None:
    """``batch_chains`` gives a custom region one row per membership call."""
    unit = Box(np.zeros(2), np.ones(2))
    region = _BelowCallMeanRegion(
        unit, unit, definition=RegionDefinition(np.array([[0.5, 0.5]]), np.array([True]))
    )
    layout = ComponentLayout((np.array([0, 1]),), 2)

    def along_first_axis(
        box: Box, count: int, rng: np.random.Generator, **options: object
    ) -> FloatArray:
        """Return ``count`` copies of the direction ``(1, 0)``."""
        del box, rng, options
        return np.tile([1.0, 0.0], (count, 1))

    # A call with one row labels exactly the unit square. Every chain starts at (0.5, 0.5) and
    # walks one transition along (1, 0), so with one row per call every first proposal is
    # accepted. A grouped call labels rows above the mean outside, so chains would retry or
    # keep their seed.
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
