# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test component shape samples and their limits.

Shape samples are boundary designs taken from region evidence. They help later trimming keep the
region outline. A proposal cap limits the complement sampling work of one call.
"""

from __future__ import annotations

import numpy as np
import pytest

from designoptpy.core import DesignEvaluation
from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.sso import (
    CandidateRegion,
    ComponentLayout,
    ComponentSsoOptions,
    LeannessPolicy,
    PlanarRegion,
    RegionDefinition,
    SamplingControls,
    SamplingResult,
    ShapeSamplingControls,
    ShapeType,
    optimize_components,
    sample_component_shapes,
)
from designoptpy.sso.models import ComponentShapeStrategy
from designoptpy.sso.regions import SamplingLimitError


def _regions_with_excluded_shapes() -> tuple[PlanarRegion, PlanarRegion]:
    """Supply inside and excluded boundary evidence in noncontiguous coordinates.

    No call-time inputs.

    No parameters.

    Returns
    -------
    tuple
        Two controlled planar component regions with the boundary evidence and membership
        stated above.
    """
    membership = np.array([False, True, True, False, False])
    shape = np.ones(5, dtype=bool)
    return (
        PlanarRegion(
            Box([0], [1]),
            definition=RegionDefinition(
                np.array([[0.1], [0.25], [0.5], [0.75], [0.9]]), membership, shape
            ),
            sampling_bounds=Box([0.25], [0.75]),
        ),
        PlanarRegion(
            Box([0, 0], [1, 1]),
            definition=RegionDefinition(
                np.array([[0.1, 0.1], [0.2, 0.3], [0.4, 0.5], [0.6, 0.7], [0.9, 0.9]]),
                membership,
                shape,
            ),
            sampling_bounds=Box([0.2, 0.3], [0.6, 0.7]),
        ),
    )


@pytest.mark.parametrize("shape_type, row_count", [(ShapeType.SIMPLE, 3), (ShapeType.ADVANCED, 6)])
def test_default_shapes_preserve_eligible_evidence_within_component_bounds(
    shape_type: ShapeType, row_count: int
) -> None:
    """Omit excluded extrema beyond the box while retaining in-box outside evidence.

    Parameters
    ----------
    shape_type : ShapeType
        Simple or advanced boundary-augmentation policy selected by pytest.
    row_count : int
        Expected number of complete shape designs after boundary augmentation.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents augmentation from using excluded extrema outside the current component box.
    """
    box = Box([0.2, 0.25, 0.3], [0.6, 0.75, 0.7])
    shapes = sample_component_shapes(
        _regions_with_excluded_shapes(),
        ComponentLayout(([1], [0, 2]), 3),
        box,
        shape_type,
        np.random.default_rng(19),
    ).samples
    assert shapes.shape == (row_count, 3)
    assert np.all(np.isfinite(shapes))
    assert np.all(shapes >= box.lower) and np.all(shapes <= box.upper)
    np.testing.assert_allclose(shapes.min(axis=0), [0.2, 0.25, 0.3], atol=1e-12)
    np.testing.assert_allclose(shapes.max(axis=0), [0.6, 0.75, 0.7], atol=1e-12)


@pytest.mark.parametrize("shape_type", [ShapeType.SIMPLE, ShapeType.ADVANCED])
def test_excluded_shapes_outside_the_box_add_no_shape_rows(shape_type: ShapeType) -> None:
    """A region with no eligible boundary evidence returns no augmentation rows.

    Parameters
    ----------
    shape_type : ShapeType
        Simple or advanced boundary-augmentation policy selected by pytest.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents ineligible boundary evidence from creating shape rows.
    """
    region = PlanarRegion(
        Box([0], [1]),
        definition=RegionDefinition([[0.1], [0.9]], [False, False], [True, True]),
        sampling_bounds=Box([0.4], [0.6]),
    )
    shapes = sample_component_shapes(
        (region,),
        ComponentLayout(([0],), 1),
        Box([0.4], [0.6]),
        shape_type,
        np.random.default_rng(1),
    ).samples
    assert shapes.shape == (0, 1)


def test_custom_advanced_complements_outside_current_box_are_rejected() -> None:
    """Complement coordinates must satisfy the current box before boundary assembly.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents custom complements outside the current box from entering assembled designs.
    """
    with pytest.raises(ValueError, match="shape complements"):
        sample_component_shapes(
            _regions_with_excluded_shapes(),
            ComponentLayout(([1], [0, 2]), 3),
            Box([0.2, 0.25, 0.3], [0.6, 0.75, 0.7]),
            ShapeType.ADVANCED,
            np.random.default_rng(1),
            controls=ShapeSamplingControls(
                candidate_sampler=lambda regions, layout, count, rng, *, controls: SamplingResult(
                    np.tile([0.1, 0.5, 0.5], (count, 1)), np.empty((0, 3)), count, 1
                ),
            ),
        )


def test_simple_shapes_keep_inside_and_outside_groups_separate() -> None:
    """Simple shapes keep distinct membership groups.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents simple shapes from mixing inside and outside membership groups.
    """
    regions = (
        PlanarRegion(
            Box([0], [1]),
            definition=RegionDefinition(
                np.array([[0.1], [0.5], [0.8], [0.9]]),
                np.array([True, True, False, False]),
                np.ones(4, bool),
            ),
        ),
        PlanarRegion(
            Box([0], [1]),
            definition=RegionDefinition(
                np.array([[0.1], [0.3], [0.5], [0.9]]),
                np.array([True, True, False, False]),
                np.ones(4, bool),
            ),
        ),
    )
    shapes = sample_component_shapes(
        regions,
        ComponentLayout(([0], [1]), 2),
        Box([0, 0], [1, 1]),
        ShapeType.SIMPLE,
        np.random.default_rng(1),
    ).samples
    assert shapes.shape == (4, 2)
    np.testing.assert_allclose(shapes.min(axis=0), [0.1, 0.1], atol=1e-12)
    np.testing.assert_allclose(shapes.max(axis=0), [0.9, 0.9], atol=1e-12)
    # The declared inside group lies below these literal separating thresholds.
    np.testing.assert_array_equal(shapes[:, 0] <= 0.5, shapes[:, 1] <= 0.3)
    assert np.count_nonzero(shapes[:, 0] <= 0.5) == 2


def test_advanced_shape_complements_use_the_configured_candidate_sampler() -> None:
    """Each component's boundary is combined with the configured feasible complement.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents advanced shapes from ignoring the configured complement sampler.
    """
    domain = Box([0], [1])
    regions = (
        PlanarRegion(domain, shape_definition="extremes-and-anchors").generated([[0.2], [0.8]]),
        PlanarRegion(domain, shape_definition="extremes-and-anchors").generated([[0.3], [0.7]]),
    )

    def sampler(
        regions: tuple[CandidateRegion, ...],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Provide literal feasible complements independent of implementation scheduling.

        Parameters
        ----------
        regions : tuple
            Candidate-region sequence in the order specified by the component layout. Unused by
            this callback.
        layout : ComponentLayout
            Component-to-coordinate mapping; its dimension equals the complete design width.
            Unused by this callback.
        count : int
            Nonnegative requested row count or positive grid resolution.
        rng : numpy.random.Generator
            Local NumPy random number generator supplied by the workflow. Unused by this
            callback.
        controls : SamplingControls
            Candidate-sampling limits and padding policy forwarded to each complement sampling
            call. Unused by this callback.

        Returns
        -------
        SamplingResult
            Complete design rows, empty padding rows, and the stated attempted-proposal and
            batch counts.
        """
        return SamplingResult(np.tile([0.5, 0.6], (count, 1)), np.empty((0, 2)), count, 1)

    shapes = sample_component_shapes(
        regions,
        ComponentLayout(([0], [1]), 2),
        Box([0.2, 0.3], [0.8, 0.7]),
        ShapeType.ADVANCED,
        np.random.default_rng(0),
        controls=ShapeSamplingControls(candidate_sampler=sampler),
    ).samples
    assert Box([0.2, 0.3], [0.8, 0.7]).classify(shapes)[0].all()
    np.testing.assert_allclose(shapes.min(axis=0), [0.2, 0.3], atol=1e-12)
    np.testing.assert_allclose(shapes.max(axis=0), [0.8, 0.7], atol=1e-12)
    # One coordinate defines a boundary; the other uses its configured complement.
    assert np.all(np.isclose(shapes[:, 0], 0.5) ^ np.isclose(shapes[:, 1], 0.6))


@pytest.mark.parametrize("cap, completes", [(3, False), (4, True)])
def test_advanced_complement_cap_applies_to_a_custom_candidate_sampler(
    cap: int, completes: bool
) -> None:
    """Each complement call needs rows * components proposals, whatever sampler is configured.

    Parameters
    ----------
    cap : int
        Explicit maximum local proposal count for one complement-sampling call.
    completes : bool
        Whether the proposal cap is large enough for the requested shape assembly.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents custom complement samplers from bypassing proposal caps and controls.
    """
    domain = Box([0], [1])
    regions = (
        PlanarRegion(domain, shape_definition="extremes-and-anchors").generated([[0.2], [0.8]]),
        PlanarRegion(domain, shape_definition="extremes-and-anchors").generated([[0.3], [0.7]]),
    )
    received: list[SamplingControls] = []

    def sampler(
        regions: tuple[CandidateRegion, ...],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return literal feasible complements and keep the received controls.

        Parameters
        ----------
        regions : tuple
            Candidate-region sequence in the order specified by the component layout. Unused by
            this callback.
        layout : ComponentLayout
            Component-to-coordinate mapping; its dimension equals the complete design width.
            Unused by this callback.
        count : int
            Nonnegative requested row count or positive grid resolution.
        rng : numpy.random.Generator
            Local NumPy random number generator supplied by the workflow. Unused by this
            callback.
        controls : SamplingControls
            Candidate-sampling limits and padding policy forwarded to each complement sampling
            call.

        Returns
        -------
        SamplingResult
            Complete design rows, empty padding rows, and the stated attempted-proposal and
            batch counts.
        """
        received.append(controls)
        return SamplingResult(np.tile([0.5, 0.6], (count, 1)), np.empty((0, 2)), count, 1)

    candidate_controls = SamplingControls(maximum_evaluations=cap, maximum_padding=0)
    controls = ShapeSamplingControls(
        candidate_sampler=sampler, candidate_controls=candidate_controls
    )
    arguments = (
        regions,
        ComponentLayout(([0], [1]), 2),
        Box([0.2, 0.3], [0.8, 0.7]),
        ShapeType.ADVANCED,
        np.random.default_rng(0),
    )
    if not completes:
        # Two boundary rows in each of two components need at least four proposals.
        with pytest.raises(SamplingLimitError, match="maximum_evaluations"):
            sample_component_shapes(*arguments, controls=controls)
        return
    shapes = sample_component_shapes(*arguments, controls=controls)
    assert shapes.samples.shape == (4, 2)
    assert received and all(item == candidate_controls for item in received)
    # The custom sampler reports two proposals and one batch for each component call.
    assert (shapes.attempted_count, shapes.batches) == (4, 2)


def shape_regions(*, second_has_definition: bool = True) -> tuple[PlanarRegion, PlanarRegion]:
    """Make two unit components with manually specified boundary rows.

    Parameters
    ----------
    second_has_definition : bool, optional, default=True
        Whether the second component has retained boundary evidence.

    Returns
    -------
    tuple
        Two controlled planar component regions with the boundary evidence and membership
        stated above.
    """
    definition = RegionDefinition([[0.0], [1.0]], [True, True], [True, True])
    return (
        PlanarRegion(Box([0], [1]), definition=definition, shape_definition="extremes-and-anchors"),
        PlanarRegion(
            Box([0], [1]),
            definition=definition if second_has_definition else None,
            shape_definition="extremes-and-anchors",
        ),
    )


def test_simple_shape_completion_counts_local_rows() -> None:
    """Two missing component coordinates require two local completion proposals.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents simple completion from losing its local-row proposal count.
    """
    domain = Box([0, 0], [1, 1])
    layout = ComponentLayout(([0], [1]), 2)
    result = sample_component_shapes(
        shape_regions(second_has_definition=False),
        layout,
        domain,
        ShapeType.SIMPLE,
        np.random.default_rng(9),
    )
    rows = result.samples
    assert rows.shape == (2, 2)
    assert result.padding_samples.shape == (0, 2)
    assert np.all(domain.classify(rows)[0])
    assert np.min(rows[:, 0]) == pytest.approx(0.0)
    assert np.max(rows[:, 0]) == pytest.approx(1.0)
    assert result.attempted_count == 2


def test_advanced_shapes_report_complement_sampler_work() -> None:
    """Two boundaries per component require eight local complement proposals.

    No call-time inputs.

    No parameters.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents advanced complement work from disappearing from sampler diagnostics.
    """
    domain = Box([0, 0], [1, 1])
    layout = ComponentLayout(([0], [1]), 2)
    result = sample_component_shapes(
        shape_regions(),
        layout,
        domain,
        ShapeType.ADVANCED,
        np.random.default_rng(9),
    )
    assert result.samples.shape == (4, 2)
    assert result.padding_samples.shape == (0, 2)
    assert np.all(domain.classify(result.samples)[0])
    assert result.attempted_count == 8


def test_advanced_pool_gives_distinct_contexts_and_skips_unused_components() -> None:
    """Preserve independent shape contexts without sampling an unused own component.

    No call-time inputs or outputs. The regression protects the independent completion
    law and allows a boundary-only component whose interior cannot be rejection sampled.
    """
    first, second = shape_regions()
    layout = ComponentLayout(([0], [1]), 2)
    result = sample_component_shapes(
        (first, second),
        layout,
        Box([0, 0], [1, 1]),
        ShapeType.ADVANCED,
        np.random.default_rng(18),
    )
    assert result.samples.shape == (4, 2)
    assert result.samples[0, 1] != result.samples[1, 1]
    assert result.samples[2, 0] != result.samples[3, 0]
    assert result.batches == 2

    # Only the first component has boundary rows. Its own coordinates are replaced by
    # those rows, so its empty sampling region must never be sampled for their contexts.
    boundary_only = PlanarRegion(
        Box([0], [1]),
        definition=RegionDefinition([[0], [1]], [False, False], [True, True]),
        sampling_bounds=Box([0.5], [0.5]),
    )
    result = sample_component_shapes(
        (boundary_only, PlanarRegion(Box([0], [1]))),
        layout,
        Box([0, 0], [1, 1]),
        ShapeType.ADVANCED,
        np.random.default_rng(18),
    )
    assert result.samples.shape == (2, 2)
    np.testing.assert_array_equal(result.samples[:, 0], [0, 1])
    assert result.attempted_count == 2
    assert result.batches == 1


def test_single_component_advanced_shapes_need_no_context_sampling() -> None:
    """Return boundary rows directly when there are no complement coordinates.

    No call-time inputs or outputs. The regression prevents a sampling limit from
    rejecting valid boundary assembly when no random context is needed.
    """
    first, _ = shape_regions()
    result = sample_component_shapes(
        (first,),
        ComponentLayout(([0],), 1),
        Box([0], [1]),
        ShapeType.ADVANCED,
        np.random.default_rng(18),
    )
    np.testing.assert_array_equal(result.samples, [[0], [1]])
    assert result.attempted_count == 0
    assert result.batches == 0


@pytest.mark.parametrize("phase", ["exploration", "consolidation"])
def test_advanced_shapes_count_primary_and_complement_proposals_in_each_phase(phase: str) -> None:
    """Count primary and complement proposals in the record of their iteration.

    Parameters
    ----------
    phase : str
        Exploration or consolidation phase in which proposal counts are recorded.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents iteration records from omitting primary or shape-complement proposals.

    One rejected primary row keeps purity below the strict default target, so consolidation
    also constructs shape evidence without an adaptive rollback. Two primary rows in two
    components and eight complement proposals give twelve proposals.
    """
    generated = []

    def sampler(
        regions: tuple[CandidateRegion, ...],
        layout: ComponentLayout,
        count: int,
        rng: np.random.Generator,
        *,
        controls: SamplingControls,
    ) -> SamplingResult:
        """Return controlled feasible designs with truthful local proposal units.

        Parameters
        ----------
        regions : tuple
            Candidate-region sequence in the order specified by the component layout. Unused by
            this callback.
        layout : ComponentLayout
            Component-to-coordinate mapping; its dimension equals the complete design width.
        count : int
            Nonnegative requested row count or positive grid resolution.
        rng : numpy.random.Generator
            Local NumPy random number generator supplied by the workflow. Unused by this
            callback.
        controls : SamplingControls
            Candidate-sampling limits and padding policy forwarded to each complement sampling
            call. Unused by this callback.

        Returns
        -------
        SamplingResult
            Complete design rows, empty padding rows, and the stated attempted-proposal and
            batch counts.
        """
        del regions, rng, controls
        generated.append(count * len(layout.indices))
        return SamplingResult(
            np.full((count, layout.dimension), 0.5),
            np.empty((0, layout.dimension)),
            count * len(layout.indices),
            1,
        )

    domain = Box([0, 0], [1, 1])
    layout = ComponentLayout(([0], [1]), 2)

    def mixed(samples: FloatArray) -> DesignEvaluation:
        """Reject one primary row so consolidation must construct shape evidence.

        Parameters
        ----------
        samples : numpy.ndarray
            Finite real design matrix with one design per row.

        Returns
        -------
        DesignEvaluation
            One performance column equal to -1 except for +1 in the last row, and no physical
            requirements. This fixture expects a nonempty input batch.

        Notes
        -----
        Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
        physical matrix means no physical requirements. Positive infinity marks model rejection.
        """
        deficits = -np.ones((len(samples), 1))
        deficits[-1, 0] = 1.0
        return DesignEvaluation(deficits, np.empty((len(samples), 0)))

    options = dict(
        maximum_exploration_iterations=int(phase == "exploration"),
        maximum_consolidation_iterations=int(phase == "consolidation"),
        number_samples=2,
        candidate_sampler=sampler,
        use_padding=False,
        shape_type=ShapeType.ADVANCED,
        adaptive_growth=False,
        apply_leanness=LeannessPolicy.NEVER,
    )
    result = optimize_components(
        mixed,
        shape_regions(),
        domain,
        layout,
        options=ComponentSsoOptions(**options),
        rng=np.random.default_rng(2),
    )
    assert sum(generated) == 12
    assert result.iterations[0].sampler_proposals == 12
    assert result.iterations[0].number_shape_samples_used == 4


def _strictly_good(points: np.ndarray) -> DesignEvaluation:
    """Label every evaluated controlled design acceptable and useful.

    Parameters
    ----------
    points : numpy.ndarray
        Finite real design coordinates, with one design per row.

    Returns
    -------
    DesignEvaluation
        One performance column equal to -1 and an empty physical matrix, with one row per
        design.

    Notes
    -----
    Nonpositive deficits satisfy requirements; positive deficits violate them. An empty
    physical matrix means no physical requirements. Positive infinity marks model rejection.
    """
    return DesignEvaluation(-np.ones((len(points), 1)), np.empty((len(points), 0)))


def _fixed_shape_sampler(rows: list[list[float]]) -> ComponentShapeStrategy:
    """Return a custom shape sampler that reports fixed rows and no sampling work.

    Parameters
    ----------
    rows : list
        Captured real shape-design rows, including deliberately outside-box coordinates.

    Returns
    -------
    ComponentShapeStrategy
        Shape-sampling callback that returns the captured fixed rows with zero proposal
        work.
    """

    def sampler(
        regions: tuple[CandidateRegion, ...],
        layout: ComponentLayout,
        current_box: Box,
        shape_type: ShapeType,
        rng: np.random.Generator,
        *,
        controls: ShapeSamplingControls,
    ) -> SamplingResult:
        """Return the captured shape rows unchanged and report zero proposal work.

        Parameters
        ----------
        regions : tuple
            Candidate-region sequence in the order specified by the component layout. Unused by
            this callback.
        layout : ComponentLayout
            Component-to-coordinate mapping; its dimension equals the complete design width.
            Unused by this callback.
        current_box : Box
            Finite current full-design box restricting eligible shape coordinates. Unused by
            this callback.
        shape_type : ShapeType
            Simple or advanced boundary-augmentation policy selected by pytest. Unused by this
            callback.
        rng : numpy.random.Generator
            Local NumPy random number generator supplied by the workflow. Unused by this
            callback.
        controls : ShapeSamplingControls
            Shape proposal limits and configured candidate-complement sampler. Unused by this
            callback.

        Returns
        -------
        SamplingResult
            Complete design rows, empty padding rows, and the stated attempted-proposal and
            batch counts.
        """
        points = np.asarray(rows, dtype=float)
        return SamplingResult(points, np.empty((0, points.shape[1])), 0, 0)

    return sampler


@pytest.mark.parametrize("outside", [0.3, np.nextafter(0.4, -np.inf)])
def test_custom_shape_sampler_rows_outside_current_box_are_rejected(outside: float) -> None:
    """Custom augmentation cannot exceed the current box, even by one representable step.

    Parameters
    ----------
    outside : float
        Finite coordinate beyond the current box, including an adjacent representable value.

    Returns
    -------
    None
        No return value. Assertions report a failure through pytest.

    Notes
    -----
    Regression: Prevents custom shape rows from escaping even exact current-box boundaries.
    """
    with pytest.raises(ValueError, match="shape_sampler"):
        optimize_components(
            _strictly_good,
            [0.5],
            Box([0], [1]),
            ComponentLayout(([0],), 1),
            options=ComponentSsoOptions(
                maximum_exploration_iterations=1,
                maximum_consolidation_iterations=0,
                number_samples=1,
                growth_rate=0.1,
                adaptive_growth=False,
                shape_sampler=_fixed_shape_sampler([[outside]]),
            ),
            rng=np.random.default_rng(2),
        )
