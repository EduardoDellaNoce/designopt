"""Test Box X-Ray sessions: projection evaluation, result freshness, and exports.

A session evaluates projections for the current domain and retains the results with a record of
the inputs that produced them. A result is stale when those inputs change. Stale results cannot
be committed or exported.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose

from designopt.core import CallableMapping, DesignEvaluation, MappingResult, RequirementSpace
from designopt.core.geometry import Box
from designopt.sso import (
    BoxSsoOptions,
    FastForwardEvaluator,
    LeannessPolicy,
    MappingEvaluator,
    ModelWorkPolicy,
    MultiFidelityEvaluator,
    SsoTerminationReason,
)
from designopt.sso.plotting import evaluate_selective_projection
from designopt.sso.xray import (
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRayEvaluationCancelledError,
    XRayResourceLimits,
    XRaySession,
    XRayWorkPlan,
)


class CircleEvaluator:
    """Evaluate squared distance against the squared-radius requirement 0.5.

    The disk has radius sqrt(0.5). Nonpositive deficits satisfy its performance requirement.
    An empty physical-deficit matrix means that no physical requirements were supplied.
    """

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Subtract the squared-radius limit from each sample's squared distance."""
        deficit = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(deficit, np.empty((samples.shape[0], 0)))


class _Deficits:
    """Return good performance together with a physical violation."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Create aligned constant deficit columns."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.ones((len(samples), 1)))


def _unit_variables(count: int = 2) -> tuple[DesignVariable, ...]:
    """Construct independent unit-interval variables with a smaller initial box."""
    return tuple(DesignVariable(f"x{i}", 0.0, 1.0, 0.25, 0.75) for i in range(count))


def _variables() -> tuple[DesignVariable, ...]:
    """Return two bounded design variables with distinct display metadata."""
    return (
        DesignVariable("x", 0, 10, 2, 8, description="first", unit="m"),
        DesignVariable("y", -1, 1, -0.5, 0.5, display_name="Y"),
    )


def _xray_session() -> XRaySession:
    domain = XRayDomain(
        CircleEvaluator(),
        (
            DesignVariable("x", -1, 1, -0.2, 0.2),
            DesignVariable("y", -1, 1, -0.2, 0.2),
        ),
        (QuantityOfInterest("radius", upper=0.5),),
        desired_pairs=((0, 1),),
    )
    return XRaySession(domain)


def _samples(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
    """Return two literal unit-box rows so the first coordinate controls each response type."""
    return np.array([[0.25, 0.25], [0.75, 0.75]])


def _two_row_domain(evaluator: object, **options: object) -> XRayDomain:
    """Build a two-row, two-variable model with one declared quantity."""
    return XRayDomain(
        evaluator,
        (DesignVariable("x", 0, 1, 0, 1), DesignVariable("y", 0, 1, 0, 1)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
        **options,
    )


class _ChangingRawType:
    """Return raw integer data below x=0.5 and a different element type above that boundary."""

    def __init__(self, later_dtype: str) -> None:
        """Store the element type for the second controlled sample row."""
        self.later_dtype = later_dtype

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Preserve one raw channel while changing its type between one-row batches."""
        dtype = "int64" if samples[0, 0] < 0.5 else self.later_dtype
        return DesignEvaluation(
            np.full((len(samples), 1), -1.0),
            np.empty((len(samples), 0)),
            {"performance_measure": np.full((len(samples), 1), 2**53 + 1, dtype=dtype)},
        )


class _TypeDependentModel:
    """Declare a numeric input whose concrete type changes the scientific response."""

    def __init__(self) -> None:
        """Start with a Boolean mode that emits deficit -1."""
        self.mode: bool | int = True

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Declare the mode value and type as complete model inputs."""
        return {"mode": self.mode}, True

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Emit deficit -1 for a Boolean mode and +1 for an integer mode."""
        value = -1.0 if type(self.mode) is bool else 1.0
        return DesignEvaluation(np.full((len(samples), 1), value), np.empty((len(samples), 0)))


class _Evaluator:
    """Declare one offset while keeping counted work and cache as runtime state."""

    def __init__(self, offset: float = -1) -> None:
        """Store a response offset and initialize runtime evidence."""
        self.offset = offset
        self.count = 0
        self.cache: np.ndarray | None = None

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Declare the only result-affecting input."""
        return {"offset": self.offset}, type(self) is _Evaluator

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return a literal offset deficit and update runtime evidence."""
        self.count += len(samples)
        self.cache = samples.copy()
        return DesignEvaluation(
            np.full((len(samples), 1), self.offset), np.empty((len(samples), 0))
        )


class _ClonedEvaluator(_Evaluator):
    """Provide independently configured offset copies."""

    def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
        """Declare the offset for this exact cloneable model."""
        return {"offset": self.offset}, type(self) is _ClonedEvaluator

    def clone_configuration(self) -> _ClonedEvaluator:
        """Return an independent offset model with fresh runtime evidence."""
        return _ClonedEvaluator(self.offset)


class _OverrideEvaluator(MappingEvaluator):
    """Override mapped evaluation without providing a subclass clone."""

    def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
        """Return literal deficit -7 instead of the inherited mapping response."""
        return DesignEvaluation(np.full((len(samples), 1), -7.0), np.empty((len(samples), 0)))


def _offset_domain(evaluator: object) -> XRayDomain:
    """Declare a two-variable unit box and two-row projection workload."""
    return XRayDomain(
        evaluator,
        (DesignVariable("x", 0, 1, 0, 1), DesignVariable("y", 0, 1, 0, 1)),
        (QuantityOfInterest("q", upper=1),),
        number_samples_per_plot=2,
    )


def _constant_measure_domain(**options: object) -> XRayDomain:
    """Build a controlled small raw-measure domain."""
    return XRayDomain(
        lambda samples: np.full((len(samples), 1), 0.25),
        (DesignVariable("x", 0, 1, 0.2, 0.8), DesignVariable("y", 0, 1, 0.2, 0.8)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
        **options,
    )


def _shifted_domain(offset: float = 0) -> XRayDomain:
    """Build a two-variable raw-measure model in a shifted unit box."""
    return XRayDomain(
        lambda samples: samples[:, :1],
        (
            DesignVariable(f"x{offset}", offset, offset + 1, offset, offset + 1),
            DesignVariable(f"y{offset}", offset, offset + 1, offset, offset + 1),
        ),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
    )


class _MeanPredictor:
    """Predict the coordinate mean; satisfying training rows span the box [0.2, 0.6]^2."""

    design_samples = np.array([[0.2, 0.2], [0.6, 0.6], [0.2, 0.6], [0.6, 0.2]])
    measures = np.array([[0.2], [0.6], [0.4], [0.4]])

    def predict(self, samples: np.ndarray) -> np.ndarray:
        """Return one finite mean prediction per design row."""
        return np.mean(samples, axis=1, keepdims=True)


def test_session_honors_sampling_method_options_and_resets_runtime() -> None:
    """Sample the selected pair from design-space bounds and reset model-dependent runtime state.

    Bounds [0, 10] and [-1, 1] give coordinates 2.5 and -0.5 at fraction 0.25.
    These samples use the full design space rather than the narrower solution box.
    """
    calls: list[tuple[int, float]] = []

    def midpoint_sampler(
        box: object,
        count: int,
        _rng: np.random.Generator,
        *,
        fraction: float,
    ) -> np.ndarray:
        bounds = box
        calls.append((count, fraction))
        return np.repeat(
            (bounds.lower + fraction * bounds.lengths).reshape(1, -1),
            count,
            axis=0,
        )

    domain = XRayDomain(
        CircleEvaluator(),
        _variables(),
        sampling_method=midpoint_sampler,
        sampling_options={"fraction": 0.25},
        number_samples_per_plot=12,
    )
    session = XRaySession(domain, save_directory=Path("preferred"))
    projections = session.evaluate_projections(rng=np.random.default_rng(1))
    assert projections[0].samples.shape == (12, 2)
    assert sum(count for count, _ in calls) == 12
    np.testing.assert_allclose([fraction for _, fraction in calls], 0.25, atol=1e-12)
    assert_allclose(projections[0].samples, np.tile([2.5, -0.5], (12, 1)))
    session.selected_values = np.ones(2)
    session.reset_for_new_domain()
    assert session.save_directory == Path("preferred")
    assert session.projections == ()
    assert session.selected_values is None


def test_default_sampler_keeps_the_other_coordinates_inside_the_solution_box() -> None:
    """Each pair spans the design space, and the third coordinate stays inside the box.

    Every design interval is [0, 1] and every solution interval is [0.25, 0.75]. Among 200
    uniform rows per pair, some pair coordinates fall outside the solution box, so the pair
    spans the design space. The remaining coordinate never leaves the solution box. This is
    the defining sampling rule of a Box X-Ray projection.
    """
    domain = XRayDomain(CircleEvaluator(), _unit_variables(3), number_samples_per_plot=200)
    projections = XRaySession(domain).evaluate_projections(rng=np.random.default_rng(6))
    assert {item.dimensions for item in projections} == {(0, 1), (0, 2), (1, 2)}
    for projection in projections:
        pair = list(projection.dimensions)
        (other,) = {0, 1, 2} - set(pair)
        assert np.all(
            (projection.samples[:, other] >= 0.25) & (projection.samples[:, other] <= 0.75)
        )
        assert np.all((projection.samples[:, pair] >= 0.0) & (projection.samples[:, pair] <= 1.0))
        assert np.any((projection.samples[:, pair] < 0.25) | (projection.samples[:, pair] > 0.75))


def test_random_marker_criterion_assigns_every_violated_requirement() -> None:
    """With two equal violations, the random criterion selects both requirement indices.

    Both raw measures equal 2 and exceed their upper limit 1 by the same amount, so the worst
    criterion would select the first quantity in every row. The seeded random criterion
    selects each quantity for some of the 40 rows. The result records the criterion it used.
    """
    domain = XRayDomain(
        lambda samples: np.full((len(samples), 2), 2.0),
        _unit_variables(),
        (QuantityOfInterest("a", upper=1), QuantityOfInterest("b", upper=1)),
        number_samples_per_plot=40,
        marker_colors_criterion="random",
    )
    session = XRaySession(domain)
    (projection,) = session.evaluate_projections(rng=np.random.default_rng(3))
    assert set(projection.requirement_violated.tolist()) == {1, 2}
    assert session.projection_result is not None
    assert session.projection_result.evaluation_options["marker_colors_criterion"] == "random"


@pytest.mark.parametrize("imaginary", [0, 10])
@pytest.mark.parametrize("object_array", [False, True])
def test_complex_sampler_is_rejected_before_real_conversion(
    imaginary: int, object_array: bool
) -> None:
    """Complex samples cannot become accepted real designs, including zero imaginary parts."""

    def sampler(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        """Return a controlled complex numeric or object array within the apparent real bounds."""
        return np.full(
            (count, box.dimension), 0.5 + imaginary * 1j, dtype=object if object_array else complex
        )

    session = XRaySession(_two_row_domain(lambda samples: samples[:, :1], sampling_method=sampler))
    with pytest.raises(ValueError, match="sampling_method"):
        session.evaluate_projections()
    assert session.projection_result is None


def test_xray_projection_evaluation_is_cancellable_and_transactional() -> None:
    """Cancellation between pairs preserves prior results and reports progress."""

    domain = XRayDomain(
        CircleEvaluator(),
        (
            DesignVariable("x", -1, 1, -0.2, 0.2),
            DesignVariable("y", -1, 1, -0.2, 0.2),
            DesignVariable("z", -1, 1, -0.2, 0.2),
        ),
        desired_pairs=((0, 1), (0, 2), (1, 2)),
    )
    session = XRaySession(domain)
    session.evaluate_projections(
        number_samples=2,
        rng=np.random.default_rng(7),
    )
    prior_result = session.projection_result
    cancelled = False
    progress: list[tuple[int, int]] = []

    def record_progress(completed: int, total: int) -> None:
        nonlocal cancelled
        progress.append((completed, total))
        cancelled = True

    with pytest.raises(XRayEvaluationCancelledError):
        session.evaluate_projections(
            number_samples=3,
            cancel_requested=lambda: cancelled,
            progress_callback=record_progress,
            rng=np.random.default_rng(8),
        )
    assert progress == [(1, 3)]
    assert session.projection_result is prior_result


def test_qoi_activation_masks_normalized_object_evaluators() -> None:
    """Disabling a declared deficit quantity of interest (QOI) changes actual performance labels."""

    class Violating:
        """Supply already normalized positive performance deficits."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return one violated performance column."""
            return DesignEvaluation(np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    domain = XRayDomain(
        Violating(), _unit_variables(), (QuantityOfInterest("q"),), number_samples_per_plot=2
    )
    session = XRaySession(domain)
    assert not np.any(session.evaluate_projections()[0].is_good)
    domain.set_quantities_of_interest([replace(domain.quantities_of_interest[0], active=False)])
    assert np.all(session.evaluate_projections()[0].is_good)


def test_masked_xray_optimization_counts_each_model_row_once() -> None:
    """The quantity-mask adapter adds no model rows, so a cap equal to the batch admits it."""

    class CountingModel:
        """Return one satisfied performance deficit per row and count the evaluated rows."""

        def __init__(self) -> None:
            self.rows = 0

        def configuration_snapshot(self) -> tuple[Mapping[str, int], bool]:
            """Exclude the row counter from the scientific inputs."""
            return {}, True

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Count the rows and return satisfied deficits without physical requirements."""
            self.rows += len(samples)
            return DesignEvaluation(-np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    model = CountingModel()
    domain = XRayDomain(
        model, (DesignVariable("x", 0, 1, 0.2, 0.8),), (QuantityOfInterest("q", upper=0),)
    )
    result = XRaySession(domain).optimize(
        options=BoxSsoOptions(
            maximum_exploration_iterations=1,
            maximum_consolidation_iterations=0,
            number_samples=4,
            apply_leanness=LeannessPolicy.NEVER,
            model_work=ModelWorkPolicy(4),
        ),
        rng=7,
    )
    assert model.rows == 4
    assert result.model_work.total_rows == 4
    assert result.termination_reason is SsoTerminationReason.ITERATION_LIMIT
    assert len(result.iterations) == 1


def test_session_projection_exports_model_rejection_separately(tmp_path: Path) -> None:
    """An inactive ordinary requirement cannot erase rejected-row evidence in session results."""

    class MixedEvaluator:
        """Return a finite deficit first and an explicitly rejected second row."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Produce a controlled mixed batch whose rows remain associated with their samples."""
            return DesignEvaluation(np.array([[0.2], [np.inf]]), np.empty((len(samples), 0)))

    domain = _offset_domain(MixedEvaluator())
    domain.set_quantities_of_interest([replace(domain.quantities_of_interest[0], active=False)])
    session = XRaySession(domain)
    session.evaluate_projections(rng=np.random.default_rng(8))
    projection = session.projections[0]
    np.testing.assert_array_equal(projection.model_rejected, [False, True])
    np.testing.assert_array_equal(projection.requirement_violated, [0, 0])
    np.testing.assert_array_equal(projection.is_good, [True, False])
    with np.load(session.export_npz(tmp_path / "rejected.npz"), allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["projection_0_model_rejected"], [False, True])


def test_xray_projection_rejects_out_of_range_multifidelity_predictions() -> None:
    """An out-of-range high-fidelity surrogate row is model rejected, not a QOI violation."""
    high = FastForwardEvaluator(
        performance_model=_MeanPredictor(),
        performance_upper=0.5,
        treat_designs_outside_prediction_range_as_bad=True,
    )

    def low(samples: np.ndarray) -> DesignEvaluation:
        """Return the exact mean deficit."""
        return DesignEvaluation(
            np.mean(samples, axis=1, keepdims=True) - 0.5, np.empty((len(samples), 0))
        )

    def rows(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        """Return inside-good, outside-range, and inside-violating designs."""
        del box, rng
        return np.array([[0.3, 0.3], [0.9, 0.9], [0.5, 0.55]])

    evaluator = MultiFidelityEvaluator(
        low, high, lambda samples, evaluation: np.ones(len(samples), dtype=bool)
    )
    domain = XRayDomain(
        evaluator,
        (DesignVariable("x", 0, 1, 0.25, 0.75), DesignVariable("y", 0, 1, 0.25, 0.75)),
        (QuantityOfInterest("q", upper=1),),
        number_samples_per_plot=3,
        sampling_method=rows,
    )
    (projection,) = (
        XRaySession(domain).compute_projections(rng=np.random.default_rng(0)).projections
    )
    np.testing.assert_array_equal(projection.model_rejected, [False, True, False])
    np.testing.assert_array_equal(projection.requirement_violated, [0, 0, 1])


@pytest.mark.parametrize("later_dtype", ["float64", "uint64"])
def test_session_rejects_same_byte_width_but_different_raw_types(later_dtype: str) -> None:
    """Equal byte sizes do not make signed integers, unsigned integers, and floats compatible."""
    session = XRaySession(
        _two_row_domain(
            _ChangingRawType(later_dtype),
            sampling_method=_samples,
        )
    )
    with pytest.raises(ValueError, match="schema"):
        session.evaluate_projections(maximum_evaluation_batch_size=1)
    assert not session.projections


def test_general_projection_uses_the_same_exact_raw_type_contract() -> None:
    """General projections reject type changes before concatenation can lose integer precision."""
    with pytest.raises(ValueError, match="schema"):
        evaluate_selective_projection(
            _ChangingRawType("float64"),
            Box([0, 0], [1, 1]),
            Box([0, 0], [1, 1]),
            number_samples=2,
            maximum_evaluation_batch_size=1,
            sampling_method=_samples,
        )


def test_session_rejects_raw_type_changes_between_projection_pairs() -> None:
    """Single-batch pairs must share the exact type schema as well as each pair's own batches."""

    def quarter_point(box: Box, count: int, rng: np.random.Generator) -> np.ndarray:
        """Choose a quarter-point inside each requested box with no random draws."""
        return np.tile(box.lower + 0.25 * box.lengths, (count, 1))

    domain = XRayDomain(
        _ChangingRawType("float64"),
        (
            DesignVariable("x", 0, 1, 0.6, 0.8),
            DesignVariable("y", 0, 1, 0, 1),
            DesignVariable("z", 0, 1, 0, 1),
        ),
        (QuantityOfInterest("q", upper=0.5),),
        desired_pairs=((0, 1), (1, 2)),
        number_samples_per_plot=2,
        sampling_method=quarter_point,
    )
    session = XRaySession(domain)
    with pytest.raises(ValueError, match="schema"):
        session.evaluate_projections(maximum_evaluation_batch_size=2)
    assert session.projection_result is None


def test_consistent_large_integer_raw_values_survive_batching_and_export(tmp_path: Path) -> None:
    """Homogeneous int64 evidence retains a value that float64 cannot represent exactly."""

    class IntegerRaw:
        """Provide normalized deficits with an independently typed raw metadata channel."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return a chosen integer and a literal acceptable normalized deficit."""
            return DesignEvaluation(
                np.full((len(samples), 1), -1.0),
                np.empty((len(samples), 0)),
                {"performance_measure": np.full((len(samples), 1), 2**53 + 1, dtype=np.int64)},
            )

    session = XRaySession(_two_row_domain(IntegerRaw()))
    session.evaluate_projections(rng=np.random.default_rng(2), maximum_evaluation_batch_size=1)
    np.testing.assert_array_equal(
        session.projections[0].evaluator_output["performance_measure"],
        [[2**53 + 1], [2**53 + 1]],
    )
    with np.load(session.export_npz(tmp_path / "integer.npz"), allow_pickle=False) as archive:
        np.testing.assert_array_equal(
            archive["projection_0_performance_measure"], [[2**53 + 1], [2**53 + 1]]
        )


def test_known_raw_numeric_evidence_owns_returned_callback_buffers() -> None:
    """Later configured function-buffer changes cannot rewrite retained raw measure evidence."""
    source = np.array([[0.2], [0.4]])

    class RawBuffer:
        """Return valid deficits with an otherwise caller-supplied raw metadata buffer."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Associate the controlled raw buffer with this two-row sample batch."""
            return DesignEvaluation(
                -np.ones((len(samples), 1)),
                np.empty((len(samples), 0)),
                {"performance_measure": source},
            )

    domain = _constant_measure_domain()
    domain.evaluator = RawBuffer()
    session = XRaySession(domain)
    session.evaluate_projections()
    source[:] = 0.9
    np.testing.assert_allclose(
        session.projections[0].evaluator_output["performance_measure"], [[0.2], [0.4]], atol=1e-12
    )


def test_xray_resource_limits_reject_work_before_allocation() -> None:
    """Oversized plans fail before submitting any rows to the evaluator."""

    def reject_submission(samples: np.ndarray) -> DesignEvaluation:
        """Fail loudly if rejected projection work reaches the supplied function or object."""
        pytest.fail("preflight submitted evaluator rows")

    limits = XRayResourceLimits(
        maximum_samples_per_plot=10,
        maximum_total_projection_samples=12,
    )
    with pytest.raises(ValueError, match="number_samples_per_plot"):
        XRayDomain(
            reject_submission,
            (
                DesignVariable("x", -1, 1, -0.2, 0.2),
                DesignVariable("y", -1, 1, -0.2, 0.2),
            ),
            desired_pairs=((0, 1),),
            number_samples_per_plot=11,
            resource_limits=limits,
        )

    domain = XRayDomain(
        reject_submission,
        (
            DesignVariable("x", -1, 1, -0.2, 0.2),
            DesignVariable("y", -1, 1, -0.2, 0.2),
            DesignVariable("z", -1, 1, -0.2, 0.2),
        ),
        desired_pairs=((0, 1), (0, 2), (1, 2)),
        number_samples_per_plot=4,
        resource_limits=limits,
    )
    assert domain.plan_workload().sample_count == 12
    with pytest.raises(ValueError, match="projection samples"):
        XRaySession(domain).evaluate_projections(number_samples=5)


def test_xray_work_plan_covers_evaluations_figures_memory_and_exports() -> None:
    """Initial and effective plans preserve work units and limit retained output."""

    domain = XRayDomain(
        CircleEvaluator(),
        (
            DesignVariable("x", -1, 1, -0.2, 0.2),
            DesignVariable("y", -1, 1, -0.2, 0.2),
            DesignVariable("z", -1, 1, -0.2, 0.2),
        ),
        (QuantityOfInterest("radius", upper=0.5),),
        desired_pairs=((0, 1), (0, 2)),
        number_samples_per_plot=4,
    )
    plan = domain.plan_workload()
    assert isinstance(plan, XRayWorkPlan)
    assert plan.pairs == ((0, 1), (0, 2))
    assert plan.sample_count == 8
    assert plan.evaluation_count == 8
    assert plan.figure_count == 2
    # Eight retained rows contain three float64 coordinates and one deficit.
    minimum_numeric_bytes = 8 * (3 + 1) * np.dtype(np.float64).itemsize
    assert plan.memory_estimate_bytes >= minimum_numeric_bytes
    assert plan.export_row_count == 8
    assert plan.export_byte_estimate >= minimum_numeric_bytes
    session = XRaySession(domain)
    session.evaluate_projections(rng=np.random.default_rng(44))
    assert session.projection_result is not None
    effective_plan = session.projection_result.work_plan
    assert isinstance(effective_plan, XRayWorkPlan)
    assert effective_plan.sample_count == 8
    assert effective_plan.evaluation_count == sum(
        projection.performance_deficit.shape[0] for projection in session.projections
    )
    assert effective_plan.figure_count == len(session.projections)
    assert effective_plan.export_row_count == 8
    retained_numeric_bytes = sum(
        projection.performance_deficit.nbytes + projection.physical_feasibility_deficit.nbytes
        for projection in session.projections
    )
    retained_projection_bytes = sum(
        projection.samples.nbytes
        + projection.score.nbytes
        + projection.is_good.nbytes
        + projection.is_feasible.nbytes
        + projection.requirement_violated.nbytes
        for projection in session.projections
    )
    assert effective_plan.retained_numeric_bytes == retained_numeric_bytes
    assert (
        effective_plan.memory_estimate_bytes >= retained_numeric_bytes + retained_projection_bytes
    )
    assert effective_plan.memory_estimate_bytes >= plan.memory_estimate_bytes
    assert effective_plan.export_byte_estimate >= plan.export_byte_estimate
    domain.resource_limits = XRayResourceLimits(
        maximum_memory_estimate_bytes=minimum_numeric_bytes - 1
    )
    with pytest.raises(ValueError, match="allocation"):
        domain.plan_workload()
    domain.resource_limits = XRayResourceLimits(maximum_output_bytes=minimum_numeric_bytes - 1)
    with pytest.raises(ValueError, match="export"):
        domain.plan_workload()


def test_xray_optimization_plan_preflights_schedule_and_memory() -> None:
    """Optimizer work is rejected before evaluator submission when it exceeds policy."""

    session = _xray_session()
    plan = session.plan_optimization(
        BoxSsoOptions(
            maximum_exploration_iterations=2,
            maximum_consolidation_iterations=1,
            exploration_samples=(10, 20),
            consolidation_samples=30,
        )
    )
    assert plan.iterations == 3
    assert plan.evaluation_count == 60
    assert plan.largest_batch_size == 30
    assert plan.memory_estimate_bytes > 0
    assert not plan.hard_deadline_enforced

    session.domain.resource_limits = XRayResourceLimits(maximum_total_evaluations=59)
    with pytest.raises(ValueError, match="evaluator rows"):
        session.plan_optimization(
            BoxSsoOptions(
                maximum_exploration_iterations=2,
                maximum_consolidation_iterations=1,
                exploration_samples=(10, 20),
                consolidation_samples=30,
            )
        )


def test_unnamed_deficit_width_is_checked_before_retaining_projections() -> None:
    """An undeclared wide evaluator cannot bypass the owned-memory budget."""

    class WideEvaluator:
        """Return a modest test matrix wider than the initially declared column count."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Supply 1000 named-by-position deficit columns."""
            return DesignEvaluation(-np.ones((len(samples), 1000)), np.empty((len(samples), 0)))

    domain = XRayDomain(
        WideEvaluator(),
        _unit_variables(),
        (),
        number_samples_per_plot=2,
        resource_limits=XRayResourceLimits(maximum_memory_estimate_bytes=1024),
    )
    session = XRaySession(domain)
    with pytest.raises(ValueError, match="allocation"):
        session.evaluate_projections()
    assert not session.projections


def test_wide_known_raw_channels_fail_before_retaining_a_result() -> None:
    """Matching deficit column layouts do not exempt wider numeric supporting-data arrays from
    memory limits.
    """

    class WideRaw:
        """Return a small deficit array with wider supported numeric evidence."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Supply known raw and normalization matrices aligned with each chunk."""
            return DesignEvaluation(
                -np.ones((len(samples), 1)),
                np.empty((len(samples), 0)),
                {
                    "performance_measure": np.ones((len(samples), 40)),
                    "physical_feasibility_measure": np.ones((len(samples), 40)),
                    "performance_normalization_factor": np.ones((len(samples), 40)),
                },
            )

    domain = _constant_measure_domain(
        resource_limits=XRayResourceLimits(maximum_memory_estimate_bytes=2000)
    )
    domain.evaluator = WideRaw()
    session = XRaySession(domain)
    with pytest.raises(ValueError, match="allocation"):
        session.evaluate_projections(maximum_evaluation_batch_size=1)
    assert not session.projections


@pytest.mark.parametrize("batch_size", [1, 2])
def test_effective_memory_plan_bounds_all_retained_known_numeric_arrays(batch_size: int) -> None:
    """Effective plans include raw measures and factors for one or several chunks."""
    session = XRaySession(_constant_measure_domain())
    session.evaluate_projections(maximum_evaluation_batch_size=batch_size)
    arrays = []
    for projection in session.projections:
        arrays.extend(
            [
                projection.samples,
                projection.score,
                projection.is_good,
                projection.is_feasible,
                projection.requirement_violated,
                projection.performance_deficit,
                projection.physical_feasibility_deficit,
            ]
        )
        metadata = projection.evaluator_output
        for name in (
            "performance_measure",
            "physical_feasibility_measure",
            "performance_normalization_factor",
            "physical_feasibility_normalization_factor",
        ):
            value = (
                metadata.get(name)
                if isinstance(metadata, Mapping)
                else getattr(metadata, name, None)
            )
            if value is not None:
                arrays.append(np.asarray(value))
    assert session.projection_result is not None
    plan = session.projection_result.work_plan
    assert sum(array.nbytes for array in arrays) <= plan.memory_estimate_bytes
    assert plan.memory_estimate_bytes > session.domain.plan_workload().memory_estimate_bytes


def test_replacement_evaluation_counts_each_retained_numeric_array() -> None:
    """A replacement evaluation plans working memory for the previous result's 118 bytes.

    The previous result holds two rows: 32 coordinate bytes, 16 score bytes, 2 + 2 + 2 Boolean
    label bytes, 16 requirement-index bytes, 16 deficit bytes, and two 16-byte raw channels.
    The first evaluation has no previous result, so the plans differ by exactly that total.
    """

    class SharedRaw:
        """Return one raw buffer under two known numeric channel names."""

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return satisfied deficits with the shared raw buffer."""
            shared = np.full((len(samples), 1), 0.25)
            return DesignEvaluation(
                -np.ones((len(samples), 1)),
                np.empty((len(samples), 0)),
                {"performance_measure": shared, "performance_normalization_factor": shared},
            )

    domain = _constant_measure_domain()
    domain.evaluator = SharedRaw()
    session = XRaySession(domain)
    first = session.compute_projections(rng=np.random.default_rng(1))
    session.commit_result(first)
    second = session.compute_projections(rng=np.random.default_rng(2))
    assert second.work_plan.temporary_numeric_bytes - first.work_plan.temporary_numeric_bytes == 118


def test_domain_edits_require_refresh_before_export(tmp_path: Path) -> None:
    """Retained samples cannot be exported under different bounds."""
    domain = XRayDomain(_Deficits(), _unit_variables(), number_samples_per_plot=2)
    session = XRaySession(domain)
    session.evaluate_projections(rng=np.random.default_rng(1))
    domain.set_solution_box(Box([0.3, 0.3], [0.7, 0.7]))
    with pytest.raises(ValueError, match="stale"):
        session.export_results_table(tmp_path / "stale.csv")
    session.evaluate_projections(rng=np.random.default_rng(2))
    assert session.export_results_table(tmp_path / "fresh.csv").stat().st_size > 0


def test_public_compute_isolated_commit_rejects_changed_domain() -> None:
    """A completed computation cannot be committed after an accepted bound edit."""
    domain = _shifted_domain()
    session = XRaySession(domain)
    result = session.compute_projections(rng=np.random.default_rng(4))
    assert not session.projections
    domain.set_solution_box([[0.25, 0], [1, 1]])
    with pytest.raises(ValueError, match="stale"):
        session.commit_result(result)
    assert not session.projections


def test_same_domain_snapshot_can_commit_complete_evidence() -> None:
    """An independently computed public result retains its originating binding."""
    domain = _shifted_domain()
    session = XRaySession(domain)
    result = XRaySession(domain.snapshot()).compute_projections()
    session.commit_result(result)
    assert session.projections
    np.testing.assert_allclose(
        session.projections[0].samples[:, :1],
        session.projections[0].evaluator_output.performance_measure,
        atol=1e-12,
    )


def test_different_domain_rebind_discards_old_samples_before_failure(tmp_path: Path) -> None:
    """Equal revisions cannot relabel old sample evidence from a new domain."""

    def failed_mapping(samples: np.ndarray) -> np.ndarray:
        """Simulate an unavailable new-domain model."""
        raise RuntimeError("replacement_model_failure")

    original, replacement_template = _shifted_domain(), _shifted_domain(10)
    replacement = XRayDomain(
        failed_mapping,
        replacement_template.variables,
        replacement_template.quantities_of_interest,
        number_samples_per_plot=2,
    )
    session = XRaySession(original)
    session.evaluate_projections()
    session.bind_domain(replacement)
    assert not session.projections
    assert session.selected_values is None
    with pytest.raises(RuntimeError, match="replacement_model_failure"):
        session.evaluate_projections()
    with pytest.raises(RuntimeError, match="evaluated projections"):
        session.export_results_table(tmp_path / "old.csv")
    with np.load(session.export_npz(tmp_path / "new.npz"), allow_pickle=False) as archive:
        assert "projection_0_samples" not in archive
        np.testing.assert_allclose(archive["design_space"], [[10, 10], [11, 11]], atol=1e-12)
        record = json.loads(str(archive["session_record_json"]))
        assert record["projection_status"] == "unavailable"


def test_replacing_sampler_options_rejects_result_from_previous_configuration() -> None:
    """Validated replacement invalidates a computation built from the old inputs."""
    domain = _constant_measure_domain(sampling_options={"fraction": 0.2})
    domain.configure(
        sampling_method=lambda box, n, rng, fraction: np.full((n, box.dimension), fraction)
    )
    session = XRaySession(domain)
    result = session.compute_projections()
    domain.configure(sampling_options={"fraction": 0.8})
    with pytest.raises(ValueError, match="stale"):
        session.commit_result(result)
    np.testing.assert_allclose(
        session.evaluate_projections()[0].samples, [[0.8, 0.8], [0.8, 0.8]], atol=1e-12
    )
    assert session.session_record()["sampling_options"]["fraction"] == pytest.approx(0.8)


@pytest.mark.parametrize("kind", ["projection", "optimization"])
def test_type_changed_model_inputs_reject_uncommitted_results(kind: str) -> None:
    """Equal Python scalar values with different scientific meaning cannot commit old results."""
    model = _TypeDependentModel()
    session = XRaySession(_two_row_domain(model))
    if kind == "projection":
        result = session.compute_projections(rng=np.random.default_rng(3))
    else:
        result = session.compute_optimization(
            options=BoxSsoOptions(maximum_iterations=1, number_samples=2),
            rng=np.random.default_rng(3),
        )
    model.mode = 1
    with pytest.raises(ValueError, match="stale"):
        session.commit_result(result)
    assert not session.projections
    assert session.optimization is None


def test_type_changed_model_inputs_invalidate_projection_and_optimization_exports(
    tmp_path: Path,
) -> None:
    """Type-aware input descriptions survive result snapshots and protect both export groups."""
    model = _TypeDependentModel()
    session = XRaySession(_two_row_domain(model))
    session.optimize(
        options=BoxSsoOptions(maximum_iterations=1, number_samples=2),
        rng=np.random.default_rng(4),
    )
    session.evaluate_projections(rng=np.random.default_rng(5))
    session.export_npz(tmp_path / "current.npz")
    model.mode = 1
    assert session.result_configuration_status("projection")["inputs_changed"]
    assert session.result_configuration_status("optimization")["inputs_changed"]
    with pytest.raises(ValueError, match="stale"):
        session.export_npz(tmp_path / "stale.npz")
    with pytest.raises(ValueError, match="stale"):
        session.export_results_table(tmp_path / "stale.csv")


def test_snapshot_preserves_subclass_override_without_certifying_unknown_inputs() -> None:
    """An inherited evaluator clone cannot downgrade custom evaluation to its base model."""
    domain = _offset_domain(_OverrideEvaluator(lambda samples: samples[:, :1]))
    snapshot = domain.snapshot()
    np.testing.assert_allclose(
        snapshot.evaluator.evaluate(np.array([[0.5, 0.5]])).performance_deficit, [[-7]], atol=1e-12
    )
    session = XRaySession(domain)
    session.evaluate_projections(rng=np.random.default_rng(1))
    np.testing.assert_allclose(session.projections[0].performance_deficit, [[-7], [-7]], atol=1e-12)
    assert not session.result_configuration_status()["provenance_verifiable"]


class _ScaledGains(dict[str, float]):
    """Return ten times each stored gain, as a dictionary subclass may change item access."""

    def __getitem__(self, key: str) -> float:
        """Return the stored gain multiplied by ten."""
        return 10.0 * super().__getitem__(key)


def test_dictionary_subclass_parameters_keep_their_response_and_freshness() -> None:
    """The isolated domain copy keeps a dictionary-subclass parameter, so its result commits.

    The stored gain 2 reads as 20 through the subclass, so the rows x = 0.25 and 0.75 have the
    measures 5 and 15. A copy rebuilt as a plain dictionary would read 2, and its input record
    would differ from the live inputs, so the session would reject its own result as stale.
    """
    mapping = CallableMapping(
        lambda samples, values: samples[:, :1] * values["gain"],
        parameters=_ScaledGains(gain=2.0),
        parameter_mode="single",
    )
    domain = XRayDomain(
        mapping,
        _unit_variables(),
        (QuantityOfInterest("q", upper=100),),
        number_samples_per_plot=2,
        sampling_method=_samples,
    )
    session = XRaySession(domain)
    (projection,) = session.evaluate_projections(rng=np.random.default_rng(1))
    assert_allclose(projection.evaluator_output.performance_measure, [[5.0], [15.0]], atol=1e-12)
    assert session.is_current("projection")


def test_declared_clone_preserves_frozen_response_after_source_edit() -> None:
    """Independent model input copies preserve the offset accepted at snapshot time."""
    model = _ClonedEvaluator()
    snapshot = _offset_domain(model).snapshot()
    model.offset = 3
    np.testing.assert_allclose(
        snapshot.evaluator.evaluate(np.array([[0.5, 0.5]])).performance_deficit, [[-1]], atol=1e-12
    )
    np.testing.assert_allclose(
        model.evaluate(np.array([[0.5, 0.5]])).performance_deficit, [[3]], atol=1e-12
    )


def test_runtime_counter_and_cache_updates_accept_verified_results() -> None:
    """A model's own counted evaluations do not invalidate its declared configuration."""
    model = _Evaluator()
    session = XRaySession(_offset_domain(model))
    session.evaluate_projections(rng=np.random.default_rng(2))
    status = session.result_configuration_status()
    assert model.count > 0
    assert status["inputs_match"]
    assert status["provenance_verifiable"]
    assert not status["results_are_stale"]
    np.testing.assert_allclose(session.projections[0].performance_deficit, [[-1], [-1]], atol=1e-12)


def test_model_input_edit_rejects_completed_result_without_domain_assignment() -> None:
    """Changing a declared offset makes an already computed result obsolete."""
    model = _ClonedEvaluator()
    domain = _offset_domain(model)
    session = XRaySession(domain)
    result = session.compute_projections(rng=np.random.default_rng(3))
    revision = domain.revision
    model.offset = 2
    assert domain.revision == revision
    with pytest.raises(ValueError, match="stale"):
        session.commit_result(result)
    assert not session.projections


def test_input_edit_during_evaluation_rejects_partial_evidence() -> None:
    """A declared input changed by evaluation cannot become an accepted producing record."""

    class EditingEvaluator(_Evaluator):
        """Edit the declared offset after evaluating a batch."""

        def configuration_snapshot(self) -> tuple[Mapping[str, object], bool]:
            """Declare this controlled evaluator's input."""
            return {"offset": self.offset}, True

        def evaluate(self, samples: np.ndarray) -> DesignEvaluation:
            """Return the previous response and then edit its input."""
            result = super().evaluate(samples)
            self.offset = 3
            return result

    session = XRaySession(_offset_domain(EditingEvaluator()))
    with pytest.raises(ValueError, match="stale"):
        session.evaluate_projections(rng=np.random.default_rng(4))
    assert not session.projections


def test_missing_producing_record_is_separate_from_matching_unknown_state() -> None:
    """Unknown callbacks with accepted evidence differ from absent producing evidence."""
    session = XRaySession(_offset_domain(lambda samples: np.full((len(samples), 1), 0.5)))
    missing = session.result_configuration_status()
    assert not missing["producing_inputs_available"]
    assert not missing["results_are_stale"]
    session.evaluate_projections(rng=np.random.default_rng(6))
    accepted = session.result_configuration_status()
    assert accepted["producing_inputs_available"]
    assert accepted["inputs_match"]
    assert not accepted["provenance_verifiable"]
    assert not accepted["results_are_stale"]


def test_export_rejects_new_model_inputs_and_keeps_producing_status(tmp_path: Path) -> None:
    """Both archive and table exports detect edits hidden from the domain revision."""
    model = _Evaluator()
    session = XRaySession(_offset_domain(model))
    session.evaluate_projections(rng=np.random.default_rng(5))
    with np.load(session.export_npz(tmp_path / "before.npz"), allow_pickle=False) as archive:
        record = json.loads(str(archive["session_record_json"]))
    assert record["projection_freshness"]["provenance_verifiable"]
    model.offset = 4
    record = session.session_record()
    assert record["projection_status"] == "stale"
    assert record["projection_freshness"]["inputs_changed"]
    with pytest.raises(ValueError, match="stale projection"):
        session.export_results_table(tmp_path / "after.csv")
    with pytest.raises(ValueError, match="stale projection"):
        session.export_npz(tmp_path / "after.npz")


def test_color_edits_preserve_projection_and_optimizer_exports(tmp_path: Path) -> None:
    """Display color cannot invalidate accepted projection or optimization evidence.

    Compute a small accepted box and sample its projections. Export both after a
    color edit. Numerical declarations exclude color because it changes no deficits.
    """
    domain = _offset_domain(_Evaluator())
    session = XRaySession(domain)
    session.optimize(
        options=BoxSsoOptions(maximum_iterations=1, number_samples=2),
        rng=np.random.default_rng(9),
    )
    session.evaluate_projections(rng=np.random.default_rng(10))
    domain.set_quantities_of_interest(
        [replace(domain.quantities_of_interest[0], violation_color=(0, 1, 0))]
    )
    with np.load(session.export_npz(tmp_path / "colors.npz"), allow_pickle=False) as archive:
        record = json.loads(str(archive["session_record_json"]))
        np.testing.assert_allclose(
            archive["projection_0_performance_deficit"], [[-1], [-1]], atol=1e-12
        )
    assert record["projection_status"] == "current"
    assert record["optimization_status"] == "current"
    np.testing.assert_allclose(
        record["quantities_of_interest"][0]["violation_color"], [0, 1, 0], atol=1e-12
    )


def test_export_results_table_requires_evaluated_projections(tmp_path: Path) -> None:
    session = _xray_session()
    with pytest.raises(RuntimeError, match="evaluated projections"):
        session.export_results_table(tmp_path / "results.csv")


def test_export_results_table_writes_csv_with_classification(tmp_path: Path) -> None:
    session = _xray_session()
    projections = session.evaluate_projections(number_samples=15, rng=np.random.default_rng(5))
    path = session.export_results_table(tmp_path / "results.csv")
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    header, body = rows[0], rows[1:]
    assert {"x", "y", "deficit_radius", "classification", "is_physically_feasible"}.issubset(header)
    assert all(len(row) == len(header) for row in body)
    assert len(body) == 15
    expected_classification = ["Good" if is_good else "Bad" for is_good in projections[0].is_good]
    assert [row[header.index("classification")] for row in body] == expected_classification
    assert set(row[header.index("classification")] for row in body) <= {"Good", "Bad"}


def test_unnamed_deficit_csv_has_aligned_explicit_classifications(tmp_path: Path) -> None:
    """An unnamed evaluator exports full-width rows and physical feasibility."""
    session = XRaySession(XRayDomain(_Deficits(), _unit_variables(), number_samples_per_plot=2))
    session.evaluate_projections(rng=np.random.default_rng(1))
    output = session.export_results_table(tmp_path / "results.csv")
    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows
    for row in rows:
        assert None not in row
        assert row["is_good_performance"] == "True"
        assert row["is_physically_feasible"] == "False"
        assert row["is_good_and_feasible"] == "False"
        assert float(row["deficit_performance_0"]) == pytest.approx(-1)


def _export_header(tmp_path: Path, variable_name: str) -> list[str]:
    """Export a two-row projection table and return its header cells."""
    domain = XRayDomain(
        CircleEvaluator(),
        (
            DesignVariable(variable_name, -1, 1, -0.2, 0.2),
            DesignVariable("y", -1, 1, -0.2, 0.2),
        ),
        (QuantityOfInterest("+radius", upper=0.5),),
        desired_pairs=((0, 1),),
    )
    session = XRaySession(domain)
    session.evaluate_projections(number_samples=2, rng=np.random.default_rng(6))
    path = session.export_results_table(tmp_path / "results.csv")
    with path.open(encoding="utf-8", newline="") as stream:
        return next(csv.reader(stream))


@pytest.mark.parametrize(
    "name",
    [
        "=formula()",
        "+command",
        "-1+2",
        "@name",
        "\tformula",
        "\rformula",
        "\nformula",
        "   =space-prefixed",
    ],
)
def test_export_header_escapes_every_formula_prefix(tmp_path: Path, name: str) -> None:
    """A formula-triggering first character, also after leading spaces, gains an apostrophe.

    The apostrophe marks spreadsheet text, so a spreadsheet does not evaluate the header cell.
    """
    header = _export_header(tmp_path, name)
    assert f"'{name}" in header
    assert "deficit_+radius" in header


@pytest.mark.parametrize(
    "name", ["\u0394-response", "comma,value", 'quoted "value"', "line\nbreak", " ordinary"]
)
def test_export_header_keeps_ordinary_text_through_a_csv_round_trip(
    tmp_path: Path, name: str
) -> None:
    """Unicode, commas, quotes, line breaks, and leading spaces stay unchanged."""
    assert name in _export_header(tmp_path, name)


def test_raw_measures_deficits_and_serializable_record_survive_export(tmp_path: Path) -> None:
    """Archive and comma-separated values (CSV) retain raw measures, normalized deficits and
    unavailable recorded inputs and source.
    """
    domain = _shifted_domain()
    domain.configure(
        sampling_method=lambda box, count, rng, **options: np.tile([0.25, 0.75], (count, 1))
    )
    session = XRaySession(domain)
    session.evaluate_projections()
    csv_path = session.export_results_table(tmp_path / "results.csv")
    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    for row in rows:
        assert float(row["measure_q"]) == pytest.approx(0.25)
        assert float(row["x0"]) == pytest.approx(0.25)
        assert float(row["deficit_q"]) == pytest.approx(-0.5)
    with np.load(session.export_npz(tmp_path / "data.npz"), allow_pickle=False) as archive:
        np.testing.assert_allclose(
            archive["projection_0_performance_measure"],
            archive["projection_0_samples"][:, :1],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            archive["projection_0_performance_deficit"], [[-0.5], [-0.5]], atol=1e-12
        )
        record = json.loads(str(archive["session_record_json"]))
    assert record["projection_status"] == "current"
    assert record["callback_provenance"] == "unverifiable_hidden_state"
    json.dumps(record, allow_nan=False)


def test_partial_session_record_bounds_auxiliary_and_tags_unsupported_values() -> None:
    """Saved supporting data explicitly marks unsupported objects and values that exceed the size
    limit.
    """

    def mapping(samples: np.ndarray) -> MappingResult:
        """Emit numeric quantities with unsupported and oversized auxiliary data."""
        return MappingResult(
            samples[:, :1],
            metadata={
                "complex": np.complex64(1 + 2j),
                "large": [None] * 2000,
            },
        )

    domain = _shifted_domain()
    domain.evaluator = mapping
    session = XRaySession(domain)
    session.evaluate_projections()
    record = session.session_record()
    json.dumps(record, allow_nan=False)
    auxiliary = record["mapping_auxiliary_output"][0]
    assert auxiliary["complex"]["state"] == "unverifiable"
    assert auxiliary["large"]["state"] == "omitted_resource_limit"


def test_export_npz_contains_requirement_violated_and_evaluation_data(tmp_path: Path) -> None:
    session = _xray_session()
    projections = session.evaluate_projections(number_samples=25, rng=np.random.default_rng(2))
    with np.load(session.export_npz(tmp_path / "data.npz")) as archive:
        keys = set(archive.files)
        assert "projection_0_requirement_violated" in keys
        assert "projection_0_performance_deficit" in keys
        assert "design_variable_names" in keys
        assert "qoi_names" in keys
        np.testing.assert_array_equal(archive["design_variable_names"], np.array(["x", "y"]))
        assert archive["projection_0_requirement_violated"].shape == (25,)
        assert archive["projection_0_performance_deficit"].shape == (25, 1)
        np.testing.assert_array_equal(
            archive["projection_0_requirement_violated"],
            projections[0].requirement_violated,
        )
        np.testing.assert_allclose(
            archive["projection_0_performance_deficit"],
            projections[0].performance_deficit,
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            archive["projection_0_samples"], projections[0].samples, rtol=0, atol=1e-12
        )


def test_export_npz_contains_optimization_data_after_optimize(tmp_path: Path) -> None:
    session = _xray_session()
    options = BoxSsoOptions(
        maximum_exploration_iterations=1,
        maximum_consolidation_iterations=1,
        number_samples=40,
        apply_leanness=LeannessPolicy.NEVER,
    )
    optimization = session.optimize(options=options, rng=np.random.default_rng(4))
    with np.load(session.export_npz(tmp_path / "data.npz")) as archive:
        assert "optimization_candidate_box" in archive.files
        assert int(archive["optimization_number_iterations"]) == len(optimization.iterations)
        assert "optimization_phase" in archive.files
        assert "optimization_purity" in archive.files
        np.testing.assert_allclose(
            archive["optimization_candidate_box"],
            optimization.candidate_box.as_array(),
            rtol=0,
            atol=1e-12,
        )
        np.testing.assert_array_equal(
            archive["optimization_phase"],
            [str(item.phase) for item in optimization.iterations],
        )
        np.testing.assert_allclose(
            archive["optimization_purity"],
            [item.purity for item in optimization.iterations],
            rtol=0,
            atol=1e-12,
        )


def test_projection_csv_ignores_unserialized_stale_optimization(tmp_path: Path) -> None:
    """Current projection tables stay usable while combined archives reject old optimization."""
    session = XRaySession(_constant_measure_domain())
    session.optimize(
        options=BoxSsoOptions(maximum_iterations=1, number_samples=2), rng=np.random.default_rng(8)
    )
    session.domain.configure(number_samples_per_plot=3)
    session.evaluate_projections()
    output = session.export_results_table(tmp_path / "current.csv")
    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3
    assert all(row["classification"] == "Good" for row in rows)
    with pytest.raises(ValueError, match="stale optimization"):
        session.export_npz(tmp_path / "combined.npz")
    bounds = session.domain.solution_box.as_array()
    projection_samples = session.projections[0].samples.copy()
    session.discard_optimization()
    session.export_npz(tmp_path / "combined.npz")
    np.testing.assert_allclose(session.domain.solution_box.as_array(), bounds, atol=1e-12)
    np.testing.assert_allclose(session.projections[0].samples, projection_samples, atol=1e-12)


def test_archive_retains_effective_optimizer_inputs_completion_and_plans(tmp_path: Path) -> None:
    """Per-operation options survive independently of the configured domain default."""
    session = XRaySession(_constant_measure_domain())
    options = BoxSsoOptions(maximum_iterations=1, number_samples=3)
    result = session.optimize(options=options, rng=np.random.default_rng(6))
    session.evaluate_projections(rng=np.random.default_rng(7))
    with np.load(session.export_npz(tmp_path / "evidence.npz"), allow_pickle=False) as archive:
        record = json.loads(str(archive["session_record_json"]))
        native_options = json.loads(str(archive["optimization_effective_options_json"]))
        completion = json.loads(str(archive["optimization_completion_json"]))
        plan = json.loads(str(archive["optimization_work_plan_json"]))
    assert record["optimization_options"]["state"] == "unavailable"
    assert native_options["number_samples"] == 3
    assert completion["termination_reason"] == str(result.termination_reason)
    assert session.optimization_result is not None
    assert plan["evaluation_count"] == session.optimization_result.work_plan.evaluation_count
    assert record["optimization_initial_rng_state"]["bit_generator"] == "PCG64"
    assert record["projection_initial_rng_state"]["bit_generator"] == "PCG64"


def test_archive_records_resolved_projection_inputs_over_configured_defaults(
    tmp_path: Path,
) -> None:
    """The archive identifies explicit operation overrides that generated its rows."""
    session = XRaySession(_constant_measure_domain())
    session.evaluate_projections(
        number_samples=3,
        maximum_evaluation_batch_size=1,
        requirement_space=RequirementSpace.OMEGA_0,
        rng=np.random.default_rng(7),
    )
    with np.load(
        session.export_npz(tmp_path / "projection-inputs.npz"), allow_pickle=False
    ) as archive:
        record = json.loads(str(archive["session_record_json"]))
    assert record["number_samples_per_plot"] == 2
    assert record["projection_effective_options"]["number_samples"] == 3
    assert record["projection_effective_options"]["maximum_evaluation_batch_size"] == 1
    assert record["projection_effective_options"]["requirement_space"] == "Omega0"
    assert record["projection_work_plan"]["sample_count"] == 3


@pytest.mark.parametrize("export", ["export_results_table", "export_npz"])
def test_exports_refuse_to_replace_an_existing_file(tmp_path: Path, export: str) -> None:
    """An existing destination raises FileExistsError and keeps its bytes."""
    session = _xray_session()
    session.evaluate_projections(number_samples=3, rng=np.random.default_rng(55))
    target = tmp_path / "earlier-output"
    target.write_bytes(b"earlier evidence")
    with pytest.raises(FileExistsError):
        getattr(session, export)(target)
    assert target.read_bytes() == b"earlier evidence"
    assert list(tmp_path.iterdir()) == [target]


def test_xray_export_limits_preserve_an_existing_destination(tmp_path: Path) -> None:
    """Validate the row limit before opening or replacing the output file."""

    session = _xray_session()
    session.evaluate_projections(number_samples=3, rng=np.random.default_rng(55))
    session.domain.resource_limits = XRayResourceLimits(maximum_output_rows=2)
    target = tmp_path / "results.csv"
    target.write_text("prior\n", encoding="utf-8")
    with pytest.raises(ValueError, match="maximum_output_rows"):
        session.export_results_table(target)
    assert target.read_text(encoding="utf-8") == "prior\n"
    assert tuple(tmp_path.glob(".*.tmp")) == ()


def test_table_byte_limit_counts_the_written_bytes_exactly(tmp_path: Path) -> None:
    """A limit one byte below the table size stops the export and leaves no file.

    The table export counts the encoded bytes while it writes. A limit equal to the size of
    the complete table admits the same table again.
    """
    session = _xray_session()
    session.evaluate_projections(number_samples=3, rng=np.random.default_rng(55))
    complete = session.export_results_table(tmp_path / "complete.csv")
    size = complete.stat().st_size
    session.domain.resource_limits = XRayResourceLimits(maximum_output_bytes=size - 1)
    with pytest.raises(ValueError, match="maximum_output_bytes"):
        session.export_results_table(tmp_path / "over.csv")
    assert [item.name for item in tmp_path.iterdir()] == ["complete.csv"]
    session.domain.resource_limits = XRayResourceLimits(maximum_output_bytes=size)
    exact = session.export_results_table(tmp_path / "exact.csv")
    assert exact.read_bytes() == complete.read_bytes()
