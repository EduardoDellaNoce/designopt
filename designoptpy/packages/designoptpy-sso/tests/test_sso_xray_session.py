# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test Box X-Ray sessions: projection evaluation, result freshness, and exports."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Never

import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike, NDArray

from designoptpy.core import (
    CallableMapping,
    DesignEvaluation,
    DesignEvaluator,
    MappingResult,
    RequirementSpace,
)
from designoptpy.core.arrays import FloatArray
from designoptpy.core.geometry import Box
from designoptpy.sso import (
    BoxSsoOptions,
    FastForwardEvaluator,
    LeannessPolicy,
    MappingEvaluator,
    MultiFidelityEvaluator,
    SsoTerminationReason,
)
from designoptpy.sso.plotting import evaluate_selective_projection
from designoptpy.sso.xray import (
    DesignVariable,
    QuantityOfInterest,
    XRayDomain,
    XRayEvaluationCancelledError,
    XRaySession,
    XRayWorkPlan,
)


class CircleEvaluator:
    """Evaluate the squared distance against the squared-radius limit 0.5."""

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return sum(samples**2) - 0.5 as the one performance deficit."""
        deficit = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(deficit, np.empty((samples.shape[0], 0)))


class _Deficits:
    """Return good performance together with a physical violation."""

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return performance deficit -1 and physical deficit +1 for each row."""
        return DesignEvaluation(-np.ones((len(samples), 1)), np.ones((len(samples), 1)))


def _unit_variables(count: int = 2) -> tuple[DesignVariable, ...]:
    """Return unit-interval variables with the solution interval [0.25, 0.75]."""
    return tuple(DesignVariable(f"x{i}", 0.0, 1.0, 0.25, 0.75) for i in range(count))


def _variables() -> tuple[DesignVariable, ...]:
    """Return two variables whose unequal spans expose coordinate-order errors."""
    return (
        DesignVariable("x", 0, 10, 2, 8, description="first", unit="m"),
        DesignVariable("y", -1, 1, -0.5, 0.5, display_name="Y"),
    )


def _xray_session() -> XRaySession:
    """Return an unevaluated two-variable session for the squared-radius limit."""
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


def _samples(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
    """Return the two fixed rows [[0.25, 0.25], [0.75, 0.75]] and ignore all inputs."""
    return np.array([[0.25, 0.25], [0.75, 0.75]])


def _two_row_domain(
    evaluator: DesignEvaluator | Callable[..., ArrayLike | DesignEvaluation], **options: object
) -> XRayDomain:
    """Return a unit-box domain with one quantity and two samples per plot."""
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
        """Store the element type for rows whose first coordinate is 0.5 or more."""
        self.later_dtype = later_dtype

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return deficit -1 and the raw value 2**53 + 1 in a row-dependent type."""
        dtype = "int64" if samples[0, 0] < 0.5 else self.later_dtype
        return DesignEvaluation(
            np.full((len(samples), 1), -1.0),
            np.empty((len(samples), 0)),
            {"performance_measure": np.full((len(samples), 1), 2**53 + 1, dtype=dtype)},
        )


class _TypeDependentModel:
    """Declare a numeric input whose concrete type changes the scientific response."""

    def __init__(self) -> None:
        """Start with the Boolean mode, which gives deficit -1."""
        self.mode: bool | int = True

    def configuration_snapshot(self) -> tuple[Mapping[str, bool | int], bool]:
        """Declare the mode as the complete model input."""
        return {"mode": self.mode}, True

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return deficit -1 for a Boolean mode and +1 for an integer mode."""
        value = -1.0 if type(self.mode) is bool else 1.0
        return DesignEvaluation(np.full((len(samples), 1), value), np.empty((len(samples), 0)))


class _Evaluator:
    """Declare one offset while keeping counted work and cache as runtime state."""

    def __init__(self, offset: float = -1) -> None:
        """Store the declared offset and start the runtime counter and cache."""
        self.offset = offset
        self.count = 0
        self.cache: np.ndarray | None = None

    def configuration_snapshot(self) -> tuple[Mapping[str, float], bool]:
        """Declare the offset as the only result-affecting input."""
        return {"offset": self.offset}, type(self) is _Evaluator

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return the offset as the deficit, then count the rows and cache the batch."""
        self.count += len(samples)
        self.cache = samples.copy()
        return DesignEvaluation(
            np.full((len(samples), 1), self.offset), np.empty((len(samples), 0))
        )


class _ClonedEvaluator(_Evaluator):
    """Provide independently configured offset copies."""

    def configuration_snapshot(self) -> tuple[Mapping[str, float], bool]:
        """Declare the offset as complete only for this exact class."""
        return {"offset": self.offset}, type(self) is _ClonedEvaluator

    def clone_configuration(self) -> _ClonedEvaluator:
        """Return an offset copy with fresh runtime state."""
        return _ClonedEvaluator(self.offset)


class _OverrideEvaluator(MappingEvaluator):
    """Override mapped evaluation without providing a subclass clone."""

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return deficit -7 instead of the inherited mapping response."""
        return DesignEvaluation(np.full((len(samples), 1), -7.0), np.empty((len(samples), 0)))


def _offset_domain(
    evaluator: DesignEvaluator | Callable[..., ArrayLike | DesignEvaluation],
) -> XRayDomain:
    """Return a unit-box domain with the quantity limit 1 and two samples per plot."""
    return XRayDomain(
        evaluator,
        (DesignVariable("x", 0, 1, 0, 1), DesignVariable("y", 0, 1, 0, 1)),
        (QuantityOfInterest("q", upper=1),),
        number_samples_per_plot=2,
    )


def _constant_measure_domain(**options: object) -> XRayDomain:
    """Return a domain whose raw measure is always 0.25 against the limit 0.5."""
    return XRayDomain(
        lambda samples: np.full((len(samples), 1), 0.25),
        (DesignVariable("x", 0, 1, 0.2, 0.8), DesignVariable("y", 0, 1, 0.2, 0.8)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
        **options,
    )


def _shifted_domain(offset: float = 0) -> XRayDomain:
    """Return a domain on [offset, offset + 1]^2 whose raw measure is the first coordinate."""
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
    """Predict the coordinate mean; its trusted range is the box [0.2, 0.6]^2."""

    def predict(self, samples: FloatArray) -> FloatArray:
        """Return the coordinate mean of each row as a column."""
        return np.mean(samples, axis=1, keepdims=True)


def test_session_honors_sampling_method_options_and_resets_runtime() -> None:
    """Scoped sampler options reach the sampler, and a reset clears model-dependent state."""
    calls: list[tuple[int, float]] = []

    def midpoint_sampler(
        box: Box,
        count: int,
        _rng: np.random.Generator,
        *,
        fraction: float,
    ) -> FloatArray:
        """Repeat the point at the given fraction of the box and record the call."""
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
    # Fraction 0.25 of the design bounds [0, 10] and [-1, 1], not of the solution box.
    assert_allclose(projections[0].samples, np.tile([2.5, -0.5], (12, 1)))
    session.selected_values = np.ones(2)
    session.reset_for_new_domain()
    assert session.save_directory == Path("preferred")
    assert session.projections == ()
    assert session.selected_values is None


def test_default_sampler_keeps_the_other_coordinates_inside_the_solution_box() -> None:
    """Each pair spans the design space while the other coordinates stay in the solution box."""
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
        # Among 200 uniform rows, some pair coordinates leave the solution box.
        assert np.any((projection.samples[:, pair] < 0.25) | (projection.samples[:, pair] > 0.75))


def test_random_marker_criterion_assigns_every_violated_requirement() -> None:
    """The random marker criterion assigns each of two equal violations to some rows."""
    domain = XRayDomain(
        lambda samples: np.full((len(samples), 2), 2.0),
        _unit_variables(),
        (QuantityOfInterest("a", upper=1), QuantityOfInterest("b", upper=1)),
        number_samples_per_plot=40,
        marker_colors_criterion="random",
    )
    session = XRaySession(domain)
    (projection,) = session.evaluate_projections(rng=np.random.default_rng(3))
    # Both measures exceed the limit equally, so the worst criterion would pick 1.
    assert set(projection.requirement_violated.tolist()) == {1, 2}
    assert session.projection_result is not None
    assert session.projection_result.evaluation_options["marker_colors_criterion"] == "random"


@pytest.mark.parametrize("imaginary", [0, 10])
@pytest.mark.parametrize("object_array", [False, True])
def test_complex_sampler_is_rejected_before_real_conversion(
    imaginary: int, object_array: bool
) -> None:
    """A complex sampler output is rejected, also when its imaginary part is zero."""

    def sampler(
        box: Box, count: int, rng: np.random.Generator
    ) -> NDArray[np.complex128] | NDArray[np.object_]:
        """Return a complex or object array with the given imaginary part."""
        return np.full(
            (count, box.dimension), 0.5 + imaginary * 1j, dtype=object if object_array else complex
        )

    session = XRaySession(_two_row_domain(lambda samples: samples[:, :1], sampling_method=sampler))
    with pytest.raises(ValueError, match="sampling_method"):
        session.evaluate_projections()
    assert session.projection_result is None


def test_xray_projection_evaluation_is_cancellable_and_transactional() -> None:
    """Cancellation between pairs reports progress and keeps the previous result."""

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
        """Record the progress and request cancellation before the next pair."""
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
    """Disabling a quantity of interest (QOI) relabels the rows of an object evaluator."""

    class Violating:
        """Return already normalized positive performance deficits."""

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Return deficit +1 for each row."""
            return DesignEvaluation(np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    domain = XRayDomain(
        Violating(), _unit_variables(), (QuantityOfInterest("q"),), number_samples_per_plot=2
    )
    session = XRaySession(domain)
    assert not np.any(session.evaluate_projections()[0].is_good)
    domain.set_quantities_of_interest([replace(domain.quantities_of_interest[0], active=False)])
    assert np.all(session.evaluate_projections()[0].is_good)


def test_inactive_quantity_keeps_its_raw_margin_in_session_projections() -> None:
    """An inactive quantity keeps its deficit 2 in the record while every row stays good."""

    class Violating:
        """Return deficit 2 for the first quantity and -0.5 for the second."""

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Repeat the deficits [2, -0.5] for each row."""
            return DesignEvaluation(
                np.tile([2.0, -0.5], (len(samples), 1)), np.empty((len(samples), 0))
            )

    domain = XRayDomain(
        Violating(),
        _unit_variables(),
        (QuantityOfInterest("off", active=False), QuantityOfInterest("on")),
        number_samples_per_plot=2,
    )
    (projection,) = XRaySession(domain).evaluate_projections(rng=np.random.default_rng(3))
    assert_allclose(projection.performance_deficit, [[2.0, -0.5], [2.0, -0.5]], atol=1e-12)
    np.testing.assert_array_equal(projection.performance_active, [False, True])
    np.testing.assert_array_equal(projection.is_good, True)
    np.testing.assert_array_equal(projection.requirement_violated, 0)


def test_masked_xray_optimization_counts_each_model_row_once() -> None:
    """The quantity-mask adapter counts each model row once against the evaluation cap."""

    class CountingModel:
        """Return one satisfied performance deficit per row and count the evaluated rows."""

        def __init__(self) -> None:
            """Start the evaluated-row counter at zero."""
            self.rows = 0

        def configuration_snapshot(self) -> tuple[Mapping[str, int], bool]:
            """Declare no inputs, so the row counter is runtime state."""
            return {}, True

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Count the rows and return deficit -1 for each."""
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
        ),
        rng=7,
    )
    assert model.rows == 4
    assert result.termination_reason is SsoTerminationReason.ITERATION_LIMIT
    assert len(result.iterations) == 1


def test_session_projection_exports_model_rejection_separately(tmp_path: Path) -> None:
    """An inactive requirement keeps model-rejected rows rejected in results and exports."""

    class MixedEvaluator:
        """Return a finite deficit first and an explicitly rejected second row."""

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Return the deficits [0.2, +inf] for a two-row batch."""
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
    with session.export_results_table(tmp_path / "rejected.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        assert [row["classification"] for row in csv.DictReader(stream)] == ["Valid", "Rejected"]


def test_xray_projection_rejects_out_of_range_multifidelity_predictions() -> None:
    """A high-fidelity row outside the trusted range is model rejected, not a QOI violation."""
    high = FastForwardEvaluator(
        performance_model=_MeanPredictor(),
        performance_upper=0.5,
        performance_trusted_range=np.array([[0.2, 0.2], [0.6, 0.6]]),
    )

    def low(samples: FloatArray) -> DesignEvaluation:
        """Return the coordinate mean minus 0.5 as the deficit."""
        return DesignEvaluation(
            np.mean(samples, axis=1, keepdims=True) - 0.5, np.empty((len(samples), 0))
        )

    def rows(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Return an inside-good, an outside-range, and an inside-violating design."""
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
    """Raw types of equal byte width but different kinds fail the schema check."""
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
    """General projections reject raw type changes before concatenation loses precision."""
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
    """Projection pairs must share one raw type schema, also when each pair has one batch."""

    def quarter_point(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Repeat the quarter point of the box without random draws."""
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
    """Homogeneous int64 raw values survive batching and NPZ export without float64 loss."""

    class IntegerRaw:
        """Provide normalized deficits with an independently typed raw metadata channel."""

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Return deficit -1 and the int64 raw value 2**53 + 1."""
            return DesignEvaluation(
                np.full((len(samples), 1), -1.0),
                np.empty((len(samples), 0)),
                {"performance_measure": np.full((len(samples), 1), 2**53 + 1, dtype=np.int64)},
            )

    # 2**53 + 1 is exact in int64 but not in float64.
    session = XRaySession(_two_row_domain(IntegerRaw()))
    session.evaluate_projections(rng=np.random.default_rng(2), maximum_evaluation_batch_size=1)
    np.testing.assert_array_equal(
        session.projections[0].evaluation_metadata["performance_measure"],
        [[2**53 + 1], [2**53 + 1]],
    )
    with np.load(session.export_npz(tmp_path / "integer.npz"), allow_pickle=False) as archive:
        np.testing.assert_array_equal(
            archive["projection_0_performance_measure"], [[2**53 + 1], [2**53 + 1]]
        )


def test_known_raw_numeric_evidence_owns_returned_callback_buffers() -> None:
    """The session copies returned raw buffers, so later callback edits cannot change them."""
    source = np.array([[0.2], [0.4]])

    class RawBuffer:
        """Return valid deficits with an otherwise caller-supplied raw metadata buffer."""

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Return deficit -1 with the shared source array as the raw measure."""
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
        session.projections[0].evaluation_metadata["performance_measure"],
        [[0.2], [0.4]],
        atol=1e-12,
    )


def test_projection_request_applies_the_total_sample_rule_before_any_evaluator_row() -> None:
    """Projection work above 2,000,000 total samples fails before any evaluator row."""

    def reject_submission(samples: FloatArray) -> Never:
        """Fail the test if rejected work reaches the evaluator."""
        pytest.fail("preflight submitted evaluator rows")

    variables = (
        DesignVariable("x", -1, 1, -0.2, 0.2),
        DesignVariable("y", -1, 1, -0.2, 0.2),
        DesignVariable("z", -1, 1, -0.2, 0.2),
    )
    # One pair of 1,000,000 samples lies within the total limit of 2,000,000.
    single = XRayDomain(
        reject_submission, variables, desired_pairs=((0, 1),), number_samples_per_plot=1_000_000
    )
    assert single.plan_workload().sample_count == 1_000_000
    # Three pairs of 666,667 samples total 2,000,001; the domain accepts this setting.
    domain = XRayDomain(reject_submission, variables, number_samples_per_plot=666_667)
    assert domain.number_samples_per_plot == 666_667
    with pytest.raises(ValueError, match="total projection samples"):
        XRaySession(domain).evaluate_projections()

    domain.configure(number_samples_per_plot=4)
    assert domain.plan_workload().sample_count == 12
    with pytest.raises(ValueError, match="total projection samples"):
        XRaySession(domain).evaluate_projections(number_samples=666_667)


def test_xray_work_plan_counts_pairs_rows_figures_and_retained_numeric_bytes() -> None:
    """Work plans count pairs, rows, figures, and retained numeric bytes."""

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
    # The preliminary plan has no evaluated arrays, so it has no channel byte counts.
    assert plan.numeric_array_layout == ()
    assert plan.retained_numeric_bytes == 0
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
    retained_numeric_bytes = sum(
        projection.performance_deficit.nbytes + projection.physical_feasibility_deficit.nbytes
        for projection in session.projections
    )
    assert effective_plan.retained_numeric_bytes == retained_numeric_bytes


def test_xray_optimization_plan_preflights_schedule() -> None:
    """The optimization plan records the iterations, scheduled rows, and largest batch."""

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
    # The schedule gives 10 + 20 + 30 rows.
    assert plan.evaluation_count == 60
    assert plan.largest_batch_size == 30
    # An evaluation cap keeps the iteration limits and bounds the planned rows instead.
    capped = session.plan_optimization(
        BoxSsoOptions(
            maximum_exploration_iterations=2,
            maximum_consolidation_iterations=1,
            exploration_samples=(10, 20),
            consolidation_samples=30,
            maximum_function_evaluations=25,
        )
    )
    assert capped.iterations == 3
    assert capped.evaluation_count == 25


def test_domain_edits_require_refresh_before_export(tmp_path: Path) -> None:
    """Results computed under old bounds cannot be exported until a new evaluation."""
    domain = XRayDomain(_Deficits(), _unit_variables(), number_samples_per_plot=2)
    session = XRaySession(domain)
    session.evaluate_projections(rng=np.random.default_rng(1))
    domain.set_solution_box(Box([0.3, 0.3], [0.7, 0.7]))
    with pytest.raises(ValueError, match="stale"):
        session.export_results_table(tmp_path / "stale.csv")
    session.evaluate_projections(rng=np.random.default_rng(2))
    assert session.export_results_table(tmp_path / "fresh.csv").stat().st_size > 0


def test_public_compute_isolated_commit_rejects_changed_domain() -> None:
    """A computed result cannot be committed after a bound edit."""
    domain = _shifted_domain()
    session = XRaySession(domain)
    result = session.compute_projections(rng=np.random.default_rng(4))
    assert not session.projections
    domain.set_solution_box([[0.25, 0], [1, 1]])
    with pytest.raises(ValueError, match="stale"):
        session.commit_result(result)
    assert not session.projections


def test_same_domain_snapshot_can_commit_complete_evidence() -> None:
    """A result computed on an equal domain snapshot commits with its sample bindings."""
    domain = _shifted_domain()
    session = XRaySession(domain)
    result = XRaySession(domain.snapshot()).compute_projections()
    session.commit_result(result)
    assert session.projections
    np.testing.assert_allclose(
        session.projections[0].samples[:, :1],
        session.projections[0].evaluation_metadata.performance_measure,
        atol=1e-12,
    )


def test_different_domain_rebind_discards_old_samples_before_failure(tmp_path: Path) -> None:
    """Binding a new domain discards old projections before new model work can fail."""

    def failed_mapping(samples: FloatArray) -> Never:
        """Raise to simulate an unavailable replacement model."""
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
    """A sampler option change makes a result computed with the old options stale."""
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
    """Model inputs of equal value but different type make an uncommitted result stale."""
    model = _TypeDependentModel()
    session = XRaySession(_two_row_domain(model))
    if kind == "projection":
        result = session.compute_projections(rng=np.random.default_rng(3))
    else:
        result = session.compute_optimization(
            options=BoxSsoOptions(maximum_iterations=1, number_samples=2),
            rng=np.random.default_rng(3),
        )
    # True and 1 compare equal in Python but give opposite deficits in this model.
    model.mode = 1
    with pytest.raises(ValueError, match="stale"):
        session.commit_result(result)
    assert not session.projections
    assert session.optimization is None


def test_type_changed_model_inputs_invalidate_projection_and_optimization_exports(
    tmp_path: Path,
) -> None:
    """A type-only model input edit makes projection and optimization exports stale."""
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
    """A snapshot keeps a subclass evaluate override without certifying its inputs."""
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
    """A snapshot keeps a dictionary-subclass parameter, so its result stays current."""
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
    # The gain 2 reads as 20, so x = 0.25 and 0.75 give 5 and 15. A plain dictionary
    # copy would read 2, and the session would reject its own result as stale.
    assert_allclose(projection.evaluation_metadata.performance_measure, [[5.0], [15.0]], atol=1e-12)
    assert session.is_current("projection")


def test_declared_clone_preserves_frozen_response_after_source_edit() -> None:
    """A declared clone keeps the snapshot offset after the source model changes."""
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
    """Runtime counter and cache updates do not make declared results stale."""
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
    """A declared offset edit makes a computed result stale without a domain revision."""
    model = _ClonedEvaluator()
    domain = _offset_domain(model)
    session = XRaySession(domain)
    result = session.compute_projections(rng=np.random.default_rng(3))
    revision = domain.revision
    model.offset = 2
    # The domain revision cannot see edits inside the declared model inputs.
    assert domain.revision == revision
    with pytest.raises(ValueError, match="stale"):
        session.commit_result(result)
    assert not session.projections


def test_input_edit_during_evaluation_rejects_partial_evidence() -> None:
    """An evaluator that edits its declared inputs during evaluation cannot commit evidence."""

    class EditingEvaluator(_Evaluator):
        """Edit the declared offset after evaluating a batch."""

        def configuration_snapshot(self) -> tuple[Mapping[str, float], bool]:
            """Declare the offset as a complete input."""
            return {"offset": self.offset}, True

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Return the current offset response, then set the offset to 3."""
            result = super().evaluate(samples)
            self.offset = 3
            return result

    session = XRaySession(_offset_domain(EditingEvaluator()))
    with pytest.raises(ValueError, match="stale"):
        session.evaluate_projections(rng=np.random.default_rng(4))
    assert not session.projections


def test_missing_producing_record_is_separate_from_matching_unknown_state() -> None:
    """Absent producing inputs differ from accepted but unverifiable callback inputs."""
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
    """Archive and table exports detect model input edits outside the domain revision."""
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
    """A display color edit keeps projection and optimization exports current."""
    domain = _offset_domain(_Evaluator())
    session = XRaySession(domain)
    session.optimize(
        options=BoxSsoOptions(maximum_iterations=1, number_samples=2),
        rng=np.random.default_rng(9),
    )
    session.evaluate_projections(rng=np.random.default_rng(10))
    # Color changes no deficit, so the numerical declarations exclude it.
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
    """Table export fails for a session with no evaluated projections."""
    session = _xray_session()
    with pytest.raises(RuntimeError, match="evaluated projections"):
        session.export_results_table(tmp_path / "results.csv")


def test_export_results_table_writes_csv_with_classification(tmp_path: Path) -> None:
    """The CSV table keeps aligned columns and the classification of each sampled row."""
    session = _xray_session()
    projections = session.evaluate_projections(number_samples=15, rng=np.random.default_rng(5))
    path = session.export_results_table(tmp_path / "results.csv")
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.reader(stream))
    header, body = rows[0], rows[1:]
    assert {"x", "y", "deficit_radius", "classification", "is_physically_feasible"}.issubset(header)
    assert all(len(row) == len(header) for row in body)
    assert len(body) == 15
    expected_classification = ["Valid" if is_good else "Bad" for is_good in projections[0].is_good]
    assert [row[header.index("classification")] for row in body] == expected_classification
    assert set(row[header.index("classification")] for row in body) <= {"Valid", "Bad"}


def test_unnamed_deficit_csv_has_aligned_explicit_classifications(tmp_path: Path) -> None:
    """An unnamed evaluator exports full-width rows with separate physical feasibility."""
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
        assert row["is_valid"] == "False"
        assert row["classification"] == "PhysicallyInfeasible"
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
    """A formula-triggering first character, also after leading spaces, gains an apostrophe."""
    header = _export_header(tmp_path, name)
    assert f"'{name}" in header
    assert "deficit_+radius" in header


@pytest.mark.parametrize(
    "name", ["\u0394-response", "comma,value", 'quoted "value"', "line\nbreak", " ordinary"]
)
def test_export_header_keeps_ordinary_text_through_a_csv_round_trip(
    tmp_path: Path, name: str
) -> None:
    """Unicode, commas, quotes, line breaks, and leading spaces survive a CSV round trip."""
    assert name in _export_header(tmp_path, name)


def test_raw_measures_deficits_and_serializable_record_survive_export(tmp_path: Path) -> None:
    """CSV and NPZ exports keep raw measures, deficits, and an unverifiable provenance tag."""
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
        # The upper limit 0.5 gives the deficit (0.25 - 0.5) / 0.5 = -0.5.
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
    """The session record tags unsupported and oversized auxiliary values and stays JSON."""

    def mapping(samples: FloatArray) -> MappingResult:
        """Return the first coordinate with complex and oversized auxiliary metadata."""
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
    """The NPZ archive keeps projection names, samples, deficits, and violation indices."""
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


def test_uncompressed_archive_holds_the_same_members_as_the_compressed_one(tmp_path: Path) -> None:
    """An uncompressed archive holds the same members and values as the compressed one."""
    session = _xray_session()
    session.evaluate_projections(number_samples=25, rng=np.random.default_rng(2))
    compressed = session.export_npz(tmp_path / "compressed.npz")
    stored = session.export_npz(tmp_path / "stored.npz", compressed=False)
    with np.load(compressed) as packed, np.load(stored) as plain:
        assert set(packed.files) == set(plain.files)
        for name in packed.files:
            np.testing.assert_array_equal(plain[name], packed[name])


def test_export_npz_contains_optimization_data_after_optimize(tmp_path: Path) -> None:
    """The NPZ archive keeps the optimizer box, phase sequence, and purity history."""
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
    """A current projection CSV exports while a combined archive rejects stale optimization."""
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
    assert all(row["classification"] == "Valid" for row in rows)
    with pytest.raises(ValueError, match="stale optimization"):
        session.export_npz(tmp_path / "combined.npz")
    bounds = session.domain.solution_box.as_array()
    projection_samples = session.projections[0].samples.copy()
    session.discard_optimization()
    session.export_npz(tmp_path / "combined.npz")
    np.testing.assert_allclose(session.domain.solution_box.as_array(), bounds, atol=1e-12)
    np.testing.assert_allclose(session.projections[0].samples, projection_samples, atol=1e-12)


def test_archive_retains_effective_optimizer_inputs_completion_and_plans(tmp_path: Path) -> None:
    """The archive records executed optimizer options, completion, plans, and generator states."""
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
    # maximum_iterations=1 leaves both phase limits unset. The run executes 0
    # exploration and 1 consolidation iterations, and the records hold those limits.
    for effective in (native_options, record["optimization_effective_options"]):
        assert effective["maximum_exploration_iterations"] == 0
        assert effective["maximum_consolidation_iterations"] == 1
    assert completion["termination_reason"] == str(result.termination_reason)
    assert session.optimization_result is not None
    assert plan["evaluation_count"] == session.optimization_result.work_plan.evaluation_count
    assert record["optimization_initial_rng_state"]["bit_generator"] == "PCG64"
    assert record["projection_initial_rng_state"]["bit_generator"] == "PCG64"


def test_archive_records_resolved_projection_inputs_over_configured_defaults(
    tmp_path: Path,
) -> None:
    """The archive records the projection overrides that produced its rows, not the defaults."""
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


def test_reversed_input_edit_leaves_the_projections_current() -> None:
    """An edit followed by its reverse leaves the retained projections current."""
    domain = _offset_domain(lambda samples: np.zeros((len(samples), 1)))
    session = XRaySession(domain)
    session.evaluate_projections(rng=np.random.default_rng(3))
    assert session.is_current("projection")
    bounds = domain.solution_box.as_array()
    changed = bounds.copy()
    changed[1, 0] = 0.5
    domain.set_solution_box(changed)
    assert not session.is_current("projection")
    # Freshness compares input values, although the revision counts both assignments.
    domain.set_solution_box(bounds)
    assert session.is_current("projection")
    assert not session.result_configuration_status("projection")["inputs_changed"]


def test_transposed_pair_reuses_the_samples_of_its_pair() -> None:
    """With sample reuse on, a transposed pair shows its pair's samples without new rows."""
    rows: list[int] = []

    def measure(samples: np.ndarray) -> np.ndarray:
        """Count the evaluated rows and return a zero measure."""
        rows.append(len(samples))
        return np.zeros((len(samples), 1))

    domain = _offset_domain(measure)
    session = XRaySession(domain)
    pairs = ((0, 1), (1, 0))
    shared = session.compute_projections(rng=np.random.default_rng(3), pairs=pairs)
    first, second = shared.projections
    assert second.dimensions == (1, 0)
    # The pairs (a, b) and (b, a) sample one distribution, so only the axes swap.
    assert_allclose(
        second.samples, first.samples[:, ::-1] if first.samples_are_projected else first.samples
    )
    assert sum(rows) == shared.work_plan.evaluation_count == 2
    assert shared.work_plan.reused_pair_count == 1
    assert domain.desired_pairs == ((0, 1),)
    single = session.compute_projections(rng=np.random.default_rng(3))
    rearranged = session.rearranged_result(single, pairs)
    assert rearranged is not None
    assert [item.dimensions for item in rearranged.projections] == list(pairs)
    domain.reuse_transposed_pair_samples = False
    assert session.rearranged_result(single, pairs) is None
    rows.clear()
    separate = session.compute_projections(rng=np.random.default_rng(3), pairs=pairs)
    assert sum(rows) == separate.work_plan.evaluation_count == 4
    assert separate.work_plan.reused_pair_count == 0


def test_domain_batch_size_bounds_evaluator_calls_unless_the_call_overrides_it() -> None:
    """The domain batch size splits evaluator calls unless the call keyword overrides it."""
    calls: list[int] = []

    def measure(samples: FloatArray) -> FloatArray:
        """Record the rows of one call and return a zero measure."""
        calls.append(len(samples))
        return np.zeros((len(samples), 1))

    domain = XRayDomain(
        measure,
        _unit_variables(),
        (QuantityOfInterest("q", upper=1.0),),
        desired_pairs=((0, 1),),
        number_samples_per_plot=10,
        maximum_evaluation_batch_size=4,
    )
    session = XRaySession(domain)
    result = session.compute_projections(rng=0)
    # Ten rows in batches of at most 4 need ceil(10 / 4) = 3 calls.
    assert calls == [4, 4, 2]
    assert result.evaluation_options["maximum_evaluation_batch_size"] == 4
    calls.clear()
    result = session.compute_projections(rng=0, maximum_evaluation_batch_size=10)
    assert calls == [10]
    assert result.evaluation_options["maximum_evaluation_batch_size"] == 10


def test_sampling_options_without_a_sampler_fail_before_any_sample() -> None:
    """Sampler options without a sampler raise before the evaluator runs."""
    calls: list[int] = []

    def measure(samples: FloatArray) -> FloatArray:
        """Record the rows of one call and return a zero measure."""
        calls.append(len(samples))
        return np.zeros((len(samples), 1))

    domain = XRayDomain(
        measure,
        _unit_variables(),
        (QuantityOfInterest("q", upper=1.0),),
        desired_pairs=((0, 1),),
        number_samples_per_plot=4,
        sampling_options={"fraction": 0.2},
    )
    session = XRaySession(domain)
    # The default uniform draw takes no keywords. The domain accepts the option
    # because a caller may set the sampler later.
    with pytest.raises(ValueError, match="sampling_options requires sampling_method"):
        session.evaluate_projections(rng=0)
    assert calls == []
    domain.configure(sampling_options={})
    projections = session.evaluate_projections(rng=0)
    assert [item.dimensions for item in projections] == [(0, 1)]
