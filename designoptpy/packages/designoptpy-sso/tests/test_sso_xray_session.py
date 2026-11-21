# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Test Box X-Ray sessions: projection evaluation, result freshness, and exports.

A session evaluates projections for the current domain and retains the results with a record of
the inputs that produced them. A result is stale when those inputs change. Stale results cannot
be committed or exported.
"""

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
    """Evaluate squared distance against the squared-radius requirement 0.5.

    The disk has radius sqrt(0.5). Nonpositive deficits satisfy its performance requirement.
    An empty physical-deficit matrix means that no physical requirements were supplied.
    """

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Subtract the squared-radius limit from each sample's squared distance.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance shape (n, 1) containing sum(samples**2) - 0.5 and
            physical shape (n, 0).

        Notes
        -----
        The deficit is sum(samples**2) - 0.5. A nonpositive result satisfies the
        squared-distance limit 0.5 in any input dimension.
        """
        deficit = (np.sum(samples**2, axis=1) - 0.5)[:, None]
        return DesignEvaluation(deficit, np.empty((samples.shape[0], 0)))


class _Deficits:
    """Return good performance together with a physical violation."""

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Create aligned constant deficit columns.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance column -1 and physical column +1, each with one entry
            per sample row.

        Notes
        -----
        Performance deficit -1 is satisfied; physical deficit +1 is violated, so no row is
        jointly feasible.
        """
        return DesignEvaluation(-np.ones((len(samples), 1)), np.ones((len(samples), 1)))


def _unit_variables(count: int = 2) -> tuple[DesignVariable, ...]:
    """Construct independent unit-interval variables with a smaller initial box.

    Parameters
    ----------
    count : int
        Number of independent unit-interval variables to construct; a nonnegative integer.
        Default: 2.

    Returns
    -------
    tuple[DesignVariable, ...]
        Construct independent unit-interval variables with a smaller initial box.

    Notes
    -----
    Each domain interval is [0, 1] and each initial solution interval is [0.25, 0.75]. The
    caller supplies a nonnegative count.
    """
    return tuple(DesignVariable(f"x{i}", 0.0, 1.0, 0.25, 0.75) for i in range(count))


def _variables() -> tuple[DesignVariable, ...]:
    """Return two bounded design variables with distinct display metadata.

    No inputs.

    Returns
    -------
    tuple[DesignVariable, ...]
        Two bounded design variables with distinct display metadata.

    Notes
    -----
    The x domain is [0, 10] and the y domain is [-1, 1]. Their unequal spans expose
    coordinate-order errors.
    """
    return (
        DesignVariable("x", 0, 10, 2, 8, description="first", unit="m"),
        DesignVariable("y", -1, 1, -0.5, 0.5, display_name="Y"),
    )


def _xray_session() -> XRaySession:
    """Build an unevaluated two-variable session for the squared-radius requirement.

    No inputs.

    Returns
    -------
    XRaySession
        An unevaluated two-variable session for the squared-radius requirement.

    Notes
    -----
    The design domain is [-1, 1] squared and the initial solution box is [-0.2, 0.2] squared. No
    projections are evaluated.
    """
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
    """Return two literal unit-box rows so the first coordinate controls each response type.

    Parameters
    ----------
    box : Box
        Box that defines the coordinate bounds of the requested samples. Ignored by this
        controlled callback.
    count : int
        Requested sample count, a nonnegative integer. Ignored by this controlled callback.
    rng : np.random.Generator
        Local NumPy random generator supplied by the caller. Ignored by this controlled
        callback.

    Returns
    -------
    ndarray of float
        Literal matrix [[0.25, 0.25], [0.75, 0.75]], of shape (2, 2).

    Notes
    -----
    This two-row callback is valid only for requests of two two-coordinate rows. It ignores
    bounds, count, and generator by design.
    """
    return np.array([[0.25, 0.25], [0.75, 0.75]])


def _two_row_domain(
    evaluator: DesignEvaluator | Callable[..., ArrayLike | DesignEvaluation], **options: object
) -> XRayDomain:
    """Build a two-row, two-variable model with one declared quantity.

    Parameters
    ----------
    evaluator : DesignEvaluator | Callable[..., ArrayLike | DesignEvaluation]
        Raw mapping or normalized evaluator used to construct the controlled domain.
    **options : object
        Additional XRayDomain constructor options, such as the sampler and its scoped options.

    Returns
    -------
    XRayDomain
        A two-row, two-variable model with one declared quantity.

    Notes
    -----
    Both variable domains are [0, 1]; the single quantity has upper limit 0.5. Other options
    pass directly to XRayDomain.
    """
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
        """Store the element type for the second controlled sample row.

        Parameters
        ----------
        later_dtype : str
            NumPy element-type name used after the first controlled batch.

        Returns
        -------
        None
            No return value.
        """
        self.later_dtype = later_dtype

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Preserve one raw channel while changing its type between one-row batches.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance column -1, no physical columns, and a
            performance_measure column containing 2**53 + 1 in the selected dtype.

        Notes
        -----
        The performance_measure metadata contains 2**53 + 1. The first coordinate selects int64
        below 0.5 and the configured dtype otherwise. Batches must stay within one side of that
        boundary.
        """
        dtype = "int64" if samples[0, 0] < 0.5 else self.later_dtype
        return DesignEvaluation(
            np.full((len(samples), 1), -1.0),
            np.empty((len(samples), 0)),
            {"performance_measure": np.full((len(samples), 1), 2**53 + 1, dtype=dtype)},
        )


class _TypeDependentModel:
    """Declare a numeric input whose concrete type changes the scientific response."""

    def __init__(self) -> None:
        """Start with a Boolean mode that emits deficit -1.

        No explicit arguments.

        Returns
        -------
        None
            No return value.
        """
        self.mode: bool | int = True

    def configuration_snapshot(self) -> tuple[Mapping[str, bool | int], bool]:
        """Declare the mode value and type as complete model inputs.

        No explicit arguments.

        Returns
        -------
        tuple of (mapping, bool)
            Declared model input mapping and a Boolean that states whether the declaration is
            complete for this exact model class.

        Notes
        -----
        True and integer one compare equal but produce different deficits, so scientific input
        comparison must retain concrete types.
        """
        return {"mode": self.mode}, True

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Emit deficit -1 for a Boolean mode and +1 for an integer mode.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with one performance deficit per row: -1 for Boolean mode and +1 for
            integer mode. The physical matrix has zero columns.

        Notes
        -----
        Only the concrete mode type matters: bool gives -1 and int gives +1. Physical
        requirements are absent.
        """
        value = -1.0 if type(self.mode) is bool else 1.0
        return DesignEvaluation(np.full((len(samples), 1), value), np.empty((len(samples), 0)))


class _Evaluator:
    """Declare one offset while keeping counted work and cache as runtime state."""

    def __init__(self, offset: float = -1) -> None:
        """Store a response offset and initialize runtime evidence.

        Parameters
        ----------
        offset : float
            Controlled response value or unit-box translation, as described in the behavior.
            Default: -1.

        Returns
        -------
        None
            No return value.
        """
        self.offset = offset
        self.count = 0
        self.cache: np.ndarray | None = None

    def configuration_snapshot(self) -> tuple[Mapping[str, float], bool]:
        """Declare the only result-affecting input.

        No explicit arguments.

        Returns
        -------
        tuple of (mapping, bool)
            Declared model input mapping and a Boolean that states whether the declaration is
            complete for this exact model class.

        Notes
        -----
        The offset affects deficits; the counter and cached samples record runtime work only.
        Completeness is declared for the exact base class.
        """
        return {"offset": self.offset}, type(self) is _Evaluator

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return a literal offset deficit and update runtime evidence.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance shape (n, 1) filled with the stored offset and physical
            shape (n, 0).

        Notes
        -----
        The callback increments its own row count and copies the latest sample batch. Those
        runtime changes do not alter its declared offset.
        """
        self.count += len(samples)
        self.cache = samples.copy()
        return DesignEvaluation(
            np.full((len(samples), 1), self.offset), np.empty((len(samples), 0))
        )


class _ClonedEvaluator(_Evaluator):
    """Provide independently configured offset copies."""

    def configuration_snapshot(self) -> tuple[Mapping[str, float], bool]:
        """Declare the offset for this exact cloneable model.

        No explicit arguments.

        Returns
        -------
        tuple of (mapping, bool)
            Declared model input mapping and a Boolean that states whether the declaration is
            complete for this exact model class.

        Notes
        -----
        Only this exact class declares complete cloneable inputs. Unknown subclasses must not
        inherit a false completeness certificate.
        """
        return {"offset": self.offset}, type(self) is _ClonedEvaluator

    def clone_configuration(self) -> _ClonedEvaluator:
        """Return an independent offset model with fresh runtime evidence.

        No explicit arguments.

        Returns
        -------
        _ClonedEvaluator
            An independent offset model with fresh runtime evidence.

        Notes
        -----
        A fresh evaluator copies only the offset, leaving counters and cache independent of the
        source model.
        """
        return _ClonedEvaluator(self.offset)


class _OverrideEvaluator(MappingEvaluator):
    """Override mapped evaluation without providing a subclass clone."""

    def evaluate(self, samples: FloatArray) -> DesignEvaluation:
        """Return literal deficit -7 instead of the inherited mapping response.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance shape (n, 1) filled with -7 and physical shape (n, 0).

        Notes
        -----
        This deliberate subclass override returns -7 independently of the inherited raw mapping,
        exposing unsafe base-class cloning.
        """
        return DesignEvaluation(np.full((len(samples), 1), -7.0), np.empty((len(samples), 0)))


def _offset_domain(
    evaluator: DesignEvaluator | Callable[..., ArrayLike | DesignEvaluation],
) -> XRayDomain:
    """Declare a two-variable unit box and two-row projection workload.

    Parameters
    ----------
    evaluator : DesignEvaluator | Callable[..., ArrayLike | DesignEvaluation]
        Raw mapping or normalized evaluator used to construct the controlled domain.

    Returns
    -------
    XRayDomain
        Declare a two-variable unit box and two-row projection workload.

    Notes
    -----
    The two variable domains and solution intervals are [0, 1]. The quantity upper limit is one
    and projection work has two rows.
    """
    return XRayDomain(
        evaluator,
        (DesignVariable("x", 0, 1, 0, 1), DesignVariable("y", 0, 1, 0, 1)),
        (QuantityOfInterest("q", upper=1),),
        number_samples_per_plot=2,
    )


def _constant_measure_domain(**options: object) -> XRayDomain:
    """Build a controlled small raw-measure domain.

    Parameters
    ----------
    **options : object
        Additional XRayDomain constructor options, including scoped deficit-conversion policies
        and physical limits.

    Returns
    -------
    XRayDomain
        A controlled small raw-measure domain.

    Notes
    -----
    The raw measure is always 0.25 against an upper limit 0.5. The two solution intervals are
    [0.2, 0.8].
    """
    return XRayDomain(
        lambda samples: np.full((len(samples), 1), 0.25),
        (DesignVariable("x", 0, 1, 0.2, 0.8), DesignVariable("y", 0, 1, 0.2, 0.8)),
        (QuantityOfInterest("q", upper=0.5),),
        number_samples_per_plot=2,
        **options,
    )


def _shifted_domain(offset: float = 0) -> XRayDomain:
    """Build a two-variable raw-measure model in a shifted unit box.

    Parameters
    ----------
    offset : float
        Controlled response value or unit-box translation, as described in the behavior.
        Default: 0.

    Returns
    -------
    XRayDomain
        A two-variable raw-measure model in a shifted unit box.

    Notes
    -----
    Both intervals are [offset, offset + 1]. The raw response equals the first coordinate,
    exposing stale domain bindings.
    """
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
        """Return one finite mean prediction per design row.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        ndarray of float
            Finite coordinate means as a matrix of shape (n, 1), with one prediction per input
            row.

        Notes
        -----
        The arithmetic mean provides one scalar prediction per row; trusted-range rejection
        belongs to the evaluator adapter.
        """
        return np.mean(samples, axis=1, keepdims=True)


def test_session_honors_sampling_method_options_and_resets_runtime() -> None:
    """Sample the selected pair from design-space bounds and reset model-dependent runtime state.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Bounds [0, 10] and [-1, 1] give coordinates 2.5 and -0.5 at fraction 0.25. These samples use
    the full design space rather than the narrower solution box.

    Regression: Preserve scoped sampler options and clear model-dependent session state on reset.
    """
    calls: list[tuple[int, float]] = []

    def midpoint_sampler(
        box: Box,
        count: int,
        _rng: np.random.Generator,
        *,
        fraction: float,
    ) -> FloatArray:
        """Repeat a configured fractional position in the supplied box and record the call.

        Parameters
        ----------
        box : Box
            Box that defines the coordinate bounds of the requested samples.
        count : int
            Requested sample count, a nonnegative integer.
        _rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.
        fraction : float
            Relative position within each box interval, between zero and one in this fixture.

        Returns
        -------
        ndarray of float
            Matrix of shape (count, box.dimension) repeating box.lower + fraction * box.lengths.

        Notes
        -----
        Projection coordinates span design-space bounds; resetting retains the user's save
        directory.
        """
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Every design interval is [0, 1] and every solution interval is [0.25, 0.75]. Among 200
    uniform rows per pair, some pair coordinates fall outside the solution box, so the pair
    spans the design space. The remaining coordinate never leaves the solution box. This is the
    defining sampling rule of a Box X-Ray projection.

    Regression: Prevent projection sampling from freeing coordinates outside the selected pair.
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Both raw measures equal 2 and exceed their upper limit 1 by the same amount. The worst
    criterion would therefore select the first quantity in every row. The seeded random
    criterion selects each quantity for some of the 40 rows. The result records the
    criterion it used.

    Regression: Prevent the random marker policy from always selecting the first tied violation.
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
    """Complex samples cannot become accepted real designs, including zero imaginary parts.

    Parameters
    ----------
    imaginary : int
        Imaginary component magnitude: zero or ten.
    object_array : bool
        Whether the deliberately complex sampler uses an object array rather than a complex
        dtype.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Even zero-imaginary complex values violate the sampler's real-valued input contract.

    Regression: Prevent complex proposals from losing their imaginary type during real conversion.
    """

    def sampler(
        box: Box, count: int, rng: np.random.Generator
    ) -> NDArray[np.complex128] | NDArray[np.object_]:
        """Return a controlled complex numeric or object array within the apparent real bounds.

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
        ndarray of complex128 or object
            A controlled complex numeric or object array within the apparent real bounds.

        Notes
        -----
        Even zero-imaginary complex values violate the sampler's real-valued input contract.
        """
        return np.full(
            (count, box.dimension), 0.5 + imaginary * 1j, dtype=object if object_array else complex
        )

    session = XRaySession(_two_row_domain(lambda samples: samples[:, :1], sampling_method=sampler))
    with pytest.raises(ValueError, match="sampling_method"):
        session.evaluate_projections()
    assert session.projection_result is None


def test_xray_projection_evaluation_is_cancellable_and_transactional() -> None:
    """Cancellation between pairs preserves prior results and reports progress.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Progress occurs after a completed pair; cancellation aborts the uncommitted multi-pair
    result.

    Regression: Prevent cancelled projection work from replacing previously accepted evidence.
    """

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
        """Record completed projection pairs and request cancellation before the next pair.

        Parameters
        ----------
        completed : int
            Number of fully evaluated projection pairs in the current request.
        total : int
            Total number of projection pairs in the current operation.

        Returns
        -------
        None
            No return value.

        Notes
        -----
        Progress occurs after a completed pair; cancellation aborts the uncommitted multi-pair
        result.
        """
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
    """Disabling a declared deficit quantity of interest (QOI) changes actual performance labels.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Activation masking applies to object evaluators as well as raw function mappings.

    Regression: Prevent inactive declared requirements from keeping normalized evaluator rows bad.
    """

    class Violating:
        """Supply already normalized positive performance deficits."""

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Return one violated performance column.

            Parameters
            ----------
            samples : ndarray of float
                Finite real design matrix with one row per sample and one column per coordinate.

            Returns
            -------
            DesignEvaluation
                Evaluation with performance shape (n, 1) filled with +1 and physical shape (n,
                0).

            Notes
            -----
            Activation masking applies to object evaluators as well as raw function mappings.
            """
            return DesignEvaluation(np.ones((len(samples), 1)), np.empty((len(samples), 0)))

    domain = XRayDomain(
        Violating(), _unit_variables(), (QuantityOfInterest("q"),), number_samples_per_plot=2
    )
    session = XRaySession(domain)
    assert not np.any(session.evaluate_projections()[0].is_good)
    domain.set_quantities_of_interest([replace(domain.quantities_of_interest[0], active=False)])
    assert np.all(session.evaluate_projections()[0].is_good)


def test_inactive_quantity_keeps_its_raw_margin_in_session_projections() -> None:
    """A disabled quantity with deficit 2 keeps the margin 2 while every row stays good.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Activation is a labeling decision: it decides the labels and the violation indices, and the
    record keeps the evaluator's deficit and the activation mask for inspection.

    Regression: Prevent requirement masking from erasing raw deficits or creating violation indices.
    """

    class Violating:
        """Return the normalized deficit 2 for the first quantity and -0.5 for the second."""

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Repeat the two controlled deficits for every row.

            Parameters
            ----------
            samples : ndarray of float
                Finite real design matrix with one row per sample and one column per coordinate.

            Returns
            -------
            DesignEvaluation
                Evaluation whose performance matrix repeats [2, -0.5] for each input row. The
                physical matrix has zero columns.

            Notes
            -----
            Activation affects classification while the record retains original margins and the
            activation mask.
            """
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
    """The quantity-mask adapter adds no model rows, so a cap equal to the batch admits it.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Only actual model evaluations consume the four-row operation budget.

    Regression: Prevent a requirement-mask adapter from double-counting underlying model rows.
    """

    class CountingModel:
        """Return one satisfied performance deficit per row and count the evaluated rows."""

        def __init__(self) -> None:
            """Initialize the actual evaluated-row counter to zero.

            No explicit arguments.

            Returns
            -------
            None
                No return value.

            Notes
            -----
            Only actual model evaluations consume the four-row operation budget.
            """
            self.rows = 0

        def configuration_snapshot(self) -> tuple[Mapping[str, int], bool]:
            """Exclude the row counter from the scientific inputs.

            No explicit arguments.

            Returns
            -------
            tuple of (mapping, bool)
                Declared model input mapping and a Boolean that states whether the declaration
                is complete for this exact model class.

            Notes
            -----
            Only actual model evaluations consume the four-row operation budget.
            """
            return {}, True

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Count the rows and return satisfied deficits without physical requirements.

            Parameters
            ----------
            samples : ndarray of float
                Finite real design matrix with one row per sample and one column per coordinate.

            Returns
            -------
            DesignEvaluation
                Evaluation with performance shape (n, 1) filled with -1 and physical shape (n,
                0).

            Notes
            -----
            Only actual model evaluations consume the four-row operation budget.
            """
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
    """An inactive ordinary requirement cannot erase rejected-row evidence in session results.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Positive infinity marks model rejection independently of ordinary requirement activation.

    Regression: Inactive requirements hiding explicit model rejection in results or archives.
    """

    class MixedEvaluator:
        """Return a finite deficit first and an explicitly rejected second row."""

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Produce a controlled mixed batch whose rows remain associated with their samples.

            Parameters
            ----------
            samples : ndarray of float
                Finite real design matrix with one row per sample and one column per coordinate.

            Returns
            -------
            DesignEvaluation
                Two-row performance column [0.2, positive infinity] and no physical columns.
                This callback requires a two-row batch.

            Notes
            -----
            Positive infinity marks model rejection independently of ordinary requirement
            activation.
            """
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
    """An out-of-range high-fidelity surrogate row is model rejected, not a QOI violation.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A prediction outside the trusted box lacks usable model evidence and has a separate
    rejection label.

    Regression: An untrusted surrogate row being reported as an ordinary quantity violation.
    """
    high = FastForwardEvaluator(
        performance_model=_MeanPredictor(),
        performance_upper=0.5,
        performance_trusted_range=np.array([[0.2, 0.2], [0.6, 0.6]]),
    )

    def low(samples: FloatArray) -> DesignEvaluation:
        """Return the exact mean deficit.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        DesignEvaluation
            Evaluation with performance shape (n, 1) equal to each coordinate mean minus 0.5,
            and physical shape (n, 0).

        Notes
        -----
        A prediction outside the trusted box lacks usable model evidence and has a separate
        rejection label.
        """
        return DesignEvaluation(
            np.mean(samples, axis=1, keepdims=True) - 0.5, np.empty((len(samples), 0))
        )

    def rows(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Return inside-good, outside-range, and inside-violating designs.

        Parameters
        ----------
        box : Box
            Box that defines the coordinate bounds of the requested samples. Ignored by this
            controlled callback.
        count : int
            Requested sample count, a nonnegative integer. Ignored by this controlled callback.
        rng : np.random.Generator
            Local NumPy random generator supplied by the caller. Ignored by this controlled
            callback.

        Returns
        -------
        ndarray of float
            Literal matrix [[0.3, 0.3], [0.9, 0.9], [0.5, 0.55]], of shape (3, 2).

        Notes
        -----
        A prediction outside the trusted box lacks usable model evidence and has a separate
        rejection label.
        """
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
    """Equal byte sizes do not make signed integers, unsigned integers, and floats compatible.

    Parameters
    ----------
    later_dtype : str
        NumPy element-type name used after the first controlled batch.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Signed integers, unsigned integers, and floats have different value semantics despite equal
    storage widths.

    Regression: Prevent mixed raw numeric types from passing a byte-width-only schema check.
    """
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
    """General projections reject type changes before concatenation can lose integer precision.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Exact element-type agreement avoids implicit float promotion of integers above 2**53.

    Regression: Raw integer precision loss when general projections concatenate unlike batch types.
    """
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
    """Single-batch pairs must share the exact type schema as well as each pair's own batches.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A session's retained numeric array layout applies to every pair, including single-batch
    pairs.

    Regression: Prevent incompatible raw schemas from being accepted across projection pairs.
    """

    def quarter_point(box: Box, count: int, rng: np.random.Generator) -> FloatArray:
        """Choose a quarter-point inside each requested box with no random draws.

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
            Matrix of shape (count, box.dimension) repeating box.lower + 0.25 * box.lengths.

        Notes
        -----
        A session's retained numeric array layout applies to every pair, including
        single-batch pairs.
        """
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
    """Homogeneous int64 evidence retains a value that float64 cannot represent exactly.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The integer 2**53 + 1 is exactly representable in int64 but not in float64.

    Regression: Homogeneous int64 evidence being converted through lossy float64 storage.
    """

    class IntegerRaw:
        """Provide normalized deficits with an independently typed raw metadata channel."""

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Return a chosen integer and a literal acceptable normalized deficit.

            Parameters
            ----------
            samples : ndarray of float
                Finite real design matrix with one row per sample and one column per coordinate.

            Returns
            -------
            DesignEvaluation
                Evaluation with performance column -1, no physical columns, and an int64
                performance_measure column containing 2**53 + 1.

            Notes
            -----
            The integer 2**53 + 1 is exactly representable in int64 but not in float64.
            """
            return DesignEvaluation(
                np.full((len(samples), 1), -1.0),
                np.empty((len(samples), 0)),
                {"performance_measure": np.full((len(samples), 1), 2**53 + 1, dtype=np.int64)},
            )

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
    """Later configured function-buffer changes cannot rewrite retained raw measure evidence.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The session must copy recognized numeric evidence before the callback owner mutates it.

    Regression: Prevent callback buffer reuse from rewriting retained raw measurements.
    """
    source = np.array([[0.2], [0.4]])

    class RawBuffer:
        """Return valid deficits with an otherwise caller-supplied raw metadata buffer."""

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Associate the controlled raw buffer with this two-row sample batch.

            Parameters
            ----------
            samples : ndarray of float
                Finite real design matrix with one row per sample and one column per coordinate.

            Returns
            -------
            DesignEvaluation
                Evaluation with performance column -1, no physical columns, and the captured
                two-row source array as performance_measure metadata.

            Notes
            -----
            The session must copy recognized numeric evidence before the callback owner mutates
            it.
            """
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
    """Three pairs of 666,667 samples, 2,000,001 in total, fail before any evaluator row.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The total of 2,000,000 samples is the one admission rule, and the projection request applies
    it. The domain accepts the larger configuration. One pair of 1,000,000 samples lies
    within the rule, although it is far above the former per-plot cap of 250,000.

    Regression: Reject oversized total projection work before evaluation, without a per-plot cap.
    """

    def reject_submission(samples: FloatArray) -> Never:
        """Fail loudly if rejected projection work reaches the supplied function or object.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.
            Ignored by this controlled callback.

        Returns
        -------
        Never
            No normal return; this controlled failure always raises the exception described
            below.

        Raises
        ------
        pytest.fail.Exception
            Always raised when this deliberately failing callback is invoked.

        Notes
        -----
        Admission limits total rows across all selected pairs before any evaluation starts.
        """
        pytest.fail("preflight submitted evaluator rows")

    variables = (
        DesignVariable("x", -1, 1, -0.2, 0.2),
        DesignVariable("y", -1, 1, -0.2, 0.2),
        DesignVariable("z", -1, 1, -0.2, 0.2),
    )
    single = XRayDomain(
        reject_submission, variables, desired_pairs=((0, 1),), number_samples_per_plot=1_000_000
    )
    assert single.plan_workload().sample_count == 1_000_000
    domain = XRayDomain(reject_submission, variables, number_samples_per_plot=666_667)
    assert domain.number_samples_per_plot == 666_667
    with pytest.raises(ValueError, match="total projection samples"):
        XRaySession(domain).evaluate_projections()

    domain.configure(number_samples_per_plot=4)
    assert domain.plan_workload().sample_count == 12
    with pytest.raises(ValueError, match="total projection samples"):
        XRaySession(domain).evaluate_projections(number_samples=666_667)


def test_xray_work_plan_counts_pairs_rows_figures_and_retained_numeric_bytes() -> None:
    """Initial and effective plans count the same work; the effective plan adds the channels.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The effective plan obtains channel byte counts from evaluated arrays; the preliminary plan
    has no channel evidence.

    Regression: Prevent work plans from miscounting rows, figures, or retained deficit storage.
    """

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
    """The plan records the iteration limits, the scheduled rows, and the largest batch.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The schedule contributes 10 + 20 + 30 rows; a row budget caps that total independently of
    three iterations.

    Regression: Keep planned rows and batch maxima independent of phase iteration limits.
    """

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
    """Retained samples cannot be exported under different bounds.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A fresh projection evaluation binds new evidence to the updated numerical domain.

    Regression: Prevent results computed under old bounds from being exported as current.
    """
    domain = XRayDomain(_Deficits(), _unit_variables(), number_samples_per_plot=2)
    session = XRaySession(domain)
    session.evaluate_projections(rng=np.random.default_rng(1))
    domain.set_solution_box(Box([0.3, 0.3], [0.7, 0.7]))
    with pytest.raises(ValueError, match="stale"):
        session.export_results_table(tmp_path / "stale.csv")
    session.evaluate_projections(rng=np.random.default_rng(2))
    assert session.export_results_table(tmp_path / "fresh.csv").stat().st_size > 0


def test_public_compute_isolated_commit_rejects_changed_domain() -> None:
    """A completed computation cannot be committed after an accepted bound edit.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Compute retains evidence separately; commit validates its producing configuration against
    current inputs.

    Regression: Prevent a completed isolated computation from committing after a domain edit.
    """
    domain = _shifted_domain()
    session = XRaySession(domain)
    result = session.compute_projections(rng=np.random.default_rng(4))
    assert not session.projections
    domain.set_solution_box([[0.25, 0], [1, 1]])
    with pytest.raises(ValueError, match="stale"):
        session.commit_result(result)
    assert not session.projections


def test_same_domain_snapshot_can_commit_complete_evidence() -> None:
    """An independently computed public result retains its originating binding.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Equivalent producing inputs preserve binding even when computation uses a separate session
    snapshot.

    Regression: Accept matching snapshots without losing sample-response associations.
    """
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
    """Equal revisions cannot relabel old sample evidence from a new domain.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A new domain identity invalidates old projections before new model work can fail.

    Regression: Discard old evidence on domain rebinding even when revisions match.
    """

    def failed_mapping(samples: FloatArray) -> Never:
        """Simulate an unavailable new-domain model.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.
            Ignored by this controlled callback.

        Returns
        -------
        Never
            No normal return; this controlled failure always raises the exception described
            below.

        Raises
        ------
        RuntimeError
            Always raised when this deliberately failing callback is invoked.

        Notes
        -----
        A new domain identity invalidates old projections before new model work can fail.
        """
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
    """Validated replacement invalidates a computation built from the old inputs.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The producing configuration includes scoped sampling options as well as variable bounds.

    Regression: Prevent computations from committing after their sampler configuration changes.
    """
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
    """Equal Python scalar values with different scientific meaning cannot commit old results.

    Parameters
    ----------
    kind : str
        Result group to compute: projection or optimization.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    True and 1 compare equal in Python but produce opposite deficits in this declared model.

    Regression: Prevent equal-valued inputs of different concrete types from accepting old results.
    """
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
    """Type-aware input descriptions survive result snapshots and protect both export groups.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Type-aware input snapshots must survive both result groups and archive freshness checks.

    Regression: Stale projection or optimizer exports after a type-only scientific input edit.
    """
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
    """An inherited evaluator clone cannot downgrade custom evaluation to its base model.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A subclass without a complete clone declaration keeps its override and remains unverifiable.

    Regression: Keep custom evaluation overrides without falsely certifying inherited clones.
    """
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
        """Return the stored gain multiplied by ten.

        Parameters
        ----------
        key : str
            Stored gain name to read through the dictionary subclass.

        Returns
        -------
        float
            The stored gain multiplied by ten.

        Notes
        -----
        The stored gain and its observed response differ by a factor of ten, making
        dictionary-subclass preservation observable.
        """
        return 10.0 * super().__getitem__(key)


def test_dictionary_subclass_parameters_keep_their_response_and_freshness() -> None:
    """The isolated domain copy keeps a dictionary-subclass parameter, so its result commits.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The stored gain 2 reads as 20 through the subclass, so the rows x = 0.25 and 0.75 have the
    measures 5 and 15. A copy rebuilt as a plain dictionary would read 2. Its input record
    would then differ from the live inputs, and the session would reject its own result as stale.

    Regression: Domain snapshots flattening parameter subclasses and changing their model response.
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
    assert_allclose(projection.evaluation_metadata.performance_measure, [[5.0], [15.0]], atol=1e-12)
    assert session.is_current("projection")


def test_declared_clone_preserves_frozen_response_after_source_edit() -> None:
    """Independent model input copies preserve the offset accepted at snapshot time.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The clone stores the offset accepted at snapshot time, with independent runtime state.

    Regression: Prevent source-model edits from changing a declared independent configuration clone.
    """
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
    """A model's own counted evaluations do not invalidate its declared configuration.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    A complete configuration declaration excludes runtime-only fields from input comparison.

    Regression: Evaluator counters and caches making scientifically unchanged results stale.
    """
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
    """Changing a declared offset makes an already computed result obsolete.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The domain revision alone cannot detect changes inside the evaluator's declared input state.

    Regression: Prevent direct declared-model edits from bypassing result freshness checks.
    """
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
    """A declared input changed by evaluation cannot become an accepted producing record.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Producing inputs must match after evaluation as well as before it starts.

    Regression: Prevent an evaluator from accepting evidence after changing its own declared inputs.
    """

    class EditingEvaluator(_Evaluator):
        """Edit the declared offset after evaluating a batch."""

        def configuration_snapshot(self) -> tuple[Mapping[str, float], bool]:
            """Declare this controlled evaluator's input.

            No explicit arguments.

            Returns
            -------
            tuple of (mapping, bool)
                Declared model input mapping and a Boolean that states whether the declaration
                is complete for this exact model class.

            Notes
            -----
            Producing inputs must match after evaluation as well as before it starts.
            """
            return {"offset": self.offset}, True

        def evaluate(self, samples: FloatArray) -> DesignEvaluation:
            """Return the previous response and then edit its input.

            Parameters
            ----------
            samples : ndarray of float
                Finite real design matrix with one row per sample and one column per coordinate.

            Returns
            -------
            DesignEvaluation
                Evaluation from the previous offset, with one performance column and no physical
                columns. The stored offset becomes three before this result returns.

            Notes
            -----
            Producing inputs must match after evaluation as well as before it starts.
            """
            result = super().evaluate(samples)
            self.offset = 3
            return result

    session = XRaySession(_offset_domain(EditingEvaluator()))
    with pytest.raises(ValueError, match="stale"):
        session.evaluate_projections(rng=np.random.default_rng(4))
    assert not session.projections


def test_missing_producing_record_is_separate_from_matching_unknown_state() -> None:
    """Unknown callbacks with accepted evidence differ from absent producing evidence.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Availability, input agreement, and complete provenance are distinct result-status facts.

    Regression: Absent evidence being confused with accepted but unverifiable callback evidence.
    """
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
    """Both archive and table exports detect edits hidden from the domain revision.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Freshness compares current declared inputs with the retained producing record at export
    time.

    Regression: Prevent exports from overlooking scientific input edits outside the domain revision.
    """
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

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Compute a small accepted box and sample its projections. Export both after a color edit.
    Numerical declarations exclude color because it changes no deficits.

    Regression: Prevent display-color changes from invalidating current numerical result groups.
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
    """Reject table export from a session with no evaluated projections.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An empty session has no sample rows or classifications to serialize.

    Regression: A projection table being exported before any projection evidence exists.
    """
    session = _xray_session()
    with pytest.raises(RuntimeError, match="evaluated projections"):
        session.export_results_table(tmp_path / "results.csv")


def test_export_results_table_writes_csv_with_classification(tmp_path: Path) -> None:
    """Export fifteen sampled rows with aligned columns and their original classifications.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Each exported row must retain the classification of its corresponding sampled design.

    Regression: Keep exported CSV columns and classifications aligned with sampled rows.
    """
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
    """An unnamed evaluator exports full-width rows and physical feasibility.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Performance acceptance and physical feasibility are independent; their conjunction is false
    for this fixture.

    Regression: Unnamed requirement columns misaligning rows or hiding physical infeasibility.
    """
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
    """Export a two-row projection table and return its header cells.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.
    variable_name : str
        Controlled first-variable name that becomes a CSV header cell.

    Returns
    -------
    list[str]
        Export a two-row projection table and return its header cells.

    Notes
    -----
    Two projection rows are written under tmp_path. CSV parsing checks header text independently
    of delimiter quoting.
    """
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

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.
    name : str
        Exported header text supplied by the parameterized case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The apostrophe marks spreadsheet text, so a spreadsheet does not evaluate the header cell.

    Regression: Prevent spreadsheet formula execution through dangerous exported header prefixes.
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
    """Unicode, commas, quotes, line breaks, and leading spaces stay unchanged.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.
    name : str
        Exported header text supplied by the parameterized case.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    CSV quoting must preserve Unicode, delimiters, quotes, line breaks, and safe leading spaces.

    Regression: Prevent CSV header protection from changing ordinary text or breaking quoted fields.
    """
    assert name in _export_header(tmp_path, name)


def test_raw_measures_deficits_and_serializable_record_survive_export(tmp_path: Path) -> None:
    """Archive and comma-separated values (CSV) retain raw measures, normalized deficits and
    unavailable recorded inputs and source.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    An upper limit of 0.5 converts measure 0.25 to deficit -0.5; hidden callback state remains
    unverifiable.

    Regression: Keep raw measures, deficits, and truthful provenance in CSV and NPZ exports.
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

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Explicit state tags distinguish unverifiable objects from data omitted by a resource limit.

    Regression: Tag unsupported or oversized auxiliary values without breaking JSON export.
    """

    def mapping(samples: FloatArray) -> MappingResult:
        """Emit numeric quantities with unsupported and oversized auxiliary data.

        Parameters
        ----------
        samples : ndarray of float
            Finite real design matrix with one row per sample and one column per coordinate.

        Returns
        -------
        MappingResult
            MappingResult with raw response samples[:, :1] and metadata containing complex64(1 +
            2j) plus a list of 2000 None values.

        Notes
        -----
        Explicit state tags distinguish unverifiable objects from data omitted by a resource
        limit.
        """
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
    """Preserve projection arrays and names in a NumPy archive.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Archive arrays must preserve the shapes and values of the accepted in-memory projection
    evidence.

    Regression: NPZ projection exports dropping names, samples, deficits, or violation indices.
    """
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
    """Keep every archive member and value equal when compression is turned off.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Compression changes only how the members are stored. ``numpy.load`` reads both forms.

    Regression: ``export_npz(compressed=False)`` drops or changes an archive member.
    """
    session = _xray_session()
    session.evaluate_projections(number_samples=25, rng=np.random.default_rng(2))
    compressed = session.export_npz(tmp_path / "compressed.npz")
    stored = session.export_npz(tmp_path / "stored.npz", compressed=False)
    with np.load(compressed) as packed, np.load(stored) as plain:
        assert set(packed.files) == set(plain.files)
        for name in packed.files:
            np.testing.assert_array_equal(plain[name], packed[name])


def test_export_npz_contains_optimization_data_after_optimize(tmp_path: Path) -> None:
    """Preserve the returned optimizer box, phase sequence, and purity history in an archive.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The returned box, phase sequence, and purity sequence describe distinct parts of the
    completed run.

    Regression: Prevent NPZ exports from losing the optimizer's final box or iteration history.
    """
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
    """Current projection tables stay usable while combined archives reject old optimization.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Freshness applies to serialized result groups; discarding old optimization leaves current
    projection evidence intact.

    Regression: Reject stale combined archives while allowing current projection-only CSV.
    """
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
    """Per-operation options survive independently of the configured domain default.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Configured defaults do not identify per-operation inputs, so both records must remain
    distinct. The request ``maximum_iterations=1`` leaves both phase limits unset; the run
    executes 0 exploration and 1 consolidation iterations. Both effective-options keys hold
    those executed limits.

    Regression: Retain effective inputs, completion, plans, and initial generator states. The
    effective-options keys must not hold the requested options.
    """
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
    """The archive identifies explicit operation overrides that generated its rows.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The effective record stores requested row count, batching, and requirement-space selection
    separately from defaults.

    Regression: Prevent projection archives from attributing overridden work to configured defaults.
    """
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
    """An existing destination raises FileExistsError and keeps its bytes.

    Parameters
    ----------
    tmp_path : Path
        Pytest temporary directory for isolated export files; pytest removes it after the test
        session.
    export : str
        Session export method name: table CSV or NumPy archive.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    Exclusive destination creation must leave the original file bytes and directory contents
    unchanged.

    Regression: Prevent either session exporter from overwriting existing evidence.
    """
    session = _xray_session()
    session.evaluate_projections(number_samples=3, rng=np.random.default_rng(55))
    target = tmp_path / "earlier-output"
    target.write_bytes(b"earlier evidence")
    with pytest.raises(FileExistsError):
        getattr(session, export)(target)
    assert target.read_bytes() == b"earlier evidence"
    assert list(tmp_path.iterdir()) == [target]


def test_reversed_input_edit_leaves_the_projections_current() -> None:
    """An edit followed by its reverse leaves the retained projections current.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    Freshness compares input values. A box bound that changes and returns to its earlier
    value changes no input, although the domain revision counts both assignments.

    Regression: comparing the revision count, which kept the projections stale after a revert.
    """
    domain = _offset_domain(lambda samples: np.zeros((len(samples), 1)))
    session = XRaySession(domain)
    session.evaluate_projections(rng=np.random.default_rng(3))
    assert session.is_current("projection")
    bounds = domain.solution_box.as_array()
    changed = bounds.copy()
    changed[1, 0] = 0.5
    domain.set_solution_box(changed)
    assert not session.is_current("projection")
    domain.set_solution_box(bounds)
    assert session.is_current("projection")
    assert not session.result_configuration_status("projection")["inputs_changed"]


def test_transposed_pair_reuses_the_samples_of_its_pair() -> None:
    """With sample reuse on, a transposed pair shows the samples of its pair without new rows.

    No inputs.

    Returns
    -------
    None
        No return value. Failed assertions report a regression.

    Notes
    -----
    The projection of ``(a, b)`` and the projection of ``(b, a)`` sample one distribution, so
    the second can show the first samples with the axes swapped. With the option off, each
    ordered pair gets its own samples. A request for explicit pairs leaves ``desired_pairs``
    unchanged, and a rearrangement takes a missing pair from its transpose.

    Regression: a matrix view that evaluates every transposed pair again, a reuse that ignores
    the option, or a pair request that edits the configuration.
    """
    rows: list[int] = []

    def measure(samples: np.ndarray) -> np.ndarray:
        """Count the evaluated rows and return a zero measure.

        Parameters
        ----------
        samples : np.ndarray
            Design rows of one evaluation call.

        Returns
        -------
        np.ndarray
            One zero measure per row.
        """
        rows.append(len(samples))
        return np.zeros((len(samples), 1))

    domain = _offset_domain(measure)
    session = XRaySession(domain)
    pairs = ((0, 1), (1, 0))
    shared = session.compute_projections(rng=np.random.default_rng(3), pairs=pairs)
    first, second = shared.projections
    assert second.dimensions == (1, 0)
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
    """The domain batch size splits one pair of 10 samples into 3 calls; the keyword overrides it.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    With ``maximum_evaluation_batch_size=4`` on the domain, 10 rows need ``ceil(10 / 4) = 3``
    evaluator calls of 4, 4, and 2 rows. The keyword ``maximum_evaluation_batch_size=10`` of the
    call replaces the domain value, so the same 10 rows need one call. ``evaluation_options``
    records the effective value of each call.

    Regression: the domain setting is ignored, and every projection uses 10,000 rows per call.
    """
    calls: list[int] = []

    def measure(samples: FloatArray) -> FloatArray:
        """Record the rows of one call and return a satisfied measure.

        Parameters
        ----------
        samples : ndarray of float
            Design rows of one evaluator call, shape ``(n, 2)``.

        Returns
        -------
        ndarray of float
            Zero measure of shape ``(n, 1)``.
        """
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
    assert calls == [4, 4, 2]
    assert result.evaluation_options["maximum_evaluation_batch_size"] == 4
    calls.clear()
    result = session.compute_projections(rng=0, maximum_evaluation_batch_size=10)
    assert calls == [10]
    assert result.evaluation_options["maximum_evaluation_batch_size"] == 10


def test_sampling_options_without_a_sampler_fail_before_any_sample() -> None:
    """Nonempty sampler options without a sampler raise before the evaluator runs.

    No inputs.

    Returns
    -------
    None
        No return value.

    Notes
    -----
    The uniform default draw takes no keywords, so ``fraction`` would change nothing. The
    domain accepts the option, because a caller may set the sampler later, and the projection
    raises before its first draw, so the evaluator count stays 0. With empty options the same
    call returns one projection per desired pair.

    Regression: sampler options are silently ignored.
    """
    calls: list[int] = []

    def measure(samples: FloatArray) -> FloatArray:
        """Record the rows of one call and return a satisfied measure.

        Parameters
        ----------
        samples : ndarray of float
            Design rows of one evaluator call, shape ``(n, 2)``.

        Returns
        -------
        ndarray of float
            Zero measure of shape ``(n, 1)``.
        """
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
    with pytest.raises(ValueError, match="sampling_options requires sampling_method"):
        session.evaluate_projections(rng=0)
    assert calls == []
    domain.configure(sampling_options={})
    projections = session.evaluate_projections(rng=0)
    assert [item.dimensions for item in projections] == [(0, 1)]
