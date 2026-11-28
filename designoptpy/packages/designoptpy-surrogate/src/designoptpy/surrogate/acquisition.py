# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Validate acquisition candidates and retain optimizer completion and selection evidence.

A bounded finite candidate can remain useful when optimization reaches an iteration limit.
The module keeps candidate coordinates separate from convergence status and applies the
selected acceptance policy. A selection record keeps the selected designs together with the
evidence of how they were chosen.

An acquisition function assigns each proposed design a score for choosing the next
expensive evaluation.
Convergence means the optimizer met its numerical convergence criteria.
Reaching an iteration limit alone does not establish convergence.
Useful coordinates can exist before convergence.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from designoptpy.core.arrays import BoolArray, FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.choices import parse_choice
from designoptpy.core.geometry import Box
from designoptpy.surrogate.model_protocols import _real_numeric_array


@dataclass(frozen=True, slots=True, eq=False)
class AcquisitionOptimizationResult(ImmutableArrayRecord):
    """Retain useful coordinates separately from optimizer convergence.

    Parameters
    ----------
    designs : ndarray of shape (n_candidates, n_dimensions)
        Finite candidate coordinates. The caller checks them against the bounds.
    objective : ndarray of shape (n_candidates,), optional
        Minimized negative acquisition, when supplied by the optimizer.
    converged : bool or None
        Whether all requested optimizations converged. None means a caller-supplied
        coordinate-only function does not report convergence.
    termination_reason : str
        Stable status token, such as converged or iteration_limit.
    predictor_rows, optimizer_iterations : int or None
        Reported actual objective query rows and optimizer iterations; None
        signals unavailable accounting for a custom implementation.
    status_codes : tuple of int, default=()
        Implementation status of each local optimization that reported one, in optimizer
        invocation order. An empty tuple means no implementation statuses were reported.
    trials : tuple of AcquisitionOptimizationResult or None, default=None
        Per-start records of a batch result, one per design row in start (row) order. Each
        record holds the one design row of its start, its objective, and the optimizer's own
        ``converged``, ``termination_reason``, ``predictor_rows``, ``optimizer_iterations``,
        and ``status_codes`` for that start; it has no ``trials`` of its own. ``None`` means
        that the optimizer reported no per-start evidence. The combined fields keep their
        meaning, so the record without ``trials`` is unchanged.

    Raises
    ------
    ValueError
        If designs are not a finite matrix. If the objective is not one finite value per
        design. If a count is negative or not an integer. If a status code is not an
        integer. If ``trials`` does not hold one single-design record per design row, in
        row order, with the design of its row (and its objective, when both exist).
    TypeError
        If ``converged`` is neither bool nor None, or ``trials`` is neither None nor a
        tuple of ``AcquisitionOptimizationResult`` records.

    Notes
    -----
    Acquisition is the score used to rank proposed designs. Its negative converts
    maximization into minimization.
    Convergence records whether the optimizer met its convergence criteria. A finite candidate
    inside the bounds does not require convergence.
    The record prevents field reassignment and stores independent, read-only arrays.
    This makes its numeric results immutable through ordinary record access.
    """

    designs: FloatArray
    objective: FloatArray | None = None
    converged: bool | None = None
    termination_reason: str = "unreported"
    predictor_rows: int | None = None
    optimizer_iterations: int | None = None
    status_codes: tuple[int, ...] = ()
    trials: tuple[AcquisitionOptimizationResult, ...] | None = None

    def __post_init__(self) -> None:
        """Validate optimizer coordinates and retain immutable completion evidence.

        No call-time inputs.

        The method reads ``designs``, the optional ``objective``, the convergence state,
        work counts, status codes, and the optional per-start ``trials``. Each trial holds
        the design row of its start, in row order. Designs are a finite real matrix. A supplied
        objective has one finite value per row. Convergence is Boolean or None; optional
        counts are nonnegative non-Boolean integers. Status codes are integers. The
        method copies arrays into read-only storage. Boundedness remains the caller's
        check, and finite coordinates alone do not establish convergence.

        Returns
        -------
        None
            No return value.
        """
        designs = _real_numeric_array(self.designs, "optimizer designs")
        if designs.ndim != 2 or np.any(~np.isfinite(designs)):
            raise ValueError("optimizer designs must be a finite sample-major matrix")
        object.__setattr__(self, "designs", designs)
        if self.objective is not None:
            objective = _real_numeric_array(self.objective, "optimizer objective")
            if objective.shape != (designs.shape[0],) or np.any(~np.isfinite(objective)):
                raise ValueError("optimizer objective must contain one finite value per design")
            object.__setattr__(self, "objective", objective)
        if self.converged is not None and not isinstance(self.converged, bool):
            raise TypeError("optimizer converged must be bool or None")
        for name in ("predictor_rows", "optimizer_iterations"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a nonnegative integer or None")
        if any(isinstance(code, bool) or not isinstance(code, int) for code in self.status_codes):
            raise ValueError("status_codes must contain integer backend statuses")
        if self.trials is not None:
            if not isinstance(self.trials, tuple) or not all(
                isinstance(trial, AcquisitionOptimizationResult) for trial in self.trials
            ):
                raise TypeError("trials must hold AcquisitionOptimizationResult records")
            if len(self.trials) != designs.shape[0] or not all(
                trial.trials is None
                and trial.designs.shape[0] == 1
                and np.array_equal(trial.designs[0], designs[row])
                and (
                    trial.objective is None
                    or self.objective is None
                    or trial.objective[0] == self.objective[row]
                )
                for row, trial in enumerate(self.trials)
            ):
                raise ValueError(
                    "trials must hold one single-design record per design row, in row order"
                )
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, eq=False)
class CandidateSelection(ImmutableArrayRecord):
    """Retain selected designs with their acquisition values and selection evidence.

    Top-down candidate strategies and the six regional samplers return this record.
    ``train_top_down`` evaluates the selected designs and keeps the record in its round
    trace. Fields that a selection rule does not compute stay None, which means
    unavailable, not zero or false.

    Parameters
    ----------
    designs : ndarray of shape (n_selected, n_dimensions)
        Finite selected designs, one per row. Zero rows mean that no eligible design
        remained.
    acquisition : ndarray of shape (n_selected,), optional
        Finite acquisition value of each selected design. None means that the selection
        rule computed no acquisition value, for example a ranking by distance from the
        training designs.
    candidates : ndarray of shape (n_candidates, n_dimensions), optional
        Saved candidate pool. Save it together with ``candidate_acquisition``.
    candidate_acquisition : ndarray of shape (n_candidates,), optional
        Acquisition value of each saved candidate.
    is_in_requested_region : ndarray of bool, shape (n_selected,), optional
        True where the predicted response of a selected design lies in the requested
        response region. None means that the rule did not classify the designs.
    used_region_fallback : bool or None, default=None
        True when no eligible candidate lay in the requested region, so the rule selected
        a design outside it. False when the rule selected without that fallback. None
        means that the rule does not report fallback.
    optimizer_result : AcquisitionOptimizationResult, optional
        Convergence and work evidence of the optimizer that refined the candidates. The
        optimal-acquisition samplers combine every trial into this one record.
    trial_results : tuple of AcquisitionOptimizationResult or None, default=None
        One record per trial (one local optimization from one start), in trial order. Each
        record describes the endpoint of that trial before the start replacement: designs
        of shape ``(1, n_dimensions)``, the objective of shape ``(1,)`` (the negative
        acquisition), and the convergence, termination reason, query rows, iterations,
        and status codes that the optimizer reported. A coordinate-only optimizer, which
        returns only a design and an objective, gives ``converged=None``,
        ``termination_reason="unreported"``, counts None, and no status codes. None
        means that the selection rule runs no trials.
    used_start_fallback : ndarray of bool, shape (n_trials,), optional
        True where the start of a trial replaced its endpoint. See Notes for the rule.
        All False when repeats are allowed. None means that the selection rule runs no
        trials.
    proposed_candidates : int or None, default=None
        Number of rows that a random sampler drew for its candidate pool. None means
        that the selection rule draws no pool or does not report it.
    novel_candidates : int or None, default=None
        Number of pool rows left after the novelty filter. The filter removes the rows
        of the evaluation ledger and the repeated rows inside the pool when repeats are
        not allowed. With repeats allowed it removes nothing, so the count equals
        ``proposed_candidates``. Zero means that every drawn row was known, and the
        selection then holds no design. None means not reported.

    Raises
    ------
    ValueError
        If selected designs or selected acquisition values are not finite. If acquisition
        values, membership labels, or the saved pool do not match their designs. If a
        pool count is not a nonnegative integer or None, or if ``novel_candidates``
        exceeds ``proposed_candidates``. If ``used_start_fallback`` is not a
        one-dimensional Boolean array, or if it and ``trial_results`` differ in length.
    TypeError
        If ``used_region_fallback`` is neither bool nor None. If ``trial_results`` is not a
        tuple of :class:`AcquisitionOptimizationResult` records.

    Notes
    -----
    An acquisition value is a score that ranks a design for its next expensive
    evaluation. The requested region is a range of one predicted response, such as an
    interval between two limits or the exterior beyond one limit. Membership uses model
    predictions, which a new evaluation can contradict. A fallback keeps a useful
    proposal when the region holds no candidate. The record states it, because such a
    design is not a member of the requested region.

    Saved pool designs and scores are checked for real numeric values and matching
    shapes. This constructor does not check their finiteness or domain bounds.

    The two pool counts show how much of a random pool the novelty filter left. A low
    ``novel_candidates`` relative to ``proposed_candidates`` means that the pool region is
    mostly evaluated already, so a larger pool or another region can find more new designs.

    Start replacement. The optimal-acquisition samplers run one bounded local
    optimization (a trial) from each start, and each trial ends at an endpoint. When
    repeats are not allowed, a row is novel when it is not in the evaluation ledger and
    no earlier row of the same matrix equals it, coordinate by coordinate. Both tests
    use the original rows, before any replacement. The start of trial ``i`` replaces its
    endpoint when the endpoint is not novel among the endpoints and the start is novel
    among the starts. So an endpoint that is in the ledger, or that repeats an earlier
    endpoint of the same call, falls back to a start that is neither in the ledger nor
    a repeat of an earlier start. The acquisition value of a replaced start is computed
    again, and the samplers then keep only the novel trial designs. ``used_start_fallback``
    is this replacement mask. With an empty ledger, a repeated endpoint can still be
    replaced. A start is not compared with the endpoints of other trials: when a
    replacing start equals a kept earlier endpoint, its mask entry stays True and the
    final novelty filter removes that row. A start that repeats an earlier start never
    replaces its endpoint, even when the earlier trial kept its own endpoint.

    Reason: a refinement that repeats a known design would spend a second expensive
    evaluation on it, and a refinement that repeats an earlier refinement of the call
    adds no candidate. The start of such a trial is a valid in-box design whose
    acquisition value is cheap to compute, so it keeps the pool close to the trial
    count. ``trial_results`` keeps the endpoints, so the evidence shows what each
    optimizer found also when its start was used instead.
    """

    designs: FloatArray
    acquisition: FloatArray | None = None
    candidates: FloatArray | None = None
    candidate_acquisition: FloatArray | None = None
    is_in_requested_region: BoolArray | None = None
    used_region_fallback: bool | None = None
    optimizer_result: AcquisitionOptimizationResult | None = None
    trial_results: tuple[AcquisitionOptimizationResult, ...] | None = None
    used_start_fallback: BoolArray | None = None
    proposed_candidates: int | None = None
    novel_candidates: int | None = None

    def __post_init__(self) -> None:
        """Validate shapes, finiteness, and evidence types, then store read-only copies.

        No call-time inputs.

        The method reads the selected designs and the optional acquisition, pool,
        membership, fallback, trial, and pool-count evidence. Selected designs are a finite
        real matrix. Acquisition values align with rows; membership is a Boolean row vector,
        and fallback is Boolean or None. Pool designs and pool scores must be supplied
        together with matching row counts. Trial records are a tuple of optimizer records,
        and the start replacement mask is a Boolean vector with one entry per trial record
        when both are reported. Pool counts are nonnegative non-Boolean
        integers or None, and the novel count does not exceed the drawn count when both
        are reported. The method copies retained arrays into
        read-only storage. This validates reported evidence without predicting responses
        or establishing that a selected design satisfies true requirements.

        Returns
        -------
        None
            No return value.
        """
        designs = _real_numeric_array(self.designs, "designs")
        if designs.ndim != 2 or np.any(~np.isfinite(designs)):
            raise ValueError("selected designs must be a finite sample-major matrix")
        object.__setattr__(self, "designs", designs)
        if self.acquisition is not None:
            acquisition = _real_numeric_array(self.acquisition, "acquisition").reshape(-1)
            if acquisition.shape != (designs.shape[0],) or np.any(~np.isfinite(acquisition)):
                raise ValueError("acquisition must contain one finite value per selected design")
            object.__setattr__(self, "acquisition", acquisition)
        if self.is_in_requested_region is not None:
            membership = np.asarray(self.is_in_requested_region)
            if membership.dtype != np.bool_ or membership.shape != (designs.shape[0],):
                raise ValueError("is_in_requested_region must contain one boolean per selected row")
        if self.used_region_fallback is not None and not isinstance(
            self.used_region_fallback, bool
        ):
            raise TypeError("used_region_fallback must be bool or None")
        if self.candidates is not None or self.candidate_acquisition is not None:
            if self.candidates is None or self.candidate_acquisition is None:
                raise ValueError("candidate designs and scores must be saved together")
            candidates = _real_numeric_array(self.candidates, "candidates")
            candidate_scores = _real_numeric_array(
                self.candidate_acquisition, "candidate_acquisition"
            ).reshape(-1)
            if candidates.ndim != 2 or candidate_scores.shape != (candidates.shape[0],):
                raise ValueError("candidate designs and scores have incompatible shapes")
            object.__setattr__(self, "candidates", candidates)
            object.__setattr__(self, "candidate_acquisition", candidate_scores)
        if self.trial_results is not None and (
            not isinstance(self.trial_results, tuple)
            or not all(
                isinstance(trial, AcquisitionOptimizationResult) for trial in self.trial_results
            )
        ):
            raise TypeError("trial_results must hold AcquisitionOptimizationResult records")
        if self.used_start_fallback is not None:
            replaced = np.asarray(self.used_start_fallback)
            if replaced.dtype != np.bool_ or replaced.ndim != 1:
                raise ValueError("used_start_fallback must contain one boolean per trial")
            if self.trial_results is not None and replaced.shape[0] != len(self.trial_results):
                raise ValueError(
                    "trial_results and used_start_fallback must have one entry per trial"
                )
        for name in ("proposed_candidates", "novel_candidates"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name} must be a nonnegative integer or None")
        if (
            self.proposed_candidates is not None
            and self.novel_candidates is not None
            and self.novel_candidates > self.proposed_candidates
        ):
            raise ValueError("novel_candidates cannot exceed proposed_candidates")
        ImmutableArrayRecord.__post_init__(self)


def accepted_optimizer_designs(
    result: AcquisitionOptimizationResult | FloatArray,
    box: Box,
    *,
    nonconvergence: Literal["use_candidate", "error"] = "use_candidate",
) -> FloatArray:
    """Accept bounded useful candidates under an explicit nonconvergence policy.

    Parameters
    ----------
    result : AcquisitionOptimizationResult or ndarray
        Optimizer result or coordinate-only response from a caller-supplied function.
    box : Box
        Inclusive usable candidate domain.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        ``"use_candidate"`` keeps validated useful coordinates after ordinary
        nonconvergence, and ``"error"`` raises a convergence error. Configuration and
        callback errors propagate.

    Returns
    -------
    ndarray
        Accepted candidate matrix with one design per row.

    Raises
    ------
    ValueError
        If policy, coordinates, or domain alignment is invalid.
    RuntimeError
        If error policy rejects reported nonconvergence.

    Notes
    -----
    The function validates coordinates against the inclusive box before it applies the
    nonconvergence policy. Missing convergence information from coordinate-only callbacks
    remains unknown.

    Nonconvergence means the optimizer stopped without meeting its convergence criteria.
    A finite coordinate contains neither NaN (not a number) nor infinity. Bounds include
    their endpoints.
    """
    nonconvergence = parse_choice(nonconvergence, ("use_candidate", "error"), name="nonconvergence")
    designs = (
        result.designs
        if isinstance(result, AcquisitionOptimizationResult)
        else _real_numeric_array(result, "optimizer designs")
    )
    if (
        designs.ndim != 2
        or designs.shape[1] != box.dimension
        or np.any(~np.isfinite(designs))
        or not np.all(box.classify(designs)[0])
    ):
        raise ValueError("optimizer designs must be finite and in bounds")
    if (
        isinstance(result, AcquisitionOptimizationResult)
        and result.converged is False
        and nonconvergence == "error"
    ):
        raise RuntimeError(f"acquisition_nonconvergence: {result.termination_reason}")
    return designs


# The scipy.optimize.minimize methods in the spelling of the SciPy documentation. SciPy itself
# ignores letter case. The surrogate optimizers match a supplied method name to one of these
# canonical names under the choice-name rule of designoptpy.core.choices.
_SCIPY_MINIMIZE_METHOD_NAMES = (
    "Nelder-Mead",
    "Powell",
    "CG",
    "BFGS",
    "Newton-CG",
    "L-BFGS-B",
    "TNC",
    "COBYLA",
    "COBYQA",
    "SLSQP",
    "trust-constr",
    "dogleg",
    "trust-ncg",
    "trust-exact",
    "trust-krylov",
)

# SciPy's default absolute forward-difference step of each method that the batched gradient
# supports. Both methods estimate a missing gradient with the same bound-aware forward rule.
_FORWARD_DIFFERENCE_STEPS = {
    "l-bfgs-b": 1e-8,
    "slsqp": float(np.sqrt(np.finfo(float).eps)),
}


def _batched_gradient_step(
    method: str, minimize_options: Mapping[str, object] | None, dimension: int
) -> FloatArray:
    """Return the absolute forward-difference step that SciPy would use for ``method``.

    Parameters
    ----------
    method : str
        Canonical SciPy ``minimize`` method name (see ``_SCIPY_MINIMIZE_METHOD_NAMES``). The
        batched gradient supports L-BFGS-B and SLSQP.
    minimize_options : mapping or None
        Nested SciPy ``options`` mapping. Its ``eps`` entry, a real scalar or a vector of
        length ``dimension``, replaces the default step of the method.
    dimension : int
        Number of design coordinates.

    Returns
    -------
    numpy.ndarray
        Step vector with shape ``(dimension,)``. The default step is ``1e-8`` for L-BFGS-B
        and ``sqrt(numpy.finfo(float).eps)``, about ``1.49e-8``, for SLSQP.

    Raises
    ------
    ValueError
        If ``method`` is not L-BFGS-B or SLSQP. If ``eps`` is not real numeric or does not
        broadcast to the coordinate count.

    Notes
    -----
    Without a gradient function, both methods use this absolute step in a forward
    difference. A gradient-free method such as COBYLA uses no gradient. trust-constr uses
    a relative step instead. The batched gradient therefore rejects these methods instead
    of applying another rule.
    """
    default = _FORWARD_DIFFERENCE_STEPS.get(method.casefold())
    if default is None:
        raise ValueError(f"batched_gradient supports L-BFGS-B and SLSQP, not method {method!r}")
    step = default if minimize_options is None else minimize_options.get("eps", default)
    step_array = _real_numeric_array(np.asarray(step), "optimizer option 'eps'")
    return np.broadcast_to(step_array, (dimension,))


def _forward_difference_rows(
    point: FloatArray, design_space: Box, step: FloatArray
) -> tuple[FloatArray, IntArray, FloatArray]:
    """Build the design rows of one bound-aware forward-difference gradient.

    The first row is ``point``. Each further row moves one free coordinate by its step.
    One sample-major (one row per design) call of a vectorized function on these rows
    gives the value at ``point`` and every difference quotient. A coordinate whose lower
    and upper bounds are equal is fixed; it gets no row and a zero derivative.

    Parameters
    ----------
    point : numpy.ndarray
        Design vector with shape ``(dimension,)``. A coordinate outside the box is first
        clipped to its bounds, as SciPy does before it differentiates.
    design_space : Box
        Bounds that every row must respect.
    step : numpy.ndarray
        Requested absolute step of each coordinate, with shape ``(dimension,)``.

    Returns
    -------
    rows : numpy.ndarray
        Matrix with shape ``(1 + n_free, dimension)``: the clipped point, then one moved
        row per free coordinate.
    free : numpy.ndarray
        Indices of the free coordinates, in the order of the moved rows.
    steps : numpy.ndarray
        Actual step of each moved row, ``rows[1 + k, free[k]] - point[free[k]]``. The
        difference quotient of coordinate ``free[k]`` is
        ``(f(rows[1 + k]) - f(rows[0])) / steps[k]``.

    Notes
    -----
    The rule is the two-point rule of SciPy ``approx_derivative`` with an absolute step,
    which L-BFGS-B and SLSQP use when they receive no gradient function:

    1. A step that leaves the coordinate unchanged in floating point is replaced by the
       relative step ``sqrt(eps) * sign(x) * max(1, |x|)``, where ``eps`` is the
       spacing of float64 numbers at 1.0 and ``sign(0) = 1``.
    2. A step that leaves the box but fits on the other side of the point is reversed,
       so it becomes a backward difference.
    3. A step that fits on neither side is replaced by the distance to the farther bound.

    The denominators are the actual steps after rounding, as in SciPy. With the same
    steps, the forward difference is the same quantity that SciPy computes; only the
    function values come from one batched call instead of one call per row.
    """
    point = np.clip(point, design_space.lower, design_space.upper)
    lower_distance = point - design_space.lower
    upper_distance = design_space.upper - point
    relative_step = np.sqrt(np.finfo(float).eps) * np.where(point >= 0, 1.0, -1.0)
    relative_step = relative_step * np.maximum(1.0, np.abs(point))
    step = np.where((point + step) - point == 0, relative_step, step)
    fits = np.abs(step) <= np.maximum(lower_distance, upper_distance)
    leaves_box = (point + step < design_space.lower) | (point + step > design_space.upper)
    step = np.where(leaves_box & fits, -step, step)
    step = np.where(~fits & (upper_distance >= lower_distance), upper_distance, step)
    step = np.where(~fits & (upper_distance < lower_distance), -lower_distance, step)
    free = np.flatnonzero(design_space.lower < design_space.upper)
    rows = np.repeat(point[None, :], 1 + free.size, axis=0)
    rows[1 + np.arange(free.size), free] += step[free]
    return rows, free, rows[1 + np.arange(free.size), free] - point[free]
