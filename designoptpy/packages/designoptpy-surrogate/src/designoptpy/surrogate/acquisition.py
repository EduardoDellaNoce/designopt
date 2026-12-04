# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Records of acquisition optimization and candidate selection.

An acquisition function gives each proposed design a score. The score ranks the design as
the next expensive evaluation. An optimizer maximizes the acquisition by minimizing its
negative.

Convergence means that the optimizer met its numerical convergence criteria. A stop at an
iteration limit is not convergence. But the coordinates of a nonconverged run can still be
a useful candidate when they are finite and lie in the bounds. For this reason, the
records keep the candidate coordinates separate from the convergence evidence, and
:func:`accepted_optimizer_designs` lets the caller choose a nonconvergence policy. A
selection record keeps the selected designs together with the evidence of how they were
chosen.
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
    """Candidate coordinates of an acquisition optimization, with its convergence evidence.

    The record stores read-only copies of its arrays, and its fields cannot be reassigned.

    Parameters
    ----------
    designs : ndarray of shape (n_candidates, n_dimensions)
        Finite candidate coordinates. The caller checks them against the bounds.
    objective : ndarray of shape (n_candidates,) or None, default=None
        Finite minimized negative acquisition of each design. None means not supplied.
    converged : bool or None, default=None
        True when all requested optimizations converged. None means that the optimizer does
        not report convergence.
    termination_reason : str, default="unreported"
        Status token, such as ``"converged"`` or ``"iteration_limit"``.
    predictor_rows, optimizer_iterations : int or None, default=None
        Nonnegative counts of objective query rows and optimizer iterations. None means
        unavailable.
    status_codes : tuple of int, default=()
        Implementation status of each local optimization that reported one, in invocation
        order. Empty means that no optimization reported a status.
    trials : tuple of AcquisitionOptimizationResult or None, default=None
        Per-start records of a batch result, one per design row, in row order. Each record
        holds the design row of its start, its objective, and the evidence of that start
        only; it has no ``trials`` of its own. None means that the optimizer reported no
        per-start evidence. The combined fields have the same meaning with or without
        ``trials``.

    Raises
    ------
    ValueError
        If ``designs`` is not a finite matrix, or ``objective`` is not one finite value per
        design. If a count is negative or not an integer, or a status code is not an
        integer. If ``trials`` does not hold one single-design record per design row, in
        row order, with the design of its row (and its objective, when both exist).
    TypeError
        If ``converged`` is neither bool nor None, or ``trials`` is neither None nor a tuple
        of :class:`AcquisitionOptimizationResult` records.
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
        """Validate the fields and store read-only copies of the arrays."""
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
    """Selected designs with their acquisition values and selection evidence.

    Top-down candidate strategies and the regional samplers return this record. A field that
    a selection rule does not compute is None, which means unavailable, not zero or False.
    The record stores read-only copies of its arrays.

    Parameters
    ----------
    designs : ndarray of shape (n_selected, n_dimensions)
        Finite selected designs. Zero rows mean that no eligible design remained.
    acquisition : ndarray of shape (n_selected,) or None, default=None
        Finite acquisition value of each selected design. None means that the rule computed
        no acquisition, for example a ranking by distance from the training designs.
    candidates : ndarray of shape (n_candidates, n_dimensions) or None, default=None
        Saved candidate pool. Give it together with ``candidate_acquisition``. The
        constructor checks shapes, not finiteness or bounds.
    candidate_acquisition : ndarray of shape (n_candidates,) or None, default=None
        Acquisition value of each saved candidate.
    is_in_requested_region : ndarray of bool, shape (n_selected,), or None, default=None
        True where the predicted response of a selected design lies in the requested
        region. None means that the rule did not classify the designs.
    used_region_fallback : bool or None, default=None
        True when no eligible candidate lay in the requested region, so the rule selected a
        design outside it. False when the rule did not use this fallback. None means not
        reported.
    optimizer_result : AcquisitionOptimizationResult or None, default=None
        Combined convergence and work evidence of the optimizer that refined the candidates.
    trial_results : tuple of AcquisitionOptimizationResult or None, default=None
        One record per trial, in trial order. Each record holds the endpoint of its trial
        before the start replacement (shape ``(1, n_dimensions)``), its objective, and the
        evidence that the optimizer reported. A coordinate-only optimizer gives
        ``converged=None``, ``termination_reason="unreported"``, counts None, and no status
        codes. None means that the rule runs no trials.
    used_start_fallback : ndarray of bool, shape (n_trials,), or None, default=None
        True where the start of a trial replaced its endpoint (see Notes). All False when
        repeats are allowed. None means that the rule runs no trials.
    proposed_candidates : int or None, default=None
        Number of rows that a random sampler drew for its pool. None means not reported.
    novel_candidates : int or None, default=None
        Number of pool rows left after the novelty filter, at most ``proposed_candidates``.
        When repeats are not allowed, the filter removes the rows of the evaluation ledger
        and the repeated rows in the pool; otherwise it removes nothing. Zero means that
        every drawn row was known, and the selection holds no design. A low ratio to
        ``proposed_candidates`` means that the pool region is mostly evaluated, so a larger
        pool or another region can find more new designs. None means not reported.

    Raises
    ------
    ValueError
        If the selected designs or their acquisition values are not finite. If acquisition
        values, membership labels, or the saved pool do not match their designs. If a pool
        count is not a nonnegative integer or None, or ``novel_candidates`` exceeds
        ``proposed_candidates``. If ``used_start_fallback`` is not a one-dimensional Boolean
        array, or its length differs from ``trial_results``.
    TypeError
        If ``used_region_fallback`` is neither bool nor None, or ``trial_results`` is not a
        tuple of :class:`AcquisitionOptimizationResult` records.

    Notes
    -----
    The requested region is a range of one predicted response, such as an interval between
    two limits or the exterior beyond one limit. Membership uses model predictions, which a
    new evaluation can contradict. The region fallback keeps a useful proposal when the
    region holds no candidate, and the record states it, because such a design is not in the
    region.

    Start replacement. The optimal-acquisition samplers run one bounded local optimization
    (a trial) from each start; each trial ends at an endpoint. When repeats are not allowed,
    a row is novel when it is not in the evaluation ledger and no earlier row of the same
    matrix equals it, coordinate by coordinate. The start of trial ``i`` replaces its
    endpoint when the endpoint is not novel among the endpoints and the start is novel among
    the starts. Both tests use the original rows. The samplers compute the acquisition of a
    replaced start again and keep only the novel trial designs. A start is not compared with
    the endpoints of other trials: if a replacing start equals a kept earlier endpoint, its
    mask entry stays True and the final novelty filter removes that row.

    The reason: an endpoint that repeats a known design would spend a second expensive
    evaluation on it, and one that repeats an earlier endpoint adds no candidate. The start
    is a valid in-box design with a cheap acquisition value, so the replacement keeps the
    pool size close to the trial count. ``trial_results`` keeps the endpoints, so the
    evidence still shows what each optimizer found.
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
        """Validate the fields and store read-only copies of the arrays."""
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
    """Return validated optimizer candidates under a nonconvergence policy.

    The function checks the coordinates against the inclusive box before it applies the
    policy. A coordinate-only result has no convergence evidence, so the policy does not
    reject it.

    Parameters
    ----------
    result : AcquisitionOptimizationResult or ndarray
        Optimizer record, or the coordinate matrix of a coordinate-only optimizer.
    box : Box
        Inclusive bounds of the candidates.
    nonconvergence : {"use_candidate", "error"}, default="use_candidate"
        ``"use_candidate"`` keeps the candidates after a reported nonconvergence.
        ``"error"`` raises instead.

    Returns
    -------
    ndarray of shape (n_candidates, n_dimensions)
        The validated candidates.

    Raises
    ------
    ValueError
        If ``nonconvergence`` is invalid, or a candidate is nonfinite, has the wrong
        dimension, or lies outside the box.
    RuntimeError
        If ``nonconvergence="error"`` and ``result.converged`` is False.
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
    """Return the absolute forward-difference step that SciPy uses for ``method``.

    Parameters
    ----------
    method : str
        Canonical SciPy ``minimize`` method name: ``"L-BFGS-B"`` or ``"SLSQP"`` (any case).
    minimize_options : mapping or None
        SciPy ``options`` mapping. Its ``eps`` entry, a real scalar or a vector of length
        ``dimension``, replaces the default step.
    dimension : int
        Number of design coordinates.

    Returns
    -------
    ndarray of shape (dimension,)
        Step vector. The default is ``1e-8`` for L-BFGS-B and ``sqrt(eps)`` (about
        ``1.49e-8``) for SLSQP.

    Raises
    ------
    ValueError
        If ``method`` is not L-BFGS-B or SLSQP. If ``eps`` is not real numeric or does not
        broadcast to the coordinate count.

    Notes
    -----
    Without a gradient function, only these two methods use an absolute forward step.
    Gradient-free methods use no gradient, and trust-constr uses a relative step, so the
    batched gradient rejects them instead of applying another rule.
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

    The first row is the point. Each further row moves one free coordinate by its step. One
    call of a vectorized function on these rows gives the value at the point and every
    difference quotient. A fixed coordinate (equal bounds) gets no row.

    Parameters
    ----------
    point : ndarray of shape (dimension,)
        Design vector. It is first clipped to the box, as SciPy does.
    design_space : Box
        Bounds that every row respects.
    step : ndarray of shape (dimension,)
        Requested absolute step of each coordinate.

    Returns
    -------
    rows : ndarray of shape (1 + n_free, dimension)
        The clipped point, then one moved row per free coordinate.
    free : ndarray of int
        Indices of the free coordinates, in the order of the moved rows.
    steps : ndarray of shape (n_free,)
        Actual step of each moved row. The quotient of coordinate ``free[k]`` is
        ``(f(rows[1 + k]) - f(rows[0])) / steps[k]``.

    Notes
    -----
    The rule is the two-point rule of SciPy ``approx_derivative`` with an absolute step,
    so the quotients equal the SciPy quotients:

    1. A step that leaves the coordinate unchanged in floating point becomes the relative
       step ``sqrt(eps) * sign(x) * max(1, |x|)``, with ``sign(0) = 1``.
    2. A step that leaves the box but fits on the other side is reversed (a backward
       difference).
    3. A step that fits on neither side becomes the distance to the farther bound.

    The denominators are the actual steps after rounding, as in SciPy.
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
