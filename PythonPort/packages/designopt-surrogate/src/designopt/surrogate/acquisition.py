"""Validate acquisition candidates and retain optimizer completion information.

A bounded finite candidate can remain useful when optimization reaches an iteration limit.
Keep candidate coordinates separate from convergence status and apply the selected acceptance
policy.

An acquisition function assigns each proposed design a score for choosing the next
expensive evaluation.
Convergence means the optimizer met its numerical convergence criteria.
Reaching an iteration limit alone does not establish convergence.
Useful coordinates can exist before convergence.

Copyright 2026 Eduardo Rodrigues Della Noce
SPDX-License-Identifier: MIT OR Apache-2.0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from designopt.core.arrays import FloatArray, ImmutableArrayRecord
from designopt.core.geometry import Box
from designopt.surrogate.model_protocols import _real_numeric_array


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
        Implementation status for each local optimization, in optimizer invocation
        order. An empty tuple means no implementation statuses were reported.

    Notes
    -----
    Acquisition is the score used to rank proposed designs. Its negative converts
    maximization into minimization.
    Convergence records whether the optimizer met its convergence criteria. A valid bounded
    design does not require convergence.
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

    def __post_init__(self) -> None:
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
        Keep validated useful coordinates after ordinary nonconvergence, or
        raise a convergence error. Configuration and callback errors propagate.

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
    Validate coordinates against the inclusive box before applying the nonconvergence
    policy. Missing convergence information from coordinate-only callbacks remains
    unknown.

    Nonconvergence means the optimizer stopped without meeting its convergence criteria.
    A finite coordinate contains neither NaN (not a number) nor infinity. Bounds include
    their endpoints.
    """
    if nonconvergence not in {"use_candidate", "error"}:
        raise ValueError("nonconvergence must be use_candidate or error")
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
