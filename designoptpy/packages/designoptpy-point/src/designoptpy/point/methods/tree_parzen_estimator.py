# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Tree-structured Parzen estimator (TPE) search in a finite box.

Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

TPE (Bergstra et al., 2011) models where small merits occur. It ranks the
finite observations by merit and splits them at a low quantile. The density
``l(x)`` describes the designs in the lower group. The density ``g(x)`` describes
the rest. A Parzen estimator averages kernels centered at the observations.
Each group also has a broad kernel at the box center, so even an empty
group has a density. The kernels respect the bounds. For integer variables,
the model integrates each kernel over the bin of each admissible integer.

Suppose the probability of falling below a merit threshold is ``p``, with
``0 < p < 1``. The model assumes the design density depends on merit only
through this split. Bayes' rule then makes expected improvement over the
threshold proportional to ``1 / (p + (1 - p) * g(x) / l(x))``. The solver
draws candidates from ``l`` and evaluates the largest log density ratio
``log(l) - log(g)``. This avoids dividing small probabilities.

Ranks approximate the threshold. Ties at the split preserve observation
order, so the two groups can contain equal merits. Constraints affect the
ranking only through the scalar merit. This implementation uses a fixed
set of variables. Repeated designs can be evaluated again. The search
provides no certificate of stationarity or global optimality.

Examples
--------
>>> from designoptpy.point import OptimizationProblem
>>> problem = OptimizationProblem.from_bounds(
...     lambda x: (x[:, 0] - 3)**2, [0], [0], [5], integer_variables=[0])
>>> result = tree_parzen_estimator(
...     problem, options=TreeParzenEstimatorOptions(max_evaluations=20, rng=3))
>>> result.point.tolist()
[3.0]
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from math import ceil

import numpy as np
from numpy.random import Generator

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, IntArray
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations, with_row_cap
from designoptpy.point.evaluation import EvaluationOptions
from designoptpy.point.methods._parzen import fit_parzen, validate_parzen_bounds
from designoptpy.point.methods._sequential_model import SequentialModelResult, SequentialSearch
from designoptpy.point.options import _validate_rng
from designoptpy.point.problem import OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    IterationRecord,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class TreeParzenEstimatorOptions(ImmutableArrayRecord):
    """Controls for :func:`tree_parzen_estimator`.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    gamma : float, default=0.2
        Lower quantile in [0.1, 0.25]. The first ``ceil(gamma * n)`` of the
        ``n`` finite observations in ascending merit order form the lower group.
    n_startup : int, default=10
        Initial design count, at least 2 and at least the number of supplied designs.
        Random draws fill the remaining rows.
    n_candidates : int, default=64
        Candidates scored per iteration, at least 1.
        Tradeoff: fewer draws cost less but can miss a high density ratio.
    multivariate : bool, default=True
        Draw all coordinates from the same mixture component. False selects
        components independently. This can lose associations between variables.
    max_evaluations : int, default=100
        Limit on combined objective and nonlinear constraint rows, at least 0.
    max_iterations : int, default=100
        Limit on trials after initialization, at least 0.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization and constraint terms. By default constraints add no penalty.
    rng : Generator | int | None, default=None
        NumPy generator, nonnegative seed, or None for fresh entropy.
    history_stride : int, default=1
        Keep the first, latest and every such iteration. At least 1.
    history_limit : int | None, default=None
        Keep at most this many recent records, at least 1. None keeps all retained records.
    retain_candidates : bool, default=True
        Keep the candidate designs and their log density ratios for each retained iteration.
    stop_callback : StopCallback | None, default=None
        Called after each completed iteration, including those omitted from history.
        True requests a stop.

    Raises
    ------
    TypeError, ValueError
        A field has the wrong type or lies outside its domain.
    """

    gamma: float = 0.2
    n_startup: int = 10
    n_candidates: int = 64
    multivariate: bool = True
    max_evaluations: int = 100
    max_iterations: int = 100
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    rng: Generator | int | None = None
    history_stride: int = 1
    history_limit: int | None = None
    retain_candidates: bool = True
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Check the quantile, counts and evaluation controls."""
        _normalize_real_fields(self)
        if not 0.1 <= self.gamma <= 0.25:
            raise ValueError("gamma must lie in [0.1, 0.25].")
        validate_integer(self.n_startup, "n_startup", minimum=2)
        validate_integer(self.n_candidates, "n_candidates", minimum=1)
        validate_integer(self.max_evaluations, "max_evaluations", minimum=0)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        if not isinstance(self.multivariate, bool):
            raise TypeError("multivariate must be a boolean.")
        if not isinstance(self.retain_candidates, bool):
            raise TypeError("retain_candidates must be a boolean.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        _validate_rng(self.rng)
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TreeParzenEstimatorIteration(IterationRecord):
    """One quantile split, its candidates and the observed trial.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Attributes
    ----------
    ranked_indices : IntArray
        Row indices into the result's ``observed_points`` in ascending merit order
        before this trial. The trial itself first enters the next fit if finite.
    split_index : int
        The first ``split_index`` rows of ``ranked_indices`` define the lower group.
    candidate_points : FloatArray | None
        One design per row in original units, or None when omitted.
    log_ratios : FloatArray | None
        Log density ratio per candidate in draw order, or None when omitted.
    trial_index : int
        Zero-based index of the first highest-scoring candidate.
    trial_point : FloatArray
        Evaluated candidate, shape (n_variables,).
    trial_value : float
        Observed merit, including positive infinity for a rejected trial.
    """

    ranked_indices: IntArray
    split_index: int
    candidate_points: FloatArray | None
    log_ratios: FloatArray | None
    trial_index: int
    trial_point: FloatArray
    trial_value: float


def tree_parzen_estimator(
    problem: OptimizationProblem, *, options: TreeParzenEstimatorOptions | None = None
) -> SequentialModelResult:
    """Minimize scalar merit by sampling and comparing bounded Parzen densities.

    Not yet in DesignOptRs: this contract can change in DesignOptPy alone.

    Parameters
    ----------
    problem : OptimizationProblem
        Finite box with finite widths. Each admissible integer must have magnitude
        below ``2**52`` so its half-unit bin edges are representable.
    options : TreeParzenEstimatorOptions | None
        None uses ``TreeParzenEstimatorOptions()``.

    Returns
    -------
    SequentialModelResult
        Best observation and its constraint witness. Each search step fits
        two densities and scores one batch of candidates.

    Raises
    ------
    ValueError
        The box, initial designs or callback outputs violate their contracts.
    """
    controls = TreeParzenEstimatorOptions() if options is None else options
    validate_parzen_bounds(problem.bounds.lower, problem.bounds.upper, problem.integer_variables)
    capped = with_row_cap(problem, controls.max_evaluations)
    return replace(_run(capped, options=controls), problem=problem)


@account_evaluations
def _run(
    problem: OptimizationProblem, *, options: TreeParzenEstimatorOptions
) -> SequentialModelResult:
    """Fit the two conditional densities before each new observation."""
    search = SequentialSearch(
        problem,
        initial_evaluations=options.n_startup,
        rng=options.rng,
        evaluation=options.evaluation,
    )
    history: list[TreeParzenEstimatorIteration] = []
    model_fits = acquisition_rows = 0
    for iteration in range(1, options.max_iterations + 1):
        if search.status is not None:
            break
        ranked = np.argsort(search.values, kind="stable")
        split = ceil(options.gamma * len(ranked))
        lower = fit_parzen(
            search.points[ranked[:split]],
            problem.bounds.lower,
            problem.bounds.upper,
            integer_variables=problem.integer_variables,
            multivariate=options.multivariate,
        )
        rest = fit_parzen(
            search.points[ranked[split:]],
            problem.bounds.lower,
            problem.bounds.upper,
            integer_variables=problem.integer_variables,
            multivariate=options.multivariate,
        )
        model_fits += 2
        candidates = lower.sample(options.n_candidates, rng=search.rng)
        log_ratios = lower.log_probability(candidates) - rest.log_probability(candidates)
        acquisition_rows += len(candidates)
        chosen = int(np.argmax(log_ratios))
        trial = candidates[chosen]
        observed = search.observe(trial)
        if observed is None:
            break
        history.append(
            TreeParzenEstimatorIteration(
                iteration=iteration,
                point=search.point,
                objective_value=search.value,
                ranked_indices=ranked,
                split_index=split,
                candidate_points=candidates if options.retain_candidates else None,
                log_ratios=log_ratios if options.retain_candidates else None,
                trial_index=chosen,
                trial_point=trial,
                trial_value=observed,
            )
        )
        _retain_history(history, options.history_stride, options.history_limit)
        if options.stop_callback is not None and options.stop_callback(history[-1]):
            search.status = OptimizationStatus.STOPPED
            break
    return search.result(history, model_fits=model_fits, acquisition_rows=acquisition_rows)
