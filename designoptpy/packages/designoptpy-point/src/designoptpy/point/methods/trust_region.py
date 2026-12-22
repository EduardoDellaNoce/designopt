# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Bounded Newton and quasi-Newton trust-region minimization of a scalar objective.

A trust-region method trusts its quadratic model only inside a ball around the design. The
model is ``m(p) = f(x) + g.T p + p.T B p / 2`` with the gradient g and the Hessian B. Each
trial minimizes the model approximately inside the trust radius, a Euclidean bound on the step
length, and then evaluates the objective there. The reduction ratio, the actual reduction
divided by the model reduction, decides two things. A ratio above the acceptance threshold
accepts the trial. A poor ratio shrinks the radius, and a good ratio at the boundary grows it.
A rejected trial keeps the design and its gradient. A stored Newton Hessian also stays
unchanged.

Quasi-Newton models start with the identity. Each trial displacement s and gradient
change y give a curvature observation, even when the trial fails the acceptance test.
The symmetric rank-one (SR1) update adds ``r r.T / (r.T s)`` with ``r = y - B s``.
This makes the new model satisfy the secant equation ``B_new s = y`` and permits negative
curvature. A zero residual already satisfies the equation. A residual nearly orthogonal
to s makes the division unreliable. Both cases leave B unchanged. The alternative
Broyden-Fletcher-Goldfarb-Shanno (BFGS) update uses Powell damping to keep B positive
definite (see :func:`~designoptpy.point.differentiation.damped_bfgs_hessian_update`).

Steihaug conjugate gradient (CG) solves ``B p = -g`` approximately. It stops on a small
residual, on negative curvature, at the trust boundary, or after one iteration per free
coordinate (the dimension limit). Each iteration needs only the product of B with a direction.
In matrix-free mode, CG accumulates B p alongside p and reuses the first product for the
Cauchy step. This avoids quadratic storage. Differences of gradients approximate these
products and can change the curvature test and the accepted steps.
Rounding or placing a coordinate on its bound can change the displacement. The solver
then evaluates the product for the actual step. Gradient differences stay on the free
coordinates, so the model treats motion of a held coordinate to its bound as linear.

Powell's dogleg method uses a dense, positive-definite model on the free coordinates.
The path follows the negative gradient to its line minimizer, then turns toward the
Newton point. The model decreases along both segments (Nocedal and Wright, §4.1).
The step ends at the first intersection with the trust boundary or at the Newton point
if it fits. If Cholesky factorization fails, only the negative-gradient path is used.
Nonpositive curvature along this path takes the step to the trust boundary.

The Moré-Sorensen method minimizes the dense model over the ball to rounding
accuracy. It adds a nonnegative shift λ to the diagonal of B. The shifted
matrix must be positive semidefinite and the step must solve ``(B + λI) p = -g``.
If the Newton step does not fit, safeguarded Newton iterations on the secular
equation seek a shift that puts the step on the sphere. At a singular shift
the shortest solution may lie inside. In the hard case a smallest-eigenvalue
direction completes the step. The certificate concerns the model on the free
coordinates only. The outer solver still tests first-order stationarity.

The generalized Lanczos trust-region (GLTR) method builds an orthonormal basis
for the Krylov subspace spanned by g, B g, B² g, and so on. Each new vector
needs one Hessian-vector product. Moré-Sorensen solves the resulting tridiagonal
model after each expansion, even beyond the first boundary hit. If B maps
the subspace into itself, no new direction remains. This breakdown can miss
negative curvature orthogonal to the subspace even with a zero residual.

Bounds:

- A coordinate is held when its negative gradient points out of the box and it lies at its
  bound, or within a relative rounding band of it. Each method keeps its step zero. The trial
  places the coordinate exactly on that bound, so the next stationarity test finds it blocked.
- The step is truncated at the first box boundary. The method compares it with the Cauchy
  step, the model minimizer along the projected negative gradient inside the radius and the
  box, and keeps the larger model decrease. This gives an approximate solution of the
  box-constrained subproblem.

The stationarity test is that of the other gradient methods
(:mod:`designoptpy.point.methods`). The method tests it at the initial design and
after each accepted trial; it has no objective-change stop rule. The dense Hessian suits small
or moderate numbers of variables.

Examples
--------
>>> import numpy as np
>>> from designoptpy.point.problem import OptimizationProblem
>>> from designoptpy.point.methods.trust_region import TrustRegionOptions, trust_region
>>> problem = OptimizationProblem.from_bounds(
...     objective=lambda points: (points[:, 0] - 1.0)**2,
...     initial_design=[0.0], lower=[-2.0], upper=[2.0])
>>> result = trust_region(problem)
>>> np.allclose(result.point, [1.0], atol=1e-4)
True
>>> result.history[0].predicted_reduction > 0.0
True
>>> result = trust_region(problem, options=TrustRegionOptions(hessian="sr1"))
>>> result.success, result.counts.hessian
(True, 0)
>>> trial = trust_region(problem, options=TrustRegionOptions(subproblem="dogleg")).history[0]
>>> trial.subproblem_fallback, trial.cg_iterations
(False, 0)
>>> options = TrustRegionOptions(subproblem="more-sorensen", initial_radius=0.5)
>>> trial = trust_region(problem, options=options).history[0]
>>> trial.ball_optimal and trial.lambda_ > 0
True
>>> trial = trust_region(problem, options=TrustRegionOptions(subproblem="gltr"),
...                      hessian_vector_function=lambda x, v: 2 * v).history[0]
>>> trial.subspace_converged, trial.ball_optimal
(True, None)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.linalg import cho_solve

from designoptpy.core.arrays import FloatArray, ImmutableArrayRecord, as_float_array
from designoptpy.core.choices import parse_choice
from designoptpy.core.numdiff import DerivativeResult
from designoptpy.core.validation import validate_integer
from designoptpy.point._accounting import account_evaluations
from designoptpy.point.differentiation import (
    DEFAULT_GRADIENT_STEP,
    DEFAULT_HESSIAN_STEP,
    FirstDerivativeStencil,
    HessianVectorFunction,
    _evaluation_batch_size,
    _positive_coordinate_control,
    _relative_points,
    damped_bfgs_hessian_update,
    hessian_vector_product,
)
from designoptpy.point.evaluation import EvaluationOptions, ObjectiveEvaluator
from designoptpy.point.factorization import bunch_kaufman
from designoptpy.point.methods._gltr import _gltr_step, _LanczosSolution
from designoptpy.point.methods._gradient import (
    GradientFunction,
    _bounded_step_point,
    _budget_message,
    _evaluate_design,
    _gradient,
    _gradient_difference_hessian,
    _objective_hessian,
    _projected_gradient,
    _single_initial_point,
)
from designoptpy.point.methods._more_sorensen import _BallSolution, _more_sorensen_step
from designoptpy.point.methods.modified_newton import HessianFunction
from designoptpy.point.problem import OptimizationProblem, _normalize_real_fields
from designoptpy.point.results import (
    EvaluationBudgetExceededError,
    EvaluationCounts,
    GradientIteration,
    GradientOptimizationResult,
    ObjectiveEvaluation,
    OptimizationStatus,
    StopCallback,
    _retain_history,
)


@dataclass(frozen=True, slots=True, eq=False)
class TrustRegionOptions(ImmutableArrayRecord):
    """Options of :func:`trust_region`.

    The derivative fields have the meaning of the same fields of
    :class:`designoptpy.point.LocalOptions` and :class:`designoptpy.point.ModifiedNewtonOptions`,
    which also state their tradeoffs.

    Attributes
    ----------
    max_iterations : int, default=100
        Largest number of trials, rejected trials included, at least 0.
    gradient_tolerance : float, default=1e-6
        Relative tolerance of the stationarity test, finite and at least 0 (see
        :mod:`designoptpy.point.methods`).
    gradient_step : float | FloatArray, default=cbrt(eps)
        Finite-difference step of the gradient, positive and finite, one scalar or one value per
        design variable. The default, about ``6.1e-6``, balances the truncation
        and rounding errors of the three-point stencil.
    hessian : {"exact", "sr1", "bfgs"}, default="exact"
        "exact" uses a Hessian or its products from callbacks or finite differences.
        "sr1" and "bfgs" update a dense model from gradients before the stop callback.
        Tradeoff: updates avoid Hessian evaluations but need gradients even at rejected
        trials. Approximate curvature can change the steps and termination.
        Updates exclude Hessian callbacks, product schemes and Hessian stencil choices.
    hessian_step : float | FloatArray, default=1e-4
        Finite-difference step of the Hessian, positive and finite, one scalar or one value per
        design variable. The default, near ``eps**(1/4)``, balances the errors of a
        second difference. Set it to match ``hessian_relative_points``.
    two_probe_mixed_derivatives : bool, default=False
        True estimates each mixed Hessian entry with two probes instead of four: ``n**2 + n``
        objective rows per interior Hessian instead of ``2 n**2``. Tradeoff: larger truncation
        and rounding errors, so iterates, counts, and statuses can change. It raises ValueError
        with ``hessian_relative_points``.
    hessian_from_gradient : bool, default=False
        True differences ``gradient_function`` for a missing Hessian: two gradient calls per
        free coordinate and no objective row, and ``counts.gradient`` includes them. False
        differences the objective, about ``2 n**2`` rows. Tradeoff: other truncation and
        rounding errors, so iterates, counts, and statuses can change. It requires
        ``gradient_function`` and no ``hessian_function`` (else :func:`trust_region` raises
        ValueError), and it raises ValueError with ``hessian_relative_points``.
    hessian_vector_difference : {"one-sided", "central"} | None, default=None
        None keeps the dense Hessian unless a product callback is supplied. A scheme uses
        :func:`~designoptpy.point.hessian_vector_product` with ``gradient_function`` instead.
        Tradeoff: one or two gradient probes per product save Hessian storage but
        introduce differencing errors. The choice can change iterates and termination.
    typical_x : float | FloatArray, default=1.0
        Typical coordinate magnitude of the relative step scale ``max(|x_i|, typical_x[i])``,
        positive and finite, one scalar or one value per design variable.
    use_relative_step_size : bool, default=True
        True scales each step by ``max(|x_i|, typical_x[i])``; False uses the steps as absolute
        steps.
    first_derivative_stencil : {"three-point", "two-point"}, default="three-point"
        Finite-difference stencil of the gradient. ``"two-point"`` costs about half the rows,
        with truncation error ``O(h)`` instead of ``O(h**2)``.
    gradient_relative_points : tuple[int, ...] | None, default=None
        None keeps the nominal gradient stencil. A tuple of at least two distinct integers
        selects a general stencil of :func:`designoptpy.core.numdiff.gradient`. It raises
        ValueError with ``first_derivative_stencil="two-point"``.
    hessian_relative_points : tuple[int, ...] | None, default=None
        None keeps the nominal three-point Hessian stencil. A tuple of at least three distinct
        integers selects a general stencil of :func:`designoptpy.core.numdiff.hessian`, about
        ``(k - 1)**2`` rows per coordinate pair for ``k`` offsets. The gradient keeps its own
        sweep.
    evaluation_batch_size : int | None, default=1
        Largest number of finite-difference probe rows in one objective call: ``1`` (one row
        per call), an integer ``k >= 2``, or None (the whole gradient or Hessian sweep in one
        call).
    initial_radius : float, default=1.0
        Trust radius of the first trial, positive and finite, with
        ``minimum_radius <= initial_radius <= maximum_radius``.
    maximum_radius : float, default=100.0
        Largest trust radius, positive and finite.
    minimum_radius : float, default=1e-12
        Smallest trust radius, positive and finite. A radius below it stops the run with
        NO_FEASIBLE_STEP.
    acceptance_threshold : float, default=0.1
        A trial is accepted when its reduction ratio exceeds this value, in (0, 0.25). The radius
        update is fixed (Nocedal and Wright, Algorithm 4.1): a ratio below 0.25 shrinks the
        radius to a quarter; a ratio above 0.75 doubles it, up to ``maximum_radius``, when the
        step reaches at least 0.9 times the radius.
    subproblem : {"steihaug-cg", "dogleg", "more-sorensen", "gltr"}, default="steihaug-cg"
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        ``"more-sorensen"`` checks optimality on the trust ball.
        Tradeoff: dogleg factors the dense model to reach the Newton point directly.
        Moré-Sorensen also computes eigenvectors when the Newton test fails.
        Both can cost more than Steihaug conjugate gradient (CG) and change termination.
        Both exclude ``hessian_vector_difference`` and ``hessian_vector_function``.
        ``"gltr"`` accepts dense models or products. It can improve on the first boundary
        step but stores each Lanczos vector and product and factors each reduced model.
    cg_tolerance : float, default=0.1
        CG stops when the residual norm falls to ``cg_tolerance`` times its initial value, in
        (0, 1).
    gltr_tolerance : float, default=1e-6
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Relative tolerance for the shifted residual in GLTR, in (0, 1).
        Tradeoff: a larger tolerance can save products but miss useful curvature.
    retain_derivatives : bool, default=True
        True keeps the gradient, the trial step, and the Hessian in each record. False stores
        empty arrays, so the history no longer grows with ``n_variables**2`` per trial. Results,
        counts, and statuses do not change.
    retain_derivative_records : bool, default=False
        True keeps the finite-difference records of the derivatives that a trial computed
        (``gradient_record``, ``hessian_record``). Tradeoff: about ``2 n`` rows for a gradient
        and ``2 n**2`` rows for a Hessian, of ``n`` coordinates each. Iterates, counts, and
        statuses do not change.
    history_stride : int, default=1
        Keep the first, the latest, and every ``history_stride``-th record, at least 1.
    history_limit : int | None, default=None
        Keep only this many of the most recent records, at least 1. None keeps all. Counts and
        ``n_iterations`` include every trial.
    evaluation : EvaluationOptions, default=EvaluationOptions()
        Scalarization and constraint merit terms.
    stop_callback : StopCallback | None, default=None
        Called after each completed trial, a rejected trial included. A True return stops the
        run with STOPPED.

    Raises
    ------
    TypeError, ValueError
        A field has an unsupported type or a value outside its domain.
    """

    max_iterations: int = 100
    gradient_tolerance: float = 1e-6
    gradient_step: float | FloatArray = DEFAULT_GRADIENT_STEP
    hessian: Literal["exact", "sr1", "bfgs"] = field(default="exact", kw_only=True)
    hessian_step: float | FloatArray = DEFAULT_HESSIAN_STEP
    two_probe_mixed_derivatives: bool = False
    hessian_from_gradient: bool = False
    hessian_vector_difference: Literal["one-sided", "central"] | None = field(
        default=None, kw_only=True
    )
    typical_x: float | FloatArray = 1.0
    use_relative_step_size: bool = True
    first_derivative_stencil: FirstDerivativeStencil = "three-point"
    gradient_relative_points: tuple[int, ...] | None = None
    hessian_relative_points: tuple[int, ...] | None = None
    evaluation_batch_size: int | None = 1
    initial_radius: float = 1.0
    maximum_radius: float = 100.0
    minimum_radius: float = 1e-12
    acceptance_threshold: float = 0.1
    subproblem: Literal["steihaug-cg", "dogleg", "more-sorensen", "gltr"] = field(
        default="steihaug-cg", kw_only=True
    )
    cg_tolerance: float = 0.1
    gltr_tolerance: float = field(default=1e-6, kw_only=True)
    retain_derivatives: bool = True
    retain_derivative_records: bool = False
    history_stride: int = 1
    history_limit: int | None = None
    evaluation: EvaluationOptions = field(default_factory=EvaluationOptions)
    stop_callback: StopCallback | None = None

    def __post_init__(self) -> None:
        """Validate the fields; the class docstring states their domains."""
        _normalize_real_fields(self)
        validate_integer(self.max_iterations, "max_iterations", minimum=0)
        validate_integer(self.history_stride, "history_stride", minimum=1)
        if self.history_limit is not None:
            validate_integer(self.history_limit, "history_limit", minimum=1)
        for name in ("gradient_step", "hessian_step", "typical_x"):
            object.__setattr__(self, name, _positive_coordinate_control(getattr(self, name), name))
        for name in ("initial_radius", "maximum_radius", "minimum_radius"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive.")
        if not self.minimum_radius <= self.initial_radius <= self.maximum_radius:
            raise ValueError("initial_radius must lie between minimum_radius and maximum_radius.")
        if not np.isfinite(self.gradient_tolerance) or self.gradient_tolerance < 0.0:
            raise ValueError("gradient_tolerance must be finite and nonnegative.")
        if not 0.0 < self.acceptance_threshold < 0.25:
            raise ValueError("acceptance_threshold must lie strictly between zero and 0.25.")
        if not 0.0 < self.cg_tolerance < 1.0:
            raise ValueError("cg_tolerance must lie strictly between zero and one.")
        if not 0.0 < self.gltr_tolerance < 1.0:
            raise ValueError("gltr_tolerance must lie strictly between zero and one.")
        if not isinstance(self.evaluation, EvaluationOptions):
            raise TypeError("evaluation must be EvaluationOptions.")
        for name in (
            "use_relative_step_size",
            "two_probe_mixed_derivatives",
            "hessian_from_gradient",
            "retain_derivatives",
            "retain_derivative_records",
        ):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a boolean.")
        object.__setattr__(
            self,
            "first_derivative_stencil",
            parse_choice(
                self.first_derivative_stencil,
                ("three-point", "two-point"),
                name="first_derivative_stencil",
            ),
        )
        for name, minimum in (("gradient_relative_points", 2), ("hessian_relative_points", 3)):
            object.__setattr__(self, name, _relative_points(getattr(self, name), name, minimum))
        object.__setattr__(
            self, "evaluation_batch_size", _evaluation_batch_size(self.evaluation_batch_size)
        )
        if (
            self.gradient_relative_points is not None
            and self.first_derivative_stencil == "two-point"
        ):
            raise ValueError(
                'gradient_relative_points conflicts with first_derivative_stencil="two-point".'
            )
        for name in ("two_probe_mixed_derivatives", "hessian_from_gradient"):
            if self.hessian_relative_points is not None and getattr(self, name):
                raise ValueError(f"hessian_relative_points conflicts with {name}=True.")
        if self.hessian_vector_difference is not None:
            object.__setattr__(
                self,
                "hessian_vector_difference",
                parse_choice(
                    self.hessian_vector_difference,
                    ("one-sided", "central"),
                    name="hessian_vector_difference",
                ),
            )
        object.__setattr__(
            self, "hessian", parse_choice(self.hessian, ("exact", "sr1", "bfgs"), name="hessian")
        )
        object.__setattr__(
            self,
            "subproblem",
            parse_choice(
                self.subproblem,
                ("steihaug-cg", "dogleg", "more-sorensen", "gltr"),
                name="subproblem",
            ),
        )
        if (
            self.subproblem in ("dogleg", "more-sorensen")
            and self.hessian_vector_difference is not None
        ):
            raise ValueError(
                f'subproblem="{self.subproblem}" conflicts with hessian_vector_difference.'
            )
        if self.hessian != "exact" and (
            self.hessian_vector_difference is not None
            or self.hessian_from_gradient
            or self.hessian_relative_points is not None
            or self.two_probe_mixed_derivatives
        ):
            raise ValueError(
                "hessian_vector_difference, hessian_from_gradient, hessian_relative_points "
                'and two_probe_mixed_derivatives require hessian="exact".'
            )
        if self.stop_callback is not None and not callable(self.stop_callback):
            raise TypeError("stop_callback must be callable when supplied.")
        ImmutableArrayRecord.__post_init__(self)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TrustRegionIteration(GradientIteration):
    """One trust-region trial, its model agreement, and the retained design.

    ``gradient`` and ``hessian`` belong to ``starting_point``; ``point`` is the retained design.
    ``search_direction`` is the trial displacement ``trial_point - starting_point``, and
    ``step_size`` is 1 on acceptance and 0 on rejection.

    Attributes
    ----------
    hessian : FloatArray
        Hessian model for this trial, shape (n_variables, n_variables). Shape (0, 0)
        when ``retain_derivatives`` is False or the solve is matrix-free.
    hessian_update_skipped : bool | None
        True when this trial skips the update. A zero step, infinite merit or denied
        trial gradient prevents an update. SR1 also skips a zero denominator or
        ``|r.T s| < 1e-8 ||s|| ||r||``. For BFGS see
        :class:`~designoptpy.point.differentiation.BfgsUpdateRecord`.
        False after an update. None for ``hessian="exact"``.
    hessian_inertia : tuple[int, int, int] | None
        Positive, negative and zero eigenvalue counts of the model used for this trial.
        Only retained quasi-Newton models incur the cubic cost of factoring the matrix.
        None otherwise or if the factorization exceeds the floating-point range.
    trial_point : FloatArray
        Evaluated trial design. Held and reached coordinates lie exactly on their bounds.
    trial_objective_value : float
        Evaluator scalar at ``trial_point``.
    trust_radius, next_trust_radius : float
        Radius of this trial, and the radius after the agreement test.
    predicted_reduction, actual_reduction : float
        Model and objective reductions of the trial, also after a rejection.
    reduction_ratio : float | None
        ``actual_reduction / predicted_reduction``; None when the model predicts no positive
        reduction.
    step_accepted : bool
        True when the trial became the retained design.
    cg_iterations : int
        Conjugate-gradient iterations of the trial, zero for other methods.
    cg_stop_reason : str
        ``"residual_tolerance"``, ``"negative_curvature"``, ``"trust_boundary"``, or
        ``"dimension_limit"``. Other methods report ``"not_run"``.
    gltr_iterations : int
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Number of Lanczos vectors generated. Zero for other methods.
    gltr_stop_reason : str
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        ``"dimension_limit"`` at the free dimension, ``"breakdown"`` when no independent
        direction remains, or ``"residual_tolerance"`` for earlier convergence.
        Other methods report ``"not_run"``.
    subspace_converged : bool | None
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        True when the GLTR step before box truncation and Cauchy comparison satisfies
        ``||g + B p + λ p|| <= gltr_tolerance * ||g||`` on the free coordinates.
        This test uses the stored products and the reduced shift λ. It cannot certify
        optimality over the full ball. None for other methods.
    lambda_ : float | None
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Nonnegative Moré-Sorensen shift λ before box truncation. None for other methods.
    hard_case : bool | None
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        True when Moré-Sorensen added a null-space component at the singular shift.
        None for other methods.
    secular_iterations : int
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        Shift trials for the secular equation. Zero if no iteration was needed.
    ball_optimal : bool | None
        Not yet in DesignOptRs: this contract can change in DesignOptPy alone.
        True when the actual step passes the Moré-Sorensen conditions on the free
        coordinates. A positive shift requires a boundary step. The relative tolerance
        is 128 machine epsilons per free coordinate for the radius and scaled equation
        residual. Box truncation or motion of a held coordinate invalidates the check.
        None for other methods.
    subproblem_fallback : bool
        True when Cholesky factorization failed and dogleg used the Cauchy step.
    used_cauchy_step : bool
        True for a subproblem fallback or when the Cauchy step improved on the
        box-truncated step. A regular first segment of the dogleg path is neither.
    hessian_record : DerivativeResult | None
        Finite-difference record of a Hessian that this trial computed, with
        ``retain_derivative_records=True``; its ``values[0, 0]`` equals ``hessian``. None
        otherwise, including for callbacks, gradient differences or quasi-Newton updates.
        Both derivative records describe the starting design. After a rejection the
        solver reuses its derivatives, so both records are None.
    """

    hessian: FloatArray
    trial_point: FloatArray
    trial_objective_value: float
    trust_radius: float
    next_trust_radius: float
    predicted_reduction: float
    actual_reduction: float
    reduction_ratio: float | None
    step_accepted: bool
    cg_iterations: int
    cg_stop_reason: str
    used_cauchy_step: bool
    hessian_record: DerivativeResult | None = None
    hessian_update_skipped: bool | None = None
    hessian_inertia: tuple[int, int, int] | None = None
    subproblem_fallback: bool = False
    gltr_iterations: int = 0
    gltr_stop_reason: str = "not_run"
    subspace_converged: bool | None = None
    lambda_: float | None = None
    hard_case: bool | None = None
    secular_iterations: int = 0
    ball_optimal: bool | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TrustRegionResult(GradientOptimizationResult):
    """Result of :func:`trust_region` with the trust radius of its next trial.

    Attributes
    ----------
    final_radius : float
        Radius of the next trial: ``initial_radius`` when no trial completed, else
        ``next_trust_radius`` of the last completed trial, also after STOPPED and after the
        radius fell below ``minimum_radius``. A budget denial inside a trial keeps the radius of
        that trial. Independent of history retention. ``solve(..., return_best_feasible=True)``
        keeps it, because it describes the solver run, as ``solver_status`` does.
    """

    final_radius: float


@account_evaluations
def trust_region(
    problem: OptimizationProblem,
    *,
    options: TrustRegionOptions | None = None,
    gradient_function: GradientFunction | None = None,
    hessian_function: HessianFunction | None = None,
    hessian_vector_function: HessianVectorFunction | None = None,
) -> TrustRegionResult:
    """Minimize a bounded problem with Newton or quasi-Newton trust-region trials.

    The module docstring explains the method and its limits. Status meanings are on
    :class:`~designoptpy.point.OptimizationStatus`. NO_FEASIBLE_STEP here means that the radius
    fell below ``minimum_radius``, or that only motion within rounding of active bounds remains.
    NUMERICAL_ERROR includes a failed Lanczos calculation or an unverified Moré-Sorensen step.

    Parameters
    ----------
    problem : OptimizationProblem
        Continuous problem with one initial design. Bounds can be finite or outward infinite.
    options : TrustRegionOptions | None
        Solver controls; None uses the defaults.
    gradient_function : GradientFunction | None
        Optional gradient callback (:data:`GradientFunction`). None uses bound-aware finite
        differences.
    hessian_function : HessianFunction | None
        Optional dense Hessian callback (:data:`HessianFunction`). A dense Newton solve without it
        differences the objective or, with ``options.hessian_from_gradient``, the gradient.
    hessian_vector_function : HessianVectorFunction | None
        Product ``(point, vector) -> Hessian(point) @ vector`` for the evaluator scalar.
        Supply a symmetric linear operator. The solver cannot check symmetry without
        forming the matrix. None permits ``options.hessian_vector_difference`` or a dense solve.

    Returns
    -------
    TrustRegionResult
        Final design, status, counts, and the retained :class:`TrustRegionIteration` records.
        ``counts.subproblems`` counts each attempted step solve once, including a fallback
        or a later denial of the trial evaluation. ``counts.hessian`` counts
        dense Hessian evaluations and excludes quasi-Newton updates.
        ``projected_gradient_norm`` is None when the solver stops before the new gradient.
        A denied initial evaluation leaves the initial design with a NaN objective.

    Raises
    ------
    TypeError, ValueError
        A derivative callback returns an invalid value (see :data:`GradientFunction` and
        :data:`HessianFunction`), or ``options.hessian_from_gradient`` is set without
        ``gradient_function`` or together with ``hessian_function``. Matrix-free products
        conflict with dogleg, Moré-Sorensen and dense Hessian controls. Gradient differences need a
        gradient callback and a feasible probe along each product direction. Quasi-Newton updates
        conflict with either Hessian callback.
    FloatingPointError
        A quasi-Newton update, dogleg calculation or dense Cauchy step exceeds the
        floating-point range.
    """
    options = TrustRegionOptions() if options is None else options
    quasi_newton = options.hessian != "exact"
    if quasi_newton and (hessian_function is not None or hessian_vector_function is not None):
        raise ValueError('hessian_function and hessian_vector_function require hessian="exact".')
    difference = options.hessian_vector_difference
    if hessian_vector_function is not None and not callable(hessian_vector_function):
        raise TypeError("hessian_vector_function must be callable.")
    matrix_free = hessian_vector_function is not None or difference is not None
    if options.subproblem in ("dogleg", "more-sorensen") and hessian_vector_function is not None:
        raise ValueError(
            f'subproblem="{options.subproblem}" conflicts with hessian_vector_function.'
        )
    if difference is not None and (
        gradient_function is None or hessian_vector_function is not None
    ):
        raise ValueError(
            "hessian_vector_difference requires gradient_function and no hessian_vector_function."
        )
    if matrix_free and (
        hessian_function is not None
        or options.hessian_from_gradient
        or options.hessian_relative_points is not None
        or options.two_probe_mixed_derivatives
    ):
        raise ValueError(
            "Matrix-free products conflict with hessian_function, hessian_from_gradient, "
            "hessian_relative_points and two_probe_mixed_derivatives."
        )
    if options.hessian_from_gradient and (
        gradient_function is None or hessian_function is not None
    ):
        raise ValueError(
            "hessian_from_gradient requires gradient_function and no hessian_function."
        )
    evaluator = ObjectiveEvaluator(problem, options.evaluation)
    current = _single_initial_point(problem)
    initial_point = current.copy()
    initial_value = current_value = float("nan")
    current_record: ObjectiveEvaluation | None = None
    radius = options.initial_radius
    history: list[TrustRegionIteration] = []
    gradient_count = hessian_count = subproblem_solves = 0
    product_count = 0

    completed_iterations = 0
    status = OptimizationStatus.MAX_ITERATIONS
    message = "Maximum iterations reached."
    gradient: FloatArray | None = None
    # The record of the gradient that the next iteration record describes; a trial after a
    # rejected one reuses the gradient of the unchanged design, so its record holds None.
    gradient_record: DerivativeResult | None = None
    stationarity_scale = 1.0
    # Projected-gradient norm at the current design; None after a move without a new gradient.
    final_norm: float | None = None
    # A Newton matrix belongs to the current design. A quasi-Newton model spans trials.
    hessian: FloatArray | None = None
    lower, upper = problem.bounds.lower, problem.bounds.upper

    def gradient_at(point: FloatArray, value: float) -> tuple[FloatArray, DerivativeResult | None]:
        """Protect the base gradient from callbacks that reuse a buffer at other points."""
        nonlocal gradient_count
        count_call = (matrix_free or quasi_newton) and gradient_function is not None
        if count_call:
            gradient_count += 1
        values, record = _gradient(
            evaluator.scalar,
            point,
            options.gradient_step,
            gradient_function,
            problem.bounds,
            value_at_point=value,
            typical_x=options.typical_x,
            objective_rows=evaluator.values,
            stencil=options.first_derivative_stencil,
            relative_points=options.gradient_relative_points,
            use_relative_step_size=options.use_relative_step_size,
            evaluation_batch_size=options.evaluation_batch_size,
            retain_record=options.retain_derivative_records,
        )
        if count_call:
            return values.copy(), record
        gradient_count += 1
        return values, record

    def probe_gradient(point: FloatArray) -> FloatArray:
        """Count each call even if the budget interrupts a central difference."""
        nonlocal gradient_count
        assert gradient_function is not None
        gradient_count += 1
        return gradient_function(evaluator.scalar, point)

    def matrix_free_product(vector: FloatArray) -> FloatArray:
        """Apply the Hessian at the current design and count each completed product."""
        nonlocal product_count
        product = hessian_vector_product(
            current,
            vector,
            hessian_vector_function=hessian_vector_function,
            gradient=probe_gradient if difference is not None else None,
            gradient_at_point=gradient if difference is not None else None,
            bounds=problem.bounds,
            difference=difference or "one-sided",
        )
        product_count += int(np.any(vector))
        return product

    try:
        current_value, current_record = _evaluate_design(evaluator, current, True)
        initial_value = current_value
        for iteration in range(1, options.max_iterations + 1):
            # Differentiate at the initial design. Later trials use the gradient of the last
            # accepted design.
            if gradient is None:
                gradient, gradient_record = gradient_at(current, current_value)
                # Converge at first-order stationarity: a small projected gradient.
                projected, _ = _projected_gradient(gradient, current, problem.bounds)
                stationarity = float(np.linalg.norm(projected, ord=np.inf))
                final_norm = stationarity
                stationarity_scale = max(1.0, stationarity)
                if stationarity <= options.gradient_tolerance * stationarity_scale:
                    status = OptimizationStatus.CONVERGED
                    message = _stationarity_message(
                        stationarity, options.gradient_tolerance * stationarity_scale
                    )
                    break

            # Only a newly computed Hessian has a record in this iteration.
            hessian_record: DerivativeResult | None = None
            if hessian is None and quasi_newton:
                hessian = np.eye(current.size)
            if hessian is None and options.hessian_from_gradient:
                assert gradient_function is not None
                hessian, gradient_calls = _gradient_difference_hessian(
                    evaluator.scalar,
                    current,
                    gradient,
                    gradient_function,
                    options.gradient_step,
                    options.typical_x,
                    problem.bounds,
                    use_relative_step_size=options.use_relative_step_size,
                )
                gradient_count += gradient_calls
                hessian_count += 1
            if hessian is None and not matrix_free:
                if hessian_function is None:
                    _, hessian, hessian_record = _objective_hessian(
                        evaluator.scalar,
                        evaluator.values,
                        current,
                        options.hessian_step,
                        problem.bounds,
                        value_at_point=current_value,
                        typical_x=options.typical_x,
                        relative_points=options.hessian_relative_points,
                        use_relative_step_size=options.use_relative_step_size,
                        evaluation_batch_size=options.evaluation_batch_size,
                        two_probe_mixed=options.two_probe_mixed_derivatives,
                        with_gradient=False,
                        retain_record=options.retain_derivative_records,
                    )
                else:
                    hessian = as_float_array(
                        hessian_function(evaluator.scalar, current.copy()),
                        name="hessian_function",
                    )
                hessian_count += 1
                if hessian.shape != (current.size, current.size) or not np.all(
                    np.isfinite(hessian)
                ):
                    raise ValueError(
                        "hessian_function must return a finite square variable matrix."
                    )
                # A Hessian is symmetric: accept rounding-level asymmetry and use the symmetric
                # part. Halving before the addition keeps every finite entry finite.
                with np.errstate(over="ignore", invalid="ignore"):
                    asymmetry = float(np.max(np.abs(hessian - hessian.T)))
                if not asymmetry <= 1e-8 * float(np.max(np.abs(hessian))):
                    raise ValueError("hessian_function must return a symmetric matrix.")
                hessian = 0.5 * hessian + 0.5 * hessian.T

            # Hold a coordinate at a bound, or within a relative rounding band of it, whose
            # negative gradient points out of the box. A coordinate one floating-point step
            # inside a bound must not limit the motion of the other coordinates.
            # The band is eight machine epsilons times the larger magnitude of the coordinate
            # and the bound. An infinite bound has no band, so its magnitude does not enter
            # the band width.
            bound_roundoff = 8.0 * np.finfo(np.float64).eps
            finite_lower, finite_upper = np.isfinite(lower), np.isfinite(upper)
            lower_band = bound_roundoff * np.maximum(
                np.abs(current), np.where(finite_lower, np.abs(lower), 0.0)
            )
            upper_band = bound_roundoff * np.maximum(
                np.abs(current), np.where(finite_upper, np.abs(upper), 0.0)
            )
            near_lower = finite_lower & (current <= lower + lower_band)
            near_upper = finite_upper & (current >= upper - upper_band)
            held_lower = near_lower & (gradient > 0.0)
            held_upper = near_upper & (gradient < 0.0)
            # Solve on coordinates where the negative gradient permits movement inside the box.
            free = ~(held_lower | held_upper | (lower == upper))
            projected_gradient = gradient.copy()
            projected_gradient[~free] = 0.0
            if not np.any(projected_gradient):
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = "Only roundoff-sized bound motion remains before stationarity."
                break

            subproblem_solves += 1
            subproblem_fallback = False
            cg_stop_reason = "not_run"
            cg_iterations = 0
            displacement = np.zeros_like(current)
            displacement_product = np.zeros_like(current) if matrix_free else None
            first_product: FloatArray | None = None
            cauchy_direction = -projected_gradient
            ball: _BallSolution | None = None
            lanczos: _LanczosSolution | None = None
            if options.subproblem in ("dogleg", "more-sorensen"):
                assert hessian is not None
                # A unit direction keeps the line minimizer in units of step length.
                with np.errstate(over="raise", invalid="raise"):
                    gradient_norm = float(np.hypot.reduce(projected_gradient))
                    cauchy_direction /= gradient_norm
                    curvature = float(cauchy_direction @ hessian @ cauchy_direction)
                cauchy_length = radius
                if curvature > 0.0:
                    cauchy_length = min(radius, gradient_norm / curvature)
                free_hessian = hessian[np.ix_(free, free)]
                if options.subproblem == "more-sorensen":
                    try:
                        ball = _more_sorensen_step(free_hessian, gradient[free], radius)
                    except FloatingPointError as error:
                        status = OptimizationStatus.NUMERICAL_ERROR
                        message = f"Moré-Sorensen subproblem failed. {error}"
                        break
                    displacement[free] = ball.step
                else:
                    displacement[free], subproblem_fallback = _dogleg_step(
                        free_hessian,
                        gradient[free],
                        cauchy_length * cauchy_direction[free],
                        cauchy_length,
                        radius,
                    )
            elif options.subproblem == "gltr":
                try:
                    lanczos = _gltr_step(
                        projected_gradient,
                        free,
                        hessian.__matmul__ if hessian is not None else matrix_free_product,
                        radius,
                        options.gltr_tolerance,
                    )
                except FloatingPointError as error:
                    status = OptimizationStatus.NUMERICAL_ERROR
                    message = f"GLTR subproblem failed. {error}"
                    break
                displacement = lanczos.step
                displacement_product = lanczos.product
                cauchy_direction = lanczos.cauchy_direction
                first_product = lanczos.first_product
                cauchy_length = lanczos.cauchy_length
            else:
                residual = projected_gradient
                direction = -residual
                residual_squared = float(residual @ residual)
                residual_target = options.cg_tolerance * np.sqrt(residual_squared)
                cg_stop_reason = "dimension_limit"
                for cg_iteration in range(1, int(np.count_nonzero(free)) + 1):
                    cg_iterations = cg_iteration
                    if hessian is not None:
                        hessian_direction = hessian @ direction
                    else:
                        hessian_direction = matrix_free_product(direction)
                        if cg_iteration == 1:
                            first_product = hessian_direction
                    hessian_direction[~free] = 0.0
                    curvature = float(direction @ hessian_direction)
                    direction_squared = float(direction @ direction)
                    cross = float(displacement @ direction)
                    # The positive root of ||p + tau*d|| = radius reaches the boundary.
                    discriminant = cross**2 + direction_squared * max(
                        0.0, radius**2 - float(displacement @ displacement)
                    )
                    boundary_length = (-cross + np.sqrt(discriminant)) / direction_squared
                    step_length = (
                        boundary_length if curvature <= 0.0 else residual_squared / curvature
                    )
                    reached_boundary = step_length >= boundary_length
                    if reached_boundary:
                        step_length = boundary_length
                    displacement = displacement + step_length * direction
                    if displacement_product is not None:
                        displacement_product += step_length * hessian_direction
                    if reached_boundary:
                        cg_stop_reason = (
                            "negative_curvature" if curvature <= 0.0 else "trust_boundary"
                        )
                        break
                    residual = residual + step_length * hessian_direction
                    next_residual_squared = float(residual @ residual)
                    if np.sqrt(next_residual_squared) <= residual_target:
                        cg_stop_reason = "residual_tolerance"
                        break
                    direction = -residual + (next_residual_squared / residual_squared) * direction
                    residual_squared = next_residual_squared

                # The first CG direction is the Cauchy direction.
                cauchy_length = radius / float(np.linalg.norm(cauchy_direction))
                if hessian is not None:
                    curvature = float(cauchy_direction @ hessian @ cauchy_direction)
                else:
                    assert first_product is not None
                    curvature = float(cauchy_direction @ first_product)
                if curvature > 0.0:
                    cauchy_length = min(
                        cauchy_length, float(projected_gradient @ projected_gradient) / curvature
                    )

            # Truncation satisfies bounds but can reduce the predicted improvement.
            # Compare the projected-gradient Cauchy candidate to retain a model decrease.
            box_fraction = min(1.0, float(problem.bounds.maximum_step(current, displacement)[0]))
            displacement = box_fraction * displacement
            cauchy_length = min(
                cauchy_length, float(problem.bounds.maximum_step(current, cauchy_direction)[0])
            )
            cauchy_step = cauchy_length * cauchy_direction
            if hessian is not None:
                displacement_product = displacement @ hessian
                cauchy_product = cauchy_step @ hessian
            else:
                assert first_product is not None and displacement_product is not None
                displacement_product *= box_fraction
                cauchy_product = cauchy_length * first_product
            predicted_reduction = -float(
                gradient @ displacement + displacement_product @ displacement / 2
            )
            cauchy_reduction = -float(gradient @ cauchy_step + cauchy_product @ cauchy_step / 2)
            used_cauchy_step = subproblem_fallback or cauchy_reduction > predicted_reduction
            if used_cauchy_step:
                displacement = cauchy_step
                displacement_product = cauchy_product
            # Clip the trial to the box and place reached coordinates exactly on their bounds
            # Held coordinates move onto their bounds too, so the next stationarity test
            # finds them blocked.
            trial_point = _bounded_step_point(current, 1.0, displacement, problem.bounds)
            trial_point[held_lower] = lower[held_lower]
            trial_point[held_upper] = upper[held_upper]
            actual_step = trial_point - current
            ball_optimal = None
            if ball is not None:
                ball_optimal = (
                    box_fraction == 1.0
                    and not np.any(actual_step[~free])
                    and ball.certifies(actual_step[free], free_hessian, gradient[free], radius)
                )
            if hessian is not None:
                displacement_product = actual_step @ hessian
            elif not np.array_equal(actual_step, displacement):
                if difference is None:
                    displacement_product = matrix_free_product(actual_step)
                else:
                    displacement_product = matrix_free_product(np.where(free, actual_step, 0.0))
                    displacement_product[~free] = 0.0
            displacement = actual_step
            predicted_reduction = -float(
                gradient @ displacement + displacement_product @ displacement / 2
            )
            trial_value, trial_record = _evaluate_design(evaluator, trial_point, True)
            actual_reduction = current_value - trial_value
            ratio = actual_reduction / predicted_reduction if predicted_reduction > 0.0 else None
            accepted = ratio is not None and ratio > options.acceptance_threshold
            next_radius = radius
            if ratio is None or ratio < 0.25:
                next_radius = radius * 0.25
            elif ratio > 0.75 and np.linalg.norm(displacement) >= 0.9 * radius:
                next_radius = min(2.0 * radius, options.maximum_radius)

            next_point = trial_point if accepted else current
            next_value = trial_value if accepted else current_value
            next_record = trial_record if accepted else current_record
            next_hessian = None if accepted else hessian
            trial_gradient: FloatArray | None = None
            trial_gradient_record: DerivativeResult | None = None
            budget_error: EvaluationBudgetExceededError | None = None
            update_skipped: bool | None = None
            inertia = None
            if quasi_newton:
                assert hessian is not None
                if options.retain_derivatives:
                    try:
                        inertia = bunch_kaufman(hessian).inertia
                    except FloatingPointError:
                        # A missing diagnostic must not change the solver path.
                        inertia = None
                # Even a rejected trial measures curvature along the actual bounded step.
                next_hessian = hessian
                update_skipped = True
                if np.any(displacement) and np.isfinite(trial_value):
                    try:
                        trial_gradient, trial_gradient_record = gradient_at(
                            trial_point, trial_value
                        )
                    except EvaluationBudgetExceededError as error:
                        # Keep the completed trial and its acceptance decision.
                        budget_error = error
                if trial_gradient is not None:
                    with np.errstate(over="raise"):
                        change = trial_gradient - gradient
                    if options.hessian == "sr1":
                        next_hessian, update_skipped = _sr1_update(hessian, displacement, change)
                    else:
                        next_hessian, update = damped_bfgs_hessian_update(
                            hessian, displacement, change
                        )
                        update_skipped = update.skipped
            record = TrustRegionIteration(
                iteration=iteration,
                point=next_point,
                objective_value=next_value,
                evaluation=next_record,
                starting_point=current,
                gradient=gradient if options.retain_derivatives else np.empty(0),
                search_direction=displacement if options.retain_derivatives else np.empty(0),
                step_size=1.0 if accepted else 0.0,
                gradient_record=gradient_record,
                hessian=hessian
                if options.retain_derivatives and hessian is not None
                else np.empty((0, 0)),
                hessian_record=hessian_record,
                hessian_update_skipped=update_skipped,
                hessian_inertia=inertia,
                trial_point=trial_point,
                trial_objective_value=trial_value,
                trust_radius=radius,
                next_trust_radius=next_radius,
                predicted_reduction=predicted_reduction,
                actual_reduction=actual_reduction,
                reduction_ratio=ratio,
                step_accepted=accepted,
                cg_iterations=cg_iterations,
                cg_stop_reason=cg_stop_reason,
                gltr_iterations=lanczos.iterations if lanczos is not None else 0,
                gltr_stop_reason=lanczos.stop_reason if lanczos is not None else "not_run",
                subspace_converged=lanczos.subspace_converged if lanczos is not None else None,
                subproblem_fallback=subproblem_fallback,
                used_cauchy_step=used_cauchy_step,
                lambda_=ball.lambda_ if ball is not None else None,
                hard_case=ball.hard_case if ball is not None else None,
                secular_iterations=ball.secular_iterations if ball is not None else 0,
                ball_optimal=ball_optimal,
            )
            history.append(record)
            _retain_history(history, options.history_stride, options.history_limit)
            completed_iterations = iteration
            current, current_value, current_record = next_point, next_value, next_record
            radius = next_radius
            hessian = next_hessian
            gradient_record = None
            if accepted:
                final_norm = None
            if budget_error is not None:
                raise budget_error
            stopped = options.stop_callback is not None and options.stop_callback(record)
            if accepted and (quasi_newton or not stopped):
                if trial_gradient is None:
                    gradient, gradient_record = gradient_at(current, current_value)
                else:
                    gradient, gradient_record = trial_gradient, trial_gradient_record
                projected, _ = _projected_gradient(gradient, current, problem.bounds)
                final_norm = float(np.linalg.norm(projected, ord=np.inf))
            if stopped:
                status = OptimizationStatus.STOPPED
                message = "Stopped by callback."
                break
            if accepted:
                assert final_norm is not None
                if final_norm <= options.gradient_tolerance * stationarity_scale:
                    status = OptimizationStatus.CONVERGED
                    message = _stationarity_message(
                        final_norm, options.gradient_tolerance * stationarity_scale
                    )
                    break
            if radius < options.minimum_radius:
                status = OptimizationStatus.NO_FEASIBLE_STEP
                message = "Trust radius fell below minimum_radius before stationarity."
                break
    except EvaluationBudgetExceededError as error:
        # A budget stop is a normal termination at the last accepted design.
        status = OptimizationStatus.MAX_EVALUATIONS
        message = _budget_message(error)

    return TrustRegionResult(
        problem=problem,
        point=current,
        objective_value=current_value,
        status=status,
        success=status is OptimizationStatus.CONVERGED,
        message=message,
        n_iterations=completed_iterations,
        counts=EvaluationCounts(
            objective=evaluator.objective_evaluations,
            constraints=evaluator.constraint_evaluations,
            gradient=gradient_count,
            hessian=hessian_count,
            hessian_vector_products=product_count,
            subproblems=subproblem_solves,
        ),
        initial_point=initial_point,
        initial_objective_value=initial_value,
        history=tuple(history),
        projected_gradient_norm=final_norm,
        final_radius=radius,
    )


def _dogleg_step(
    hessian: FloatArray,
    gradient: FloatArray,
    cauchy: FloatArray,
    cauchy_length: float,
    radius: float,
) -> tuple[FloatArray, bool]:
    """Return the dogleg step on free coordinates and the Cholesky failure flag."""
    try:
        factor = np.linalg.cholesky(hessian)
    except np.linalg.LinAlgError:
        return cauchy, True

    # The first leg reaches the boundary before the turn.
    if cauchy_length >= radius:
        return cauchy, False
    newton: FloatArray = cho_solve((factor, True), -gradient)
    if not np.all(np.isfinite(newton)):
        raise FloatingPointError("The dogleg Newton point exceeds the floating-point range.")
    if np.hypot.reduce(newton) <= radius:
        return newton, False

    # Intersect the second leg with the unit sphere in coordinates scaled by radius.
    # The outward direction gives a nonnegative projection. Rationalize the positive
    # root of t**2 + 2*projection*t = gap to avoid cancellation near the boundary.
    direction = newton - cauchy
    direction /= np.hypot.reduce(direction)
    projection = max(0.0, float((cauchy / radius) @ direction))
    gap = ((radius - cauchy_length) / radius) * (1.0 + cauchy_length / radius)
    length = gap / (np.sqrt(projection**2 + gap) + projection)
    return cauchy + (radius * length) * direction, False


def _sr1_update(
    hessian: FloatArray, step: FloatArray, change: FloatArray
) -> tuple[FloatArray, bool]:
    """Return the symmetric rank-one model and whether the secant correction was skipped."""
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        residual = change - hessian @ step
        scale = np.max(np.abs(residual))
        if scale == 0.0:
            return hessian, True
        # A finite correction can have an overflowing outer product. Scale r before
        # squaring it. One power of the scale cancels in the denominator.
        residual /= scale
        denominator = float(residual @ step)
        if denominator == 0.0:
            return hessian, True
        # A small cosine amplifies rounding and gradient errors in the correction.
        if abs(denominator) < 1e-8 * np.linalg.norm(step) * np.linalg.norm(residual):
            return hessian, True
        updated = hessian + (scale / denominator) * np.outer(residual, residual)
    return updated, False


def _stationarity_message(stationarity: float, threshold: float) -> str:
    """Return the CONVERGED message for a projected-gradient norm and its threshold."""
    return (
        f"Projected gradient norm {stationarity:.3g} is within "
        f"gradient_tolerance * max(1, initial norm) = {threshold:.3g}."
    )
