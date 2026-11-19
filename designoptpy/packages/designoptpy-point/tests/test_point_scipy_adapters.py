# Copyright 2026 Eduardo Rodrigues Della Noce
# SPDX-License-Identifier: MIT OR Apache-2.0

"""Check the SciPy minimize and differential evolution adapters.

Analytic bounded problems give known minima. Independent counters check derivative work.
The adapters reject unsupported modes and bound-ignoring methods before any model evaluation.
Integer designs are projected before every callback. Budget statuses describe completed work.
History records reuse the SciPy observation, so objective rows equal SciPy work plus the start.

Here, feasible means that the configured optimization constraints are satisfied.
"""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from numpy.random import default_rng
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike

from designoptpy.core.arrays import FloatArray
from designoptpy.point.adapters import (
    ScipyDifferentialEvolutionOptions,
    ScipyMinimizeOptions,
    scipy_differential_evolution,
    scipy_minimize,
)
from designoptpy.point.differentiation import DerivativePolicy
from designoptpy.point.methods.constrained import StationarityOptions
from designoptpy.point.problem import (
    Bounds,
    EvaluationBudget,
    NonlinearConstraints,
    OptimizationProblem,
)
from designoptpy.point.results import OptimizationResult, OptimizationStatus


def _shifted_bowl(initial: ArrayLike = ((-1.5, 1.5),)) -> OptimizationProblem:
    """Return a simple bounded two-dimensional bowl.

    Parameters
    ----------
    initial : ArrayLike, optional
        Finite initial design rows with two coordinates inside [-2, 2] per coordinate.
        The default is [[-1.5, 1.5]].

    Returns
    -------
    OptimizationProblem
        Squared-distance problem on [-2, 2] in each coordinate, with the supplied
        initial rows, minimum at (0.25, -0.5), and no nonlinear constraints.

    Notes
    -----
    The objective is squared distance to (0.25, -0.5) on [-2, 2] in each coordinate.
    The positive definite quadratic has that unique interior minimizer.
    """

    center = np.array([0.25, -0.5])
    return OptimizationProblem.from_bounds(
        objective=lambda points: np.sum((points - center) ** 2, axis=1),
        initial_design=initial,
        lower=np.array([-2.0, -2.0]),
        upper=np.array([2.0, 2.0]),
        name="quadratic_bowl",
    )


def test_scipy_adapters_share_the_base_result_contract() -> None:
    """Local and global SciPy wrappers expose common histories and counts.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The global run has no constraints and no polishing, so SciPy evaluates every row
    that it counts in nfev. The adapter adds one row for the initial objective
    value.

    Regression: Prevent normalization from losing the bounded minimum or backend row counts.
    """

    local = scipy_minimize(
        _shifted_bowl(), options=ScipyMinimizeOptions(scipy_options={"maxiter": 30})
    )
    global_result = scipy_differential_evolution(
        _shifted_bowl(),
        options=ScipyDifferentialEvolutionOptions(
            rng=default_rng(60),
            scipy_options={"maxiter": 2, "popsize": 4, "polish": False},
        ),
    )
    assert local.objective_value < local.initial_objective_value
    assert local.success
    assert np.isfinite(global_result.objective_value)
    assert global_result.counts.objective == global_result.backend_result.nfev + 1
    assert_allclose(local.point, [0.25, -0.5], atol=1e-5)
    assert local.objective_value < 1e-9
    assert global_result.problem.bounds.contains(global_result.point)[0]
    assert global_result.objective_value == pytest.approx(
        float(np.sum((global_result.point - [0.25, -0.5]) ** 2)), abs=5e-11
    )


def test_scipy_history_costs_no_objective_rows_beyond_scipy_work() -> None:
    """With history retained, objective rows equal SciPy nfev plus the initial-value
    row.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    L-BFGS-B passes its observation (x, fun) to the callback, so a history record
    needs no new objective call. Each record holds the backend value of its design.
    The stationarity check after a SciPy success evaluates its own gradient rows, so the
    test turns it off to isolate the history cost.

    Regression: Prevent SciPy history from adding rows or recording mismatched trial costs.
    """
    rows = 0

    def objective(points: FloatArray) -> FloatArray:
        """Count rows of the bowl (x - 0.3)**2 + (y - 0.4)**2.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``(points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2``,
            with one output row per input design.

        Notes
        -----
        The unique quadratic minimum is (0.3, 0.4). History must reuse SciPy's stored
        value rather than invoking this counter again.
        """
        nonlocal rows
        rows += len(points)
        return (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2

    problem = OptimizationProblem(objective, [[0.9, 0.9]], Bounds([0.0, 0.0], [1.0, 1.0]))
    result = scipy_minimize(
        problem,
        options=ScipyMinimizeOptions(
            method="L-BFGS-B", stationarity=StationarityOptions(verify=False)
        ),
    )
    assert result.history
    assert rows == result.counts.objective == result.backend_result.nfev + 1
    for record in result.history:
        assert record.objective_value == pytest.approx(
            (record.point[0] - 0.3) ** 2 + (record.point[1] - 0.4) ** 2, abs=1e-15
        )


def test_trust_constr_records_its_callback_iterations() -> None:
    """The advertised solver accepts and records trust-constr iterations.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The bounded square (x - 0.5)**2 has its interior minimum at 0.5. The trust-
    constr callback signature must provide actual iteration records to the adapter.

    Regression: Prevent trust-constr callbacks from dropping all iteration history.
    """
    result = scipy_minimize(
        OptimizationProblem(lambda x: (x[:, 0] - 0.5) ** 2, [[0.2]], Bounds([0.0], [1.0])),
        options=ScipyMinimizeOptions(method="trust-constr"),
    )
    assert result.success
    assert result.objective_value < 1e-8
    assert result.history


@pytest.mark.parametrize(
    ("method", "scipy_options", "status"),
    [
        ("SLSQP", {"maxiter": 1}, OptimizationStatus.MAX_ITERATIONS),
        ("Nelder-Mead", {"maxfev": 5}, OptimizationStatus.MAX_EVALUATIONS),
        ("L-BFGS-B", {"maxfun": 2}, OptimizationStatus.MAX_EVALUATIONS),
        # SciPy tests the L-BFGS-B iteration limit first when both limits are reached.
        ("L-BFGS-B", {"maxiter": 1, "maxfun": 1}, OptimizationStatus.MAX_ITERATIONS),
    ],
)
def test_scipy_work_limits_report_budget_statuses(
    method: str, scipy_options: dict[str, int], status: OptimizationStatus
) -> None:
    """A deliberately exhausted local solve reports the limit that stopped it.

    Parameters
    ----------
    method : str
        Selected search, derivative, or optimization method from the parameter
        table. Cases: ``'SLSQP'``, ``'Nelder-Mead'``, ``'L-BFGS-B'``.
    scipy_options : dict[str, int]
        Backend controls for the selected work-limit case or intentionally
        unsupported execution mode. Cases: ``{'maxiter': 1}``, ``{'maxfev': 5}``,
        ``{'maxfun': 2}``, ``{'maxiter': 1, 'maxfun': 1}``.
    status : OptimizationStatus
        Expected or injected termination status for the selected controlled case.
        Cases: ``OptimizationStatus.MAX_ITERATIONS``,
        ``OptimizationStatus.MAX_EVALUATIONS``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The minimum of the bowl is at (0.7, 0.7); these limits stop every run before it.

    Regression: Prevent SciPy work limits from reporting convergence or the wrong budget.
    """
    problem = OptimizationProblem(
        lambda x: np.sum((x - 0.7) ** 2, axis=1), [[0.0, 0.0]], Bounds([0.0, 0.0], [1.0, 1.0])
    )
    result = scipy_minimize(
        problem, options=ScipyMinimizeOptions(method=method, scipy_options=scipy_options)
    )
    assert not result.success
    assert result.status is status
    assert result.budget_exhausted


def test_scipy_constraint_groups_run_only_their_own_callback() -> None:
    """Separate constraint callbacks run only for their own SciPy constraint group.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The minimum of (x - 0.3)**2 + (y - 0.4)**2 subject to x + y <= 0.6 and x = 0.3
    is (0.3, 0.3). Separate callbacks and one combined callback define the same
    residuals, so sequential least squares programming (SLSQP) makes the same group
    requests and returns the same design. A group request runs one user callback in
    both cases: the callback of its group, or the combined callback. Only the width
    probe at the start and the final feasibility check run both separate callbacks.
    Thus the separate callbacks receive two rows more than the combined callback in
    total. A request that also ran the callback of the other group would double the
    separate rows instead. Residual reuse is off, so every group request runs its
    callback, and the row totals show the callbacks of each request.

    Regression: Prevent constraint-group queries from evaluating unrelated callbacks.
    """
    rows = {"inequality": 0, "equality": 0, "combined": 0}

    def inequality(points: FloatArray) -> FloatArray:
        """Count rows of the residual x + y - 0.6.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``points[:, :1] + points[:, 1:2] - 0.6``, with one output
            row per input design.

        Notes
        -----
        The nonpositive half-plane x + y <= 0.6 intersects the equality x = 0.3 at y <=
        0.3.
        """
        rows["inequality"] += len(points)
        return points[:, :1] + points[:, 1:2] - 0.6

    def equality(points: FloatArray) -> FloatArray:
        """Count rows of the residual x - 0.3.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``points[:, :1] - 0.3``, with one output row per input
            design.

        Notes
        -----
        The equality fixes x = 0.3. A query for this group must not also call the
        independent inequality.
        """
        rows["equality"] += len(points)
        return points[:, :1] - 0.3

    def combined(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Count rows of both residual groups returned in one call.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Inequality column x + y - 0.6 and equality column x - 0.3, each shape
            (n_rows, 1). The callback counts one combined call per batch.

        Notes
        -----
        The literal output is ``(points[:, :1] + points[:, 1:2] - 0.6, points[:, :1] -
        0.3)``.
        """
        rows["combined"] += len(points)
        return points[:, :1] + points[:, 1:2] - 0.6, points[:, :1] - 0.3

    def bowl(points: FloatArray) -> FloatArray:
        """Return the distance squared to (0.3, 0.4).

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``(points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2``,
            with one output row per input design.

        Notes
        -----
        The nonnegative squared distance vanishes at (0.3, 0.4), outside the joint
        constraints. Their closest feasible point is (0.3, 0.3).
        """
        return (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2

    bounds = Bounds([0.0, 0.0], [1.0, 1.0])
    # The stationarity check after a SciPy success queries every source together, so it is off.
    unchecked = ScipyMinimizeOptions(
        stationarity=StationarityOptions(verify=False), reuse_constraint_residuals=False
    )
    separate = scipy_minimize(
        OptimizationProblem(
            bowl,
            [[0.9, 0.9]],
            bounds,
            NonlinearConstraints(inequality=inequality, equality=equality),
        ),
        options=unchecked,
    )
    together = scipy_minimize(
        OptimizationProblem(bowl, [[0.9, 0.9]], bounds, NonlinearConstraints(combined=combined)),
        options=unchecked,
    )
    assert_allclose(separate.point, [0.3, 0.3], atol=1e-6)
    np.testing.assert_array_equal(separate.point, together.point)
    assert rows["inequality"] + rows["equality"] == rows["combined"] + 2
    assert separate.counts.constraints == rows["inequality"] + rows["equality"]


def test_scipy_reuses_the_residuals_of_a_recently_evaluated_design() -> None:
    """A combined constraint callback runs once per SciPy design while residual reuse is on.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The problem is the one of the group test above: minimize (x - 0.3)**2 + (y - 0.4)**2
    subject to x + y <= 0.6 and x = 0.3 with one combined callback, minimum (0.3, 0.3).
    SLSQP requests the inequality group and the equality group of each design in two calls.
    With reuse on, the second request and every repeated request reuse the stored residuals.
    The callback then receives each design once, except the returned design: the final
    feasibility check of the accounting boundary makes one fresh query there. With reuse off,
    the callback runs for every group request. The callback is deterministic, so both runs
    return the same design and status, and the counted rows equal the callback rows.

    Regression: The SciPy adapter ran a combined callback once for each residual group of the
    same design, or reused residuals with the reuse option off.
    """
    received: list[bytes] = []

    def combined(points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Record each design and return the residuals x + y - 0.6 and x - 0.3.

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2).

        Returns
        -------
        tuple[FloatArray, FloatArray]
            Inequality column x + y - 0.6 and equality column x - 0.3, each shape (n_rows, 1).
        """
        received.extend(row.tobytes() for row in points)
        return points[:, :1] + points[:, 1:2] - 0.6, points[:, :1] - 0.3

    problem = OptimizationProblem(
        lambda points: (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2,
        [[0.9, 0.9]],
        Bounds([0.0, 0.0], [1.0, 1.0]),
        NonlinearConstraints(combined=combined),
    )
    reused = scipy_minimize(problem)
    reused_designs = list(received)
    received.clear()
    fresh = scipy_minimize(problem, options=ScipyMinimizeOptions(reuse_constraint_residuals=False))
    assert reused.status is fresh.status is OptimizationStatus.CONVERGED
    np.testing.assert_array_equal(reused.point, fresh.point)
    assert reused.counts.constraints == len(reused_designs)
    assert fresh.counts.constraints == len(received)
    assert len(reused_designs) - len(set(reused_designs)) <= 1
    assert len(received) > len(reused_designs)


def test_scipy_reports_actual_analytic_derivative_work() -> None:
    """Gradient/Hessian counts match independently observed calls to the supplied
    function.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The objective x**2 has gradient 2*x and Hessian [[2]]. Independent provider
    counters identify work that objective-call totals alone cannot measure.

    Regression: Prevent analytic gradient or Hessian calls from being omitted from adapter counts.
    """
    calls = {"gradient": 0, "hessian": 0}

    def gradient(point: FloatArray) -> FloatArray:
        """Count analytic gradient calls and return 2*x for the scalar bowl.

        Parameters
        ----------
        point : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        FloatArray
            Exact gradient, shape (1,), given by ``2.0 * point``.

        Notes
        -----
        Differentiating x**2 gives 2*x. The local counter measures each analytic
        provider invocation independently of SciPy's report.
        """
        calls["gradient"] += 1
        return 2.0 * point

    def hessian(point: FloatArray) -> FloatArray:
        """Count analytic Hessian calls and return the scalar curvature matrix [[2]].

        Parameters
        ----------
        point : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        FloatArray
            Exact hessian, shape (1, 1), given by ``np.array([[2.0]])``.

        Notes
        -----
        The second derivative of x**2 is two at every real x. The matrix shape matches a
        single design coordinate.
        """
        calls["hessian"] += 1
        return np.array([[2.0]])

    problem = OptimizationProblem(
        lambda points: points[:, 0] ** 2, [[0.8]], Bounds([-np.inf], [np.inf])
    )
    result = scipy_minimize(
        problem,
        options=ScipyMinimizeOptions(method="trust-exact", gradient=gradient, hessian=hessian),
    )
    assert result.success
    assert result.counts.gradient == calls["gradient"] > 0
    assert result.counts.hessian == calls["hessian"] > 0


def test_scipy_analytic_derivatives_and_native_diagnostics_survive_normalization() -> None:
    """Analytic derivative functions supplied to the adapter solve a known minimum and
    retain Python evidence.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The analytic gradient 2*(x - 0.4) vanishes at 0.4. Discarding backend
    diagnostics must not change this bounded optimum.

    Regression: Prevent lost analytic derivatives or ignored backend-result retention.
    """
    problem = OptimizationProblem(lambda x: (x[:, 0] - 0.4) ** 2, [[0.8]], Bounds([0.0], [1.0]))

    def gradient(point: FloatArray) -> FloatArray:
        """Differentiate the analytic objective on its supported bounded domain.

        Parameters
        ----------
        point : FloatArray
            Finite real design vector, shape (1,), for the stated polynomial or
            derivative callback.

        Returns
        -------
        FloatArray
            Exact gradient, shape (1,), given by ``2.0 * (point - 0.4)``.

        Notes
        -----
        The objective (x - 0.4)**2 has derivative 2*(x - 0.4). Assertions restrict every
        derivative query to [0, 1].
        """
        assert np.all(point >= 0.0) and np.all(point <= 1.0)
        return 2.0 * (point - 0.4)

    kept = scipy_minimize(problem, options=ScipyMinimizeOptions(gradient=gradient))
    compact = scipy_minimize(
        problem, options=ScipyMinimizeOptions(gradient=gradient, retain_backend_result=False)
    )
    assert kept.success and compact.success
    np.testing.assert_allclose(kept.point, [0.4], atol=1e-8)
    np.testing.assert_allclose(compact.point, kept.point, atol=1e-8)
    assert kept.backend_result is not None
    assert compact.backend_result is None


def test_scipy_preflight_rejects_bounds_ignoring_method_before_callback() -> None:
    """A bound-incompatible solver cannot evaluate or certify an outside optimum.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The unconstrained minimum at three lies outside [0, 1]. Broyden-Fletcher-
    Goldfarb-Shanno (BFGS) ignores these bounds, so accepting that method would
    invalidate domain guarantees before optimization begins.

    Regression: Prevent bound-ignoring methods from evaluating the model before rejection.
    """
    calls = []
    problem = OptimizationProblem(
        lambda x: calls.append(x.copy()) or (x[:, 0] - 3.0) ** 2, [[0.5]], Bounds([0.0], [1.0])
    )
    with pytest.raises(ValueError, match="bounds"):
        scipy_minimize(problem, options=ScipyMinimizeOptions(method="BFGS"))
    assert not calls


@pytest.mark.parametrize(
    "scipy_options,token",
    [({"workers": 2}, "workers"), ({"seed": 1}, "seed")],
)
def test_unsupported_de_controls_reject_before_any_objective_work(
    scipy_options: dict[str, bool | int], token: str
) -> None:
    """Parallel workers and adapter-owned keywords fail before model evaluation.

    Parameters
    ----------
    scipy_options : dict[str, bool | int]
        Backend controls of an unsupported execution mode or an adapter-owned keyword.
        Cases: ``{'workers': 2}``, ``{'seed': 1}``.
    token : str
        Option name expected in the validation error. Cases: ``'workers'``, ``'seed'``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The adapter owns execution and random-generator accounting. Parallel workers or a
    competing backend seed would bypass that contract.

    Regression: Prevent unsupported parallel or adapter-owned backend controls.
    """
    with pytest.raises(ValueError, match=token):
        ScipyDifferentialEvolutionOptions(scipy_options=scipy_options)


@pytest.mark.parametrize("maxiter", [0, 1])
def test_scipy_de_projects_integer_start_before_all_callbacks(maxiter: int) -> None:
    """Differential evolution callbacks and results use integer-feasible designs.

    Parameters
    ----------
    maxiter : int
        Nonnegative differential-evolution generation cap, zero or one in this test.
        Cases: ``0``, ``1``.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    Within [0.2, 1.8], integer one is the only valid coordinate. Projection must
    precede the initial objective and every evolution callback.

    Regression: Prevent fractional integer starts from reaching differential-evolution callbacks.
    """
    seen = []

    def objective(x: FloatArray) -> FloatArray:
        """Reject fractional integer designs at every callback boundary.

        Parameters
        ----------
        x : FloatArray
            Finite real design rows, shape (n_rows, 1), for the stated polynomial or
            residual callback.

        Returns
        -------
        FloatArray
            Callback values ``(x[:, 0] - 1.0) ** 2``, with one output row per input
            design.

        Notes
        -----
        The box [0.2, 1.8] permits only integer one. Every objective query, including
        initialization, must already have that projected coordinate.
        """
        np.testing.assert_allclose(x[:, 0], np.rint(x[:, 0]), rtol=0.0, atol=1e-12)
        seen.extend(x[:, 0])
        return (x[:, 0] - 1.0) ** 2

    problem = OptimizationProblem(
        objective, [[0.2]], Bounds([0.2], [1.8]), integer_variables=np.array([0])
    )
    result = scipy_differential_evolution(
        problem,
        options=ScipyDifferentialEvolutionOptions(
            rng=default_rng(1),
            scipy_options={"maxiter": maxiter, "polish": False, "popsize": 5},
        ),
    )
    assert result.initial_point[0] == pytest.approx(1.0, abs=1e-9)
    assert result.initial_objective_value == pytest.approx(0.0, abs=1e-9)
    assert result.n_iterations <= maxiter
    assert result.counts.objective == len(seen)


# SciPy's trust-constr polish approximates the constraint Hessian by quasi-Newton updates and
# warns "delta_grad == 0.0" when a step leaves the constraint gradient unchanged (here, steps
# along y). The warning is benign and does not concern the batching that this test checks.
@pytest.mark.filterwarnings("ignore:delta_grad == 0.0:UserWarning")
def test_scipy_de_vectorized_mode_sends_each_generation_as_one_batch() -> None:
    """Vectorized differential evolution evaluates nonempty generation batches of design rows.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The objective (x - 0.3)**2 + (y - 0.4)**2 on [-1, 1]**2 with the inequality x <= -0.9 has
    its constrained minimum at (-0.9, 0.4). The feasible strip is 5 % of the box, so some
    generations have no feasible trial; SciPy then asks for the objective of an empty batch,
    which must not reach the callback. In vectorized mode SciPy evaluates the objective of all
    feasible trials of a generation together, so the batches are fewer than the rows. The
    polishing step sends single designs and must still work; it moves the design onto the
    constrained minimum. The counters must equal the observed callback rows and calls. The
    polish (SciPy ``trust-constr``) warns "delta_grad == 0.0" when a quasi-Newton update of the
    constraint Hessian sees no gradient change; the test ignores only that SciPy warning.

    Regression: The adapter rejected vectorized mode, sent an empty batch to the objective,
    failed on the single designs of the polishing step, or miscounted batch rows.
    """
    batches: list[int] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the batch size and return the squared distance to (0.3, 0.4).

        Parameters
        ----------
        points : FloatArray
            Finite real design rows, shape (n_rows, 2).

        Returns
        -------
        FloatArray
            Squared distances, shape (n_rows,).
        """
        batches.append(len(points))
        return (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2

    problem = OptimizationProblem(
        objective,
        [[-0.95, 0.0]],
        Bounds([-1.0, -1.0], [1.0, 1.0]),
        NonlinearConstraints(inequality=lambda points: points[:, :1] + 0.9),
    )
    result = scipy_differential_evolution(
        problem,
        options=ScipyDifferentialEvolutionOptions(
            rng=3, scipy_options={"vectorized": True, "maxiter": 30, "popsize": 5}
        ),
    )
    assert result.feasible is True
    assert_allclose(result.point, [-0.9, 0.4], atol=1e-5)
    assert min(batches) >= 1
    assert result.counts.objective == sum(batches)
    assert result.counts.objective_batches == len(batches)
    assert result.counts.objective_batches < result.counts.objective


def test_scipy_de_polish_is_explicit_and_generation_budget_remains_honest() -> None:
    """Polishing can improve the initial candidate while the completed generation count
    remains zero.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A zero generation cap still permits optional local polishing. Polishing may
    improve cost and consume rows, but it does not complete an evolution generation
    or override the exhausted cap.

    Regression: Prevent polishing from counting as evolution generations or convergence.
    """
    problem = OptimizationProblem(lambda x: (x[:, 0] - 0.371) ** 2, [[0.8]], Bounds([0.0], [1.0]))
    plain = scipy_differential_evolution(
        problem,
        options=ScipyDifferentialEvolutionOptions(
            rng=default_rng(4), scipy_options={"maxiter": 0, "polish": False, "popsize": 5}
        ),
    )
    polished = scipy_differential_evolution(
        problem,
        options=ScipyDifferentialEvolutionOptions(
            rng=default_rng(4), scipy_options={"maxiter": 0, "polish": True, "popsize": 5}
        ),
    )
    assert plain.n_iterations == polished.n_iterations == 0
    assert polished.objective_value <= plain.objective_value + 1e-9
    assert polished.objective_value == pytest.approx(0.0, abs=1e-8)
    assert polished.counts.objective >= plain.counts.objective
    assert polished.budget_exhausted
    assert not polished.converged


def test_scipy_de_population_spread_stop_reports_convergence() -> None:
    """The population-spread stop, the convergence test of SciPy DE, reports CONVERGED.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    On the bowl with its minimum at (0.25, -0.5), SciPy ends the generations by its
    population-spread test well before the default limit of 1000 generations. That test is the
    convergence test of the solver, and the returned design is feasible, so the run converged.

    Regression: The adapter reported the spread stop as a stall without success.
    """
    result = scipy_differential_evolution(
        _shifted_bowl(),
        options=ScipyDifferentialEvolutionOptions(
            rng=default_rng(3), scipy_options={"popsize": 5, "polish": False}
        ),
    )
    assert result.n_iterations < 1000
    assert result.status is OptimizationStatus.CONVERGED
    assert result.success and result.converged
    assert not result.budget_exhausted
    assert result.feasible is True
    assert_allclose(result.point, [0.25, -0.5], atol=0.05)


@pytest.mark.parametrize(
    ("adapter", "options", "budget"),
    [
        (scipy_minimize, ScipyMinimizeOptions(), 8),
        (
            scipy_differential_evolution,
            ScipyDifferentialEvolutionOptions(rng=4, scipy_options={"popsize": 5}),
            30,
        ),
    ],
)
def test_scipy_adapters_return_a_budget_stop_instead_of_raising(
    adapter: Callable[..., OptimizationResult],
    options: ScipyMinimizeOptions | ScipyDifferentialEvolutionOptions,
    budget: int,
) -> None:
    """A denied callback batch ends a SciPy run with MAX_EVALUATIONS and a kept design.

    Parameters
    ----------
    adapter : Callable[..., OptimizationResult]
        SciPy adapter under test.
    options : ScipyMinimizeOptions | ScipyDifferentialEvolutionOptions
        Options of ``adapter``.
    budget : int
        Positive row budget that SciPy exhausts before its own stop.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    A budget of zero rows denies the start evaluation, so no design has a value: the start
    design comes back with a NaN objective and unavailable feasibility. The positive budget
    denies a batch inside SciPy: 8 rows stop SLSQP after its first iteration, and 30 rows stop
    differential evolution in its second generation. The result then keeps a design with its
    own objective value. That value is no worse than the start, because SLSQP accepts no worse
    iterate on this bowl and the best population member is no worse than the start member.

    Regression: A budget denial escaped as EvaluationBudgetExceededError instead of a budget-stop
    result.
    """
    for total in (0, budget):
        problem = replace(_shifted_bowl(), evaluation_budget=EvaluationBudget(total=total))
        result = adapter(problem, options=options)
        assert result.status is OptimizationStatus.MAX_EVALUATIONS
        assert not result.success and result.budget_exhausted
        assert result.counts.objective + result.counts.constraints <= total
        if total == 0:
            assert np.isnan(result.objective_value) and result.feasible is None
            assert_allclose(result.point, [-1.5, 1.5], atol=0.0)
        else:
            expected = float(np.sum((result.point - [0.25, -0.5]) ** 2))
            assert result.objective_value == pytest.approx(expected, abs=1e-14)
            assert result.objective_value <= result.initial_objective_value


def test_scipy_success_without_stationarity_reports_a_stall() -> None:
    """A SciPy success at a design with remaining descent reports STALLED.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    The objective (x - 3)**2 + (y - 3)**2 on [-5, 5]**2 has its minimum at (3, 3). SLSQP with
    the very loose objective-change tolerance ``ftol=1e3`` reports success after its first step,
    at a design where the projected gradient is far above the default threshold
    ``1e-3 * max(1, ||pg_0||_inf)``. The same run without the check reports CONVERGED.

    Regression: Prevent a SciPy stop on a small objective change from passing as convergence.
    """
    problem = OptimizationProblem(
        lambda points: np.sum((points - 3.0) ** 2, axis=1),
        [[-4.0, -4.0]],
        Bounds([-5.0, -5.0], [5.0, 5.0]),
    )
    loose = {"ftol": 1e3}
    result = scipy_minimize(problem, options=ScipyMinimizeOptions(scipy_options=loose))
    assert result.backend_result.success
    assert np.linalg.norm(result.point - 3.0) > 0.1
    assert result.status is OptimizationStatus.STALLED
    assert not result.success
    assert "descent rate" in result.message
    unchecked = scipy_minimize(
        problem,
        options=ScipyMinimizeOptions(
            scipy_options=loose, stationarity=StationarityOptions(verify=False)
        ),
    )
    assert unchecked.status is OptimizationStatus.CONVERGED


def test_scipy_stationarity_check_estimates_the_start_gradient_only_for_the_scale() -> None:
    """A rate within the unscaled tolerance passes without the start gradient.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    SLSQP with ``ftol=1e3`` reports success at its start (-4, -4) for the bowl
    ``(x - 3)**2 + (y - 3)**2`` on [-5, 5]**2. The gradient there is (-14, -14), so the
    descent rate and the scale ``max(1, ||pg_0||_inf)`` are both 14. Each interior central
    gradient costs two objective rows per coordinate, four rows here. With tolerance 20, the
    rate passes the unscaled threshold, so the check costs one gradient. With tolerance 1, the
    rate passes only the scaled threshold 14, so the check also needs the start gradient. With
    the default tolerance 1e-3 the check fails, and the message reports the scaled threshold
    0.014.

    Regression: Prevent the check from estimating an unused start gradient, or from losing the
    scale of its threshold.
    """
    problem = OptimizationProblem(
        lambda points: np.sum((points - 3.0) ** 2, axis=1),
        [[-4.0, -4.0]],
        Bounds([-5.0, -5.0], [5.0, 5.0]),
    )
    loose = {"ftol": 1e3}
    unchecked = scipy_minimize(
        problem,
        options=ScipyMinimizeOptions(
            scipy_options=loose, stationarity=StationarityOptions(verify=False)
        ),
    )
    rows: dict[float | None, int] = {}
    for tolerance in (20.0, 1.0, None):
        result = scipy_minimize(
            problem,
            options=ScipyMinimizeOptions(
                scipy_options=loose, stationarity=StationarityOptions(tolerance=tolerance)
            ),
        )
        assert_allclose(result.point, [-4.0, -4.0], atol=0.0)
        rows[tolerance] = result.counts.objective - unchecked.counts.objective
        expected = OptimizationStatus.STALLED if tolerance is None else OptimizationStatus.CONVERGED
        assert result.status is expected
    assert rows == {20.0: 4, 1.0: 8, None: 8}
    assert "threshold 0.014" in result.message


def test_scipy_success_at_a_stationary_design_reports_converged() -> None:
    """A SciPy success at a first-order stationary design keeps CONVERGED.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    SLSQP minimizes (x - 0.3)**2 + (y - 0.4)**2 subject to x + y <= 0.5 to (0.2, 0.3), where the
    gradient is a multiple of the active constraint normal, so the linearized feasible cone has
    no descent direction. L-BFGS-B ends at the active upper bound of the bowl
    (x - 2)**2 + (y - 0.5)**2 on [0, 1]**2, where the only descent direction leaves the box.
    Nelder-Mead stops on the size of its simplex and is not checked.

    Regression: Prevent the stationarity check from rejecting true constrained or bounded minima.
    """
    bounds = Bounds([0.0, 0.0], [1.0, 1.0])
    constrained = OptimizationProblem(
        lambda points: (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2,
        [[0.0, 0.0]],
        bounds,
        NonlinearConstraints(inequality=lambda points: points[:, :1] + points[:, 1:2] - 0.5),
    )
    result = scipy_minimize(constrained)
    assert_allclose(result.point, [0.2, 0.3], atol=1e-6)
    assert result.status is OptimizationStatus.CONVERGED and result.success
    bounded = OptimizationProblem(
        lambda points: (points[:, 0] - 2.0) ** 2 + (points[:, 1] - 0.5) ** 2,
        [[0.1, 0.1]],
        bounds,
    )
    for method in ("L-BFGS-B", "Nelder-Mead"):
        result = scipy_minimize(bounded, options=ScipyMinimizeOptions(method=method))
        assert_allclose(result.point, [1.0, 0.5], atol=1e-3)
        assert result.status is OptimizationStatus.CONVERGED and result.success


def test_scipy_stationarity_check_uses_the_derivative_policy() -> None:
    """The derivative policy sets the steps and the probe batches of the SciPy check.

    This test takes no arguments.

    Returns
    -------
    None
        No return value. Assertions raise if the required behavior changes.

    Notes
    -----
    SLSQP minimizes (x - 0.3)**2 + (y - 0.4)**2 subject to x + y <= 0.5 on [0, 1]**2 to
    (0.2, 0.3), a stationary design, and sends one design per callback call. With the policy
    steps 1e-3 and probe batches, each derivative sweep of the check sends its four central
    probes, at offsets of 1e-3 from the returned design, in one call to the objective and one
    to the constraint. The model treats its rows independently, so the SciPy run and the
    CONVERGED verdict are those of the default policy. A budget that leaves room for only three
    rows of the last batch denies that sweep as a whole: none of its probes reaches a callback,
    and the run reports MAX_EVALUATIONS within the budget.

    Regression: Prevent the SciPy adapter from ignoring ScipyMinimizeOptions.derivative_policy
    in the stationarity check, from changing the verdict with batched probes, or from spending
    part of a denied probe batch.
    """
    calls: list[tuple[str, FloatArray]] = []

    def objective(points: FloatArray) -> FloatArray:
        """Record the design rows and return the bowl value of each row.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 2).

        Returns
        -------
        FloatArray
            One value per row, shape (n_rows,).
        """
        calls.append(("objective", points.copy()))
        return (points[:, 0] - 0.3) ** 2 + (points[:, 1] - 0.4) ** 2

    def inequality(points: FloatArray) -> FloatArray:
        """Record the design rows and return the residual of x + y <= 0.5.

        Parameters
        ----------
        points : FloatArray
            Design rows, shape (n_rows, 2).

        Returns
        -------
        FloatArray
            One residual per row, shape (n_rows, 1).
        """
        calls.append(("inequality", points.copy()))
        return points[:, :1] + points[:, 1:2] - 0.5

    problem = OptimizationProblem(
        objective,
        [[0.0, 0.0]],
        Bounds([0.0, 0.0], [1.0, 1.0]),
        NonlinearConstraints(inequality=inequality),
    )
    policy = DerivativePolicy(
        gradient_relative_step=1e-3, jacobian_relative_step=1e-3, batch_derivative_probes=True
    )
    default = scipy_minimize(problem)
    assert all(points.shape[0] == 1 for _, points in calls)
    calls.clear()
    batched = scipy_minimize(problem, options=ScipyMinimizeOptions(derivative_policy=policy))
    assert default.status is batched.status is OptimizationStatus.CONVERGED
    np.testing.assert_array_equal(batched.point, default.point)
    batches = [index for index, (_, points) in enumerate(calls) if points.shape[0] > 1]
    final_sweeps = {
        kind
        for kind, points in (calls[index] for index in batches)
        if np.max(np.abs(points - batched.point)) < 1e-2
    }
    assert final_sweeps == {"objective", "inequality"}
    for index in batches:
        offsets = np.abs(calls[index][1] - batched.point)
        if np.max(offsets) < 1e-2:
            assert_allclose(np.sort(offsets[offsets > 0.0]), [1e-3] * 4, rtol=1e-9)

    last = batches[-1]
    rows_before = sum(points.shape[0] for _, points in calls[:last])
    budget = rows_before + calls[last][1].shape[0] - 1
    calls.clear()
    limited = scipy_minimize(
        replace(problem, evaluation_budget=EvaluationBudget(total=budget)),
        options=ScipyMinimizeOptions(derivative_policy=policy),
    )
    assert limited.status is OptimizationStatus.MAX_EVALUATIONS
    assert limited.counts.objective + limited.counts.constraints <= budget
    assert sum(points.shape[0] > 1 for _, points in calls) == len(batches) - 1
