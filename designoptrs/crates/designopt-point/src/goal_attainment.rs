//! Goal attainment and minimax as scalar constrained problems.
//!
//! Goal attainment minimizes gamma subject to `f_i(x) - g_i <= w_i * gamma`.
//! With positive weights, the smallest feasible gamma at x equals the largest
//! scaled deviation `(f_i(x) - g_i) / w_i`. A negative gamma then means that
//! every goal is strictly met if the inequalities hold exactly. A solver's
//! feasibility tolerance can mask a small violation.
//!
//! A zero weight makes the goal a hard upper limit. A negative weight gives
//! an upper bound on gamma, so a negative gamma can allow a missed goal.
//! Without a positive weight, any feasible problem is unbounded below.
//!
//! Minimax uses zero goals and unit weights. An extra variable t bounds each
//! objective from above. This formulation is called an epigraph. Taking the
//! maximum directly with [`crate::scalarize_worst_case`] can introduce a kink
//! at a tie. Both transformations preserve smoothness when the objectives
//! and constraints are smooth. They keep the original bounds and constraints.
//! The constrained solver supplies the convergence evidence. A local solution
//! gives no global guarantee.
//!
//! References include Gembicki (1974) for goal attainment and Charalambous
//! and Conn (1978) for minimax.
//!
//! ```
//! use designopt_point::goal_attainment::{goal_attainment_problem, goal_outcomes};
//! use designopt_point::scalarized_pareto_front::VectorProblem;
//! use designopt_point::workflow::{PointSolver, SolverSelection, WorkflowOptions, solve};
//! use designopt_point::PointBounds;
//! use ndarray::{ArrayView1, array};
//!
//! let mut objectives = |x: ArrayView1<'_, f64>| Ok(array![x[0], 1.0 - x[0]]);
//! let bounds = PointBounds::new(array![0.0], array![1.0])?;
//! let mut problem = VectorProblem::new(&mut objectives, bounds, array![0.2].view());
//! let goals = goal_attainment_problem(array![0.75, 0.75].view(), array![1.0, 1.0].view())?;
//! let result = goals.with_problem(&mut problem, |scalar| {
//!     solve(scalar, SolverSelection::Native(&PointSolver::default()), &WorkflowOptions::default())
//! })?;
//! assert!((result.point[1] + 0.25).abs() < 1e-6);
//! assert_eq!(goal_outcomes(&goals, &mut problem, &result)?, [Some(true), Some(true)]);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::scalarized_pareto_front::{Scalarization, ScalarizedProblem, VectorProblem};
use crate::workflow::SolveResult;
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1, Axis, Slice};

/// Minimize a common relaxation of the objective goals.
///
/// Supply a finite upper goal and a finite weight per minimized objective.
/// A zero weight fixes a limit. A negative weight tightens the limit as gamma
/// increases. [`ScalarizedProblem::with_problem`] adds gamma as a free last
/// coordinate starting at zero. The last inequalities are
/// `F(x) - goals - gamma * weights <= 0`.
///
/// # Errors
///
/// Fewer than two goals, unequal lengths or nonfinite entries give an input error.
/// Constraint evaluation checks the objective count and rejects nonfinite values.
pub fn goal_attainment_problem(
    goals: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Result<ScalarizedProblem> {
    if goals.len() < 2 || goals.iter().any(|g| !g.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "goals must contain at least two finite values.".into(),
        ));
    }
    if weights.len() != goals.len() || weights.iter().any(|w| !w.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "weights must contain one finite value per goal.".into(),
        ));
    }
    Ok(ScalarizedProblem {
        kind: Scalarization::GoalAttainment {
            goals: goals.to_owned(),
            weights: weights.to_owned(),
        },
    })
}

/// Keep the inequality direction for every sign of the weight.
pub(crate) fn goal_residuals(
    objectives: ArrayView1<'_, f64>,
    gamma: f64,
    goals: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
) -> Array1<f64> {
    Array1::from_shape_fn(goals.len(), |i| {
        objectives[i] - goals[i] - gamma * weights[i]
    })
}

/// Observe which goals the returned design meets, in objective order.
///
/// Supply the transformation, original vector problem and scalar result of the same solve.
/// The function evaluates the original objectives once outside the solver's budget and counts.
/// This observation can differ from the solver's observation for noisy objectives.
/// Each entry is `Some(true)` if `f_i(x) <= g_i` without tolerance and `Some(false)` otherwise.
/// A missing result objective or an out-of-domain design gives `None` per goal without a callback.
///
/// # Errors
///
/// The transformation must come from [`goal_attainment_problem`]. The result point
/// must include the last coordinate gamma. Callback errors propagate. A wrong objective
/// count or a nonfinite response gives an evaluation error.
pub fn goal_outcomes(
    transformation: &ScalarizedProblem,
    problem: &mut VectorProblem<'_, '_>,
    result: &SolveResult,
) -> Result<Vec<Option<bool>>> {
    let Scalarization::GoalAttainment { goals, .. } = &transformation.kind else {
        return Err(DesignOptError::InvalidInput(
            "goal_outcomes requires a goal_attainment_problem.".into(),
        ));
    };
    let dimension = problem.bounds.dimension();
    if result.point.len() != dimension + 1 {
        return Err(DesignOptError::InvalidInput(
            "result.point must hold the original design and gamma.".into(),
        ));
    }
    let design = result.point.slice_axis(Axis(0), Slice::from(..dimension));
    if result.objective_value.is_none_or(f64::is_nan)
        || !result.point[dimension].is_finite()
        || !problem.bounds.contains(design)
    {
        return Ok(vec![None; goals.len()]);
    }
    let values = problem.objective.evaluate(design)?;
    if values.len() != goals.len() || values.iter().any(|f| !f.is_finite()) {
        return Err(DesignOptError::Evaluation(
            "the objective must return one finite value per goal.".into(),
        ));
    }
    Ok(values
        .iter()
        .zip(goals)
        .map(|(f, g)| Some(f <= g))
        .collect())
}

/// Minimize an upper bound on all objectives without taking their maximum.
///
/// [`ScalarizedProblem::with_problem`] appends a free coordinate t starting at zero.
/// Each objective adds one inequality `f_i(x) - t <= 0`. Constraint evaluation requires
/// at least two finite objective values and finite residuals.
pub fn minimax_problem() -> ScalarizedProblem {
    ScalarizedProblem {
        kind: Scalarization::Minimax,
    }
}
