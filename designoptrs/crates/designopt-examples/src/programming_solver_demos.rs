//! Five small programs with hand-derived solutions: LP, QP, SLP, SQP, and MMA.
//!
//! Behavior: each demo function defines a two-variable problem whose solution follows from a short
//! derivation, calls one `designopt_point` solver, and checks the returned design independently
//! with [`summarize_point_result`]. The check evaluates the original callbacks again: the largest
//! constraint or bound excess, the distance to the reference design, and the objective error. A
//! demo function prints nothing and writes no file; it returns a [`DemoOutcome`] with the check,
//! the native result, the lesson, and the problem line that the binary `programming_solver_demos`
//! prints.
//!
//! The five problems:
//!
//! 1. Linear program (LP). Minimize `f(x) = -30 x1 - 80 x2` subject to `x1 + x2 <= 18`,
//!    `x1 + 2 x2 <= 20`, `-x1 + x2 <= 4`, and `0 <= x1, x2 <= 10`. Reference `[4, 8]` with
//!    `f = -760`, where the second and third inequalities are active. Proof of optimality: the
//!    multipliers `110/3` and `20/3` of the active rows give
//!    `30 x1 + 80 x2 = (110/3)(x1 + 2 x2) + (20/3)(-x1 + x2) <= (110/3) 20 + (20/3) 4 = 760` for
//!    every feasible design, and the reference attains the bound. The simplex method moves from
//!    vertex to vertex of the feasible polygon; a bounded linear objective reaches its optimum at a
//!    vertex.
//! 2. Quadratic program (QP). Minimize `f(x) = 0.5 x1^2 + x2^2 - x1 x2 - 2 x1 - 6 x2` subject to
//!    `x1 + x2 <= 2`, `-x1 + 2 x2 <= 2`, `2 x1 + x2 <= 3`, and `0 <= x1, x2 <= 1.5`, from
//!    `[0.1, 0.1]`. Reference `[2/3, 4/3]` with `f = -74/9`. The first two rows are active with the
//!    multipliers `28/9` and `4/9`: the gradient `[x1 - x2 - 2, 2 x2 - x1 - 6]` at the reference is
//!    `[-8/3, -4]`, and `(28/9) [1, 1] + (4/9) [-1, 2] = [8/3, 4]` balances it. The Hessian
//!    `[[1, -1], [-1, 2]]` is positive definite, so this stationary feasible design is the unique
//!    global minimum. The demo solves the program twice: with the callback solver, which recovers
//!    the coefficients itself, and with explicitly recovered coefficients and the coefficient
//!    active-set solver. The native coefficient form is `xᵀQx + linearᵀx + constant` with the
//!    Hessian `Q + Qᵀ` (no factor one half) and the rows `inequality_matrix x <= inequality_rhs`,
//!    so the binary prints the Hessian `Q + Qᵀ` beside its analytical value.
//! 3. Sequential linear programming (SLP). The linear program of item 1 on the larger box
//!    `0 <= x1, x2 <= 20` from `[0.1, 0.1]`. Each iteration solves a linear model of the objective
//!    and the constraints inside a move box. The model of an affine problem is exact, so one
//!    subproblem without a move box would reach the optimum. The move limits make the iterative
//!    mechanism visible: the default relative move box allows `move_limit * max(|x_i|, 1)` per
//!    coordinate, and the move limit shrinks after a step whose actual merit decrease falls short
//!    of the predicted one.
//! 4. Sequential quadratic programming (SQP). The quadratic program of item 2 from `[0.1, 0.1]`.
//!    Each iteration solves a quadratic model of the objective with linear models of the
//!    constraints. The Broyden-Fletcher-Goldfarb-Shanno (BFGS) update builds the Hessian estimate
//!    from gradient changes, so it needs no Hessian evaluation. The golden-section line search
//!    selects the step with a merit function that adds weighted constraint violations to the
//!    objective.
//! 5. Method of moving asymptotes (MMA). Minimize `f(x) = (x1 - 1)^2 + (x2 - 2)^2` subject to
//!    `x1 + x2 <= 2`, `x1 - 2 x2 = 0`, and `-2 <= x1, x2 <= 4`, from `[0, 0]`. Reference
//!    `[4/3, 2/3]` with `f = 17/9`: with `x2 = t`, the equality gives `x1 = 2 t`, the inequality
//!    `t <= 2/3`, and the objective `5 t^2 - 8 t + 5`. Its unconstrained minimum `t = 4/5` violates
//!    the inequality, so `t = 2/3`, with both constraints active and the bounds slack. MMA replaces
//!    the objective and the inequality by reciprocal approximations with a pole (an asymptote) on
//!    each side of the design; the equality uses a linear approximation.
//!
//! The experiments, one per solver family, run in every run of the binary: one simplex pivot
//! (`max_iterations: 1`) stops at a vertex before the optimum, feasible but not a useful
//! completion; a larger SLP move limit (2 instead of 0.5) needs fewer iterations, because the
//! linear model is exact; the finite-difference Hessian in SQP (`use_bfgs: false`) also reaches the
//! reference but evaluates Hessians, which the BFGS update does not; and closer initial MMA
//! asymptotes (`initial_asymptote_fraction: 0.1` instead of 1) give a larger model curvature and a
//! shorter first step.
//!
//! Theory and limits: `feasible` checks the original constraints and the bounds; the solver status
//! records the stop decision of the solver; a useful completion needs both a feasible design and
//! solver success. A finite iteration limit and a stopping tolerance can leave an approximate
//! result. The shared check applies one tolerance to the largest excess, bounds included. "Feasible"
//! in these demos refers to the constraints and bounds of the optimization problem only.
//!
//! DesignOptPy has the same lesson, `examples/simple_examples/programming_solver_demos.py`. The
//! DesignOptPy tolerances map to the native fields named in each options field. The custom SLP
//! move-limit callback of DesignOptPy has no native counterpart; `relative_move_limit` covers the
//! two built-in move boxes.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use designopt_core::{DesignOptError, FunctionEvaluation, Result, format_general};
use designopt_point::PointBounds;
use designopt_point::constrained::{
    ConstrainedOptimizationResult, ConstraintResiduals, MovingAsymptotesOptions,
    NonlinearConstraints, SequentialOptions, method_of_moving_asymptotes,
    sequential_linear_programming, sequential_quadratic_programming,
};
use designopt_point::line_search::{GoldenSectionOptions, LineSearchOptions};
use designopt_point::programming::{
    ActiveSetOptions, CallbackProgramOptions, CallbackProgramResult, LinearProgram, ProgramBounds,
    ProgramRecovery, ProgramResult, QuadraticProgram, SimplexOptions, recover_quadratic_program,
    solve_linear_program_callbacks, solve_quadratic_program, solve_quadratic_program_callbacks,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};

use crate::point_lessons::{PointLesson, PointRun, PointRunSummary, summarize_point_result};

/// Return the linear-program objective `-30 x1 - 80 x2` at one design `[x1, x2]`.
///
/// The minimum on the feasible polygon is -760 at `[4, 8]`.
pub fn linear_objective(x: ArrayView1<'_, f64>) -> f64 {
    -30.0 * x[0] - 80.0 * x[1]
}

/// Return the three linear-program inequality residuals `[x1 + x2 - 18, x1 + 2 x2 - 20, -x1 + x2 - 4]`
/// at one design (feasible at or below zero).
pub fn linear_inequalities(x: ArrayView1<'_, f64>) -> Array1<f64> {
    array![
        x[0] + x[1] - 18.0,
        x[0] + 2.0 * x[1] - 20.0,
        -x[0] + x[1] - 4.0
    ]
}

/// Return the quadratic-program objective `0.5 x1^2 + x2^2 - x1 x2 - 2 x1 - 6 x2` at one design.
///
/// The constrained minimum is `-74/9` at `[2/3, 4/3]`.
pub fn quadratic_objective(x: ArrayView1<'_, f64>) -> f64 {
    0.5 * x[0] * x[0] + x[1] * x[1] - x[0] * x[1] - 2.0 * x[0] - 6.0 * x[1]
}

/// Return the three quadratic-program inequality residuals `[x1 + x2 - 2, -x1 + 2 x2 - 2, 2 x1 + x2 - 3]`
/// at one design (feasible at or below zero).
pub fn quadratic_inequalities(x: ArrayView1<'_, f64>) -> Array1<f64> {
    array![
        x[0] + x[1] - 2.0,
        -x[0] + 2.0 * x[1] - 2.0,
        2.0 * x[0] + x[1] - 3.0
    ]
}

/// Return the moving-asymptotes objective `(x1 - 1)^2 + (x2 - 2)^2` at one design.
///
/// The constrained minimum is `17/9` at `[4/3, 2/3]`.
pub fn asymptotes_objective(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 1.0) * (x[0] - 1.0) + (x[1] - 2.0) * (x[1] - 2.0)
}

/// Return the moving-asymptotes residuals at one design: the inequality `x1 + x2 - 2` (feasible at
/// or below zero) and the equality `x1 - 2 x2` (satisfied at zero).
///
/// Errors: the `Evaluation` error of [`ConstraintResiduals::new`] for a NaN residual.
pub fn asymptotes_residuals(x: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(array![x[0] + x[1] - 2.0], array![x[0] - 2.0 * x[1]])
}

/// Return `residuals` as inequality residuals of a problem without equalities.
fn inequalities_only(residuals: Array1<f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(residuals, Array1::zeros(0))
}

/// Return a coefficient callback (one design per row, one output group of one column) of a scalar
/// objective, for the callback and coefficient program solvers.
fn objective_rows(
    objective: fn(ArrayView1<'_, f64>) -> f64,
) -> impl FnMut(ArrayView2<'_, f64>) -> Result<FunctionEvaluation> {
    move |points| {
        let values =
            Array2::from_shape_fn((points.nrows(), 1), |(row, _)| objective(points.row(row)));
        Ok(FunctionEvaluation::single(values))
    }
}

/// Return a coefficient callback of three inequality residuals: two output groups, the inequalities
/// `<= 0` (three columns) and no equality (zero columns).
fn inequality_rows(
    residuals: fn(ArrayView1<'_, f64>) -> Array1<f64>,
) -> impl FnMut(ArrayView2<'_, f64>) -> Result<FunctionEvaluation> {
    move |points| {
        let mut inequality = Array2::zeros((points.nrows(), 3));
        for (row, mut values) in inequality.rows_mut().into_iter().enumerate() {
            values.assign(&residuals(points.row(row)));
        }
        Ok(FunctionEvaluation {
            values: vec![inequality, Array2::zeros((points.nrows(), 0))],
            metadata: BTreeMap::new(),
        })
    }
}

/// Check the feasibility tolerance of a demo: finite and nonnegative.
fn check_tolerance(feasibility_tolerance: f64) -> Result<()> {
    if feasibility_tolerance.is_finite() && feasibility_tolerance >= 0.0 {
        Ok(())
    } else {
        Err(DesignOptError::InvalidInput(
            "feasibility_tolerance must be finite and nonnegative".into(),
        ))
    }
}

/// Return the linear-program lesson on the box `[0, upper]^2`: reference `[4, 8]`, objective -760.
fn linear_lesson(upper: f64) -> PointLesson {
    PointLesson {
        name: "Linear program".into(),
        lower: array![0.0, 0.0],
        upper: array![upper, upper],
        reference_points: array![[4.0, 8.0]],
        reference_objective: -760.0,
    }
}

/// Return the quadratic-program lesson on the box `[0, 1.5]^2`: reference `[2/3, 4/3]`, objective
/// `-74/9`.
fn quadratic_lesson() -> PointLesson {
    PointLesson {
        name: "Quadratic program".into(),
        lower: array![0.0, 0.0],
        upper: array![1.5, 1.5],
        reference_points: array![[2.0 / 3.0, 4.0 / 3.0]],
        reference_objective: -74.0 / 9.0,
    }
}

/// Check one run of the linear or quadratic lesson with its original callbacks.
///
/// Inputs: the lesson, the run, the scalar objective, the inequality residuals, and the
/// feasibility tolerance. Output: the check of [`summarize_point_result`]; its errors propagate.
fn check_with(
    lesson: &PointLesson,
    run: PointRun,
    objective: fn(ArrayView1<'_, f64>) -> f64,
    inequalities: fn(ArrayView1<'_, f64>) -> Array1<f64>,
    feasibility_tolerance: f64,
) -> Result<PointRunSummary> {
    summarize_point_result(
        lesson,
        run,
        &mut |x| Ok(objective(x)),
        Some(&mut |x| inequalities_only(inequalities(x))),
        feasibility_tolerance,
    )
}

/// One checked demo run: the independent check, the native result, the lesson, and the problem line.
#[derive(Debug, Clone)]
pub struct DemoOutcome<R> {
    /// Independent check of the run. `summary.run.trajectory` holds the path for the dashboards.
    pub summary: PointRunSummary,
    /// The native solver result, kept for inspection.
    pub result: R,
    /// Bounds, reference design, and reference objective of the demo problem.
    pub lesson: PointLesson,
    /// The sentence that states the problem and its reference, for example
    /// `"Linear program: minimize -30 x1 - 80 x2 subject to ...; reference [4, 8], objective -760."`.
    pub problem_line: String,
}

/// The coefficient route of the quadratic demo: the recovered model and its native solve.
#[derive(Debug, Clone)]
pub struct CoefficientRouteResult {
    /// Recovered coefficients `xᵀQx + linearᵀx + constant` with the rows
    /// `inequality_matrix x <= inequality_rhs`, and the recovery evidence.
    pub recovery: ProgramRecovery<QuadraticProgram>,
    /// Native active-set result on the recovered model.
    pub solve: ProgramResult,
}

/// Settings of [`linear_programming_demo`].
#[derive(Debug, Clone)]
pub struct LinearProgrammingDemoOptions {
    /// Pivot limit of both simplex phases (`SimplexOptions::max_iterations`); zero is valid.
    /// Default 30.
    pub max_iterations: usize,
    /// Positive simplex tolerance (the DesignOptPy `SimplexOptions.tolerance`): it sets both
    /// `SimplexOptions::feasibility_tolerance` and `SimplexOptions::optimality_tolerance`.
    /// Default `1e-6`.
    pub tolerance: f64,
    /// Finite, nonnegative tolerance of the independent check. Default `1e-6`.
    pub feasibility_tolerance: f64,
}

impl Default for LinearProgrammingDemoOptions {
    /// Return the DesignOptPy defaults: 30 pivots and the tolerances `1e-6`.
    fn default() -> Self {
        Self {
            max_iterations: 30,
            tolerance: 1e-6,
            feasibility_tolerance: 1e-6,
        }
    }
}

impl LinearProgrammingDemoOptions {
    /// Return the native simplex settings of these options.
    fn simplex_options(&self) -> SimplexOptions {
        SimplexOptions {
            max_iterations: self.max_iterations,
            feasibility_tolerance: self.tolerance,
            optimality_tolerance: self.tolerance,
            ..SimplexOptions::default()
        }
    }

    /// Check the settings before any model call. Errors: `InvalidInput` for a negative or
    /// nonfinite feasibility tolerance and the errors of `SimplexOptions::validate`.
    pub fn validate(&self) -> Result<()> {
        check_tolerance(self.feasibility_tolerance)?;
        self.simplex_options().validate()
    }
}

/// Solve the linear program with the callback simplex solver and check the result.
///
/// Input: the demo settings. Output: the check of method `"Linear program"` (with another pivot
/// limit than 30, `"Linear program, <n> pivot(s)"`), the callback result, and the problem line.
/// The initial design `[0.1, 0.1]` supplies only the dimension and the bound check; the simplex
/// starts at its tableau origin. Row 0 of the path is that origin, with the objective evaluated
/// there once, outside the solver counts.
///
/// Errors: `InvalidInput` for invalid settings, before any model call; `Evaluation` when the
/// optional model validation rejected the recovered model (the lesson problem is exactly affine, so
/// this does not occur); solver and check errors propagate.
pub fn linear_programming_demo(
    options: &LinearProgrammingDemoOptions,
) -> Result<DemoOutcome<CallbackProgramResult<LinearProgram>>> {
    options.validate()?;
    let lesson = linear_lesson(10.0);
    let method = if options.max_iterations == 30 {
        "Linear program".to_owned()
    } else {
        format!("Linear program, {} pivot(s)", options.max_iterations)
    };
    let result = solve_linear_program_callbacks(
        &mut objective_rows(linear_objective),
        Some(&mut inequality_rows(linear_inequalities)),
        array![0.1, 0.1].view(),
        &ProgramBounds::new(lesson.lower.clone(), lesson.upper.clone())?,
        &CallbackProgramOptions::default(),
        &options.simplex_options(),
    )?;
    let solve = result.solver_result.as_ref().ok_or_else(rejected_model)?;
    let run = PointRun::from_program(
        &method,
        solve,
        Some(linear_objective(solve.initial_point.view())),
    )?;
    let summary = check_with(
        &lesson,
        run,
        linear_objective,
        linear_inequalities,
        options.feasibility_tolerance,
    )?;
    Ok(DemoOutcome {
        summary,
        result,
        lesson,
        problem_line: "Linear program: minimize -30 x1 - 80 x2 subject to x1 + x2 <= 18, x1 + 2 x2 <= 20, -x1 + x2 <= 4, 0 <= x <= 10; reference [4, 8], objective -760.".into(),
    })
}

/// Return the error of a callback solve whose optional model validation rejected the model.
fn rejected_model() -> DesignOptError {
    DesignOptError::Evaluation(
        "the sampled validation rejected the recovered program, so the solver did not run".into(),
    )
}

/// Settings of [`quadratic_programming_demo`].
#[derive(Debug, Clone)]
pub struct QuadraticProgrammingDemoOptions {
    /// Positive active-set iteration limit (`ActiveSetOptions::max_iterations`). Default 30.
    pub max_iterations: usize,
    /// Positive active-set tolerance of the activity, residual, and gap tests (the DesignOptPy
    /// `ActiveSetOptions.tolerance`): it sets `ActiveSetOptions::feasibility_tolerance` and
    /// `ActiveSetOptions::optimality_tolerance`. `lagrange_tolerance` and `rank_tolerance` keep
    /// their defaults. Default `1e-6`.
    pub tolerance: f64,
    /// Finite, nonnegative tolerance of the independent check. Default `1e-6`.
    pub feasibility_tolerance: f64,
}

impl Default for QuadraticProgrammingDemoOptions {
    /// Return the DesignOptPy defaults: 30 iterations and the tolerances `1e-6`.
    fn default() -> Self {
        Self {
            max_iterations: 30,
            tolerance: 1e-6,
            feasibility_tolerance: 1e-6,
        }
    }
}

impl QuadraticProgrammingDemoOptions {
    /// Return the native active-set settings of these options.
    fn active_set_options(&self) -> ActiveSetOptions {
        ActiveSetOptions {
            max_iterations: self.max_iterations,
            feasibility_tolerance: self.tolerance,
            optimality_tolerance: self.tolerance,
            ..ActiveSetOptions::default()
        }
    }

    /// Check the settings before any model call. Errors: `InvalidInput` for a zero iteration limit
    /// (the DesignOptPy domain), a negative or nonfinite feasibility tolerance, and the errors of
    /// `ActiveSetOptions::validate`.
    pub fn validate(&self) -> Result<()> {
        if self.max_iterations == 0 {
            return Err(DesignOptError::InvalidInput(
                "max_iterations must be positive".into(),
            ));
        }
        check_tolerance(self.feasibility_tolerance)?;
        self.active_set_options().validate()
    }
}

/// Solve the quadratic program by the callback route and by the coefficient route, and check both.
///
/// Input: the demo settings. Output: the callback route (`solve_quadratic_program_callbacks`, which
/// recovers the coefficients itself; method `"Quadratic program, callback route"`) and the
/// coefficient route (`recover_quadratic_program`, then `solve_quadratic_program` on the recovered
/// model; method `"Quadratic program, coefficient route"`). Both start at `[0.1, 0.1]`. Both
/// checks use the original callbacks, not the recovered model, so they stay independent of the
/// coefficient recovery. Row 0 of each path is the start of the active-set solve, with the
/// objective evaluated there once, outside the solver counts. The native result lists the
/// multipliers of the three supplied rows in `inequality_multipliers` and keeps the bound
/// multipliers separately.
///
/// Errors: `InvalidInput` for invalid settings, before any model call; `Evaluation` when the
/// optional model validation rejected the recovered model (the lesson problem is exactly quadratic,
/// so this does not occur); solver and check errors propagate.
pub fn quadratic_programming_demo(
    options: &QuadraticProgrammingDemoOptions,
) -> Result<(
    DemoOutcome<CallbackProgramResult<QuadraticProgram>>,
    DemoOutcome<CoefficientRouteResult>,
)> {
    options.validate()?;
    let lesson = quadratic_lesson();
    let bounds = ProgramBounds::new(lesson.lower.clone(), lesson.upper.clone())?;
    let start = array![0.1, 0.1];
    let active_set = options.active_set_options();
    let problem_line = "Quadratic program: minimize 0.5 x1^2 + x2^2 - x1 x2 - 2 x1 - 6 x2 subject to x1 + x2 <= 2, -x1 + 2 x2 <= 2, 2 x1 + x2 <= 3, 0 <= x <= 1.5; reference [2/3, 4/3], objective -74/9 = -8.222.";
    let callback = solve_quadratic_program_callbacks(
        &mut objective_rows(quadratic_objective),
        Some(&mut inequality_rows(quadratic_inequalities)),
        start.view(),
        &bounds,
        &CallbackProgramOptions::default(),
        &active_set,
    )?;
    let callback_solve = callback.solver_result.as_ref().ok_or_else(rejected_model)?;
    let callback_summary = check_with(
        &lesson,
        PointRun::from_program(
            "Quadratic program, callback route",
            callback_solve,
            Some(quadratic_objective(callback_solve.initial_point.view())),
        )?,
        quadratic_objective,
        quadratic_inequalities,
        options.feasibility_tolerance,
    )?;
    let recovery = recover_quadratic_program(
        &mut objective_rows(quadratic_objective),
        Some(&mut inequality_rows(quadratic_inequalities)),
        &bounds,
        &CallbackProgramOptions::default(),
    )?;
    if recovery
        .validation
        .as_ref()
        .is_some_and(|check| !check.passed)
    {
        return Err(rejected_model());
    }
    let solve = solve_quadratic_program(&recovery.program, start.view(), &active_set)?;
    let coefficient_summary = check_with(
        &lesson,
        PointRun::from_program(
            "Quadratic program, coefficient route",
            &solve,
            Some(quadratic_objective(solve.initial_point.view())),
        )?,
        quadratic_objective,
        quadratic_inequalities,
        options.feasibility_tolerance,
    )?;
    Ok((
        DemoOutcome {
            summary: callback_summary,
            result: callback,
            lesson: lesson.clone(),
            problem_line: problem_line.into(),
        },
        DemoOutcome {
            summary: coefficient_summary,
            result: CoefficientRouteResult { recovery, solve },
            lesson,
            problem_line: problem_line.into(),
        },
    ))
}

/// Settings of [`sequential_linear_programming_demo`].
#[derive(Debug, Clone)]
pub struct SequentialLinearProgrammingDemoOptions {
    /// Iteration limit (`SequentialOptions::common.max_iterations`); zero only checks the start.
    /// Default 500.
    pub max_iterations: usize,
    /// Positive simplex tolerance of the subproblems and slope tolerance of the final check (the
    /// DesignOptPy SLP `tolerance`): it sets `SequentialOptions::optimality_tolerance` and the
    /// `feasibility_tolerance` and `optimality_tolerance` of `SequentialOptions::simplex_options`.
    /// The objective-change tolerance keeps its default `1e-6`. Default `1e-6`.
    pub tolerance: f64,
    /// Positive initial and largest move limit (`SequentialOptions::move_limit`). Default 0.5.
    pub move_limit: f64,
    /// Positive smallest move limit (`SequentialOptions::minimum_move_limit`). Default 0.1.
    pub minimum_move_limit: f64,
    /// True scales the move box by `max(|x_i|, 1)` per coordinate; false uses the move limit
    /// times the bound width (`SequentialOptions::relative_move_limit`). Default true.
    pub relative_move_limit: bool,
    /// Finite, nonnegative tolerance of the independent check. Default `1e-6`.
    pub feasibility_tolerance: f64,
}

impl Default for SequentialLinearProgrammingDemoOptions {
    /// Return the DesignOptPy defaults: 500 iterations, the tolerances `1e-6`, the move limits 0.5
    /// and 0.1, and the relative move box.
    fn default() -> Self {
        Self {
            max_iterations: 500,
            tolerance: 1e-6,
            move_limit: 0.5,
            minimum_move_limit: 0.1,
            relative_move_limit: true,
            feasibility_tolerance: 1e-6,
        }
    }
}

impl SequentialLinearProgrammingDemoOptions {
    /// Return the native SLP settings of these options.
    fn sequential_options(&self) -> SequentialOptions {
        let defaults = SequentialOptions::default();
        SequentialOptions {
            common: designopt_point::constrained::ConstrainedOptions {
                max_iterations: self.max_iterations,
                ..defaults.common.clone()
            },
            move_limit: self.move_limit,
            minimum_move_limit: self.minimum_move_limit,
            relative_move_limit: self.relative_move_limit,
            optimality_tolerance: self.tolerance,
            simplex_options: SimplexOptions {
                feasibility_tolerance: self.tolerance,
                optimality_tolerance: self.tolerance,
                ..defaults.simplex_options.clone()
            },
            ..defaults
        }
    }

    /// Check the settings before any model call. Errors: `InvalidInput` for a negative or
    /// nonfinite feasibility tolerance and the errors of `SequentialOptions::validate`.
    pub fn validate(&self) -> Result<()> {
        check_tolerance(self.feasibility_tolerance)?;
        self.sequential_options().validate()
    }
}

/// Solve the linear program on `[0, 20]^2` with sequential linear programming and check the result.
///
/// Input: the demo settings. Output: the check of method
/// `"Sequential linear programming, move limit <m>"` (`<m>` with six significant digits), the
/// native result, and the problem line. The start is `[0.1, 0.1]`. The linear model of an affine
/// problem is exact, so the move box alone sets the number of iterations; a larger move limit
/// therefore needs fewer iterations here.
///
/// Errors: `InvalidInput` for invalid settings, before any model call; solver and check errors
/// propagate.
pub fn sequential_linear_programming_demo(
    options: &SequentialLinearProgrammingDemoOptions,
) -> Result<DemoOutcome<ConstrainedOptimizationResult>> {
    options.validate()?;
    let lesson = linear_lesson(20.0);
    let start = array![0.1, 0.1];
    let mut residuals = |x: ArrayView1<'_, f64>| inequalities_only(linear_inequalities(x));
    let result = sequential_linear_programming(
        &mut |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(linear_objective(x)) },
        start.view(),
        &PointBounds::new(lesson.lower.clone(), lesson.upper.clone())?,
        &mut NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?,
        &options.sequential_options(),
        None,
    )?;
    let method = format!(
        "Sequential linear programming, move limit {}",
        format_general(options.move_limit, 6)
    );
    let summary = check_with(
        &lesson,
        PointRun::from_constrained(&method, &result, start.view())?,
        linear_objective,
        linear_inequalities,
        options.feasibility_tolerance,
    )?;
    Ok(DemoOutcome {
        summary,
        result,
        lesson,
        problem_line: "Sequential linear programming: the linear program on 0 <= x <= 20 from [0.1, 0.1]; reference [4, 8], objective -760.".into(),
    })
}

/// Settings of [`sequential_quadratic_programming_demo`].
#[derive(Debug, Clone)]
pub struct SequentialQuadraticProgrammingDemoOptions {
    /// Iteration limit (`SequentialOptions::common.max_iterations`); zero only checks the start.
    /// Default 30.
    pub max_iterations: usize,
    /// Nonnegative absolute objective-change tolerance of the stop test (the DesignOptPy
    /// `SqpOptions.tolerance`): it sets `SequentialOptions::common.objective_tolerance`.
    /// Default `1e-6`.
    pub tolerance: f64,
    /// True builds the Hessian estimate with damped BFGS updates; false evaluates a
    /// finite-difference Hessian (`SequentialOptions::use_bfgs`). Default true.
    pub use_bfgs: bool,
    /// Merit line search (`SequentialOptions::line_search_options`). Default golden section.
    pub line_search_options: LineSearchOptions,
    /// Finite, nonnegative tolerance of the independent check. Default `1e-6`.
    pub feasibility_tolerance: f64,
}

impl Default for SequentialQuadraticProgrammingDemoOptions {
    /// Return the DesignOptPy defaults: 30 iterations, the tolerances `1e-6`, BFGS updates, and the
    /// golden-section line search.
    fn default() -> Self {
        Self {
            max_iterations: 30,
            tolerance: 1e-6,
            use_bfgs: true,
            line_search_options: LineSearchOptions::GoldenSection(GoldenSectionOptions::default()),
            feasibility_tolerance: 1e-6,
        }
    }
}

impl SequentialQuadraticProgrammingDemoOptions {
    /// Return the native SQP settings of these options.
    fn sequential_options(&self) -> SequentialOptions {
        let defaults = SequentialOptions::default();
        SequentialOptions {
            common: designopt_point::constrained::ConstrainedOptions {
                max_iterations: self.max_iterations,
                objective_tolerance: self.tolerance,
                ..defaults.common.clone()
            },
            use_bfgs: self.use_bfgs,
            line_search_options: self.line_search_options.clone(),
            ..defaults
        }
    }

    /// Check the settings before any model call. Errors: `InvalidInput` for a negative or
    /// nonfinite feasibility tolerance and the errors of `SequentialOptions::validate`.
    pub fn validate(&self) -> Result<()> {
        check_tolerance(self.feasibility_tolerance)?;
        self.sequential_options().validate()
    }
}

/// Solve the quadratic program with sequential quadratic programming and check the result.
///
/// Input: the demo settings. Output: the check of method `"Sequential quadratic programming, BFGS"`
/// or `"Sequential quadratic programming, finite-difference Hessian"`, the native result (its
/// `counts` hold the objective rows, gradient evaluations, and Hessian evaluations), and the
/// problem line. The start is `[0.1, 0.1]`.
///
/// Errors: `InvalidInput` for invalid settings, before any model call; solver and check errors
/// propagate.
pub fn sequential_quadratic_programming_demo(
    options: &SequentialQuadraticProgrammingDemoOptions,
) -> Result<DemoOutcome<ConstrainedOptimizationResult>> {
    options.validate()?;
    let lesson = quadratic_lesson();
    let start = array![0.1, 0.1];
    let mut residuals = |x: ArrayView1<'_, f64>| inequalities_only(quadratic_inequalities(x));
    let result = sequential_quadratic_programming(
        &mut |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(quadratic_objective(x)) },
        start.view(),
        &PointBounds::new(lesson.lower.clone(), lesson.upper.clone())?,
        &mut NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?,
        &options.sequential_options(),
        None,
    )?;
    let method = if options.use_bfgs {
        "Sequential quadratic programming, BFGS"
    } else {
        "Sequential quadratic programming, finite-difference Hessian"
    };
    let summary = check_with(
        &lesson,
        PointRun::from_constrained(method, &result, start.view())?,
        quadratic_objective,
        quadratic_inequalities,
        options.feasibility_tolerance,
    )?;
    Ok(DemoOutcome {
        summary,
        result,
        lesson,
        problem_line: "Sequential quadratic programming: the quadratic program from [0.1, 0.1]; reference [2/3, 4/3], objective -74/9.".into(),
    })
}

/// Settings of [`moving_asymptotes_demo`].
#[derive(Debug, Clone)]
pub struct MovingAsymptotesDemoOptions {
    /// Iteration limit (`MovingAsymptotesOptions::common.max_iterations`); zero only checks the
    /// start. Default 100.
    pub max_iterations: usize,
    /// Positive distance of the first asymptotes from the design, in design widths
    /// (`MovingAsymptotesOptions::initial_asymptote_fraction`). Default 1.
    pub initial_asymptote_fraction: f64,
    /// Finite, nonnegative tolerance of the independent check. Default `1e-6`.
    pub feasibility_tolerance: f64,
}

impl Default for MovingAsymptotesDemoOptions {
    /// Return the DesignOptPy defaults: 100 iterations, the initial fraction 1, and the tolerance
    /// `1e-6`.
    fn default() -> Self {
        Self {
            max_iterations: 100,
            initial_asymptote_fraction: 1.0,
            feasibility_tolerance: 1e-6,
        }
    }
}

impl MovingAsymptotesDemoOptions {
    /// Return the native MMA settings of these options.
    fn asymptotes_options(&self) -> MovingAsymptotesOptions {
        let defaults = MovingAsymptotesOptions::default();
        MovingAsymptotesOptions {
            common: designopt_point::constrained::ConstrainedOptions {
                max_iterations: self.max_iterations,
                ..defaults.common.clone()
            },
            initial_asymptote_fraction: self.initial_asymptote_fraction,
            ..defaults
        }
    }

    /// Check the settings before any model call. Errors: `InvalidInput` for a negative or
    /// nonfinite feasibility tolerance and the errors of `MovingAsymptotesOptions::validate`.
    pub fn validate(&self) -> Result<()> {
        check_tolerance(self.feasibility_tolerance)?;
        self.asymptotes_options().validate()
    }
}

/// Solve the equality-constrained bowl with the method of moving asymptotes and check the result.
///
/// Input: the demo settings. Output: the check of method
/// `"Moving asymptotes, initial fraction <f>"` (`<f>` with six significant digits), the native
/// result, and the problem line. The start is `[0, 0]`. Closer asymptotes give the reciprocal
/// approximation a larger curvature, so the first step is shorter.
///
/// Errors: `InvalidInput` for invalid settings, before any model call; solver and check errors
/// propagate.
pub fn moving_asymptotes_demo(
    options: &MovingAsymptotesDemoOptions,
) -> Result<DemoOutcome<ConstrainedOptimizationResult>> {
    options.validate()?;
    let lesson = PointLesson {
        name: "Moving asymptotes".into(),
        lower: array![-2.0, -2.0],
        upper: array![4.0, 4.0],
        reference_points: array![[4.0 / 3.0, 2.0 / 3.0]],
        reference_objective: 17.0 / 9.0,
    };
    let start = array![0.0, 0.0];
    let mut residuals = asymptotes_residuals;
    let result = method_of_moving_asymptotes(
        &mut |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(asymptotes_objective(x)) },
        start.view(),
        &PointBounds::new(lesson.lower.clone(), lesson.upper.clone())?,
        &mut NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?,
        &options.asymptotes_options(),
        None,
    )?;
    let method = format!(
        "Moving asymptotes, initial fraction {}",
        format_general(options.initial_asymptote_fraction, 6)
    );
    let summary = summarize_point_result(
        &lesson,
        PointRun::from_constrained(&method, &result, start.view())?,
        &mut |x| Ok(asymptotes_objective(x)),
        Some(&mut asymptotes_residuals),
        options.feasibility_tolerance,
    )?;
    Ok(DemoOutcome {
        summary,
        result,
        lesson,
        problem_line: "Moving asymptotes: minimize (x1 - 1)^2 + (x2 - 2)^2 subject to x1 + x2 <= 2, x1 - 2 x2 = 0, -2 <= x <= 4; reference [4/3, 2/3], objective 17/9 = 1.889.".into(),
    })
}

/// Return the check line of one demo run, the text of the DesignOptPy line.
///
/// Input: a check. Output: `"<method>: status <reason>; iterations <n>; feasible <verdict>; useful
/// completion <flag>; distance to reference <d>; objective error <e>"`, with the distance and the
/// error at three significant digits (`n/a` when unavailable) and the verdict `true`, `false`, or
/// `unavailable`.
pub fn check_line(summary: &PointRunSummary) -> String {
    let number =
        |value: Option<f64>| value.map_or_else(|| "n/a".to_owned(), |v| format_general(v, 3));
    format!(
        "{}: status {}; iterations {}; feasible {}; useful completion {}; distance to reference {}; objective error {}",
        summary.run.method,
        summary.termination_reason,
        summary.run.n_iterations,
        summary
            .feasible
            .map_or_else(|| "unavailable".to_owned(), |value| value.to_string()),
        summary.useful_completion,
        number(summary.reference_distance),
        number(summary.objective_error)
    )
}

/// Return the length of the first recorded step of a checked run.
///
/// Input: a check. Output: `||path[1] - path[0]||`, the Euclidean length of the first step, `>= 0`;
/// `None` when the path has fewer than two rows.
pub fn first_step_length(summary: &PointRunSummary) -> Option<f64> {
    let points = &summary.run.trajectory.points;
    (points.nrows() >= 2).then(|| {
        points
            .row(1)
            .iter()
            .zip(points.row(0))
            .map(|(b, a)| (b - a) * (b - a))
            .sum::<f64>()
            .sqrt()
    })
}
