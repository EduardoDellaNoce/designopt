//! Check point-optimization lesson runs, list a comparison table, and draw two comparison figures.
//!
//! The point-optimization lessons share this module. A [`PointLesson`] holds a problem with known analytical
//! minima, and a [`PointRun`] holds one solver run as plain data. [`summarize_point_result`] checks a run
//! independently of the solver. [`lesson_table_lines`], [`lesson_figures`], and [`point_run_record`] turn the checks
//! into console rows, figures, and `Results.json` objects ([`crate::run_results`]).
//! [`swarm_order_two_terms`] gives the two sides of the order-2 stability test of a particle swarm.
//!
//! # Theory
//!
//! - A solver return alone does not establish the quality of a result. The solver reports its own
//!   stop decision, which a finite iteration limit or a stopping tolerance can make early. The check
//!   evaluates the original functions again and compares the design with the known minima. A small
//!   reference distance with a feasible design is the evidence that a run found a minimum. A
//!   `max_iterations` status does not prove that a design is poor, and `converged` does not prove a
//!   global minimum.
//! - The constraint violation is the largest entry of the excess vector: the positive inequality
//!   residuals, the absolute equality residuals, and the bound excesses `lower - x` and `x - upper`.
//!   The largest entry of a vector of magnitudes is its infinity norm. It has the units of the
//!   residuals, so a design is feasible at the tolerance `t` exactly when the violation is at most
//!   `t`. The solvers report the same raw excess as their `constraint_violation` result field; the
//!   check recomputes it from the callbacks instead of reading it.
//! - The nearest-minimum distance is the smallest Euclidean distance from the design to a row of the
//!   reference matrix.
//! - The error figure draws `|f - f*|` on a logarithmic axis, which shows small errors next to large
//!   ones. A logarithmic axis cannot show an exact zero, because `log(0)` does not exist, so the
//!   figure leaves such a record out; its count note names it ("omitted as nonpositive on a log
//!   axis").
//!
//! "Feasible" in these lessons refers to the constraints and bounds of the optimization problem only.
//!
//! ## Order-2 stability of a particle swarm
//!
//! A particle moves by `v[t+1] = w v[t] + c1 R1 (p - x[t]) + c2 R2 (g - x[t])` and
//! `x[t+1] = x[t] + v[t+1]`, with the inertia weight `w`, the cognitive and social coefficients `c1` and `c2`, and
//! independent uniform draws `R1, R2` in `[0, 1]`. The stagnation assumption keeps the personal best `p` and the
//! swarm best `g` fixed and ignores velocity clipping and bounds. For a fixed center `a`, the offset `y = x - a`
//! then follows `y[t+1] = (1 + w - phi[t]) y[t] - w y[t-1] + c1 R1 (p - a) + c2 R2 (g - a)` with the random
//! attraction `phi = c1 R1 + c2 R2`. Its mean is `E = (c1 + c2) / 2` and its variance `V = (c1^2 + c2^2) / 12`.
//! The last term is a random forcing. When `p = g`, the center `a = p` removes it, and the recurrence is
//! homogeneous. When `p` differs from `g` and both coefficients are positive, no fixed center removes it. The
//! weighted attractor `a = (c1 p + c2 g) / (c1 + c2)` then gives the forcing a zero mean.
//!
//! The forcing adds constant terms and first-moment terms to the recursions of the moments of `y`. It does not
//! change their eigenvalues, so the same tests hold with and without it. The first moment of `y` settles at one
//! fixed point from every start exactly when `0 < E < 2 (1 + w)` and `|w| < 1`. The first and second moments
//! together settle at one fixed point from every start exactly when
//! `(1 + w)(1 - w^2) > (1 + w) V + (1 - w)(1 + w - E)^2` for `-1 < w < 1` (Poli 2009). This order-2 test is the
//! stronger one. The settled spread of the particle is zero when a center removes the forcing and positive
//! otherwise. When the test fails, the moments do not settle at one fixed point from every start, so contraction
//! is not guaranteed. For example, `c1 = c2 = 0` gives equality: the particle feels no attraction, and it comes to
//! rest at a position that depends on its start.
//!
//! For `c1 = c2 = c` the test reduces to `c < 12 (1 - w^2) / (7 - 5 w)`. A test of the sum
//! `c1 + c2 < 24 (1 - w^2) / (7 - 5 w)` is not correct for `c1 != c2`: `w = 0.7298`, `c1 = 0`, `c2 = 3.3` passes
//! it, but the order-2 test fails (`0.8085 < 1.5715`), and the spectral radius of the second-moment recursion is
//! 1.31, so the spread grows.
//!
//! Reference: R. Poli, "Mean and variance of the sampling distribution of particle swarm optimizers during
//! stagnation", IEEE Transactions on Evolutionary Computation 13(4), 712-721, 2009.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result, format_general};
use designopt_plotting::style::{
    FIELD_LINE_COLOR, FigureColumn, FigureShape, ITEMS_PER_LINE_STYLE, MarkerShape, NEUTRAL_COLOR,
    PHASE_COLOR, item_color,
};
use designopt_plotting::{
    AxesOptions, AxisScale, ContourLayer, CoordinateOrder, FieldLimits, FigureOptions, LinePattern,
    Series2d, SeriesStyle, SvgPlot, contour_overlay_svg, contours_2d, diagnostic_svg,
};
use designopt_point::constrained::{ConstrainedOptimizationResult, ConstraintResiduals};
use designopt_point::gradient_methods::GradientOptimizationResult;
use designopt_point::population::PopulationResult;
use designopt_point::programming::ProgramResult;
use designopt_point::trajectory::{PointTrajectory, RetainedTrajectory};
use ndarray::{Array1, Array2, ArrayView1, Axis};
use serde_json::{Map, Value};

use crate::run_results::{number, numbers, optional_number, unavailable};

/// Termination reason of a check whose design or objective is not finite.
pub const INVALID_NUMERICAL_RESULT: &str = "invalid_numerical_result";

/// Thirteen objective contour levels `10^(-1 + k/3)`, `k = 0, ..., 12`: 0.1 to 1000.
///
/// The logarithmic spacing keeps the low valleys of the Rosenbrock and Himmelblau functions visible
/// next to their steep walls. The values are the `f64` results of `10.0 ** (-1.0 + k / 3.0)`.
pub const LESSON_CONTOUR_LEVELS: [f64; 13] = [
    0.1,
    0.215_443_469_003_188_34,
    0.464_158_883_361_277_86,
    1.0,
    2.154_434_690_031_883_4,
    4.641_588_833_612_779,
    10.0,
    21.544_346_900_318_846,
    46.415_888_336_127_77,
    100.0,
    215.443_469_003_188_45,
    464.158_883_361_277_73,
    1000.0,
];

/// The original objective of a lesson at one design, as the check and the figures call it.
///
/// It takes one design of the problem dimension and returns the objective value, or a callback error.
pub type LessonObjective<'a> = dyn FnMut(ArrayView1<'_, f64>) -> Result<f64> + 'a;

/// The original constraints of a lesson at one design: residuals `c(x) <= 0` and `h(x) = 0`.
///
/// It takes one design of the problem dimension and returns the residuals, or a callback error.
pub type LessonConstraints<'a> = dyn FnMut(ArrayView1<'_, f64>) -> Result<ConstraintResiduals> + 'a;

/// Grid points per axis of the objective and constraint evaluations of the path figure.
const GRID_POINTS: usize = 201;

/// Item limit of the two lesson figures. The contour segments of a 201 by 201 grid at 13 levels
/// have a few ten thousand endpoints, more than the default limit of [`FigureOptions`].
const FIGURE_MAX_POINTS: usize = 1_000_000;

/// Line width of the objective contours, in pixels: the thin background lines of the
/// point-result dashboards.
const CONTOUR_LINE_WIDTH: f64 = 0.5;

/// Line width of the constraint boundaries, in pixels.
const BOUNDARY_LINE_WIDTH: f64 = 1.6;

/// One lesson problem: the bounds and the known analytical minima.
#[derive(Debug, Clone)]
pub struct PointLesson {
    /// Display name, the first line of the comparison table, for example
    /// `"Rosenbrock valley, bounds only"`.
    pub name: String,
    /// Lower bounds, one per design variable. Not NaN; minus infinity means no bound.
    pub lower: Array1<f64>,
    /// Upper bounds, one per design variable, at least `lower`. Not NaN; plus infinity means no
    /// bound.
    pub upper: Array1<f64>,
    /// Analytical minima, one per row: shape `(m, n)` with `m >= 1` and `n` the number of bounds.
    /// Finite entries.
    pub reference_points: Array2<f64>,
    /// Finite objective value at every analytical minimum.
    pub reference_objective: f64,
}

impl PointLesson {
    /// Check the bounds, the analytical minima, and their objective value.
    ///
    /// # Errors
    ///
    /// `InvalidInput` that names the failed field, unless there is at least one design variable, the bound
    /// lengths are equal, `lower <= upper` without NaN, the reference matrix is finite with the shape `(m, n)` and
    /// `m >= 1`, and the reference objective is finite.
    pub fn validate(&self) -> Result<()> {
        let n = self.lower.len();
        if n == 0
            || self.upper.len() != n
            || self
                .lower
                .iter()
                .zip(&self.upper)
                .any(|(low, high)| low.is_nan() || high.is_nan() || low > high)
        {
            return Err(DesignOptError::InvalidInput(
                "lower and upper must be equal-length bound vectors with lower <= upper and no NaN"
                    .into(),
            ));
        }
        let points = &self.reference_points;
        if points.nrows() == 0 || points.ncols() != n || points.iter().any(|v| !v.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "reference_points must be a finite (m, n) matrix with m >= 1 and n equal to the problem dimension"
                    .into(),
            ));
        }
        if !self.reference_objective.is_finite() {
            return Err(DesignOptError::InvalidInput(
                "reference_objective must be finite".into(),
            ));
        }
        Ok(())
    }
}

/// One solver run as plain data for the independent check and the figures.
///
/// The record holds what the check and the figures need, so a test can build a case without a
/// solver result. It accepts nonfinite designs and objectives: reporting them is the task of
/// [`summarize_point_result`]. The caller keeps the solver result itself for inspection.
#[derive(Debug, Clone)]
pub struct PointRun {
    /// Display name of the method, for example `"Quasi-Newton"`.
    pub method: String,
    /// Returned design, shape `(n,)`.
    pub point: Array1<f64>,
    /// Returned objective; `None` when the solver returned none.
    pub objective_value: Option<f64>,
    /// Status text of the solver, for example `"converged"` (`OptimizationStatus::as_str`).
    pub status: String,
    /// Completed solver iterations.
    pub n_iterations: usize,
    /// The solver's own success verdict (`result.success`).
    pub solver_success: bool,
    /// Recorded path of the best design: row 0 is the start (for a population method, the best
    /// initial member) at iteration 0, then one row per retained record with its iteration number
    /// and recorded objective. `trajectory.points` has one column per design variable.
    pub trajectory: PointTrajectory,
}

impl PointRun {
    /// Copy a gradient-method result (steepest descent, conjugate gradients, quasi-Newton,
    /// modified Newton).
    ///
    /// The run holds the returned design and objective, `result.status.as_str()`, the iteration count,
    /// `result.success`, and the trajectory of [`RetainedTrajectory::trajectory`]: the initial design and every
    /// retained record. The path needs `LocalOptions::retain_history`; without it the path has one row.
    pub fn from_gradient(method: &str, result: &GradientOptimizationResult) -> Self {
        Self {
            method: method.to_owned(),
            point: result.point.clone(),
            objective_value: result.objective_value,
            status: result.status.as_str().to_owned(),
            n_iterations: result.n_iterations,
            solver_success: result.success,
            trajectory: result.trajectory(),
        }
    }

    /// Copy a constrained-method result (SLP, SQP, penalty, barrier, augmented Lagrangian, MMA).
    ///
    /// `initial_point` is the start design of the run, shape `(n,)`. The run holds the returned design and
    /// objective, `result.status.as_str()`, the iteration count, and `result.success`. The trajectory starts at
    /// `initial_point` with
    /// `result.initial_objective_value` (`None` when the solver could not evaluate it), then holds
    /// the design and the original objective of every retained outer record. The rows carry no
    /// gradient and no feasibility verdict.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `initial_point` has another length than the returned design.
    pub fn from_constrained(
        method: &str,
        result: &ConstrainedOptimizationResult,
        initial_point: ArrayView1<'_, f64>,
    ) -> Result<Self> {
        let records = result.history.iter().map(|record| {
            (
                record.iteration as f64,
                record.point.view(),
                Some(record.objective_value),
            )
        });
        Ok(Self {
            method: method.to_owned(),
            point: result.point.clone(),
            objective_value: result.objective_value,
            status: result.status.as_str().to_owned(),
            n_iterations: result.n_iterations,
            solver_success: result.success,
            trajectory: plain_trajectory(initial_point, result.initial_objective_value, records)?,
        })
    }

    /// Copy a scalar population result (genetic algorithm, differential evolution, particle swarm).
    ///
    /// The result must retain its initial population (`PopulationOptions::retain_populations`, default true).
    /// The run holds the best observed design and objective, `result.public_status().as_str()`, the generation
    /// count, and `result.success`. The trajectory starts at the best initial member (the lowest finite objective,
    /// the first on ties), then holds the best design so far and its objective of every retained generation record.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when the result holds no design, retains no initial population, has
    /// no finite initial objective, or has a record without a design.
    pub fn from_population(method: &str, result: &PopulationResult) -> Result<Self> {
        let point = result.point.clone().ok_or_else(|| {
            DesignOptError::InvalidInput("the population result holds no design".into())
        })?;
        let (start, value) = best_initial_member(result)?;
        if result.history.iter().any(|record| record.point.is_none()) {
            return Err(DesignOptError::InvalidInput(
                "a population record holds no design".into(),
            ));
        }
        let records = result.history.iter().filter_map(|record| {
            record.point.as_ref().map(|design| {
                (
                    record.iteration as f64,
                    design.view(),
                    record.objective_value,
                )
            })
        });
        Ok(Self {
            method: method.to_owned(),
            point,
            objective_value: result.objective_value,
            status: result.public_status().as_str().to_owned(),
            n_iterations: result.n_iterations,
            solver_success: result.success,
            trajectory: plain_trajectory(start, Some(value), records)?,
        })
    }

    /// Copy a linear or quadratic program result (simplex or active-set solver).
    ///
    /// `initial_objective_value` is the original objective at `result.initial_point`, which the result does not hold
    /// (`None` leaves row 0 without a value). The caller evaluates it once, outside the solver counts. The run
    /// holds the returned design and objective, `result.status.as_str()`, the iteration count, and
    /// `result.success`. The trajectory starts
    /// at `result.initial_point` (the simplex tableau origin, or the repaired quadratic start), then
    /// holds the candidate and its objective of every retained pivot or active-set step.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when a record design has another length than the start design.
    pub fn from_program(
        method: &str,
        result: &ProgramResult,
        initial_objective_value: Option<f64>,
    ) -> Result<Self> {
        let records = result.history.iter().map(|record| {
            (
                record.iteration as f64,
                record.point.view(),
                record.objective_value,
            )
        });
        Ok(Self {
            method: method.to_owned(),
            point: result.point.clone(),
            objective_value: result.objective_value,
            status: result.status.as_str().to_owned(),
            n_iterations: result.n_iterations,
            solver_success: result.success,
            trajectory: plain_trajectory(
                result.initial_point.view(),
                initial_objective_value,
                records,
            )?,
        })
    }

    /// Check that the trajectory fits the design: one column per design variable and one entry
    /// of each trajectory vector per row.
    ///
    /// Finiteness is not checked.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when a shape does not match.
    pub fn validate(&self) -> Result<()> {
        let trajectory = &self.trajectory;
        let rows = trajectory.points.nrows();
        if trajectory.points.ncols() != self.point.len() {
            return Err(DesignOptError::InvalidInput(
                "the trajectory must hold one column per design variable".into(),
            ));
        }
        if [
            trajectory.iterations.len(),
            trajectory.objective_values.len(),
            trajectory.gradients.len(),
            trajectory.feasible.len(),
        ]
        .iter()
        .any(|&length| length != rows)
        {
            return Err(DesignOptError::InvalidInput(
                "the trajectory vectors must have one entry per path row".into(),
            ));
        }
        Ok(())
    }
}

/// Return the best member of the initial population of a population run and its objective: the
/// lowest finite objective, the first on ties.
///
/// Returns `InvalidInput` when the result retains no initial population
/// (`PopulationOptions::retain_populations`) or holds no finite initial objective.
pub(crate) fn best_initial_member(result: &PopulationResult) -> Result<(ArrayView1<'_, f64>, f64)> {
    let initial = result.initial_population.as_ref().ok_or_else(|| {
        DesignOptError::InvalidInput(
            "the run did not retain its initial population: set retain_populations".into(),
        )
    })?;
    let (best, value) = initial
        .objectives
        .iter()
        .enumerate()
        .filter_map(|(row, value)| value.filter(|v| v.is_finite()).map(|v| (row, v)))
        .fold(
            None,
            |best: Option<(usize, f64)>, (row, value)| match best {
                Some((_, known)) if known <= value => best,
                _ => Some((row, value)),
            },
        )
        .ok_or_else(|| {
            DesignOptError::InvalidInput("the initial population holds no finite objective".into())
        })?;
    Ok((initial.points.row(best), value))
}

/// Build a trajectory from a start row and records without gradients or feasibility verdicts.
///
/// The start objective is `None` when unavailable. The records are `(iteration, design, objective)`, each design
/// with the length of the start design. The trajectory has the start at iteration 0, then the records in order.
/// The function copies values only. Returns `InvalidInput` when a design has another length than the start design.
fn plain_trajectory<'a>(
    initial_point: ArrayView1<'_, f64>,
    initial_objective_value: Option<f64>,
    records: impl Iterator<Item = (f64, ArrayView1<'a, f64>, Option<f64>)>,
) -> Result<PointTrajectory> {
    let mut rows = vec![initial_point.to_owned()];
    let mut iterations = vec![0.0];
    let mut objective_values = vec![initial_objective_value];
    for (iteration, design, value) in records {
        rows.push(design.to_owned());
        iterations.push(iteration);
        objective_values.push(value);
    }
    let views: Vec<ArrayView1<'_, f64>> = rows.iter().map(|row| row.view()).collect();
    let points = ndarray::stack(Axis(0), &views).map_err(|_| {
        DesignOptError::InvalidInput(
            "every path design must have the length of the start design".into(),
        )
    })?;
    let rows = iterations.len();
    Ok(PointTrajectory {
        iterations,
        points,
        objective_values,
        gradients: vec![None; rows],
        feasible: vec![None; rows],
    })
}

/// The independent check of one run.
#[derive(Debug, Clone)]
pub struct PointRunSummary {
    /// The checked run.
    pub run: PointRun,
    /// Objective evaluated again at `run.point`, as the callback returned it. `None` when no
    /// callback ran, because the design is not finite.
    pub recomputed_objective: Option<f64>,
    /// `run.status` for a numerically valid result, else [`INVALID_NUMERICAL_RESULT`].
    pub termination_reason: String,
    /// Largest raw constraint or bound excess at the design (tolerance zero), finite and `>= 0`.
    /// `None` for a numerically invalid result.
    pub constraint_violation: Option<f64>,
    /// `constraint_violation <= feasibility_tolerance`. `None` for a numerically invalid result.
    pub feasible: Option<bool>,
    /// `feasible == Some(true)` and `run.solver_success`.
    pub useful_completion: bool,
    /// Euclidean distance to the nearest analytical minimum. `None` for a nonfinite design.
    pub reference_distance: Option<f64>,
    /// `|recomputed_objective - reference_objective|`. `None` when the recomputed objective is not
    /// finite or not available.
    pub objective_error: Option<f64>,
}

/// Check one returned design against the original functions and the analytical minima.
///
/// The function evaluates `objective` and `constraints` once at `run.point`. These calls are
/// outside every solver count.
///
/// `constraints` returns the `c(x) <= 0` and `h(x) = 0` residuals (`None` for a bound-only problem). The
/// feasibility tolerance is finite and `>= 0`, in residual units, shared by every residual and bound.
///
/// The rules, in order:
///
/// 1. A nonfinite coordinate of `run.point` runs no callback. The recomputed objective is `None`,
///    the termination reason is [`INVALID_NUMERICAL_RESULT`], and the violation, the verdict, the
///    distance, and the error are `None`.
/// 2. Otherwise the objective and the constraints are evaluated at the design. The excess is
///    `max(0, largest residual violation, max(lower - x), max(x - upper))`.
/// 3. The result is numerically valid when `run.objective_value` and the recomputed objective are
///    both finite values. A valid result keeps `run.status` as the termination reason and reports
///    the excess and the verdict `excess <= feasibility_tolerance`. An invalid result gets
///    [`INVALID_NUMERICAL_RESULT`] and `None` for both.
/// 4. The distance is the smallest Euclidean distance to a row of `lesson.reference_points`. The
///    error is `|recomputed - reference_objective|` when the recomputed objective is finite, else
///    `None`.
/// 5. `useful_completion` is `feasible == Some(true)` and `run.solver_success`.
///
/// The check does not replace the solver's verdict; it tests it. The verdict here uses one shared
/// tolerance for every residual and the exact bounds. A solver can use per-source tolerances, so the
/// two verdicts can differ near the tolerance. For example, the penalty run of the constrained
/// Rosenbrock lesson violates `x1 <= 0.5` by about `9.5e-7`.
///
/// # Errors
///
/// `InvalidInput` for an invalid lesson, a negative or nonfinite tolerance, a design with
/// another length than the bounds, or a trajectory that does not fit the design;
/// `Evaluation("constraint residuals at the checked design must be finite")` for a NaN or infinite
/// residual; callback errors propagate.
pub fn summarize_point_result(
    lesson: &PointLesson,
    run: PointRun,
    objective: &mut LessonObjective<'_>,
    constraints: Option<&mut LessonConstraints<'_>>,
    feasibility_tolerance: f64,
) -> Result<PointRunSummary> {
    lesson.validate()?;
    if !feasibility_tolerance.is_finite() || feasibility_tolerance < 0.0 {
        return Err(DesignOptError::InvalidInput(
            "feasibility_tolerance must be finite and nonnegative".into(),
        ));
    }
    if run.point.len() != lesson.lower.len() {
        return Err(DesignOptError::InvalidInput(format!(
            "run.point must have {} entries, the problem dimension",
            lesson.lower.len()
        )));
    }
    run.validate()?;
    if run.point.iter().any(|v| !v.is_finite()) {
        return Ok(PointRunSummary {
            run,
            recomputed_objective: None,
            termination_reason: INVALID_NUMERICAL_RESULT.to_owned(),
            constraint_violation: None,
            feasible: None,
            useful_completion: false,
            reference_distance: None,
            objective_error: None,
        });
    }
    let point = run.point.view();
    let recomputed = objective(point)?;
    let mut excess: f64 = 0.0;
    if let Some(constraints) = constraints {
        let residuals = constraints(point)?;
        if residuals
            .inequality
            .iter()
            .chain(&residuals.equality)
            .any(|v| !v.is_finite())
        {
            return Err(DesignOptError::Evaluation(
                "constraint residuals at the checked design must be finite".into(),
            ));
        }
        excess = excess.max(residuals.violation());
    }
    for ((&x, &low), &high) in point.iter().zip(&lesson.lower).zip(&lesson.upper) {
        excess = excess.max(low - x).max(x - high);
    }
    let valid = run.objective_value.is_some_and(f64::is_finite) && recomputed.is_finite();
    let feasible = valid.then_some(excess <= feasibility_tolerance);
    let distance = lesson
        .reference_points
        .rows()
        .into_iter()
        .map(|reference| {
            reference
                .iter()
                .zip(point)
                .map(|(r, x)| (r - x) * (r - x))
                .sum::<f64>()
                .sqrt()
        })
        .fold(f64::INFINITY, f64::min);
    Ok(PointRunSummary {
        termination_reason: if valid {
            run.status.clone()
        } else {
            INVALID_NUMERICAL_RESULT.to_owned()
        },
        recomputed_objective: Some(recomputed),
        constraint_violation: valid.then_some(excess),
        feasible,
        useful_completion: feasible == Some(true) && run.solver_success,
        reference_distance: Some(distance),
        objective_error: recomputed
            .is_finite()
            .then(|| (recomputed - lesson.reference_objective).abs()),
        run,
    })
}

/// Return the lesson name and one checked table row per run, as console lines.
///
/// The lines are the lesson name, the header, and one row per check, in method order. The columns
/// are the method (24 characters), the completed iterations (10), the termination reason (24, the
/// length of `invalid_numerical_result`), the design (28; five significant digits per coordinate),
/// the recomputed objective (12; four significant digits, `nan` when no callback ran), the distance
/// to the nearest analytical minimum (12; three significant digits, `n/a` when unavailable), and the
/// verdict (11; `true`, `false`, or `unavailable`). Numbers use the `%.<digits>g` format
/// ([`format_general`]).
pub fn lesson_table_lines(lesson: &PointLesson, summaries: &[PointRunSummary]) -> Vec<String> {
    let mut lines = vec![
        lesson.name.clone(),
        format!(
            "  {:<24} {:>10}  {:<24} {:<28} {:>12} {:>12} {:>11}",
            "method", "iterations", "termination", "design", "objective", "distance", "feasible"
        ),
    ];
    for summary in summaries {
        let run = &summary.run;
        let design = format!(
            "[{}]",
            run.point
                .iter()
                .map(|&value| format_general(value, 5))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let objective = format_general(summary.recomputed_objective.unwrap_or(f64::NAN), 4);
        let distance = summary
            .reference_distance
            .map_or_else(|| "n/a".to_owned(), |value| format_general(value, 3));
        let feasible = summary
            .feasible
            .map_or_else(|| "unavailable".to_owned(), |value| value.to_string());
        lines.push(format!(
            "  {:<24} {:>10}  {:<24} {design:<28} {objective:>12} {distance:>12} {feasible:>11}",
            run.method, run.n_iterations, summary.termination_reason
        ));
    }
    lines
}

/// Draw the search paths and the objective errors of the checked runs of a two-variable lesson.
///
/// The lesson has two design variables and finite bounds of positive width. The checks are in method order:
/// run `i` takes the item color `i`. `constraints` is `None` for a bound-only problem. The function evaluates the
/// objective, and the constraints when given, once on a 201 by 201 grid over the bounds (40 401 designs each),
/// outside every solver count. The function returns two figures:
///
/// - The path figure, drawn with [`contour_overlay_svg`] on the bounds with one screen scale: the
///   objective contours at [`LESSON_CONTOUR_LEVELS`] (thin lines in `FIELD_LINE_COLOR`, legend
///   `"objective contours"`); the zero level of every inequality column (`NEUTRAL_COLOR`, solid,
///   `"inequality boundary k"`) and of every equality column (`item_color(3)`, dashed,
///   `"equality boundary k"`), `k` from 1; then the path of each run with lines and markers
///   (`item_color(i)`, marker shape `i mod 4`, dashed from the seventh run, legend the method name);
///   and last the analytical minima as `NEUTRAL_COLOR` plus signs (`"analytical minimum"`), on top
///   of the paths, which often end on a minimum. The markers of an earlier run are larger, so runs
///   that end at one design stay visible as nested shapes, also under a plus sign. Title `"Best-design paths on objective
///   contours"`, key title `"marker: best design of an iteration"`, axis labels `$x_{1}$` and
///   `$x_{2}$`.
/// - The error figure, drawn with [`diagnostic_svg`]: `|f_k - f*|` of each path row over its
///   iteration number on a logarithmic vertical axis, with the colors, markers, and line styles of
///   the path figure. A row without an objective value is a missing value, marked below the axis.
///   An exact zero error has no position on the logarithmic axis; the figure omits it, and its
///   count note names it ("omitted as nonpositive on a log axis"). Title
///   `"Objective error of the best design"`, axis labels `iteration` and `|f - f*|`.
///
/// The legend lies above the axes, and its order is the drawing order (contours, boundaries, runs, minima). The
/// contour view draws no filled field below the lines. Each kind of boundary keeps one line pattern; every
/// point-optimization lesson has at most one boundary of each kind.
///
/// # Errors
///
/// `InvalidInput` for an invalid lesson, another dimension than two, a bound that is not
/// finite or has no positive width, no check, a run whose design or trajectory does not have two
/// columns, iteration numbers that do not strictly increase, or constraint residuals whose counts
/// change between designs; the errors of the two figure functions; callback errors propagate.
pub fn lesson_figures(
    lesson: &PointLesson,
    summaries: &[PointRunSummary],
    objective: &mut LessonObjective<'_>,
    constraints: Option<&mut LessonConstraints<'_>>,
) -> Result<(SvgPlot, SvgPlot)> {
    draw_lesson(lesson, summaries, objective, constraints, false)
}

/// Draw the overview and error figure for a population comparison with per-method detail panels.
///
/// Inputs and errors follow [`lesson_figures`] for a bound-only problem. The overview draws
/// the paths first, then marks each initial best member and each returned design.
pub fn population_lesson_figures(
    lesson: &PointLesson,
    summaries: &[PointRunSummary],
    objective: &mut LessonObjective<'_>,
) -> Result<(SvgPlot, SvgPlot)> {
    draw_lesson(lesson, summaries, objective, None, true)
}

fn draw_lesson(
    lesson: &PointLesson,
    summaries: &[PointRunSummary],
    objective: &mut LessonObjective<'_>,
    constraints: Option<&mut LessonConstraints<'_>>,
    overview: bool,
) -> Result<(SvgPlot, SvgPlot)> {
    lesson.validate()?;
    if lesson.lower.len() != 2 {
        return Err(DesignOptError::InvalidInput(
            "lesson_figures needs a problem with two design variables".into(),
        ));
    }
    if lesson
        .lower
        .iter()
        .zip(&lesson.upper)
        .any(|(low, high)| !low.is_finite() || !high.is_finite() || low >= high)
    {
        return Err(DesignOptError::InvalidInput(
            "lesson_figures needs finite bounds of positive width".into(),
        ));
    }
    if summaries.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "lesson_figures needs at least one summary".into(),
        ));
    }
    for summary in summaries {
        if summary.run.point.len() != 2 {
            return Err(DesignOptError::InvalidInput(
                "lesson_figures needs runs with two design variables".into(),
            ));
        }
        summary.run.validate()?;
    }
    let x = Array1::linspace(lesson.lower[0], lesson.upper[0], GRID_POINTS).to_vec();
    let y = Array1::linspace(lesson.lower[1], lesson.upper[1], GRID_POINTS).to_vec();
    // Values are indexed [y, x], the layout of `contours_2d`.
    let mut values = Array2::zeros((GRID_POINTS, GRID_POINTS));
    let mut design = Array1::zeros(2);
    for ((j, i), value) in values.indexed_iter_mut() {
        design[0] = x[i];
        design[1] = y[j];
        *value = objective(design.view())?;
    }
    let limits = FieldLimits::default();
    let mut contours = vec![(
        "objective contours".to_owned(),
        contours_2d(&x, &y, values.view(), &LESSON_CONTOUR_LEVELS, &limits)?,
        FIELD_LINE_COLOR,
        LinePattern::Solid,
        CONTOUR_LINE_WIDTH,
    )];
    if let Some(constraints) = constraints {
        let mut inequality: Vec<Array2<f64>> = Vec::new();
        let mut equality: Vec<Array2<f64>> = Vec::new();
        for j in 0..GRID_POINTS {
            for i in 0..GRID_POINTS {
                design[0] = x[i];
                design[1] = y[j];
                let residuals = constraints(design.view())?;
                if j == 0 && i == 0 {
                    inequality =
                        vec![Array2::zeros((GRID_POINTS, GRID_POINTS)); residuals.inequality.len()];
                    equality =
                        vec![Array2::zeros((GRID_POINTS, GRID_POINTS)); residuals.equality.len()];
                } else if residuals.inequality.len() != inequality.len()
                    || residuals.equality.len() != equality.len()
                {
                    return Err(DesignOptError::InvalidInput(
                        "constraint residual counts must not change between designs".into(),
                    ));
                }
                for (column, value) in inequality.iter_mut().zip(&residuals.inequality) {
                    column[[j, i]] = *value;
                }
                for (column, value) in equality.iter_mut().zip(&residuals.equality) {
                    column[[j, i]] = *value;
                }
            }
        }
        for (k, column) in inequality.iter().enumerate() {
            contours.push((
                format!("inequality boundary {}", k + 1),
                contours_2d(&x, &y, column.view(), &[0.0], &limits)?,
                NEUTRAL_COLOR,
                LinePattern::Solid,
                BOUNDARY_LINE_WIDTH,
            ));
        }
        for (k, column) in equality.iter().enumerate() {
            contours.push((
                format!("equality boundary {}", k + 1),
                contours_2d(&x, &y, column.view(), &[0.0], &limits)?,
                item_color(3),
                LinePattern::Dashed,
                BOUNDARY_LINE_WIDTH,
            ));
        }
    }
    let layers: Vec<ContourLayer<'_>> = contours
        .iter()
        .map(|(label, contour, color, pattern, width)| ContourLayer {
            label: label.clone(),
            contour,
            color: *color,
            pattern: *pattern,
            line_width: *width,
        })
        .collect();
    let mut paths: Vec<Series2d> = summaries
        .iter()
        .enumerate()
        .map(|(index, summary)| Series2d {
            label: summary.run.method.clone(),
            points: summary
                .run
                .trajectory
                .points
                .rows()
                .into_iter()
                .map(|row| [row[0], row[1]])
                .collect(),
            color: item_color(index),
            style: if overview {
                SeriesStyle::Line(CoordinateOrder::AsProvided)
            } else {
                SeriesStyle::LineAndMarkers(CoordinateOrder::AsProvided)
            },
            dashed: index >= ITEMS_PER_LINE_STYLE,
        })
        .collect();
    if overview {
        // Intermediate steps use the detail panels. Nested markers here would cover both endpoints.
        let starts: Vec<_> = paths
            .iter()
            .filter_map(|path| path.points.first().copied())
            .collect();
        let ends = summaries
            .iter()
            .map(|s| [s.run.point[0], s.run.point[1]])
            .collect();
        for (points, label, shape) in [
            (starts, "start", MarkerShape::Square),
            (ends, "final design", MarkerShape::Diamond),
        ] {
            paths.push(Series2d {
                label: label.into(),
                points,
                // The darker plus must stay visible inside a final design at a minimum.
                color: PHASE_COLOR,
                style: SeriesStyle::ScatterShape(shape),
                dashed: false,
            });
        }
    }
    // Above the paths, which often end on a minimum. The open plus sign leaves a method marker
    // under it visible, and an explicit shape keeps the shapes of the method markers.
    paths.push(Series2d {
        label: "analytical minimum".into(),
        points: lesson
            .reference_points
            .rows()
            .into_iter()
            .map(|row| [row[0], row[1]])
            .collect(),
        color: NEUTRAL_COLOR,
        style: SeriesStyle::ScatterShape(MarkerShape::Plus),
        dashed: false,
    });
    let path_figure = contour_overlay_svg(
        &layers,
        &paths,
        &FigureOptions {
            title: if overview {
                "Overview on objective contours"
            } else {
                "Best-design paths on objective contours"
            }
            .into(),
            max_points: FIGURE_MAX_POINTS,
            ..FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full)
        },
        &AxesOptions {
            x_label: "$x_{1}$".into(),
            y_label: "$x_{2}$".into(),
            x_limits: Some((lesson.lower[0], lesson.upper[0])),
            y_limits: Some((lesson.lower[1], lesson.upper[1])),
            equal_aspect: Some(true),
            ..AxesOptions::default()
        },
        if overview {
            ""
        } else {
            "marker: best design of an iteration"
        },
    )?;
    let errors: Vec<Series2d> = summaries
        .iter()
        .enumerate()
        .map(|(index, summary)| {
            let trajectory = &summary.run.trajectory;
            Series2d {
                label: summary.run.method.clone(),
                points: trajectory
                    .iterations
                    .iter()
                    .zip(&trajectory.objective_values)
                    .map(|(&iteration, value)| {
                        [
                            iteration,
                            value.map_or(f64::NAN, |v| (v - lesson.reference_objective).abs()),
                        ]
                    })
                    .collect(),
                color: item_color(index),
                // Only ordered curves mark a missing value on the axis.
                style: SeriesStyle::LineAndMarkers(CoordinateOrder::StrictlyIncreasing),
                dashed: index >= ITEMS_PER_LINE_STYLE,
            }
        })
        .collect();
    let error_figure = diagnostic_svg(
        &errors,
        &[],
        &[],
        &FigureOptions {
            title: "Objective error of the best design".into(),
            max_points: FIGURE_MAX_POINTS,
            ..FigureOptions::default()
        },
        &AxesOptions {
            x_label: "iteration".into(),
            y_label: "|f - f*|".into(),
            y_scale: AxisScale::Log,
            ..AxesOptions::default()
        },
    )?;
    Ok((path_figure, error_figure))
}

/// The checked runs of one comparison lesson.
#[derive(Debug, Clone)]
pub struct PointLessonResult {
    /// Bounds and analytical minima of the lesson.
    pub lesson: PointLesson,
    /// One check per run, in method order.
    pub summaries: Vec<PointRunSummary>,
    /// Nonnegative wall-clock time of the searches and their checks, in seconds. It depends on the
    /// computer and its load.
    pub elapsed_seconds: f64,
}

/// The checked runs of the constrained comparison lesson and the final multiplier.
#[derive(Debug, Clone)]
pub struct ConstrainedLessonResult {
    /// The checked runs.
    pub lesson: PointLessonResult,
    /// Final multiplier of `x1 - 0.5 <= 0` of the augmented-Lagrangian search
    /// (`inequality_multipliers[0]`); the analytical value is 1. `None` when the result holds no
    /// multiplier.
    pub augmented_lagrangian_multiplier: Option<f64>,
}

/// Return the Hessian of the two-variable Rosenbrock function at one design.
///
/// The design `[x1, x2]` is finite. The result is the symmetric matrix of second derivatives of
/// `f(x) = (1 - x1)^2 + 100 (x2 - x1^2)^2`:
/// `[[2 - 400 x2 + 1200 x1^2, -400 x1], [-400 x1, 200]]`. The formula comes from differentiating
/// `f` twice; no callback runs. At the minimum `[1, 1]` the matrix is `[[802, -400], [-400, 200]]`.
pub fn rosenbrock_hessian(point: [f64; 2]) -> [[f64; 2]; 2] {
    let [x1, x2] = point;
    [
        [2.0 - 400.0 * x2 + 1200.0 * x1 * x1, -400.0 * x1],
        [-400.0 * x1, 200.0],
    ]
}

/// Return the two eigenvalues of a symmetric 2 by 2 matrix in ascending order.
///
/// The matrix `[[a, b], [b, d]]` is finite; the lower off-diagonal entry is not read.
/// The result is `m - r` and `m + r` with `m = (a + d) / 2` and `r = hypot((a - d) / 2, b)`, the roots of
/// the characteristic polynomial. The ratio of the largest to the smallest magnitude is the
/// condition number of a positive-definite matrix.
pub fn symmetric_eigenvalues(matrix: [[f64; 2]; 2]) -> [f64; 2] {
    let [[a, b], [_, d]] = matrix;
    let mean = 0.5 * (a + d);
    let radius = (0.5 * (a - d)).hypot(b);
    [mean - radius, mean + radius]
}

/// Return the two sides of the order-2 stability test of a particle swarm.
///
/// The inertia weight `w` is finite; the cognitive and social coefficients `c1` and `c2` are finite,
/// nonnegative, and each at most `1e150`. The [module theory](self#order-2-stability-of-a-particle-swarm)
/// derives the test.
///
/// Returns `Ok(None)` when `|w| >= 1`, outside every stability region. Otherwise `(left, right)`
/// with `left = (1 + w)(1 - w^2)`, evaluated as `(1 - w)(1 + w)^2`, and
/// `right = (1 + w) V + (1 - w)(1 + w - E)^2`, where `E = (c1 + c2) / 2` and
/// `V = (c1^2 + c2^2) / 12`. The swarm is order-2 stable exactly when `left > right`. When `left <= right`,
/// contraction is not guaranteed.
///
/// # Errors
///
/// `InvalidInput("inertia, cognitive, and social must be finite, and cognitive and social
/// nonnegative")` and `InvalidInput("cognitive and social must be at most 1e150, so that their
/// squares stay finite")`.
///
/// # Notes
///
/// The form `(1 - w)(1 + w)^2` of `left` is the form of the second term of `right` at `E = 0`, and the squares
/// are products. Zero coefficients then give two equal floats, and the test reports them outside the region.
/// With `(1 + w)(1 - w^2)`, rounding puts `left` above `right` for some inertia values, for example `w = 0.001`.
///
/// The supported coefficient magnitude is at most `1e150`, so the squares `c1^2` and `c2^2`, and both terms, stay
/// finite. A coefficient above about `1.3e154` has a square above the largest float. The bound excludes no stable
/// swarm: `left > right` needs `0 < E < 2 (1 + w) < 4`, so a coefficient of 8 or more is always outside the region.
pub fn swarm_order_two_terms(
    inertia: f64,
    cognitive: f64,
    social: f64,
) -> Result<Option<(f64, f64)>> {
    if !inertia.is_finite()
        || !cognitive.is_finite()
        || !social.is_finite()
        || cognitive < 0.0
        || social < 0.0
    {
        return Err(DesignOptError::InvalidInput(
            "inertia, cognitive, and social must be finite, and cognitive and social nonnegative"
                .into(),
        ));
    }
    if cognitive > 1e150 || social > 1e150 {
        return Err(DesignOptError::InvalidInput(
            "cognitive and social must be at most 1e150, so that their squares stay finite".into(),
        ));
    }
    let w = inertia;
    if w.abs() >= 1.0 {
        return Ok(None);
    }
    let mean = (cognitive + social) / 2.0;
    let variance = (cognitive * cognitive + social * social) / 12.0;
    let left = (1.0 - w) * ((1.0 + w) * (1.0 + w));
    let shift = 1.0 + w - mean;
    let right = (1.0 + w) * variance + (1.0 - w) * (shift * shift);
    Ok(Some((left, right)))
}

/// Return one checked run as an object of the `results` part of `Results.json`.
///
/// `summary` comes from [`summarize_point_result`]. The function copies values, computes nothing, and cannot
/// fail.
///
/// The result is a new JSON object with thirteen keys. From
/// `summary.run`: `method` (text), `status` (text), `solver_success` (Boolean), `n_iterations`
/// (integer), `point` (the returned design as a list of floats), and `objective_value` (float). From
/// the summary: `recomputed_objective` (float), `termination_reason` (text), `constraint_violation`
/// (float or the unavailable tag), `feasible` (Boolean or the unavailable tag), `useful_completion`
/// (Boolean), and `reference_distance` and `objective_error` (float or the unavailable tag). Every
/// float comes from the [`crate::run_results`] helpers, so a NaN or an infinity is its nonfinite tag
/// and never `null`.
///
/// A missing objective (`None` in `objective_value` or `recomputed_objective`) is the NaN tag
/// `{"state": "nonfinite", "value": "nan"}`. No reader needs to tell it from a computed NaN:
/// either one makes the result invalid, with the termination reason [`INVALID_NUMERICAL_RESULT`].
/// The other `None` values are the unavailable tag `{"state": "unavailable"}`. Neither value reads
/// back as zero.
pub fn point_run_record(summary: &PointRunSummary) -> Value {
    let run = &summary.run;
    let mut record = Map::new();
    record.insert("method".into(), Value::from(run.method.as_str()));
    record.insert("status".into(), Value::from(run.status.as_str()));
    record.insert("solver_success".into(), Value::from(run.solver_success));
    record.insert("n_iterations".into(), Value::from(run.n_iterations));
    record.insert("point".into(), numbers(run.point.iter().copied()));
    record.insert(
        "objective_value".into(),
        number(run.objective_value.unwrap_or(f64::NAN)),
    );
    record.insert(
        "recomputed_objective".into(),
        number(summary.recomputed_objective.unwrap_or(f64::NAN)),
    );
    record.insert(
        "termination_reason".into(),
        Value::from(summary.termination_reason.as_str()),
    );
    record.insert(
        "constraint_violation".into(),
        optional_number(summary.constraint_violation),
    );
    record.insert(
        "feasible".into(),
        summary.feasible.map_or_else(unavailable, Value::from),
    );
    record.insert(
        "useful_completion".into(),
        Value::from(summary.useful_completion),
    );
    record.insert(
        "reference_distance".into(),
        optional_number(summary.reference_distance),
    );
    record.insert(
        "objective_error".into(),
        optional_number(summary.objective_error),
    );
    Value::Object(record)
}
