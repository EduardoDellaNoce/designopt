//! Alternating direction method of multipliers (ADMM) for convex quadratic programs.
//!
//! Write the objective as `x' P x / 2 + c' x + constant` with `P = 2 Q` positive
//! semidefinite. Collect equalities, inequalities and bounded coordinates in
//! `lower <= A x <= upper`. Equalities have coincident limits. The design `x` carries
//! the objective. A copy `z` of `A x` carries the restrictions. During iteration
//! only `z` must stay inside the intervals.
//!
//! The splitting of Stellato et al. (2020) gives a symmetric Karush-Kuhn-Tucker
//! (KKT) system. The proximal weight sigma keeps the design block positive definite
//! even for a linear objective. The negative dual block permits dependent rows.
//! Reuse the dense factors until the penalty rho changes.
//!
//! ```text
//! [P + sigma I     A'    ] [x_tilde] = [sigma x - c]
//! [A              -I/rho ] [nu     ]   [z - y/rho  ]
//! ```
//!
//! Relax the step toward `x_tilde` and `A x_tilde`. Project the relaxed row values
//! plus `y/rho` onto the intervals. The projection error times rho gives the new
//! multiplier `y`. The primal residual measures disagreement between the blocks.
//! The dual residual measures stationarity. Small residuals do not bound solution
//! error on an ill-conditioned problem.
//!
//! Polishing solves the equality problem at the projected endpoints. An incorrect
//! active set or a singular system can defeat polishing. A separate feasibility
//! and duality-gap check qualifies the polished design. Successive differences of
//! `y` or `x` can approach a separating multiplier or a descent direction
//! (Banjac et al., 2019). Both require independent checks on the caller's data.
//! Rounding can prevent a proof.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::Result;
use nalgebra::DMatrix;
use ndarray::{Array1, Array2, ArrayView1, Axis, concatenate};

use super::quadratic_evidence::{
    Tightness, certificate, dual_infeasibility, finish, primal_infeasibility, record,
    verified_origin,
};
use super::{
    ProgramIteration, ProgramResult, QuadraticProgram, checked_quadratic, empty_result, invalid,
    max_abs, objective_value, positive_controls,
};
use crate::{OptimizationStatus, bunch_kaufman};

/// Controls for the alternating direction method of multipliers.
#[derive(Clone, Debug)]
pub struct AdmmOptions {
    /// Maximum splitting steps, at least one. Default `4000`.
    pub max_iterations: usize,
    /// Positive finite initial penalty for disagreement between blocks. Default `0.1`.
    pub rho: f64,
    /// Balance residuals relative to their limits every 25 steps. Default `true`.
    /// Require a factor of five or more to justify a new factorization.
    pub adaptive_rho: bool,
    /// Positive finite proximal weight on the squared design step. Default `1e-6`.
    pub sigma: f64,
    /// Step fraction strictly between zero and two. Values above one extrapolate. Default `1.6`.
    pub relaxation: f64,
    /// Positive finite absolute part of both residual limits. Default `1e-6`.
    pub absolute_tolerance: f64,
    /// Nonnegative finite relative part of both residual limits. Default `1e-6`.
    pub relative_tolerance: f64,
    /// Try one equality-constrained solve after both residual tests pass. Default `true`.
    /// Tradeoff: `false` saves that solve but checks only the residual tolerances
    /// for convergence and gives no optimality certificate.
    pub polish: bool,
    /// Positive finite tolerance for feasibility and the polished gap. Default `1e-10`.
    /// The gap limit multiplies this value by the larger of one and the absolute
    /// objective without its constant.
    pub tolerance: f64,
    /// Keep splitting steps in the result. Polishing is a separate final check. Default `true`.
    pub retain_history: bool,
    /// Keep the first, the latest and every kth record. At least one. Default `1`.
    pub history_stride: usize,
    /// Maximum recent records to keep, at least one. Default `None` sets no limit.
    pub history_limit: Option<usize>,
    /// Print both residuals and the penalty after every completed step. Default `false`.
    pub print_progress: bool,
}

impl Default for AdmmOptions {
    fn default() -> Self {
        Self {
            max_iterations: 4000,
            rho: 0.1,
            adaptive_rho: true,
            sigma: 1e-6,
            relaxation: 1.6,
            absolute_tolerance: 1e-6,
            relative_tolerance: 1e-6,
            polish: true,
            tolerance: 1e-10,
            retain_history: true,
            history_stride: 1,
            history_limit: None,
            print_progress: false,
        }
    }
}

impl AdmmOptions {
    /// Check all option domains before factorization.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` when a field lies outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        if self.max_iterations == 0 {
            return invalid("max_iterations must be positive");
        }
        if self.history_stride == 0 || self.history_limit == Some(0) {
            return invalid("history_stride and a supplied history_limit must be positive");
        }
        positive_controls(&[
            ("rho", self.rho),
            ("sigma", self.sigma),
            ("absolute_tolerance", self.absolute_tolerance),
            ("tolerance", self.tolerance),
        ])?;
        if !self.relative_tolerance.is_finite() || self.relative_tolerance < 0.0 {
            return invalid("relative_tolerance must be finite and nonnegative");
        }
        if !(0.0 < self.relaxation && self.relaxation < 2.0) {
            return invalid("relaxation must lie strictly between zero and two");
        }
        Ok(())
    }
}

/// ADMM diagnostics of a completed splitting step before polishing.
#[derive(Clone, Debug, serde::Serialize)]
pub struct AdmmIteration {
    /// Penalty used in this step.
    pub rho: f64,
    /// Infinity norm of `A x - z` in caller units.
    pub primal_residual: f64,
    /// Infinity norm of `P x + c + A' y` in caller units.
    pub dual_residual: f64,
    /// Absolute tolerance plus relative tolerance times the largest norm of `A x` and `z`.
    pub primal_limit: f64,
    /// Absolute tolerance plus relative tolerance times the largest norm of `P x`, `c` and `A' y`.
    pub dual_limit: f64,
    /// Number of splitting solves so far.
    pub subproblems: usize,
    /// Wall-clock seconds since the solve began.
    pub elapsed_seconds: f64,
}

/// Interval rows in equality, inequality and bounded-coordinate order.
struct Intervals {
    matrix: Array2<f64>,
    lower: Array1<f64>,
    upper: Array1<f64>,
    bounded: Vec<usize>,
}

impl Intervals {
    fn new(program: &QuadraticProgram) -> Self {
        let c = &program.constraints;
        let bounds = &program.bounds;
        let n = program.linear.len();
        // Including free coordinates would inflate the relative primal limit.
        let bounded: Vec<_> = (0..n)
            .filter(|&j| bounds.lower[j].is_finite() || bounds.upper[j].is_finite())
            .collect();
        let k = c.equality_rhs.len();
        let m = c.inequality_rhs.len();
        let rows = k + m + bounded.len();
        let mut matrix = Array2::zeros((rows, n));
        let mut lower = Array1::from_elem(rows, f64::NEG_INFINITY);
        let mut upper = Array1::zeros(rows);
        for i in 0..k {
            matrix.row_mut(i).assign(&c.equality_matrix.row(i));
            lower[i] = c.equality_rhs[i];
            upper[i] = lower[i];
        }
        for i in 0..m {
            matrix.row_mut(k + i).assign(&c.inequality_matrix.row(i));
            upper[k + i] = c.inequality_rhs[i];
        }
        for (i, &j) in bounded.iter().enumerate() {
            matrix[(k + m + i, j)] = 1.0;
            lower[k + m + i] = bounds.lower[j];
            upper[k + m + i] = bounds.upper[j];
        }
        Self {
            matrix,
            lower,
            upper,
            bounded,
        }
    }

    fn project(&self, rows: &Array1<f64>) -> Array1<f64> {
        Array1::from_shape_fn(rows.len(), |i| rows[i].clamp(self.lower[i], self.upper[i]))
    }

    /// The positive part of each signed bound multiplier belongs to its upper bound.
    fn multipliers(&self, result: &mut ProgramResult, y: &Array1<f64>) {
        let k = result.equality_multipliers.len();
        let m = result.inequality_multipliers.len();
        for i in 0..k {
            result.equality_multipliers[i] = y[i];
        }
        for i in 0..m {
            result.inequality_multipliers[i] = y[k + i];
        }
        for (i, &j) in self.bounded.iter().enumerate() {
            let weight = y[k + m + i];
            result.upper_bound_multipliers[j] = weight.max(0.0);
            result.lower_bound_multipliers[j] = (-weight).max(0.0);
        }
    }
}

/// Polishing uses the same block structure without the two diagonal shifts.
fn kkt(hessian: &Array2<f64>, rows: &Array2<f64>, sigma: f64, inverse_rho: f64) -> Array2<f64> {
    let n = hessian.nrows();
    let size = n + rows.nrows();
    Array2::from_shape_fn((size, size), |(i, j)| match (i < n, j < n) {
        (true, true) => hessian[(i, j)] + if i == j { sigma } else { 0.0 },
        (true, false) => rows[(j - n, i)],
        (false, true) => rows[(i - n, j)],
        (false, false) => {
            if i == j {
                -inverse_rho
            } else {
                0.0
            }
        }
    })
}

fn norm(values: &Array1<f64>) -> f64 {
    max_abs(values.iter().copied())
}

/// Keep the qualified splitting iterate unless the guessed equality problem certifies a minimum.
fn polish(
    program: &QuadraticProgram,
    q: &DMatrix<f64>,
    hessian: &Array2<f64>,
    rows: &Intervals,
    z: &Array1<f64>,
    tolerance: f64,
) -> Option<ProgramResult> {
    let n = program.linear.len();
    let active: Vec<_> = (0..z.len())
        .filter(|&i| z[i] == rows.lower[i] || z[i] == rows.upper[i])
        .collect();
    let matrix = rows.matrix.select(Axis(0), &active);
    let system = kkt(hessian, &matrix, 0.0, 0.0);
    let rhs = concatenate![Axis(0), -&program.linear, z.select(Axis(0), &active)];
    let solution = bunch_kaufman(system.view()).ok()?.solve(rhs.view()).ok()?;
    let mut candidate = empty_result(n, &program.constraints);
    candidate.point = Array1::from_shape_fn(n, |i| solution[i]);
    let mut y = Array1::zeros(z.len());
    for (j, &i) in active.iter().enumerate() {
        y[i] = solution[n + j];
        if (y[i] > 0.0 && z[i] != rows.upper[i]) || (y[i] < 0.0 && z[i] != rows.lower[i]) {
            return None;
        }
    }
    rows.multipliers(&mut candidate, &y);
    let proof = certificate(program, q, &candidate, tolerance);
    if !proof.certified {
        return None;
    }
    let ax = rows.matrix.dot(&candidate.point);
    let primal = norm(&(&ax - rows.project(&ax)));
    let dual = norm(&(hessian.dot(&candidate.point) + &program.linear + rows.matrix.t().dot(&y)));
    if !primal.is_finite() || !dual.is_finite() {
        return None;
    }
    candidate.primal_residual = Some(primal);
    candidate.dual_residual = Some(dual);
    candidate.optimality_certificate = Some(proof);
    Some(candidate)
}

/// Run the splitting iteration with independent certificates in caller units.
pub(super) fn solve(
    program: &QuadraticProgram,
    initial: ArrayView1<'_, f64>,
    options: &AdmmOptions,
    progress: &mut dyn FnMut(&ProgramIteration) -> bool,
) -> Result<ProgramResult> {
    let started = Instant::now();
    options.validate()?;
    let n = program.linear.len();
    let (q, minimum) = checked_quadratic(&program.quadratic, n)?;
    let hessian = Array2::from_shape_fn((n, n), |ij| 2.0 * q[ij]);
    let c = &program.constraints;
    let bounds = &program.bounds;
    let rows = Intervals::new(program);
    let matrix = &rows.matrix;
    let mut result = empty_result(n, c);
    result.minimum_scaled_eigenvalue = minimum;
    result.initial_point =
        Array1::from_shape_fn(n, |j| initial[j].clamp(bounds.lower[j], bounds.upper[j]));
    result.point = result.initial_point.clone();
    result.status = OptimizationStatus::MaxIterations;
    result.message = "Maximum ADMM iterations reached.".into();
    let initial_rows = matrix.dot(&result.initial_point);
    let initial_value = objective_value(&result.point, &program.linear, program.constant, Some(&q));
    let can_descend_forever = program.linear.iter().any(|&v| v != 0.0)
        && (0..n).any(|j| bounds.lower[j].is_infinite() || bounds.upper[j].is_infinite());
    let mut z = rows.project(&initial_rows);
    let mut y = Array1::<f64>::zeros(z.len());
    let mut rho = options.rho;
    let sigma = options.sigma;
    let alpha = options.relaxation;
    let mut factors = None;
    for iteration in 1..=options.max_iterations {
        result.subproblems += 1;
        if factors.is_none() {
            if initial_value.is_none() || !norm(&initial_rows).is_finite() {
                result.status = OptimizationStatus::NumericalError;
                result.message = "Nonfinite initial objective or constraint rows.".into();
                break;
            }
            let system = kkt(&hessian, matrix, sigma, 1.0 / rho);
            factors = bunch_kaufman(system.view()).ok();
        }
        let Some(factor) = &factors else {
            result.status = OptimizationStatus::NumericalError;
            result.message = "The ADMM KKT factorization failed.".into();
            break;
        };
        // Reuse the factors for each coupled quadratic step at this penalty.
        let rhs = concatenate![
            Axis(0),
            sigma * &result.point - &program.linear,
            &z - &y / rho
        ];
        let Ok(solution) = factor.solve(rhs.view()) else {
            result.status = OptimizationStatus::NumericalError;
            result.message = "The ADMM KKT solve failed.".into();
            break;
        };
        let x_tilde = Array1::from_shape_fn(n, |j| solution[j]);
        let z_tilde = matrix.dot(&x_tilde);
        let x_next = (1.0 - alpha) * &result.point + alpha * x_tilde;
        let projection_input = (1.0 - alpha) * &z + alpha * z_tilde + &y / rho;
        let z_next = rows.project(&projection_input);
        let y_next = rho * (&projection_input - &z_next);
        let dx = &x_next - &result.point;
        let dy = &y_next - &y;

        // Both limits refer to the same candidate and the original coefficients.
        let ax = matrix.dot(&x_next);
        let curvature = hessian.dot(&x_next);
        let reaction = matrix.t().dot(&y_next);
        let primal = norm(&(&ax - &z_next));
        let dual = norm(&(&curvature + &program.linear + &reaction));
        let primal_scale = norm(&ax).max(norm(&z_next));
        let dual_scale = norm(&curvature)
            .max(norm(&program.linear))
            .max(norm(&reaction));
        let primal_limit = options.absolute_tolerance + options.relative_tolerance * primal_scale;
        let dual_limit = options.absolute_tolerance + options.relative_tolerance * dual_scale;
        let value = objective_value(&x_next, &program.linear, program.constant, Some(&q));
        if value.is_none()
            || ![primal, dual, primal_limit, dual_limit, norm(&dx), norm(&dy)]
                .into_iter()
                .all(f64::is_finite)
        {
            result.status = OptimizationStatus::NumericalError;
            result.message = "Nonfinite ADMM objective, step, residual or limit.".into();
            break;
        }
        result.point = x_next;
        result.primal_residual = Some(primal);
        result.dual_residual = Some(dual);
        result.n_iterations = iteration;
        y = y_next;
        z = z_next;
        if options.print_progress {
            println!("ADMM {iteration}: primal={primal}, dual={dual}, rho={rho}");
        }
        let entry = ProgramIteration {
            iteration,
            phase: 5,
            point: result.point.clone(),
            objective_value: value,
            active_inequalities: Vec::new(),
            basis: Vec::new(),
            at_upper: None,
            step_size: alpha,
            tableau: None,
            interior_point: None,
            admm: Some(AdmmIteration {
                rho,
                primal_residual: primal,
                dual_residual: dual,
                primal_limit,
                dual_limit,
                elapsed_seconds: started.elapsed().as_secs_f64(),
                subproblems: result.subproblems,
            }),
        };
        if record(
            &mut result,
            entry,
            options.retain_history,
            options.history_stride,
            options.history_limit,
            progress,
        ) {
            result.status = OptimizationStatus::Stopped;
            result.message = "The progress callback requested a stop.".into();
            break;
        }

        // A separating combination must exclude even the clipped starting point.
        let k = c.equality_rhs.len();
        let de = Array1::from_shape_fn(k, |i| dy[i]);
        let di = Array1::from_shape_fn(c.inequality_rhs.len(), |i| dy[k + i].max(0.0));
        let separation = (0..k)
            .map(|i| de[i] * (initial_rows[i] - c.equality_rhs[i]))
            .sum::<f64>()
            + (0..di.len())
                .map(|i| di[i] * (initial_rows[k + i] - c.inequality_rhs[i]))
                .sum::<f64>();
        if separation > 0.0
            && let Some(proof) = primal_infeasibility(program, &di, &de)
        {
            result.infeasibility_certificate = Some(proof);
            result.status = OptimizationStatus::Infeasible;
            result.message =
                "The dual difference proves a contradiction in the primal constraints.".into();
            break;
        }
        if can_descend_forever && let Some(ray) = dual_infeasibility(program, &q, &dx) {
            if verified_origin(program, &result.point, &ray) {
                result.unbounded_ray = Some(ray);
            } else if verified_origin(program, &result.initial_point, &ray) {
                result.point = result.initial_point.clone();
                y.fill(0.0);
                result.primal_residual = Some(norm(&(&initial_rows - rows.project(&initial_rows))));
                let residual = norm(&(hessian.dot(&result.point) + &program.linear));
                result.dual_residual = residual.is_finite().then_some(residual);
                result.unbounded_ray = Some(ray);
            } else {
                result.dual_infeasibility_ray = Some(ray);
                result.status = OptimizationStatus::DualInfeasible;
                result.message =
                    "Verified a descent direction without a verified feasible origin.".into();
                break;
            }
            result.status = OptimizationStatus::Unbounded;
            result.message = "Verified descent ray from a feasible point.".into();
            break;
        }
        if primal <= primal_limit && dual <= dual_limit {
            result.status = OptimizationStatus::Converged;
            result.message = "Both ADMM residual tests passed.".into();
            break;
        }
        if options.adaptive_rho && iteration.is_multiple_of(25) {
            // The unscaled multiplier survives a change of penalty.
            let ratio = (primal / primal_limit).max(1e-12) / (dual / dual_limit).max(1e-12);
            let proposed = (rho * ratio.sqrt()).clamp(1e-6, 1e6);
            if proposed >= 5.0 * rho || proposed <= rho / 5.0 {
                rho = proposed;
                factors = None;
            }
        }
    }

    rows.multipliers(&mut result, &y);
    if result.status == OptimizationStatus::Converged && options.polish {
        result.subproblems += 1;
        if let Some(candidate) = polish(program, &q, &hessian, &rows, &z, options.tolerance) {
            result.point = candidate.point;
            result.inequality_multipliers = candidate.inequality_multipliers;
            result.equality_multipliers = candidate.equality_multipliers;
            result.lower_bound_multipliers = candidate.lower_bound_multipliers;
            result.upper_bound_multipliers = candidate.upper_bound_multipliers;
            result.primal_residual = candidate.primal_residual;
            result.dual_residual = candidate.dual_residual;
            result.optimality_certificate = candidate.optimality_certificate;
            result.status = OptimizationStatus::Optimal;
            result.message = "The polished design passed the feasibility and gap checks.".into();
        } else {
            result
                .message
                .push_str(" Polishing did not certify an optimum.");
        }
    }
    finish(
        program,
        &q,
        &mut result,
        options.tolerance,
        Tightness::Absolute,
    );
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}
