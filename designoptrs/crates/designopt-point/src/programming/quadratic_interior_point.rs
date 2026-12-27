//! Homogeneous primal-dual interior-point method for convex quadratic programs.
//!
//! Write the objective as `xᵀPx / 2 + cᵀx`, with `P = 2 Q` for the symmetric
//! part Q of the supplied matrix. Stack the inequalities, finite bounds and
//! equalities as `Ax + s = b`. Inequalities have nonnegative slacks s and
//! multipliers z. An equality has zero slack and a free multiplier.
//!
//! The homogeneous embedding of Goulart and Chen (2024) introduces two positive
//! scalars, tau and kappa. Its equations are
//!
//! ```text
//! P x + Aᵀ z + c tau = 0
//! A x + s - b tau = 0
//! cᵀ x + bᵀ z + xᵀ P x / tau + kappa = 0.
//! ```
//!
//! Multiplying the last equation by tau and substituting the others gives
//! `sᵀz + tau kappa = 0`. Positive limiting tau recovers a candidate by division.
//! Vanishing tau can reveal separating multipliers or a direction of decreasing
//! cost. The perspective term `xᵀPx / tau` supplies the quadratic gap and
//! vanishes for a linear objective.
//!
//! Mehrotra's affine Newton predictor estimates the fall in mean complementarity.
//! The cubed ratio sets the weight for centering the products around their mean.
//! The corrector also cancels the second-order terms of the predictor. A fraction
//! of the limiting step keeps all products positive. Both directions use one
//! symmetric factorization. Regularization can perturb the directions for flat
//! objectives or dependent rows. Final checks always use the supplied coefficients.
//!
//! ```
//! use designopt_point::programming::{
//!     ProgramBounds, QuadraticInteriorPointOptions, QuadraticProgram, solve_quadratic_program,
//! };
//! use ndarray::array;
//! let bounds = ProgramBounds::new(array![0.0], array![1.0])?;
//! let model = QuadraticProgram::new(array![[1.0]], array![-4.0], bounds)?;
//! let result = solve_quadratic_program(
//!     &model, array![0.0].view(), &QuadraticInteriorPointOptions::default(),
//! )?;
//! assert!(result.success && (result.point[0] - 1.0).abs() < 1e-8);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::Result;
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1};

use super::quadratic_evidence::{
    Tightness, certificate, dual_infeasibility, finish, primal_infeasibility, record,
    verified_origin,
};
use super::{
    ConstraintModel, OptimizationStatus, ProgramIteration, ProgramResult, QuadraticProgram, array,
    checked_quadratic, constraint_model, empty_result, install_multipliers, invalid, max_abs,
    objective_value, vector,
};
use crate::bunch_kaufman;

/// Controls for a homogeneous interior-point solve.
#[derive(Clone, Debug)]
pub struct QuadraticInteriorPointOptions {
    /// Maximum predictor-corrector pairs. Zero returns the clipped start. Default `100`.
    pub max_iterations: usize,
    /// Relative tolerance in (0, 1) for the residuals and final gap. Default `1e-9`.
    pub tolerance: f64,
    /// Fraction of the limiting step, from 0.99 to 0.995 inclusive. Default `0.995`.
    pub step_fraction: f64,
    /// Positive record spacing. The first and newest also stay. Default `1`.
    pub history_stride: usize,
    /// Cap after thinning. Zero disables history. Default `None`.
    pub history_limit: Option<usize>,
    /// Retain the selected records. Default `true`.
    pub retain_history: bool,
    /// Print residuals and embedding scalars after each step. Default `false`.
    pub print_progress: bool,
}

impl Default for QuadraticInteriorPointOptions {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            tolerance: 1e-9,
            step_fraction: 0.995,
            history_stride: 1,
            history_limit: None,
            retain_history: true,
            print_progress: false,
        }
    }
}

impl QuadraticInteriorPointOptions {
    /// Check the option domains.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for an invalid tolerance, step fraction or stride.
    pub fn validate(&self) -> Result<()> {
        if !(self.tolerance > 0.0 && self.tolerance < 1.0) {
            return invalid("tolerance must be in (0, 1)");
        }
        if !(0.99..=0.995).contains(&self.step_fraction) {
            return invalid("step_fraction must be between 0.99 and 0.995");
        }
        if self.history_stride == 0 {
            return invalid("history_stride must be positive");
        }
        Ok(())
    }
}

/// Diagnostics of one completed predictor-corrector pair.
#[derive(Clone, Debug, serde::Serialize)]
pub struct QuadraticInteriorPointIteration {
    /// Largest violation of an affine row or bound in caller units.
    pub primal_residual: f64,
    /// Largest absolute gradient imbalance in caller units.
    pub dual_residual: f64,
    /// Positive solution scale.
    pub tau: f64,
    /// Positive scalar complementary to tau.
    pub kappa: f64,
    /// Mean of the slack-multiplier products and tau times kappa in embedding units.
    pub complementarity: f64,
    /// Centering weight in [0, 1] determined by the affine predictor.
    pub centering: f64,
    /// Fraction of the combined direction taken, in (0, 1].
    pub step_length: f64,
    /// Attempted predictor-corrector pairs through this step.
    pub subproblems: usize,
    /// Wall-clock seconds since the solve began.
    pub elapsed_seconds: f64,
}

/// Both the state and a Newton step have these five components.
struct Variables {
    x: DVector<f64>,
    z: DVector<f64>,
    slack: DVector<f64>,
    tau: f64,
    kappa: f64,
}

impl Variables {
    fn mean_product(&self) -> f64 {
        let m = self.slack.len();
        (self.slack.dot(&self.z.rows(0, m)) + self.tau * self.kappa) / (m + 1) as f64
    }

    fn positive(&self) -> impl Iterator<Item = f64> + '_ {
        self.slack
            .iter()
            .chain(self.z.iter().take(self.slack.len()))
            .copied()
            .chain([self.tau, self.kappa])
    }

    /// Limit a common step by each decreasing positive component.
    fn advance(&self, step: &Self, fraction: f64) -> (Self, f64) {
        let limit = self
            .positive()
            .zip(step.positive())
            .filter(|&(_, d)| d < 0.0)
            .map(|(x, d)| -x / d)
            .fold(f64::INFINITY, f64::min);
        let length = (fraction * limit).min(1.0);
        (
            Self {
                x: &self.x + length * &step.x,
                z: &self.z + length * &step.z,
                slack: &self.slack + length * &step.slack,
                tau: self.tau + length * step.tau,
                kappa: self.kappa + length * step.kappa,
            },
            length,
        )
    }
}

/// The dense affine rows and cost in embedding units.
struct Embedding {
    hessian: DMatrix<f64>,
    linear: DVector<f64>,
    rows: DMatrix<f64>,
    rhs: DVector<f64>,
}

impl Embedding {
    /// Factor the reduced system once and recover the scalar step by elimination.
    fn predict_correct(&self, state: &Variables, fraction: f64) -> Option<(Variables, f64, f64)> {
        let Variables {
            x,
            z,
            slack,
            tau,
            kappa,
        } = state;
        let (tau, kappa) = (*tau, *kappa);
        let (n, m) = (x.len(), slack.len());
        let scaled = x / tau;
        let gradient = &self.hessian * &scaled;
        let dual = &self.hessian * x + self.rows.transpose() * z + tau * &self.linear;
        let mut primal = &self.rows * x - tau * &self.rhs;
        for i in 0..m {
            primal[i] += slack[i];
        }
        let gap = self.linear.dot(x) + self.rhs.dot(z) + gradient.dot(x) + kappa;
        let mu = state.mean_product();

        // Eliminate the slack step. Equality rows have no complementarity equation.
        let dim = n + z.len();
        let mut system = Array2::zeros((dim, dim));
        for j in 0..n {
            for i in 0..n {
                system[(i, j)] = self.hessian[(i, j)];
            }
            for i in 0..z.len() {
                system[(n + i, j)] = self.rows[(i, j)];
                system[(j, n + i)] = self.rows[(i, j)];
            }
        }
        for i in 0..m {
            system[(n + i, n + i)] = -slack[i] / z[i];
        }
        let mut factors = bunch_kaufman(system.view()).ok()?;
        if factors.inertia() != (n, z.len(), 0) {
            // A flat direction or dependent equality can make the Newton matrix singular.
            let shift = f64::EPSILON.sqrt();
            for i in 0..dim {
                system[(i, i)] += if i < n { shift } else { -shift };
            }
            factors = bunch_kaufman(system.view()).ok()?;
        }
        let coupling = Array1::from_iter(
            self.linear
                .iter()
                .map(|&v| -v)
                .chain(self.rhs.iter().copied()),
        );
        let response = vector(&factors.solve(coupling.view()).ok()?);
        let gap_gradient = DVector::from_iterator(
            dim,
            (0..n)
                .map(|j| self.linear[j] + 2.0 * gradient[j])
                .chain(self.rhs.iter().copied()),
        );
        let denominator = gap_gradient.dot(&response) - scaled.dot(&gradient) - kappa / tau;
        if !denominator.is_finite() || denominator >= 0.0 {
            return None;
        }

        // The affine predictor omits the second-order terms. The corrector restores them.
        let direction = |sigma: f64, predictor: Option<&Variables>| -> Option<Variables> {
            let mut product = DVector::from_fn(m, |i, _| sigma * mu - slack[i] * z[i]);
            let mut scalar_product = sigma * mu - tau * kappa;
            let mut gap_rhs = (sigma - 1.0) * gap;
            if let Some(p) = predictor {
                for i in 0..m {
                    product[i] -= p.slack[i] * p.z[i];
                }
                scalar_product -= p.tau * p.kappa;
                let change = &p.x - p.tau * &scaled;
                gap_rhs -= change.dot(&(&self.hessian * &change)) / tau;
            }
            let mut right =
                Array1::from_iter(dual.iter().chain(primal.iter()).map(|v| (sigma - 1.0) * v));
            for i in 0..m {
                right[n + i] -= product[i] / z[i];
            }
            let base = vector(&factors.solve(right.view()).ok()?);
            let dtau = (gap_rhs - scalar_product / tau - gap_gradient.dot(&base)) / denominator;
            let step = base + dtau * &response;
            Some(Variables {
                x: step.rows(0, n).into_owned(),
                z: step.rows(n, z.len()).into_owned(),
                slack: DVector::from_fn(m, |i, _| (product[i] - slack[i] * step[n + i]) / z[i]),
                tau: dtau,
                kappa: (scalar_product - kappa * dtau) / tau,
            })
        };
        let affine = direction(0.0, None)?;
        let (predicted, _) = state.advance(&affine, 1.0);
        let sigma = (predicted.mean_product() / mu).clamp(0.0, 1.0).powi(3);
        let combined = direction(sigma, Some(&affine))?;
        let (updated, length) = state.advance(&combined, fraction);
        if length <= 0.0
            || !updated.positive().all(|v| v.is_finite() && v > 0.0)
            || !updated.mean_product().is_finite()
        {
            return None;
        }
        Some((updated, sigma, length))
    }
}

/// Recover the caller point, multipliers and unscaled residuals together.
fn recover(
    program: &QuadraticProgram,
    q: &DMatrix<f64>,
    model: &ConstraintModel,
    cost_scale: f64,
    state: &Variables,
    result: &mut ProgramResult,
) -> Option<(f64, f64, f64)> {
    let m = model.a.nrows();
    let point = array(&(&state.x / state.tau));
    let multipliers = DVector::from_iterator(
        state.z.len(),
        state
            .z
            .iter()
            .zip(model.inequality_scale.iter().chain(&model.equality_scale))
            .map(|(z, scale)| z / state.tau * cost_scale / scale),
    );
    if point
        .iter()
        .chain(multipliers.iter())
        .any(|x| !x.is_finite())
    {
        return None;
    }
    let cost = objective_value(&point, &program.linear, program.constant, Some(q))?;
    let c = &program.constraints;
    let mut primal = 0.0_f64;
    let mut balance = 2.0 * (q * vector(&point)) + vector(&program.linear);
    let mut size = balance.abs();
    for (matrix, rhs, weights, equality) in [
        (
            &c.inequality_matrix,
            &c.inequality_rhs,
            multipliers.rows(0, c.inequality_rhs.len()),
            false,
        ),
        (
            &c.equality_matrix,
            &c.equality_rhs,
            multipliers.rows(m, c.equality_rhs.len()),
            true,
        ),
    ] {
        for (i, &b) in rhs.iter().enumerate() {
            let row = matrix.row(i);
            let residual = row.dot(&point) - b;
            if !residual.is_finite() {
                return None;
            }
            primal = primal.max(if equality { residual.abs() } else { residual });
            for (j, &a) in row.iter().enumerate() {
                let term = weights[i] * a;
                balance[j] += term;
                size[j] += term.abs();
            }
        }
    }
    for (i, location) in model.locations.iter().enumerate() {
        use super::BoundLocation::*;
        let (j, sign, bound) = match *location {
            Inequality(_) => continue,
            Upper(j) => (j, 1.0, program.bounds.upper[j]),
            Lower(j) => (j, -1.0, program.bounds.lower[j]),
        };
        let violation = sign * (point[j] - bound);
        if !violation.is_finite() {
            return None;
        }
        primal = primal.max(violation);
        balance[j] += sign * multipliers[i];
        size[j] += multipliers[i];
    }
    let dual = max_abs(balance.iter().copied());
    let scale = cost_scale.max(max_abs(size.iter().copied()));
    if !dual.is_finite() || !scale.is_finite() {
        return None;
    }
    result.point = point;
    result.objective_value = Some(cost);
    result.primal_residual = Some(primal);
    result.dual_residual = Some(dual);
    install_multipliers(
        result,
        model,
        &multipliers.rows(0, m).into_owned(),
        &multipliers.rows(m, c.equality_rhs.len()).into_owned(),
    );
    Some((primal, dual, scale))
}

/// Solve the homogeneous equations and independently verify each proposed certificate.
pub(super) fn solve(
    program: &QuadraticProgram,
    initial: ArrayView1<'_, f64>,
    options: &QuadraticInteriorPointOptions,
    progress: &mut dyn FnMut(&ProgramIteration) -> bool,
) -> Result<ProgramResult> {
    let started = Instant::now();
    options.validate()?;
    let n = initial.len();
    let (q, minimum) = checked_quadratic(&program.quadratic, n)?;
    let c = &program.constraints;
    let model = constraint_model(c, &program.bounds);
    let m = model.a.nrows();
    let k = model.e.nrows();
    let mut cost_scale = max_abs(q.iter().chain(program.linear.iter()).copied());
    if cost_scale == 0.0 {
        cost_scale = 1.0;
    }
    let embedding = Embedding {
        hessian: (&q / cost_scale) * 2.0,
        linear: vector(&program.linear) / cost_scale,
        rows: DMatrix::from_fn(m + k, n, |i, j| {
            if i < m {
                model.a[(i, j)]
            } else {
                model.e[(i - m, j)]
            }
        }),
        rhs: DVector::from_iterator(m + k, model.b.iter().chain(model.d.iter()).copied()),
    };
    let mut result = empty_result(n, c);
    result.minimum_scaled_eigenvalue = minimum;
    result.initial_point = Array1::from_iter(
        (0..n).map(|j| initial[j].clamp(program.bounds.lower[j], program.bounds.upper[j])),
    );
    result.point = result.initial_point.clone();
    result.status = OptimizationStatus::MaxIterations;
    result.message = "Maximum iterations reached.".into();
    let x = vector(&result.point);
    let mut state = Variables {
        slack: (&model.b - &model.a * &x).map(|s| s.max(1.0)),
        x,
        z: DVector::from_fn(m + k, |i, _| if i < m { 1.0 } else { 0.0 }),
        tau: 1.0,
        kappa: 1.0,
    };
    for iteration in 1..=options.max_iterations {
        result.subproblems += 1;
        let Some((updated, centering, length)) =
            embedding.predict_correct(&state, options.step_fraction)
        else {
            result.status = OptimizationStatus::NumericalError;
            result.message = "The homogeneous Newton step failed or lost positivity.".into();
            break;
        };
        state = updated;
        let Some((primal, dual, scale)) =
            recover(program, &q, &model, cost_scale, &state, &mut result)
        else {
            result.status = OptimizationStatus::NumericalError;
            result.message =
                "The recovered point, multipliers or residuals are outside the finite range."
                    .into();
            break;
        };
        result.n_iterations = iteration;
        if options.print_progress {
            println!(
                "interior-point iteration {iteration}: primal={primal:.6e}, dual={dual:.6e}, tau={:.6e}, kappa={:.6e}",
                state.tau, state.kappa
            );
        }
        let entry = ProgramIteration {
            iteration,
            phase: 4,
            point: result.point.clone(),
            objective_value: result.objective_value,
            active_inequalities: Vec::new(),
            basis: Vec::new(),
            at_upper: None,
            step_size: length,
            tableau: None,
            admm: None,
            interior_point: Some(QuadraticInteriorPointIteration {
                primal_residual: primal,
                dual_residual: dual,
                tau: state.tau,
                kappa: state.kappa,
                complementarity: state.mean_product(),
                centering,
                step_length: length,
                subproblems: result.subproblems,
                elapsed_seconds: started.elapsed().as_secs_f64(),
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
        let optimal_candidate = state.kappa <= state.tau && dual <= options.tolerance * scale;
        let ray_candidate = state.tau <= options.tolerance * state.kappa;
        // A verified contradiction rules out even a point inside the primal tolerance.
        if optimal_candidate || ray_candidate {
            let positive = Array1::from_iter(
                (0..c.inequality_rhs.len()).map(|i| state.z[i] / model.inequality_scale[i]),
            );
            let signed =
                Array1::from_iter((0..k).map(|i| state.z[m + i] / model.equality_scale[i]));
            if let Some(proof) = primal_infeasibility(program, &positive, &signed) {
                result.status = OptimizationStatus::Infeasible;
                result.infeasibility_certificate = Some(proof);
                result.message =
                    "A verified combination of the constraints contradicts the bounds.".into();
                break;
            }
        }
        if optimal_candidate {
            let proof = certificate(program, &q, &result, options.tolerance);
            if proof.certified {
                result.optimality_certificate = Some(proof);
                result.status = OptimizationStatus::Optimal;
                result.message = "Primal feasibility and the quadratic duality gap passed.".into();
                break;
            }
        }
        if ray_candidate && let Some(ray) = dual_infeasibility(program, &q, &array(&state.x)) {
            if !verified_origin(program, &result.point, &ray) {
                if !verified_origin(program, &result.initial_point, &ray) {
                    result.status = OptimizationStatus::DualInfeasible;
                    result.dual_infeasibility_ray = Some(ray);
                    result.message =
                        "A ray proves dual infeasibility. No feasible origin was verified.".into();
                    break;
                }
                // Restore diagnostics at the verified origin, with zero row multipliers.
                state.x = vector(&result.initial_point);
                state.z.fill(0.0);
                state.tau = 1.0;
                if recover(program, &q, &model, cost_scale, &state, &mut result).is_none() {
                    result.point = result.initial_point.clone();
                    result.primal_residual = None;
                    result.dual_residual = None;
                    result.inequality_multipliers.fill(0.0);
                    result.lower_bound_multipliers.fill(0.0);
                    result.upper_bound_multipliers.fill(0.0);
                    result.equality_multipliers.fill(0.0);
                }
            }
            result.status = OptimizationStatus::Unbounded;
            result.unbounded_ray = Some(ray);
            result.message =
                "A verified ray from the returned feasible point decreases cost without bound."
                    .into();
            break;
        }
    }
    finish(
        program,
        &q,
        &mut result,
        options.tolerance,
        Tightness::Relative,
    );
    result.elapsed_seconds = started.elapsed().as_secs_f64();
    Ok(result)
}
