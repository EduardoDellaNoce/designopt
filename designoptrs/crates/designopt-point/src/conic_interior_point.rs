//! Homogeneous primal-dual interior-point method for conic programs.
//!
//! Minimize `cᵀ x` under `A x = b` and `G x + s = h`. The slack s belongs to a
//! product of self-dual cones. Thus its multiplier z belongs to the same cone.
//! The equality multiplier y is free. Bounds can use nonnegative slack entries.
//! The homogeneous self-dual embedding adds two positive scalars tau and kappa.
//!
//! ```text
//! Aᵀ y + Gᵀ z + c tau = 0
//! A x - b tau = 0
//! G x + s - h tau = 0
//! cᵀ x + bᵀ y + hᵀ z + kappa = 0
//! ```
//!
//! Substitution gives `sᵀ z + tau kappa = 0` at a solution. Positive limiting
//! tau permits division by tau to recover a primal-dual solution. Vanishing tau
//! can expose separating multipliers or a direction of decreasing cost.
//!
//! Nesterov-Todd scaling maps each slack and multiplier pair to a common point.
//! The scaled complementarity equation fixes the sum of their Newton steps.
//! Eliminating the slack step leaves a symmetric system for the design and
//! multipliers at fixed tau. A second right-hand side gives their response to
//! a change of tau. The last equation then determines that change. Mehrotra's
//! affine predictor estimates the remaining mean complementarity. The cube of
//! its predicted ratio sets the centering weight. The corrector also cancels
//! the predictor's second-order product. A common step keeps every block interior.
//!
//! Strict feasibility of both programs suffices for an attained zero gap.
//! Weak infeasibility means the constraints have no solution but admit arbitrarily
//! small violations. It need not supply a separating multiplier. A positive
//! duality gap or loss of interiority can also prevent certification. The dense
//! solver screens candidates in double precision. It recovers primal and dual
//! witnesses on the original equalities by rational elimination. It can try a
//! least-squares correction on tight cone faces before repeating this check.
//! Only witnesses that pass every equation and cone give objective bounds.
//! The numerical screening requires finite products and sums. A nearly singular
//! system can leave a claim unverified.
//!
//! ```
//! use designopt_point::conic_program::{ConicProgram, SecondOrderCone};
//! use designopt_point::conic_interior_point::solve_conic_program;
//! use ndarray::{Array1, Array2, array};
//!
//! let program = ConicProgram::new(
//!     array![1.], Array2::zeros((0, 1)), Array1::zeros(0),
//!     array![[-1.], [0.], [0.]], array![0., 3., 4.],
//!     vec![SecondOrderCone::new(3)?.into()],
//! )?;
//! let result = solve_conic_program(&program, &Default::default())?;
//! assert!(result.success && (result.point[0] - 5.0).abs() < 1e-8);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2};

use crate::conic_program::{Cone, ConicProgram};
use crate::results::retain_record;
use crate::{EvaluationCounts, OptimizationStatus, bunch_kaufman};

mod certificate;
mod embedding;
mod evidence;
mod scaling;

use embedding::Variables;
use evidence::Candidate;

type Matrix = DMatrix<f64>;
type Vector = DVector<f64>;

/// Controls for a homogeneous conic predictor-corrector solve.
#[derive(Clone, Debug)]
pub struct ConicInteriorPointOptions {
    /// Maximum predictor-corrector pairs, including zero. Default `100`.
    pub max_iterations: usize,
    /// Relative tolerance in (0, 1) for screening and the certified gap. Default `1e-9`.
    /// Each equality and nonnegative entry uses its largest absolute coefficient
    /// including the right side. Coupled cones use one such scale per block.
    /// Each dual balance uses the smaller of the sum of absolute terms and
    /// the largest absolute cost. The gap and complementarity use the larger
    /// of that largest cost and the absolute objective. Zero row or cost scales
    /// become one. The final witnesses use no feasibility tolerance.
    pub tolerance: f64,
    /// Fraction in (0, 1) of the distance to the cone boundary. Default `0.99`.
    /// The solver caps the resulting step at a full step.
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

impl Default for ConicInteriorPointOptions {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            tolerance: 1e-9,
            step_fraction: 0.99,
            history_stride: 1,
            history_limit: None,
            retain_history: true,
            print_progress: false,
        }
    }
}

impl ConicInteriorPointOptions {
    /// Check the option domains.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for an invalid tolerance, step fraction or stride.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("tolerance", self.tolerance),
            ("step_fraction", self.step_fraction),
        ] {
            if !(0.0 < value && value < 1.0) {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be finite and in (0, 1)."
                )));
            }
        }
        if self.history_stride == 0 {
            return Err(DesignOptError::InvalidInput(
                "history_stride must be positive.".into(),
            ));
        }
        Ok(())
    }
}

/// One completed predictor-corrector pair.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ConicInteriorPointIteration {
    /// One-based completed step number.
    pub iteration: usize,
    /// Design recovered by division by tau, or the corrected witness.
    pub point: Array1<f64>,
    /// Recovered cost or certified upper bound.
    pub objective_value: f64,
    /// Largest equality error or cone violation in caller units.
    pub primal_residual: f64,
    /// Largest absolute gradient imbalance in caller units.
    pub dual_residual: f64,
    /// Positive solution scale.
    pub tau: f64,
    /// Positive scalar complementary to tau.
    pub kappa: f64,
    /// Mean slack-multiplier product including tau times kappa in embedding units.
    pub complementarity: f64,
    /// Weight in `[0, 1]` determined by the affine predictor.
    pub centering: f64,
    /// Fraction of the combined direction taken, in (0, 1].
    pub step_length: f64,
    /// Cumulative work through this step.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since the solve began.
    pub elapsed_seconds: f64,
}

/// A separating multiplier pair on the supplied coefficients.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ConicInfeasibilityCertificate {
    /// Free equality multipliers y.
    pub equality_multipliers: Array1<f64>,
    /// Multipliers z in the cone. Together they satisfy `Aᵀ y + Gᵀ z = 0`.
    pub cone_multipliers: Array1<f64>,
    /// Positive value of `-(bᵀ y + hᵀ z)`. A feasible point would require a
    /// nonnegative inner product of the slack with z.
    pub contradiction: f64,
}

/// Solution candidate and evidence from [`solve_conic_program`].
///
/// Residuals use the rounded arrays and original coefficients. A numerical
/// failure gives `NumericalError` without a certificate.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ConicProgrammingResult {
    /// Zero design at initialization.
    pub initial_point: Array1<f64>,
    /// Cost of the initial design.
    pub initial_objective_value: f64,
    /// Rounded primal witness when feasible. Otherwise the last candidate.
    pub point: Array1<f64>,
    /// Primal witness cost rounded upward for `Optimal`. Otherwise the reported point's cost.
    pub objective_value: f64,
    /// Termination reason.
    pub status: OptimizationStatus,
    /// True only for `Optimal`, with verified primal and dual witnesses and a closed gap.
    pub success: bool,
    /// The point represents a verified witness on the original equalities and in the cones.
    /// The check can reject a boundary point with uncertain eigenvalue signs.
    pub feasible: bool,
    /// Explanation of the stopping evidence.
    pub message: String,
    /// Completed pairs before history thinning.
    pub n_iterations: usize,
    /// One subproblem per attempted pair. Coefficient operations cost no callback rows.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds for the complete run, including callbacks.
    pub elapsed_seconds: f64,
    /// Retained records in chronological order.
    pub history: Vec<ConicInteriorPointIteration>,
    /// Slack `h - G x` in cone order.
    pub slack_values: Array1<f64>,
    /// Rounded dual witness z for `Optimal`. Otherwise the cone multiplier estimates.
    pub cone_multipliers: Array1<f64>,
    /// Rounded dual witness y for `Optimal`. Otherwise the free multiplier estimates.
    pub equality_multipliers: Array1<f64>,
    /// Largest equality error or cone violation in caller units. A matrix violation
    /// is the magnitude of the most negative eigenvalue. Positive infinity means
    /// the initial residual was outside the supported range.
    pub primal_residual: f64,
    /// Largest absolute entry of `c + Aᵀ y + Gᵀ z`.
    pub dual_residual: f64,
    /// Dual witness cost `-(bᵀ y + hᵀ z)` rounded downward for `Optimal`.
    pub dual_lower_bound: Option<f64>,
    /// Difference between the objective bounds rounded upward for `Optimal`.
    pub duality_gap: Option<f64>,
    /// Verified separating multipliers for `Infeasible`.
    pub infeasibility_certificate: Option<ConicInfeasibilityCertificate>,
    /// Verified improving direction from the returned feasible point for `Unbounded`.
    pub unbounded_ray: Option<Array1<f64>>,
    /// Verified improving direction without a verified feasible origin for `DualInfeasible`.
    pub dual_infeasibility_ray: Option<Array1<f64>>,
}

fn array(values: &Vector) -> Array1<f64> {
    Array1::from_iter(values.iter().copied())
}

fn vector(values: &Array1<f64>) -> Vector {
    Vector::from_iterator(values.len(), values.iter().copied())
}

fn matrix(values: &Array2<f64>) -> Matrix {
    Matrix::from_fn(values.nrows(), values.ncols(), |i, j| values[(i, j)])
}

/// Dense coefficients for the embedding and the independent evidence checks.
#[derive(Clone)]
struct Model<'a> {
    c: Vector,
    a: Matrix,
    b: Vector,
    g: Matrix,
    h: Vector,
    cones: &'a [Cone],
}

/// The scale of each equality, each slack entry and the cost.
struct Scales {
    equality: Vector,
    cone: Vector,
    cost: f64,
}

impl<'a> Model<'a> {
    fn new(program: &'a ConicProgram) -> Self {
        Self {
            c: vector(program.c()),
            a: matrix(program.a()),
            b: vector(program.b()),
            g: matrix(program.g()),
            h: vector(program.h()),
            cones: program.cones(),
        }
    }

    fn normalized(&self) -> (Self, Scales) {
        let row_scales = |rows: &Matrix, rhs: &Vector| {
            Vector::from_fn(rhs.len(), |i, _| rows.row(i).amax().max(rhs[i].abs()))
        };
        let mut equality = row_scales(&self.a, &self.b);
        let mut cone = row_scales(&self.g, &self.h);
        // Independent row scaling would change a coupled cone.
        for (kind, start, size) in scaling::blocks(self.cones) {
            if !matches!(kind, Cone::Nonnegative(_)) {
                let scale = cone.rows(start, size).amax();
                cone.rows_mut(start, size).fill(scale);
            }
        }
        for entry in equality.iter_mut().chain(cone.iter_mut()) {
            if *entry == 0.0 {
                *entry = 1.0;
            }
        }
        let cost = if self.c.amax() == 0.0 {
            1.0
        } else {
            self.c.amax()
        };
        let mut normalized = self.clone();
        normalized.c /= cost;
        for (mut row, scale) in normalized.a.row_iter_mut().zip(equality.iter()) {
            row /= *scale;
        }
        for (mut row, scale) in normalized.g.row_iter_mut().zip(cone.iter()) {
            row /= *scale;
        }
        normalized.b.component_div_assign(&equality);
        normalized.h.component_div_assign(&cone);
        (
            normalized,
            Scales {
                equality,
                cone,
                cost,
            },
        )
    }
}

/// Minimize a linear cost over equalities and a product of symmetric cones.
///
/// The solver starts at zero with identity slacks and cone multipliers.
/// Strict primal and dual feasibility suffice for strong duality. Weak
/// infeasibility or a nonzero gap can leave the run without a certificate.
///
/// # Errors
///
/// Returns [`DesignOptError::InvalidInput`] for invalid options.
pub fn solve_conic_program(
    program: &ConicProgram,
    options: &ConicInteriorPointOptions,
) -> Result<ConicProgrammingResult> {
    solve_conic_program_with_progress(program, options, &mut |_| false)
}

/// Solve a conic program with a callback after every completed pair.
///
/// Returning true requests `Stopped` before termination checks, even with no retained history.
/// The inputs and result follow [`solve_conic_program`].
///
/// # Errors
///
/// Returns [`DesignOptError::InvalidInput`] for invalid options.
pub fn solve_conic_program_with_progress(
    program: &ConicProgram,
    options: &ConicInteriorPointOptions,
    progress: &mut dyn FnMut(&ConicInteriorPointIteration) -> bool,
) -> Result<ConicProgrammingResult> {
    let started = Instant::now();
    options.validate()?;
    let model = Model::new(program);
    let (normalized, scales) = model.normalized();
    let mut state = Variables::initial(&model);
    let degree = 1.0 + state.slack.norm_squared();
    let initial = Candidate::initial(&model, &scales, options.tolerance);
    let mut candidate = initial.clone();
    let mut history = VecDeque::new();
    let mut counts = EvaluationCounts::default();
    let mut n_iterations = 0;
    let mut status = OptimizationStatus::MaxIterations;
    let mut message = "Maximum iterations reached.";
    let mut separation = None;
    let mut unbounded_ray = None;
    let mut dual_infeasibility_ray = None;
    for iteration in 1..=options.max_iterations {
        counts.subproblems += 1;
        let Some((updated, centering, step_length)) =
            embedding::predict_correct(&normalized, &state, degree, options.step_fraction)
        else {
            status = OptimizationStatus::NumericalError;
            message = "The homogeneous conic step failed or lost strict interiority.";
            break;
        };
        state = updated;
        let Some(recovered) =
            Candidate::recover(&model, &normalized, &scales, &state, options.tolerance)
        else {
            status = OptimizationStatus::NumericalError;
            message = "The recovered conic candidate is not finite.";
            break;
        };
        candidate = recovered;
        n_iterations = iteration;
        if options.print_progress {
            println!(
                "conic iteration {iteration}: primal={:.6e}, dual={:.6e}, tau={:.6e}, kappa={:.6e}",
                candidate.primal, candidate.dual, state.tau, state.kappa
            );
        }
        let record = ConicInteriorPointIteration {
            iteration,
            point: array(&candidate.point),
            objective_value: candidate.objective,
            primal_residual: candidate.primal,
            dual_residual: candidate.dual,
            tau: state.tau,
            kappa: state.kappa,
            complementarity: state.mean_product(degree),
            centering,
            step_length,
            counts,
            elapsed_seconds: started.elapsed().as_secs_f64(),
        };
        if options.retain_history {
            retain_record(
                &mut history,
                record.clone(),
                options.history_stride,
                options.history_limit,
                |entry| entry.iteration,
            );
        }
        if progress(&record) {
            status = OptimizationStatus::Stopped;
            message = "The stop callback requested a stop.";
            break;
        }

        // Neither the embedding scale nor a small residual suffices for a claim.
        let ray_candidate = state.tau <= options.tolerance * state.kappa;
        if ray_candidate || candidate.gap.is_some() {
            separation = certificate::separation(&model, &candidate.y, &candidate.z);
            if separation.is_some() {
                status = OptimizationStatus::Infeasible;
                message = "Verified separating multipliers contradict primal feasibility.";
                break;
            }
        }
        if candidate.gap.is_some() {
            status = OptimizationStatus::Optimal;
            message = "Verified primal and dual witnesses close the objective gap.";
            break;
        }
        if ray_candidate && let Some(ray) = certificate::descent_ray(&model, &state.x) {
            if certificate::origin(&model, &initial.point) {
                candidate = initial.clone();
            }
            if certificate::origin(&model, &candidate.point) {
                status = OptimizationStatus::Unbounded;
                message =
                    "A verified ray from the returned feasible point decreases cost without bound.";
                unbounded_ray = Some(ray);
            } else {
                status = OptimizationStatus::DualInfeasible;
                message = "A ray proves dual infeasibility. No feasible origin was verified.";
                dual_infeasibility_ray = Some(ray);
            }
            break;
        }
    }
    let success = status == OptimizationStatus::Optimal;
    let feasible = success
        || status == OptimizationStatus::Unbounded
        || (separation.is_none()
            && candidate.feasible
            && certificate::origin(&model, &candidate.point));
    Ok(ConicProgrammingResult {
        initial_point: array(&initial.point),
        initial_objective_value: 0.0,
        point: array(&candidate.point),
        objective_value: candidate.objective,
        status,
        success,
        feasible,
        message: message.into(),
        n_iterations,
        counts,
        elapsed_seconds: started.elapsed().as_secs_f64(),
        history: history.into(),
        slack_values: array(&candidate.slack),
        cone_multipliers: array(&candidate.z),
        equality_multipliers: array(&candidate.y),
        primal_residual: candidate.primal,
        dual_residual: candidate.dual,
        dual_lower_bound: if success { candidate.lower } else { None },
        duality_gap: if success { candidate.gap } else { None },
        infeasibility_certificate: separation,
        unbounded_ray,
        dual_infeasibility_ray,
    })
}
