//! Broyden's rank-one methods for square nonlinear systems.
//!
//! For a smooth residual `F`, Newton's step solves `J d = -F`. Broyden (1965)
//! saves Jacobian evaluations by using the residual change `y` over the last
//! accepted step `s`. The good update makes the smallest change in Frobenius
//! norm to the Jacobian model `B` that gives `B s = y`. The bad update makes
//! the smallest change to the inverse model `H` that gives `H y = s`.
//! Either can lose accuracy near a singular Jacobian. A singular direct solve
//! falls back to least squares. The inverse starts from the Moore-Penrose pseudoinverse.
//!
//! The derivative-free line search of Li and Fukushima (2000) accepts a step
//! when `||F(x + s)|| <= (1 + eta) ||F(x)|| - sigma ||s||²` in Euclidean norms.
//! The positive allowances `eta` decrease geometrically, so their sum is finite.
//! This permits temporary increases when the model gives a poor direction.
//! A failed search continues at smaller steps. Two consecutive failures trigger
//! a finite-difference restart. A tiny accepted step also triggers a fresh model.
//! Failure or another tiny step after a restart ends the search.
//!
//! The solver removes outward components at active bounds and limits the step
//! to the first bound. Projection and singular models can prevent progress.
//! Only the residual infinity norm tests for a root. See [`EquationResult`]
//! for the separate check at a stationary non-root.
//!
//! # Example
//!
//! ```
//! use designopt_point::{EquationProblem, broyden::broyden};
//! use ndarray::{ArrayView1, array};
//!
//! let mut residual = |x: ArrayView1<'_, f64>| Ok(array![x[0].powi(2) - 4.0]);
//! let mut system = EquationProblem::new(
//!     &mut residual, array![1.0], None, None, Default::default(),
//! )?;
//! let result = broyden(&mut system, &Default::default(), None)?;
//! assert!(result.success && (result.point[0] - 2.0).abs() < 1e-8);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2};

use crate::differentiation::{bounded_step_point, maximum_step, project_direction, stable_norm};
use crate::equations::{EquationEvaluator, residual_norm};
use crate::results::retain_record;
use crate::{
    EquationOptions, EquationProblem, EquationResult, EvaluationCounts, OptimizationStatus,
};

/// Choose the matrix that receives the least-change correction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BroydenUpdate {
    /// Update the Jacobian and solve for each direction.
    #[default]
    Good,
    /// Update the inverse and multiply by the negative residual.
    Bad,
}

impl BroydenUpdate {
    /// Both update choices.
    pub const ALL: [Self; 2] = [Self::Good, Self::Bad];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Good => "good",
            Self::Bad => "bad",
        }
    }

    /// Parse a shared option name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|c| designopt_core::choice_names::choice_name_matches(name, c.as_str()))
    }
}
designopt_core::assert_choice_names!(BroydenUpdate);

/// Secant and line search controls for [`broyden`].
#[derive(Clone, Debug)]
pub struct BroydenOptions {
    /// Tolerances, evaluation budgets and history controls. Defaults to [`EquationOptions`].
    pub common: EquationOptions,
    /// Default [`BroydenUpdate::Good`]. Tradeoff: inverse updates avoid repeated
    /// solves but can amplify roundoff.
    pub update: BroydenUpdate,
    /// Positive finite first allowance eta. Each search halves it. Default 0.1.
    pub initial_allowance: f64,
    /// Positive finite penalty sigma on the squared step length. Default 1e-4.
    pub sufficient_decrease: f64,
    /// Maximum number of halvings per search. Default 64. Zero tests only the starting step.
    pub max_backtracks: usize,
    /// Skip a denominator at or below this fraction of the larger squared endpoint norm.
    /// The endpoints are designs for the good update and residuals for the bad update.
    /// The fraction is in `[0, 1)`. Default 1e-14.
    pub update_tolerance: f64,
}

impl Default for BroydenOptions {
    fn default() -> Self {
        Self {
            common: EquationOptions::default(),
            update: BroydenUpdate::Good,
            initial_allowance: 0.1,
            sufficient_decrease: 1e-4,
            max_backtracks: 64,
            update_tolerance: 1e-14,
        }
    }
}

impl BroydenOptions {
    /// Check all settings before evaluating the residual.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        for (name, value) in [
            ("initial_allowance", self.initial_allowance),
            ("sufficient_decrease", self.sufficient_decrease),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be finite and positive"
                )));
            }
        }
        if !(0.0..1.0).contains(&self.update_tolerance) {
            return Err(DesignOptError::InvalidInput(
                "update_tolerance must lie in [0, 1)".into(),
            ));
        }
        Ok(())
    }
}

/// One completed line search and its secant update.
#[derive(Clone, Debug, serde::Serialize)]
pub struct BroydenIteration {
    /// One-based search number, including failed searches.
    pub iteration: usize,
    /// Design before the search.
    pub starting_point: Array1<f64>,
    /// Retained design after the search.
    pub point: Array1<f64>,
    /// Largest absolute residual at the retained design.
    pub objective_value: f64,
    /// Residuals at the retained design.
    pub residuals: Array1<f64>,
    /// Which matrix received the correction.
    pub update: BroydenUpdate,
    /// Jacobian or inverse used for the search. Absent when derivatives are omitted.
    pub model: Option<Array2<f64>>,
    /// Direction after removing outward components.
    pub search_direction: Array1<f64>,
    /// Accepted multiplier, or zero after failure.
    pub step_size: f64,
    /// Trial residual evaluations during this search.
    pub trials: usize,
    /// Relative allowance eta used in this search.
    pub allowance: f64,
    /// The accepted step supplied a rank-one update.
    pub updated: bool,
    /// This search used a fresh model after repeated failure or a small accepted step.
    pub restarted: bool,
    /// Cumulative work through this search.
    pub counts: EvaluationCounts,
    /// Seconds since the solver started.
    pub elapsed_seconds: f64,
}

/// Return true to stop after any completed search, including one that failed.
pub type BroydenProgressCallback<'a> = dyn FnMut(&BroydenIteration) -> bool + 'a;

/// Solve the direct model. A singular matrix calls for the minimum-norm least-squares step.
fn direct_step(model: &Array2<f64>, residuals: &Array1<f64>) -> Option<Array1<f64>> {
    let n = residuals.len();
    let matrix = || DMatrix::from_fn(n, n, |i, j| model[[i, j]]);
    let rhs = DVector::from_iterator(n, residuals.iter().map(|r| -r));
    let solution = matrix().lu().solve(&rhs).or_else(|| {
        let factor = matrix().try_svd(true, true, f64::EPSILON, 100 * n)?;
        let threshold = n as f64 * f64::EPSILON * factor.singular_values.max();
        factor.solve(&rhs, threshold).ok()
    })?;
    Some(Array1::from_iter(solution.iter().copied()))
}

/// Form the initial inverse with the relative singular value cutoff of NumPy's pinv.
fn inverse_model(jacobian: &Array2<f64>) -> Option<Array2<f64>> {
    let n = jacobian.nrows();
    let matrix = DMatrix::from_fn(n, n, |i, j| jacobian[[i, j]]);
    let factor = matrix.try_svd(true, true, f64::EPSILON, 100 * n)?;
    let threshold = 1e-15 * factor.singular_values.max();
    let inverse = factor.pseudo_inverse(threshold).ok()?;
    Some(Array2::from_shape_fn((n, n), |(i, j)| inverse[(i, j)]))
}

/// Normalize the secant before the outer product to avoid squaring extreme lengths.
fn secant_update(
    model: &Array2<f64>,
    point: &Array1<f64>,
    trial: &Array1<f64>,
    residuals: &Array1<f64>,
    values: &Array1<f64>,
    options: &BroydenOptions,
) -> Option<Array2<f64>> {
    let step = trial - point;
    let change = values - residuals;
    let (argument, target, scale) = match options.update {
        BroydenUpdate::Good => (step, change, stable_norm(point).max(stable_norm(trial))),
        BroydenUpdate::Bad => (
            change,
            step,
            stable_norm(residuals).max(stable_norm(values)),
        ),
    };
    let length = stable_norm(&argument);
    if !length.is_finite() || length <= options.update_tolerance.sqrt() * scale {
        return None;
    }
    let unit = argument / length;
    let correction = target / length - model.dot(&unit);
    Some(Array2::from_shape_fn(model.dim(), |(i, j)| {
        model[[i, j]] + correction[i] * unit[j]
    }))
}

/// Find a root by updating a dense Jacobian or its inverse between searches.
///
/// The result holds the last accepted design and the evidence for the decision.
/// Each direction calculation counts as one subproblem. The optional progress
/// callback sees every completed search before termination tests.
///
/// # Errors
///
/// Invalid options, callback errors, invalid model outputs and finite-difference
/// stencil errors propagate to the caller.
pub fn broyden(
    problem: &mut EquationProblem<'_>,
    options: &BroydenOptions,
    mut progress: Option<&mut BroydenProgressCallback<'_>>,
) -> Result<EquationResult<BroydenIteration>> {
    use OptimizationStatus::*;
    let started = Instant::now();
    options.validate()?;
    let common = &options.common;
    let bounds = problem.design_bounds().clone();
    let analytic = problem.has_jacobian();
    let mut point = problem.initial_design().clone();
    let mut evaluator = EquationEvaluator::new(problem, common);
    let mut history: VecDeque<BroydenIteration> = VecDeque::new();
    let budget_stop = (MaxEvaluations, "Evaluation budget exhausted.");
    let iteration_stop = (MaxIterations, "Maximum iterations reached.");
    let Some(mut residuals) = evaluator.residual(&point)? else {
        return Ok(evaluator.result(
            point,
            None,
            None,
            budget_stop.0,
            budget_stop.1,
            0,
            history,
            started,
            0,
        ));
    };
    let initial_value = residual_norm(&residuals);
    let mut model = Array2::zeros((0, 0));
    let mut allowance = options.initial_allowance;
    let mut failures = 0;
    let mut stagnant = false;
    let mut completed = 0;
    let mut subproblems = 0;
    let (status, message) = 'solve: loop {
        if residual_norm(&residuals) <= common.residual_tolerance {
            break (Converged, "Residuals are within tolerance.");
        }
        if completed >= common.max_iterations && !stagnant {
            break iteration_stop;
        }
        let norm = stable_norm(&residuals);
        if !norm.is_finite() {
            break (
                NumericalError,
                "The Euclidean residual norm is not representable.",
            );
        }
        let restarted = failures == 2 || stagnant;
        let fresh = completed == 0 || restarted;
        if fresh {
            let Some((jacobian, mut gradient_norm)) =
                evaluator.jacobian(&point, &residuals, failures == 2)?
            else {
                break budget_stop;
            };
            // Cancellation in a numerical restart can hide a nonzero derivative.
            if failures == 2
                && analytic
                && gradient_norm.is_some_and(|g| g <= common.gradient_tolerance)
            {
                let Some((_, checked)) = evaluator.jacobian(&point, &residuals, false)? else {
                    break budget_stop;
                };
                gradient_norm = checked;
            }
            let Some(gradient_norm) = gradient_norm else {
                break (
                    NumericalError,
                    "The projected residual gradient is unavailable.",
                );
            };
            if gradient_norm <= common.gradient_tolerance {
                break (
                    ResidualStationary,
                    "A fresh Jacobian confirms residual stationarity.",
                );
            }
            if stagnant && history.back().is_some_and(|r| r.restarted) {
                break (Stalled, "The step is small with a nonstationary residual.");
            }
            if completed >= common.max_iterations {
                break iteration_stop;
            }
            model = jacobian;
        }

        subproblems += 1;
        let factor_error = (NumericalError, "The model factorization failed.");
        let mut direction = match options.update {
            BroydenUpdate::Good => {
                let Some(step) = direct_step(&model, &residuals) else {
                    break factor_error;
                };
                step
            }
            BroydenUpdate::Bad => {
                if fresh {
                    let Some(inverse) = inverse_model(&model) else {
                        break factor_error;
                    };
                    model = inverse;
                }
                -model.dot(&residuals)
            }
        };
        if !direction.iter().all(|v| v.is_finite()) {
            break (
                NumericalError,
                "The secant model produced a nonfinite direction.",
            );
        }
        project_direction(&mut direction, &point, &bounds);
        let mut fraction = maximum_step(&point, &direction, &bounds).min(1.0);
        if failures == 1 {
            // Resume at the next untested step. Beyond 1074 halvings the fraction is zero.
            fraction = libm::ldexp(fraction, -(options.max_backtracks.min(1074) as i32) - 1);
        }

        let mut trials = 0;
        let mut accepted = None;
        for _ in 0..=options.max_backtracks {
            if point
                .iter()
                .zip(&direction)
                .all(|(&x, &d)| (x + fraction * d).is_finite())
            {
                let trial = bounded_step_point(&point, fraction, &direction, &bounds);
                if trial == point {
                    break;
                }
                let Some(values) = evaluator.residual(&trial)? else {
                    break 'solve budget_stop;
                };
                trials += 1;
                // Divide the Li-Fukushima test by the current norm before squaring.
                let penalty = options.sufficient_decrease.sqrt()
                    * (stable_norm(&(&trial - &point)) / norm.sqrt());
                let change = stable_norm(&values) - norm;
                if change / norm <= allowance - penalty * penalty {
                    accepted = Some((trial, values));
                    break;
                }
            }
            fraction *= 0.5;
        }

        let moved = accepted.is_some();
        let mut next_model = None;
        let starting_point = point.clone();
        stagnant = false;
        if let Some((trial, values)) = accepted {
            if residual_norm(&values) > common.residual_tolerance {
                next_model = secant_update(&model, &point, &trial, &residuals, &values, options);
            }
            stagnant = stable_norm(&(&trial - &point))
                <= common.step_tolerance * (1.0 + stable_norm(&point));
            point = trial;
            residuals = values;
        }
        completed += 1;
        let record = BroydenIteration {
            iteration: completed,
            starting_point,
            point: point.clone(),
            objective_value: residual_norm(&residuals),
            residuals: residuals.clone(),
            update: options.update,
            model: common.retain_derivatives.then(|| model.clone()),
            search_direction: direction,
            step_size: if moved { fraction } else { 0.0 },
            trials,
            allowance,
            updated: next_model.is_some(),
            restarted,
            counts: EvaluationCounts {
                subproblems,
                ..evaluator.counts()
            },
            elapsed_seconds: started.elapsed().as_secs_f64(),
        };
        retain_record(
            &mut history,
            record,
            common.history_stride,
            common.history_limit,
            |r| r.iteration,
        );
        if progress
            .as_mut()
            .is_some_and(|callback| callback(history.back().expect("latest search retained")))
        {
            break (Stopped, "Stopped by callback.");
        }
        if !moved && restarted {
            break (
                NoFeasibleStep,
                "The restarted line search found no acceptable step.",
            );
        }
        if let Some(next) = next_model {
            if !next.iter().all(|v| v.is_finite()) {
                break (
                    NumericalError,
                    "The secant update produced a nonfinite model.",
                );
            }
            model = next;
        }
        failures = if moved { 0 } else { failures + 1 };
        allowance = (allowance * 0.5).max(f64::from_bits(1));
    };
    Ok(evaluator.result(
        point,
        Some(residuals),
        Some(initial_value),
        status,
        message,
        completed,
        history,
        started,
        subproblems,
    ))
}
