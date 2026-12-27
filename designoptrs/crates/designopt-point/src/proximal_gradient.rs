//! Proximal gradient with backtracking and optional Nesterov acceleration.
//!
//! The iterative shrinkage-thresholding algorithm (ISTA) minimizes the sum of
//! a smooth term f and a convex term g. At a design y it keeps g exact. It
//! replaces f by its tangent plus a quadratic penalty with curvature L. The
//! model minimizer is `prox(y − ∇f(y)/L, 1/L)`. Backtracking increases L until
//! this model bounds the objective from above at its minimizer. A Lipschitz
//! continuous gradient of f guarantees this for sufficiently large L.
//!
//! ISTA centers each model on the last accepted design. The fast version
//! (FISTA) extrapolates along the last displacement. With only a box indicator
//! for g this gives Nesterov's accelerated projected gradient. If f is convex
//! and the sum has a minimizer, uninterrupted FISTA bounds the objective gap
//! by a constant times the inverse square of the iteration count.
//! Adaptive restart detects an objective rise or a displacement along the
//! gradient mapping at y. It discards momentum but keeps the accepted design,
//! so the objective can rise. Extrapolation outside the box always resets
//! momentum before any callback sees the extrapolated design.
//!
//! The Euclidean norm of the [gradient mapping](crate::composite) tests
//! stationarity at the accepted design. For g identically zero it equals the
//! smooth gradient norm. With a box indicator the mapping and projected
//! gradient have the same zeros. Near a bound the mapping can be small even
//! for a large gradient toward that bound. The test gives no objective gap bound.
//!
//! See [Beck and Teboulle (2009)](https://doi.org/10.1137/080716542) for FISTA
//! and [O'Donoghue and Candès (2015)](https://arxiv.org/abs/1204.3982) for adaptive restart.
//!
//! # Examples
//!
//! ```
//! use designopt_point::composite::{CompositeProblem, prox_l1};
//! use designopt_point::proximal_gradient::proximal_gradient;
//! use ndarray::{ArrayView1, ArrayView2, array};
//!
//! let target = array![3., -0.5];
//! let mut smooth = |x: ArrayView1<'_, f64>| {
//!     let residual = &x - &target;
//!     Ok(0.5 * residual.dot(&residual))
//! };
//! let mut gradient = |x: ArrayView1<'_, f64>| Ok(&x - &target);
//! let mut prox = |v: ArrayView2<'_, f64>, step| prox_l1(v, step, 1., None);
//! let mut term = |x: ArrayView1<'_, f64>| Ok(x.mapv(f64::abs).sum());
//! let mut problem = CompositeProblem::new(
//!     &mut smooth, &mut gradient, &mut prox, &mut term,
//!     array![0., 0.], None, Default::default(),
//! )?;
//! let result = proximal_gradient(&mut problem, &Default::default(), None)?;
//! assert!(result.success);
//! assert_eq!(result.point, array![2., 0.]);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result, format_general};
use ndarray::Array1;
use serde::{Deserialize, Serialize};

use crate::composite::{CompositeEvaluator, CompositeProblem};
use crate::results::retain_record;
use crate::{EvaluationCounts, OptimizationStatus, QualificationEvidence, qualify_result};

/// Select the model center for each proximal step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProximalGradientAcceleration {
    /// Use the accepted design (ISTA).
    None,
    /// Extrapolate along the last displacement.
    #[default]
    Fista,
}

impl ProximalGradientAcceleration {
    /// All choices in declaration order.
    pub const ALL: [Self; 2] = [Self::None, Self::Fista];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Fista => "fista",
        }
    }

    /// Parse a shared name or return `None` for an unknown choice.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(ProximalGradientAcceleration);

/// Select when FISTA discards momentum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ProximalGradientRestart {
    /// Disable adaptive restarts.
    None,
    /// Restart after an increase in the sum of f and g.
    #[default]
    Function,
    /// Restart when the gradient mapping at y has a positive or unavailable
    /// inner product with the displacement.
    Gradient,
}

impl ProximalGradientRestart {
    /// All choices in declaration order.
    pub const ALL: [Self; 3] = [Self::None, Self::Function, Self::Gradient];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Function => "function",
            Self::Gradient => "gradient",
        }
    }

    /// Parse a shared name or return `None` for an unknown choice.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(ProximalGradientRestart);

/// Configure the model search, stationarity test and retained diagnostics.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ProximalGradientOptions {
    /// Default [FISTA](ProximalGradientAcceleration::Fista) can cost an extra
    /// objective row and gradient per step.
    pub acceleration: ProximalGradientAcceleration,
    /// Adaptive restart for FISTA. Default [function](ProximalGradientRestart::Function).
    /// ISTA has no momentum.
    pub restart: ProximalGradientRestart,
    /// Initial curvature L. Both L and its reciprocal must be finite and positive.
    /// Each search reuses the last accepted L. Default `1.0`.
    pub initial_lipschitz: f64,
    /// Finite multiplier greater than one for L after rejection. Default `2.0`.
    pub backtracking_factor: f64,
    /// Positive limit on model trials per step. Default `60`.
    pub max_backtracking_trials: usize,
    /// Finite nonnegative relative tolerance. Default `1e-6`. The absolute threshold
    /// is this value times the larger of one and the initial mapping norm at the initial L.
    pub mapping_tolerance: f64,
    /// Limit on accepted steps. Zero evaluates only the starting objective. Default `500`.
    pub max_iterations: usize,
    /// Cap on paired objective rows. The smaller of this and the problem budget applies.
    /// Default `None` uses only the problem budget. Zero prevents all evaluations.
    pub max_evaluations: Option<usize>,
    /// Keep the smooth gradient in each record. Default `true`.
    pub retain_derivatives: bool,
    /// Positive spacing of retained records. Keep the first and latest as well. Default `1`.
    pub history_stride: usize,
    /// Positive cap on the most recent selected records. Default `None` keeps all selected.
    pub history_limit: Option<usize>,
}

impl Default for ProximalGradientOptions {
    fn default() -> Self {
        Self {
            acceleration: ProximalGradientAcceleration::Fista,
            restart: ProximalGradientRestart::Function,
            initial_lipschitz: 1.0,
            backtracking_factor: 2.0,
            max_backtracking_trials: 60,
            mapping_tolerance: 1e-6,
            max_iterations: 500,
            max_evaluations: None,
            retain_derivatives: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl ProximalGradientOptions {
    /// Check all controls before evaluation.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            (
                "max_backtracking_trials",
                Some(self.max_backtracking_trials),
            ),
            ("history_stride", Some(self.history_stride)),
            ("history_limit", self.history_limit),
        ] {
            if value == Some(0) {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be positive."
                )));
            }
        }
        if !self.initial_lipschitz.is_finite()
            || self.initial_lipschitz <= 0.0
            || !self.initial_lipschitz.recip().is_finite()
        {
            return Err(DesignOptError::InvalidInput(
                "initial_lipschitz and its reciprocal must be finite and positive.".into(),
            ));
        }
        if !self.backtracking_factor.is_finite() || self.backtracking_factor <= 1.0 {
            return Err(DesignOptError::InvalidInput(
                "backtracking_factor must be finite and greater than one.".into(),
            ));
        }
        if !self.mapping_tolerance.is_finite() || self.mapping_tolerance < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "mapping_tolerance must be finite and nonnegative.".into(),
            ));
        }
        Ok(())
    }
}

/// One accepted step and the momentum decision for the next model.
#[derive(Clone, Debug, Serialize)]
pub struct ProximalGradientIteration {
    /// One-based accepted step number.
    pub iteration: usize,
    /// Previous accepted design.
    pub starting_point: Array1<f64>,
    /// Model center y.
    pub model_point: Array1<f64>,
    /// Smooth gradient at y, empty when derivative retention is off.
    pub gradient: Array1<f64>,
    /// Accepted design.
    pub point: Array1<f64>,
    /// Composite objective at the accepted design.
    pub objective_value: f64,
    /// Accepted positive curvature L.
    pub lipschitz: f64,
    /// Number of rejected models before acceptance.
    pub backtracks: usize,
    /// True if the solver discarded momentum for the next step.
    pub restarted: bool,
    /// Euclidean mapping norm at the accepted design with step 1/L. Infinity means unavailable.
    pub mapping_norm: f64,
    /// Cumulative work through the stationarity check.
    pub counts: EvaluationCounts,
    /// Seconds since the solver started.
    pub elapsed_seconds: f64,
}

/// Receive each accepted step before the stop tests. Return true to request a stop.
pub type ProximalGradientProgressCallback<'a> = dyn FnMut(&ProximalGradientIteration) -> bool + 'a;

/// Last accepted design and the composite stationarity evidence.
///
/// `Converged` requires a finite objective and a finite mapping norm at most
/// the finite threshold. An unavailable mapping, threshold or curvature gives
/// `NumericalError`. A step lost to rounding during backtracking gives
/// `NoRepresentableProgress`. Exhausting the model trials gives `NoFeasibleStep`.
#[derive(Clone, Debug, Serialize)]
pub struct ProximalGradientResult {
    /// Last accepted design or the start when no step was accepted.
    pub point: Array1<f64>,
    /// Composite objective at the returned design, absent if the initial row was denied.
    pub objective_value: Option<f64>,
    /// Original starting design.
    pub initial_point: Array1<f64>,
    /// Starting objective, absent if the initial row was denied.
    pub initial_objective_value: Option<f64>,
    /// Stop reason after qualification.
    pub status: OptimizationStatus,
    /// Solver decision before qualification.
    pub solver_status: OptimizationStatus,
    /// True only for convergence at a feasible design.
    pub success: bool,
    /// Finite objective inside the box. Absent without an observation.
    pub feasible: Option<bool>,
    /// Explanation of the stop reason.
    pub message: String,
    /// Number of accepted steps before history thinning.
    pub n_iterations: usize,
    /// Work including rejected models, extrapolations and stationarity checks.
    pub counts: EvaluationCounts,
    /// Euclidean mapping norm at the returned design with the last accepted or initial L.
    /// Infinity means unavailable. None means the solver evaluated no gradient.
    pub mapping_norm: Option<f64>,
    /// Absolute [mapping threshold](ProximalGradientOptions::mapping_tolerance), if available.
    pub mapping_threshold: Option<f64>,
    /// Retained steps in acceptance order.
    pub history: Vec<ProximalGradientIteration>,
    /// Seconds since the solver started, including callback time.
    pub elapsed_seconds: f64,
}

fn denied_row() -> (OptimizationStatus, String) {
    (
        OptimizationStatus::MaxEvaluations,
        "The evaluation budget denied the objective batch (1 row). \
         The result keeps the last accepted design."
            .into(),
    )
}

/// Minimize a smooth term plus a convex term with a known proximal operator.
///
/// The problem supplies one continuous design and the callbacks. The proximal
/// operator must include the box indicator. The optional callback can stop
/// the solve after any accepted step, even one that passes the mapping test.
///
/// # Errors
///
/// Returns an error for invalid controls, callback failures or invalid outputs,
/// including a proximal design outside the domain of the nonsmooth term.
pub fn proximal_gradient(
    problem: &mut CompositeProblem<'_>,
    options: &ProximalGradientOptions,
    mut stop_callback: Option<&mut ProximalGradientProgressCallback<'_>>,
) -> Result<ProximalGradientResult> {
    let start = Instant::now();
    options.validate()?;
    let mut evaluator = CompositeEvaluator::new(problem, options.max_evaluations);
    let mut current = evaluator.initial_design().clone();
    let mut history = VecDeque::new();
    let mut completed = 0;
    let initial = evaluator.values(current.view())?;
    let initial_objective_value = initial.map(|(smooth, term)| smooth + term);
    let mut objective_value = initial_objective_value;
    let mut mapping_norm = None;
    let mut mapping_threshold = None;

    let (status, message) = 'solve: {
        let Some((mut smooth, term)) = initial else {
            break 'solve denied_row();
        };
        if options.max_iterations == 0 {
            break 'solve (
                OptimizationStatus::MaxIterations,
                "Maximum iterations reached.".into(),
            );
        }

        let mut value = smooth + term;
        let mut y = current.clone();
        let mut momentum = 1.0_f64;
        let mut lipschitz = options.initial_lipschitz;
        let mut gradient = evaluator.gradient(current.view())?;
        let mut norm =
            evaluator.mapping_norm(current.view(), gradient.view(), lipschitz.recip())?;
        mapping_norm = Some(norm);
        let threshold = options.mapping_tolerance * norm.max(1.0);
        if norm.is_finite() && threshold.is_finite() {
            mapping_threshold = Some(threshold);
        }

        loop {
            if !norm.is_finite() || mapping_threshold.is_none() {
                break (
                    OptimizationStatus::NumericalError,
                    "The gradient mapping or its threshold is unavailable.".into(),
                );
            }
            if value.is_finite() && norm <= threshold {
                break (
                    OptimizationStatus::Converged,
                    format!(
                        "Gradient mapping norm {} is within {}.",
                        format_general(norm, 3),
                        format_general(threshold, 3)
                    ),
                );
            }
            if completed == options.max_iterations {
                break (
                    OptimizationStatus::MaxIterations,
                    "Maximum iterations reached.".into(),
                );
            }

            // Without extrapolation the stationarity check already supplied the gradient.
            let (model_value, model_gradient) = if y == current {
                (smooth, gradient)
            } else {
                let Some((model_value, _)) = evaluator.values(y.view())? else {
                    break denied_row();
                };
                (model_value, evaluator.gradient(y.view())?)
            };

            let mut backtracks = 0;
            let (trial, trial_smooth, trial_term) = loop {
                if backtracks == options.max_backtracking_trials {
                    break 'solve (
                        OptimizationStatus::NoFeasibleStep,
                        "No trial met the quadratic upper bound.".into(),
                    );
                }
                if backtracks > 0 {
                    lipschitz *= options.backtracking_factor;
                    if !lipschitz.is_finite() {
                        break 'solve (
                            OptimizationStatus::NumericalError,
                            "Backtracking curvature overflowed.".into(),
                        );
                    }
                }
                let step = lipschitz.recip();
                let shifted = &y - &model_gradient * step;
                if shifted.iter().any(|x| !x.is_finite()) {
                    backtracks += 1;
                    continue;
                }
                let Some(trial) = evaluator.prox(shifted.view(), step)? else {
                    break 'solve (
                        OptimizationStatus::NoRepresentableProgress,
                        "The proximal reduction is too small to represent.".into(),
                    );
                };
                if trial == current && y == current {
                    break 'solve (
                        OptimizationStatus::NoRepresentableProgress,
                        "The proximal step cannot change the stored design.".into(),
                    );
                }
                let Some((trial_smooth, trial_term)) = evaluator.values(trial.view())? else {
                    break 'solve denied_row();
                };
                if !trial_term.is_finite() {
                    return Err(DesignOptError::Evaluation(
                        "prox must return a design in the domain of nonsmooth_value.".into(),
                    ));
                }

                // The exact nonsmooth term cancels on both sides of the model test.
                let delta = &trial - &y;
                let linear = model_gradient.dot(&delta);
                let penalty = ((&delta * lipschitz) * 0.5).dot(&delta);
                let upper = model_value + linear + penalty;
                if upper.is_finite() && trial_smooth <= upper {
                    break (trial, trial_smooth, trial_term);
                }
                backtracks += 1;
            };

            let previous = current;
            let previous_value = value;
            current = trial;
            smooth = trial_smooth;
            value = smooth + trial_term;
            objective_value = Some(value);
            gradient = evaluator.gradient(current.view())?;
            norm = evaluator.mapping_norm(current.view(), gradient.view(), lipschitz.recip())?;
            mapping_norm = Some(norm);

            let mut next_y = current.clone();
            let mut restarted = false;
            if options.acceleration == ProximalGradientAcceleration::Fista {
                let next_momentum = (1.0 + (1.0 + 4.0 * momentum.powi(2)).sqrt()) / 2.0;
                let displacement = &current - &previous;
                restarted = match options.restart {
                    ProximalGradientRestart::None => false,
                    ProximalGradientRestart::Function => value > previous_value,
                    ProximalGradientRestart::Gradient => {
                        let alignment = (&y - &current).dot(&displacement);
                        !alignment.is_finite() || alignment > 0.0
                    }
                };
                if !restarted {
                    next_y.scaled_add((momentum - 1.0) / next_momentum, &displacement);
                    restarted = !evaluator.design_bounds().contains(next_y.view());
                }
                if restarted {
                    next_y.assign(&current);
                    momentum = 1.0;
                } else {
                    momentum = next_momentum;
                }
            }

            completed += 1;
            let record = ProximalGradientIteration {
                iteration: completed,
                starting_point: previous,
                point: current.clone(),
                objective_value: value,
                model_point: y,
                gradient: if options.retain_derivatives {
                    model_gradient
                } else {
                    Array1::zeros(0)
                },
                lipschitz,
                backtracks,
                restarted,
                mapping_norm: norm,
                counts: evaluator.counts(),
                elapsed_seconds: start.elapsed().as_secs_f64(),
            };
            retain_record(
                &mut history,
                record,
                options.history_stride,
                options.history_limit,
                |row| row.iteration,
            );
            if stop_callback
                .as_mut()
                .is_some_and(|stop| stop(history.back().unwrap()))
            {
                break (OptimizationStatus::Stopped, "Stopped by callback.".into());
            }
            y = next_y;
        }
    };

    let witness = evaluator.witness(current.view(), objective_value)?;
    let evidence = witness.map_or(QualificationEvidence::BudgetDenied, |row| {
        QualificationEvidence::Known(row.feasible)
    });
    let qualified = qualify_result(
        status,
        status == OptimizationStatus::Converged,
        evidence,
        status == OptimizationStatus::MaxEvaluations,
    );
    Ok(ProximalGradientResult {
        point: current,
        objective_value,
        initial_point: evaluator.initial_design().clone(),
        initial_objective_value,
        status: qualified.status,
        solver_status: qualified.solver_status,
        success: qualified.success,
        feasible: qualified.feasible,
        message,
        n_iterations: completed,
        counts: evaluator.counts(),
        mapping_norm,
        mapping_threshold,
        history: history.into(),
        elapsed_seconds: start.elapsed().as_secs_f64(),
    })
}
