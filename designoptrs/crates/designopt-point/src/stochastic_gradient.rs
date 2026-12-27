//! Projected stochastic gradient descent on a finite mean loss.
//!
//! Each epoch shuffles the sample indices and visits each sample once. Each
//! mini-batch, including a short last batch, gives one mean gradient and one
//! update. Projection clips the trial to the design box. Smaller batches give
//! more updates per epoch, but their gradients can vary more.
//!
//! Stochastic gradient descent (SGD) subtracts the scaled gradient. Momentum
//! carries a fraction of the last projected displacement into the next step.
//! Nesterov momentum samples the gradient at the projected lookahead design.
//! AdaGrad divides each component by the root sum of its past squared gradients.
//! Root mean square propagation (RMSProp) uses an exponential average, so old
//! gradients lose influence.
//!
//! Adaptive moment estimation (Adam) scales an exponential mean gradient by the
//! root mean square. Bias correction compensates for starting both averages at
//! zero. Adam can fail to converge even on convex problems. In Reddi, Kale and
//! Kumar (2018, section 3), rare large gradients lose influence too fast.
//! AMSGrad fixes this case by keeping the largest second moment per coordinate.
//! A finite run gives no general convergence guarantee.
//!
//! The sample losses must be differentiable. A small batch gradient cannot
//! establish stationarity. Only a fresh [full gradient](crate::stochastic)
//! can test stationarity under the box constraints.
//!
//! # Example
//!
//! ```
//! use designopt_point::stochastic::StochasticProblem;
//! use designopt_point::stochastic_gradient::{StochasticGradientOptions, stochastic_gradient};
//! use ndarray::{Array1, Array2, ArrayView2, array};
//! use rand::SeedableRng;
//! use rand_chacha::ChaCha8Rng;
//!
//! let targets = [1., 3., 5.];
//! let mut loss = |x: ArrayView2<'_, f64>, i: &[usize]| {
//!     Ok(Array1::from_shape_fn(i.len(), |j| 0.5 * (x[[j, 0]] - targets[i[j]]).powi(2)))
//! };
//! let mut gradient = |x: ArrayView2<'_, f64>, i: &[usize]| {
//!     Ok(Array2::from_shape_fn(x.dim(), |(j, k)| x[[j, k]] - targets[i[j]]))
//! };
//! let mut problem = StochasticProblem::new(
//!     &mut loss, &mut gradient, 3, array![0.], None, Default::default(),
//! )?;
//! let options = StochasticGradientOptions {
//!     max_iterations: 1, learning_rate: 1., ..Default::default()
//! };
//! let mut rng = ChaCha8Rng::seed_from_u64(7);
//! let result = stochastic_gradient(&mut problem, &mut rng, &options, None)?;
//! assert_eq!(result.point, array![3.]);
//! assert!(result.success);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1};
use rand::{Rng, seq::SliceRandom};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::results::retain_record;
use crate::stochastic::{BatchError, StochasticEvaluator, StochasticProblem, sample_mean};
use crate::{
    EvaluationCounts, ObservationWitness, OptimizationStatus, PointBounds, QualificationEvidence,
    qualify_result,
};

/// Rule for converting each mini-batch gradient into a displacement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StochasticGradientUpdate {
    /// Subtract the scaled gradient.
    #[default]
    Sgd,
    /// Carry forward part of the last displacement.
    Momentum,
    /// Evaluate the gradient at the projected momentum lookahead.
    Nesterov,
    /// Accumulate squared gradients.
    AdaGrad,
    /// Exponentially average squared gradients.
    RmsProp,
    /// Use bias-corrected first and second moments.
    Adam,
    /// Keep the largest uncorrected second moment for Adam.
    AmsGrad,
}

impl StochasticGradientUpdate {
    /// All update choices in declaration order.
    pub const ALL: [Self; 7] = [
        Self::Sgd,
        Self::Momentum,
        Self::Nesterov,
        Self::AdaGrad,
        Self::RmsProp,
        Self::Adam,
        Self::AmsGrad,
    ];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sgd => "sgd",
            Self::Momentum => "momentum",
            Self::Nesterov => "nesterov",
            Self::AdaGrad => "adagrad",
            Self::RmsProp => "rmsprop",
            Self::Adam => "adam",
            Self::AmsGrad => "amsgrad",
        }
    }

    /// Parse a choice name or return `None` if it is unknown.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(StochasticGradientUpdate);

/// Learning rate multiplier at epoch `k`, starting at `k = 1`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LearningRateSchedule {
    /// Use the initial rate throughout.
    #[default]
    Constant,
    /// Multiply by `1/k`.
    InverseTime,
    /// Multiply by `cos²(π(k - 1) / (2 max_iterations))`.
    Cosine,
}

impl LearningRateSchedule {
    /// All schedule choices in declaration order.
    pub const ALL: [Self; 3] = [Self::Constant, Self::InverseTime, Self::Cosine];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Constant => "constant",
            Self::InverseTime => "inverse-time",
            Self::Cosine => "cosine",
        }
    }

    /// Parse a choice name or return `None` if it is unknown.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(LearningRateSchedule);

/// Update rule, epoch limits and diagnostics for [`stochastic_gradient`].
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StochasticGradientOptions {
    /// Mini-batch step rule. Defaults to [`StochasticGradientUpdate::Sgd`].
    pub update: StochasticGradientUpdate,
    /// Positive finite initial multiplier. Defaults to `0.01`.
    pub learning_rate: f64,
    /// Epoch schedule. Defaults to [`LearningRateSchedule::Constant`].
    pub schedule: LearningRateSchedule,
    /// Positive maximum sample rows per update. Defaults to `32`.
    pub batch_size: usize,
    /// Displacement fraction in `[0, 1)` for momentum and Nesterov. Defaults to `0.9`.
    pub momentum: f64,
    /// Retained first moment fraction in `[0, 1)` for Adam and AMSGrad. Defaults to `0.9`.
    pub beta1: f64,
    /// Retained second moment fraction in `[0, 1)` for RMSProp, Adam and AMSGrad. Defaults to `0.999`.
    pub beta2: f64,
    /// Positive finite offset after the square root in adaptive rules. Defaults to `1e-8`.
    pub epsilon: f64,
    /// Number of epochs. Zero skips training. Defaults to `100`.
    pub max_iterations: usize,
    /// Additional cap on loss and gradient sample rows combined. Defaults to `None`.
    /// Each epoch costs one loss and one gradient per sample. The final loss costs a full pass.
    pub max_evaluations: Option<usize>,
    /// Finite nonnegative multiplier of `max(1, initial projected gradient infinity norm)`.
    /// Defaults to `1e-6`.
    pub gradient_tolerance: f64,
    /// Check the full projected gradient at the initial and final designs. Defaults to `true`.
    /// Tradeoff: disabling this saves two full passes and leaves stationarity unknown.
    pub final_stationarity_check: bool,
    /// Record the full loss at each epoch endpoint. Defaults to `false`.
    /// Tradeoff: this costs one extra pass per earlier epoch. The last pass supplies the result.
    pub record_full_objective: bool,
    /// Positive spacing of retained epochs. Keep the first and latest as well. Defaults to `1`.
    pub history_stride: usize,
    /// Positive cap on recent records. Defaults to `None` for no cap.
    pub history_limit: Option<usize>,
}

impl Default for StochasticGradientOptions {
    fn default() -> Self {
        Self {
            update: StochasticGradientUpdate::Sgd,
            learning_rate: 0.01,
            schedule: LearningRateSchedule::Constant,
            batch_size: 32,
            momentum: 0.9,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            max_iterations: 100,
            max_evaluations: None,
            gradient_tolerance: 1e-6,
            final_stationarity_check: true,
            record_full_objective: false,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl StochasticGradientOptions {
    /// Check all settings before sampling.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for a field outside its documented domain.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("batch_size", self.batch_size),
            ("history_stride", self.history_stride),
            ("history_limit", self.history_limit.unwrap_or(1)),
        ] {
            if value == 0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be positive"
                )));
            }
        }
        for (name, value) in [
            ("learning_rate", self.learning_rate),
            ("epsilon", self.epsilon),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be finite and positive"
                )));
            }
        }
        for (name, value) in [
            ("momentum", self.momentum),
            ("beta1", self.beta1),
            ("beta2", self.beta2),
        ] {
            if !(0.0..1.0).contains(&value) {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must lie in [0, 1)"
                )));
            }
        }
        if !self.gradient_tolerance.is_finite() || self.gradient_tolerance < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "gradient_tolerance must be finite and nonnegative".into(),
            ));
        }
        Ok(())
    }

    fn rate(&self, epoch: usize) -> f64 {
        match self.schedule {
            LearningRateSchedule::Constant => self.learning_rate,
            LearningRateSchedule::InverseTime => self.learning_rate / epoch as f64,
            LearningRateSchedule::Cosine => {
                let phase = (epoch - 1) as f64 / self.max_iterations as f64;
                self.learning_rate * (std::f64::consts::FRAC_PI_2 * phase).cos().powi(2)
            }
        }
    }
}

/// One completed epoch and its mini-batch diagnostics.
#[derive(Clone, Debug, Serialize)]
pub struct StochasticGradientIteration {
    /// One-based epoch number.
    pub iteration: usize,
    /// Projected design after the last update of this epoch.
    pub point: Array1<f64>,
    /// Full loss at the endpoint, absent if disabled or denied.
    pub objective_value: Option<f64>,
    /// Mean of batch losses weighted by sample count at the gradient evaluation designs.
    pub mean_batch_loss: f64,
    /// Infinity norm of the last mini-batch gradient before the update and projection.
    pub gradient_norm: f64,
    /// Scheduled rate before adaptive scaling.
    pub learning_rate: f64,
    /// Cumulative work through this epoch before final checks.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since the solver started.
    pub elapsed_seconds: f64,
}

/// Receive each completed epoch before final qualification. Return true to stop.
pub type StochasticGradientProgressCallback<'a> =
    dyn FnMut(&StochasticGradientIteration) -> bool + 'a;

/// Last projected design and full-gradient evidence after stochastic updates.
///
/// A successful full-gradient check gives `Converged`. A failed tolerance test
/// gives `Stalled`. Without the check, completing the epochs gives `MaxIterations`.
/// A denied batch gives `MaxEvaluations`. A callback stop takes priority over
/// a denied optional loss and skips final checks.
#[derive(Clone, Debug, Serialize)]
pub struct StochasticGradientResult {
    /// Last projected design, including updates from a partial epoch.
    pub point: Array1<f64>,
    /// Full loss at the returned design, absent if unavailable.
    pub objective_value: Option<f64>,
    /// Original starting design.
    pub initial_point: Array1<f64>,
    /// Full initial loss when observed.
    pub initial_objective_value: Option<f64>,
    /// Termination reason after box qualification.
    pub status: OptimizationStatus,
    /// Solver decision before box qualification.
    pub solver_status: OptimizationStatus,
    /// True only after a successful full-gradient check.
    pub success: bool,
    /// Box feasibility, absent if the budget denied every observation.
    pub feasible: Option<bool>,
    /// Zero for a feasible design, absent without observations.
    pub constraint_violation: Option<f64>,
    /// Explanation of the termination reason.
    pub message: String,
    /// Completed epochs before any history thinning.
    pub n_iterations: usize,
    /// Loss rows, loss calls and gradient rows, including final checks.
    pub counts: EvaluationCounts,
    /// Infinity norm of the projected full gradient, absent without a final check.
    /// A mean just above the cutoff rounds up when needed to preserve the comparison.
    /// A nonzero mean that rounds to zero makes the norm unavailable (`+inf`).
    pub projected_gradient_norm: Option<f64>,
    /// Retained records in epoch order.
    pub history: Vec<StochasticGradientIteration>,
    /// Wall-clock seconds including callback time.
    pub elapsed_seconds: f64,
    /// Generator before the first shuffle, absent without training or for other generator types.
    pub initial_rng_state: Option<ChaCha8Rng>,
}

// Per-coordinate state persists across epoch boundaries. Momentum uses the
// first slot for the actual displacement after projection.
#[derive(Clone, Default)]
struct Coordinate {
    first: f64,
    second: f64,
    maximum: f64,
}

impl Coordinate {
    fn sgd(gradient: f64, rate: f64) -> f64 {
        -rate * gradient
    }

    fn momentum(&self, gradient: f64, rate: f64, momentum: f64) -> f64 {
        momentum * self.first - rate * gradient
    }

    fn nesterov(&self, point: f64, momentum: f64) -> f64 {
        point + momentum * self.first
    }

    fn adagrad(&mut self, gradient: f64, epsilon: f64) -> f64 {
        self.second += gradient.powi(2);
        gradient / (self.second.sqrt() + epsilon)
    }

    fn rmsprop(&mut self, gradient: f64, beta2: f64, epsilon: f64) -> f64 {
        self.second = beta2 * self.second + (1.0 - beta2) * gradient.powi(2);
        gradient / (self.second.sqrt() + epsilon)
    }

    fn moments(&mut self, gradient: f64, options: &StochasticGradientOptions) {
        self.first = options.beta1 * self.first + (1.0 - options.beta1) * gradient;
        self.second = options.beta2 * self.second + (1.0 - options.beta2) * gradient.powi(2);
    }

    fn adam(&mut self, gradient: f64, epsilon: f64, options: &StochasticGradientOptions) -> f64 {
        self.moments(gradient, options);
        self.first / (self.second.sqrt() + epsilon)
    }

    fn amsgrad(&mut self, gradient: f64, epsilon: f64, options: &StochasticGradientOptions) -> f64 {
        self.moments(gradient, options);
        self.maximum = self.maximum.max(self.second);
        self.first / (self.maximum.sqrt() + epsilon)
    }
}

struct Updates<'a> {
    options: &'a StochasticGradientOptions,
    coordinates: Vec<Coordinate>,
    step: usize,
}

impl Updates<'_> {
    fn lookahead(&self, point: &Array1<f64>, bounds: &PointBounds) -> Option<Array1<f64>> {
        let mut sample = point.clone();
        for (i, x) in sample.iter_mut().enumerate() {
            let trial = self.coordinates[i].nesterov(*x, self.options.momentum);
            if !trial.is_finite() {
                return None;
            }
            *x = trial.clamp(bounds.lower()[i], bounds.upper()[i]);
        }
        Some(sample)
    }

    fn advance(
        &mut self,
        point: &Array1<f64>,
        gradient: &Array1<f64>,
        rate: f64,
        bounds: &PointBounds,
    ) -> Option<Array1<f64>> {
        use StochasticGradientUpdate::*;
        self.step += 1;
        let options = self.options;
        // Multiplying both sides of Adam's ratio by sqrt(1 - beta2^t)
        // avoids dividing the second moment by a small number.
        let (epsilon, correction) = if matches!(options.update, Adam | AmsGrad) {
            let root = (1.0 - options.beta2.powf(self.step as f64)).sqrt();
            (
                root * options.epsilon,
                root / (1.0 - options.beta1.powf(self.step as f64)),
            )
        } else {
            (options.epsilon, 1.0)
        };

        let mut next = point.clone();
        for (i, state) in self.coordinates.iter_mut().enumerate() {
            let g = gradient[i];
            let displacement = match options.update {
                Sgd => Coordinate::sgd(g, rate),
                Momentum | Nesterov => state.momentum(g, rate, options.momentum),
                AdaGrad => -rate * state.adagrad(g, epsilon),
                RmsProp => -rate * state.rmsprop(g, options.beta2, epsilon),
                Adam => -rate * (state.adam(g, epsilon, options) * correction),
                AmsGrad => -rate * (state.amsgrad(g, epsilon, options) * correction),
            };
            // An infinite second moment would give a misleading zero step.
            // Check the trial before a finite bound can hide overflow.
            let trial = point[i] + displacement;
            if !state.second.is_finite() || !trial.is_finite() {
                return None;
            }
            next[i] = trial.clamp(bounds.lower()[i], bounds.upper()[i]);
            if matches!(options.update, Momentum | Nesterov) {
                state.first = next[i] - point[i];
                if !state.first.is_finite() {
                    return None;
                }
            }
        }
        Some(next)
    }
}

/// Minimize a finite mean loss with shuffled mini-batches and box projection.
///
/// `rng` shuffles the sample indices once per epoch. The optional `progress`
/// callback receives every completed epoch, including those omitted from history.
/// The result keeps the last projected design and any full-gradient evidence.
///
/// # Errors
///
/// Returns [`DesignOptError::InvalidInput`] for invalid options, a sample count
/// too large for storage, or malformed or nonfinite callback rows. Errors
/// returned by either sample callback propagate to the caller.
pub fn stochastic_gradient(
    problem: &mut StochasticProblem<'_>,
    rng: &mut (impl Rng + 'static),
    options: &StochasticGradientOptions,
    mut progress: Option<&mut StochasticGradientProgressCallback<'_>>,
) -> Result<StochasticGradientResult> {
    let started = Instant::now();
    options.validate()?;
    let n = problem.n_samples();
    let bounds = problem.design_bounds().clone();
    let initial_point = problem.initial_design().clone();
    let mut evaluator = StochasticEvaluator::new(problem, options.max_evaluations);
    let mut point = initial_point.clone();
    let mut initial_objective_value = None;
    let mut objective_value = None;
    let mut projected_gradient_norm = None;
    let mut completed = 0;
    let mut history = VecDeque::new();
    let mut initial_rng_state = None;

    // Keep the last accepted point and partial work on any denied batch.
    let outcome = (|| -> std::result::Result<_, BatchError> {
        let scale = if options.final_stationarity_check {
            Some(evaluator.initial_stationarity_scale()?)
        } else {
            None
        };
        let mut updates = Updates {
            options,
            coordinates: vec![Coordinate::default(); point.len()],
            step: 0,
        };
        let mut order = Vec::new();
        let mut losses = Vec::new();
        let failed_update = (
            OptimizationStatus::NumericalError,
            "The stochastic update produced nonfinite arithmetic.",
        );

        for epoch in 1..=options.max_iterations {
            if epoch == 1 {
                initial_rng_state = (&*rng as &dyn std::any::Any)
                    .downcast_ref::<ChaCha8Rng>()
                    .cloned();
                order
                    .try_reserve_exact(n)
                    .and_then(|_| losses.try_reserve_exact(n))
                    .map_err(|_| {
                        DesignOptError::InvalidInput(
                            "n_samples exceeds available epoch storage".into(),
                        )
                    })?;
            }
            order.clear();
            order.extend(0..n);
            order.shuffle(rng);
            losses.clear();
            let rate = options.rate(epoch);
            let mut gradient_norm = 0.0;
            for batch in order.chunks(options.batch_size) {
                let lookahead;
                let sample_point = if options.update == StochasticGradientUpdate::Nesterov {
                    let Some(projected) = updates.lookahead(&point, &bounds) else {
                        return Ok(failed_update);
                    };
                    lookahead = projected;
                    &lookahead
                } else {
                    &point
                };

                let loss = evaluator.objective(sample_point, Some(batch))?;
                // Weight the short last batch by its actual sample count.
                losses.extend(std::iter::repeat_n(loss, batch.len()));
                if batch.len() == n {
                    if updates.step == 0 {
                        initial_objective_value = Some(loss);
                    }
                    if sample_point == point {
                        objective_value = Some(loss);
                    }
                }
                let gradient = evaluator.gradient(sample_point, Some(batch))?;
                gradient_norm = gradient.iter().fold(0.0_f64, |norm, g| norm.max(g.abs()));
                let Some(next) = updates.advance(&point, &gradient, rate, &bounds) else {
                    return Ok(failed_update);
                };
                point = next;
                objective_value = None;
            }

            // A denied diagnostic cannot undo the update or skip its callback.
            completed = epoch;
            let mut denied = None;
            if options.record_full_objective {
                match evaluator.objective(&point, None) {
                    Ok(value) => objective_value = Some(value),
                    Err(error @ BatchError::Denied(_)) => denied = Some(error),
                    Err(error) => return Err(error),
                }
            }
            let record = StochasticGradientIteration {
                iteration: epoch,
                point: point.clone(),
                objective_value,
                mean_batch_loss: sample_mean(ArrayView1::from(&losses)),
                gradient_norm,
                learning_rate: rate,
                counts: evaluator.counts(),
                elapsed_seconds: started.elapsed().as_secs_f64(),
            };
            retain_record(
                &mut history,
                record,
                options.history_stride,
                options.history_limit,
                |row| row.iteration,
            );
            if progress
                .as_mut()
                .is_some_and(|stop| stop(history.back().expect("completed epoch")))
            {
                return Ok((
                    OptimizationStatus::Stopped,
                    "The stop callback ended training.",
                ));
            }
            if let Some(error) = denied {
                return Err(error);
            }
        }

        if objective_value.is_none() {
            objective_value = Some(evaluator.objective(&point, None)?);
        }
        if completed == 0 {
            initial_objective_value = objective_value;
        }
        let Some(scale) = scale else {
            return Ok((
                OptimizationStatus::MaxIterations,
                "Training reached the epoch limit without a stationarity check.",
            ));
        };
        let (status, norm) = evaluator.qualify(&point, scale, options.gradient_tolerance)?;
        projected_gradient_norm = Some(norm);
        let message = match status {
            OptimizationStatus::Converged => {
                "The projected full gradient meets the stationarity tolerance."
            }
            OptimizationStatus::Stalled => {
                "The projected full gradient exceeds the stationarity tolerance."
            }
            _ => "The full-gradient stationarity test is nonfinite.",
        };
        Ok((status, message))
    })();

    let (status, message) = match outcome {
        Ok(stop) => stop,
        Err(BatchError::Denied(message)) => (OptimizationStatus::MaxEvaluations, message),
        Err(BatchError::Invalid(error)) => return Err(error),
    };
    let counts = evaluator.counts();
    let observed = counts.objective > 0 || counts.gradient > 0;
    let feasible = bounds.contains(point.view());
    let witness =
        ObservationWitness::new(point, objective_value, feasible, observed.then_some(0.0))?;
    let evidence = if observed {
        QualificationEvidence::Known(witness.feasible)
    } else {
        QualificationEvidence::BudgetDenied
    };
    let qualified = qualify_result(
        status,
        status == OptimizationStatus::Converged,
        evidence,
        status == OptimizationStatus::MaxEvaluations,
    );
    Ok(StochasticGradientResult {
        point: witness.point,
        objective_value: witness.objective_value,
        initial_point,
        initial_objective_value,
        status: qualified.status,
        solver_status: qualified.solver_status,
        success: qualified.success,
        feasible: qualified.feasible,
        constraint_violation: witness.constraint_violation,
        message: message.into(),
        n_iterations: completed,
        counts,
        projected_gradient_norm,
        history: history.into(),
        elapsed_seconds: started.elapsed().as_secs_f64(),
        initial_rng_state,
    })
}

#[cfg(test)]
#[path = "../tests/unit/stochastic_gradient.rs"]
mod tests;
