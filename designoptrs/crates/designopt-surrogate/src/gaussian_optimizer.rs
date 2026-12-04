//! Covariance optimizer interface of the Gaussian process: [`GaussianCovarianceOptimizer`].

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use ndarray::{Array1, ArrayView1};

/// Meaning of one coordinate of the logarithmic covariance-fit vector.
///
/// Each value is a natural logarithm, so its exponential is the positive setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GaussianLogParameter {
    /// Logarithm of the length scale of one design variable, in fitting coordinates.
    LengthScale {
        /// Index of the design variable.
        coordinate: usize,
    },
    /// Logarithm of the shape parameter of the rational-quadratic kernel.
    RationalQuadraticShape,
    /// Logarithm of the signal standard deviation of the built-in covariance.
    SignalStandardDeviation,
    /// Logarithm of the noise offset: the noise standard deviation is `lower_bound + exp(value)`, in response
    /// units.
    NoiseStandardDeviationOffset,
}

/// Negative log marginal likelihood as a function of the logarithmic covariance settings.
pub trait GaussianLogLikelihood {
    /// Return the objective at a finite vector, in the coordinate order of the problem.
    ///
    /// The result is finite, or positive infinity when the covariance fails numerically or a decoded setting is
    /// not representable.
    ///
    /// # Errors
    ///
    /// [`designopt_core::DesignOptError::InvalidInput`] for a vector with the wrong length or a nonfinite entry.
    fn evaluate(&mut self, log_parameters: ArrayView1<'_, f64>) -> Result<f64>;

    /// Return the analytic derivative in coordinate order, or `None` for a custom covariance.
    ///
    /// The input domain is that of `evaluate`. The fitter computes the derivative only on request. An entry can
    /// be nonfinite at a point whose objective is finite; an optimizer must not accept such a point. A point with
    /// an infinite objective has a zero derivative.
    fn gradient(&mut self, _log_parameters: ArrayView1<'_, f64>) -> Result<Option<Array1<f64>>> {
        Ok(None)
    }
}

impl<F> GaussianLogLikelihood for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<f64>,
{
    /// Call the closure.
    fn evaluate(&mut self, log_parameters: ArrayView1<'_, f64>) -> Result<f64> {
        self(log_parameters)
    }
}

/// One start of the covariance fit, as a [`GaussianCovarianceOptimizer`] receives it.
///
/// The optimizer can call the objective any number of times. The fitter counts the calls itself and recomputes
/// the likelihood of the returned point.
pub struct GaussianCovarianceProblem<'a> {
    /// Objective to minimize.
    pub objective: &'a mut dyn GaussianLogLikelihood,
    /// Start vector of natural logarithms, in the order of `coordinates`. There are no bounds.
    pub initial: ArrayView1<'a, f64>,
    /// Meaning of each vector entry.
    pub coordinates: &'a [GaussianLogParameter],
    /// Smallest noise standard deviation, in response units, which the noise offset is added to.
    pub noise_standard_deviation_lower_bound: f64,
    /// True when [`GaussianLogLikelihood::gradient`] returns an analytic derivative (built-in covariance).
    pub analytic_gradient: bool,
    /// Zero-based index of this start.
    pub start_index: usize,
    /// Number of starts of this fit.
    pub start_count: usize,
    /// Iteration limit that the fit options request.
    pub maximum_iterations: usize,
    /// Step tolerance that the fit options request.
    pub step_tolerance: f64,
}

/// Completion status that an optimizer reports for one start.
///
/// The fitter checks every report. A status describes the stopping rule of the optimizer, not prediction accuracy
/// or a global optimum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GaussianOptimizerStatus {
    /// The stopping rule was met. The fitter accepts the point if its recomputed likelihood is finite and, for a
    /// built-in covariance, its gradient is finite.
    Converged,
    /// The line search stopped before the stopping rule was met. The fitter accepts the point under the
    /// conditions of `Converged`, and only if its recomputed likelihood is lower than at the start.
    LineSearchStopped,
    /// The optimizer failed. The fitter never accepts the point, even with a lower objective. If no start
    /// succeeds, the fit-failure policy of the Gaussian process decides between an error and a recovery fit.
    Nonconverged,
}

/// Result that an optimizer returns for one start.
///
/// `None` means that the optimizer did not report a value. The fitter checks `log_parameters` and recomputes
/// their likelihood.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GaussianCovarianceSolution {
    /// Completion status.
    pub status: GaussianOptimizerStatus,
    /// Final vector, finite and of the problem length. Required unless `status` is
    /// [`GaussianOptimizerStatus::Nonconverged`].
    pub log_parameters: Option<Array1<f64>>,
    /// Objective that the optimizer reports at `log_parameters`. A nonfinite value rejects the point.
    pub reported_objective: Option<f64>,
    /// Objective calls that the optimizer reports.
    pub reported_objective_calls: Option<usize>,
    /// Iterations that the optimizer reports.
    pub iterations: Option<usize>,
    /// Message of the optimizer.
    pub message: Option<String>,
}

impl GaussianCovarianceSolution {
    /// Report convergence at `log_parameters`. Every reported value is `None`.
    pub fn converged(log_parameters: Array1<f64>) -> Self {
        Self {
            status: GaussianOptimizerStatus::Converged,
            log_parameters: Some(log_parameters),
            reported_objective: None,
            reported_objective_calls: None,
            iterations: None,
            message: None,
        }
    }
    /// Report nonconvergence with a message and no parameter vector.
    pub fn nonconverged(message: impl Into<String>) -> Self {
        Self {
            status: GaussianOptimizerStatus::Nonconverged,
            log_parameters: None,
            reported_objective: None,
            reported_objective_calls: None,
            iterations: None,
            message: Some(message.into()),
        }
    }
}

/// Optimizer of the covariance settings of a Gaussian process, one call per start.
///
/// The fitter minimizes the negative profiled log marginal likelihood over the natural logarithms of the
/// enabled covariance settings, in this order: length scales, rational-quadratic shape, signal standard
/// deviation, and noise offset. The noise standard deviation is `lower_bound + exp(gamma)`. Exponentials keep
/// every setting positive, so an unconstrained optimizer can search freely; there are no bounds.
/// [`GaussianLogLikelihood::gradient`] gives the analytic derivative of a built-in covariance and `None` for a
/// custom covariance. The default optimizer is a quasi-Newton method, Broyden-Fletcher-Goldfarb-Shanno (BFGS),
/// with Armijo backtracking: every accepted step strictly lowers the objective, and only a full accepted step
/// can meet the small-step rule. A closure with the signature of [`GaussianCovarianceOptimizer::optimize`]
/// implements this trait; it needs no `Send` or `Sync` bound.
///
/// The derivative of the negative profiled log likelihood is `0.5 sum((C^-1 - alpha alpha^T) * dC)`.
/// The trend coefficients are already optimal for each covariance, so by the envelope theorem their own
/// derivative terms vanish. The fitter does not trust an optimizer's report: it checks and recomputes the
/// likelihood of every returned point (or reuses the cached fit of the same built-in point), with the
/// acceptance rules of [`GaussianOptimizerStatus`]. Among the accepted points, the first lowest likelihood
/// wins. Convergence describes a stopping rule, not a global optimum.
///
/// Extra starts draw log lengths uniformly in `[log(1e-3), log(1e3))` and noise log-uniformly in
/// `[1e-4, max(1e-3, 10 sample_std(y)))` with a ChaCha8 random stream. A drawn noise below
/// `noise_standard_deviation_lower_bound + 1e-3` starts at that value. Shape and signal keep their
/// first-start values. All starts are drawn before the first runs, so parallel built-in starts give the
/// same trials and winner as serial ones. A custom optimizer always runs its starts serially.
pub trait GaussianCovarianceOptimizer {
    /// Minimize the objective of one start and report the status.
    ///
    /// # Errors
    ///
    /// An error stops the fit and is returned unchanged, also a [`designopt_core::DesignOptError::Numerical`]
    /// error: it does not start the recovery fit.
    fn optimize(
        &mut self,
        problem: &mut GaussianCovarianceProblem<'_>,
    ) -> Result<GaussianCovarianceSolution>;
}

impl<F> GaussianCovarianceOptimizer for F
where
    F: FnMut(&mut GaussianCovarianceProblem<'_>) -> Result<GaussianCovarianceSolution>,
{
    /// Call the closure.
    fn optimize(
        &mut self,
        problem: &mut GaussianCovarianceProblem<'_>,
    ) -> Result<GaussianCovarianceSolution> {
        self(problem)
    }
}

/// Which optimizer set the covariance of a configured or fitted process.
///
/// A callback is recorded by name only; its code and captured state are not serialized.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GaussianOptimizerProvenance {
    /// No optimization: the covariance settings are the configured ones.
    Fixed,
    /// The built-in BFGS optimizer.
    NativeBfgs,
    /// A custom optimizer.
    NativeCallback {
        /// Name given with the callback.
        name: String,
    },
}

/// Record of one optimizer call (built-in or custom) and the fitter's check of its result.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GaussianCovarianceOptimizerTrial {
    /// Zero-based start index.
    pub start_index: usize,
    /// Start vector.
    pub initial_log_parameters: Array1<f64>,
    /// Result that the optimizer returned.
    pub solution: GaussianCovarianceSolution,
    /// Objective calls that the fitter counted for this start, including rejected queries.
    pub actual_objective_calls: usize,
    /// Gradient calls that the fitter counted for this start.
    pub actual_gradient_calls: usize,
    /// Likelihood that the fitter recomputed at the returned point. `None` if it did not check the point.
    pub recomputed_objective: Option<f64>,
    /// Reason why the fitter rejected the returned point. `None` if it accepted the point or did not check it.
    pub numerical_rejection: Option<String>,
    /// True when the fitter accepted the returned point as a candidate.
    pub accepted: bool,
}

/// Record of the covariance optimizer in one fit, the primary fit or the recovery fit.
///
/// Counts that the fitter makes (`actual_*`) stay separate from the counts that the optimizer reports.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GaussianCovarianceOptimizerDiagnostics {
    /// Name given with the callback, or `"native_bfgs"` for the built-in optimizer.
    pub name: String,
    /// Meaning of each vector entry.
    pub coordinates: Vec<GaussianLogParameter>,
    /// One record per start, in start order.
    pub trials: Vec<GaussianCovarianceOptimizerTrial>,
    /// Start whose candidate won (the lowest likelihood; a tie keeps the first). `None` if none was accepted.
    pub accepted_start: Option<usize>,
    /// Optimizer calls.
    pub actual_optimizer_calls: usize,
    /// Objective calls over all starts.
    pub actual_objective_calls: usize,
    /// Gradient calls over all starts.
    pub actual_gradient_calls: usize,
    /// Returned points that the fitter checked (every status except `Nonconverged`).
    pub validated_candidates: usize,
}
