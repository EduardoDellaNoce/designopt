//! Typed native covariance-likelihood optimizer boundary for Gaussian-process fitting.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use ndarray::{Array1, ArrayView1};

/// Meaning and order of one logarithmic covariance-fit coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GaussianLogParameter {
    LengthScale {
        coordinate: usize,
    },
    RationalQuadraticShape,
    SignalStandardDeviation,
    /// Decode as `lower_bound + exp(value)` in original response units.
    NoiseStandardDeviationOffset,
}

/// A mutable negative log marginal likelihood callback with checked logarithmic inputs.
pub trait GaussianLogLikelihood {
    /// Evaluate one finite unconstrained vector. Return a finite objective or positive infinity for numerical covariance rejection.
    /// The problem supplies the dimension and coordinate meanings. Exponentials enforce positive covariance settings.
    fn evaluate(&mut self, log_parameters: ArrayView1<'_, f64>) -> Result<f64>;

    /// Return the analytic derivative in coordinate order, or `None` for custom covariance.
    /// Inputs have the same finite unconstrained domain as `evaluate`.
    /// The fitting driver forms its derivative only on request. The entries can be nonfinite at a point whose
    /// objective is finite; a provider must not accept such a point. A numerically rejected point has a zero derivative.
    fn gradient(&mut self, _log_parameters: ArrayView1<'_, f64>) -> Result<Option<Array1<f64>>> {
        Ok(None)
    }
}

impl<F> GaussianLogLikelihood for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<f64>,
{
    /// Forward one checked logarithmic likelihood query to the native fitter.
    fn evaluate(&mut self, log_parameters: ArrayView1<'_, f64>) -> Result<f64> {
        self(log_parameters)
    }
}

/// One native covariance fitting start. Initial values use natural logarithms in coordinate order, without artificial bounds.
/// A provider can query the scalar objective repeatedly. The driver separately counts actual calls and recomputes accepted likelihoods.
pub struct GaussianCovarianceProblem<'a> {
    pub objective: &'a mut dyn GaussianLogLikelihood,
    pub initial: ArrayView1<'a, f64>,
    pub coordinates: &'a [GaussianLogParameter],
    pub noise_standard_deviation_lower_bound: f64,
    pub analytic_gradient: bool,
    pub start_index: usize,
    pub start_count: usize,
    pub maximum_iterations: usize,
    pub step_tolerance: f64,
}

/// Provider-reported completion. Convergence describes its stopping rule, not predictive accuracy or a global optimum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GaussianOptimizerStatus {
    /// Accept only with a finite recomputed likelihood and gradient at representable settings.
    Converged,
    /// Accept only when independently recomputed likelihood improves on the start.
    LineSearchStopped,
    /// Never accepted, even with a lower objective. It permits the configured recovery fit.
    Nonconverged,
}

/// A provider result with explicit status and optional reported numerical evidence.
/// Every supplied parameter vector must be finite and match enabled coordinates. Converged results require parameters.
/// The driver validates these coordinates and recomputes their likelihood.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GaussianCovarianceSolution {
    pub status: GaussianOptimizerStatus,
    pub log_parameters: Option<Array1<f64>>,
    pub reported_objective: Option<f64>,
    pub reported_objective_calls: Option<usize>,
    pub iterations: Option<usize>,
    pub message: Option<String>,
}

impl GaussianCovarianceSolution {
    /// Report convergence at supplied parameters without fabricating unreported objective or work values.
    /// The fitter validates dimension, representable decoded settings, and numerical likelihood before accepting these parameters.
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
    /// Report ordinary nonconvergence without requiring a successful parameter vector.
    /// The configured Gaussian-process fit-failure policy decides whether to error or run its explicit reduced fallback.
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

/// A mutable native covariance optimizer. Captured settings remain typed and need no Send or Sync requirement.
///
/// Behavior: the fitter calls a [`GaussianCovarianceOptimizer`] once per start with a
/// [`GaussianCovarianceProblem`]. The problem coordinates are natural logarithms, in this order: enabled
/// length scales, rational-quadratic shape, built-in signal deviation, and noise offset. The noise decodes
/// as `sigma = lower_bound + exp(gamma)`. There are no artificial bounds. Malformed vectors return input
/// errors. Unrepresentable decoded settings and numerical covariance failures return positive infinity.
/// [`GaussianLogLikelihood::gradient`] gives analytic built-in derivatives and `None` for a custom
/// covariance. The default optimizer is native Broyden-Fletcher-Goldfarb-Shanno (BFGS) with Armijo
/// backtracking: every accepted step must strictly lower the objective, and only a full accepted step can
/// meet the small-step rule. It differs from SciPy L-BFGS-B.
///
/// Theory: exponentials keep every covariance setting positive, so an unconstrained solver can search
/// freely. The derivative of the negative profiled log likelihood is `0.5 sum((C^-1 - alpha alpha^T) * dC)`.
/// The trend coefficients are already optimal for each covariance, so by the envelope theorem their own
/// derivative terms vanish. The driver does not trust a provider's report: it validates and recomputes the
/// likelihood of every returned candidate (or reuses the cached fit of the same native point). A
/// `Converged` candidate needs a finite likelihood and gradient. A `LineSearchStopped` candidate must also
/// improve on its start. A `Nonconverged` candidate never wins. Among the checked candidates, the first
/// minimum objective wins. Convergence describes a stopping rule, not a global optimum.
///
/// Extra starts draw log lengths uniformly in `[log(1e-3), log(1e3))` and noise log-uniformly in
/// `[1e-4, max(1e-3, 10 sample_std(y)))` with a native ChaCha8 stream; shape and signal keep their
/// first-start values. All starts are drawn before the first runs, so parallel native starts give the
/// same trials and winner as serial ones. A custom optimizer always runs its starts serially.
pub trait GaussianCovarianceOptimizer {
    /// Minimize one unconstrained logarithmic likelihood problem and report status and optional evidence.
    /// Return callback errors directly. They propagate without ordinary numerical fallback, including errors with a Numerical variant.
    fn optimize(
        &mut self,
        problem: &mut GaussianCovarianceProblem<'_>,
    ) -> Result<GaussianCovarianceSolution>;
}

impl<F> GaussianCovarianceOptimizer for F
where
    F: FnMut(&mut GaussianCovarianceProblem<'_>) -> Result<GaussianCovarianceSolution>,
{
    /// Forward one complete logarithmic start problem to the mutable native collaborator.
    fn optimize(
        &mut self,
        problem: &mut GaussianCovarianceProblem<'_>,
    ) -> Result<GaussianCovarianceSolution> {
        self(problem)
    }
}

/// Optimizer identity for a configured or fitted process. Callback names do not serialize code or captured state.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum GaussianOptimizerProvenance {
    Fixed,
    NativeBfgs,
    NativeCallback { name: String },
}

/// One actual provider invocation, its report, and independently recomputed candidate evidence.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GaussianCovarianceOptimizerTrial {
    pub start_index: usize,
    pub initial_log_parameters: Array1<f64>,
    pub solution: GaussianCovarianceSolution,
    /// Count actual calls made by this provider through its controlled objective, including rejected query attempts.
    pub actual_objective_calls: usize,
    pub actual_gradient_calls: usize,
    pub recomputed_objective: Option<f64>,
    pub numerical_rejection: Option<String>,
    pub accepted: bool,
}

/// Complete custom-optimizer evidence retained by a successful primary or explicit fallback fit.
/// Actual calls, reported work, and independent accepted-candidate validation remain separate quantities.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GaussianCovarianceOptimizerDiagnostics {
    pub name: String,
    pub coordinates: Vec<GaussianLogParameter>,
    pub trials: Vec<GaussianCovarianceOptimizerTrial>,
    pub accepted_start: Option<usize>,
    pub actual_optimizer_calls: usize,
    pub actual_objective_calls: usize,
    pub actual_gradient_calls: usize,
    pub validated_candidates: usize,
}
