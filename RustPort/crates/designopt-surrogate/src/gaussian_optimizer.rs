//! Typed native covariance-likelihood optimizer boundary for Gaussian-process fitting.
//!
//! The objective uses natural logarithms of enabled positive covariance settings.
//! A numerical covariance failure produces positive infinity. Callback configuration errors remain typed errors.

#![doc = include_str!("../GAUSSIAN_OPTIMIZERS.md")]

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use ndarray::{Array1, ArrayView1};

/// Meaning and order of one logarithmic covariance-fit coordinate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum GaussianLogParameter {
    LengthScale { coordinate: usize },
    NoiseVariance,
}

/// A mutable negative log marginal likelihood callback with checked logarithmic inputs.
pub trait GaussianLogLikelihood {
    /// Evaluate one finite in-bounds parameter vector. Return a finite objective or positive infinity for numerical covariance rejection.
    /// Dimensions, finite bounds, and enabled coordinates are supplied by the optimization problem.
    fn evaluate(&mut self, log_parameters: ArrayView1<'_, f64>) -> Result<f64>;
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

/// One native covariance fitting start. Bounds and initial values use natural logarithms in coordinate order.
/// A provider can query the scalar objective repeatedly. The driver separately counts actual calls and recomputes accepted likelihoods.
pub struct GaussianCovarianceProblem<'a> {
    pub objective: &'a mut dyn GaussianLogLikelihood,
    pub initial: ArrayView1<'a, f64>,
    pub log_bounds: &'a [(f64, f64)],
    pub coordinates: &'a [GaussianLogParameter],
    pub start_index: usize,
    pub start_count: usize,
    pub maximum_iterations: usize,
    pub step_tolerance: f64,
}

/// Provider-reported completion. Convergence describes its stopping rule, not predictive accuracy or a global optimum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum GaussianOptimizerStatus {
    Converged,
    Nonconverged,
}

/// A provider result with explicit status and optional reported numerical evidence.
/// Every supplied parameter vector must be finite and in bounds. Converged results require parameters.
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
    /// The fitter validates dimension, bounds, and numerical likelihood before accepting these parameters.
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
pub trait GaussianCovarianceOptimizer {
    /// Minimize one bounded logarithmic likelihood problem and report status and optional evidence.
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
pub enum GaussianOptimizerProvenance {
    Fixed,
    NativePatternSearch,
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
    pub recomputed_objective: Option<f64>,
    pub numerical_rejection: Option<String>,
}

/// Complete custom-optimizer evidence retained by a successful primary or explicit fallback fit.
/// Actual calls, reported work, and independent accepted-candidate validation remain separate quantities.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GaussianCovarianceOptimizerDiagnostics {
    pub name: String,
    pub coordinates: Vec<GaussianLogParameter>,
    pub log_bounds: Vec<(f64, f64)>,
    pub trials: Vec<GaussianCovarianceOptimizerTrial>,
    pub accepted_start: Option<usize>,
    pub actual_optimizer_calls: usize,
    pub actual_objective_calls: usize,
    pub validated_candidates: usize,
}
