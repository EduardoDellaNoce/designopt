//! Minimize bounded scalars with explicit gradient, conjugacy, inverse-curvature, or Newton steps.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1};

use crate::differentiation::{
    Hessian, bfgs_inverse_update, calculate_gradient, calculate_hessian, is_descent, maximum_step,
    normalize_direction, project_direction,
};
use crate::evaluation::{CountedObjective, box_feasible, projected_gradient_norm, validate_point};
use crate::line_search::{
    LineDomain, LineSearch, LineSearchOptions, ScalarLineSearchResult, custom_search_counted,
    search_counted,
};
use crate::{EvaluationCounts, Gradient, Objective, OptimizationStatus};

/// Configure finite box-local gradient methods and their progress and stationarity checks.
#[derive(Clone, Debug)]
pub struct LocalOptions {
    /// Maximum attempted line searches. Zero evaluates the initial scalar only.
    pub max_iterations: usize,
    /// Optional hard objective-call cap, including derivative and line probes.
    pub max_evaluations: Option<usize>,
    /// Finite nonnegative absolute objective-change stop tolerance.
    pub objective_tolerance: f64,
    /// Finite nonnegative projected-gradient tolerance used to certify stationarity.
    pub gradient_tolerance: f64,
    /// Positive finite relative three-point gradient step.
    pub gradient_step: f64,
    /// Positive finite relative three-point Hessian step.
    pub hessian_step: f64,
    /// Relative positive-curvature guard in `[0, 1)` for dense inverse BFGS updates.
    pub curvature_tolerance: f64,
    /// Normalize only the line-search direction, preserving conjugate recurrence scale.
    pub normalize_direction: bool,
    /// Explicit golden-section or Armijo search controls. Golden section is the default.
    pub line_search: LineSearchOptions,
    /// Retain optional iteration records. Callbacks remain independent.
    pub retain_history: bool,
    /// Include gradients, directions, and curvature matrices in observed records.
    pub retain_derivatives: bool,
    /// Include full line-search records in observed iterations.
    pub retain_line_search: bool,
    /// Positive selected-history spacing; first and latest records are also selected.
    pub history_stride: usize,
    /// Positive optional cap keeping the most recent selected records.
    pub history_limit: Option<usize>,
}

impl Default for LocalOptions {
    /// Return Python local-method numerical defaults with unlimited objective calls and diagnostics.
    fn default() -> Self {
        Self {
            max_iterations: 100,
            max_evaluations: None,
            objective_tolerance: 1e-6,
            gradient_tolerance: 1e-6,
            gradient_step: f64::EPSILON.sqrt(),
            hessian_step: f64::EPSILON.cbrt(),
            curvature_tolerance: 1e-12,
            normalize_direction: false,
            line_search: LineSearchOptions::default(),
            retain_history: true,
            retain_derivatives: true,
            retain_line_search: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl LocalOptions {
    /// Validate finite tolerances, derivative steps, line controls, and positive retention settings.
    pub fn validate(&self) -> Result<()> {
        if !self.objective_tolerance.is_finite()
            || self.objective_tolerance < 0.0
            || !self.gradient_tolerance.is_finite()
            || self.gradient_tolerance < 0.0
            || !self.gradient_step.is_finite()
            || self.gradient_step <= 0.0
            || !self.hessian_step.is_finite()
            || self.hessian_step <= 0.0
            || !self.curvature_tolerance.is_finite()
            || !(0.0..1.0).contains(&self.curvature_tolerance)
            || self.history_stride == 0
            || self.history_limit == Some(0)
        {
            return Err(DesignOptError::InvalidInput("local controls require finite nonnegative tolerances, positive derivative steps/history settings, and curvature_tolerance in [0, 1)".into()));
        }
        self.line_search.validate()
    }
}

/// Configure Hessian checks and descent safeguards for modified Newton optimization.
#[derive(Clone, Debug)]
pub struct ModifiedNewtonOptions {
    /// Shared local method controls, including numerical differentiation and line search.
    pub local: LocalOptions,
    /// Check positive definiteness through a Cholesky factorization before solving.
    pub check_positive_definite: bool,
    /// Use negative-gradient motion after a failed positive-definiteness check.
    pub gradient_fallback: bool,
}

impl Default for ModifiedNewtonOptions {
    /// Return checked Hessian directions with enabled gradient fallback.
    fn default() -> Self {
        Self {
            local: LocalOptions::default(),
            check_positive_definite: true,
            gradient_fallback: true,
        }
    }
}

/// Request a progress stop from consecutive scalar values and the one-based attempted step.
///
/// Returning true requests stationarity verification. It does not itself certify convergence.
pub type ConvergenceCallback<'a> = dyn FnMut(f64, f64, usize) -> bool + 'a;

/// Compute a finite custom conjugacy coefficient from current and previous full gradients.
pub type ConjugacyCoefficientCallback<'a> =
    dyn FnMut(ArrayView1<'_, f64>, ArrayView1<'_, f64>) -> Result<f64> + 'a;

/// Observe each attempted local step and return true for an ordinary non-successful stop.
pub type GradientProgressCallback<'a> = dyn FnMut(&GradientIteration) -> bool + 'a;

/// Supply optional mutable derivative, progress-stop, and observation callbacks.
///
/// All callbacks can borrow local state. No thread-safety or static-lifetime bound is imposed.
#[derive(Default)]
pub struct GradientCallbacks<'a> {
    /// Analytic derivative of the complete scalar. None uses bounded numerical differences.
    pub gradient: Option<&'a mut dyn Gradient>,
    /// Replace the absolute objective-change stop rule, followed by stationarity verification.
    pub convergence: Option<&'a mut ConvergenceCallback<'a>>,
    /// Observe attempted steps independently of retained history.
    pub progress: Option<&'a mut GradientProgressCallback<'a>>,
}

/// Name the direction calculation performed by a local gradient result.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GradientMethod {
    /// Use the projected negative gradient.
    SteepestDescent,
    /// Reuse the preceding projected direction with a Fletcher-Reeves or custom coefficient.
    ConjugateGradient,
    /// Apply a guarded dense BFGS inverse-Hessian approximation.
    QuasiNewton,
    /// Solve a checked analytic or numerical Hessian system, with descent fallback.
    ModifiedNewton,
}

impl GradientMethod {
    /// Return the stable lowercase algorithm name used by external interfaces.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SteepestDescent => "steepest_descent",
            Self::ConjugateGradient => "conjugate_gradient",
            Self::QuasiNewton => "quasi_newton",
            Self::ModifiedNewton => "modified_newton",
        }
    }
}

/// Store the starting model, selected line endpoint, safeguards, and actual work for one local step.
#[derive(Clone, Debug)]
pub struct GradientIteration {
    /// One-based attempted line search.
    pub iteration: usize,
    /// Design before the attempted step.
    pub starting_point: Array1<f64>,
    /// Retained design after the step.
    pub point: Array1<f64>,
    /// Scalar at the retained design.
    pub objective_value: f64,
    /// Starting gradient when derivative diagnostics are enabled.
    pub gradient: Option<Array1<f64>>,
    /// Final projected, optionally normalized line direction when diagnostics are enabled.
    pub search_direction: Option<Array1<f64>>,
    /// Selected multiplier. Native rejected steps use zero; custom choices retain their multiplier.
    pub step_size: f64,
    /// Optional full line-search evidence. Its completion flag is independent of step acceptance.
    pub line_search: Option<ScalarLineSearchResult>,
    /// True when a changed endpoint was retained. A custom search can select a worse scalar.
    pub step_accepted: bool,
    /// Bound projection replaced a non-descent direction with projected negative-gradient motion.
    pub descent_fallback: bool,
    /// Conjugacy coefficient, present only for conjugate gradients.
    pub conjugacy_coefficient: Option<f64>,
    /// A preceding conjugate direction failed the descent test and its recurrence restarted.
    pub restarted: bool,
    /// Dense inverse Hessian used by quasi-Newton, when derivative diagnostics are enabled.
    pub inverse_hessian: Option<Array2<f64>>,
    /// Hessian used by modified Newton, when derivative diagnostics are enabled.
    pub hessian: Option<Array2<f64>>,
    /// Secant curvature considered by quasi-Newton after its first step.
    pub curvature: Option<f64>,
    /// Dense secant-update decision, absent when no prior pair exists.
    pub update_applied: Option<bool>,
    /// A non-descent dense inverse-Hessian direction reset its matrix to identity.
    pub reset_to_identity: bool,
    /// Hessian checking or a failed linear solve selected negative-gradient motion.
    pub used_gradient_fallback: bool,
    /// Hessian positive-definiteness result, absent when that check was disabled or unused.
    pub hessian_positive_definite: Option<bool>,
    /// Stationarity measure at the retained point, absent when it has no calculated gradient.
    pub projected_gradient_norm: Option<f64>,
    /// Cumulative invoked model and derivative work after this attempt.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since this call began.
    pub elapsed_seconds: f64,
}

/// Return a finite box-local endpoint with independent progress and stationarity evidence.
///
/// `Converged` requires the stable projected-gradient test. `Stalled` means a progress rule fired
/// while that test still failed. `feasible` covers the supplied inclusive box only.
#[derive(Clone, Debug)]
pub struct GradientOptimizationResult {
    /// Direction method used by this run.
    pub method: GradientMethod,
    /// Finite retained design inside the box.
    pub point: Array1<f64>,
    /// Scalar at the retained point, absent only after a zero-budget initial stop.
    pub objective_value: Option<f64>,
    /// Validated starting design.
    pub initial_point: Array1<f64>,
    /// Starting scalar, absent when no initial objective call was possible.
    pub initial_objective_value: Option<f64>,
    /// Ordinary termination reason, independent of diagnostic retention.
    pub status: OptimizationStatus,
    /// True only after verified projected stationarity and box feasibility.
    pub success: bool,
    /// Inclusive box feasibility of the retained design.
    pub feasible: bool,
    /// Human-readable numerical termination evidence.
    pub message: String,
    /// Attempted line searches, including an unsuccessful or budget-interrupted search.
    pub n_iterations: usize,
    /// Invoked objective calls and attempted derivative/subproblem work.
    pub counts: EvaluationCounts,
    /// Final stationarity norm when a gradient is available at the retained point.
    pub projected_gradient_norm: Option<f64>,
    /// Total wall-clock seconds, including user callback time.
    pub elapsed_seconds: f64,
    /// Optional selected iteration records.
    pub history: Vec<GradientIteration>,
}

/// Minimize one finite bounded scalar with projected steepest-descent directions.
///
/// Supply a mutable objective, finite bounded starting vector, options, and optional callbacks.
/// Return a retained endpoint, counts, stationarity evidence, and optional diagnostic transitions.
/// Negative-gradient motion gives greatest first-order decrease per unit Euclidean displacement.
/// The default golden-section search assumes a locally unimodal line scalar.
/// A small objective change requests a gradient check; it cannot alone certify convergence.
pub fn steepest_descent(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    options: &LocalOptions,
    callbacks: GradientCallbacks<'_>,
) -> Result<GradientOptimizationResult> {
    local_solve(
        GradientMethod::SteepestDescent,
        objective,
        initial_point,
        bounds,
        options,
        callbacks,
        None,
        None,
        None,
        None,
    )
}

/// Minimize one finite bounded scalar with nonlinear conjugate-gradient directions.
///
/// Inputs and outputs follow `steepest_descent`. An optional mutable coefficient callback
/// replaces Fletcher-Reeves and must return a finite scalar from current and previous gradients.
/// The recurrence keeps the preceding projected direction before optional line normalization.
/// A non-descent recurrence restarts with zero coefficient and negative-gradient motion.
pub fn conjugate_gradient(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    options: &LocalOptions,
    callbacks: GradientCallbacks<'_>,
    coefficient: Option<&mut ConjugacyCoefficientCallback<'_>>,
) -> Result<GradientOptimizationResult> {
    local_solve(
        GradientMethod::ConjugateGradient,
        objective,
        initial_point,
        bounds,
        options,
        callbacks,
        None,
        None,
        coefficient,
        None,
    )
}

/// Return a guarded Fletcher-Reeves coefficient from matching finite nonempty gradients.
///
/// Return the squared current norm divided by the squared previous norm.
/// Return zero when the denominator is at most machine epsilon or the ratio is nonfinite.
/// On a quadratic with exact line searches, this coefficient makes successive directions conjugate.
pub fn fletcher_reeves_coefficient(
    current: ArrayView1<'_, f64>,
    previous: ArrayView1<'_, f64>,
) -> Result<f64> {
    if current.is_empty()
        || current.len() != previous.len()
        || current
            .iter()
            .chain(previous.iter())
            .any(|x| !x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "conjugacy gradients must have matching nonempty finite dimensions".into(),
        ));
    }
    let denominator = previous.dot(&previous);
    if denominator <= f64::EPSILON || !denominator.is_finite() {
        return Ok(0.0);
    }
    let coefficient = current.dot(&current) / denominator;
    Ok(if coefficient.is_finite() {
        coefficient
    } else {
        0.0
    })
}

/// Minimize one finite bounded scalar with a guarded dense inverse-curvature approximation.
///
/// Inputs and outputs follow `steepest_descent`. Start from an identity inverse Hessian.
/// Use the Broyden-Fletcher-Goldfarb-Shanno (BFGS) inverse secant update.
/// Each admitted secant pair updates that matrix in quadratic storage and work.
/// Positive relative curvature protects the inverse update. Non-descent directions reset identity.
/// This method keeps a dense matrix; use limited-memory BFGS when variable count makes that costly.
pub fn quasi_newton(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    options: &LocalOptions,
    callbacks: GradientCallbacks<'_>,
) -> Result<GradientOptimizationResult> {
    local_solve(
        GradientMethod::QuasiNewton,
        objective,
        initial_point,
        bounds,
        options,
        callbacks,
        None,
        None,
        None,
        None,
    )
}

/// Minimize one finite bounded scalar with checked Newton systems and projected gradient safeguards.
///
/// Shared inputs and outputs follow `steepest_descent`. Supply an optional mutable symmetric Hessian;
/// otherwise use bounded numerical second derivatives. Newton solves `H*d = -g`.
/// A positive-definite Hessian makes the local quadratic model convex.
/// Failed definiteness checks or singular solves can select negative-gradient motion.
/// A later projected-descent check also protects against unsuitable indefinite Newton directions.
pub fn modified_newton(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    options: &ModifiedNewtonOptions,
    callbacks: GradientCallbacks<'_>,
    hessian: Option<&mut dyn Hessian>,
) -> Result<GradientOptimizationResult> {
    local_solve(
        GradientMethod::ModifiedNewton,
        objective,
        initial_point,
        bounds,
        &options.local,
        callbacks,
        Some(options),
        hessian,
        None,
        None,
    )
}

/// Minimize a finite bounded scalar with steepest descent and a mutable custom line search.
///
/// Inputs and result follow `steepest_descent`; `line_search` replaces the configured native policy.
/// Its selected finite feasible multiplier is used even when its completion flag is false.
/// The endpoint is independently evaluated. A custom choice can increase the scalar.
/// Callback probes and endpoint verification share the objective budget.
pub fn steepest_descent_with_line_search(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    options: &LocalOptions,
    callbacks: GradientCallbacks<'_>,
    line_search: &mut dyn LineSearch,
) -> Result<GradientOptimizationResult> {
    local_solve(
        GradientMethod::SteepestDescent,
        objective,
        initial_point,
        bounds,
        options,
        callbacks,
        None,
        None,
        None,
        Some(line_search),
    )
}

/// Minimize a finite bounded scalar with conjugate gradients and a mutable custom line search.
///
/// Inputs and result follow `conjugate_gradient`. Custom selection follows
/// `steepest_descent_with_line_search`, including independent endpoint verification and exact budgets.
pub fn conjugate_gradient_with_line_search(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    options: &LocalOptions,
    callbacks: GradientCallbacks<'_>,
    coefficient: Option<&mut ConjugacyCoefficientCallback<'_>>,
    line_search: &mut dyn LineSearch,
) -> Result<GradientOptimizationResult> {
    local_solve(
        GradientMethod::ConjugateGradient,
        objective,
        initial_point,
        bounds,
        options,
        callbacks,
        None,
        None,
        coefficient,
        Some(line_search),
    )
}

/// Minimize a finite bounded scalar with dense inverse BFGS and a mutable custom line search.
///
/// Inputs and result follow `quasi_newton`. Custom selection follows
/// `steepest_descent_with_line_search`. The curvature guard also applies after a non-improving custom step.
pub fn quasi_newton_with_line_search(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    options: &LocalOptions,
    callbacks: GradientCallbacks<'_>,
    line_search: &mut dyn LineSearch,
) -> Result<GradientOptimizationResult> {
    local_solve(
        GradientMethod::QuasiNewton,
        objective,
        initial_point,
        bounds,
        options,
        callbacks,
        None,
        None,
        None,
        Some(line_search),
    )
}

/// Minimize a finite bounded scalar with checked Newton directions and a mutable custom line search.
///
/// Inputs and result follow `modified_newton`. Custom selection follows
/// `steepest_descent_with_line_search`; gradient and Hessian safeguards remain active.
pub fn modified_newton_with_line_search(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    options: &ModifiedNewtonOptions,
    callbacks: GradientCallbacks<'_>,
    hessian: Option<&mut dyn Hessian>,
    line_search: &mut dyn LineSearch,
) -> Result<GradientOptimizationResult> {
    local_solve(
        GradientMethod::ModifiedNewton,
        objective,
        initial_point,
        bounds,
        &options.local,
        callbacks,
        Some(options),
        hessian,
        None,
        Some(line_search),
    )
}

/// Execute the shared bounded search and evidence flow while keeping each direction formula visible.
#[allow(clippy::too_many_arguments)]
fn local_solve(
    method: GradientMethod,
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &DesignBox,
    options: &LocalOptions,
    mut callbacks: GradientCallbacks<'_>,
    newton: Option<&ModifiedNewtonOptions>,
    mut hessian_callback: Option<&mut dyn Hessian>,
    mut coefficient_callback: Option<&mut ConjugacyCoefficientCallback<'_>>,
    mut line_search_callback: Option<&mut dyn LineSearch>,
) -> Result<GradientOptimizationResult> {
    let start = Instant::now();
    options.validate()?;
    validate_point(initial_point, bounds)?;
    let mut current = initial_point.to_owned();
    let mut calls = CountedObjective {
        objective,
        limit: options.max_evaluations,
        counts: EvaluationCounts::default(),
    };
    let initial_value = calls.evaluate(&current)?;
    let mut value = initial_value;
    let mut norm = None;
    let mut previous_point: Option<Array1<f64>> = None;
    let mut previous_gradient: Option<Array1<f64>> = None;
    let mut previous_direction: Option<Array1<f64>> = None;
    let mut inverse = if method == GradientMethod::QuasiNewton {
        Some(Array2::eye(current.len()))
    } else {
        None
    };
    let mut history = Vec::new();
    let mut n_iterations = 0;
    let mut status = if value.is_some() {
        OptimizationStatus::MaxIterations
    } else {
        OptimizationStatus::MaxEvaluations
    };
    let mut message = "Maximum local iterations reached without a stationarity certificate.";
    let diagnostics = options.retain_history || callbacks.progress.is_some();

    for iteration in 1..=options.max_iterations {
        let Some(current_value) = value else { break };
        let Some(gradient) = calculate_gradient(
            &mut calls,
            &current,
            current_value,
            bounds,
            options.gradient_step,
            &mut callbacks.gradient,
        )?
        else {
            status = OptimizationStatus::MaxEvaluations;
            break;
        };
        norm = Some(projected_gradient_norm(&current, &gradient, bounds));
        if norm.is_some_and(|measure| measure <= options.gradient_tolerance) {
            status = OptimizationStatus::Converged;
            message = "Stable projected gradient is within gradient_tolerance.";
            break;
        }
        let mut coefficient = None;
        let mut restarted = false;
        let mut curvature = None;
        let mut update = None;
        let mut reset = false;
        let mut used_gradient_fallback = false;
        let mut positive_definite = None;
        let mut hessian = None;
        let mut direction = match method {
            GradientMethod::SteepestDescent => -&gradient,
            GradientMethod::ConjugateGradient => {
                let mut beta = if let Some(previous) = &previous_gradient {
                    match coefficient_callback.as_mut() {
                        Some(callback) => callback(gradient.view(), previous.view())?,
                        None => fletcher_reeves_coefficient(gradient.view(), previous.view())?,
                    }
                } else {
                    0.0
                };
                if !beta.is_finite() {
                    return Err(DesignOptError::Evaluation(
                        "conjugacy callback must return a finite coefficient".into(),
                    ));
                }
                let mut candidate = previous_direction
                    .as_ref()
                    .map_or_else(|| -&gradient, |previous| -&gradient + &(previous * beta));
                if !is_descent(&candidate, &gradient) {
                    restarted = previous_direction.is_some();
                    beta = 0.0;
                    candidate = -&gradient;
                }
                coefficient = Some(beta);
                candidate
            }
            GradientMethod::QuasiNewton => {
                let matrix = inverse.as_mut().expect("quasi-Newton matrix exists");
                if let (Some(old_point), Some(old_gradient)) = (&previous_point, &previous_gradient)
                {
                    let step = &current - old_point;
                    let change = &gradient - old_gradient;
                    curvature = Some(step.dot(&change));
                    if step.iter().chain(change.iter()).all(|x| x.is_finite()) {
                        let (updated, applied) = bfgs_inverse_update(
                            matrix,
                            step.view(),
                            change.view(),
                            options.curvature_tolerance,
                        )?;
                        *matrix = updated;
                        update = Some(applied);
                    } else {
                        update = Some(false);
                    }
                }
                let mut candidate = -matrix.dot(&gradient);
                if !is_descent(&candidate, &gradient) {
                    *matrix = Array2::eye(current.len());
                    candidate = -&gradient;
                    reset = true;
                }
                candidate
            }
            GradientMethod::ModifiedNewton => {
                let settings = newton.expect("Newton controls exist");
                let Some(matrix) = calculate_hessian(
                    &mut calls,
                    &current,
                    current_value,
                    bounds,
                    options.hessian_step,
                    &mut hessian_callback,
                )?
                else {
                    status = OptimizationStatus::MaxEvaluations;
                    break;
                };
                let dense = DMatrix::from_fn(current.len(), current.len(), |i, j| matrix[(i, j)]);
                let pd = if settings.check_positive_definite {
                    Some(dense.clone().cholesky().is_some())
                } else {
                    None
                };
                positive_definite = pd;
                let candidate = if pd == Some(false) && settings.gradient_fallback {
                    used_gradient_fallback = true;
                    -&gradient
                } else {
                    calls.counts.subproblems += 1;
                    match dense.lu().solve(&DVector::from_iterator(
                        current.len(),
                        gradient.iter().map(|g| -g),
                    )) {
                        Some(solution) if solution.iter().all(|x| x.is_finite()) => {
                            Array1::from_iter(solution.iter().copied())
                        }
                        _ => {
                            used_gradient_fallback = true;
                            -&gradient
                        }
                    }
                };
                hessian = Some(matrix);
                candidate
            }
        };

        project_direction(&mut direction, &current, bounds);
        let descent_fallback = !is_descent(&direction, &gradient);
        if descent_fallback {
            direction = -&gradient;
            project_direction(&mut direction, &current, bounds);
        }
        if !is_descent(&direction, &gradient) {
            status = OptimizationStatus::NoFeasibleStep;
            message = "Only rounding-scale bounded motion remains before verified stationarity.";
            break;
        }
        let recurrence_direction = direction.clone();
        if options.normalize_direction {
            normalize_direction(&mut direction);
        }
        let maximum = maximum_step(&current, &direction, bounds);
        let domain = LineDomain {
            start: &current,
            direction: &direction,
            maximum_step: maximum,
            bounds: Some(bounds),
        };
        let custom_selection = line_search_callback.is_some();
        let mut search = match line_search_callback.as_mut() {
            Some(callback) => custom_search_counted(
                &mut calls,
                &domain,
                *callback,
                current_value,
                diagnostics && options.retain_line_search,
            )?,
            None => search_counted(
                &mut calls,
                &domain,
                &gradient,
                &options.line_search,
                current_value,
                diagnostics && options.retain_line_search,
            )?,
        };
        let mut selected_point = search.point.clone();
        let mut selected_value = search.objective_value;
        if selected_value.is_none() {
            selected_value = calls.evaluate(&selected_point)?;
            if let Some(verified_value) = selected_value {
                if custom_selection {
                    search.objective_value = Some(verified_value);
                    if verified_value < search.best_objective_value {
                        search.best_objective_value = verified_value;
                        search.best_point = selected_point.clone();
                        search.best_step_size = search.step_size;
                    }
                }
            } else {
                search.budget_exhausted = true;
                selected_point = search.best_point.clone();
                selected_value = Some(search.best_objective_value);
            }
        }
        let mut next_value = selected_value.expect("retained scalar is available");
        let unchanged_proposal = selected_point == current
            && (search.step_size > 0.0 || (custom_selection && search.converged));
        let accepted =
            selected_point != current && (custom_selection || next_value < current_value);
        let mut selected_step = search.step_size;
        if search.budget_exhausted && selected_point == search.best_point {
            selected_step = search.best_step_size;
        }
        if !accepted {
            selected_point = current.clone();
            next_value = current_value;
            if !custom_selection {
                selected_step = 0.0;
            }
        }
        let progress_stop = callbacks.convergence.as_mut().map_or_else(
            || (current_value - next_value).abs() <= options.objective_tolerance,
            |callback| callback(current_value, next_value, iteration),
        );
        let mut budget = search.budget_exhausted;
        norm = if accepted { None } else { norm };
        let mut stationary = false;
        if accepted && progress_stop && !budget {
            match calculate_gradient(
                &mut calls,
                &selected_point,
                next_value,
                bounds,
                options.gradient_step,
                &mut callbacks.gradient,
            )? {
                Some(final_gradient) => {
                    let measure = projected_gradient_norm(&selected_point, &final_gradient, bounds);
                    norm = Some(measure);
                    stationary = measure <= options.gradient_tolerance;
                }
                None => budget = true,
            }
        }
        n_iterations = iteration;
        let record = GradientIteration {
            iteration,
            starting_point: current.clone(),
            point: selected_point.clone(),
            objective_value: next_value,
            gradient: (diagnostics && options.retain_derivatives).then(|| gradient.clone()),
            search_direction: (diagnostics && options.retain_derivatives)
                .then(|| direction.clone()),
            step_size: selected_step,
            line_search: (diagnostics && options.retain_line_search).then_some(search),
            step_accepted: accepted,
            descent_fallback,
            conjugacy_coefficient: coefficient,
            restarted,
            inverse_hessian: if diagnostics && options.retain_derivatives {
                inverse.clone()
            } else {
                None
            },
            hessian: if diagnostics && options.retain_derivatives {
                hessian
            } else {
                None
            },
            curvature,
            update_applied: update,
            reset_to_identity: reset,
            used_gradient_fallback,
            hessian_positive_definite: positive_definite,
            projected_gradient_norm: norm,
            counts: calls.counts,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        let requested_stop = callbacks
            .progress
            .as_mut()
            .is_some_and(|callback| callback(&record));
        if options.retain_history {
            retain_record(&mut history, record, options);
        }
        previous_point = Some(current);
        previous_gradient = Some(gradient);
        previous_direction = Some(recurrence_direction);
        current = selected_point;
        value = Some(next_value);
        if budget {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        if requested_stop {
            status = OptimizationStatus::Stopped;
            message = "Stopped by progress callback without a convergence certificate.";
            break;
        }
        if !accepted {
            status = if unchanged_proposal {
                OptimizationStatus::NoRepresentableProgress
            } else {
                OptimizationStatus::NoFeasibleStep
            };
            message = if unchanged_proposal {
                "The selected nonstationary step cannot change the stored coordinates."
            } else {
                "Line search selected no usable feasible step before verified stationarity."
            };
            break;
        }
        if progress_stop {
            status = if stationary {
                OptimizationStatus::Converged
            } else {
                OptimizationStatus::Stalled
            };
            message = if stationary {
                "Progress stop met and stable projected gradient is within tolerance."
            } else {
                "Progress stop met, but the stable projected gradient still exceeds tolerance."
            };
            break;
        }
    }
    if status == OptimizationStatus::MaxEvaluations {
        message = "Objective-call budget exhausted without exceeding its hard cap.";
    }
    let feasible = box_feasible(current.view(), bounds);
    Ok(GradientOptimizationResult {
        method,
        point: current,
        objective_value: value,
        initial_point: initial_point.to_owned(),
        initial_objective_value: initial_value,
        status,
        success: status == OptimizationStatus::Converged && feasible,
        feasible,
        message: message.into(),
        n_iterations,
        counts: calls.counts,
        projected_gradient_norm: norm,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history,
    })
}

/// Keep first, stride-aligned, and latest local records, then apply the recent-record cap.
fn retain_record(
    history: &mut Vec<GradientIteration>,
    record: GradientIteration,
    options: &LocalOptions,
) {
    if history
        .last()
        .is_some_and(|last| last.iteration != 1 && last.iteration % options.history_stride != 0)
    {
        history.pop();
    }
    history.push(record);
    if let Some(limit) = options.history_limit
        && history.len() > limit
    {
        history.drain(..history.len() - limit);
    }
}
