//! Truncated Newton minimization of a smooth scalar merit inside a box.
//!
//! Newton's equation `H d = -g` locates a stationary step of the local quadratic model.
//! The merit must have two derivatives. They include any configured constraint terms.
//! Each solve holds fixed variables and variables whose negative gradient points outside the box.
//! Conjugate gradients (CG) solve the remaining equations using Hessian-vector products.
//! The method stores vectors and never forms a dense Hessian.
//!
//! A forcing term sets the target residual relative to its starting norm.
//! Loose targets save products far from a solution. Tightening them near a solution can recover
//! fast convergence when the free Hessian is positive definite and the line search accepts full
//! steps (Dembo, Eisenstat and Steihaug, 1982). On nonpositive curvature, CG returns its previous
//! step. A projected step without descent gives way to the projected negative gradient.
//!
//! The line search stops at the first bound. A projected-gradient test checks the start and
//! each accepted design. This test can pass at a saddle before any curvature test runs.
//! It certifies stationarity of the merit in the box only.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result, StencilDerivativeResult};
use ndarray::{Array1, ArrayView1};

use crate::constrained::{
    CoreOutcome, MeritRecords, NonlinearConstraints, minimize_merit_with_records,
};
use crate::differentiation::{
    CoordinateControl, DEFAULT_GRADIENT_STEP, DerivativeControls, FirstDerivativeStencil,
    HessianVectorDifference, HessianVectorFunction, RecordedDerivative, bounded_step_point,
    calculate_gradient, hessian_vector_product, is_descent, maximum_step, project_direction,
    projected_gradient, validate_domain, validate_evaluation_batch_size,
    validate_first_derivative_points,
};
use crate::evaluation::CountedObjective;
use crate::line_search::{
    LineDomain, LineSearch, LineSearchOptions, ScalarLineSearchResult, custom_search_counted,
    golden_section_counted, search_counted,
};
use crate::merit::merit_record;
use crate::results::retain_record;
use crate::{
    EvaluationCounts, EvaluationOptions, Gradient, Objective, ObjectiveEvaluation,
    ObservationWitness, OptimizationStatus, PointBounds, QualificationEvidence, qualify_result,
};

/// Choose the relative residual target for projected-gradient Euclidean norm `p`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TruncatedNewtonForcing {
    /// Use `min(0.5, sqrt(p))`.
    #[default]
    Superlinear,
    /// Use `min(0.5, p)`.
    Quadratic,
    /// Use `0.5` throughout.
    Constant,
}

impl TruncatedNewtonForcing {
    /// All choices in declaration order.
    pub const ALL: [Self; 3] = [Self::Superlinear, Self::Quadratic, Self::Constant];

    /// Return the shared name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Superlinear => "superlinear",
            Self::Quadratic => "quadratic",
            Self::Constant => "constant",
        }
    }

    /// Parse the shared name, or return `None` for an unknown name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(TruncatedNewtonForcing);

/// Scale the CG residual before each direction update.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TruncatedNewtonPreconditioner {
    /// Keep the original residual.
    #[default]
    None,
    /// Divide by each absolute Hessian diagonal entry. Replace zero entries by one.
    Diagonal,
}

impl TruncatedNewtonPreconditioner {
    /// All choices in declaration order.
    pub const ALL: [Self; 2] = [Self::None, Self::Diagonal];

    /// Return the shared name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Diagonal => "diagonal",
        }
    }

    /// Parse the shared name, or return `None` for an unknown name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(TruncatedNewtonPreconditioner);

/// Explain why the inner CG solve stopped.
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TruncatedNewtonInnerExit {
    /// The residual met its target.
    Residual,
    /// The direction had nonpositive curvature.
    NegativeCurvature,
    /// CG reached its iteration limit.
    Limit,
}

impl TruncatedNewtonInnerExit {
    /// All choices in declaration order.
    pub const ALL: [Self; 3] = [Self::Residual, Self::NegativeCurvature, Self::Limit];

    /// Return the shared name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Residual => "residual",
            Self::NegativeCurvature => "negative_curvature",
            Self::Limit => "limit",
        }
    }

    /// Parse the shared name, or return `None` for an unknown name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(TruncatedNewtonInnerExit);

/// Configure the inner CG solves, line searches and diagnostics.
#[derive(Clone, Debug)]
pub struct TruncatedNewtonOptions {
    /// Maximum line searches. Zero evaluates only the start. Default is 100.
    pub max_iterations: usize,
    /// Positive cap on objective and constraint rows together. Default is no cap.
    pub max_evaluations: Option<usize>,
    /// Finite nonnegative relative stationarity tolerance. Default is `1e-6`.
    pub gradient_tolerance: f64,
    /// Relative CG target. Default is superlinear.
    /// A tighter target costs more products but can save line searches.
    pub forcing: TruncatedNewtonForcing,
    /// Positive CG iteration limit per solve. The default `None` uses the design dimension.
    /// A smaller limit saves products but can require more line searches.
    pub max_inner_iterations: Option<usize>,
    /// Residual scaling. Default is none. Diagonal scaling can save CG iterations
    /// but costs one extra product per free variable in each solve.
    pub preconditioner: TruncatedNewtonPreconditioner,
    /// Default `None` uses the product callback if supplied, else one-sided gradient differences.
    /// An explicit scheme excludes the callback. Central differences can reduce truncation
    /// error at the cost of a second gradient probe.
    pub hessian_vector_difference: Option<HessianVectorDifference>,
    /// Finite positive step, scalar or per variable. Default is [`DEFAULT_GRADIENT_STEP`].
    pub gradient_step: CoordinateControl,
    /// Finite positive scale, scalar or per variable. Default is one.
    pub typical_x: CoordinateControl,
    /// Scale steps by `max(abs(x), typical_x)`. Default is true. False uses absolute steps.
    pub use_relative_step_size: bool,
    /// Gradient stencil. Default is central. Forward differences save probes but increase truncation error.
    pub first_derivative_stencil: FirstDerivativeStencil,
    /// At least two distinct integer offsets. Excludes the forward stencil. Default is no override.
    pub gradient_relative_points: Option<Array1<f64>>,
    /// Positive probe batch limit. Default is one. `None` sends all rows together.
    pub evaluation_batch_size: Option<usize>,
    /// Built-in search when no custom search is supplied. Default is Armijo backtracking.
    pub line_search: LineSearchOptions,
    /// Keep gradients and directions. Default is true.
    pub retain_derivatives: bool,
    /// Keep finite-difference records of starting gradients. Default is false.
    pub retain_derivative_records: bool,
    /// Keep line-search results. Default is true.
    pub retain_line_search: bool,
    /// Keep merit decompositions at accepted designs. Default is true.
    pub retain_evaluations: bool,
    /// Positive record spacing. The first and latest also survive thinning. Default is one.
    pub history_stride: usize,
    /// Positive cap on the latest records after thinning. Default is no cap.
    pub history_limit: Option<usize>,
}

impl Default for TruncatedNewtonOptions {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            max_evaluations: None,
            gradient_tolerance: 1e-6,
            forcing: TruncatedNewtonForcing::Superlinear,
            max_inner_iterations: None,
            preconditioner: TruncatedNewtonPreconditioner::None,
            hessian_vector_difference: None,
            gradient_step: DEFAULT_GRADIENT_STEP.into(),
            typical_x: 1.0.into(),
            use_relative_step_size: true,
            first_derivative_stencil: FirstDerivativeStencil::Central,
            gradient_relative_points: None,
            evaluation_batch_size: Some(1),
            line_search: LineSearchOptions::Armijo(Default::default()),
            retain_derivatives: true,
            retain_derivative_records: false,
            retain_line_search: true,
            retain_evaluations: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl TruncatedNewtonOptions {
    /// Check the option domains and stencil compatibility before model work.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid controls or conflicting gradient stencils.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("max_evaluations", self.max_evaluations),
            ("max_inner_iterations", self.max_inner_iterations),
            ("history_stride", Some(self.history_stride)),
            ("history_limit", self.history_limit),
        ] {
            if value == Some(0) {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be positive"
                )));
            }
        }
        if !self.gradient_tolerance.is_finite() || self.gradient_tolerance < 0. {
            return Err(DesignOptError::InvalidInput(
                "gradient_tolerance must be finite and nonnegative".into(),
            ));
        }
        self.gradient_step.validate("gradient_step")?;
        self.typical_x.validate("typical_x")?;
        validate_evaluation_batch_size(self.evaluation_batch_size)?;
        validate_first_derivative_points(
            self.gradient_relative_points.as_ref(),
            "gradient_relative_points",
            self.first_derivative_stencil,
        )?;
        self.line_search.validate()
    }
}

/// One completed search, including a rejected search.
#[derive(Clone, Debug, serde::Serialize)]
pub struct TruncatedNewtonIteration {
    /// One-based search index.
    pub iteration: usize,
    /// Design before the search.
    pub starting_point: Array1<f64>,
    /// Retained design after the search.
    pub point: Array1<f64>,
    /// Scalar merit at the retained design.
    pub objective_value: f64,
    /// Optional decomposition of this merit.
    pub evaluation: Option<ObjectiveEvaluation>,
    /// Starting gradient when retained.
    pub gradient: Option<Array1<f64>>,
    /// Optional finite-difference record of the starting gradient.
    pub gradient_record: Option<StencilDerivativeResult>,
    /// Projected direction when retained.
    pub search_direction: Option<Array1<f64>>,
    /// Accepted multiplier, or zero after rejection.
    pub step_size: f64,
    /// Search evidence when retained.
    pub line_search: Option<ScalarLineSearchResult>,
    /// True if the projected negative gradient replaced the Newton direction.
    pub descent_fallback: bool,
    /// CG passes, including a pass that detected nonpositive curvature.
    pub inner_iterations: usize,
    /// Reason for ending CG.
    pub inner_exit: TruncatedNewtonInnerExit,
    /// Completed products in this solve, including the preconditioner.
    pub hessian_vector_products: usize,
    /// Cumulative work through the search.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since the solve started.
    pub elapsed_seconds: f64,
}

/// Return true to stop after any completed search, before rejection or stationarity tests.
pub type TruncatedNewtonProgressCallback<'a> = dyn FnMut(&TruncatedNewtonIteration) -> bool + 'a;

/// Return the retained design, stationarity evidence and completed searches.
#[derive(Clone, Debug, serde::Serialize)]
pub struct TruncatedNewtonResult {
    /// Last accepted design or the start.
    pub point: Array1<f64>,
    /// Merit at the returned design, absent if the budget denied the start.
    pub objective_value: Option<f64>,
    /// Validated starting design.
    pub initial_point: Array1<f64>,
    /// Starting merit, absent if the budget denied the start.
    pub initial_objective_value: Option<f64>,
    /// Qualified stop. `Converged` requires `||pg||_inf <= gradient_tolerance * max(1, ||pg_initial||_inf)`
    /// for the projected gradient `pg`. A nonfinite current merit gives `NoFiniteCandidate`.
    pub status: OptimizationStatus,
    /// Solver stop before budget qualification.
    pub solver_status: OptimizationStatus,
    /// True only at a feasible design that passed the projected-gradient test.
    pub success: bool,
    /// Box and optional residual verdict, absent if unavailable.
    pub feasible: Option<bool>,
    /// Largest raw constraint violation, absent without evidence.
    pub constraint_violation: Option<f64>,
    /// Explanation of the stop.
    pub message: String,
    /// Completed searches, including rejected searches.
    pub n_iterations: usize,
    /// Rows, batches, gradient calls, attempted CG solves and completed products.
    pub counts: EvaluationCounts,
    /// Projected-gradient infinity norm, absent when the final test did not run.
    pub projected_gradient_norm: Option<f64>,
    /// Total wall-clock seconds.
    pub elapsed_seconds: f64,
    /// Selected searches in execution order.
    pub history: Vec<TruncatedNewtonIteration>,
}

/// Minimize a smooth scalar inside a box from one finite design.
///
/// A gradient callback replaces bound-aware differences. A symmetric Hessian-vector callback
/// replaces gradient differences. Differencing numerical gradients can amplify rounding error.
/// A custom search replaces the built-in search. Progress sees every completed search.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, incompatible callbacks or a start outside the box.
/// Returns `Numerical` for unusable probes or CG arithmetic outside the finite range.
/// Callback errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_point::{PointBounds, truncated_newton::truncated_newton};
/// use ndarray::{ArrayView1, array};
/// let bounds = PointBounds::new(array![-1.], array![1.])?;
/// let result = truncated_newton(
///     &mut |x: ArrayView1<'_, f64>| Ok((x[0] - 2.).powi(2)),
///     array![0.].view(), &bounds, &Default::default(),
///     Some(&mut |x: ArrayView1<'_, f64>| Ok(array![2. * (x[0] - 2.)])),
///     Some(&mut |_, v| Ok(&v * 2.)), None, None,
/// )?;
/// assert!(result.success);
/// assert_eq!(result.point, array![1.]);
/// assert_eq!(result.counts.hessian_vector_products, 1);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
#[allow(clippy::too_many_arguments)]
pub fn truncated_newton(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &TruncatedNewtonOptions,
    gradient_callback: Option<&mut dyn Gradient>,
    hessian_vector_function: Option<&mut HessianVectorFunction<'_>>,
    line_search: Option<&mut dyn LineSearch>,
    progress: Option<&mut TruncatedNewtonProgressCallback<'_>>,
) -> Result<TruncatedNewtonResult> {
    truncated_newton_with_budget(
        objective,
        initial_point,
        bounds,
        None,
        options,
        &EvaluationOptions::default(),
        gradient_callback,
        hessian_vector_function,
        line_search,
        progress,
        None,
    )
}

/// Minimize the scalar merit and qualify the returned design against nonlinear residuals.
///
/// Inputs follow [`truncated_newton()`]. The derivatives must include the terms of `evaluation`.
/// The returned objective values are merits. Feasibility uses the tolerances of `constraints`.
/// The row cap includes both physical callbacks.
///
/// # Errors
///
/// In addition to [`truncated_newton()`] errors, invalid policies, tolerances or missing
/// residuals give `InvalidInput`. An infinite merit at a difference probe gives `Evaluation`.
#[allow(clippy::too_many_arguments)]
pub fn truncated_newton_with_constraints(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &TruncatedNewtonOptions,
    evaluation: &EvaluationOptions,
    gradient_callback: Option<&mut dyn Gradient>,
    hessian_vector_function: Option<&mut HessianVectorFunction<'_>>,
    line_search: Option<&mut dyn LineSearch>,
    progress: Option<&mut TruncatedNewtonProgressCallback<'_>>,
) -> Result<TruncatedNewtonResult> {
    truncated_newton_with_budget(
        objective,
        initial_point,
        bounds,
        Some(constraints),
        options,
        evaluation,
        gradient_callback,
        hessian_vector_function,
        line_search,
        progress,
        None,
    )
}

/// Apply the remaining workflow budget after checking the solver's own positive cap.
#[allow(clippy::too_many_arguments)]
pub(crate) fn truncated_newton_with_budget(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: Option<&mut NonlinearConstraints<'_>>,
    options: &TruncatedNewtonOptions,
    evaluation: &EvaluationOptions,
    gradient_callback: Option<&mut dyn Gradient>,
    hessian_vector_function: Option<&mut HessianVectorFunction<'_>>,
    line_search: Option<&mut dyn LineSearch>,
    progress: Option<&mut TruncatedNewtonProgressCallback<'_>>,
    remaining: Option<usize>,
) -> Result<TruncatedNewtonResult> {
    let start = Instant::now();
    options.validate()?;
    validate_domain(initial_point, Some(bounds))?;
    if hessian_vector_function.is_some() && options.hessian_vector_difference.is_some() {
        return Err(DesignOptError::InvalidInput(
            "hessian_vector_difference conflicts with hessian_vector_function".into(),
        ));
    }
    let limit = options.max_evaluations.into_iter().chain(remaining).min();
    let latest = MeritRecords::default();
    let records = (constraints.is_some() && options.retain_evaluations).then_some(&latest);
    let run = |calls: &mut CountedObjective<'_>| {
        solve_counted(
            calls,
            initial_point,
            bounds,
            options,
            gradient_callback,
            hessian_vector_function,
            line_search,
            progress,
            records,
            start,
        )
    };
    let Some(constraints) = constraints else {
        return run(&mut CountedObjective::new(objective, limit));
    };
    let (mut result, qualified) = minimize_merit_with_records(
        objective,
        bounds,
        constraints,
        limit,
        evaluation,
        records,
        run,
        |result| CoreOutcome {
            point: result.point.clone(),
            evaluated: result.objective_value.is_some(),
            status: result.status,
            success: result.success,
        },
    )?;
    result.status = qualified.status;
    result.solver_status = qualified.solver_status;
    result.success = qualified.success;
    result.feasible = qualified.feasible;
    result.constraint_violation = qualified.constraint_violation;
    qualified.physical_counts(&mut result.counts);
    if let Some(message) = qualified.message {
        result.message = message.into();
    }
    result.elapsed_seconds = start.elapsed().as_secs_f64();
    Ok(result)
}

/// Solve the free Newton equations from a zero step. A denied product interrupts the solve.
fn newton_direction(
    projected: &Array1<f64>,
    blocked: &[bool],
    options: &TruncatedNewtonOptions,
    mut product: impl FnMut(&Array1<f64>) -> Result<Option<Array1<f64>>>,
) -> Result<Option<(Array1<f64>, usize, TruncatedNewtonInnerExit)>> {
    let norm = |v: &Array1<f64>| v.iter().fold(0.0_f64, |sum, &x| sum.hypot(x));
    let initial_norm = norm(projected);
    let eta = match options.forcing {
        TruncatedNewtonForcing::Superlinear => initial_norm.sqrt().min(0.5),
        TruncatedNewtonForcing::Quadratic => initial_norm.min(0.5),
        TruncatedNewtonForcing::Constant => 0.5,
    };
    let target = eta * initial_norm;
    if !target.is_finite() {
        return Err(DesignOptError::Numerical(
            "CG residual target exceeds the finite range".into(),
        ));
    }

    // Unit vectors reveal the free diagonal. Its magnitude keeps the scaling positive
    // even for an indefinite Hessian.
    let mut diagonal = Array1::ones(projected.len());
    if options.preconditioner == TruncatedNewtonPreconditioner::Diagonal {
        let mut basis = Array1::zeros(projected.len());
        for (i, &held) in blocked.iter().enumerate() {
            if !held {
                basis[i] = 1.;
                let Some(column) = product(&basis)? else {
                    return Ok(None);
                };
                if column[i] != 0. {
                    diagonal[i] = column[i].abs();
                }
                basis[i] = 0.;
            }
        }
    }

    let mut step = Array1::<f64>::zeros(projected.len());
    let mut residual = -projected;
    let mut direction = &residual / &diagonal;
    let mut energy = residual.dot(&direction);
    let limit = options.max_inner_iterations.unwrap_or(projected.len());
    for inner in 1..=limit {
        if !energy.is_finite() || energy <= 0. || direction.iter().any(|d| !d.is_finite()) {
            return Err(DesignOptError::Numerical(
                "The preconditioned residual lost its positive finite norm".into(),
            ));
        }
        let Some(mut image) = product(&direction)? else {
            return Ok(None);
        };
        // Hessian coupling can reintroduce a held coordinate in the product.
        for (entry, &held) in image.iter_mut().zip(blocked) {
            if held {
                *entry = 0.;
            }
        }
        let curvature = direction.dot(&image);
        if !curvature.is_finite() {
            return Err(DesignOptError::Numerical(
                "CG curvature exceeds the finite range".into(),
            ));
        }
        if curvature <= 0. {
            return Ok(Some((
                step,
                inner,
                TruncatedNewtonInnerExit::NegativeCurvature,
            )));
        }
        let alpha = energy / curvature;
        if !alpha.is_finite() || alpha == 0. {
            return Err(DesignOptError::Numerical(
                "CG step length is outside the floating-point range".into(),
            ));
        }
        step.scaled_add(alpha, &direction);
        residual.scaled_add(-alpha, &image);
        let residual_norm = norm(&residual);
        if !residual_norm.is_finite() || step.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::Numerical(
                "CG update exceeds the finite range".into(),
            ));
        }
        if residual_norm <= target {
            return Ok(Some((step, inner, TruncatedNewtonInnerExit::Residual)));
        }
        if inner == limit {
            break;
        }
        let scaled = &residual / &diagonal;
        let next_energy = residual.dot(&scaled);
        direction = scaled + (next_energy / energy) * direction;
        energy = next_energy;
    }
    Ok(Some((step, limit, TruncatedNewtonInnerExit::Limit)))
}

#[allow(clippy::too_many_arguments)]
fn solve_counted(
    calls: &mut CountedObjective<'_>,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &TruncatedNewtonOptions,
    mut gradient_callback: Option<&mut dyn Gradient>,
    mut hessian_vector_function: Option<&mut HessianVectorFunction<'_>>,
    mut line_search: Option<&mut dyn LineSearch>,
    mut progress: Option<&mut TruncatedNewtonProgressCallback<'_>>,
    records: Option<&MeritRecords>,
    start: Instant,
) -> Result<TruncatedNewtonResult> {
    let controls = DerivativeControls {
        step: &options.gradient_step,
        typical_x: &options.typical_x,
        use_relative_step_size: options.use_relative_step_size,
        relative_points: options.gradient_relative_points.as_ref(),
        evaluation_batch_size: options.evaluation_batch_size,
        retain_record: options.retain_derivative_records,
    };
    calls.counts.analytic_gradient = gradient_callback.as_ref().map(|_| 0);
    let mut gradient_at =
        |calls: &mut CountedObjective<'_>, point: &Array1<f64>, value: Option<f64>| -> Result<_> {
            // A Wolfe trial may evaluate a complete gradient sweep after its merit.
            // Keep the trial observation across these probes.
            if let Some(records) = records {
                records.skip_probes(true);
            }
            let computed = calculate_gradient(
                calls,
                point,
                value,
                bounds,
                &controls,
                options.first_derivative_stencil,
                &mut gradient_callback,
            )?;
            if let Some(records) = records {
                records.skip_probes(false);
            }
            // Analytic callbacks count on entry, numerical gradients only on completion.
            if computed.is_none() && gradient_callback.is_some() {
                calls.counts.gradient += 1;
            }
            Ok(computed)
        };
    let evaluation_at = |point: &Array1<f64>, value: f64| -> Result<Option<ObjectiveEvaluation>> {
        if !options.retain_evaluations {
            return Ok(None);
        }
        if let Some(records) = records {
            return Ok(records.take());
        }
        merit_record(
            point.view(),
            ArrayView1::from(std::slice::from_ref(&value)),
            None,
            &EvaluationOptions::default(),
            true,
        )
        .map(Some)
    };

    let mut point = initial_point.to_owned();
    let initial_objective_value = calls.evaluate(initial_point)?;
    let mut value = initial_objective_value;
    let mut evaluation = match value {
        Some(value) => evaluation_at(&point, value)?,
        None => None,
    };
    let mut accepted_gradient: Option<RecordedDerivative<Array1<f64>>> = None;
    let mut projected_gradient_norm = None;
    let mut scale = 1.;
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let status = loop {
        let Some(current_value) = value else {
            break OptimizationStatus::MaxEvaluations;
        };
        if options.max_iterations == 0 {
            break OptimizationStatus::MaxIterations;
        }
        if !current_value.is_finite() {
            break OptimizationStatus::NoFiniteCandidate;
        }

        // Check the start and every accepted design, including the last permitted step.
        let computed = match accepted_gradient.take() {
            Some(known) => known,
            None => {
                let Some(computed) = gradient_at(calls, &point, value)? else {
                    break OptimizationStatus::MaxEvaluations;
                };
                computed
            }
        };
        let gradient = computed.value;
        let (projected, mut blocked) = projected_gradient(&point, &gradient, bounds);
        let norm = projected
            .iter()
            .fold(0.0_f64, |largest, x| largest.max(x.abs()));
        projected_gradient_norm = Some(norm);
        if n_iterations == 0 {
            scale = norm.max(1.);
        }
        if options.gradient_tolerance >= 1. || norm <= options.gradient_tolerance * scale {
            break OptimizationStatus::Converged;
        }
        if n_iterations == options.max_iterations {
            break OptimizationStatus::MaxIterations;
        }

        // Equal bounds hold even zero-gradient components against Hessian coupling.
        for (i, held) in blocked.iter_mut().enumerate() {
            *held |= bounds.lower()[i] == bounds.upper()[i];
        }
        calls.counts.subproblems += 1;
        let before = calls.counts.hessian_vector_products;
        let solution = newton_direction(&projected, &blocked, options, |vector| {
            let mut denied = false;
            let mut probe = |x: ArrayView1<'_, f64>| {
                let Some(computed) = gradient_at(calls, &x.to_owned(), None)? else {
                    denied = true;
                    return Err(DesignOptError::Evaluation(
                        "Gradient probe exceeded the row budget".into(),
                    ));
                };
                Ok(computed.value)
            };
            let difference = hessian_vector_function.is_none();
            let product = hessian_vector_product(
                point.view(),
                vector.view(),
                hessian_vector_function.as_deref_mut(),
                difference.then_some(&mut probe as &mut dyn Gradient),
                difference.then_some(gradient.view()),
                Some(bounds),
                options.hessian_vector_difference.unwrap_or_default(),
            );
            if denied {
                return Ok(None);
            }
            let product = product?;
            calls.counts.hessian_vector_products += usize::from(vector.iter().any(|&v| v != 0.));
            Ok(Some(product))
        })?;
        let Some((mut direction, inner_iterations, inner_exit)) = solution else {
            break OptimizationStatus::MaxEvaluations;
        };

        project_direction(&mut direction, &point, bounds);
        let descent_fallback = !is_descent(&direction, &gradient);
        if descent_fallback {
            direction = -projected;
        }
        let slope = gradient.dot(&direction);
        if !slope.is_finite() {
            return Err(DesignOptError::Numerical(
                "Search slope exceeds the finite range".into(),
            ));
        }
        let domain = LineDomain {
            start: &point,
            direction: &direction,
            maximum_step: maximum_step(&point, &direction, bounds),
            bounds: Some(bounds),
            snap_faces: true,
        };
        let search = match (line_search.as_deref_mut(), &options.line_search) {
            (Some(callback), _) => custom_search_counted(
                calls,
                &domain,
                callback,
                current_value,
                options.retain_line_search,
                slope,
                &mut gradient_at,
                &mut accepted_gradient,
            )?,
            // The final sample supplies both the value and the retained merit decomposition.
            (None, LineSearchOptions::GoldenSection(settings)) => golden_section_counted(
                calls,
                &domain,
                settings,
                current_value,
                options.retain_line_search,
                false,
            )?,
            (None, settings) => search_counted(
                calls,
                &domain,
                &gradient,
                settings,
                current_value,
                options.retain_line_search,
                &mut gradient_at,
                &mut accepted_gradient,
            )?,
        };
        if search.budget_exhausted {
            break OptimizationStatus::MaxEvaluations;
        }
        let accepted = search.converged;
        let step_size = if accepted { search.step_size } else { 0. };
        let endpoint = bounded_step_point(&point, step_size, &direction, bounds);
        let unchanged = endpoint == point;
        if !unchanged {
            // A custom search can return a step it never evaluated, or miss a snapped face.
            let observed = search.objective_value.filter(|_| endpoint == search.point);
            let accepted_value = match observed {
                Some(observed) => observed,
                None => {
                    accepted_gradient = None;
                    let Some(observed) = calls.evaluate(endpoint.view())? else {
                        break OptimizationStatus::MaxEvaluations;
                    };
                    observed
                }
            };
            value = Some(accepted_value);
            evaluation = evaluation_at(&endpoint, accepted_value)?;
            projected_gradient_norm = None;
        }
        n_iterations += 1;
        let record = TruncatedNewtonIteration {
            iteration: n_iterations,
            starting_point: point,
            point: endpoint.clone(),
            objective_value: value.expect("completed search has an observation"),
            evaluation: evaluation.clone(),
            gradient: options.retain_derivatives.then_some(gradient),
            gradient_record: computed.record,
            search_direction: options.retain_derivatives.then_some(direction),
            step_size,
            line_search: options.retain_line_search.then_some(search),
            descent_fallback,
            inner_iterations,
            inner_exit,
            hessian_vector_products: calls.counts.hessian_vector_products - before,
            counts: calls.counts,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        retain_record(
            &mut history,
            record,
            options.history_stride,
            options.history_limit,
            |row| row.iteration,
        );
        point = endpoint;
        if progress
            .as_mut()
            .is_some_and(|callback| callback(history.back().expect("latest search retained")))
        {
            break OptimizationStatus::Stopped;
        }
        if !accepted {
            break OptimizationStatus::NoFeasibleStep;
        }
        if unchanged {
            break OptimizationStatus::NoRepresentableProgress;
        }
    };

    let message = match status {
        OptimizationStatus::Converged => format!(
            "Projected gradient norm {} is within gradient_tolerance times the initial scale {scale}.",
            projected_gradient_norm.expect("convergence requires a gradient")
        ),
        OptimizationStatus::MaxIterations => "Maximum iterations reached.".into(),
        OptimizationStatus::MaxEvaluations => {
            "The next operation exceeded the callback row budget.".into()
        }
        OptimizationStatus::NoFiniteCandidate => {
            "The merit is not finite at the current design.".into()
        }
        OptimizationStatus::Stopped => "Stopped by callback.".into(),
        OptimizationStatus::NoFeasibleStep => "The line search found no acceptable step.".into(),
        OptimizationStatus::NoRepresentableProgress => {
            "The accepted nonstationary step cannot change stored coordinates.".into()
        }
        _ => unreachable!("all core stops covered"),
    };
    let witness = if value.is_some() {
        Some(ObservationWitness::new(point, value, true, Some(0.))?)
    } else {
        None
    };
    let evidence = witness
        .as_ref()
        .map_or(QualificationEvidence::BudgetDenied, |observed| {
            QualificationEvidence::Known(observed.feasible)
        });
    let qualified = qualify_result(
        status,
        status == OptimizationStatus::Converged,
        evidence,
        status == OptimizationStatus::MaxEvaluations,
    );
    Ok(TruncatedNewtonResult {
        constraint_violation: witness
            .as_ref()
            .and_then(|observed| observed.constraint_violation),
        point: witness.map_or_else(|| initial_point.to_owned(), |observed| observed.point),
        objective_value: value,
        initial_point: initial_point.to_owned(),
        initial_objective_value,
        status: qualified.status,
        solver_status: qualified.solver_status,
        success: qualified.success,
        feasible: qualified.feasible,
        message,
        n_iterations,
        counts: calls.counts,
        projected_gradient_norm,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history: history.into(),
    })
}
