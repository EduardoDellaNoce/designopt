//! Spectral projected gradient for a smooth scalar merit on a box.
//!
//! The Barzilai–Borwein (BB) method estimates an inverse curvature σ from the last
//! displacement `s` and gradient change `y`. BB1 fits `s / σ ≈ y` by least squares.
//! BB2 fits `σ y ≈ s`. Positive limits safeguard the estimate when curvature fails.
//!
//! The second method of Birgin, Martínez and Raydan (2000) projects once per search.
//! For gradient `g`, the direction is `d = clip(x − σ g) − x`. Every moving component
//! opposes its gradient, so a nonzero direction descends. The box contains the full
//! segment from `x` to `x + d`.
//!
//! A spectral step can overshoot along directions of high curvature. The nonmonotone
//! Armijo test permits a temporary rise to preserve progress along other directions.
//! It accepts a fraction `t` when `f(x + t d) ≤ reference + c t (g · d)`. The reference
//! is the largest recent accepted merit. A rejection contracts the fraction.
//!
//! Only the box enters the projection. The projected gradient tests first-order
//! stationarity of the merit, which can include constraint terms. It cannot certify
//! a minimum or stationarity under general constraints. A narrow box or small σ can
//! make the displacement tiny even far from stationarity.
//!
//! # Examples
//!
//! ```
//! use designopt_point::PointBounds;
//! use designopt_point::spectral_projected_gradient::spectral_projected_gradient;
//! use ndarray::{ArrayView1, array};
//!
//! let result = spectral_projected_gradient(
//!     &mut |x: ArrayView1<'_, f64>| Ok((x[0] - 3.0).powi(2) + (x[1] - 0.5).powi(2)),
//!     array![0.0, 0.0].view(),
//!     &PointBounds::new(array![0.0, 0.0], array![1.0, 1.0])?,
//!     &Default::default(), None, None,
//! )?;
//! assert!(result.success && result.point[0] == 1.0 && (result.point[1] - 0.5).abs() < 1e-6);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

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
    calculate_gradient, projected_gradient_norm, validate_domain, validate_evaluation_batch_size,
    validate_first_derivative_points,
};
use crate::evaluation::CountedObjective;
use crate::line_search::{LineSearchPhase, ScalarLineSearchResult};
use crate::merit::merit_record;
use crate::results::retain_record;
use crate::{
    EvaluationCounts, EvaluationOptions, Gradient, LineSearchIteration, Objective,
    ObjectiveEvaluation, ObservationWitness, OptimizationStatus, PointBounds,
    QualificationEvidence, qualify_result,
};

/// Select the Barzilai–Borwein estimate of inverse curvature.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpectralStep {
    /// Use `(s · s) / (s · y)`.
    #[default]
    Bb1,
    /// Use `(s · y) / (y · y)`.
    Bb2,
    /// Use BB1 after odd steps and BB2 after even steps.
    Alternating,
}

impl SpectralStep {
    /// All choices in declaration order.
    pub const ALL: [Self; 3] = [Self::Bb1, Self::Bb2, Self::Alternating];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bb1 => "bb1",
            Self::Bb2 => "bb2",
            Self::Alternating => "alternating",
        }
    }

    /// Parse a shared option name or return `None` for an unknown choice.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|choice| designopt_core::choice_names::choice_name_matches(name, choice.as_str()))
    }
}
designopt_core::assert_choice_names!(SpectralStep);

/// Configure [`spectral_projected_gradient`] and its diagnostics.
#[derive(Clone, Debug)]
pub struct SpectralProjectedGradientOptions {
    /// Positive window length, initially including the start. Default `10`. Use `1` for monotone search.
    pub memory: usize,
    /// Inverse curvature estimate. Default [`SpectralStep::Bb1`].
    pub spectral_step: SpectralStep,
    /// Initial σ within the inclusive spectral limits. Default `1.0`.
    pub initial_spectral_step: f64,
    /// Positive finite lower limit on σ. Default `1e-10`.
    pub min_spectral_step: f64,
    /// Positive finite upper limit on σ. Also the fallback for nonpositive curvature
    /// or an unavailable estimate. Default `1e10`.
    pub max_spectral_step: f64,
    /// Fraction of predicted decrease required from the reference, in `(0, 1)`. Default `1e-4`.
    pub sufficient_decrease_fraction: f64,
    /// Factor in `(0, 1)` to shorten each rejected step. Default `0.5`.
    pub step_contraction_factor: f64,
    /// Positive trial limit per search. Default `60`.
    pub max_line_search_iterations: usize,
    /// Maximum completed searches. Zero evaluates only the start. Default `200`.
    pub max_iterations: usize,
    /// Positive cap on objective and nonlinear constraint rows together, including the final check.
    /// Default `None` for no cap.
    pub max_evaluations: Option<usize>,
    /// Finite nonnegative relative projected-gradient tolerance. Default `1e-6`.
    pub gradient_tolerance: f64,
    /// Positive finite difference step, scalar or per coordinate. Default [`DEFAULT_GRADIENT_STEP`].
    pub gradient_step: CoordinateControl,
    /// Positive finite coordinate scale, scalar or per coordinate. Default `1.0`.
    pub typical_x: CoordinateControl,
    /// Scale each step by `max(abs(x), typical_x)`. False uses absolute steps. Default `true`.
    pub use_relative_step_size: bool,
    /// Gradient stencil. Default [`FirstDerivativeStencil::Central`].
    /// Tradeoff: two points use fewer probes with first-order instead of second-order truncation error.
    pub first_derivative_stencil: FirstDerivativeStencil,
    /// At least two distinct integer offsets. They require the central stencil.
    /// Default `None` for nominal offsets.
    pub gradient_relative_points: Option<Array1<f64>>,
    /// Positive cap on probe rows per batch. Default `Some(1)`. Use `None` for a complete sweep.
    pub evaluation_batch_size: Option<usize>,
    /// Retain the starting gradient and search direction. Default `true`.
    pub retain_derivatives: bool,
    /// Retain finite-difference probe designs and values. Default `false`.
    pub retain_derivative_records: bool,
    /// Retain the Armijo trials. Default `true`.
    pub retain_line_search: bool,
    /// Retain the merit decomposition of each accepted design. Default `true`.
    pub retain_evaluations: bool,
    /// Keep the first, latest and every nth record for a positive stride n. Default `1`.
    pub history_stride: usize,
    /// Positive cap on recent selected records. Default `None` keeps all selected records.
    /// Neither history control changes the merit window.
    pub history_limit: Option<usize>,
}

impl Default for SpectralProjectedGradientOptions {
    fn default() -> Self {
        Self {
            memory: 10,
            spectral_step: SpectralStep::Bb1,
            initial_spectral_step: 1.0,
            min_spectral_step: 1e-10,
            max_spectral_step: 1e10,
            sufficient_decrease_fraction: 1e-4,
            step_contraction_factor: 0.5,
            max_line_search_iterations: 60,
            max_iterations: 200,
            max_evaluations: None,
            gradient_tolerance: 1e-6,
            gradient_step: DEFAULT_GRADIENT_STEP.into(),
            typical_x: 1.0.into(),
            use_relative_step_size: true,
            first_derivative_stencil: FirstDerivativeStencil::Central,
            gradient_relative_points: None,
            evaluation_batch_size: Some(1),
            retain_derivatives: true,
            retain_derivative_records: false,
            retain_line_search: true,
            retain_evaluations: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl SpectralProjectedGradientOptions {
    /// Check the search, derivative and history controls before evaluation.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for a field outside its domain or incompatible stencil options.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("memory", Some(self.memory)),
            (
                "max_line_search_iterations",
                Some(self.max_line_search_iterations),
            ),
            ("max_evaluations", self.max_evaluations),
            ("history_stride", Some(self.history_stride)),
            ("history_limit", self.history_limit),
        ] {
            if value == Some(0) {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be positive"
                )));
            }
        }
        for (name, value) in [
            ("initial_spectral_step", self.initial_spectral_step),
            ("min_spectral_step", self.min_spectral_step),
            ("max_spectral_step", self.max_spectral_step),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be finite and positive"
                )));
            }
        }
        if !(self.min_spectral_step..=self.max_spectral_step).contains(&self.initial_spectral_step)
        {
            return Err(DesignOptError::InvalidInput(
                "require min_spectral_step <= initial_spectral_step <= max_spectral_step".into(),
            ));
        }
        if !self.gradient_tolerance.is_finite() || self.gradient_tolerance < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "gradient_tolerance must be finite and nonnegative".into(),
            ));
        }
        for (name, value) in [
            (
                "sufficient_decrease_fraction",
                self.sufficient_decrease_fraction,
            ),
            ("step_contraction_factor", self.step_contraction_factor),
        ] {
            if !(0.0 < value && value < 1.0) {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must lie in (0, 1)"
                )));
            }
        }
        self.gradient_step.validate("gradient_step")?;
        self.typical_x.validate("typical_x")?;
        validate_evaluation_batch_size(self.evaluation_batch_size)?;
        validate_first_derivative_points(
            self.gradient_relative_points.as_ref(),
            "gradient_relative_points",
            self.first_derivative_stencil,
        )
    }
}

/// One projection and search along its feasible segment.
#[derive(Clone, Debug, serde::Serialize)]
pub struct SpectralProjectedGradientIteration {
    /// One-based search index.
    pub iteration: usize,
    /// Design where the search began.
    pub starting_point: Array1<f64>,
    /// Retained design, unchanged on rejection.
    pub point: Array1<f64>,
    /// Merit at the retained design.
    pub objective_value: f64,
    /// Merit decomposition when retained.
    pub evaluation: Option<ObjectiveEvaluation>,
    /// Starting merit gradient when retained.
    pub gradient: Option<Array1<f64>>,
    /// Finite-difference probes when requested and available.
    pub gradient_record: Option<StencilDerivativeResult>,
    /// Full projected displacement when retained.
    pub search_direction: Option<Array1<f64>>,
    /// Accepted fraction of the displacement or zero on rejection.
    pub step_size: f64,
    /// Armijo trials when retained.
    pub line_search: Option<ScalarLineSearchResult>,
    /// Positive σ applied before projection.
    pub spectral_step: f64,
    /// Largest merit in the window before the search.
    pub reference_value: f64,
    /// Cumulative work through this search.
    pub counts: EvaluationCounts,
    /// Wall-clock seconds since the start of the run.
    pub elapsed_seconds: f64,
}

/// Return true to stop after any completed search, including a rejected search.
pub type SpectralProjectedGradientProgressCallback<'a> =
    dyn FnMut(&SpectralProjectedGradientIteration) -> bool + 'a;

/// Return the last accepted design and the evidence for termination.
#[derive(Clone, Debug, serde::Serialize)]
pub struct SpectralProjectedGradientResult {
    /// Last accepted design or the start if the solver took no step.
    pub point: Array1<f64>,
    /// Retained merit. A denied initial evaluation leaves it unavailable.
    pub objective_value: Option<f64>,
    /// Validated starting design.
    pub initial_point: Array1<f64>,
    /// Starting merit when available.
    pub initial_objective_value: Option<f64>,
    /// Final status after qualification. Convergence requires a projected gradient
    /// infinity norm at most `gradient_tolerance * max(1, initial norm)`.
    pub status: OptimizationStatus,
    /// Solver status before a possible budget denial during final qualification.
    pub solver_status: OptimizationStatus,
    /// True only for verified stationarity and feasibility.
    pub success: bool,
    /// Box and constraint verdict, unavailable without evidence.
    pub feasible: Option<bool>,
    /// Largest raw constraint excess, unavailable without evidence.
    pub constraint_violation: Option<f64>,
    /// Explanation of the stopping test.
    pub message: String,
    /// Completed searches, including a rejection. A budget interruption excludes the partial search.
    pub n_iterations: usize,
    /// Invoked objective and constraint rows, batches and gradient work.
    pub counts: EvaluationCounts,
    /// Projected gradient infinity norm at the retained design when checked.
    pub projected_gradient_norm: Option<f64>,
    /// Wall-clock seconds including callbacks.
    pub elapsed_seconds: f64,
    /// Selected search records in execution order.
    pub history: Vec<SpectralProjectedGradientIteration>,
}

/// Minimize a smooth finite scalar from one finite design inside `bounds`.
///
/// The objective may rise between iterations. A gradient callback returns one finite
/// derivative per coordinate. Without one, the solver uses bound-aware differences.
/// The solver checks stationarity after the last permitted step.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls or a start outside the domain.
/// Invalid callback output gives `Evaluation`. Errors from callbacks and differentiation propagate.
pub fn spectral_projected_gradient(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &SpectralProjectedGradientOptions,
    gradient_callback: Option<&mut dyn Gradient>,
    progress: Option<&mut SpectralProjectedGradientProgressCallback<'_>>,
) -> Result<SpectralProjectedGradientResult> {
    spectral_projected_gradient_with_budget(
        objective,
        initial_point,
        bounds,
        None,
        options,
        &EvaluationOptions::default(),
        gradient_callback,
        progress,
        None,
    )
}

/// Minimize a constraint merit and qualify the retained design against the residual tolerances.
///
/// Inputs follow [`spectral_projected_gradient`]. The gradient must differentiate the full
/// merit under `evaluation`. An infinite trial merit fails the Armijo test. An infinite
/// initial merit ends the run with [`OptimizationStatus::NumericalError`].
///
/// # Errors
///
/// Adds invalid merit policies or residual tolerances, missing residuals and infinite
/// difference probes to the errors of [`spectral_projected_gradient`].
#[allow(clippy::too_many_arguments)]
pub fn spectral_projected_gradient_with_constraints(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &SpectralProjectedGradientOptions,
    evaluation: &EvaluationOptions,
    gradient_callback: Option<&mut dyn Gradient>,
    progress: Option<&mut SpectralProjectedGradientProgressCallback<'_>>,
) -> Result<SpectralProjectedGradientResult> {
    spectral_projected_gradient_with_budget(
        objective,
        initial_point,
        bounds,
        Some(constraints),
        options,
        evaluation,
        gradient_callback,
        progress,
        None,
    )
}

/// Apply the remaining workflow budget after validation. It can already be zero.
#[allow(clippy::too_many_arguments)]
pub(crate) fn spectral_projected_gradient_with_budget(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: Option<&mut NonlinearConstraints<'_>>,
    options: &SpectralProjectedGradientOptions,
    evaluation: &EvaluationOptions,
    gradient_callback: Option<&mut dyn Gradient>,
    progress: Option<&mut SpectralProjectedGradientProgressCallback<'_>>,
    remaining: Option<usize>,
) -> Result<SpectralProjectedGradientResult> {
    let start = Instant::now();
    options.validate()?;
    validate_domain(initial_point, Some(bounds))?;
    let limit = options.max_evaluations.into_iter().chain(remaining).min();
    let latest = MeritRecords::default();
    let records = (constraints.is_some() && options.retain_evaluations).then_some(&latest);
    let run = |calls: &mut CountedObjective<'_>| {
        solve(
            calls,
            initial_point,
            bounds,
            options,
            gradient_callback,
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

/// Reuse the same gradient for stationarity, the secant pair and the direction.
#[allow(clippy::too_many_arguments)]
fn solve(
    calls: &mut CountedObjective<'_>,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &SpectralProjectedGradientOptions,
    mut gradient_callback: Option<&mut dyn Gradient>,
    mut progress: Option<&mut SpectralProjectedGradientProgressCallback<'_>>,
    latest: Option<&MeritRecords>,
    start: Instant,
) -> Result<SpectralProjectedGradientResult> {
    use OptimizationStatus::*;
    let controls = DerivativeControls {
        step: &options.gradient_step,
        typical_x: &options.typical_x,
        use_relative_step_size: options.use_relative_step_size,
        relative_points: options.gradient_relative_points.as_ref(),
        evaluation_batch_size: options.evaluation_batch_size,
        retain_record: options.retain_derivative_records,
    };
    let retain_evaluation =
        |point: &Array1<f64>, value: f64| -> Result<Option<ObjectiveEvaluation>> {
            if !options.retain_evaluations {
                return Ok(None);
            }
            if let Some(latest) = latest {
                return Ok(latest.take());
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

    calls.counts.analytic_gradient = gradient_callback.as_ref().map(|_| 0);
    let mut current = initial_point.to_owned();
    let initial_value = calls.evaluate(current.view())?;
    let mut value = initial_value;
    let mut evaluation = initial_value
        .map(|f| retain_evaluation(&current, f))
        .transpose()?
        .flatten();
    let mut window = VecDeque::from_iter(initial_value);
    let mut previous: Option<(Array1<f64>, Array1<f64>)> = None;
    let mut history = VecDeque::new();
    let mut completed = 0;
    let mut final_norm = None;
    let mut threshold = options.gradient_tolerance;
    let budget_stop = (
        MaxEvaluations,
        "The evaluation budget denied the next operation.",
    );
    let iteration_stop = (MaxIterations, "Maximum iterations reached.");
    let (status, message) = 'solve: loop {
        let Some(f) = value else { break budget_stop };
        if !f.is_finite() {
            break (NumericalError, "The initial merit is infinite.");
        }
        if options.max_iterations == 0 {
            break iteration_stop;
        }
        if let Some(records) = latest {
            records.skip_probes(true);
        }
        let computed = calculate_gradient(
            calls,
            &current,
            f,
            bounds,
            &controls,
            options.first_derivative_stencil,
            &mut gradient_callback,
        )?;
        if let Some(records) = latest {
            records.skip_probes(false);
        }
        let Some(derivative) = computed else {
            // An analytic callback counts on entry, even if a nested scalar request fails.
            if gradient_callback.is_some() {
                calls.counts.gradient += 1;
            }
            break budget_stop;
        };
        let gradient = derivative.value;
        let norm = projected_gradient_norm(current.view(), gradient.view(), bounds)?;
        final_norm = Some(norm);
        if completed == 0 {
            threshold = options.gradient_tolerance * norm.max(1.0);
        }
        if !threshold.is_finite() {
            break (
                NumericalError,
                "The projected-gradient tolerance overflowed.",
            );
        }
        if norm <= threshold {
            break (Converged, "The projected gradient is within tolerance.");
        }
        if completed == options.max_iterations {
            break iteration_stop;
        }

        // Fit the secant pair to the actual displacement and full gradient change.
        let sigma = match previous.take() {
            None => options.initial_spectral_step,
            Some((point, old_gradient)) => spectral_step(
                &(&current - &point),
                &(&gradient - &old_gradient),
                completed,
                options,
            ),
        };
        let mut endpoint = &current - &(&gradient * sigma);
        for (i, coordinate) in endpoint.iter_mut().enumerate() {
            *coordinate = coordinate.clamp(bounds.lower()[i], bounds.upper()[i]);
        }
        if endpoint == current {
            break (
                NoRepresentableProgress,
                "The spectral projection cannot change stored coordinates.",
            );
        }
        let direction = &endpoint - &current;
        let slope = gradient.dot(&direction);
        if !slope.is_finite() || slope >= 0.0 {
            break (
                NumericalError,
                "The projected direction has no finite negative slope.",
            );
        }

        let reference = window.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut trials = Vec::new();
        if options.retain_line_search {
            trials.push(LineSearchIteration {
                iteration: 0,
                phase: LineSearchPhase::Backtracking,
                step_size: 0.0,
                point: current.clone(),
                objective_value: Some(f),
                directional_derivative: Some(slope),
                working_interval: (0.0, 1.0),
            });
        }
        let mut step = 1.0;
        let mut accepted = None;
        for index in 1..=options.max_line_search_iterations {
            // Reconstructing the full step as x + (endpoint − x) can lose the endpoint.
            let trial = if step == 1.0 {
                endpoint.clone()
            } else {
                bounds.clip((&current + &(&direction * step)).view())?
            };
            if trial == current {
                break;
            }
            let Some(trial_value) = calls.evaluate(trial.view())? else {
                break 'solve budget_stop;
            };
            if options.retain_line_search {
                trials.push(LineSearchIteration {
                    iteration: index,
                    phase: LineSearchPhase::Backtracking,
                    step_size: step,
                    point: trial.clone(),
                    objective_value: Some(trial_value),
                    directional_derivative: None,
                    working_interval: (0.0, step),
                });
            }
            if trial_value <= reference + options.sufficient_decrease_fraction * step * slope {
                accepted = Some((trial, trial_value));
                break;
            }
            step *= options.step_contraction_factor;
        }

        let starting_point = current;
        let accepted_step = accepted.is_some();
        let retained_value = if let Some((point, merit)) = accepted {
            current = point;
            evaluation = retain_evaluation(&current, merit)?;
            final_norm = None;
            window.push_back(merit);
            if window.len() > options.memory {
                window.pop_front();
            }
            merit
        } else {
            current = starting_point.clone();
            step = 0.0;
            f
        };
        value = Some(retained_value);
        completed += 1;
        let line_search = options
            .retain_line_search
            .then(|| search_record(trials, step, &current, retained_value, evaluation.as_ref()));
        let record = SpectralProjectedGradientIteration {
            iteration: completed,
            starting_point: starting_point.clone(),
            point: current.clone(),
            objective_value: retained_value,
            evaluation: evaluation.clone(),
            gradient: options.retain_derivatives.then(|| gradient.clone()),
            gradient_record: derivative.record,
            search_direction: options.retain_derivatives.then_some(direction),
            step_size: step,
            line_search,
            spectral_step: sigma,
            reference_value: reference,
            counts: calls.counts,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        retain_record(
            &mut history,
            record,
            options.history_stride,
            options.history_limit,
            |r| r.iteration,
        );
        if progress
            .as_mut()
            .is_some_and(|callback| callback(history.back().expect("just retained")))
        {
            break (Stopped, "Stopped by callback.");
        }
        if !accepted_step {
            break (
                NoFeasibleStep,
                "No trial met the nonmonotone Armijo condition.",
            );
        }
        previous = Some((starting_point, gradient));
    };
    let observed = ObservationWitness::new(current, value, true, Some(0.0))?;
    let evidence = if value.is_some() {
        QualificationEvidence::Known(observed.feasible)
    } else {
        QualificationEvidence::BudgetDenied
    };
    let qualified = qualify_result(
        status,
        status == Converged,
        evidence,
        calls.ledger().exhausted(),
    );
    Ok(SpectralProjectedGradientResult {
        point: observed.point,
        objective_value: value,
        initial_point: initial_point.to_owned(),
        initial_objective_value: initial_value,
        status: qualified.status,
        solver_status: qualified.solver_status,
        success: qualified.success,
        feasible: qualified.feasible,
        constraint_violation: qualified.feasible.and(observed.constraint_violation),
        message: message.into(),
        n_iterations: completed,
        counts: calls.counts,
        projected_gradient_norm: final_norm,
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history: history.into(),
    })
}

/// Estimate inverse curvature from displacement s and gradient change y.
fn spectral_step(
    s: &Array1<f64>,
    y: &Array1<f64>,
    completed: usize,
    options: &SpectralProjectedGradientOptions,
) -> f64 {
    let curvature = s.dot(y);
    if !curvature.is_finite() || curvature <= 0.0 {
        return options.max_spectral_step;
    }
    let use_bb1 = options.spectral_step == SpectralStep::Bb1
        || (options.spectral_step == SpectralStep::Alternating && completed % 2 == 1);
    let estimate = if use_bb1 {
        s.dot(s) / curvature
    } else {
        let squared_norm = y.dot(y);
        if !squared_norm.is_finite() {
            return options.max_spectral_step;
        }
        curvature / squared_norm
    };
    if estimate.is_finite() {
        estimate.clamp(options.min_spectral_step, options.max_spectral_step)
    } else {
        options.max_spectral_step
    }
}

/// Keep the best sample separate from the accepted one when the merit rises.
fn search_record(
    trials: Vec<LineSearchIteration>,
    step: f64,
    point: &Array1<f64>,
    merit: f64,
    evaluation: Option<&ObjectiveEvaluation>,
) -> ScalarLineSearchResult {
    let accepted = step > 0.0;
    let best = trials
        .iter()
        .min_by(|a, b| {
            a.objective_value
                .unwrap()
                .total_cmp(&b.objective_value.unwrap())
        })
        .expect("retained searches include the start");
    let last = trials.last().expect("retained searches include the start");
    ScalarLineSearchResult {
        step_size: step,
        point: point.clone(),
        objective_value: Some(merit),
        best_objective_value: best.objective_value.unwrap(),
        best_step_size: best.step_size,
        best_point: best.point.clone(),
        converged: accepted,
        budget_exhausted: false,
        n_evaluations: trials.len() - 1,
        n_gradient_evaluations: None,
        wolfe_options: None,
        acceptance_condition: None,
        last_trial_step: last.step_size,
        accepted_trial: accepted.then(|| last.clone()),
        last_rejected_trial: (!accepted).then(|| last.clone()),
        accepted_evaluation: if accepted { evaluation.cloned() } else { None },
        history: trials,
    }
}
