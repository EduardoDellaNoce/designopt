//! Minimize finite scalars with projected limited-memory BFGS and bounded probes.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use crate::PointBounds;
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView1};

use crate::constrained::{CoreOutcome, NonlinearConstraints, minimize_merit};
use crate::differentiation::{
    CoordinateControl, DEFAULT_GRADIENT_STEP, DerivativeControls, FirstDerivativeStencil,
    RecordedDerivative, bounded_step_point, calculate_gradient, is_descent, maximum_step,
    project_direction, projected_gradient_norm, stable_norm, validate_domain,
    validate_evaluation_batch_size, validate_first_derivative_points,
};
use crate::evaluation::CountedObjective;
use crate::line_search::{
    BacktrackingOptions, LineDomain, LineSearchOptions, TrialDerivative, search_counted,
};
use crate::{
    CurvaturePair, EvaluationOptions, LimitedMemoryBfgsIteration, LineSearchResult, Objective,
    OptimizationResult, OptimizationStatus, ProgressCallback,
};

/// Differentiate the complete objective scalar at one design vector.
///
/// Return one finite derivative per coordinate. Fixed-coordinate entries are allowed; the solver
/// removes their outward motion by projection. Every closure
/// `FnMut(ArrayView1<f64>) -> Result<Array1<f64>>` is a `Gradient`.
pub trait Gradient {
    /// Return the full scalar gradient at the finite bounded input `point`.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>>;

    /// Return a gradient while optionally probing the actual scalar differentiated by the solver.
    ///
    /// Probes of `objective` use the hard objective budget of the solver. The default
    /// implementation ignores `objective` and calls [`Gradient::evaluate`].
    fn evaluate_with_objective(
        &mut self,
        _objective: &mut dyn Objective,
        point: ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>> {
        self.evaluate(point)
    }
}

/// Adapt a mutable `(scalar, point) -> gradient` callback to every native local gradient argument.
///
/// The solver supplies its actual scalar with counted finite probes. The callback returns one
/// finite derivative per coordinate and owns its differentiation policy and probe domain. The
/// point-only [`Gradient::evaluate`] cannot supply the scalar and returns `InvalidInput`.
pub struct ObjectiveGradient<F> {
    callback: F,
}

impl<F> ObjectiveGradient<F> {
    /// Own a callback that can borrow local state and receive the solver scalar and finite point.
    pub fn new(callback: F) -> Self {
        Self { callback }
    }
}

impl<F> Gradient for ObjectiveGradient<F>
where
    F: FnMut(&mut dyn Objective, ArrayView1<'_, f64>) -> Result<Array1<f64>>,
{
    /// Return `InvalidInput`, because this adapter needs the solver scalar.
    fn evaluate(&mut self, _point: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        Err(DesignOptError::InvalidInput(
            "ObjectiveGradient requires evaluate_with_objective or a solver gradient context"
                .into(),
        ))
    }

    /// Invoke the stateful callback with the actual counted scalar and return its full gradient.
    fn evaluate_with_objective(
        &mut self,
        objective: &mut dyn Objective,
        point: ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>> {
        (self.callback)(objective, point)
    }
}

impl<F> Gradient for F
where
    F: FnMut(ArrayView1<'_, f64>) -> Result<Array1<f64>>,
{
    /// Invoke the mutable analytic-gradient closure at the supplied design vector.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        self(point)
    }
}

/// Configure projected limited-memory BFGS over nonempty interval bounds and finite designs.
#[derive(Clone, Debug)]
pub struct LimitedMemoryBfgsOptions {
    /// Positive maximum of stored displacement/gradient-change pairs. Default: `10`.
    ///
    /// A smaller memory saves work and storage but can change the path and the final solution
    /// quality.
    pub memory_size: usize,
    /// Maximum completed optimization steps. Zero evaluates only the starting scalar.
    /// Default: `200`.
    pub max_iterations: usize,
    /// Hard objective-row limit, including numerical probes. Default: `None` (no cap).
    pub max_evaluations: Option<usize>,
    /// Finite nonnegative projected-gradient tolerance, relative to
    /// `max(1, initial projected norm)`. Default: `1e-6`.
    pub gradient_tolerance: f64,
    /// Positive step of bounded numerical derivatives: relative, or absolute when
    /// `use_relative_step_size` is false. Default: [`DEFAULT_GRADIENT_STEP`].
    pub gradient_step: CoordinateControl,
    /// Positive coordinate magnitude of relative steps, used near zero; one scalar or one value
    /// per coordinate. Default: `1.0`.
    pub typical_x: CoordinateControl,
    /// Difference formula of the numerical gradient. Default: [`FirstDerivativeStencil::Central`].
    ///
    /// `Forward` halves the gradient rows, so an iteration costs about n+2 rows instead of 2n+2.
    /// Its truncation error is O(h). Set `gradient_step` to
    /// [`DEFAULT_FORWARD_GRADIENT_STEP`](crate::DEFAULT_FORWARD_GRADIENT_STEP) with it.
    /// The less accurate gradient can change the path, the counts, and the status.
    pub gradient_stencil: FirstDerivativeStencil,
    /// General stencil offsets of the numerical gradient. Default: `None` (use `gradient_stencil`).
    ///
    /// At least two distinct finite integers; they require `FirstDerivativeStencil::Central`. The
    /// core plan fits them inside the bounds and replaces the base row with the known objective.
    /// Tradeoff: more rows per gradient, and the default step suits the three-point stencil.
    pub gradient_relative_points: Option<Array1<f64>>,
    /// Scale `gradient_step` by `max(|x_i|, typical_x_i)` (true), or use it as an absolute step
    /// (false). Default: `true`.
    ///
    /// Tradeoff: an absolute step can round away at large coordinates; the representability
    /// check then returns a numerical error.
    pub use_relative_step_size: bool,
    /// Largest number of rows in one counted objective batch of a gradient sweep.
    ///
    /// `None` (default) reserves one complete sweep. `Some(k)` reserves and evaluates each
    /// consecutive chunk of at most `k` rows separately. `Some(0)` is invalid.
    pub evaluation_batch_size: Option<usize>,
    /// Keep the finite-difference record of each numerical gradient in `gradient_record`.
    /// Default: `false`.
    ///
    /// Tradeoff: a record holds about `2 n` rows of `n` coordinates per iteration; counts,
    /// iterates, and statuses do not change.
    pub retain_derivative_records: bool,
    /// Relative curvature guard in `[0, 1)`: a pair is kept only when `s^T y` exceeds this
    /// fraction of `|s| |y|`. Default: `1e-10`.
    pub curvature_tolerance: f64,
    /// Replacement search for both the original and the restarted direction.
    /// None uses the Armijo fields below. A replacement chooses its own first step.
    pub line_search: Option<LineSearchOptions>,
    /// Armijo fraction in `(0, 1)` for sufficient predicted decrease. Default: `1e-4`.
    pub sufficient_decrease_fraction: f64,
    /// Backtracking multiplier in `(0, 1)`. Default: `0.5`.
    pub step_contraction_factor: f64,
    /// Positive trial limit for each search, including a possible restarted search. Default: `40`.
    pub max_line_search_iterations: usize,
    /// Start a search with an empty memory at `min(1, 1/||d||)` instead of 1. Default: `false`.
    ///
    /// With an empty memory, d is the projected negative gradient, so a unit step moves by
    /// `||g||`. A large gradient then needs about `log2(||g||)` halving trials. The scaled first
    /// trial moves by at most one unit. Directions from a nonempty memory are already scaled for a
    /// unit step and keep it. The first trial changes, so the path and the counts can change.
    pub adaptive_initial_step: bool,
    /// Retain diagnostic records in the result. Progress callbacks observe records either way.
    /// Default: `true`.
    pub retain_history: bool,
    /// Copy the curvature pairs into each observed record. Default: `true`.
    ///
    /// Each copy holds up to `memory_size` pairs of two n-vectors. For large n this copy can
    /// exceed the memory of the method itself. False keeps `memory` empty in every record.
    pub retain_memory: bool,
    /// Positive retention spacing. First and latest records are also selected. Default: `1`.
    pub history_stride: usize,
    /// Positive cap keeping the most recent selected records. Default: `None` (no cap).
    pub history_limit: Option<usize>,
}

impl Default for LimitedMemoryBfgsOptions {
    /// Return the defaults stated on each field.
    fn default() -> Self {
        Self {
            memory_size: 10,
            max_iterations: 200,
            max_evaluations: None,
            gradient_tolerance: 1e-6,
            gradient_step: DEFAULT_GRADIENT_STEP.into(),
            typical_x: 1.0.into(),
            gradient_stencil: FirstDerivativeStencil::Central,
            gradient_relative_points: None,
            use_relative_step_size: true,
            evaluation_batch_size: None,
            retain_derivative_records: false,
            curvature_tolerance: 1e-10,
            sufficient_decrease_fraction: 1e-4,
            step_contraction_factor: 0.5,
            max_line_search_iterations: 40,
            line_search: None,
            adaptive_initial_step: false,
            retain_history: true,
            retain_memory: true,
            history_stride: 1,
            history_limit: None,
        }
    }
}

impl LimitedMemoryBfgsOptions {
    /// Validate finite numerical controls and positive memory, search, and history limits.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a value outside the domain stated on its field.
    pub fn validate(&self) -> Result<()> {
        if let Some(search) = &self.line_search {
            search.validate()?;
        }
        for (name, value) in [
            ("memory_size", self.memory_size),
            (
                "max_line_search_iterations",
                self.max_line_search_iterations,
            ),
            ("history_stride", self.history_stride),
        ] {
            if value == 0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be positive"
                )));
            }
        }
        if self.history_limit == Some(0) {
            return Err(DesignOptError::InvalidInput(
                "history_limit must be positive when supplied".into(),
            ));
        }
        if !self.gradient_tolerance.is_finite() || self.gradient_tolerance < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "gradient_tolerance must be finite and nonnegative".into(),
            ));
        }
        self.gradient_step.validate("gradient_step")?;
        self.typical_x.validate("typical_x")?;
        validate_first_derivative_points(
            self.gradient_relative_points.as_ref(),
            "gradient_relative_points",
            self.gradient_stencil,
        )?;
        validate_evaluation_batch_size(self.evaluation_batch_size)?;
        if !self.curvature_tolerance.is_finite() || !(0.0..1.0).contains(&self.curvature_tolerance)
        {
            return Err(DesignOptError::InvalidInput(
                "curvature_tolerance must lie in [0, 1)".into(),
            ));
        }
        for (name, value) in [
            (
                "sufficient_decrease_fraction",
                self.sufficient_decrease_fraction,
            ),
            ("step_contraction_factor", self.step_contraction_factor),
        ] {
            if !value.is_finite() || value <= 0.0 || value >= 1.0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must lie in (0, 1)"
                )));
            }
        }
        Ok(())
    }
}

/// Minimize a finite scalar with projected limited-memory BFGS.
///
/// `initial_point` is a finite design inside `bounds`. `gradient` supplies an analytic
/// derivative; without it, the solver uses bounded three-point differences. `progress` observes
/// every attempted search and returns true to stop. The result holds the retained design, scalar,
/// termination evidence, counts, time, and optional history. Objective-budget exhaustion returns
/// an ordinary non-successful result without exceeding the cap.
///
/// # Algorithm and limits
///
/// Limited-memory Broyden-Fletcher-Goldfarb-Shanno (L-BFGS) stores only the most recent
/// displacement/gradient-change pairs `(s, y)` instead of a dense inverse Hessian. A two-loop
/// recursion applies the inverse-Hessian estimate of these pairs to the gradient in `O(m n)` work
/// for `m` pairs. The solver keeps a pair only when its curvature passes the relative guard, so the
/// estimate stays positive definite.
///
/// The projection sets outward motion to zero at exactly active bounds. The default Armijo search
/// accepts equality against a fraction of the predicted decrease. A Wolfe search can also
/// test curvature and reuse the gradient of its accepted trial. A failed memory search permits
/// one projected-negative-gradient restart. The run succeeds only when
/// the projected-gradient infinity norm meets the tolerance. The feasibility flag of the result
/// refers only to the supplied box.
///
/// This local method does not certify a global minimum and is not L-BFGS-B: it has no
/// generalized Cauchy point and no bound-constrained subspace minimization. Numerical differences
/// require three representable probes per free coordinate. The method assumes a locally smooth,
/// deterministic scalar of ordinary magnitude.
///
/// # Errors
///
/// `InvalidInput` when `options` fails [`LimitedMemoryBfgsOptions::validate`] or `initial_point`
/// is empty, not finite, or outside `bounds`. `Evaluation` for an invalid callback value. Errors
/// of the callbacks pass through.
///
/// # Examples
///
/// ```
/// use designopt_point::{LimitedMemoryBfgsOptions, PointBounds, limited_memory_bfgs};
/// use ndarray::{ArrayView1, array};
///
/// let mut objective = |x: ArrayView1<'_, f64>| -> designopt_core::Result<f64> {
///     Ok((x[0] - 1.0).powi(2) + 10.0 * (x[1] + 0.5).powi(2))
/// };
/// let bounds = PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0])?;
/// let options = LimitedMemoryBfgsOptions::default();
/// let start = array![0.0, 0.0];
/// let result = limited_memory_bfgs(&mut objective, start.view(), &bounds, &options, None, None)?;
/// assert!(result.success);
/// assert!((result.point[0] - 1.0).abs() < 1e-3 && (result.point[1] + 0.5).abs() < 1e-3);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn limited_memory_bfgs(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &LimitedMemoryBfgsOptions,
    gradient: Option<&mut dyn Gradient>,
    progress: Option<&mut ProgressCallback<'_>>,
) -> Result<OptimizationResult> {
    let mut calls = CountedObjective::new(objective, options.max_evaluations);
    limited_memory_bfgs_counted(
        &mut calls,
        initial_point,
        bounds,
        options,
        gradient,
        progress,
    )
}

/// Minimize the constraint merit of a bounded scalar with projected limited-memory BFGS.
///
/// # Inputs and outputs
///
/// Inputs follow [`limited_memory_bfgs`], plus `constraints` (residuals and tolerances) and
/// `evaluation`, the scalarization and constraint-merit policy of the minimized merit, applied to the
/// residuals of `constraints`. The default policy has no terms, so the merit equals the objective;
/// the residuals are still evaluated and qualify the returned design. A supplied `gradient` must be
/// the merit gradient. The result follows [`limited_memory_bfgs`]: `objective_value`, the records,
/// and `initial_objective_value` report the merit; `feasible`, `success`, `status`, and
/// `constraint_violation` come from the final qualification; `counts` reports the physical
/// objective and constraint rows and batches.
///
/// # Algorithm and limits
///
/// The algorithm is that of [`limited_memory_bfgs`] on the merit. `options.max_evaluations` caps
/// objective plus constraint rows. A `+inf` Armijo trial merit is a rejected trial at any finite
/// merit magnitude; its record holds `+inf`. The final qualification follows
/// [`gradient_method_with_constraints`](crate::gradient_methods::gradient_method_with_constraints):
/// a fresh constraint query without a cap, the agreeing observed residuals of the returned design
/// under a cap. A merit minimum outside the constraints reports `Infeasible`, without success.
///
/// # Errors
///
/// `InvalidInput`, before any model call, for an invalid policy, invalid tolerances or no
/// residual, and the input errors of [`limited_memory_bfgs`]. `Evaluation` for a `+inf` merit at a
/// finite-difference probe.
#[allow(clippy::too_many_arguments)]
pub fn limited_memory_bfgs_with_constraints(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &LimitedMemoryBfgsOptions,
    evaluation: &EvaluationOptions,
    gradient: Option<&mut dyn Gradient>,
    progress: Option<&mut ProgressCallback<'_>>,
) -> Result<OptimizationResult> {
    let (mut result, qualified) = minimize_merit(
        objective,
        bounds,
        constraints,
        options.max_evaluations,
        evaluation,
        |calls| {
            limited_memory_bfgs_counted(calls, initial_point, bounds, options, gradient, progress)
        },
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
    Ok(result)
}

/// Solve with an existing physical or transformed scalar counting boundary.
///
/// Inputs and output follow limited_memory_bfgs. The adapter owns row limits; options.max_evaluations is unused here.
/// Keep inner merit counts separate from the shared physical callback ledger.
pub(crate) fn limited_memory_bfgs_counted(
    calls: &mut CountedObjective<'_>,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    options: &LimitedMemoryBfgsOptions,
    mut gradient: Option<&mut dyn Gradient>,
    mut progress: Option<&mut ProgressCallback<'_>>,
) -> Result<OptimizationResult> {
    let start = Instant::now();
    options.validate()?;
    validate_domain(initial_point, Some(bounds))?;
    calls.counts.analytic_gradient = gradient.as_ref().map(|_| 0);
    let mut current = initial_point.to_owned();
    let initial_value = calls.evaluate(current.view())?;
    let mut value = initial_value;
    let mut current_gradient: Option<Array1<f64>> = None;
    let mut norm = None;
    let mut stationarity_scale: Option<f64> = None;
    let mut memory: Vec<StoredPair> = Vec::new();
    let mut history = VecDeque::new();
    let mut n_iterations = 0;
    let mut status = if initial_value.is_some() {
        OptimizationStatus::MaxIterations
    } else {
        OptimizationStatus::MaxEvaluations
    };
    let diagnostics = options.retain_history || progress.is_some();

    let gradient_controls = DerivativeControls {
        step: &options.gradient_step,
        typical_x: &options.typical_x,
        use_relative_step_size: options.use_relative_step_size,
        relative_points: options.gradient_relative_points.as_ref(),
        evaluation_batch_size: options.evaluation_batch_size,
        retain_record: diagnostics && options.retain_derivative_records,
    };
    // The record of the gradient at the start of the next iteration.
    let mut current_gradient_record = None;
    for iteration in 1..=options.max_iterations {
        let Some(current_value) = value else { break };
        if current_gradient.is_none() {
            current_gradient = calculate_gradient(
                calls,
                &current,
                current_value,
                bounds,
                &gradient_controls,
                options.gradient_stencil,
                &mut gradient,
            )?
            .map(|computed| {
                current_gradient_record = computed.record;
                computed.value
            });
            if current_gradient.is_none() {
                status = OptimizationStatus::MaxEvaluations;
                break;
            }
        }
        let old_gradient = current_gradient.as_ref().expect("gradient was calculated");
        let old_norm = projected_gradient_norm(current.view(), old_gradient.view(), bounds)?;
        norm = Some(old_norm);
        if !old_norm.is_finite() {
            status = OptimizationStatus::NumericalError;
            break;
        }
        let threshold =
            options.gradient_tolerance * *stationarity_scale.get_or_insert(old_norm.max(1.0));
        if old_norm <= threshold {
            status = OptimizationStatus::Converged;
            break;
        }

        // Apply the inverse-curvature estimate without constructing a dense matrix.
        let (mut direction, mut inverse_scale) = two_loop_direction(old_gradient, &memory);
        let mut memory_reset = false;
        if direction.iter().any(|d| !d.is_finite()) {
            memory.clear();
            inverse_scale = 1.0;
            direction = -old_gradient;
            memory_reset = true;
        }
        project_direction(&mut direction, &current, bounds);
        let mut descent_fallback = !is_descent(&direction, old_gradient);
        if descent_fallback {
            direction = -old_gradient;
            project_direction(&mut direction, &current, bounds);
            if !memory.is_empty() {
                memory.clear();
                inverse_scale = 1.0;
                memory_reset = true;
            }
        }
        let mut used_memory = if diagnostics && options.retain_memory {
            memory.iter().map(|stored| stored.pair.clone()).collect()
        } else {
            Vec::new()
        };
        let mut discarded_direction = None;
        let mut discarded_search = None;

        // Search the feasible line segment. Restart once after a failed memory direction.
        let mut differentiate =
            |calls: &mut CountedObjective<'_>, point: &Array1<f64>, value: Option<f64>| {
                calculate_gradient(
                    calls,
                    point,
                    value,
                    bounds,
                    &gradient_controls,
                    options.gradient_stencil,
                    &mut gradient,
                )
            };
        let mut search = search_direction(
            calls,
            &current,
            current_value,
            old_gradient,
            &direction,
            bounds,
            options,
            first_trial(options, &memory, &direction),
            diagnostics,
            &mut differentiate,
        )?;
        if !search.result.converged && !search.budget_exhausted && !memory.is_empty() {
            if diagnostics {
                discarded_direction = Some(direction.clone());
                discarded_search = Some(search.result);
            }
            memory.clear();
            used_memory.clear();
            memory_reset = true;
            inverse_scale = 1.0;
            direction = -old_gradient;
            project_direction(&mut direction, &current, bounds);
            descent_fallback = !is_descent(&direction, old_gradient);
            if descent_fallback {
                direction = -old_gradient;
                project_direction(&mut direction, &current, bounds);
            }
            search = search_direction(
                calls,
                &current,
                current_value,
                old_gradient,
                &direction,
                bounds,
                options,
                first_trial(options, &memory, &direction),
                diagnostics,
                &mut differentiate,
            )?;
        }

        if search.budget_exhausted {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        let mut curvature = None;
        let mut update_applied = false;
        let mut next_gradient = None;
        let mut next_gradient_record = None;
        if search.result.converged && !search.no_representable_progress {
            next_gradient = match search.accepted_gradient.take() {
                Some(computed) => Some(computed),
                None => differentiate(calls, &search.point, Some(search.value))?,
            }
            .map(|computed| {
                next_gradient_record = computed.record;
                computed.value
            });
            if let Some(new_gradient) = &next_gradient {
                let step = &search.point - &current;
                let change = new_gradient - old_gradient;
                let product = step.dot(&change);
                let pair_scale = stable_norm(&step) * stable_norm(&change);
                let change_squared = change.dot(&change);
                curvature = Some(product);
                update_applied = product.is_finite()
                    && pair_scale.is_finite()
                    && product > options.curvature_tolerance * pair_scale
                    && product > f64::MIN_POSITIVE
                    && change_squared.is_finite()
                    && change_squared > f64::MIN_POSITIVE;
                if update_applied {
                    // Store rho = 1/(s^T y) and the scale (s^T y)/(y^T y) once with the pair.
                    memory.push(StoredPair {
                        pair: CurvaturePair {
                            step,
                            gradient_change: change,
                        },
                        rho: 1.0 / product,
                        scale: product / change_squared,
                    });
                    if memory.len() > options.memory_size {
                        memory.remove(0);
                    }
                }
                norm = Some(projected_gradient_norm(
                    search.point.view(),
                    new_gradient.view(),
                    bounds,
                )?);
            } else {
                norm = None;
                search.budget_exhausted = true;
            }
        }

        n_iterations = iteration;
        let record = LimitedMemoryBfgsIteration {
            iteration,
            starting_point: current.clone(),
            point: search.point.clone(),
            objective_value: search.value,
            gradient: old_gradient.clone(),
            gradient_record: current_gradient_record.take(),
            search_direction: direction,
            step_size: search.result.step_size,
            line_search: search.result,
            memory: used_memory,
            initial_inverse_scale: inverse_scale,
            memory_reset,
            descent_fallback,
            discarded_search_direction: discarded_direction,
            discarded_line_search: discarded_search,
            curvature,
            update_applied,
            next_memory_size: memory.len(),
            projected_gradient_norm: norm,
            counts: calls.counts,
            elapsed_seconds: start.elapsed().as_secs_f64(),
        };
        current = search.point;
        value = Some(search.value);
        let accepted = record.line_search.converged;
        let requested_stop =
            !search.budget_exhausted && progress.as_mut().is_some_and(|callback| callback(&record));
        if options.retain_history {
            crate::results::retain_record(
                &mut history,
                record,
                options.history_stride,
                options.history_limit,
                |r| r.iteration,
            );
        }
        if search.budget_exhausted {
            status = OptimizationStatus::MaxEvaluations;
            break;
        }
        if requested_stop {
            status = OptimizationStatus::Stopped;
            break;
        }
        if !accepted || search.no_representable_progress {
            status = if search.no_representable_progress {
                OptimizationStatus::NoRepresentableProgress
            } else {
                OptimizationStatus::NoFeasibleStep
            };
            break;
        }
        current_gradient = next_gradient;
        current_gradient_record = next_gradient_record;
        if norm.is_some_and(|measure| !measure.is_finite()) {
            status = OptimizationStatus::NumericalError;
            break;
        }
        if norm.is_some_and(|measure| measure <= threshold) {
            status = OptimizationStatus::Converged;
            break;
        }
    }

    let feasible = initial_value.map(|_| true);
    Ok(OptimizationResult {
        point: current,
        objective_value: value,
        initial_point: initial_point.to_owned(),
        initial_objective_value: initial_value,
        status,
        solver_status: status,
        success: status == OptimizationStatus::Converged && feasible == Some(true),
        feasible,
        message: status_message(status).into(),
        n_iterations,
        counts: calls.counts,
        projected_gradient_norm: norm,
        constraint_violation: feasible.filter(|&inside| inside).map(|_| 0.0),
        elapsed_seconds: start.elapsed().as_secs_f64(),
        history: Vec::from(history),
    })
}

/// Keep one admitted curvature pair with the scalars that the two-loop recursion reads.
struct StoredPair {
    /// Accepted displacement s and gradient change y.
    pair: CurvaturePair,
    /// Reciprocal curvature rho = 1/(s^T y), positive by the curvature guard.
    rho: f64,
    /// Initial inverse-Hessian scale (s^T y)/(y^T y) when this pair is the newest.
    scale: f64,
}

/// Apply the two-loop inverse-Hessian recursion to finite gradients and guarded secant pairs.
///
/// The first loop runs from the newest pair to the oldest: alpha_i = rho_i s_i^T q, then
/// q = q - alpha_i y_i. The middle step scales q by (s^T y)/(y^T y) of the newest pair. The
/// second loop runs from the oldest pair to the newest: beta_i = rho_i y_i^T r, then
/// r = r + (alpha_i - beta_i) s_i. Return -r and the scale. Both updates run in place.
fn two_loop_direction(gradient: &Array1<f64>, memory: &[StoredPair]) -> (Array1<f64>, f64) {
    let mut reduced = gradient.clone();
    let mut alpha = vec![0.0; memory.len()];
    for i in (0..memory.len()).rev() {
        let pair = &memory[i].pair;
        alpha[i] = memory[i].rho * pair.step.dot(&reduced);
        reduced.scaled_add(-alpha[i], &pair.gradient_change);
    }
    let scale = memory.last().map_or(1.0, |stored| stored.scale);
    let mut product = reduced * scale;
    for i in 0..memory.len() {
        let pair = &memory[i].pair;
        let beta = memory[i].rho * pair.gradient_change.dot(&product);
        product.scaled_add(alpha[i] - beta, &pair.step);
    }
    (-product, scale)
}

/// Return the first Armijo trial: 1, or `min(1, 1/||d||)` for an empty memory when requested.
fn first_trial(
    options: &LimitedMemoryBfgsOptions,
    memory: &[StoredPair],
    direction: &Array1<f64>,
) -> f64 {
    if !options.adaptive_initial_step || !memory.is_empty() {
        return 1.0;
    }
    let length = stable_norm(direction);
    if length > 1.0 { 1.0 / length } else { 1.0 }
}

/// Keep the current or accepted finite design and distinguish budget from search failure.
struct SearchOutcome {
    point: Array1<f64>,
    value: f64,
    result: LineSearchResult,
    accepted_gradient: Option<RecordedDerivative<Array1<f64>>>,
    budget_exhausted: bool,
    no_representable_progress: bool,
}

/// Search one feasible ray with the configured policy and trusted endpoint observation.
#[allow(clippy::too_many_arguments)]
fn search_direction(
    objective: &mut CountedObjective<'_>,
    point: &Array1<f64>,
    value: f64,
    gradient: &Array1<f64>,
    direction: &Array1<f64>,
    bounds: &PointBounds,
    options: &LimitedMemoryBfgsOptions,
    initial_step: f64,
    diagnostics: bool,
    trial_gradient: &mut TrialDerivative<'_>,
) -> Result<SearchOutcome> {
    let maximum = maximum_step(point, direction, bounds);
    let domain = LineDomain {
        start: point,
        direction,
        maximum_step: maximum,
        bounds: Some(bounds),
        snap_faces: true,
    };
    let settings = LineSearchOptions::Armijo(BacktrackingOptions {
        sufficient_decrease_fraction: options.sufficient_decrease_fraction,
        step_contraction_factor: options.step_contraction_factor,
        max_iterations: options.max_line_search_iterations,
        initial_step,
        line_slope_estimate: false,
        retain_history: diagnostics,
    });
    let mut accepted_gradient = None;
    let selected = search_counted(
        objective,
        &domain,
        gradient,
        options.line_search.as_ref().unwrap_or(&settings),
        value,
        diagnostics,
        trial_gradient,
        &mut accepted_gradient,
    )?;
    let mut outcome = SearchOutcome {
        point: point.clone(),
        value,
        result: LineSearchResult {
            step_size: selected.step_size,
            converged: selected.converged,
            n_trials: selected.n_evaluations,
            iterations: selected.history,
            acceptance_condition: selected.acceptance_condition,
            n_gradient_evaluations: selected.n_gradient_evaluations,
            wolfe_options: selected.wolfe_options,
            accepted_trial: selected.accepted_trial,
            last_rejected_trial: selected.last_rejected_trial,
        },
        accepted_gradient,
        budget_exhausted: selected.budget_exhausted,
        no_representable_progress: false,
    };
    if outcome.budget_exhausted || !outcome.result.converged {
        return Ok(outcome);
    }
    let endpoint = bounded_step_point(point, selected.step_size, direction, bounds);
    if endpoint == *point {
        outcome.no_representable_progress = true;
    } else {
        let observed = if endpoint == selected.point {
            selected.objective_value
        } else {
            None
        };
        let scalar = match observed {
            Some(value) => Some(value),
            None => objective.evaluate(endpoint.view())?,
        };
        let Some(scalar) = scalar else {
            outcome.budget_exhausted = true;
            return Ok(outcome);
        };
        outcome.point = endpoint;
        outcome.value = scalar;
    }
    Ok(outcome)
}

/// Describe each ordinary termination without implying unproved convergence or general feasibility.
fn status_message(status: OptimizationStatus) -> &'static str {
    match status {
        OptimizationStatus::Converged => {
            "Projected gradient is within tolerance. Feasibility covers the supplied box only."
        }
        OptimizationStatus::MaxIterations => {
            "Maximum attempted optimization steps reached without a stationarity certificate."
        }
        OptimizationStatus::MaxEvaluations => {
            "Objective evaluation budget exhausted. No call exceeded the configured limit."
        }
        OptimizationStatus::NoFeasibleStep => {
            "The line search accepted no feasible step before stationarity."
        }
        OptimizationStatus::NoRepresentableProgress => {
            "The attempted nonstationary step cannot change stored bounded coordinates."
        }
        OptimizationStatus::Stopped => {
            "Stopped by the progress callback without a convergence certificate."
        }
        OptimizationStatus::NumericalError => {
            "Arithmetic could not produce finite stationarity or feasible descent evidence."
        }
        OptimizationStatus::Stalled => {
            "Progress stopped before projected stationarity was established."
        }
        OptimizationStatus::PoolSizeStable => {
            "The number of candidate minima stayed constant across refinements."
        }
        OptimizationStatus::ResidualStationary => {
            "The residual is stationary but exceeds the root tolerance."
        }
        OptimizationStatus::Optimal => "A method-specific optimum certificate was established.",
        OptimizationStatus::ObjectiveThreshold => "The requested objective threshold was reached.",
        OptimizationStatus::Infeasible => "No feasible solution was obtained.",
        OptimizationStatus::DualInfeasible => "A verified direction proves dual infeasibility.",
        OptimizationStatus::Unbounded => "The objective is unbounded along an improving direction.",
        OptimizationStatus::EvaluationsCompleted => "The supplied design sweep completed.",
        OptimizationStatus::NoFiniteCandidate => "No finite objective candidate was available.",
        OptimizationStatus::FinalObjectiveThresholdFailed => {
            "The qualifying observation did not meet the objective threshold."
        }
        OptimizationStatus::RejectedDesign => "The qualifying observation rejected the design.",
        OptimizationStatus::FinalFeasibilityFailed => {
            "The qualifying observation did not meet feasibility requirements."
        }
        OptimizationStatus::BestFeasibleSelected => {
            "An earlier observed feasible design was selected."
        }
        OptimizationStatus::MaxModelFits => "The model-fit budget denied a model fit.",
        OptimizationStatus::MaxAcquisitionRows => {
            "The acquisition-row budget denied an acquisition request."
        }
    }
}
