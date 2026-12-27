//! Feasible directions for smooth minimization with inequalities.
//!
//! At a feasible point, a direction that lowers the objective and moves inside
//! every active constraint permits a short feasible step. A linear program (LP)
//! finds the largest common improvement margin `b`. Both variants require
//! `grad(f) · d + b <= 0` and normalize the direction by `-1 <= d <= 1`.
//! Fixed coordinates drop out. Each finite bound of a free coordinate adds a
//! row in the same form as an inequality `g(x) <= 0`.
//!
//! * Topkis and Veinott (1967, doi:10.1137/0305018) require
//!   `g(x) + grad(g) · d + b <= 0` for every inequality. Thus an inactive row
//!   permits motion in proportion to its slack. Their variable `z` equals `-b`.
//! * Zoutendijk (1960, *Methods of Feasible Directions*) requires
//!   `grad(g) · d + theta * b <= 0` only for rows with `g(x) >= -epsilon`.
//!   The positive push-off factor `theta` controls how far the direction points
//!   inward. A small margin triggers a smaller epsilon and another LP. The
//!   plain method can jam when an omitted constraint repeatedly cuts the step
//!   short. Topkis-Veinott is the default because it keeps these rows.
//!
//! Many directions can attain the same margin. A vertex of the optimal face
//! can cause needless motion along a level set. The solver tries the shortest
//! direction that achieves the objective slope and keeps it if all LP rows
//! still hold. An Armijo search then halves the trial length until the actual
//! constraints hold and the objective decreases sufficiently. Only the direction
//! has the unit limit. Numerical derivative probes respect the box but may cross
//! an inequality.
//!
//! A zero optimum in exact arithmetic (with zero epsilon for Zoutendijk) rules
//! out simultaneous strict descent. This is the Fritz John condition. It can
//! hold with feasible objective descent when an active gradient vanishes.
//! The solver also needs the independent first-order check of
//! [`crate::constrained`]. Both tests depend on scaling and derivative accuracy.
//! Neither proves a minimum.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{collections::VecDeque, time::Instant};

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, Axis, Slice, array};

use super::{
    ConstrainedCallbacks, ConstrainedIteration, ConstrainedOptimizationResult, ConstrainedOptions,
    ConstrainedProgressCallback, FinalCheck, ModelCalls, ModelPoint, NonlinearConstraints,
    StationarityOptions, derivative_counts, finish, keeps_records, known_derivatives,
    linearization_record, model_derivatives_with, nonnegative, positive, qualify_stop,
    validate_problem_with_empty, validate_sweep_offsets,
};
use crate::accounting::{EvaluationBudget, EvaluationLedger};
use crate::differentiation::{CoordinateControl, validate_evaluation_batch_size};
use crate::merit::merit_record;
use crate::programming::{
    LinearConstraints, LinearProgram, ProgramBounds, SimplexOptions, solve_linear_program,
};
use crate::{EvaluationOptions, Objective, ObjectiveEvaluation, OptimizationStatus, PointBounds};

/// Select which inequalities enter the direction LP.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FeasibleDirectionsVariant {
    /// Keep every inequality with its current slack.
    #[default]
    TopkisVeinott,
    /// Keep rows within the current activity tolerance.
    Zoutendijk,
}

impl FeasibleDirectionsVariant {
    /// Both choices in declaration order.
    pub const ALL: [Self; 2] = [Self::TopkisVeinott, Self::Zoutendijk];

    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TopkisVeinott => "topkis-veinott",
            Self::Zoutendijk => "zoutendijk",
        }
    }

    /// Parse a shared name using [`designopt_core::choice_names`].
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|variant| {
            designopt_core::choice_names::choice_name_matches(name, variant.as_str())
        })
    }
}
designopt_core::assert_choice_names!(FeasibleDirectionsVariant);

/// Configure [`feasible_directions`] and its derivative and history records.
#[derive(Clone, Debug)]
pub struct FeasibleDirectionsOptions {
    /// Iteration limit, row cap, derivative steps, stencil and history controls.
    /// The default uses [`ConstrainedOptions`] with 500 iterations.
    pub common: ConstrainedOptions,
    /// Rule for constraint rows. The default is Topkis-Veinott.
    pub variant: FeasibleDirectionsVariant,
    /// Zoutendijk only. A positive finite scalar applies to all inequalities.
    /// A vector lists one factor per residual and can append finite lower and
    /// then upper bounds in free coordinate order. Missing factors default to one.
    pub push_off_factors: Option<CoordinateControl>,
    /// Zoutendijk only. Finite nonnegative activity tolerance. None starts at 0.01.
    pub initial_epsilon: Option<f64>,
    /// Absolute tolerance for a zero optimal margin. Finite and nonnegative. Default 1e-8.
    pub tolerance: f64,
    /// Direction LP settings. The default omits pivot history.
    pub simplex_options: SimplexOptions,
    /// Mandatory final verification. The default uses [`StationarityOptions`].
    pub stationarity: StationarityOptions,
    /// Finite positive length before the limit from the bounds. Default 1.
    pub initial_step_size: f64,
    /// Positive trial limit per direction. Default 60.
    pub max_line_search_iterations: usize,
    /// Positive finite scalar or per-coordinate scale of relative steps. Default 1.
    pub typical_x: CoordinateControl,
    /// Scale steps by the larger of the coordinate magnitude and its typical value.
    /// True by default. Absolute steps can round away at large coordinates.
    pub use_relative_step_size: bool,
    /// Positive derivative row cap per callback batch. Default Some(1).
    /// None evaluates a complete sweep per channel in one batch.
    pub evaluation_batch_size: Option<usize>,
    /// General gradient stencil with distinct integer offsets, or None by default.
    /// Requires the central scheme. The final verification uses its nominal stencil.
    pub gradient_relative_points: Option<Array1<f64>>,
    /// General Jacobian offsets, as for the gradient. Default None.
    pub jacobian_relative_points: Option<Array1<f64>>,
    /// Retain the objective decomposition of accepted designs. Default true.
    pub retain_evaluations: bool,
    /// Keep the pre-step linearization. Default true.
    pub retain_derivatives: bool,
    /// Keep numerical derivative probes and values. Default false.
    pub retain_derivative_records: bool,
}

impl Default for FeasibleDirectionsOptions {
    fn default() -> Self {
        Self {
            common: ConstrainedOptions {
                max_iterations: 500,
                ..Default::default()
            },
            variant: FeasibleDirectionsVariant::default(),
            push_off_factors: None,
            initial_epsilon: None,
            tolerance: 1e-8,
            simplex_options: SimplexOptions {
                history_limit: Some(0),
                ..Default::default()
            },
            stationarity: StationarityOptions::default(),
            initial_step_size: 1.0,
            max_line_search_iterations: 60,
            typical_x: 1.0.into(),
            use_relative_step_size: true,
            evaluation_batch_size: Some(1),
            gradient_relative_points: None,
            jacobian_relative_points: None,
            retain_evaluations: true,
            retain_derivatives: true,
            retain_derivative_records: false,
        }
    }
}

impl FeasibleDirectionsOptions {
    /// Validate numerical domains and combinations before any callback.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid controls or Zoutendijk settings on Topkis-Veinott.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        self.stationarity.validate()?;
        self.simplex_options.validate()?;
        self.typical_x.validate("typical_x")?;
        validate_evaluation_batch_size(self.evaluation_batch_size)?;
        validate_sweep_offsets(
            self.common.difference_scheme,
            self.gradient_relative_points.as_ref(),
            self.jacobian_relative_points.as_ref(),
        )?;
        nonnegative("tolerance", self.tolerance)?;
        positive("initial_step_size", self.initial_step_size)?;
        if self.max_line_search_iterations == 0 {
            return Err(DesignOptError::InvalidInput(
                "max_line_search_iterations must be positive".into(),
            ));
        }
        if self.variant != FeasibleDirectionsVariant::Zoutendijk
            && (self.push_off_factors.is_some() || self.initial_epsilon.is_some())
        {
            return Err(DesignOptError::InvalidInput(
                "push_off_factors and initial_epsilon require variant='zoutendijk'.".into(),
            ));
        }
        if let Some(epsilon) = self.initial_epsilon {
            nonnegative("initial_epsilon", epsilon)?;
        }
        if let Some(factors) = &self.push_off_factors {
            factors.validate("push_off_factors").map_err(|_| {
                DesignOptError::InvalidInput(
                    "push_off_factors must be a positive finite scalar or vector.".into(),
                )
            })?;
        }
        Ok(())
    }
}

/// Direction search data in a [`ConstrainedIteration`].
///
/// The iteration's `program_result` holds the last LP before the tie break.
/// Its variables are the free direction components followed by the margin.
/// Its objective is the negative margin.
#[derive(Clone, Debug, serde::Serialize)]
pub struct FeasibleDirectionsDiagnostics {
    /// Direction before the step, with zero entries for fixed coordinates.
    pub direction: Array1<f64>,
    /// Activity tolerance of the last LP. None for Topkis-Veinott.
    pub epsilon: Option<f64>,
    /// Accepted length along the direction. Zero means no step.
    pub step_size: f64,
    /// Trial designs checked for feasibility.
    pub line_search_iterations: usize,
    /// Decomposition at the recorded endpoint when retained.
    pub evaluation: Option<ObjectiveEvaluation>,
}

/// Assemble the common objective row and the selected inequality rows.
/// The zero direction attains zero margin, so a nonnegative margin loses no optimum.
fn direction_program(
    slopes: &Array2<f64>,
    slack: &Array1<f64>,
    theta: &Array1<f64>,
    epsilon: Option<f64>,
) -> Result<LinearProgram> {
    let n = slopes.ncols();
    let selected: Vec<_> = (0..slack.len())
        .filter(|&i| epsilon.is_none_or(|eps| slack[i] <= eps))
        .collect();
    let mut matrix = Array2::zeros((1 + selected.len(), n + 1));
    let mut rhs = Array1::zeros(1 + selected.len());
    for j in 0..n {
        matrix[(0, j)] = slopes[(0, j)];
    }
    matrix[(0, n)] = 1.;
    for (row, &i) in selected.iter().enumerate() {
        for j in 0..n {
            matrix[(row + 1, j)] = slopes[(i + 1, j)];
        }
        if epsilon.is_some() {
            matrix[(row + 1, n)] = theta[i];
        } else {
            matrix[(row + 1, n)] = 1.;
            rhs[row + 1] = slack[i];
        }
    }
    let mut cost = Array1::zeros(n + 1);
    cost[n] = -1.;
    let mut lower = Array1::from_elem(n + 1, -1.);
    let mut upper = Array1::ones(n + 1);
    lower[n] = 0.;
    upper[n] = f64::INFINITY;
    Ok(LinearProgram {
        linear: cost,
        constant: 0.,
        bounds: ProgramBounds::new(lower, upper)?,
        integer_variables: Vec::new(),
        constraints: LinearConstraints::new(
            matrix,
            rhs,
            Array2::zeros((0, n + 1)),
            Array1::zeros(0),
        )?,
    })
}

/// Cauchy-Schwarz gives the shortest direction at slope `-margin` along the
/// negative gradient. Scaling first avoids squaring large or tiny entries.
fn shortest_descent(program: &LinearProgram, margin: f64, vertex: &mut Array1<f64>) {
    let n = vertex.len();
    let rows = &program.constraints.inequality_matrix;
    let slopes = rows.slice_axis(Axis(1), Slice::from(..n));
    let gradient = slopes.row(0);
    let scale = gradient.iter().fold(0.0_f64, |acc, g| acc.max(g.abs()));
    if scale == 0. {
        return;
    }
    let scaled = &gradient / scale;
    let candidate = &scaled * (-(margin / scale) / scaled.dot(&scaled));
    let precision = 32. * f64::EPSILON;
    if candidate.iter().any(|x| !x.is_finite() || x.abs() > 1.)
        || vertex
            .iter()
            .zip(&candidate)
            .all(|(a, b)| (a - b).abs() <= precision)
    {
        return;
    }
    for (i, &rhs) in program.constraints.inequality_rhs.iter().enumerate() {
        let residual = slopes.row(i).dot(&candidate) + rows[(i, n)] * margin - rhs;
        if !residual.is_finite() || residual > precision * rhs.max(margin).max(1.) {
            return;
        }
    }
    *vertex = candidate;
}

/// Minimize a smooth scalar from a feasible start using numerical derivatives.
///
/// `initial_point` is a finite design inside `bounds`. Each inequality must
/// have a nonpositive residual. Infinite and fixed bounds are allowed.
/// For a bound-only problem use [`NonlinearConstraints::bound_only`].
/// [`crate::ObjectiveEvaluator`] can reduce multiple objective columns before
/// the solver sees the scalar. The constraint callback runs before the objective
/// at the start and at line search trials.
///
/// Returns the last accepted observation with verification evidence, counts
/// and retained history. Each progress callback sees one completed record.
/// Returning true stops before a convergence claim.
///
/// # Errors
///
/// Returns `InvalidInput` for invalid controls, equalities or an infeasible start.
/// Model and callback errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_point::PointBounds;
/// use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
/// use designopt_point::feasible_directions::{FeasibleDirectionsOptions, feasible_directions};
/// use ndarray::{ArrayView1, array};
///
/// let mut rows = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.0], array![]);
/// let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
/// let result = feasible_directions(
///     &mut |x: ArrayView1<'_, f64>| Ok(-x[0]),
///     array![0.0].view(),
///     &PointBounds::unbounded(1)?,
///     &mut constraints,
///     &FeasibleDirectionsOptions::default(),
///     None,
/// )?;
/// assert!(result.success && (result.point[0] - 1.0).abs() < 1e-6);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn feasible_directions(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &FeasibleDirectionsOptions,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    feasible_directions_with_callbacks(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        &mut ConstrainedCallbacks::default(),
        progress,
    )
}

/// Run [`feasible_directions`] with optional analytic gradient and Jacobian callbacks.
///
/// The gradient has one finite entry per variable. Jacobian rows follow the
/// inequality order, with one column per variable and a zero-row equality
/// matrix. A missing provider uses bound-aware finite differences.
/// The solver checks stationarity only after the direction LP has a certified
/// zero margin within tolerance. A failed LP gives `NumericalError`.
///
/// # Errors
///
/// As for [`feasible_directions`]. Invalid callback outputs give `Evaluation`.
pub fn feasible_directions_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &FeasibleDirectionsOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    options.validate()?;
    callbacks.validate()?;
    validate_problem_with_empty(initial_point, bounds, constraints, true)?;
    let common = &options.common;
    let check = FinalCheck::new(
        common,
        Some(&options.stationarity),
        options.use_relative_step_size,
        &options.typical_x,
        options.evaluation_batch_size,
    );
    let start = Instant::now();
    let mut calls = ModelCalls {
        objective,
        constraints,
        ledger: EvaluationLedger::new(EvaluationBudget {
            total: common.max_evaluations,
        }),
        counts: derivative_counts(callbacks),
        rejected: 0,
        clips: 0,
        budget_exhausted: false,
        latest: None,
        bound_only_checked: false,
    };
    let mut history = VecDeque::new();
    let residuals = calls.constraint_values(initial_point, bounds)?;
    let initial = if let Some(residuals) = residuals {
        if !residuals.equality.is_empty() {
            return Err(DesignOptError::InvalidInput(
                "feasible_directions supports inequalities only, not equalities.".into(),
            ));
        }
        if residuals.violation() > 0. {
            return Err(DesignOptError::InvalidInput(
                "feasible_directions requires a feasible start with g(x) <= 0.".into(),
            ));
        }
        calls
            .objective_value(initial_point, bounds)?
            .map(|objective| ModelPoint {
                point: initial_point.to_owned(),
                objective,
                residuals,
            })
    } else {
        None
    };
    let Some(initial) = initial else {
        return finish(
            &mut calls,
            initial_point.to_owned(),
            None,
            bounds,
            OptimizationStatus::MaxEvaluations,
            None,
            None,
            Array1::zeros(0),
            Array1::zeros(0),
            0,
            history,
            start,
        );
    };
    let mut current = initial.clone();
    let free: Vec<_> = (0..bounds.dimension())
        .filter(|&j| bounds.lower()[j] < bounds.upper()[j])
        .collect();
    let mut faces = Vec::new();
    for (sign, endpoints) in [(-1., bounds.lower()), (1., bounds.upper())] {
        for (column, &j) in free.iter().enumerate() {
            if endpoints[j].is_finite() {
                faces.push((column, sign, endpoints[j]));
            }
        }
    }
    let n = free.len();
    let m = initial.residuals.inequality.len();
    let mut theta = Array1::ones(m + faces.len());
    match &options.push_off_factors {
        None => {}
        Some(CoordinateControl::Scalar(value)) => theta.fill(*value),
        Some(CoordinateControl::PerCoordinate(values)) => {
            if values.len() != m && values.len() != theta.len() {
                return Err(DesignOptError::InvalidInput(
                    "push_off_factors needs one factor per inequality, optionally including bounds.".into(),
                ));
            }
            theta
                .slice_axis_mut(Axis(0), Slice::from(..values.len()))
                .assign(values);
        }
    }
    let mut epsilon = match options.variant {
        FeasibleDirectionsVariant::TopkisVeinott => None,
        FeasibleDirectionsVariant::Zoutendijk => Some(options.initial_epsilon.unwrap_or(0.01)),
    };
    let mut n_iterations = 0;
    let mut initial_gradient = None;
    let mut last_derivatives = None;
    let mut failure = None;
    let mut status = if current.objective.is_finite() {
        OptimizationStatus::MaxIterations
    } else {
        OptimizationStatus::NumericalError
    };
    'outer: for iteration in 1..=common.max_iterations {
        if status == OptimizationStatus::NumericalError {
            break;
        }
        // 1. Differentiate in full coordinates. A fixed design needs no probes.
        let mut slopes = Array2::zeros((1 + theta.len(), n));
        let mut linearization = None;
        let mut gradient_record = None;
        let mut constraint_jacobian_record = None;
        if n > 0 {
            let gradient_step = CoordinateControl::Scalar(common.gradient_step);
            let jacobian_step = CoordinateControl::Scalar(common.jacobian_step);
            let unused = callbacks.jacobian.take_if(|_| m == 0);
            let sweep = model_derivatives_with(
                &mut calls,
                &current,
                bounds,
                &check.derivatives.sweep(
                    &gradient_step,
                    options.gradient_relative_points.as_ref(),
                    options.retain_derivative_records,
                ),
                &check.derivatives.sweep(
                    &jacobian_step,
                    options.jacobian_relative_points.as_ref(),
                    options.retain_derivative_records,
                ),
                common.difference_scheme,
                callbacks,
            );
            if unused.is_some() {
                callbacks.jacobian = unused;
            }
            let Some(mut derivatives) = sweep? else {
                status = if calls.budget_exhausted {
                    OptimizationStatus::MaxEvaluations
                } else {
                    OptimizationStatus::NumericalError
                };
                break;
            };
            for (column, &j) in free.iter().enumerate() {
                slopes[(0, column)] = derivatives.objective[j];
                for i in 0..m {
                    slopes[(1 + i, column)] = derivatives.inequality[(i, j)];
                }
            }
            if initial_gradient.is_none() {
                initial_gradient = Some(derivatives.objective.clone());
            }
            if options.retain_derivatives && (keeps_records(common) || progress.is_some()) {
                linearization = Some(linearization_record(&current.point, &derivatives));
            }
            gradient_record = derivatives.objective_record.take();
            constraint_jacobian_record = derivatives.constraint_record.take();
            last_derivatives = Some((current.point.clone(), derivatives));
        }
        // 2. Add finite bound rows in lower then upper order. Slack is -g(x).
        let mut slack = Array1::zeros(theta.len());
        for i in 0..m {
            slack[i] = -current.residuals.inequality[i];
        }
        for (i, &(column, sign, bound)) in faces.iter().enumerate() {
            slack[m + i] = sign * (bound - current.point[free[column]]);
            slopes[(1 + m + i, column)] = sign;
        }
        if !slack.iter().all(|s| s.is_finite()) {
            status = OptimizationStatus::NumericalError;
            break;
        }
        let (program, lp, margin) = loop {
            let program = direction_program(&slopes, &slack, &theta, epsilon)?;
            calls.counts.subproblems += 1;
            let lp = match solve_linear_program(&program, &options.simplex_options) {
                Ok(lp) => lp,
                Err(DesignOptError::Numerical(_)) => {
                    status = OptimizationStatus::NumericalError;
                    break 'outer;
                }
                Err(error) => return Err(error),
            };
            let Some(margin) = lp.objective_value.map(|value| -value).filter(|margin| {
                lp.success
                    && lp.status == OptimizationStatus::Optimal
                    && margin.is_finite()
                    && lp.point.iter().all(|x| x.is_finite())
            }) else {
                status = OptimizationStatus::NumericalError;
                failure = Some(lp);
                break 'outer;
            };
            let Some(eps) = epsilon else {
                break (program, lp, margin);
            };
            if eps == 0. || margin > eps.max(options.tolerance) {
                break (program, lp, margin);
            }
            // Drop at least the loosest nearly active row before checking again.
            epsilon = Some(
                0.5 * slack
                    .iter()
                    .copied()
                    .filter(|s| *s <= eps)
                    .fold(0., f64::max),
            );
        };
        // 3. The direction box only normalizes d. Limit alpha by the true bounds.
        let mut reduced = lp.point.slice_axis(Axis(0), Slice::from(..n)).to_owned();
        if margin.abs() > options.tolerance {
            shortest_descent(&program, margin, &mut reduced);
        }
        let mut direction = Array1::zeros(bounds.dimension());
        for (column, &j) in free.iter().enumerate() {
            direction[j] = reduced[column];
        }
        let mut step_size = 0.;
        let mut line_search_iterations = 0;
        if margin.abs() <= options.tolerance {
            status = OptimizationStatus::Converged;
        } else {
            let slope = slopes.row(0).dot(&reduced);
            if !slope.is_finite() || slope >= 0. || margin < 0. {
                status = OptimizationStatus::NumericalError;
                break;
            }
            let mut alpha = options.initial_step_size;
            for (i, &(column, sign, _)) in faces.iter().enumerate() {
                let rate = sign * reduced[column];
                if rate > 0. {
                    alpha = alpha.min(slack[m + i] / rate);
                }
            }
            for _ in 0..options.max_line_search_iterations {
                let trial = &current.point + &(&direction * alpha);
                if trial.iter().any(|x| !x.is_finite()) {
                    alpha *= 0.5;
                    continue;
                }
                let trial = bounds.clip(trial.view())?;
                if trial == current.point {
                    break;
                }
                line_search_iterations += 1;
                let Some(residuals) = calls.constraint_values(trial.view(), bounds)? else {
                    status = OptimizationStatus::MaxEvaluations;
                    break 'outer;
                };
                if residuals.violation() == 0. {
                    let Some(objective) = calls.objective_value(trial.view(), bounds)? else {
                        status = OptimizationStatus::MaxEvaluations;
                        break 'outer;
                    };
                    let target = current.objective + 1e-4 * alpha * slope;
                    if objective < current.objective && objective <= target {
                        current = ModelPoint {
                            point: trial,
                            objective,
                            residuals,
                        };
                        step_size = alpha;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if step_size == 0. {
                status = OptimizationStatus::NoFeasibleStep;
            }
        }
        n_iterations = iteration;
        if keeps_records(common) || progress.is_some() {
            let evaluation = options
                .retain_evaluations
                .then(|| {
                    merit_record(
                        current.point.view(),
                        array![current.objective].view(),
                        None,
                        &EvaluationOptions::default(),
                        true,
                    )
                })
                .transpose()?;
            let record = ConstrainedIteration {
                diagnostics: None,
                iteration,
                point: current.point.clone(),
                objective_value: current.objective,
                constraints: current.residuals.clone(),
                constraint_violation: current.residuals.violation(),
                feasible_directions: Some(FeasibleDirectionsDiagnostics {
                    direction,
                    epsilon,
                    step_size,
                    line_search_iterations,
                    evaluation,
                }),
                gradient_projection: None,
                program_result: Some(lp),
                linearization,
                gradient_record,
                constraint_jacobian_record,
                stationarity: None,
                stationarity_threshold: None,
                complementarity: None,
                inequality_multipliers: Array1::zeros(0),
                equality_multipliers: Array1::zeros(0),
                penalty_parameter: 0.,
                duality_gap: None,
                slp: None,
                sqp: None,
                augmented_lagrangian: None,
                inner_result: None,
                approximation_result: None,
                moving_asymptotes: None,
                hessian_record: None,
                counts: calls.counts,
                elapsed_seconds: start.elapsed().as_secs_f64(),
            };
            let stopped = progress.as_mut().is_some_and(|callback| callback(&record));
            if keeps_records(common) {
                crate::results::retain_record(
                    &mut history,
                    record,
                    common.history_stride,
                    common.history_limit,
                    |r| r.iteration,
                );
            }
            if stopped {
                status = OptimizationStatus::Stopped;
                break;
            }
        }
        if step_size == 0. {
            break;
        }
    }
    let evidence = qualify_stop(
        &mut calls,
        Some(&initial),
        Some(&current),
        initial_gradient.as_ref(),
        bounds,
        &check,
        callbacks,
        &mut status,
        None,
        known_derivatives(
            common.difference_scheme,
            options.gradient_relative_points.as_ref(),
            options.jacobian_relative_points.as_ref(),
            last_derivatives.as_ref(),
        ),
    )?;
    let mut result = finish(
        &mut calls,
        current.point.clone(),
        Some(&current),
        bounds,
        status,
        evidence.as_ref().and_then(|e| e.measure),
        None,
        Array1::zeros(0),
        Array1::zeros(0),
        n_iterations,
        history,
        start,
    )?;
    result.initial_objective_value = Some(initial.objective);
    result.stationarity_threshold = evidence.as_ref().map(|e| e.threshold);
    result.stationarity_evidence = evidence;
    result.subproblem_failure = failure;
    Ok(result)
}
