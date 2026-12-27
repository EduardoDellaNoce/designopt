//! Trust-region sequential quadratic programming (SQP) with a filter.
//!
//! The quadratic program (QP) minimizes the change `gᵀd + dᵀBd/2` subject to
//! linearized constraints. The infinity-norm trust region and design bounds
//! give box limits on the step d. The objective gradient g and a model B of
//! the Lagrangian Hessian describe smooth, deterministic functions. A damped
//! Broyden-Fletcher-Goldfarb-Shanno update preserves positive curvature. Its
//! gradient difference uses the same multipliers at both ends of a step.
//!
//! Each filter entry stores the sum h of positive inequality and absolute
//! equality residuals and the cost f. Against each entry and the current pair,
//! a trial needs a fractional reduction of h or a cost decrease proportional
//! to its violation. A positive predicted reduction makes the step f-type.
//! The actual reduction must then cover a fraction of the prediction.
//! An accepted h-type step adds the old pair and drops pairs it dominates.
//! Rejection keeps the observation and halves the radius.
//!
//! If the linearized constraints conflict with the box, restoration allows
//! one nonnegative violation per constraint. It minimizes their sum plus a
//! quadratic cost for moving. The trial must reduce the actual violation
//! and pass the filter. Restoration repeats while the ordinary QP remains
//! infeasible. A failed start repair with positive residual can also trigger
//! restoration. Neither event rules out feasible designs elsewhere.
//!
//! The Karush-Kuhn-Tucker (KKT) tests use gradients at the current design.
//! Only original design bounds can supply bound multipliers. A separate
//! linear program checks feasible descent as in [`crate::constrained`].
//! Both checks depend on accurate derivatives. Neither proves a minimum.
//!
//! See Fletcher and Leyffer (2002), *Nonlinear programming without a penalty
//! function*, Fletcher et al. (2002), *Global convergence of a trust-region
//! SQP-filter algorithm for general nonlinear programming*, and Algorithm 1
//! in [A brief history of filter methods](https://optimization-online.org/wp-content/uploads/2006/10/1489.pdf).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{collections::VecDeque, time::Instant};

use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, DVector, SVD};
use ndarray::{Array1, Array2, ArrayView1, array};

use super::{
    ConstrainedCallbacks, ConstrainedDiagnostics, ConstrainedIteration,
    ConstrainedOptimizationResult, ConstrainedOptions, ConstrainedProgressCallback, FinalCheck,
    ModelCalls, ModelDerivatives, ModelPoint, NonlinearConstraints, StationarityOptions,
    derivative_counts, finish, keeps_records, known_derivatives, l1_violation,
    linearization_record, linearized_constraints, model_derivatives_with, positive, qualify_stop,
    validate_problem_with_empty, validate_sweep_offsets,
};
use crate::accounting::{EvaluationBudget, EvaluationLedger};
use crate::differentiation::{
    CoordinateControl, damped_bfgs_hessian_update, validate_evaluation_batch_size,
};
use crate::merit::merit_record;
use crate::programming::{
    ActiveSetOptions, LinearConstraints, ProgramBounds, ProgramResult, QuadraticProgram,
    SimplexOptions, solve_quadratic_program,
};
use crate::{EvaluationOptions, Objective, ObjectiveEvaluation, OptimizationStatus, PointBounds};

/// Trust region, acceptance and evidence controls for [`filter_sqp`].
#[derive(Clone, Debug)]
pub struct FilterSqpOptions {
    /// Work limits, first derivatives and history. Default [`ConstrainedOptions`]
    /// with 200 trials, including rejected and restoration trials.
    pub common: ConstrainedOptions,
    /// Positive absolute limit on every KKT residual. Default 1e-6.
    /// The original constraint tolerances must also hold.
    pub tolerance: f64,
    /// Finite positive initial infinity-norm radius. Default 1.
    pub initial_radius: f64,
    /// Smallest permitted radius, positive and at most the initial one. Default 1e-12.
    pub minimum_radius: f64,
    /// Finite upper limit on growth, at least the initial radius. Default 1e6.
    pub maximum_radius: f64,
    /// Required fractional decrease of violation, in (0, 1). Default 1e-5.
    pub violation_reduction: f64,
    /// Required objective decrease per unit of trial violation when the violation
    /// test fails. In (0, 1), default 1e-5.
    pub objective_margin: f64,
    /// Minimum objective reduction ratio for f-type steps, in (0, 1). Default 0.1.
    pub sigma: f64,
    /// Independent verification. Default [`StationarityOptions`] with simplex
    /// tolerances of 1e-11 to resolve differently scaled rows.
    pub stationarity: StationarityOptions,
    /// Step and restoration subproblem controls. Default [`ActiveSetOptions`].
    pub quadratic_program_options: ActiveSetOptions,
    /// Positive scale for each relative difference step. Default 1.
    pub typical_x: CoordinateControl,
    /// Scale each step by the larger of the coordinate magnitude and its typical value.
    /// True by default. Absolute steps can round away at large coordinates.
    pub use_relative_step_size: bool,
    /// Positive row cap per derivative batch. Default Some(1). None admits a full sweep.
    pub evaluation_batch_size: Option<usize>,
    /// Distinct integer gradient offsets for central differences. Default None.
    /// The final check uses its nominal three-point stencil.
    pub gradient_relative_points: Option<Array1<f64>>,
    /// Jacobian offsets as for the gradient. Default None.
    pub jacobian_relative_points: Option<Array1<f64>>,
    /// Keep the objective decomposition of each accepted design. Default true.
    pub retain_evaluations: bool,
    /// Keep the starting linearization of each trial. Default true.
    pub retain_derivatives: bool,
}

impl Default for FilterSqpOptions {
    fn default() -> Self {
        Self {
            common: ConstrainedOptions {
                max_iterations: 200,
                ..Default::default()
            },
            tolerance: 1e-6,
            initial_radius: 1.,
            minimum_radius: 1e-12,
            maximum_radius: 1e6,
            violation_reduction: 1e-5,
            objective_margin: 1e-5,
            sigma: 0.1,
            stationarity: StationarityOptions {
                simplex_options: SimplexOptions {
                    feasibility_tolerance: 1e-11,
                    optimality_tolerance: 1e-11,
                    retain_history: false,
                    ..Default::default()
                },
                ..Default::default()
            },
            quadratic_program_options: ActiveSetOptions::default(),
            typical_x: 1.0.into(),
            use_relative_step_size: true,
            evaluation_batch_size: Some(1),
            gradient_relative_points: None,
            jacobian_relative_points: None,
            retain_evaluations: true,
            retain_derivatives: true,
        }
    }
}

impl FilterSqpOptions {
    /// Check the numerical domains and derivative settings before any model call.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid controls or incompatible radius limits.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        self.stationarity.validate()?;
        self.quadratic_program_options.validate()?;
        self.typical_x.validate("typical_x")?;
        validate_evaluation_batch_size(self.evaluation_batch_size)?;
        validate_sweep_offsets(
            self.common.difference_scheme,
            self.gradient_relative_points.as_ref(),
            self.jacobian_relative_points.as_ref(),
        )?;
        positive("tolerance", self.tolerance)?;
        positive("minimum_radius", self.minimum_radius)?;
        positive("initial_radius", self.initial_radius)?;
        positive("maximum_radius", self.maximum_radius)?;
        if self.minimum_radius > self.initial_radius || self.initial_radius > self.maximum_radius {
            return Err(DesignOptError::InvalidInput(
                "Require minimum_radius <= initial_radius <= maximum_radius.".into(),
            ));
        }
        for (name, value) in [
            ("violation_reduction", self.violation_reduction),
            ("objective_margin", self.objective_margin),
            ("sigma", self.sigma),
        ] {
            if !(0. < value && value < 1.) {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be strictly between zero and one."
                )));
            }
        }
        Ok(())
    }
}

/// One pair retained by the filter, in original units.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct FilterEntry {
    /// Sum of positive inequality and absolute equality residuals.
    pub violation: f64,
    /// Objective at the same design.
    pub objective: f64,
}

/// Original-problem Karush-Kuhn-Tucker residuals and step model multipliers.
#[derive(Clone, Debug, serde::Serialize)]
pub struct FilterSqpKkt {
    /// Largest raw constraint violation. The design stays inside its bounds.
    pub primal_residual: f64,
    /// Infinity norm of the Lagrangian gradient, including original bounds.
    pub stationarity_residual: f64,
    /// Largest negative part of an inequality or bound multiplier.
    pub dual_residual: f64,
    /// Largest absolute multiplier times slack for inequalities and bounds.
    pub complementarity_residual: f64,
    /// One multiplier per inequality in callback order.
    pub inequality_multipliers: Array1<f64>,
    /// One unrestricted multiplier per equality.
    pub equality_multipliers: Array1<f64>,
    /// Multipliers for `lower - x`, one per coordinate.
    pub lower_multipliers: Array1<f64>,
    /// Multipliers for `x - upper`, one per coordinate.
    pub upper_multipliers: Array1<f64>,
}

/// Trial decision and evidence of one [`ConstrainedIteration`].
#[derive(Clone, Debug, serde::Serialize)]
pub struct FilterSqpDiagnostics {
    /// Design before the trial.
    pub starting_point: Array1<f64>,
    /// Proposed design, including rejected trials.
    pub trial_point: Array1<f64>,
    /// Objective at the trial.
    pub trial_objective: f64,
    /// Sum of raw violations at the trial.
    pub trial_violation: f64,
    /// Infinity-norm limit used for this trial.
    pub radius: f64,
    /// Objective (`f`), filter (`h`) or `restoration` trial.
    pub step_type: &'static str,
    /// Model decrease for the proposed step. None during restoration.
    pub predicted_reduction: Option<f64>,
    /// Actual decrease divided by the prediction for f-type steps.
    /// None for other trials or an unrepresentable ratio.
    pub reduction_ratio: Option<f64>,
    /// True when the trial replaced the current design.
    pub accepted: bool,
    /// Filter length after the decision.
    pub filter_size: usize,
    /// Cumulative number of restoration subproblems.
    pub restoration_count: usize,
    /// Native evidence at the starting design. None during restoration.
    pub kkt: Option<FilterSqpKkt>,
    /// Objective decomposition at the retained endpoint, if requested.
    pub evaluation: Option<ObjectiveEvaluation>,
}

/// Fit the nearly active normals before the QP start repair. A zero step
/// can pass the scaled repair test while physical residuals still fail.
fn normal_correction(rows: &LinearConstraints, tolerance: f64) -> Option<Array1<f64>> {
    let n = rows.inequality_matrix.ncols();
    let active: Vec<_> = (0..rows.inequality_rhs.len())
        .filter(|&i| rows.inequality_rhs[i] <= tolerance)
        .collect();
    let m = active.len() + rows.equality_rhs.len();
    let rhs = DVector::from_iterator(
        m,
        active
            .iter()
            .map(|&i| rows.inequality_rhs[i])
            .chain(rows.equality_rhs.iter().copied()),
    );
    if rhs.iter().all(|&b| b == 0.) {
        return Some(Array1::zeros(n));
    }
    let matrix = DMatrix::from_fn(m, n, |i, j| {
        if i < active.len() {
            rows.inequality_matrix[(active[i], j)]
        } else {
            rows.equality_matrix[(i - active.len(), j)]
        }
    });
    let svd = SVD::try_new_unordered(matrix, true, true, f64::EPSILON, 1000)?;
    let cutoff = f64::EPSILON * n.max(m) as f64 * svd.singular_values.amax();
    let step = svd.solve(&rhs, cutoff).ok()?;
    step.iter()
        .all(|v| v.is_finite())
        .then(|| Array1::from_iter(step.iter().copied()))
}

/// Exclude artificial trust faces. Restore multiplier units before testing
/// stationarity at the expansion point, without the model curvature term.
fn original_kkt(
    current: &ModelPoint,
    model: &ModelDerivatives,
    bounds: &PointBounds,
    radius: f64,
    qp: &ProgramResult,
    scale: f64,
    row_map: &[usize],
) -> Option<FilterSqpKkt> {
    let n = current.point.len();
    let mut inequality = Array1::zeros(current.residuals.inequality.len());
    let equality = &qp.equality_multipliers * scale;
    let mut lower = Array1::zeros(n);
    let mut upper = Array1::zeros(n);
    let mut comp = 0.0_f64;
    for (row, &i) in row_map.iter().enumerate() {
        inequality[i] = qp.inequality_multipliers[row] * scale;
        comp = comp.max((inequality[i] * current.residuals.inequality[i]).abs());
    }
    for j in 0..n {
        let low_gap = current.point[j] - bounds.lower()[j];
        let high_gap = bounds.upper()[j] - current.point[j];
        if low_gap <= radius {
            lower[j] = qp.lower_bound_multipliers[j] * scale;
            comp = comp.max((lower[j] * low_gap).abs());
        }
        if high_gap <= radius {
            upper[j] = qp.upper_bound_multipliers[j] * scale;
            comp = comp.max((upper[j] * high_gap).abs());
        }
    }
    let gradient = &model.objective
        + &model.inequality.t().dot(&inequality)
        + model.equality.t().dot(&equality)
        + &upper
        - &lower;
    let nonnegative = inequality.iter().chain(&lower).chain(&upper);
    if !comp.is_finite()
        || nonnegative
            .clone()
            .chain(&equality)
            .chain(&gradient)
            .any(|x| !x.is_finite())
    {
        return None;
    }
    Some(FilterSqpKkt {
        primal_residual: current.residuals.violation(),
        stationarity_residual: gradient.iter().fold(0.0_f64, |v, g| v.max(g.abs())),
        dual_residual: nonnegative.fold(0.0_f64, |v, mu| v.max(-mu)),
        complementarity_residual: comp,
        inequality_multipliers: inequality,
        equality_multipliers: equality,
        lower_multipliers: lower,
        upper_multipliers: upper,
    })
}

/// Minimize the linearized violation plus a movement cost inside the same box.
/// Each equality uses one allowance for both signs of its residual.
fn restore(
    program: &QuadraticProgram,
    violation: f64,
    radius: f64,
    options: &ActiveSetOptions,
) -> Result<ProgramResult> {
    let rows = &program.constraints;
    let n = program.linear.len();
    let m = rows.inequality_rhs.len();
    let p = rows.equality_rhs.len();
    let size = n + m + p;
    let mut matrix = Array2::zeros((m + 2 * p, size));
    let mut rhs = Array1::zeros(m + 2 * p);
    let mut start = Array1::zeros(size);
    for i in 0..m {
        for j in 0..n {
            matrix[(i, j)] = rows.inequality_matrix[(i, j)];
        }
        matrix[(i, n + i)] = -1.;
        rhs[i] = rows.inequality_rhs[i];
        start[n + i] = (-rhs[i]).max(0.);
    }
    for i in 0..p {
        for (row, sign) in [(m + i, 1.), (m + p + i, -1.)] {
            for j in 0..n {
                matrix[(row, j)] = sign * rows.equality_matrix[(i, j)];
            }
            matrix[(row, n + m + i)] = -1.;
            rhs[row] = sign * rows.equality_rhs[i];
        }
        start[n + m + i] = rows.equality_rhs[i].abs();
    }
    // A fixed movement cost can overwhelm small residuals with small derivatives.
    let penalty = (0.1 * violation / n as f64 / radius).min(1.) / radius;
    let mut curvature = Array2::zeros((size, size));
    let mut lower = Array1::zeros(size);
    let mut upper = Array1::from_elem(size, f64::INFINITY);
    let mut linear = Array1::ones(size);
    // Both signs of each equality already force its allowance above the absolute
    // residual. A separate lower bound becomes a dependent blocker at zero.
    for i in 0..p {
        lower[n + m + i] = f64::NEG_INFINITY;
    }
    for j in 0..n {
        lower[j] = program.bounds.lower[j];
        upper[j] = program.bounds.upper[j];
        curvature[(j, j)] = 0.5 * penalty;
        linear[j] = 0.;
    }
    let mut elastic = QuadraticProgram::new(curvature, linear, ProgramBounds::new(lower, upper)?)?;
    elastic.constraints =
        LinearConstraints::new(matrix, rhs, Array2::zeros((0, size)), Array1::zeros(0))?;
    solve_quadratic_program(&elastic, start.view(), options)
}

/// Minimize a smooth objective with a trust-region filter and numerical derivatives.
///
/// Supply one finite initial design inside `bounds`. Fixed and infinite bounds
/// are allowed. The start can violate constraints. For a bound-only problem
/// use [`NonlinearConstraints::bound_only`]. The progress callback sees every
/// completed trial. Returning true stops the search.
///
/// Returns the last accepted observation, filter entries, restoration count
/// and available KKT evidence. Convergence needs the native tests and an
/// independent stationarity check. A failed verification gives `Stalled`.
/// A vanished step or exhausted radius gives `NoFeasibleStep`.
///
/// # Errors
///
/// Invalid inputs and callback contract errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_point::{filter_sqp::{filter_sqp, FilterSqpOptions}, PointBounds};
/// use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
/// use ndarray::{ArrayView1, array};
/// let mut rows = |x: ArrayView1<'_,f64>| ConstraintResiduals::new(array![x[0]-1.], array![]);
/// let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows,None,None)?;
/// let result = filter_sqp(
///     &mut |x: ArrayView1<'_,f64>| Ok((x[0]-2.).powi(2)),
///     array![0.].view(), &PointBounds::unbounded(1)?, &mut constraints,
///     &FilterSqpOptions::default(), None,
/// )?;
/// assert!(result.success && (result.point[0]-1.).abs() < 1e-6);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn filter_sqp(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &FilterSqpOptions,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    filter_sqp_with_callbacks(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        &mut ConstrainedCallbacks::default(),
        progress,
    )
}

/// Run [`filter_sqp`] with optional analytic gradient and Jacobian callbacks.
///
/// The gradient has one finite entry per variable. Jacobian rows follow
/// the inequality and equality callback order. Missing derivatives use
/// bound-aware finite differences.
///
/// # Errors
///
/// As for [`filter_sqp`]. Invalid derivative outputs give `Evaluation`.
pub fn filter_sqp_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &FilterSqpOptions,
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
    let endpoint = calls.evaluate(&initial_point.to_owned())?;
    let initial_objective = endpoint.objective();
    let Some(initial) = endpoint.complete() else {
        let mut result = finish(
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
        )?;
        result.initial_objective_value = initial_objective;
        return Ok(result);
    };
    let n = initial_point.len();
    let mut current = initial.clone();
    let mut curvature = Array2::eye(n);
    let mut model = None;
    let mut secant: Option<(Array1<f64>, ModelDerivatives, FilterSqpKkt)> = None;
    let mut initial_gradient = None;
    let mut kkt = None;
    let mut entries: Vec<FilterEntry> = Vec::new();
    let mut radius = options.initial_radius;
    let mut iteration = 0;
    let mut restoration_count = 0;
    let mut failure = None;
    let mut status = loop {
        let violation = l1_violation(&current.residuals);
        if !current.objective.is_finite() {
            break OptimizationStatus::NoFiniteCandidate;
        }
        if !violation.is_finite() {
            break OptimizationStatus::NumericalError;
        }

        // Rejections change only the step box. Differentiate once per accepted design.
        if model.is_none() {
            let gradient_step = CoordinateControl::Scalar(common.gradient_step);
            let jacobian_step = CoordinateControl::Scalar(common.jacobian_step);
            let Some(new) = model_derivatives_with(
                &mut calls,
                &current,
                bounds,
                &check.derivatives.sweep(
                    &gradient_step,
                    options.gradient_relative_points.as_ref(),
                    false,
                ),
                &check.derivatives.sweep(
                    &jacobian_step,
                    options.jacobian_relative_points.as_ref(),
                    false,
                ),
                common.difference_scheme,
                callbacks,
            )?
            else {
                break if calls.budget_exhausted {
                    OptimizationStatus::MaxEvaluations
                } else {
                    OptimizationStatus::NumericalError
                };
            };
            if initial_gradient.is_none() {
                initial_gradient = Some(new.objective.clone());
            }
            if let Some((point, old, weights)) = secant.take() {
                let change = &new.objective - &old.objective
                    + (&new.inequality - &old.inequality)
                        .t()
                        .dot(&weights.inequality_multipliers)
                    + (&new.equality - &old.equality)
                        .t()
                        .dot(&weights.equality_multipliers);
                if change.iter().any(|g| !g.is_finite()) {
                    break OptimizationStatus::NumericalError;
                }
                let step = &current.point - &point;
                match damped_bfgs_hessian_update(&curvature, step.view(), change.view()) {
                    Ok((next, _)) => curvature = next,
                    Err(DesignOptError::Numerical(_)) => break OptimizationStatus::NumericalError,
                    Err(error) => return Err(error),
                }
            }
            model = Some((current.point.clone(), new));
        }
        let (point, derivative) = model.as_ref().expect("current model");
        let moves = ProgramBounds::new(
            (bounds.lower() - point).mapv(|d| d.max(-radius)),
            (bounds.upper() - point).mapv(|d| d.min(radius)),
        )?;
        let scale = (derivative.objective.iter().map(|g| g.abs()).sum::<f64>() * radius).max(1.);
        if !scale.is_finite() {
            break OptimizationStatus::NumericalError;
        }
        let (rows, row_map) = linearized_constraints(&current, derivative)?;
        let Some(guess) = normal_correction(&rows, options.tolerance) else {
            break OptimizationStatus::NumericalError;
        };
        let mut program = QuadraticProgram::new(
            0.5 * &curvature / scale,
            &derivative.objective / scale,
            moves,
        )?;
        program.constraints = rows;
        calls.counts.subproblems += 1;
        let mut qp = match solve_quadratic_program(
            &program,
            guess.view(),
            &options.quadratic_program_options,
        ) {
            Ok(qp) => qp,
            Err(DesignOptError::Numerical(_)) => break OptimizationStatus::NumericalError,
            Err(error) => return Err(error),
        };
        // A positive Phase I objective may lack a separating certificate.
        // Try restoration then, without claiming that the QP is infeasible.
        let restoring = qp.status == OptimizationStatus::Infeasible
            || (violation > 0.
                && qp.preparation_result.as_ref().is_some_and(|repair| {
                    repair.status == OptimizationStatus::NumericalError
                        && repair
                            .phase_one_objective
                            .is_some_and(|h| h.is_finite() && h > 0.)
                }));
        kkt = None;
        if qp.success {
            let Some(evidence) =
                original_kkt(&current, derivative, bounds, radius, &qp, scale, &row_map)
            else {
                break OptimizationStatus::NumericalError;
            };
            let passed = [
                evidence.primal_residual,
                evidence.stationarity_residual,
                evidence.dual_residual,
                evidence.complementarity_residual,
            ]
            .iter()
            .all(|&v| v <= options.tolerance);
            kkt = Some(evidence);
            if passed && current.residuals.feasible(&calls.constraints.tolerances)? {
                break OptimizationStatus::Converged;
            }
        }
        if iteration == common.max_iterations {
            break OptimizationStatus::MaxIterations;
        }
        if restoring {
            restoration_count += 1;
            calls.counts.subproblems += 1;
            qp = match restore(
                &program,
                violation,
                radius,
                &options.quadratic_program_options,
            ) {
                Ok(qp) => qp,
                Err(DesignOptError::Numerical(_)) => break OptimizationStatus::NumericalError,
                Err(error) => return Err(error),
            };
        }
        if !qp.success {
            failure = Some(qp);
            break OptimizationStatus::NumericalError;
        }

        // Clipping protects callback domains against rounding in the step and sum.
        let candidate = Array1::from_shape_fn(n, |j| {
            point[j] + qp.point[j].clamp(program.bounds.lower[j], program.bounds.upper[j])
        });
        if candidate.iter().any(|v| !v.is_finite()) {
            break OptimizationStatus::NumericalError;
        }
        let candidate = bounds.clip(candidate.view())?;
        let step = &candidate - point;
        if step.iter().all(|&v| v == 0.) {
            break OptimizationStatus::NoFeasibleStep;
        }
        let Some(trial) = calls.evaluate(&candidate)?.complete() else {
            break OptimizationStatus::MaxEvaluations;
        };
        let trial_violation = l1_violation(&trial.residuals);
        let pair = FilterEntry {
            violation,
            objective: current.objective,
        };
        let mut accepted = !trial.rejected()
            && trial_violation.is_finite()
            && entries.iter().chain([&pair]).all(|entry| {
                trial_violation <= (1. - options.violation_reduction) * entry.violation
                    || trial.objective
                        <= entry.objective - options.objective_margin * trial_violation
            });

        // A predicted improvement also needs an adequate actual reduction.
        let mut prediction = None;
        let mut ratio = None;
        let step_type = if restoring {
            accepted &= trial_violation < violation;
            "restoration"
        } else {
            let decrease =
                -(derivative.objective.dot(&step) + 0.5 * step.dot(&curvature.dot(&step)));
            if !decrease.is_finite() {
                break OptimizationStatus::NumericalError;
            }
            prediction = Some(decrease);
            if decrease > 0. {
                let actual_ratio = (current.objective - trial.objective) / decrease;
                ratio = actual_ratio.is_finite().then_some(actual_ratio);
                accepted &= ratio.is_some_and(|r| r >= options.sigma);
                "f"
            } else {
                "h"
            }
        };
        let trial_radius = radius;
        if accepted {
            if step_type != "f" {
                entries.retain(|entry| {
                    entry.violation < violation || entry.objective < current.objective
                });
                entries.push(pair);
            }
            if step.iter().any(|s| s.abs() >= 0.9 * radius) && ratio.is_none_or(|r| r >= 0.75) {
                radius = options.maximum_radius.min(2. * radius);
            }
        } else {
            radius *= 0.5;
        }

        iteration += 1;
        let mut stopped = false;
        if keeps_records(common) || progress.is_some() {
            let kept = if accepted { &trial } else { &current };
            let evaluation = options
                .retain_evaluations
                .then(|| {
                    merit_record(
                        kept.point.view(),
                        array![kept.objective].view(),
                        None,
                        &EvaluationOptions::default(),
                        true,
                    )
                })
                .transpose()?;
            let diagnostics = FilterSqpDiagnostics {
                starting_point: point.clone(),
                trial_point: candidate,
                trial_objective: trial.objective,
                trial_violation,
                radius: trial_radius,
                step_type,
                predicted_reduction: prediction,
                reduction_ratio: ratio,
                accepted,
                filter_size: entries.len(),
                restoration_count,
                kkt: kkt.clone(),
                evaluation,
            };
            let record = ConstrainedIteration {
                diagnostics: Some(Box::new(ConstrainedDiagnostics::FilterSqp(diagnostics))),
                iteration,
                point: kept.point.clone(),
                objective_value: kept.objective,
                constraints: kept.residuals.clone(),
                constraint_violation: kept.residuals.violation(),
                linearization: options
                    .retain_derivatives
                    .then(|| linearization_record(point, derivative)),
                feasible_directions: None,
                gradient_projection: None,
                program_result: None,
                gradient_record: None,
                constraint_jacobian_record: None,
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
            stopped = progress.as_mut().is_some_and(|callback| callback(&record));
            if keeps_records(common) {
                crate::results::retain_record(
                    &mut history,
                    record,
                    common.history_stride,
                    common.history_limit,
                    |r| r.iteration,
                );
            }
        }
        if accepted {
            current = trial;
            let (point, previous) = model.take().expect("accepted model");
            secant = kkt.take().map(|weights| (point, previous, weights));
        }
        if stopped {
            break OptimizationStatus::Stopped;
        }
        if radius < options.minimum_radius {
            break OptimizationStatus::NoFeasibleStep;
        }
    };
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
            model.as_ref(),
        ),
    )?;
    let mut result = finish(
        &mut calls,
        current.point.clone(),
        Some(&current),
        bounds,
        status,
        evidence.as_ref().and_then(|e| e.measure),
        kkt.as_ref().map(|k| k.complementarity_residual),
        kkt.as_ref()
            .map_or_else(|| Array1::zeros(0), |k| k.inequality_multipliers.clone()),
        kkt.as_ref()
            .map_or_else(|| Array1::zeros(0), |k| k.equality_multipliers.clone()),
        iteration,
        history,
        start,
    )?;
    result.initial_objective_value = initial_objective;
    result.stationarity_threshold = evidence.as_ref().map(|e| e.threshold);
    result.stationarity_evidence = evidence;
    result.filter_sqp_kkt = kkt;
    result.filter_entries = entries;
    result.restoration_count = restoration_count;
    if let Some(qp) = failure {
        result.message = format!(
            "Step computation failed ({}). {}",
            qp.status.as_str(),
            qp.message
        );
        result.subproblem_failure = Some(qp);
    } else if status == OptimizationStatus::NoFiniteCandidate {
        result.message = "The objective at the current design is not finite.".into();
    }
    Ok(result)
}
