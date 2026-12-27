//! Primal-dual interior-point minimization with a filter line search.
//!
//! The method follows stationary points of a logarithmic barrier for smooth
//! constrained problems. Positive slacks turn inequalities g <= 0 into g + s = 0.
//! Fixed variables drop out. Each finite bound of a remaining variable or slack
//! contributes a positive distance d and a positive multiplier z. The perturbed
//! Karush-Kuhn-Tucker (KKT) equations require feasibility, stationarity and
//! d times z equal to the current barrier weight mu.
//!
//! Eliminating the bound multiplier steps gives a symmetric indefinite Newton
//! system. A Bunch-Kaufman factorization counts its positive and negative
//! eigenvalues (its inertia). A primal diagonal shift repairs insufficient
//! curvature along the constraint surface. A negative dual shift regularizes
//! dependent constraint rows. Separate step limits keep distances and bound
//! multipliers positive.
//!
//! The Fletcher-Leyffer filter accepts progress in either the sum of absolute
//! residuals or the barrier objective. Close to feasibility, a descent step with
//! sufficient predicted reduction switches to an Armijo test. A second-order
//! correction addresses constraint curvature after a rejection. When the search
//! fails away from feasibility, restoration introduces positive p and q with
//! c - p + q = 0 for the combined residual c. The same Newton loop minimizes
//! the sum of p and q with a decreasing quadratic proximity term. This targets
//! the one-norm of c.
//!
//! After the perturbed equations pass their accuracy test, the method reduces
//! mu monotonically or probes with an affine step. The final zero-target test
//! and an independent linear program check first-order stationarity. Neither
//! proves a minimum. Accuracy depends on scaling, derivative accuracy and
//! constraint regularity. Dense matrices suit small to medium problems.
//! See Wächter and Biegler (2006), doi:10.1007/s10107-004-0559-y.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::barrier::{
    BarrierKkt, MuStrategy, SlackRows, barrier_fraction, barrier_kkt, bound_rows, factor_kkt,
    fraction_to_boundary, lagrangian_hessian, max_abs, mehrotra_probe, push_inside, reduce_mu,
    refit_bound_kkt,
};
use super::{
    ConstrainedCallbacks, ConstrainedDiagnostics, ConstrainedIteration,
    ConstrainedOptimizationResult, ConstrainedOptions, ConstrainedProgressCallback, FinalCheck,
    ModelCalls, ModelDerivatives, ModelPoint, NonlinearConstraints, StationarityOptions,
    derivative_counts, finish, keeps_records, known_derivatives, linearization_record,
    model_derivatives_with, positive, qualify_stop, validate_problem_with_empty,
    validate_sweep_offsets,
};
use crate::accounting::{EvaluationBudget, EvaluationLedger};
use crate::differentiation::{
    CoordinateControl, DEFAULT_HESSIAN_STEP, damped_bfgs_hessian_update,
    validate_evaluation_batch_size, validate_relative_points,
};
use crate::factorization::BunchKaufmanFactorization;
use crate::merit::merit_record;
use crate::{EvaluationOptions, Objective, ObjectiveEvaluation, OptimizationStatus, PointBounds};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, Axis, Slice, array, concatenate};
use std::{collections::VecDeque, time::Instant};

/// Select Lagrangian curvature for the Newton equation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum InteriorPointHessian {
    /// Recompute curvature by callback or finite differences.
    #[default]
    Exact,
    /// Use damped Broyden-Fletcher-Goldfarb-Shanno updates.
    Bfgs,
    /// Rebuild the dense matrix from recent damped secant pairs.
    Lbfgs,
}
impl InteriorPointHessian {
    /// Choices in declaration order.
    pub const ALL: [Self; 3] = [Self::Exact, Self::Bfgs, Self::Lbfgs];
    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Bfgs => "bfgs",
            Self::Lbfgs => "lbfgs",
        }
    }
    /// Parse the shared option name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|mode| designopt_core::choice_names::choice_name_matches(name, mode.as_str()))
    }
}
designopt_core::assert_choice_names!(InteriorPointHessian);

/// Controls for [interior_point].
#[derive(Clone, Debug)]
pub struct InteriorPointOptions {
    /// Work limits, first derivatives and history. Default 200 iterations.
    pub common: ConstrainedOptions,
    /// Barrier reduction strategy. Default monotone.
    pub mu_strategy: MuStrategy,
    /// Finite positive initial barrier parameter. Default 0.1.
    pub initial_mu: f64,
    /// Lagrangian curvature. Default exact. Tradeoff: updates save derivative
    /// calls but can miss negative curvature and require more iterations.
    pub hessian: InteriorPointHessian,
    /// Positive pair count for limited-memory updates. Default 10.
    pub memory: usize,
    /// Initial margin in (0, 0.5), scaled by the larger of one and the absolute
    /// bound and capped at this fraction of the interval width. Also the
    /// minimum initial slack. Default 0.01.
    pub bound_push: f64,
    /// Positive finite limit on the scaled KKT error. Default 1e-6.
    pub tolerance: f64,
    /// Positive finite primal residual limit. Default 1e-6. Source tolerances also apply.
    pub constraint_tolerance: f64,
    /// Positive finite unscaled complementarity limit. Default 1e-6.
    pub complementarity_tolerance: f64,
    /// Mandatory independent first-order verification. Default [StationarityOptions].
    pub stationarity: StationarityOptions,
    /// Positive finite scale for relative derivative steps. Default 1.
    pub typical_x: CoordinateControl,
    /// Scale by coordinate magnitudes and typical values. Default true.
    pub use_relative_step_size: bool,
    /// Positive derivative row cap per batch. Default Some(1). None sends one sweep.
    pub evaluation_batch_size: Option<usize>,
    /// General gradient offsets for central differences. Default None.
    pub gradient_relative_points: Option<Array1<f64>>,
    /// General Jacobian offsets for central differences. Default None.
    pub jacobian_relative_points: Option<Array1<f64>>,
    /// Positive finite second-difference step. Default 1e-4.
    pub hessian_step: f64,
    /// General second-derivative offsets. Default None.
    pub hessian_relative_points: Option<Array1<f64>>,
    /// Use two mixed probes instead of four on a central stencil. Default false.
    /// Tradeoff: fewer rows can change curvature, steps and termination.
    pub two_probe_mixed_derivatives: bool,
    /// Keep accepted scalar decompositions. Default true.
    pub retain_evaluations: bool,
    /// Keep first derivatives at the start of each iteration. Default true.
    pub retain_derivatives: bool,
}

impl Default for InteriorPointOptions {
    fn default() -> Self {
        Self {
            common: ConstrainedOptions {
                max_iterations: 200,
                ..Default::default()
            },
            mu_strategy: MuStrategy::Monotone,
            initial_mu: 0.1,
            hessian: InteriorPointHessian::Exact,
            memory: 10,
            bound_push: 0.01,
            tolerance: 1e-6,
            constraint_tolerance: 1e-6,
            complementarity_tolerance: 1e-6,
            stationarity: StationarityOptions::default(),
            typical_x: 1.0.into(),
            use_relative_step_size: true,
            evaluation_batch_size: Some(1),
            gradient_relative_points: None,
            jacobian_relative_points: None,
            hessian_step: DEFAULT_HESSIAN_STEP,
            hessian_relative_points: None,
            two_probe_mixed_derivatives: false,
            retain_evaluations: true,
            retain_derivatives: true,
        }
    }
}

impl InteriorPointOptions {
    /// Validate numerical domains and stencil combinations before model work.
    ///
    /// # Errors
    ///
    /// Returns an invalid-input error for a control outside its domain.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        self.stationarity.validate()?;
        self.typical_x.validate("typical_x")?;
        validate_evaluation_batch_size(self.evaluation_batch_size)?;
        validate_sweep_offsets(
            self.common.difference_scheme,
            self.gradient_relative_points.as_ref(),
            self.jacobian_relative_points.as_ref(),
        )?;
        validate_relative_points(
            self.hessian_relative_points.as_ref(),
            "hessian_relative_points",
            3,
        )?;
        if self.hessian_relative_points.is_some() && self.two_probe_mixed_derivatives {
            return Err(DesignOptError::InvalidInput(
                "hessian_relative_points require four mixed probes.".into(),
            ));
        }
        for (name, value) in [
            ("tolerance", self.tolerance),
            ("constraint_tolerance", self.constraint_tolerance),
            ("complementarity_tolerance", self.complementarity_tolerance),
            ("initial_mu", self.initial_mu),
            ("bound_push", self.bound_push),
            ("hessian_step", self.hessian_step),
        ] {
            positive(name, value)?;
        }
        if self.bound_push >= 0.5 {
            return Err(DesignOptError::InvalidInput(
                "bound_push must be below 0.5.".into(),
            ));
        }
        if self.memory == 0 {
            return Err(DesignOptError::InvalidInput(
                "memory must be positive.".into(),
            ));
        }
        Ok(())
    }
}

/// Filter search and Newton system of one [ConstrainedIteration].
#[derive(Clone, Debug, serde::Serialize)]
pub struct InteriorPointDiagnostics {
    /// Barrier weight of the search.
    pub mu: f64,
    /// Final primal diagonal shift.
    pub delta_w: f64,
    /// Magnitude of the negative dual diagonal shift.
    pub delta_c: f64,
    /// Successive nonzero pairs of primal and dual shifts tried.
    pub inertia_corrections: Vec<(f64, f64)>,
    /// Applied step length for primal variables.
    pub primal_step: f64,
    /// Applied step length for bound multipliers.
    pub dual_step: f64,
    /// Filter decision, one of "feasibility", "armijo", "correction" or "rejected".
    pub acceptance: String,
    /// True during the auxiliary feasibility solve.
    pub restoration: bool,
    /// Starting residuals of the problem solved in this iteration.
    pub kkt: BarrierKkt,
    /// Scalar decomposition of the accepted endpoint when retained.
    pub evaluation: Option<ObjectiveEvaluation>,
}

struct Restoration {
    anchor: Array1<f64>,
    filter: Vec<(f64, f64)>,
    theta: f64,
    mu: f64,
}

fn residual(
    selection: &SlackRows,
    current: &ModelPoint,
    primal: &Array1<f64>,
    n: usize,
    restoring: bool,
) -> Result<Array1<f64>> {
    let mut c = selection.residual(&current.residuals, primal, n)?;
    if restoring {
        let r = c.len();
        let start = primal.len() - 2 * r;
        for i in 0..r {
            c[i] += primal[start + r + i] - primal[start + i];
        }
    }
    Ok(c)
}

fn barrier_objective(
    current: &ModelPoint,
    primal: &Array1<f64>,
    distances: &Array1<f64>,
    mu: f64,
    restore: Option<&Restoration>,
) -> f64 {
    let value = if let Some(saved) = restore {
        let (original, elastic) = primal.view().split_at(Axis(0), saved.anchor.len());
        let delta = &original - &saved.anchor;
        elastic.sum() + 0.5 * mu * delta.dot(&delta)
    } else {
        current.objective
    };
    value - mu * distances.mapv(f64::ln).sum()
}

fn acceptable(theta: f64, phi: f64, entries: &[(f64, f64)]) -> bool {
    entries.iter().all(|&(violation, objective)| {
        theta <= (1. - 1e-5) * violation || phi <= objective - 1e-5 * violation
    })
}

struct Trial {
    observation: ModelPoint,
    primal: Array1<f64>,
    alpha: f64,
    acceptance: &'static str,
}

#[allow(
    clippy::too_many_arguments,
    reason = "The search shares the current factors, model and filter without copying them."
)]
fn filter_search(
    calls: &mut ModelCalls<'_, '_>,
    current: &ModelPoint,
    primal: &Array1<f64>,
    free: &[usize],
    selection: &SlackRows,
    restore: Option<&Restoration>,
    entries: &mut Vec<(f64, f64)>,
    mu: f64,
    rows: &Array2<f64>,
    rhs: &Array1<f64>,
    direction: &Array1<f64>,
    slope: f64,
    factors: &BunchKaufmanFactorization,
) -> Result<Option<Trial>> {
    let n = free.len();
    let distances = rows.dot(primal) - rhs;
    let theta = residual(selection, current, primal, n, restore.is_some())?
        .mapv(f64::abs)
        .sum();
    let phi = barrier_objective(current, primal, &distances, mu, restore);
    if !theta.is_finite() || !phi.is_finite() || !slope.is_finite() {
        return Err(DesignOptError::Numerical(
            "The filter objective, violation or slope is unavailable.".into(),
        ));
    }
    let tau = barrier_fraction(mu);
    let mut alpha = fraction_to_boundary(&distances, &rows.dot(direction), tau)?;
    let mut correction: Option<Array1<f64>> = None;
    for attempt in 0..48 {
        let mut trial = primal + &(direction * alpha);
        if let Some(extra) = &correction {
            trial += extra;
        }
        let gaps = rows.dot(&trial) - rhs;
        if trial.iter().all(|v| v.is_finite())
            && gaps
                .iter()
                .zip(&distances)
                .all(|(&g, &d)| g > 0. && g >= (1. - tau) * d * (1. - 1e-6))
        {
            let mut point = current.point.clone();
            for (k, &j) in free.iter().enumerate() {
                point[j] = trial[k];
            }
            let candidate = if point == current.point {
                current.clone()
            } else {
                let Some(observation) = calls.evaluate(&point)?.complete() else {
                    return Ok(None);
                };
                observation
            };
            if candidate.rejected() {
                alpha *= 0.5;
                correction = None;
                continue;
            }
            let c = residual(selection, &candidate, &trial, n, restore.is_some())?;
            let violation = c.mapv(f64::abs).sum();
            let objective = barrier_objective(&candidate, &trial, &gaps, mu, restore);
            if objective.is_finite() && violation.is_finite() {
                let switch = slope < 0.
                    && theta <= 1e-4
                    && (alpha * -slope) * (-slope).powf(0.1) > theta.powf(2.3);
                let armijo = objective <= phi + 1e-4 * alpha * slope + 1e-14 * phi.abs().max(1.);
                let improves = violation <= (1. - 1e-5) * theta || objective <= phi - 1e-5 * theta;
                if acceptable(violation, objective, entries)
                    && if switch { armijo } else { improves }
                {
                    if !switch && theta > 0. {
                        entries.push((theta, phi));
                    }
                    let acceptance = if correction.is_some() {
                        "correction"
                    } else if switch {
                        "armijo"
                    } else {
                        "feasibility"
                    };
                    return Ok(Some(Trial {
                        observation: candidate,
                        primal: trial,
                        alpha,
                        acceptance,
                    }));
                }
                // Retry a rejected first trial with one correction for nonlinear residuals.
                if attempt == 0 && violation > theta && !c.is_empty() {
                    calls.counts.subproblems += 1;
                    let right = concatenate![Axis(0), Array1::<f64>::zeros(trial.len()), -c];
                    correction = Some(
                        factors
                            .solve(right.view())?
                            .slice_axis(Axis(0), Slice::from(..trial.len()))
                            .to_owned(),
                    );
                    continue;
                }
            }
        }
        alpha *= 0.5;
        correction = None;
    }
    Ok(None)
}

/// Check a subgradient of the original violation without the restoration proximity term.
fn violation_stationary(
    bounds: &PointBounds,
    current: &ModelPoint,
    derivatives: &ModelDerivatives,
    y: &Array1<f64>,
    tolerance: f64,
) -> bool {
    let values = &current.residuals;
    let m = values.inequality.len();
    let inequality = Array1::from_iter(values.inequality.iter().enumerate().map(|(i, &g)| {
        if g.abs() > tolerance {
            f64::from(g > 0.)
        } else {
            y[i].clamp(0., 1.)
        }
    }));
    let equality = Array1::from_iter(values.equality.iter().enumerate().map(|(i, &h)| {
        if h.abs() > tolerance {
            h.signum()
        } else {
            y[m + i].clamp(-1., 1.)
        }
    }));
    let gradient =
        derivatives.inequality.t().dot(&inequality) + derivatives.equality.t().dot(&equality);
    gradient.iter().enumerate().all(|(j, &g)| {
        g.is_finite()
            && (-g)
                .clamp(
                    bounds.lower()[j] - current.point[j],
                    bounds.upper()[j] - current.point[j],
                )
                .abs()
                <= tolerance
    })
}

struct Curvature {
    matrix: Array2<f64>,
    pairs: VecDeque<(Array1<f64>, Array1<f64>)>,
}
impl Curvature {
    fn new(n: usize) -> Self {
        Self {
            matrix: Array2::eye(n),
            pairs: VecDeque::new(),
        }
    }
    fn update(
        &mut self,
        options: &InteriorPointOptions,
        step: Array1<f64>,
        change: Array1<f64>,
    ) -> Result<()> {
        if step.iter().all(|&x| x == 0.) {
            return Ok(());
        }
        if options.hessian == InteriorPointHessian::Lbfgs {
            self.matrix = Array2::eye(step.len());
            self.pairs.push_back((step, change));
            if self.pairs.len() > options.memory {
                self.pairs.pop_front();
            }
            for (s, y) in &self.pairs {
                self.matrix = damped_bfgs_hessian_update(&self.matrix, s.view(), y.view())?.0;
            }
        } else {
            self.matrix = damped_bfgs_hessian_update(&self.matrix, step.view(), change.view())?.0;
        }
        Ok(())
    }
}

/// Minimize a smooth scalar objective by a primal-dual filter line search.
///
/// Supply one finite starting point inside the bounds. Other constraints may
/// be violated. Infinite and fixed bounds are allowed. Use
/// [NonlinearConstraints::bound_only] without residuals. The progress callback
/// sees each completed iteration. Returning true stops before a convergence claim.
///
/// With [rejection](NonlinearConstraints::with_rejection), negative-infinite
/// inequalities have no slacks and their multipliers are zero. The set of
/// these rows must stay constant after the interior start. A change at an
/// otherwise admissible trial makes the Newton model invalid and returns
/// [OptimizationStatus::NumericalError].
///
/// The result holds the last accepted design and the original residuals.
/// Convergence requires the KKT tests, physical feasibility and independent
/// first-order verification. An infeasible stationary candidate after restoration
/// does not prove that the problem is infeasible.
///
/// # Errors
///
/// Invalid controls and malformed callback responses return errors.
/// Numerical failure and exhausted budgets give unsuccessful results.
///
/// # Examples
///
/// ```
/// use designopt_point::PointBounds;
/// use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
/// use designopt_point::interior_point::{InteriorPointOptions, interior_point};
/// use ndarray::{ArrayView1, array};
///
/// let mut rows = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.], array![]);
/// let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
/// let result = interior_point(
///     &mut |x: ArrayView1<'_, f64>| Ok((x[0] - 2.).powi(2)),
///     array![0.].view(), &PointBounds::unbounded(1)?, &mut constraints,
///     &InteriorPointOptions::default(), None,
/// )?;
/// assert!(result.success && (result.point[0] - 1.).abs() < 1e-6);
/// # Ok::<(), designopt_core::DesignOptError>(())
/// ```
pub fn interior_point(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &InteriorPointOptions,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    interior_point_with_callbacks(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        &mut ConstrainedCallbacks::default(),
        progress,
    )
}

/// Run [interior_point] with optional analytic gradient, Jacobian and Lagrangian Hessian.
///
/// Missing providers use bound-aware finite differences. The Lagrangian
/// Hessian provider receives the design, inequality and equality multipliers.
///
/// # Errors
///
/// As for [interior_point]. An explicit Hessian requires [InteriorPointHessian::Exact].
pub fn interior_point_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &InteriorPointOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    use OptimizationStatus::{
        Converged, Infeasible, MaxEvaluations, MaxIterations, NumericalError, Stalled, Stopped,
    };
    options.validate()?;
    callbacks.validate()?;
    validate_problem_with_empty(initial_point, bounds, constraints, true)?;
    if callbacks.lagrangian_hessian.is_some() && options.hessian != InteriorPointHessian::Exact {
        return Err(DesignOptError::InvalidInput(
            "lagrangian_hessian requires exact curvature.".into(),
        ));
    }
    if callbacks.hessian.is_some() {
        return Err(DesignOptError::InvalidInput(
            "Use lagrangian_hessian to supply interior-point curvature.".into(),
        ));
    }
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
    if callbacks.lagrangian_hessian.is_some() {
        calls.counts.analytic_hessian = Some(0);
    }
    let mut history = VecDeque::new();
    let endpoint = calls.evaluate(&initial_point.to_owned())?;
    let initial_value = endpoint.objective();
    let Some(initial) = endpoint.complete() else {
        let mut result = finish(
            &mut calls,
            initial_point.to_owned(),
            None,
            bounds,
            MaxEvaluations,
            None,
            None,
            Array1::zeros(0),
            Array1::zeros(0),
            0,
            history,
            start,
        )?;
        result.initial_objective_value = initial_value;
        result.objective_value = initial_value;
        return Ok(result);
    };
    let mut current = initial.clone();
    let free: Vec<_> = (0..bounds.dimension())
        .filter(|&j| bounds.lower()[j] < bounds.upper()[j])
        .collect();
    let n = free.len();
    let physical_count = initial.residuals.inequality.len();
    let mut completed = 0;
    let mut initial_gradient = None;
    let mut latest: Option<(Array1<f64>, ModelDerivatives)> = None;
    let mut evidence = None;
    let mut inequality_multipliers = None;
    let mut infeasible_candidate = false;

    // Numerical failure still qualifies the last accepted observation.
    let outcome = (|| -> Result<OptimizationStatus> {
        if current.rejected() {
            return Ok(NumericalError);
        }
        if n == 0 {
            let kkt = BarrierKkt::fixed(current.residuals.violation());
            evidence = Some(kkt);
            return Ok(
                if !current.residuals.feasible(&calls.constraints.tolerances)? {
                    Infeasible
                } else if kkt.meets_tolerances(
                    options.tolerance,
                    options.constraint_tolerance,
                    options.complementarity_tolerance,
                ) {
                    Converged
                } else {
                    Stalled
                },
            );
        }
        if common.max_iterations == 0 {
            return Ok(MaxIterations);
        }
        let point = push_inside(&initial.point, bounds, options.bound_push)?;
        if point != initial.point {
            let Some(interior) = calls.evaluate(&point)?.complete() else {
                return Ok(MaxEvaluations);
            };
            if interior.rejected() {
                return Ok(NumericalError);
            }
            current = interior;
        }
        let selection = SlackRows::new(&current.residuals);
        let slacks = selection.initial_slacks(&current.residuals, options.bound_push);
        let m = slacks.len();
        let r = m + current.residuals.equality.len();
        let mut primal = concatenate![Axis(0), current.point.select(Axis(0), &free), slacks];
        let (mut rows, mut rhs) = bound_rows(bounds, &free, m);
        let mut y = Array1::<f64>::zeros(r);
        let mut z = Array1::<f64>::ones(rows.nrows());
        let mut mu = if z.is_empty() { 0. } else { options.initial_mu };
        let floor = 0.001 * options.tolerance.min(options.complementarity_tolerance);
        let mut entries = Vec::new();
        let mut restore: Option<Restoration> = None;
        let mut curvature = Curvature::new(n);
        let gradient_step = CoordinateControl::Scalar(common.gradient_step);
        let jacobian_step = CoordinateControl::Scalar(common.jacobian_step);
        let hessian_step = CoordinateControl::Scalar(options.hessian_step);
        loop {
            let restoring = restore.is_some();
            let distances = rows.dot(&primal) - &rhs;
            if distances.iter().any(|&v| !v.is_finite() || v <= 0.) {
                return Ok(NumericalError);
            }

            // 1. Differentiate in original coordinates, then append slack and elastic columns.
            let Some(derivatives) = model_derivatives_with(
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
                return Ok(if calls.budget_exhausted {
                    MaxEvaluations
                } else {
                    NumericalError
                });
            };
            if completed == 0 && current.point == initial.point {
                initial_gradient = Some(derivatives.objective.clone());
            }
            let previous = latest.replace((current.point.clone(), derivatives));
            let (origin, derivatives) = latest
                .as_ref()
                .expect("the current linearization was just stored");
            let c = residual(&selection, &current, &primal, n, restoring)?;
            let mut jacobian = selection.jacobian(derivatives, &free);
            let mut gradient = concatenate![
                Axis(0),
                derivatives.objective.select(Axis(0), &free),
                Array1::<f64>::zeros(m)
            ];
            if let Some(saved) = &restore {
                let identity = Array2::<f64>::eye(r);
                jacobian = concatenate![Axis(1), jacobian, -&identity, identity];
                let base = primal.slice_axis(Axis(0), Slice::from(..n + m));
                gradient = concatenate![
                    Axis(0),
                    (&base - &saved.anchor) * mu,
                    Array1::<f64>::ones(2 * r)
                ];
            }
            let lagrangian = &gradient + &jacobian.t().dot(&y);
            let mut dual = &lagrangian - rows.t().dot(&z);
            let mut kkt = barrier_kkt(&c, &dual, &distances, &y, &z, mu)?;
            let full_y = selection.expand(&y);
            let feasible = current.residuals.feasible(&calls.constraints.tolerances)?;
            if !restoring {
                evidence = Some(kkt);
                inequality_multipliers = Some(
                    full_y
                        .slice_axis(Axis(0), Slice::from(..physical_count))
                        .mapv(|v| v.max(0.)),
                );
                if feasible
                    && let Some(verified) = kkt.verified(
                        options.tolerance,
                        options.constraint_tolerance,
                        options.complementarity_tolerance,
                        || refit_bound_kkt(&c, &lagrangian, &rows, &distances, &y, mu),
                    )
                {
                    evidence = Some(verified);
                    return Ok(Converged);
                }
            } else if kkt.scaled_error <= options.tolerance
                && !feasible
                && current.residuals.violation() > options.constraint_tolerance
                && violation_stationary(bounds, &current, derivatives, &full_y, options.tolerance)
            {
                infeasible_candidate = true;
                return Ok(Infeasible);
            }
            if completed >= common.max_iterations {
                return Ok(MaxIterations);
            }

            // 2. Add the eliminated bound curvature and correct the Newton inertia.
            if options.hessian == InteriorPointHessian::Exact {
                let Some(full) = lagrangian_hessian(
                    &mut calls,
                    &current,
                    bounds,
                    &full_y,
                    check.derivatives.sweep(
                        &hessian_step,
                        options.hessian_relative_points.as_ref(),
                        false,
                    ),
                    options.two_probe_mixed_derivatives,
                    callbacks,
                    !restoring,
                )?
                else {
                    return Ok(if calls.budget_exhausted {
                        MaxEvaluations
                    } else {
                        NumericalError
                    });
                };
                curvature.matrix = full.select(Axis(0), &free).select(Axis(1), &free);
            } else if let Some((old_point, old)) = previous {
                // Use the newest multipliers at both ends of a secant.
                let dx = (origin - old_point).select(Axis(0), &free);
                let (ineq, eq) = full_y.view().split_at(Axis(0), physical_count);
                let mut change = (&derivatives.inequality - &old.inequality).t().dot(&ineq)
                    + (&derivatives.equality - &old.equality).t().dot(&eq);
                if !restoring {
                    change += &(&derivatives.objective - &old.objective);
                }
                curvature.update(options, dx, change.select(Axis(0), &free))?;
            }
            let diagonal = rows.mapv(|v| v * v).t().dot(&(&z / &distances));
            let mut augmented = Array2::from_diag(&diagonal);
            for ((i, j), &v) in curvature.matrix.indexed_iter() {
                augmented[(i, j)] += v;
            }
            if restoring {
                for j in 0..n + m {
                    augmented[(j, j)] += mu;
                }
            }
            let mut system = factor_kkt(&augmented, &jacobian, mu)?;
            let mut shifts = system.corrections.last().copied().unwrap_or_default();

            // 3. Reuse the factors for a possible affine probe and the centered step.
            if mu > floor && kkt.barrier_error <= 10. * mu {
                let probe = if options.mu_strategy == MuStrategy::Adaptive {
                    calls.counts.subproblems += 1;
                    let right = concatenate![Axis(0), -&gradient - jacobian.t().dot(&y), -&c];
                    let affine = system.factors.solve(right.view())?;
                    let change = rows.dot(&affine.slice_axis(Axis(0), Slice::from(..primal.len())));
                    let dz = -&z * (&change / &distances + 1.);
                    Some(mehrotra_probe(&distances, &z, &change, &dz)?)
                } else {
                    None
                };
                let old_mu = mu;
                mu = reduce_mu(mu, floor, probe);
                entries.clear();
                if let Some(saved) = &restore {
                    for j in 0..n + m {
                        gradient[j] = mu * (primal[j] - saved.anchor[j]);
                        augmented[(j, j)] += mu - old_mu;
                    }
                    dual = &gradient + &jacobian.t().dot(&y) - rows.t().dot(&z);
                    let updated = factor_kkt(&augmented, &jacobian, mu)?;
                    shifts = updated.corrections.last().copied().unwrap_or_default();
                    system.factors = updated.factors;
                    system.corrections.extend(updated.corrections);
                }
                kkt = barrier_kkt(&c, &dual, &distances, &y, &z, mu)?;
            }
            let barrier_gradient = gradient - rows.t().dot(&(mu / &distances));
            let right = concatenate![Axis(0), -&barrier_gradient - jacobian.t().dot(&y), -&c];
            if right.iter().any(|v| !v.is_finite()) {
                return Ok(NumericalError);
            }
            calls.counts.subproblems += 1;
            let step = system.factors.solve(right.view())?;
            let (direction, dy) = step.view().split_at(Axis(0), primal.len());
            let dz = (mu - &z * rows.dot(&direction)) / &distances - &z;
            let mut beta = fraction_to_boundary(&z, &dz, barrier_fraction(mu))?;

            // 4. Search the filter and update duals only after accepting a primal trial.
            let trial = filter_search(
                &mut calls,
                &current,
                &primal,
                &free,
                &selection,
                restore.as_ref(),
                &mut entries,
                mu,
                &rows,
                &rhs,
                &direction.to_owned(),
                barrier_gradient.dot(&direction),
                &system.factors,
            )?;
            let (alpha, acceptance) = if let Some(trial) = trial {
                current = trial.observation;
                primal = trial.primal;
                evidence = None;
                y += &(&dy * trial.alpha);
                z += &(dz * beta);
                if z.iter().any(|&v| v <= 0. || !v.is_finite()) {
                    return Ok(NumericalError);
                }
                (trial.alpha, trial.acceptance)
            } else if calls.budget_exhausted {
                return Ok(MaxEvaluations);
            } else {
                beta = 0.;
                (0., "rejected")
            };
            completed += 1;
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
                let diagnostics = InteriorPointDiagnostics {
                    mu,
                    delta_w: shifts.0,
                    delta_c: shifts.1,
                    inertia_corrections: system.corrections,
                    primal_step: alpha,
                    dual_step: beta,
                    acceptance: acceptance.into(),
                    restoration: restoring,
                    kkt,
                    evaluation,
                };
                let record = ConstrainedIteration {
                    iteration: completed,
                    point: current.point.clone(),
                    objective_value: current.objective,
                    constraints: current.residuals.clone(),
                    constraint_violation: current.residuals.violation(),
                    diagnostics: Some(Box::new(ConstrainedDiagnostics::InteriorPoint(diagnostics))),
                    linearization: options
                        .retain_derivatives
                        .then(|| linearization_record(origin, derivatives)),
                    counts: calls.counts,
                    elapsed_seconds: start.elapsed().as_secs_f64(),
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
                    return Ok(Stopped);
                }
            }

            // 5. Restore feasibility with positive elastic variables, using the same loop.
            if let Some(saved) = &restore {
                let theta = selection
                    .residual(&current.residuals, &primal, n)?
                    .mapv(f64::abs)
                    .sum();
                let (original_rows, original_rhs) = bound_rows(bounds, &free, m);
                let base = primal.slice_axis(Axis(0), Slice::from(..n + m));
                let gaps = original_rows.dot(&base) - &original_rhs;
                let phi = barrier_objective(&current, &primal, &gaps, saved.mu, None);
                if theta <= 0.9 * saved.theta && acceptable(theta, phi, &saved.filter) {
                    primal = base.to_owned();
                    rows = original_rows;
                    rhs = original_rhs;
                    mu = saved.mu;
                    entries = restore
                        .take()
                        .expect("the restoration state is present")
                        .filter;
                    y.fill(0.);
                    z = Array1::ones(rows.nrows());
                    curvature = Curvature::new(n);
                    latest = None;
                    continue;
                }
            }
            if alpha == 0. {
                if restoring || max_abs(&c) <= options.constraint_tolerance {
                    return Ok(Stalled);
                }
                restore = Some(Restoration {
                    anchor: primal.clone(),
                    filter: std::mem::take(&mut entries),
                    theta: c.mapv(f64::abs).sum(),
                    mu,
                });
                mu = options.initial_mu;
                primal = concatenate![
                    Axis(0),
                    primal,
                    c.mapv(|v| v.max(0.) + mu),
                    c.mapv(|v| (-v).max(0.) + mu)
                ];
                (rows, rhs) = bound_rows(bounds, &free, m + 2 * r);
                y.fill(0.);
                z = Array1::ones(rows.nrows());
                curvature = Curvature::new(n);
                latest = None;
                evidence = None;
            }
        }
    })();
    let mut status = match outcome {
        Ok(status) => status,
        Err(DesignOptError::Numerical(_)) => NumericalError,
        Err(error) => return Err(error),
    };
    let verifying = status == Converged;
    let stationarity = qualify_stop(
        &mut calls,
        Some(&initial),
        Some(&current),
        initial_gradient.as_ref(),
        bounds,
        &check,
        callbacks,
        &mut status,
        inequality_multipliers.as_ref(),
        known_derivatives(
            common.difference_scheme,
            options.gradient_relative_points.as_ref(),
            options.jacobian_relative_points.as_ref(),
            latest.as_ref(),
        ),
    )?;
    let mut result = finish(
        &mut calls,
        current.point.clone(),
        Some(&current),
        bounds,
        status,
        stationarity.as_ref().and_then(|e| e.measure),
        None,
        Array1::zeros(0),
        Array1::zeros(0),
        completed,
        history,
        start,
    )?;
    result.initial_objective_value = Some(initial.objective);
    result.stationarity_threshold = stationarity.as_ref().map(|e| e.threshold);
    result.stationarity_evidence = stationarity;
    result.barrier_kkt = evidence;
    if infeasible_candidate && result.status == Infeasible {
        result.message = "Restoration ended at an infeasible stationary candidate. \
            This does not prove infeasibility."
            .into();
    } else if verifying && result.status == MaxEvaluations {
        result.message = "The evaluation budget stopped the stationarity check.".into();
    }
    Ok(result)
}
