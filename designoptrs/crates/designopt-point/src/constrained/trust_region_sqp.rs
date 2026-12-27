//! Trust-region sequential quadratic programming (SQP) with Byrd-Omojokun steps.
//!
//! A normal dogleg step reduces the norm of the linearized constraints.
//! Conjugate gradients minimize the Lagrangian model in the null space of
//! the constraint Jacobian. This tangential step preserves the predicted
//! gain in feasibility. The trust region limits the combined step.
//!
//! The merit adds a penalty times the Euclidean constraint norm to the
//! objective. The normal step and merit divide each constraint by the larger
//! of one and its initial scaled Jacobian row norm. This balances physical
//! units. The penalty increases when a predicted gain in feasibility must
//! pay for a higher objective. The ratio of observed to predicted merit
//! reduction controls acceptance and the next radius.
//!
//! Positive slacks turn inequalities into equalities. A logarithmic barrier
//! keeps slacks and free variables inside finite bounds. Each slack scales
//! its own step. Free variables use the larger of one and the initial absolute
//! value. Bound curvature reduces this scale near the boundary. The barrier
//! weight decreases as the perturbed Karush-Kuhn-Tucker (KKT) equations
//! approach stationarity. Without inequalities or finite bounds it is zero.
//!
//! Smooth functions and locally regular constraints are assumed. Poor
//! scaling or dependent constraints can limit accuracy. The KKT residuals
//! and an independent linear program check first-order conditions. Neither
//! a small radius nor stationarity proves a minimum. The dense model suits
//! small problems. See Byrd, Hribar and Nocedal (1999) and Nocedal and
//! Wright, section 18.5.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::barrier::{
    BarrierKkt, MuStrategy, SlackRows, barrier_fraction, barrier_kkt, bound_rows, factor_kkt,
    fraction_to_boundary, lagrangian_hessian, max_abs, mehrotra_probe, push_inside, reduce_mu,
    refit_bound_kkt,
};
use super::byrd_omojokun::{merit_prediction, normal_step, tangential_step};
use super::{
    ConstrainedCallbacks, ConstrainedDiagnostics, ConstrainedIteration,
    ConstrainedOptimizationResult, ConstrainedOptions, ConstrainedProgressCallback,
    DifferenceScheme, FinalCheck, ModelCalls, ModelDerivatives, NonlinearConstraints,
    StationarityOptions, derivative_counts, finish, keeps_records, known_derivatives,
    linearization_record, model_derivatives_with, positive, qualify_stop,
    validate_problem_with_empty, validate_sweep_offsets,
};
use crate::accounting::{EvaluationBudget, EvaluationLedger};
use crate::differentiation::stable_norm;
use crate::differentiation::{
    CoordinateControl, DEFAULT_HESSIAN_STEP, damped_bfgs_hessian_update,
    validate_evaluation_batch_size, validate_relative_points,
};
use crate::least_squares::gauss_newton_step;
use crate::merit::merit_record;
use crate::trust_region::sr1_update;
use crate::{EvaluationOptions, Objective, ObjectiveEvaluation, OptimizationStatus, PointBounds};
use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, Axis, Slice, array, concatenate};
use std::{collections::VecDeque, time::Instant};

/// Select Lagrangian curvature for the trust-region model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TrustRegionSqpHessian {
    /// Recompute curvature by callback or finite differences.
    #[default]
    Exact,
    /// Use damped Broyden-Fletcher-Goldfarb-Shanno updates.
    Bfgs,
    /// Use symmetric rank-one updates, which allow negative curvature.
    Sr1,
}
impl TrustRegionSqpHessian {
    /// Choices in declaration order.
    pub const ALL: [Self; 3] = [Self::Exact, Self::Bfgs, Self::Sr1];
    /// Return the shared option name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Bfgs => "bfgs",
            Self::Sr1 => "sr1",
        }
    }
    /// Parse the shared option name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|mode| designopt_core::choice_names::choice_name_matches(name, mode.as_str()))
    }
}
designopt_core::assert_choice_names!(TrustRegionSqpHessian);

/// Controls for [trust_region_sqp].
#[derive(Clone, Debug)]
pub struct TrustRegionSqpOptions {
    /// Work limits, first derivatives and history. Default 200 iterations.
    pub common: ConstrainedOptions,
    /// Barrier reduction strategy. Default monotone.
    pub mu_strategy: MuStrategy,
    /// Finite positive initial barrier parameter. Default 0.1.
    pub initial_mu: f64,
    /// Lagrangian curvature. Default exact. Tradeoff: updates save derivative
    /// calls but may require more iterations.
    pub hessian: TrustRegionSqpHessian,
    /// Initial radius in scaled step coordinates. Positive and finite. Default 1.
    pub initial_radius: f64,
    /// Smallest permitted radius, positive and at most the initial one. Default 1e-12.
    pub minimum_radius: f64,
    /// Finite upper limit on growth, at least the initial radius. Default 1e6.
    pub maximum_radius: f64,
    /// Initial margin in (0, 0.5), scaled by the larger of one and the absolute
    /// bound and capped at this fraction of the interval width. Default 0.01.
    /// Slacks start at the larger of one and the initial inequality margin.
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
    /// With finite bounds the default fits a three-point stencil throughout the search.
    /// The probes shift together near a bound to avoid roundoff from a short difference.
    /// The fitted stencil needs all probes. The final check adds a nominal sweep
    /// of up to two rows per free variable for each numerical derivative.
    pub gradient_relative_points: Option<Array1<f64>>,
    /// General Jacobian offsets. The rules for the gradient apply. Default None.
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

impl Default for TrustRegionSqpOptions {
    fn default() -> Self {
        Self {
            common: ConstrainedOptions {
                max_iterations: 200,
                ..Default::default()
            },
            mu_strategy: MuStrategy::Monotone,
            initial_mu: 0.1,
            hessian: TrustRegionSqpHessian::Exact,
            initial_radius: 1.,
            minimum_radius: 1e-12,
            maximum_radius: 1e6,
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

impl TrustRegionSqpOptions {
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
            ("initial_radius", self.initial_radius),
            ("minimum_radius", self.minimum_radius),
            ("maximum_radius", self.maximum_radius),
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
        if self.minimum_radius > self.initial_radius || self.initial_radius > self.maximum_radius {
            return Err(DesignOptError::InvalidInput(
                "Require minimum_radius <= initial_radius <= maximum_radius.".into(),
            ));
        }
        Ok(())
    }
}

/// Trial components and merit decision of a [ConstrainedIteration].
#[derive(Clone, Debug, serde::Serialize)]
pub struct TrustRegionSqpDiagnostics {
    /// Barrier weight of the trial. Zero without finite bounds or slacks.
    pub mu: f64,
    /// Radius before the trial.
    pub radius: f64,
    /// Normal dogleg in scaled coordinates. Free variables precede slacks.
    pub normal_step: Array1<f64>,
    /// Tangent in the same coordinates before limiting the step to the interior.
    pub tangential_step: Array1<f64>,
    /// Factors converting scaled steps to physical displacements.
    pub scale: Array1<f64>,
    /// Fraction of the proposed step tested inside the bounds.
    pub step_fraction: f64,
    /// Weight on the constraint norm in the trial merit.
    pub penalty: f64,
    /// Predicted merit reduction.
    pub predicted_reduction: f64,
    /// Actual reduction divided by the prediction, or None when unavailable.
    pub reduction_ratio: Option<f64>,
    /// True if the trial replaced the previous design.
    pub accepted: bool,
    /// Original KKT residuals at the starting design.
    pub kkt: BarrierKkt,
    /// Scalar decomposition of the accepted endpoint when retained.
    pub evaluation: Option<ObjectiveEvaluation>,
}

/// Fit multipliers by minimizing the norm of the Lagrangian gradient.
fn multipliers(jacobian: &Array2<f64>, gradient: &Array1<f64>) -> Result<Array1<f64>> {
    if jacobian.nrows() == 0 {
        return Ok(Array1::zeros(0));
    }
    gauss_newton_step(
        &jacobian.t().to_owned(),
        gradient,
        (0..jacobian.nrows()).collect(),
    )
    .map(|(step, _)| step)
    .ok_or_else(|| DesignOptError::Numerical("Multiplier estimates are unavailable.".into()))
}

/// Minimize a smooth scalar objective by trust-region SQP.
///
/// Supply one finite starting point inside the bounds. Other constraints may
/// be violated. Infinite and fixed bounds are allowed. Use
/// [NonlinearConstraints::bound_only] without residuals. The progress callback
/// sees each completed iteration. Returning true stops before a convergence claim.
///
/// With [rejection](NonlinearConstraints::with_rejection), negative-infinite
/// inequalities at the interior start have no slack. A change in this set
/// on a nonrejected trial gives [OptimizationStatus::NumericalError].
///
/// The result holds the last accepted design and the original residuals.
/// Convergence requires the KKT tests, physical feasibility and independent
/// first-order verification. An infeasible stationary candidate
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
/// use designopt_point::{PointBounds,constrained::{ConstraintResiduals,NonlinearConstraints}};
/// use designopt_point::constrained::trust_region_sqp::{trust_region_sqp,TrustRegionSqpOptions};
/// use ndarray::{ArrayView1,array};
/// let mut rows = |x: ArrayView1<'_,f64>| ConstraintResiduals::new(array![x[0]-1.],array![]);
/// let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows,None,None)?;
/// let result = trust_region_sqp(
///     &mut |x:ArrayView1<'_,f64>| Ok((x[0]-2.).powi(2)),
///     array![0.].view(), &PointBounds::unbounded(1)?, &mut constraints,
///     &TrustRegionSqpOptions::default(),None,
/// )?;
/// assert!(result.success && (result.point[0]-1.).abs()<1e-6);
/// # Ok::<(),designopt_core::DesignOptError>(())
/// ```
pub fn trust_region_sqp(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &TrustRegionSqpOptions,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    trust_region_sqp_with_callbacks(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        &mut ConstrainedCallbacks::default(),
        progress,
    )
}

/// Run [trust_region_sqp] with optional analytic gradient, Jacobian and Lagrangian Hessian.
///
/// Missing providers use bound-aware finite differences. The Lagrangian
/// Hessian provider receives the design, inequality and equality multipliers.
///
/// # Errors
///
/// As for [trust_region_sqp]. An explicit Hessian requires [TrustRegionSqpHessian::Exact].
pub fn trust_region_sqp_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &TrustRegionSqpOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    use OptimizationStatus::{
        Converged, Infeasible, MaxEvaluations, MaxIterations, NumericalError, Stalled, Stopped,
    };
    options.validate()?;
    callbacks.validate()?;
    validate_problem_with_empty(initial_point, bounds, constraints, true)?;
    if callbacks.lagrangian_hessian.is_some() && options.hessian != TrustRegionSqpHessian::Exact {
        return Err(DesignOptError::InvalidInput(
            "lagrangian_hessian requires exact curvature.".into(),
        ));
    }
    if callbacks.hessian.is_some() {
        return Err(DesignOptError::InvalidInput(
            "Use lagrangian_hessian to supply trust-region SQP curvature.".into(),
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
        result.radius = Some(options.initial_radius);
        result.initial_objective_value = initial_value;
        result.objective_value = initial_value;
        return Ok(result);
    };
    let mut current = initial.clone();
    let free: Vec<_> = (0..bounds.dimension())
        .filter(|&j| bounds.lower()[j] < bounds.upper()[j])
        .collect();
    let n = free.len();
    let inequality_count = initial.residuals.inequality.len();
    let mut completed = 0;
    let mut initial_gradient = None;
    let mut latest: Option<(Array1<f64>, ModelDerivatives)> = None;
    // Keep one stencil as the barrier path approaches a bound from the interior.
    let fitted = (common.difference_scheme == DifferenceScheme::Central
        && free
            .iter()
            .any(|&i| bounds.lower()[i].is_finite() || bounds.upper()[i].is_finite()))
    .then(|| array![-1., 0., 1.]);
    let gradient_points = options
        .gradient_relative_points
        .as_ref()
        .or_else(|| fitted.as_ref().filter(|_| callbacks.gradient.is_none()));
    let jacobian_points = options.jacobian_relative_points.as_ref().or_else(|| {
        fitted.as_ref().filter(|_| {
            callbacks.jacobian.is_none()
                && !(initial.residuals.inequality.is_empty()
                    && initial.residuals.equality.is_empty())
        })
    });
    let mut evidence = None;
    let mut inequality_multipliers = None;
    let mut infeasible_candidate = false;
    let mut radius = options.initial_radius;
    let mut ratio = None;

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
        let slacks = selection.initial_slacks(&current.residuals, 1.);
        let m = slacks.len();
        let r = m + current.residuals.equality.len();
        let mut primal = concatenate![Axis(0), current.point.select(Axis(0), &free), slacks];
        let (rows, rhs) = bound_rows(bounds, &free, m);
        let mut y = Array1::<f64>::zeros(r);
        let mut z = options.initial_mu / (rows.dot(&primal) - &rhs);
        let mut mu = if z.is_empty() { 0. } else { options.initial_mu };
        let floor = 0.001 * options.tolerance.min(options.complementarity_tolerance);
        let mut penalty = 1.;
        let mut hessian = Array2::eye(n);
        let mut weights = Array1::<f64>::ones(r);
        let typical = current
            .point
            .select(Axis(0), &free)
            .mapv(|v| v.abs().max(1.));
        let mut refresh = true;
        let gradient_step = CoordinateControl::Scalar(common.gradient_step);
        let jacobian_step = CoordinateControl::Scalar(common.jacobian_step);
        let hessian_step = CoordinateControl::Scalar(options.hessian_step);
        loop {
            let distances = rows.dot(&primal) - &rhs;
            if distances.iter().any(|&v| !v.is_finite() || v <= 0.) {
                return Ok(NumericalError);
            }

            // Rejected trials reuse the same derivatives.
            let previous = if refresh {
                let Some(derivatives) = model_derivatives_with(
                    &mut calls,
                    &current,
                    bounds,
                    &check
                        .derivatives
                        .sweep(&gradient_step, gradient_points, false),
                    &check
                        .derivatives
                        .sweep(&jacobian_step, jacobian_points, false),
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
                latest.replace((current.point.clone(), derivatives))
            } else {
                None
            };
            let (origin, derivatives) = latest
                .as_ref()
                .expect("the current linearization was just stored");
            let c = selection.residual(&current.residuals, &primal, n)?;
            let jacobian = selection.jacobian(derivatives, &free);
            let gradient = concatenate![
                Axis(0),
                derivatives.objective.select(Axis(0), &free),
                Array1::<f64>::zeros(m)
            ];
            if completed == 0
                && z.is_empty()
                && r > 0
                && max_abs(&c) <= options.constraint_tolerance
            {
                y = multipliers(&jacobian, &gradient)?;
            }
            let lagrangian = &gradient + &jacobian.t().dot(&y);
            let dual = &lagrangian - rows.t().dot(&z);
            let mut kkt = barrier_kkt(&c, &dual, &distances, &y, &z, mu)?;
            let feasible = current.residuals.feasible(&calls.constraints.tolerances)?;
            evidence = Some(kkt);
            let full_y = selection.expand(&y);
            inequality_multipliers = Some(
                full_y
                    .slice_axis(Axis(0), Slice::from(..inequality_count))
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
            if completed >= common.max_iterations {
                return Ok(MaxIterations);
            }

            if refresh && options.hessian == TrustRegionSqpHessian::Exact {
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
                    true,
                )?
                else {
                    return Ok(if calls.budget_exhausted {
                        MaxEvaluations
                    } else {
                        NumericalError
                    });
                };
                hessian = full.select(Axis(0), &free).select(Axis(1), &free);
            } else if let Some((old_point, old)) = previous {
                // Use the newest multipliers at both ends of a secant.
                let dx = (origin - old_point).select(Axis(0), &free);
                let (ineq, eq) = full_y.view().split_at(Axis(0), inequality_count);
                let mut change = (&derivatives.inequality - &old.inequality).t().dot(&ineq)
                    + (&derivatives.equality - &old.equality).t().dot(&eq);
                change += &(&derivatives.objective - &old.objective);
                let change = change.select(Axis(0), &free);
                if dx.iter().any(|&v| v != 0.) {
                    if options.hessian == TrustRegionSqpHessian::Sr1 {
                        if let Some(updated) = sr1_update(&hessian, &dx, &change)? {
                            hessian = updated;
                        }
                    } else {
                        hessian = damped_bfgs_hessian_update(&hessian, dx.view(), change.view())?.0;
                    }
                }
            }

            // Eliminating bound multipliers adds curvature near each finite bound.
            let diagonal = rows.mapv(|v| v * v).t().dot(&(&z / &distances));
            let mut augmented = Array2::from_diag(&diagonal);
            for ((i, j), &v) in hessian.indexed_iter() {
                augmented[(i, j)] += v;
            }
            if mu > floor && kkt.barrier_error <= 10. * mu {
                let probe = if options.mu_strategy == MuStrategy::Adaptive {
                    let system = factor_kkt(&augmented, &jacobian, mu)?;
                    calls.counts.subproblems += 1;
                    let right = concatenate![Axis(0), -&gradient - jacobian.t().dot(&y), -&c];
                    let affine = system.factors.solve(right.view())?;
                    let change = rows.dot(&affine.slice_axis(Axis(0), Slice::from(..primal.len())));
                    let dz = -&z * (&change / &distances + 1.);
                    Some(mehrotra_probe(&distances, &z, &change, &dz)?)
                } else {
                    None
                };
                mu = reduce_mu(mu, floor, probe);
                kkt = barrier_kkt(&c, &dual, &distances, &y, &z, mu)?;
                evidence = Some(kkt);
                radius = radius.max(options.initial_radius);
                penalty = 1.;
            }

            // Scale each slack by its current value. Normalize large constraint rows
            // once for the merit and the dogleg. KKT evidence stays in physical units.
            let mut scale = primal.clone();
            for j in 0..n {
                scale[j] = 1. / (1. / typical[j].powi(2) + diagonal[j]).sqrt();
            }
            let mut scaled_j = &jacobian * &scale;
            if completed == 0 {
                for (weight, row) in weights.iter_mut().zip(scaled_j.rows()) {
                    let norm = row.iter().fold(0_f64, |acc, &v| acc.hypot(v));
                    if !norm.is_finite() {
                        return Ok(NumericalError);
                    }
                    *weight = 1. / norm.max(1.);
                }
            }
            scaled_j *= &weights.view().insert_axis(Axis(1));
            let scaled_c = &c * &weights;
            let scaled_g = (&gradient - rows.t().dot(&(mu / &distances))) * &scale;
            let scaled_h = (&augmented * &scale.view().insert_axis(Axis(1))) * &scale;
            if scaled_h
                .iter()
                .chain(&scaled_g)
                .chain(&scaled_j)
                .any(|x| !x.is_finite())
            {
                return Ok(NumericalError);
            }

            // The dogleg reduces infeasibility. Conjugate gradients use the remaining
            // radius for descent without losing that linearized improvement.
            calls.counts.subproblems += 1;
            let normal = normal_step(&scaled_c, &scaled_j, radius)?;
            let tangent = tangential_step(&scaled_g, &scaled_h, &scaled_j, &normal, radius)?;
            let proposed = &normal + &tangent;
            let tau = barrier_fraction(mu);
            let alpha = fraction_to_boundary(&distances, &rows.dot(&(&scale * &proposed)), tau)?;
            let model_step = alpha * proposed;
            let candidate = &primal + &scale * &model_step;
            let trial_distances = rows.dot(&candidate) - &rhs;
            let step = (&candidate - &primal) / &scale;
            let model_change = step.dot(&(&scaled_g + 0.5 * scaled_h.dot(&step)));
            let norm = stable_norm(&scaled_c);
            let gain = norm - stable_norm(&(&scaled_c + scaled_j.dot(&step)));
            let (trial_penalty, prediction) = merit_prediction(model_change, gain, penalty);
            if !prediction.is_finite() {
                return Ok(NumericalError);
            }

            // Compare actual and predicted merit at the same barrier weight.
            let mut accepted = false;
            ratio = None;
            if prediction > 0. && trial_distances.iter().all(|&d| d > 0.) {
                let mut trial_point = current.point.clone();
                for (j, &i) in free.iter().enumerate() {
                    trial_point[i] = candidate[j];
                }
                let Some(trial) = calls.evaluate(&trial_point)?.complete() else {
                    return Ok(MaxEvaluations);
                };
                if !trial.rejected() {
                    let improvement = norm
                        - stable_norm(
                            &(selection.residual(&trial.residuals, &candidate, n)? * &weights),
                        );
                    let actual = current.objective - trial.objective
                        + mu * (&trial_distances / &distances).mapv(f64::ln).sum()
                        + trial_penalty * improvement;
                    let agreement = actual / prediction;
                    ratio = agreement.is_finite().then_some(agreement);
                    accepted = ratio.is_some_and(|v| v >= 0.1);
                }
                if accepted {
                    // Recover the duals from the model displacement. Subtracting two
                    // rounded coordinates loses precision when the gap is tiny.
                    // Merit tests above still use the actual displacement.
                    y = &weights
                        * multipliers(&scaled_j, &(&scaled_g + scaled_h.dot(&model_step)))?;
                    let dz = (mu - &z * rows.dot(&(&scale * &model_step))) / &distances - &z;
                    let beta = fraction_to_boundary(&z, &dz, tau)?;
                    z.scaled_add(beta, &dz);
                    if z.iter().any(|&v| !v.is_finite() || v <= 0.) {
                        return Ok(NumericalError);
                    }
                    current = trial;
                    primal = candidate;
                    penalty = trial_penalty;
                    evidence = None;
                }
            }
            // A symmetric interval can require a dual update without a primal move.
            if step.iter().all(|&v| v == 0.) && !z.is_empty() {
                z = mu / &distances;
                y = multipliers(&jacobian, &(&gradient - rows.t().dot(&z)))?;
            }
            let trial_radius = radius;
            if ratio.is_none_or(|v| v < 0.25) {
                radius *= 0.25;
                if accepted {
                    radius = radius.max(options.minimum_radius);
                }
            } else if ratio.is_some_and(|v| v >= 0.75) && stable_norm(&step) >= 0.8 * radius {
                radius = (2. * radius).min(options.maximum_radius);
            }
            refresh = accepted;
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
                let diagnostics = TrustRegionSqpDiagnostics {
                    mu,
                    radius: trial_radius,
                    normal_step: normal,
                    tangential_step: tangent,
                    scale,
                    step_fraction: alpha,
                    penalty: trial_penalty,
                    predicted_reduction: prediction,
                    reduction_ratio: ratio,
                    accepted,
                    kkt,
                    evaluation,
                };
                let record = ConstrainedIteration {
                    iteration: completed,
                    point: current.point.clone(),
                    objective_value: current.objective,
                    constraints: current.residuals.clone(),
                    constraint_violation: current.residuals.violation(),
                    diagnostics: Some(Box::new(ConstrainedDiagnostics::TrustRegionSqp(
                        diagnostics,
                    ))),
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
                    penalty_parameter: trial_penalty,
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

            if !accepted && radius < options.minimum_radius {
                // Check the projected gradient of squared physical violation
                // before reporting an infeasible stationary candidate.
                let positive = current.residuals.inequality.mapv(|v| v.max(0.));
                let equality = &current.residuals.equality;
                let violation = max_abs(&positive).max(max_abs(equality));
                let slope = (derivatives.inequality.t().dot(&positive)
                    + derivatives.equality.t().dot(equality))
                .select(Axis(0), &free);
                if slope.iter().any(|v| !v.is_finite()) {
                    return Ok(NumericalError);
                }
                if !feasible
                    && violation > options.constraint_tolerance
                    && free.iter().enumerate().all(|(j, &i)| {
                        let projected =
                            (primal[j] - slope[j]).clamp(bounds.lower()[i], bounds.upper()[i]);
                        (projected - primal[j]).abs() <= options.tolerance
                    })
                {
                    infeasible_candidate = true;
                    return Ok(Infeasible);
                }
                return Ok(Stalled);
            }
        }
    })();
    let mut status = match outcome {
        Ok(status) => status,
        Err(DesignOptError::Numerical(_)) => NumericalError,
        Err(error) => return Err(error),
    };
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
            gradient_points,
            jacobian_points,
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
    result.radius = Some(radius);
    result.reduction_ratio = ratio;
    if infeasible_candidate && result.status == Infeasible {
        result.message="The normal step ended at an infeasible stationary candidate. This is not a proof of infeasibility.".into();
    }
    Ok(result)
}
