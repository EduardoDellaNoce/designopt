//! Generalized reduced gradient (GRG) for smooth nonlinear programs.
//!
//! Replace each inequality g(x) <= 0 by g(x) + s = 0 with slack s >= 0.
//! The augmented Jacobian J must have independent rows on the movable columns.
//! Basic columns B form a nonsingular square matrix. Local motion of the
//! independent variables N determines the basic motion by implicit differentiation.
//! The tangent matrix Z has Z_N = I and Z_B = -solve(J_B, J_N).
//! The reduced gradient Zᵀ grad(f) includes the cost of the basic changes.
//!
//! A nonnegative reduced gradient at a lower bound permits no descent in
//! that coordinate. The sign reverses at an upper bound. The remaining
//! independent variables are superbasic. The Broyden-Fletcher-Goldfarb-Shanno
//! (BFGS) inverse Hessian update uses those coordinates. A basis or superbasic
//! change restarts the estimate. The initial metric scales a superbasic slack
//! by the augmented row norm on movable columns to account for residual units.
//!
//! A tangent step respects only the linearized constraints. Newton corrections
//! change basic variables before the objective test. A blocked or failed
//! correction can require a different basis. An infeasible start needs
//! restoration before descent. Near singular constraints or a degenerate
//! corner the method can fail to find a usable basis or step.
//!
//! A small projected reduced gradient triggers the independent linear program
//! of [the constrained solvers](crate::constrained). Both checks use local
//! derivatives. Neither proves a minimum.
//!
//! References: Abadie and Carpentier (1969), *Generalization of the Wolfe
//! reduced gradient method to the case of nonlinear constraints*. Lasdon,
//! Waren, Jain and Ratner (1978), *Design and testing of a generalized
//! reduced gradient code for nonlinear programming*.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::{
    collections::{HashSet, VecDeque},
    time::Instant,
};

use designopt_core::Result;
use ndarray::{Array1, Array2, ArrayView1, Axis, Slice, array};

use super::reduced_basis::select_basis;
use super::{
    ConstrainedCallbacks, ConstrainedDiagnostics, ConstrainedIteration,
    ConstrainedOptimizationResult, ConstrainedOptions, ConstrainedProgressCallback,
    ConstraintJacobians, ConstraintResiduals, FinalCheck, ModelCalls, ModelDerivatives, ModelPoint,
    NonlinearConstraints, StationarityOptions, constraint_derivative_at, derivative_counts, finish,
    keeps_records, known_derivatives, linearization_record, nonnegative, objective_derivative,
    objective_gradient_at, positive, qualify_stop, validate_problem_with_empty,
    validate_sweep_offsets,
};
use crate::differentiation::{
    CoordinateControl, DerivativeControls, bfgs_inverse_update, validate_evaluation_batch_size,
};
use crate::merit::merit_record;
use crate::results::retain_record;
use crate::{
    EvaluationBudget, EvaluationLedger, EvaluationOptions, Objective, ObjectiveEvaluation,
    OptimizationStatus, PointBounds,
};

/// Controls of [generalized_reduced_gradient].
#[derive(Clone, Debug)]
pub struct GeneralizedReducedGradientOptions {
    /// Iterations, callback budget, derivative stencils and history.
    /// The default uses [ConstrainedOptions] with 200 iterations, including
    /// start restoration and the final reduced gradient test.
    pub common: ConstrainedOptions,
    /// Positive finite absolute tolerance on the projected infinity norm. Default 1e-6.
    pub tolerance: f64,
    /// Finite nonnegative absolute tolerance on each equation including slacks.
    /// The original residual tolerances must also hold. Default 1e-10.
    pub newton_tolerance: f64,
    /// Positive finite trial length before the limit from bounds. Default 1.
    pub initial_step: f64,
    /// Maximum step halvings per search. Default 40.
    pub max_backtracks: usize,
    /// Maximum Newton corrections per trial or infeasible start. Default 20.
    /// Tradeoff: a smaller limit can reject useful steps on curved surfaces.
    pub max_restorations: usize,
    /// Mandatory final verification controls. Defaults to [StationarityOptions].
    pub stationarity: StationarityOptions,
    /// Positive finite scalar or per-coordinate scale of relative steps. Default 1.
    pub typical_x: CoordinateControl,
    /// Scale differences by the larger of coordinate magnitude and typical value.
    /// True by default. Absolute steps can round away at large coordinates.
    pub use_relative_step_size: bool,
    /// Positive maximum derivative rows per callback, or None for a full sweep.
    /// Default Some(1).
    pub evaluation_batch_size: Option<usize>,
    /// General gradient stencil with distinct integer offsets. Requires central
    /// differences. None uses the nominal stencil, also used in verification.
    pub gradient_relative_points: Option<Array1<f64>>,
    /// General Jacobian offsets, as for the gradient. Default None.
    pub jacobian_relative_points: Option<Array1<f64>>,
    /// Keep the objective decomposition of accepted designs. Default true.
    pub retain_evaluations: bool,
    /// Keep derivatives at the start of each search. Default true.
    pub retain_derivatives: bool,
}

impl Default for GeneralizedReducedGradientOptions {
    fn default() -> Self {
        Self {
            common: ConstrainedOptions {
                max_iterations: 200,
                ..Default::default()
            },
            tolerance: 1e-6,
            newton_tolerance: 1e-10,
            initial_step: 1.,
            max_backtracks: 40,
            max_restorations: 20,
            stationarity: StationarityOptions::default(),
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

impl GeneralizedReducedGradientOptions {
    /// Check domains and combinations before any callback.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for invalid controls.
    pub fn validate(&self) -> Result<()> {
        self.common.validate()?;
        self.stationarity.validate()?;
        positive("tolerance", self.tolerance)?;
        nonnegative("newton_tolerance", self.newton_tolerance)?;
        positive("initial_step", self.initial_step)?;
        self.typical_x.validate("typical_x")?;
        validate_evaluation_batch_size(self.evaluation_batch_size)?;
        validate_sweep_offsets(
            self.common.difference_scheme,
            self.gradient_relative_points.as_ref(),
            self.jacobian_relative_points.as_ref(),
        )
    }
}

/// One restoration, reduced search or stationarity candidate in a [ConstrainedIteration].
#[derive(Clone, Debug, serde::Serialize)]
pub struct GeneralizedReducedGradientDiagnostics {
    /// Basic indices for the search. Slack indices follow design indices in
    /// inequality order. Empty on initial restoration or a fixed design.
    pub basic: Vec<usize>,
    /// Superbasic indices in design order followed by slack order.
    pub superbasic: Vec<usize>,
    /// Nonnegative slacks after the step, one per inequality.
    pub slacks: Array1<f64>,
    /// Infinity norm of the projected reduced gradient before the step.
    /// None on initial restoration.
    pub reduced_gradient_norm: Option<f64>,
    /// Newton corrections attempted across all trials.
    pub newton_iterations: usize,
    /// Changes of basic columns, including exchanges during trial restorations.
    pub basis_changes: usize,
    /// Accepted multiple of the tangent direction before correction.
    /// Zero for initial restoration or an unchanged design.
    pub step_length: f64,
    /// Objective decomposition of the endpoint when retained.
    pub evaluation: Option<ObjectiveEvaluation>,
}

#[derive(Default)]
struct Work {
    corrections: usize,
    exchanges: usize,
}

/// Append a nonnegative coordinate for each inequality.
struct Domain<'a> {
    bounds: &'a PointBounds,
    lower: Array1<f64>,
    upper: Array1<f64>,
    available: Vec<bool>,
}

impl<'a> Domain<'a> {
    fn new(bounds: &'a PointBounds, m: usize) -> Self {
        let lower = Array1::from_iter(
            bounds
                .lower()
                .iter()
                .copied()
                .chain(std::iter::repeat_n(0., m)),
        );
        let upper = Array1::from_iter(
            bounds
                .upper()
                .iter()
                .copied()
                .chain(std::iter::repeat_n(f64::INFINITY, m)),
        );
        let available = lower.iter().zip(&upper).map(|(a, b)| a < b).collect();
        Self {
            bounds,
            lower,
            upper,
            available,
        }
    }

    fn interior(&self, state: &Array1<f64>) -> Vec<bool> {
        (0..state.len())
            .map(|j| state[j] > self.lower[j] && state[j] < self.upper[j])
            .collect()
    }
    fn blocked(&self, state: &Array1<f64>, j: usize, d: f64) -> bool {
        (state[j] == self.lower[j] && d < 0.) || (state[j] == self.upper[j] && d > 0.)
    }
}

fn augmented(inequality: &Array2<f64>, equality: &Array2<f64>) -> Array2<f64> {
    let (m, n) = inequality.dim();
    Array2::from_shape_fn((m + equality.nrows(), n + m), |(i, j)| {
        if j >= n {
            f64::from(i == j - n)
        } else if i < m {
            inequality[(i, j)]
        } else {
            equality[(i - m, j)]
        }
    })
}

/// Keep rejected probes out of the accepted model and its witness.
struct Trial {
    state: Array1<f64>,
    values: ConstraintResiduals,
}
impl Trial {
    fn errors(&self, n: usize) -> Array1<f64> {
        Array1::from_iter(
            self.values
                .inequality
                .iter()
                .enumerate()
                .map(|(i, g)| {
                    if *g == f64::NEG_INFINITY {
                        0.
                    } else {
                        g + self.state[n + i]
                    }
                })
                .chain(self.values.equality.iter().copied()),
        )
    }
}

fn norm(values: &Array1<f64>) -> f64 {
    values.iter().map(|x| x.abs()).fold(0., f64::max)
}

/// Linear sources have exact normals. A user callback still takes precedence.
fn jacobian_at(
    calls: &mut ModelCalls<'_, '_>,
    point: &Array1<f64>,
    values: &ConstraintResiduals,
    bounds: &PointBounds,
    controls: &DerivativeControls<'_>,
    callbacks: &mut ConstrainedCallbacks<'_>,
    options: &GeneralizedReducedGradientOptions,
) -> Result<Option<ConstraintJacobians>> {
    if calls.constraints.bound_only {
        return Ok(Some(ConstraintJacobians {
            inequality: Array2::zeros((0, point.len())),
            equality: Array2::zeros((0, point.len())),
        }));
    }
    if callbacks.jacobian.is_none()
        && let Some(rows) = calls.constraints.linear_rows()
    {
        return Ok(Some(ConstraintJacobians {
            inequality: rows.inequality_matrix.clone(),
            equality: rows.equality_matrix.clone(),
        }));
    }
    Ok(constraint_derivative_at(
        calls,
        point,
        values,
        bounds,
        controls,
        options.common.difference_scheme,
        callbacks,
    )?
    .map(|(j, _)| j))
}

fn initial_slack(g: f64) -> f64 {
    if g == f64::NEG_INFINITY {
        0.
    } else {
        (-g).max(0.)
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Newton uses the original model and its derivative controls before a trial has an objective."
)]
fn restore(
    calls: &mut ModelCalls<'_, '_>,
    mut trial: Trial,
    domain: &Domain<'_>,
    mut basic: Vec<usize>,
    options: &GeneralizedReducedGradientOptions,
    controls: &DerivativeControls<'_>,
    callbacks: &mut ConstrainedCallbacks<'_>,
    work: &mut Work,
) -> Result<Option<Trial>> {
    let n = domain.bounds.dimension();
    let mut remaining = options.max_restorations;
    let recovering_start = basic.is_empty();
    'newton: loop {
        if trial.values.rejected() {
            return Ok(None);
        }
        let errors = trial.errors(n);
        let before = norm(&errors);
        if before <= options.newton_tolerance
            && trial.values.feasible(&calls.constraints.tolerances)?
        {
            return Ok(Some(trial));
        }
        if remaining == 0 || !before.is_finite() {
            return Ok(None);
        }
        let point = trial.state.slice_axis(Axis(0), Slice::from(..n)).to_owned();
        let Some(j) = jacobian_at(
            calls,
            &point,
            &trial.values,
            domain.bounds,
            controls,
            callbacks,
            options,
        )?
        else {
            return Ok(None);
        };
        let jacobian = augmented(&j.inequality, &j.equality);
        let interior = domain.interior(&trial.state);
        let mut preferred = interior.clone();
        if recovering_start && interior[n..].iter().any(|b| *b) {
            preferred[..n].fill(false);
        } else if !recovering_start && basic.iter().all(|&j| interior[j]) {
            preferred.fill(false);
            for &j in &basic {
                preferred[j] = true;
            }
        }
        // Keep the independent coordinates fixed during a correction.
        // If a bound or poor local coordinates prevent progress, exchange columns.
        for retry in [false, true] {
            let Some(basis) = select_basis(&jacobian, &domain.available, Some(&preferred)) else {
                return Ok(None);
            };
            if !basic.is_empty() && basic != basis.basic {
                work.exchanges += 1;
            }
            let Some(correction) = basis.solve(&(-&errors)) else {
                return Ok(None);
            };
            basic = basis.basic;
            remaining -= 1;
            work.corrections += 1;
            let mut fraction = 1.;
            let mut backtracks = options.max_backtracks;
            if !retry && remaining > 0 && !basis.independent.is_empty() {
                backtracks = backtracks.min(5);
            }
            for _ in 0..=backtracks {
                let mut state = trial.state.clone();
                for (i, &j) in basic.iter().enumerate() {
                    state[j] = (state[j] + fraction * correction[i])
                        .clamp(domain.lower[j], domain.upper[j]);
                }
                if state == trial.state {
                    break;
                }
                if state.iter().all(|x| x.is_finite()) {
                    let design = state.slice_axis(Axis(0), Slice::from(..n));
                    let values = if design == point {
                        trial.values.clone()
                    } else {
                        let Some(r) = calls.constraint_values(design, domain.bounds)? else {
                            return Ok(None);
                        };
                        r
                    };
                    if recovering_start {
                        for (i, &g) in values.inequality.iter().enumerate() {
                            state[n + i] = initial_slack(g);
                        }
                    }
                    let next = Trial { state, values };
                    if !next.values.rejected() && norm(&next.errors(n)) < before {
                        trial = next;
                        continue 'newton;
                    }
                }
                fraction *= 0.5;
            }
            if remaining == 0 || basis.independent.is_empty() {
                return Ok(None);
            }
            preferred.clone_from(&interior);
            for &j in &basic {
                preferred[j] = false;
            }
            if !preferred.iter().any(|b| *b) {
                preferred.clone_from(&domain.available);
                for &j in &basic {
                    preferred[j] = false;
                }
            }
        }
        return Ok(None);
    }
}

struct ReducedStep {
    basic: Vec<usize>,
    superbasic: Vec<usize>,
    coordinates: Array1<f64>,
    gradient: Array1<f64>,
    inverse: Array2<f64>,
    direction: Array1<f64>,
    norm: f64,
}

/// Preserve the Newton tolerance when removing slacks at design resolution.
fn clear_roundoff_slacks(
    state: &mut Array1<f64>,
    domain: &Domain<'_>,
    model: &ModelDerivatives,
    residuals: &ConstraintResiduals,
    tolerance: f64,
) {
    let n = domain.bounds.dimension();
    let movable = (0..n).filter(|&j| domain.available[j]);
    let resolution = 8. * f64::EPSILON * movable.clone().map(|j| state[j].abs()).fold(1., f64::max);
    for (i, &g) in residuals.inequality.iter().enumerate() {
        let roundoff = resolution
            * movable
                .clone()
                .map(|j| model.inequality[(i, j)].abs())
                .fold(0., f64::max);
        if roundoff.is_finite() && state[n + i] <= roundoff && g.abs() <= tolerance {
            state[n + i] = 0.;
        }
    }
}

fn reduced_step(
    jacobian: &Array2<f64>,
    gradient: &Array1<f64>,
    state: &Array1<f64>,
    domain: &Domain<'_>,
    previous: Option<&ReducedStep>,
    work: &mut Work,
) -> std::result::Result<ReducedStep, OptimizationStatus> {
    let numerical = OptimizationStatus::NumericalError;
    let mut preferred = domain.interior(state);
    let mut last = previous.map(|s| s.basic.clone());
    let mut tried = HashSet::new();
    for _ in 0..=state.len() {
        let basis = select_basis(jacobian, &domain.available, Some(&preferred)).ok_or(numerical)?;
        if !tried.insert(basis.basic.clone()) {
            break;
        }
        if last.as_ref().is_some_and(|b| *b != basis.basic) {
            work.exchanges += 1;
        }
        last = Some(basis.basic.clone());

        // Slack costs are zero. The tangent supplies the basic design changes.
        let tangent = basis.tangent().ok_or(numerical)?;
        let reduced = tangent
            .slice_axis(Axis(0), Slice::from(..gradient.len()))
            .t()
            .dot(gradient);
        if !reduced.iter().all(|v| v.is_finite()) {
            return Err(numerical);
        }
        let free: Vec<_> = basis
            .independent
            .iter()
            .enumerate()
            .filter_map(|(i, &j)| {
                let held = (state[j] == domain.lower[j] && reduced[i] >= 0.)
                    || (state[j] == domain.upper[j] && reduced[i] <= 0.);
                (!held).then_some(i)
            })
            .collect();
        let superbasic: Vec<_> = free.iter().map(|&i| basis.independent[i]).collect();
        let coordinates = state.select(Axis(0), &superbasic);
        let r = reduced.select(Axis(0), &free);
        let inverse = if let Some(prev) = previous
            && !r.is_empty()
            && prev.basic == basis.basic
            && prev.superbasic == superbasic
        {
            bfgs_inverse_update(
                &prev.inverse,
                (&coordinates - &prev.coordinates).view(),
                (&r - &prev.gradient).view(),
                1e-12,
            )
            .map_err(|_| numerical)?
            .0
        } else {
            // A slack's scale is its row norm on movable columns. A coordinate
            // scaling enters both factors of the inverse Hessian transformation.
            let mut initial = Array2::eye(r.len());
            for (i, &j) in superbasic.iter().enumerate() {
                if j >= gradient.len() {
                    let row = j - gradient.len();
                    initial[(i, i)] = (0..state.len())
                        .filter(|&k| domain.available[k])
                        .map(|k| jacobian[(row, k)].powi(2))
                        .sum::<f64>();
                }
            }
            initial
        };
        if !inverse.iter().all(|x| x.is_finite()) {
            return Err(numerical);
        }
        let mut step = -inverse.dot(&r);
        if superbasic
            .iter()
            .enumerate()
            .any(|(i, &j)| domain.blocked(state, j, step[i]))
        {
            step = -&r;
        }
        let direction = tangent.select(Axis(1), &free).dot(&step);
        if !direction.iter().all(|d| d.is_finite()) {
            return Err(numerical);
        }
        let blocked: Vec<_> = (0..state.len())
            .map(|j| domain.blocked(state, j, direction[j]))
            .collect();
        if !blocked.iter().any(|v| *v) {
            return Ok(ReducedStep {
                basic: basis.basic,
                superbasic,
                coordinates,
                norm: norm(&r),
                gradient: r,
                inverse,
                direction,
            });
        }
        // Pivot out a basic variable that blocks the linearized path at a bound.
        preferred = domain
            .available
            .iter()
            .zip(blocked)
            .map(|(&free, blocked)| free && !blocked)
            .collect();
    }
    Err(OptimizationStatus::NoFeasibleStep)
}

#[allow(
    clippy::too_many_arguments,
    reason = "A trial needs the accepted state, reduced step, bounds and counted Newton controls."
)]
fn line_search(
    calls: &mut ModelCalls<'_, '_>,
    state: &Array1<f64>,
    value: f64,
    slope: f64,
    step: &ReducedStep,
    domain: &Domain<'_>,
    options: &GeneralizedReducedGradientOptions,
    controls: &DerivativeControls<'_>,
    callbacks: &mut ConstrainedCallbacks<'_>,
    work: &mut Work,
) -> Result<Option<(Trial, f64, f64)>> {
    let n = domain.bounds.dimension();
    let d = &step.direction;
    let limits = Array1::from_shape_fn(state.len(), |j| {
        if d[j] > 0. {
            (domain.upper[j] - state[j]) / d[j]
        } else if d[j] < 0. {
            (domain.lower[j] - state[j]) / d[j]
        } else {
            f64::INFINITY
        }
    });
    let mut alpha = limits.iter().copied().fold(options.initial_step, f64::min);
    for _ in 0..=options.max_backtracks {
        let candidate = Array1::from_shape_fn(state.len(), |j| {
            // Preserve exact bound contact even when the ratio rounded down.
            if limits[j] == alpha {
                if d[j] > 0. {
                    domain.upper[j]
                } else {
                    domain.lower[j]
                }
            } else {
                (state[j] + alpha * d[j]).clamp(domain.lower[j], domain.upper[j])
            }
        });
        if candidate == *state {
            break;
        }
        if candidate.iter().all(|x| x.is_finite()) {
            let design = candidate.slice_axis(Axis(0), Slice::from(..n));
            let Some(values) = calls.constraint_values(design, domain.bounds)? else {
                return Ok(None);
            };
            let trial = Trial {
                state: candidate,
                values,
            };
            if let Some(next) = restore(
                calls,
                trial,
                domain,
                step.basic.clone(),
                options,
                controls,
                callbacks,
                work,
            )? {
                let point = next.state.slice_axis(Axis(0), Slice::from(..n));
                let Some(objective) = calls.objective_value(point, domain.bounds)? else {
                    return Ok(None);
                };
                if objective < value && objective <= value + 1e-4 * alpha * slope {
                    return Ok(Some((next, objective, alpha)));
                }
            } else if calls.budget_exhausted {
                return Ok(None);
            }
        }
        alpha *= 0.5;
    }
    Ok(None)
}

/// Minimize a smooth scalar objective with equality, inequality and bound constraints.
///
/// The initial point must lie in the box. GRG attempts to restore infeasible
/// residuals before descent. Use [NonlinearConstraints::bound_only] for boxes.
/// A convergence claim needs a small projected reduced gradient and independent
/// stationarity verification. Progress sees every completed record.
///
/// # Errors
///
/// Invalid controls and designs give `InvalidInput`. Callback errors propagate.
///
/// # Examples
///
/// ```
/// use designopt_point::PointBounds;
/// use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
/// use designopt_point::generalized_reduced_gradient::{
///     GeneralizedReducedGradientOptions, generalized_reduced_gradient,
/// };
/// use ndarray::{ArrayView1, array};
/// let mut rows = |x: ArrayView1<'_,f64>| {
///     ConstraintResiduals::new(array![],array![2.*x[1]-x[0]*x[0]-x[0]])
/// };
/// let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows,None,None)?;
/// let result = generalized_reduced_gradient(
///     &mut |x: ArrayView1<'_,f64>| Ok(x[1]-1.5*x[0]+0.5), array![0.,0.].view(),
///     &PointBounds::unbounded(2)?, &mut constraints,
///     &GeneralizedReducedGradientOptions::default(),None,
/// )?;
/// assert!(result.success && (result.point[0]-1.).abs()<1e-5);
/// # Ok::<(),designopt_core::DesignOptError>(())
/// ```
pub fn generalized_reduced_gradient(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &GeneralizedReducedGradientOptions,
    progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    generalized_reduced_gradient_with_callbacks(
        objective,
        initial_point,
        bounds,
        constraints,
        options,
        &mut ConstrainedCallbacks::default(),
        progress,
    )
}

/// Run [generalized_reduced_gradient] with optional analytic derivatives.
///
/// A gradient has one finite entry per design variable. Inequality and equality
/// Jacobians have one row per residual and one column per variable. Missing
/// providers use bounded differences or the exact coefficients of a linear source.
///
/// # Errors
///
/// As for [generalized_reduced_gradient]. Invalid callback outputs give `Evaluation`.
pub fn generalized_reduced_gradient_with_callbacks(
    objective: &mut dyn Objective,
    initial_point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    constraints: &mut NonlinearConstraints<'_>,
    options: &GeneralizedReducedGradientOptions,
    callbacks: &mut ConstrainedCallbacks<'_>,
    mut progress: Option<&mut ConstrainedProgressCallback<'_>>,
) -> Result<ConstrainedOptimizationResult> {
    options.validate()?;
    callbacks.validate()?;
    validate_problem_with_empty(initial_point, bounds, constraints, true)?;
    let n = bounds.dimension();
    options.typical_x.expand(n, "typical_x")?;
    let common = &options.common;
    let check = FinalCheck::new(
        common,
        Some(&options.stationarity),
        options.use_relative_step_size,
        &options.typical_x,
        options.evaluation_batch_size,
    );
    let g_step = CoordinateControl::Scalar(common.gradient_step);
    let j_step = CoordinateControl::Scalar(common.jacobian_step);
    let g_controls =
        check
            .derivatives
            .sweep(&g_step, options.gradient_relative_points.as_ref(), false);
    let j_controls =
        check
            .derivatives
            .sweep(&j_step, options.jacobian_relative_points.as_ref(), false);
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
    let initial = if let Some(residuals) = calls.constraint_values(initial_point, bounds)? {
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
    let domain = Domain::new(bounds, initial.residuals.inequality.len());
    let mut current = initial.clone();
    let mut state = Array1::from_iter(
        initial_point.iter().copied().chain(
            initial
                .residuals
                .inequality
                .iter()
                .copied()
                .map(initial_slack),
        ),
    );
    let fixed = !domain.available[..n].iter().any(|&v| v);
    let mut status = if current.objective.is_finite() {
        OptimizationStatus::MaxIterations
    } else {
        OptimizationStatus::NoFiniteCandidate
    };
    let mut completed = 0;
    let mut previous = None;
    let mut initial_gradient = None;
    let mut last_derivatives = None;
    let retain = keeps_records(common) || progress.is_some();
    for iteration in 1..=common.max_iterations {
        if status != OptimizationStatus::MaxIterations {
            break;
        }
        let mut work = Work::default();
        let mut basic = Vec::new();
        let mut superbasic = Vec::new();
        let mut reduced_gradient_norm = None;
        let mut step_length = 0.;
        let mut linearization = None;

        // 1. Recover feasibility separately. The initial objective need not decrease.
        if current.residuals.violation() > options.newton_tolerance
            || !current.residuals.feasible(&calls.constraints.tolerances)?
        {
            let trial = Trial {
                state: state.clone(),
                values: current.residuals.clone(),
            };
            let Some(next) = restore(
                &mut calls,
                trial,
                &domain,
                Vec::new(),
                options,
                &j_controls,
                callbacks,
                &mut work,
            )?
            else {
                status = if calls.budget_exhausted {
                    OptimizationStatus::MaxEvaluations
                } else {
                    OptimizationStatus::NoFeasibleStep
                };
                break;
            };
            let point = next.state.slice_axis(Axis(0), Slice::from(..n)).to_owned();
            let Some(objective) = calls.objective_value(point.view(), bounds)? else {
                status = OptimizationStatus::MaxEvaluations;
                break;
            };
            if !objective.is_finite() {
                status = OptimizationStatus::NoFiniteCandidate;
                break;
            }
            current = ModelPoint {
                point,
                objective,
                residuals: next.values,
            };
            state = next.state;
        } else if fixed {
            reduced_gradient_norm = Some(0.);
            status = OptimizationStatus::Converged;
        } else {
            // 2. Linearize at the accepted point. Keep the start gradient for verification.
            let gradient = if callbacks.gradient.is_some() {
                objective_gradient_at(
                    &mut calls,
                    &current,
                    bounds,
                    &g_step,
                    &options.typical_x,
                    options.use_relative_step_size,
                    options.evaluation_batch_size,
                    callbacks,
                )?
            } else {
                objective_derivative(
                    &mut calls,
                    &current,
                    bounds,
                    &g_controls,
                    common.difference_scheme,
                    callbacks,
                )?
                .map(|g| {
                    calls.counts.gradient += 1;
                    g.value
                })
            };
            let Some(gradient) = gradient else {
                status = unavailable(&calls);
                break;
            };
            if iteration == 1 {
                initial_gradient = Some(gradient.clone());
            }
            let Some(j) = jacobian_at(
                &mut calls,
                &current.point,
                &current.residuals,
                bounds,
                &j_controls,
                callbacks,
                options,
            )?
            else {
                status = unavailable(&calls);
                break;
            };
            let model = ModelDerivatives {
                objective: gradient,
                inequality: j.inequality,
                equality: j.equality,
                objective_record: None,
                constraint_record: None,
            };
            clear_roundoff_slacks(
                &mut state,
                &domain,
                &model,
                &current.residuals,
                options.newton_tolerance,
            );
            if retain && options.retain_derivatives {
                linearization = Some(linearization_record(&current.point, &model));
            }

            // 3. Project the reduced gradient and update the superbasic inverse Hessian.
            let step = match reduced_step(
                &augmented(&model.inequality, &model.equality),
                &model.objective,
                &state,
                &domain,
                previous.as_ref(),
                &mut work,
            ) {
                Ok(step) => step,
                Err(reason) => {
                    status = reason;
                    break;
                }
            };
            last_derivatives = Some((current.point.clone(), model));
            basic.clone_from(&step.basic);
            superbasic.clone_from(&step.superbasic);
            reduced_gradient_norm = Some(step.norm);
            if step.norm <= options.tolerance {
                status = OptimizationStatus::Converged;
            } else {
                // 4. Stop at the first linearized bound. Restore before testing the cost.
                let slope = step
                    .gradient
                    .dot(&step.direction.select(Axis(0), &step.superbasic));
                if !slope.is_finite() || slope >= 0. {
                    status = OptimizationStatus::NumericalError;
                    break;
                }
                if let Some((next, objective, alpha)) = line_search(
                    &mut calls,
                    &state,
                    current.objective,
                    slope,
                    &step,
                    &domain,
                    options,
                    &j_controls,
                    callbacks,
                    &mut work,
                )? {
                    state = next.state;
                    current = ModelPoint {
                        point: state.slice_axis(Axis(0), Slice::from(..n)).to_owned(),
                        objective,
                        residuals: next.values,
                    };
                    step_length = alpha;
                    previous = Some(step);
                } else if calls.budget_exhausted {
                    status = OptimizationStatus::MaxEvaluations;
                    break;
                } else {
                    status = OptimizationStatus::NoFeasibleStep;
                }
            }
        }
        completed = iteration;
        if retain {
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
            let diagnostics = GeneralizedReducedGradientDiagnostics {
                basic,
                superbasic,
                slacks: state.slice_axis(Axis(0), Slice::from(n..)).to_owned(),
                reduced_gradient_norm,
                newton_iterations: work.corrections,
                basis_changes: work.exchanges,
                step_length,
                evaluation,
            };
            let record = ConstrainedIteration {
                iteration,
                point: current.point.clone(),
                objective_value: current.objective,
                constraints: current.residuals.clone(),
                constraint_violation: current.residuals.violation(),
                diagnostics: Some(Box::new(
                    ConstrainedDiagnostics::GeneralizedReducedGradient(diagnostics),
                )),
                linearization,
                counts: calls.counts,
                elapsed_seconds: start.elapsed().as_secs_f64(),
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
                feasible_directions: None,
                gradient_projection: None,
                inner_result: None,
                program_result: None,
                approximation_result: None,
                moving_asymptotes: None,
                gradient_record: None,
                constraint_jacobian_record: None,
                hessian_record: None,
            };
            let stopped = progress.as_mut().is_some_and(|p| p(&record));
            if keeps_records(common) {
                retain_record(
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
    }

    // A recovered start had no descent gradient. Use the actual starting design for scale.
    if status == OptimizationStatus::Converged && initial_gradient.is_none() && !fixed {
        initial_gradient = objective_gradient_at(
            &mut calls,
            &initial,
            bounds,
            &g_step,
            &options.typical_x,
            options.use_relative_step_size,
            options.evaluation_batch_size,
            callbacks,
        )?;
        if initial_gradient.is_none() {
            status = unavailable(&calls);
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
        completed,
        history,
        start,
    )?;
    result.initial_objective_value = Some(initial.objective);
    result.stationarity_threshold = evidence.as_ref().map(|e| e.threshold);
    result.stationarity_evidence = evidence;
    if status == OptimizationStatus::NoFiniteCandidate {
        result.message =
            "No finite objective was available at the initial or restored design.".into();
    }
    Ok(result)
}

fn unavailable(calls: &ModelCalls<'_, '_>) -> OptimizationStatus {
    if calls.budget_exhausted {
        OptimizationStatus::MaxEvaluations
    } else {
        OptimizationStatus::NumericalError
    }
}
