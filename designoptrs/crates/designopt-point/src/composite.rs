//! Composite objectives and proximal operators for nonsmooth minimization.
//!
//! The objective is `f(x) + g(x)`. The smooth term f has a Lipschitz continuous gradient.
//! The convex term g is closed, is finite somewhere and never equals negative infinity.
//! Its proximal operator minimizes `g(z) + ‖z − v‖² / (2h)` over z for a positive step h.
//! The quadratic makes the minimizer unique. An indicator function is zero on its set and
//! positive infinity elsewhere. Its proximal operator projects v onto that set.
//!
//! Substituting `v = x − h∇f(x)` gives the minimizer of a quadratic model of f plus g.
//! The gradient mapping `(x − prox(v, h)) / h` vanishes exactly when `−∇f(x)` is a
//! subgradient of g at x. This means the affine function through g(x) with that slope
//! lies below g everywhere. This condition proves minimality when f is convex.
//!
//! A design box adds its indicator to g. The proximal operator must solve the combined
//! problem. Clipping a general proximal result can change the minimizer when g couples
//! coordinates.
//!
//! # Examples
//!
//! ```
//! use designopt_point::PointBounds;
//! use designopt_point::composite::{CompositeProblem, prox_l1};
//! use ndarray::{ArrayView1, ArrayView2, array};
//!
//! let bounds = PointBounds::new(array![0., -2.], array![1., 2.])?;
//! let mut prox = |v: ArrayView2<'_, f64>, step| prox_l1(v, step, 1., Some(&bounds));
//! assert_eq!(prox(array![[3., -1.5]].view(), 0.5)?, array![[1., -1.]]);
//! let mut smooth = |x: ArrayView1<'_, f64>| Ok(0.5 * x.dot(&x));
//! let mut gradient = |x: ArrayView1<'_, f64>| Ok(x.to_owned());
//! let mut term = |x: ArrayView1<'_, f64>| Ok(x.mapv(f64::abs).sum());
//! let mut problem = CompositeProblem::new(
//!     &mut smooth, &mut gradient, &mut prox, &mut term,
//!     array![0., 0.], Some(bounds.clone()), Default::default(),
//! )?;
//! assert_eq!(problem.objective(array![[1., -1.]].view())?, array![3.]);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::workflow::PointProblem;
use crate::{
    EvaluationBudget, EvaluationCounts, EvaluationLedger, Gradient, Objective, ObservationWitness,
    PointBounds,
};

/// Failure of a proximal operator.
#[derive(Debug)]
pub enum ProximalError {
    /// A positive L1 reduction rounded away along a free direction.
    /// This leaves the gradient mapping unavailable.
    LostShrinkage,
    /// Invalid inputs or a failure of the user callback. The solver propagates this error.
    Callback(DesignOptError),
}

impl fmt::Display for ProximalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LostShrinkage => {
                formatter.write_str("The L1 reduction is too small to represent.")
            }
            Self::Callback(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for ProximalError {}

impl From<DesignOptError> for ProximalError {
    fn from(error: DesignOptError) -> Self {
        Self::Callback(error)
    }
}

impl From<ProximalError> for DesignOptError {
    fn from(error: ProximalError) -> Self {
        match error {
            ProximalError::LostShrinkage => Self::Numerical(error.to_string()),
            ProximalError::Callback(error) => error,
        }
    }
}

/// Finite minimizers for the input design rows in the same shape and order.
pub type ProximalResult = std::result::Result<Array2<f64>, ProximalError>;

/// Map finite design rows and a positive finite step to proximal minimizers.
///
/// The inputs can lie outside the box. The minimizers must include its indicator.
/// The solver checks the shape, finiteness and bounds. It cannot verify minimality.
pub type ProximalOperator<'a> = dyn FnMut(ArrayView2<'_, f64>, f64) -> ProximalResult + 'a;

fn positive_step(step: f64) -> Result<()> {
    if !step.is_finite() || step <= 0.0 {
        return Err(DesignOptError::InvalidInput(
            "step must be finite and positive.".into(),
        ));
    }
    Ok(())
}

fn check_rows(rows: ArrayView2<'_, f64>, bounds: Option<&PointBounds>) -> Result<()> {
    if bounds.is_some_and(|b| b.dimension() != rows.ncols()) || rows.iter().any(|x| !x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "Design rows must be finite and match the dimension of the bounds.".into(),
        ));
    }
    Ok(())
}

/// Apply soft thresholding to each design row for the weighted L1 norm.
///
/// Each magnitude decreases by `step * weight` down to zero. The norm separates by
/// coordinate, so clipping each minimum to its interval solves the bounded problem.
/// Use weight 1 for the L1 norm and `None` for no box.
///
/// # Errors
///
/// The rows must be finite and match any bounds. The step must be positive and finite.
/// The weight must be nonnegative and finite. See also [`ProximalError::LostShrinkage`].
pub fn prox_l1(
    v: ArrayView2<'_, f64>,
    step: f64,
    weight: f64,
    bounds: Option<&PointBounds>,
) -> ProximalResult {
    positive_step(step)?;
    if !weight.is_finite() || weight < 0.0 {
        return Err(
            DesignOptError::InvalidInput("weight must be finite and nonnegative.".into()).into(),
        );
    }
    check_rows(v, bounds)?;
    let threshold = step * weight;
    let mut result = v.to_owned();
    for ((_, j), coordinate) in result.indexed_iter_mut() {
        let x = *coordinate;
        let shrunk = (x.abs() - threshold).max(0.0).copysign(x);
        let (lo, hi) = bounds.map_or((f64::NEG_INFINITY, f64::INFINITY), |b| {
            (b.lower()[j], b.upper()[j])
        });
        *coordinate = shrunk.clamp(lo, hi);
        let can_shrink = (x > 0.0 && x > lo) || (x < 0.0 && x < hi);
        if weight > 0.0 && *coordinate == x && can_shrink {
            return Err(ProximalError::LostShrinkage);
        }
    }
    Ok(result)
}

/// Project each design row onto a closed box for its indicator function.
///
/// # Errors
///
/// Rows must be finite and match the box. The step must be positive and finite.
pub fn prox_box(v: ArrayView2<'_, f64>, step: f64, bounds: &PointBounds) -> ProximalResult {
    positive_step(step)?;
    check_rows(v, Some(bounds))?;
    let mut result = v.to_owned();
    for ((_, j), x) in result.indexed_iter_mut() {
        *x = x.clamp(bounds.lower()[j], bounds.upper()[j]);
    }
    Ok(result)
}

/// Project each design row onto the nonnegative orthant by setting negative coordinates to zero.
///
/// # Errors
///
/// Rows must be finite. The step must be positive and finite.
pub fn prox_nonnegative(v: ArrayView2<'_, f64>, step: f64) -> ProximalResult {
    positive_step(step)?;
    check_rows(v, None)?;
    Ok(v.mapv(|x| x.max(0.0)))
}

fn norm(row: ArrayView1<'_, f64>) -> f64 {
    row.iter().copied().fold(0.0, f64::hypot)
}

fn outside_ball(row: ArrayView1<'_, f64>, radius: f64) -> bool {
    if norm(row) > radius {
        return true;
    }
    // Also check the common sum-of-squares indicator when the squares retain precision.
    if radius < (f64::MIN_POSITIVE * row.len() as f64).sqrt() {
        return false;
    }
    let ordinary_norm = row.dot(&row).sqrt();
    ordinary_norm.is_finite() && ordinary_norm > radius
}

/// Project each design row radially onto a closed Euclidean ball about zero.
///
/// Use radius 1 for the unit ball. The projection preserves points inside the ball.
///
/// # Errors
///
/// Rows must be finite. The step must be positive and finite. The radius must be
/// nonnegative and finite.
pub fn prox_l2_ball(v: ArrayView2<'_, f64>, step: f64, radius: f64) -> ProximalResult {
    positive_step(step)?;
    if !radius.is_finite() || radius < 0.0 {
        return Err(
            DesignOptError::InvalidInput("radius must be finite and nonnegative.".into()).into(),
        );
    }
    check_rows(v, None)?;
    let mut result = v.to_owned();
    for mut row in result.rows_mut() {
        if !outside_ball(row.view(), radius) {
            continue;
        }
        // The unscaled length can overflow even for finite coordinates.
        let scale = row.iter().fold(0.0_f64, |scale, x| scale.max(x.abs()));
        row /= scale;
        let length = norm(row.view());
        row /= length;
        row *= radius;
        // A rounded boundary point can give an infinite indicator.
        while outside_ball(row.view(), radius) {
            row.mapv_inplace(|x| libm::nextafter(x, 0.0));
        }
    }
    Ok(result)
}

/// Minimize a smooth function plus a convex term with a known proximal operator.
pub struct CompositeProblem<'a> {
    /// Smooth term f. It must return a finite scalar at each design in the box.
    pub smooth: &'a mut dyn Objective,
    /// Gradient of f. Return one finite component per coordinate throughout the box.
    pub smooth_gradient: &'a mut dyn Gradient,
    /// Proximal operator for g including any design box.
    pub prox: &'a mut ProximalOperator<'a>,
    /// Value of g throughout the box. Positive infinity excludes a design from the
    /// domain. Every other value must be finite.
    pub nonsmooth_value: &'a mut dyn Objective,
    initial_design: Array1<f64>,
    bounds: PointBounds,
    /// Cap on paired evaluations of f and g. The default allows unlimited rows.
    /// Gradients and proximal calls count separately in `gradient` and `subproblems`.
    pub evaluation_budget: EvaluationBudget,
}

impl<'a> CompositeProblem<'a> {
    /// Bind the four callbacks and one starting design without evaluating it.
    ///
    /// Supply `None` for unbounded variables. Set [`Self::evaluation_budget`] to limit
    /// the number of objective rows.
    ///
    /// # Errors
    ///
    /// The initial design must be nonempty, finite and inside the supplied bounds.
    pub fn new(
        smooth: &'a mut dyn Objective,
        smooth_gradient: &'a mut dyn Gradient,
        prox: &'a mut ProximalOperator<'a>,
        nonsmooth_value: &'a mut dyn Objective,
        initial_design: Array1<f64>,
        bounds: Option<PointBounds>,
        evaluation_budget: EvaluationBudget,
    ) -> Result<Self> {
        if initial_design.is_empty() {
            return Err(DesignOptError::InvalidInput(
                "initial_design must be nonempty.".into(),
            ));
        }
        let bounds = match bounds {
            Some(bounds) => bounds,
            None => PointBounds::unbounded(initial_design.len())?,
        };
        if !bounds.contains(initial_design.view()) {
            return Err(DesignOptError::InvalidInput(
                "initial_design must be finite, match and lie inside bounds.".into(),
            ));
        }
        Ok(Self {
            smooth,
            smooth_gradient,
            prox,
            nonsmooth_value,
            initial_design,
            bounds,
            evaluation_budget,
        })
    }

    /// Borrow the starting design.
    pub fn initial_design(&self) -> &Array1<f64> {
        &self.initial_design
    }

    /// Borrow the supplied bounds or infinite limits in each coordinate.
    pub fn design_bounds(&self) -> &PointBounds {
        &self.bounds
    }

    fn values(&mut self, rows: ArrayView2<'_, f64>) -> Result<(Array1<f64>, Array1<f64>)> {
        let smooth = self.smooth.evaluate_rows(rows)?;
        if smooth.len() != rows.nrows() || smooth.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::Evaluation(
                "smooth must return one finite value per row.".into(),
            ));
        }
        let term = self.nonsmooth_value.evaluate_rows(rows)?;
        if term.len() != rows.nrows() || term.iter().any(|x| x.is_nan() || *x == f64::NEG_INFINITY)
        {
            return Err(DesignOptError::Evaluation(
                "nonsmooth_value must return one finite value or +inf per row.".into(),
            ));
        }
        if smooth
            .iter()
            .zip(&term)
            .any(|(f, g)| g.is_finite() && !(f + g).is_finite())
        {
            return Err(DesignOptError::Evaluation(
                "The sum of finite smooth and nonsmooth_value terms overflowed.".into(),
            ));
        }
        Ok((smooth, term))
    }

    /// Return one value of f plus g per design row outside the solver budget.
    ///
    /// Rows outside the box give positive infinity without a callback.
    ///
    /// # Errors
    ///
    /// The rows must be finite and match the starting design. Callback failures, invalid
    /// outputs and overflow of the sum of two finite values return errors.
    pub fn objective(&mut self, points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        check_rows(points, Some(&self.bounds))?;
        let inside: Vec<_> = points
            .outer_iter()
            .enumerate()
            .filter_map(|(i, row)| self.bounds.contains(row).then_some(i))
            .collect();
        let mut values = Array1::from_elem(points.nrows(), f64::INFINITY);
        if !inside.is_empty() {
            let rows = points.select(Axis(0), &inside);
            let (smooth, term) = self.values(rows.view())?;
            for (i, &index) in inside.iter().enumerate() {
                values[index] = smooth[i] + term[i];
            }
        }
        Ok(values)
    }

    /// Borrow the sum as a scalar problem for inspection and plotting.
    ///
    /// The adapter keeps the starting design, box and budget. It omits derivatives
    /// and the proximal operator.
    pub fn to_optimization_problem(&mut self) -> PointProblem<'_, '_> {
        let evaluation_budget = self.evaluation_budget;
        let bounds = self.bounds.clone();
        let initial_design = self.initial_design.clone().insert_axis(Axis(0));
        PointProblem {
            objective: self,
            constraints: None,
            bounds,
            initial_design,
            integer_variables: Vec::new(),
            evaluation_budget,
        }
    }
}

impl Objective for CompositeProblem<'_> {
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64> {
        Ok(self.objective(point.insert_axis(Axis(0)))?[0])
    }

    fn allows_positive_infinity(&self) -> bool {
        true
    }

    fn accepts_row_batches(&self) -> bool {
        self.smooth.accepts_row_batches() && self.nonsmooth_value.accepts_row_batches()
    }

    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        self.objective(points)
    }
}

/// Count paired objective rows, smooth gradients and proximal subproblems for one solve.
pub(crate) struct CompositeEvaluator<'run, 'model> {
    problem: &'run mut CompositeProblem<'model>,
    ledger: EvaluationLedger,
    gradient_evaluations: usize,
    prox_evaluations: usize,
}

impl<'run, 'model> CompositeEvaluator<'run, 'model> {
    pub(crate) fn new(
        problem: &'run mut CompositeProblem<'model>,
        max_evaluations: Option<usize>,
    ) -> Self {
        let total = problem
            .evaluation_budget
            .total
            .into_iter()
            .chain(max_evaluations)
            .min();
        Self {
            problem,
            ledger: EvaluationLedger::new(EvaluationBudget { total }),
            gradient_evaluations: 0,
            prox_evaluations: 0,
        }
    }

    pub(crate) fn initial_design(&self) -> &Array1<f64> {
        self.problem.initial_design()
    }

    pub(crate) fn design_bounds(&self) -> &PointBounds {
        self.problem.design_bounds()
    }

    fn check_design(&self, point: ArrayView1<'_, f64>) -> Result<()> {
        if !self.design_bounds().contains(point) {
            return Err(DesignOptError::InvalidInput(
                "Design must lie inside bounds.".into(),
            ));
        }
        Ok(())
    }

    /// Reserve one row before either term runs. Return None if the budget denied it.
    pub(crate) fn values(&mut self, point: ArrayView1<'_, f64>) -> Result<Option<(f64, f64)>> {
        self.check_design(point)?;
        let Ok(mut reservation) = self.ledger.reserve(1, 0) else {
            return Ok(None);
        };
        reservation.begin_objective(1)?;
        let (smooth, term) = self.problem.values(point.insert_axis(Axis(0)))?;
        Ok(Some((smooth[0], term[0])))
    }

    pub(crate) fn gradient(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        self.check_design(point)?;
        self.gradient_evaluations += 1;
        let gradient = self.problem.smooth_gradient.evaluate(point)?;
        if gradient.len() != point.len() || gradient.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::Evaluation(
                "smooth_gradient must return one finite component per coordinate.".into(),
            ));
        }
        Ok(gradient)
    }

    /// Return None only when a positive L1 threshold rounded away.
    pub(crate) fn prox(
        &mut self,
        v: ArrayView1<'_, f64>,
        step: f64,
    ) -> Result<Option<Array1<f64>>> {
        let row = v.insert_axis(Axis(0));
        check_rows(row, Some(self.design_bounds()))?;
        positive_step(step)?;
        self.prox_evaluations += 1;
        let result = match (self.problem.prox)(row, step) {
            Ok(result) => result,
            Err(ProximalError::LostShrinkage) => return Ok(None),
            Err(ProximalError::Callback(error)) => return Err(error),
        };
        if result.dim() != row.dim() || result.iter().any(|x| !x.is_finite()) {
            return Err(DesignOptError::Evaluation(
                "prox must return finite rows with the input shape.".into(),
            ));
        }
        let trial = result.remove_axis(Axis(0));
        if !self.design_bounds().contains(trial.view()) {
            return Err(DesignOptError::Evaluation(
                "prox must include the box indicator and return a design in bounds.".into(),
            ));
        }
        Ok(Some(trial))
    }

    /// Measure stationarity at the accepted point. A step lost to rounding cannot
    /// establish a fixed point, so return positive infinity when evidence is unavailable.
    pub(crate) fn mapping_norm(
        &mut self,
        point: ArrayView1<'_, f64>,
        gradient: ArrayView1<'_, f64>,
        step: f64,
    ) -> Result<f64> {
        positive_step(step)?;
        let mut shifted = point.to_owned();
        for (x, &g) in shifted.iter_mut().zip(gradient) {
            let v = *x - step * g;
            if !v.is_finite() || (v == *x && g != 0.0) {
                return Ok(f64::INFINITY);
            }
            *x = v;
        }
        let Some(trial) = self.prox(shifted.view(), step)? else {
            return Ok(f64::INFINITY);
        };
        let mut norm = 0.0_f64;
        for (&x, &z) in point.iter().zip(&trial) {
            let component = (x - z) / step;
            if !component.is_finite() || (x != z && component == 0.0) {
                return Ok(f64::INFINITY);
            }
            norm = norm.hypot(component);
        }
        Ok(norm)
    }

    /// Reuse the accepted observation. A denied initial row leaves feasibility unknown.
    pub(crate) fn witness(
        &self,
        point: ArrayView1<'_, f64>,
        objective_value: Option<f64>,
    ) -> Result<Option<ObservationWitness>> {
        let Some(value) = objective_value.filter(|value| !value.is_nan()) else {
            return Ok(None);
        };
        let feasible = value.is_finite() && self.design_bounds().contains(point);
        ObservationWitness::new(point.to_owned(), Some(value), feasible, None).map(Some)
    }

    pub(crate) fn counts(&self) -> EvaluationCounts {
        EvaluationCounts {
            gradient: self.gradient_evaluations,
            subproblems: self.prox_evaluations,
            ..self.ledger.counts()
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/composite_evaluation.rs"]
mod tests;
