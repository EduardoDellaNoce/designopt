//! Square nonlinear systems with optional bounds.
//!
//! A root solves every equation in the vector `F(x) = 0`. The infinity norm
//! of `F` is the largest absolute residual. One tolerance therefore checks
//! every equation. Scale the equations to comparable units first.
//!
//! For differentiable `F` with Jacobian `J`, the gradient of half its squared
//! Euclidean norm is `Jᵀ F`. Projection removes components whose descent a bound
//! blocks. This gradient can vanish at a non-root if a bound excludes a root
//! or if `J` is singular. Stationarity proves neither a minimum nor the absence
//! of a root. The check uses a fresh Jacobian because secant updates can lose
//! accuracy in directions the steps did not explore.
//!
//! # Example
//!
//! ```
//! use designopt_point::equations::EquationProblem;
//! use ndarray::{ArrayView1, array};
//!
//! let mut residual = |x: ArrayView1<'_, f64>| Ok(array![x[0].powi(2) - 4.0]);
//! let mut system = EquationProblem::new(
//!     &mut residual, array![1.0], None, None, Default::default(),
//! )?;
//! let values = system.evaluate_residuals(array![[1.0], [2.0]].view())?;
//! assert_eq!(values, array![[-3.0], [0.0]]);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::VecDeque;
use std::time::Instant;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};

use crate::differentiation::{
    CoordinateControl, DerivativeControls, FirstDerivativeStencil, VectorFunction, jacobian_sweep,
    projected_gradient, validate_evaluation_batch_size,
};
use crate::least_squares::{Jacobian, Residual};
use crate::{
    DEFAULT_GRADIENT_STEP, EvaluationBudget, EvaluationCounts, EvaluationLedger,
    ObservationWitness, OptimizationStatus, PointBounds, QualificationEvidence, qualify_result,
};

/// A system of n equations in n real variables with one starting design.
pub struct EquationProblem<'a> {
    residual: &'a mut dyn Residual,
    initial_design: Array1<f64>,
    jacobian: Option<&'a mut dyn Jacobian>,
    bounds: PointBounds,
    /// Optional name of the equation system. Default: `None`.
    pub name: Option<String>,
    /// Cap on residual rows per solve, including numerical probes.
    pub evaluation_budget: EvaluationBudget,
}

impl<'a> EquationProblem<'a> {
    /// Check the starting design and bounds without calling either model.
    ///
    /// The residual returns n finite values per design. The optional Jacobian
    /// returns an n by n finite matrix with the derivatives of equation i in row i.
    /// Without it, solvers use bounded finite differences. Omit bounds for an
    /// unbounded system. Analytic Jacobians consume no residual rows.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for an empty or nonfinite start, incompatible
    /// dimensions, or a start outside the box.
    pub fn new(
        residual: &'a mut dyn Residual,
        initial_design: Array1<f64>,
        jacobian: Option<&'a mut dyn Jacobian>,
        bounds: Option<PointBounds>,
        evaluation_budget: EvaluationBudget,
    ) -> Result<Self> {
        if initial_design.is_empty() || initial_design.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "initial_design must be a nonempty finite vector".into(),
            ));
        }
        let bounds = match bounds {
            Some(bounds) => bounds,
            None => PointBounds::unbounded(initial_design.len())?,
        };
        if !bounds.contains(initial_design.view()) {
            return Err(DesignOptError::InvalidInput(
                "initial_design must match and lie inside bounds".into(),
            ));
        }
        Ok(Self {
            residual,
            initial_design,
            jacobian,
            bounds,
            name: None,
            evaluation_budget,
        })
    }

    /// Return the finite starting design inside the box.
    pub fn initial_design(&self) -> &Array1<f64> {
        &self.initial_design
    }

    /// Return the box, with infinite limits when the caller supplied no bounds.
    pub fn design_bounds(&self) -> &PointBounds {
        &self.bounds
    }

    /// Return whether the system has an analytic Jacobian.
    pub fn has_jacobian(&self) -> bool {
        self.jacobian.is_some()
    }

    /// Evaluate design rows outside a solver budget. The output has the input shape.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for the wrong width or a nonfinite or out-of-box design.
    /// Propagates callback errors and rejects nonfinite or wrong-length residuals.
    pub fn evaluate_residuals(&mut self, points: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        ResidualRows {
            residual: self.residual,
            bounds: &self.bounds,
            ledger: EvaluationLedger::new(EvaluationBudget::default()),
            denied_rows: None,
        }
        .evaluate_batch(points)
    }
}

/// Tolerances, work limits, and diagnostics common to equation solvers.
#[derive(Clone, Debug)]
pub struct EquationOptions {
    /// Maximum attempted steps, including rejected trials. Default: `100`. Zero checks only the start.
    pub max_iterations: usize,
    /// Residual row cap. The smaller of this and the problem budget applies. Default: `None`.
    pub max_evaluations: Option<usize>,
    /// Finite nonnegative absolute tolerance for each residual. Default: `1e-8`.
    pub residual_tolerance: f64,
    /// Finite nonnegative absolute tolerance for each projected gradient component. Default: `1e-8`.
    pub gradient_tolerance: f64,
    /// Finite nonnegative relative step threshold for stagnation. Default: `1e-12`.
    pub step_tolerance: f64,
    /// Positive finite three-point difference step relative to `max(1, |x_i|)`.
    /// Default: [`DEFAULT_GRADIENT_STEP`]. Probes stay inside the box.
    pub jacobian_step: f64,
    /// Positive maximum probe rows per budget reservation. Default: `Some(1)`.
    /// `None` reserves all probes together. Tradeoff: larger batches reduce
    /// reservations but must fit the remaining budget as a unit.
    /// The native [`Residual`] callback receives one design per call.
    pub evaluation_batch_size: Option<usize>,
    /// Keep the first, latest, and every such iteration. Positive. Default: `1`.
    pub history_stride: usize,
    /// Keep at most this many recent records. Positive when supplied. Default: `None`.
    pub history_limit: Option<usize>,
    /// Keep derivative matrices in history. False saves memory. Default: `true`.
    pub retain_derivatives: bool,
}

impl Default for EquationOptions {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            max_evaluations: None,
            residual_tolerance: 1e-8,
            gradient_tolerance: 1e-8,
            step_tolerance: 1e-12,
            jacobian_step: DEFAULT_GRADIENT_STEP,
            evaluation_batch_size: Some(1),
            history_stride: 1,
            history_limit: None,
            retain_derivatives: true,
        }
    }
}

impl EquationOptions {
    /// Check all shared controls before evaluating the system.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for an out-of-domain tolerance, step, or count.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("residual_tolerance", self.residual_tolerance),
            ("gradient_tolerance", self.gradient_tolerance),
            ("step_tolerance", self.step_tolerance),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be finite and nonnegative"
                )));
            }
        }
        if !self.jacobian_step.is_finite() || self.jacobian_step <= 0.0 {
            return Err(DesignOptError::InvalidInput(
                "jacobian_step must be finite and positive".into(),
            ));
        }
        if self.history_stride == 0 {
            return Err(DesignOptError::InvalidInput(
                "history_stride must be positive".into(),
            ));
        }
        if self.history_limit == Some(0) {
            return Err(DesignOptError::InvalidInput(
                "history_limit must be positive when supplied".into(),
            ));
        }
        validate_evaluation_batch_size(self.evaluation_batch_size)
    }
}

/// Last accepted design and the evidence for the equation solver's decision.
///
/// Only a checked root gives [`OptimizationStatus::Converged`].
/// [`OptimizationStatus::ResidualStationary`] requires a non-root and a fresh
/// projected gradient within tolerance. A callback stop takes priority over both tests.
#[derive(Clone, Debug, serde::Serialize)]
pub struct EquationResult<I> {
    /// Returned finite design inside the box.
    pub point: Array1<f64>,
    /// Residuals at the returned design, absent if the initial row was denied.
    pub final_residuals: Option<Array1<f64>>,
    /// Largest absolute final residual, absent without a residual observation.
    pub residual_norm: Option<f64>,
    /// Infinity norm of the projected gradient from a fresh Jacobian at this observation.
    /// A component just above tolerance rounds upward if nearest rounding would change the verdict.
    /// Absent without a matching finite check.
    pub gradient_norm: Option<f64>,
    /// Scalar measure for comparisons and plots, equal to `residual_norm`.
    pub objective_value: Option<f64>,
    /// Initial design of the system.
    pub initial_point: Array1<f64>,
    /// Largest absolute initial residual, absent if the initial row was denied.
    pub initial_objective_value: Option<f64>,
    /// Final qualified termination reason.
    pub status: OptimizationStatus,
    /// Solver decision before final feasibility qualification.
    pub solver_status: OptimizationStatus,
    /// True only for a checked root.
    pub success: bool,
    /// Explanation of the termination decision.
    pub message: String,
    /// Completed steps, including rejected trials.
    pub n_iterations: usize,
    /// Objective rows and batches count actual residual calls, one row per call.
    /// Gradient work counts analytic Jacobians and numerical sweeps, including interrupted sweeps.
    pub counts: EvaluationCounts,
    /// True for any evaluated design. Absent without a residual observation.
    pub feasible: Option<bool>,
    /// Zero for any evaluated design. Absent without a residual observation.
    pub constraint_violation: Option<f64>,
    /// Selected iteration records in chronological order.
    pub history: Vec<I>,
    /// Seconds for the complete call, including callbacks.
    pub elapsed_seconds: f64,
}

/// Check each physical callback and reserve each group of probes as a unit.
struct ResidualRows<'a> {
    residual: &'a mut dyn Residual,
    bounds: &'a PointBounds,
    ledger: EvaluationLedger,
    denied_rows: Option<usize>,
}

impl VectorFunction for ResidualRows<'_> {
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        self.evaluate_batch(point.insert_axis(Axis(0)))
            .map(|rows| rows.remove_axis(Axis(0)))
    }

    fn evaluate_batch(&mut self, points: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        if points.ncols() != self.bounds.dimension()
            || points
                .rows()
                .into_iter()
                .any(|point| !self.bounds.contains(point))
        {
            return Err(DesignOptError::InvalidInput(
                "points must be finite and lie inside matching bounds".into(),
            ));
        }
        let mut reservation = self.ledger.reserve(points.nrows(), 0).map_err(|error| {
            self.denied_rows = Some(error.objective_rows);
            DesignOptError::Evaluation(error.to_string())
        })?;
        let mut rows = Array2::zeros(points.dim());
        for (mut row, point) in rows.rows_mut().into_iter().zip(points.rows()) {
            reservation.begin_objective(1)?;
            let values = self.residual.evaluate(point)?;
            if values.len() != point.len() || values.iter().any(|value| !value.is_finite()) {
                return Err(DesignOptError::Evaluation(
                    "a square system requires one finite residual per design variable".into(),
                ));
            }
            row.assign(&values);
        }
        Ok(rows)
    }
}

/// Largest absolute component, without squaring large entries.
pub(crate) fn residual_norm(residuals: &Array1<f64>) -> f64 {
    residuals
        .iter()
        .fold(0.0_f64, |norm, value| norm.max(value.abs()))
}

/// Recompute signs and threshold decisions that dot-product roundoff could change.
fn checked_gradient_norm(
    jacobian: &Array2<f64>,
    residuals: &Array1<f64>,
    point: &Array1<f64>,
    bounds: &PointBounds,
    tolerance: f64,
) -> Option<f64> {
    let mut gradient = Array1::zeros(point.len());
    for (component, column) in gradient.iter_mut().zip(jacobian.columns()) {
        let mut sum = 0.0;
        let mut magnitude = 0.0;
        for (&j, &r) in column.iter().zip(residuals) {
            let product = j * r;
            sum += product;
            magnitude += product.abs();
        }
        // Projection could hide an overflow on a blocked coordinate.
        if !sum.is_finite() {
            return None;
        }
        let error = 2.0 * residuals.len() as f64 * (f64::EPSILON * magnitude + f64::from_bits(1));
        if sum.abs() <= error || (sum.abs() - tolerance).abs() <= error {
            let exact =
                |x| BigRational::from_float(x).expect("finite Jacobian, residuals and tolerance");
            let total = column
                .iter()
                .zip(residuals)
                .filter(|&(&j, &r)| j != 0.0 && r != 0.0)
                .map(|(&j, &r)| exact(j) * exact(r))
                .sum::<BigRational>();
            sum = total.to_f64()?;
            if !sum.is_finite() || (sum == 0.0 && !total.is_zero()) {
                return None;
            }
            // Nearest rounding can turn a failed exact check into equality.
            if sum.abs() == tolerance && total.abs() > exact(tolerance) {
                sum = tolerance.next_up().copysign(sum);
                if !sum.is_finite() {
                    return None;
                }
            }
        }
        *component = sum;
    }
    let (projected, _) = projected_gradient(point, &gradient, bounds);
    Some(residual_norm(&projected))
}

/// The scalar witness alone cannot distinguish residual vectors with the same norm.
struct EquationObservation {
    witness: ObservationWitness,
    residuals: Array1<f64>,
}

impl EquationObservation {
    fn new(point: &Array1<f64>, residuals: &Array1<f64>) -> Self {
        Self {
            witness: ObservationWitness {
                point: point.clone(),
                objective_value: Some(residual_norm(residuals)),
                feasible: true,
                constraint_violation: Some(0.0),
            },
            residuals: residuals.clone(),
        }
    }

    fn matches(
        &self,
        point: &Array1<f64>,
        residuals: Option<&Array1<f64>>,
        norm: Option<f64>,
    ) -> bool {
        self.witness.matches(point.view(), norm) && residuals == Some(&self.residuals)
    }
}

/// Keep evidence independent of mutable solver arrays and history retention.
pub(crate) struct EquationEvaluator<'a> {
    rows: ResidualRows<'a>,
    initial_design: &'a Array1<f64>,
    jacobian: Option<&'a mut dyn Jacobian>,
    options: &'a EquationOptions,
    jacobian_attempts: usize,
    root: Option<EquationObservation>,
    gradient_check: Option<(EquationObservation, f64)>,
}

type CheckedJacobian = (Array2<f64>, Option<f64>);

impl<'a> EquationEvaluator<'a> {
    pub(crate) fn new(problem: &'a mut EquationProblem<'_>, options: &'a EquationOptions) -> Self {
        let total = problem
            .evaluation_budget
            .total
            .into_iter()
            .chain(options.max_evaluations)
            .min();
        Self {
            rows: ResidualRows {
                residual: problem.residual,
                bounds: &problem.bounds,
                ledger: EvaluationLedger::new(EvaluationBudget { total }),
                denied_rows: None,
            },
            initial_design: &problem.initial_design,
            jacobian: problem
                .jacobian
                .as_mut()
                .map(|callback| &mut **callback as &mut dyn Jacobian),
            options,
            jacobian_attempts: 0,
            root: None,
            gradient_check: None,
        }
    }

    /// Only solver trials can establish a root. Numerical probes cannot.
    pub(crate) fn residual(&mut self, point: &Array1<f64>) -> Result<Option<Array1<f64>>> {
        let result = self.rows.evaluate(point.view());
        if self.rows.ledger.exhausted() {
            return Ok(None);
        }
        let values = result?;
        if residual_norm(&values) <= self.options.residual_tolerance {
            self.root = Some(EquationObservation::new(point, &values));
        }
        Ok(Some(values))
    }

    /// Count even interrupted sweeps. A denied or failed sweep invalidates the previous check.
    pub(crate) fn jacobian(
        &mut self,
        point: &Array1<f64>,
        residuals: &Array1<f64>,
        force_numerical: bool,
    ) -> Result<Option<CheckedJacobian>> {
        self.gradient_check = None;
        self.jacobian_attempts += 1;
        let bounds = self.rows.bounds;
        let matrix = if !force_numerical && let Some(callback) = self.jacobian.as_deref_mut() {
            let matrix = callback.evaluate(point.view())?;
            if matrix.dim() != (point.len(), point.len()) || matrix.iter().any(|x| !x.is_finite()) {
                return Err(DesignOptError::Evaluation(
                    "jacobian must be finite with one row and column per variable".into(),
                ));
            }
            matrix
        } else {
            let step = CoordinateControl::Scalar(self.options.jacobian_step);
            let mut controls = DerivativeControls::nominal(&step, &CoordinateControl::Scalar(1.0));
            controls.evaluation_batch_size = self.options.evaluation_batch_size;
            let sweep = jacobian_sweep(
                &mut self.rows,
                point.view(),
                Some(bounds),
                &controls,
                Some(residuals.view()),
                FirstDerivativeStencil::Central,
            );
            if self.rows.ledger.exhausted() {
                return Ok(None);
            }
            sweep?.value
        };
        let norm = checked_gradient_norm(
            &matrix,
            residuals,
            point,
            bounds,
            self.options.gradient_tolerance,
        );
        self.gradient_check = norm.map(|value| (EquationObservation::new(point, residuals), value));
        Ok(Some((matrix, norm)))
    }

    pub(crate) fn counts(&self) -> EvaluationCounts {
        EvaluationCounts {
            gradient: self.jacobian_attempts,
            ..self.rows.ledger.counts()
        }
    }

    /// Require matching evidence only for a root or a stationary non-root.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn result<I>(
        &self,
        point: Array1<f64>,
        residuals: Option<Array1<f64>>,
        initial_value: Option<f64>,
        mut status: OptimizationStatus,
        message: impl Into<String>,
        n_iterations: usize,
        history: VecDeque<I>,
        started: Instant,
        subproblems: usize,
    ) -> EquationResult<I> {
        let mut message = message.into();
        let norm = residuals.as_ref().map(residual_norm);
        let gradient_norm = self
            .gradient_check
            .as_ref()
            .filter(|(observation, _)| observation.matches(&point, residuals.as_ref(), norm))
            .map(|(_, norm)| *norm);
        if status == OptimizationStatus::Converged
            && !self
                .root
                .as_ref()
                .is_some_and(|root| root.matches(&point, residuals.as_ref(), norm))
        {
            status = OptimizationStatus::Stalled;
            message = "The returned observation does not establish a root.".into();
        } else if status == OptimizationStatus::ResidualStationary
            && !(norm.is_some_and(|n| n.is_finite() && n > self.options.residual_tolerance)
                && gradient_norm.is_some_and(|g| g <= self.options.gradient_tolerance))
        {
            status = OptimizationStatus::Stalled;
            message = "The returned observation does not establish residual stationarity.".into();
        }
        let evidence = if residuals.is_some() {
            QualificationEvidence::Known(self.rows.bounds.contains(point.view()))
        } else {
            QualificationEvidence::BudgetDenied
        };
        if let Some(rows) = self.rows.denied_rows {
            message = format!(
                "The evaluation budget denied an objective batch of {rows} rows. The result keeps the last accepted design."
            );
        }
        let qualified = qualify_result(
            status,
            status == OptimizationStatus::Converged,
            evidence,
            self.rows.ledger.exhausted(),
        );
        EquationResult {
            point,
            final_residuals: residuals,
            residual_norm: norm,
            gradient_norm,
            objective_value: norm,
            initial_point: self.initial_design.clone(),
            initial_objective_value: initial_value,
            status: qualified.status,
            solver_status: qualified.solver_status,
            success: qualified.success,
            message,
            n_iterations,
            counts: EvaluationCounts {
                subproblems,
                ..self.counts()
            },
            feasible: qualified.feasible,
            constraint_violation: norm.map(|_| 0.0),
            history: history.into(),
            elapsed_seconds: started.elapsed().as_secs_f64(),
        }
    }
}

#[cfg(test)]
#[path = "../tests/unit/equation_evidence.rs"]
mod equation_evidence;
