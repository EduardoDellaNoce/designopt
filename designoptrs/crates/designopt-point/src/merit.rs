//! Compose objective scalarization and constraint terms into one merit value per design.
//!
//! An [`ObjectiveEvaluator`] calls an objective (one column, or several columns through
//! a [`MultiObjective`]) and optional nonlinear constraints for a batch of design rows. It reduces
//! several objective columns to one scalar per row (the row sum, or a caller [`Scalarizer`]) and
//! adds the constraint terms that [`EvaluationOptions`] configures. The result is the *merit*: the
//! scalar that a solver minimizes. [`ObjectiveEvaluator::evaluate`] also returns one
//! [`ObjectiveEvaluation`] record per row, which explains the merit term by term: the totals and
//! one penalty or barrier term per residual (the per-constraint decomposition).
//! [`ObjectiveEvaluator::evaluate_batch`] returns the same decomposition as one
//! [`ObjectiveEvaluationBatch`] with sample-row arrays. The evaluator implements [`Objective`],
//! so any scalar solver of this crate can minimize the merit.
//!
//! With inequality residuals `c` (feasible when `c <= 0`), equality residuals `h`, the scalarized
//! objective `u`, and the penalty constant `r`, the merit of one row is
//!
//! ```text
//! merit = u + sum(lambda_i * c) + sum(w_i * max(c, 0)) + sum(lambda_e * h) + sum(w_e * |h|)
//!           + [r > 0] * (r * sum(B(c)) + (sum(P_i(c)) + sum(P_e(h))) / r)
//! ```
//!
//! `lambda_i` and `lambda_e` are Lagrange multipliers, `w_i` and `w_e` are nonnegative merit
//! weights, `P_i` and `P_e` are the inequality and equality penalties (default squared excess
//! `max(c, 0)^2` and `h^2`), and `B` is an optional inequality barrier, used only when no custom
//! inequality penalty is set (for example `-log(-c)`, which is `+inf` at `c >= 0`). A length-one
//! multiplier or weight vector applies to every residual of its group.
//!
//! Penalties are divided by `r`, so a smaller `r` makes the exterior penalty stronger and a
//! zero penalty stays zero. A barrier is multiplied by `r`, so a smaller `r` weakens the interior
//! barrier, and the sequence of minimizers approaches the constrained minimum from inside. This is
//! the classical penalty and barrier continuation. The Lagrange and merit-weight terms form an
//! augmented Lagrangian when the multipliers estimate the constraint multipliers. These terms
//! change the minimized scalar. They do not certify feasibility: a design is feasible only when its
//! residuals meet their tolerances, and the merit alone never decides that.
//!
//! Policy callbacks (penalties and barrier) run when `r > 0`, and also for records, so a record
//! holds the full decomposition. At `r == 0`, [`ObjectiveEvaluator::values`] runs no policy.
//! Under `NonfiniteModelPolicy::Reject`, a rejected row (a `+inf` inequality, an infinite
//! equality, or a `+inf` objective) has merit `+inf`. An inactive `-inf` inequality contributes
//! zero to every term. A scalar objective can also mark domain exclusions independently
//! through [`Objective::allows_positive_infinity`].

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;
use std::rc::Rc;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::constrained::{
    ConstraintResiduals, NonfiniteModelPolicy, NonlinearConstraints, PenaltyFunction,
};
use crate::population::MultiObjective;
use crate::{EvaluationCounts, Objective};

/// Reduce an objective matrix (one row per design) to one scalar per row.
type ScalarizerCallback = dyn FnMut(ArrayView2<'_, f64>) -> Result<Array1<f64>>;

/// Reduce an objective matrix with one row per design to one scalar per row.
///
/// The evaluator calls it only for two or more objective columns. It must return one finite value
/// per input row. Clones share one callback, so captured state is shared too.
#[derive(Clone)]
pub struct Scalarizer(Rc<RefCell<ScalarizerCallback>>);

impl std::fmt::Debug for Scalarizer {
    /// Identify a callback without exposing its captured state.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Scalarizer")
    }
}

impl Scalarizer {
    /// Store a `(objective rows) -> one scalar per row` closure.
    pub fn new(callback: impl FnMut(ArrayView2<'_, f64>) -> Result<Array1<f64>> + 'static) -> Self {
        Self(Rc::new(RefCell::new(callback)))
    }

    /// Run the closure on an objective matrix and return its raw output.
    fn call(&self, values: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        (self.0.borrow_mut())(values)
    }
}

/// Configure how raw objective columns and constraint residuals become one merit value.
///
/// The default is the policy without constraint terms: the merit equals the scalarized objective.
/// The [module docs](crate::merit) state the merit formula.
#[derive(Clone, Debug)]
pub struct EvaluationOptions {
    /// Reduction of two or more objective columns. `None` uses the row sum, which must be finite:
    /// an overflowing sum of finite columns is an `Evaluation` error. One column passes unchanged.
    /// Default: `None`.
    pub scalarizer: Option<Scalarizer>,
    /// Finite nonnegative penalty constant `r`. For `r > 0` the merit adds `r * barrier` and
    /// `(inequality_penalty + equality_penalty) / r`. Zero disables both. Default: `0.0`.
    pub penalty_constant: f64,
    /// Inequality penalty `P_i`, called with the active inequality residuals of one design.
    /// `None` uses [`squared_inequality_penalty`]. It takes precedence over `inequality_barrier`.
    /// Default: `None`.
    pub inequality_penalty: Option<PenaltyFunction>,
    /// Equality penalty `P_e`, called with the equality residuals of one design.
    /// `None` uses [`squared_equality_penalty`]. Default: `None`.
    pub equality_penalty: Option<PenaltyFunction>,
    /// Inequality barrier `B`, used only when `inequality_penalty` is `None`.
    /// [`logarithmic_barrier`] and [`inverse_barrier`] are the provided barriers.
    /// Default: `None` (no barrier).
    pub inequality_barrier: Option<PenaltyFunction>,
    /// Finite inequality Lagrange multipliers: one value for every inequality, or one per inequality.
    /// Default: `[0.0]`.
    pub inequality_lagrange: Array1<f64>,
    /// Finite equality Lagrange multipliers: one value for every equality, or one per equality.
    /// Default: `[0.0]`.
    pub equality_lagrange: Array1<f64>,
    /// Finite nonnegative weights of `max(c, 0)`: one value, or one per inequality.
    /// Default: `[0.0]`.
    pub inequality_merit_weight: Array1<f64>,
    /// Finite nonnegative weights of `|h|`: one value, or one per equality. Default: `[0.0]`.
    pub equality_merit_weight: Array1<f64>,
}

impl Default for EvaluationOptions {
    /// Return the defaults stated on each field: the policy without constraint terms.
    fn default() -> Self {
        Self {
            scalarizer: None,
            penalty_constant: 0.0,
            inequality_penalty: None,
            equality_penalty: None,
            inequality_barrier: None,
            inequality_lagrange: Array1::zeros(1),
            equality_lagrange: Array1::zeros(1),
            inequality_merit_weight: Array1::zeros(1),
            equality_merit_weight: Array1::zeros(1),
        }
    }
}

impl EvaluationOptions {
    /// Check the scalar and vector coefficients before any callback.
    ///
    /// Vector widths are checked against the residual counts at the first evaluation, because the
    /// counts are not known before.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a negative or nonfinite `penalty_constant`, an empty or nonfinite
    /// multiplier or weight vector, or a negative merit weight.
    pub fn validate(&self) -> Result<()> {
        if !self.penalty_constant.is_finite() || self.penalty_constant < 0.0 {
            return Err(DesignOptError::InvalidInput(
                "penalty_constant must be finite and nonnegative".into(),
            ));
        }
        for (name, values) in [
            ("inequality_lagrange", &self.inequality_lagrange),
            ("equality_lagrange", &self.equality_lagrange),
            ("inequality_merit_weight", &self.inequality_merit_weight),
            ("equality_merit_weight", &self.equality_merit_weight),
        ] {
            if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must contain one or more finite values"
                )));
            }
        }
        // A merit weight penalizes violation; a negative weight would reward it.
        if self
            .inequality_merit_weight
            .iter()
            .chain(&self.equality_merit_weight)
            .any(|&weight| weight < 0.0)
        {
            return Err(DesignOptError::InvalidInput(
                "merit weights must be finite and nonnegative".into(),
            ));
        }
        Ok(())
    }

    /// Return whether the policy adds any constraint term to the merit.
    ///
    /// True for a positive `penalty_constant` or a nonzero multiplier or merit weight. Without such
    /// a term, the merit equals the scalarized objective, so the mapped workflows need no second
    /// constraint source for the merit.
    pub(crate) fn has_constraint_terms(&self) -> bool {
        self.penalty_constant > 0.0
            || self
                .inequality_lagrange
                .iter()
                .chain(&self.equality_lagrange)
                .chain(&self.inequality_merit_weight)
                .chain(&self.equality_merit_weight)
                .any(|&value| value != 0.0)
    }
}

/// Return the squared positive part `max(c, 0)^2` of each inequality residual.
///
/// Input: inequality residuals, feasible when `c <= 0`. Output: one nonnegative value per residual.
/// A residual above about `1.3e154` overflows to `+inf`, a saturated penalty that ranks the
/// design after every finite merit. This function returns no error.
pub fn squared_inequality_penalty(residuals: &Array1<f64>) -> Result<Array1<f64>> {
    Ok(residuals.mapv(|c| c.max(0.0).powi(2)))
}

/// Return the square `h^2` of each equality residual.
///
/// Input: equality residuals of either sign. Output: one nonnegative value per residual, with the
/// same `+inf` saturation as [`squared_inequality_penalty`]. This function returns no error.
pub fn squared_equality_penalty(residuals: &Array1<f64>) -> Result<Array1<f64>> {
    Ok(residuals.mapv(|h| h * h))
}

/// Return the logarithmic barrier `-log(-c)` of each strictly negative inequality residual.
///
/// Input: inequality residuals. Output: `-log(-c)` for `c < 0` and `+inf` for `c >= 0`, so the
/// barrier excludes the boundary and infeasible designs. A residual with `-1 < c < 0` gives a
/// positive value, `c < -1` a negative value. This function returns no error.
pub fn logarithmic_barrier(residuals: &Array1<f64>) -> Result<Array1<f64>> {
    Ok(residuals.mapv(|c| if c < 0.0 { -(-c).ln() } else { f64::INFINITY }))
}

/// Return the inverse barrier `-1 / c` of each strictly negative inequality residual.
///
/// Input: inequality residuals. Output: `-1 / c > 0` for `c < 0` and `+inf` for `c >= 0`.
/// The inverse barrier grows faster than the logarithmic barrier near the boundary.
/// This function returns no error.
pub fn inverse_barrier(residuals: &Array1<f64>) -> Result<Array1<f64>> {
    Ok(residuals.mapv(|c| if c < 0.0 { -1.0 / c } else { f64::INFINITY }))
}

/// Explain the merit of one evaluated design term by term.
///
/// The record keeps one penalty or barrier term per residual (the *per-constraint
/// decomposition*) and the three totals, which are the sums of the term arrays. Every term is the
/// raw policy value before the scaling by `penalty_constant`: the penalties enter the merit
/// divided by it, the barrier multiplied by it, and both only through the totals. A term is
/// finite or `+inf` (a saturated penalty, or a barrier at or beyond its boundary).
///
/// A term is zero when its policy did not run for that residual: every term for `values` at
/// `penalty_constant == 0`, every inequality penalty term when the barrier replaces the inequality
/// penalty, every barrier term otherwise, an inactive `-inf` inequality, and every term of a
/// rejected design. So the terms show which constraint drives a penalty or barrier total.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ObjectiveEvaluation {
    /// Evaluated design.
    pub point: Array1<f64>,
    /// Raw objective columns of the design, one entry per column.
    pub base_objectives: Array1<f64>,
    /// Scalarized objective `u`: the only column, the row sum, or the scalarizer value.
    /// `+inf` for a rejected objective value.
    pub unconstrained_objective: f64,
    /// Merit: `u` plus every configured constraint term. Finite or `+inf`.
    pub objective: f64,
    /// Residuals observed with the objective, or `None` without a constraint source.
    pub constraints: Option<ConstraintResiduals>,
    /// Sum of `inequality_penalty_terms`: the inequality penalty values `P_i(c)`, before the
    /// division by `penalty_constant`.
    pub inequality_penalty: f64,
    /// Sum of `equality_penalty_terms`: the equality penalty values `P_e(h)`, before the division
    /// by `penalty_constant`.
    pub equality_penalty: f64,
    /// Sum of `barrier_terms`: the barrier values `B(c)`, before the multiplication by
    /// `penalty_constant`.
    pub barrier: f64,
    /// Inequality penalty value of each inequality residual, one entry per residual (empty
    /// without inequalities). All zero when the barrier replaces the inequality penalty.
    pub inequality_penalty_terms: Array1<f64>,
    /// Equality penalty value of each equality residual, one entry per residual (empty without
    /// equalities).
    pub equality_penalty_terms: Array1<f64>,
    /// Barrier value of each inequality residual, one entry per residual (empty without
    /// inequalities). All zero unless the barrier replaces the inequality penalty.
    pub barrier_terms: Array1<f64>,
}

/// Explain the merits of one evaluated batch, with one sample row per design.
///
/// Row `i` of every array describes design `i` of the batch, so the record suits batch analysis
/// and plots; [`Self::record`] returns the per-design record of one row. The fields have the names
/// and meanings of the [`ObjectiveEvaluation`] fields. [`ObjectiveEvaluator::evaluate_batch`]
/// returns it.
#[derive(Clone, Debug)]
pub struct ObjectiveEvaluationBatch {
    /// Design rows, shape `(n, d)`.
    pub points: Array2<f64>,
    /// Raw objective columns, shape `(n, k)`.
    pub base_objectives: Array2<f64>,
    /// Scalarized objective of each row before constraint terms, length `n`.
    pub unconstrained_objective: Array1<f64>,
    /// Merit of each row, finite or `+inf`, length `n`.
    pub objective: Array1<f64>,
    /// Residuals of each row, one record per row. Without a constraint source every record holds
    /// two empty vectors, as [`ObjectiveEvaluator::values_and_constraints`] returns them.
    pub constraints: Vec<ConstraintResiduals>,
    /// Row sums of `inequality_penalty_terms`, length `n`.
    pub inequality_penalty: Array1<f64>,
    /// Row sums of `equality_penalty_terms`, length `n`.
    pub equality_penalty: Array1<f64>,
    /// Row sums of `barrier_terms`, length `n`.
    pub barrier: Array1<f64>,
    /// Inequality penalty values before the division by `penalty_constant`, shape `(n, m_i)`.
    pub inequality_penalty_terms: Array2<f64>,
    /// Equality penalty values before the division by `penalty_constant`, shape `(n, m_e)`.
    pub equality_penalty_terms: Array2<f64>,
    /// Barrier values before the multiplication by `penalty_constant`, shape `(n, m_i)`.
    pub barrier_terms: Array2<f64>,
    /// True when the evaluator has a constraint source. An empty record in `constraints` cannot
    /// tell a source without residuals (for example `NonlinearConstraints::bound_only`) from an
    /// absent source, so [`Self::record`] reads this flag.
    constraint_source: bool,
}

impl ObjectiveEvaluationBatch {
    /// Return the per-design record of one row.
    ///
    /// Input: a zero-based row index below the row count. Output: a new record equal, field by
    /// field, to the record that [`ObjectiveEvaluator::evaluate`] returns for the same design in
    /// the same batch. An evaluator without a constraint source gives `constraints: None`; an
    /// evaluator with a source gives `Some`, also when both residual groups are empty.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an index at or above the row count.
    pub fn record(&self, index: usize) -> Result<ObjectiveEvaluation> {
        if index >= self.points.nrows() {
            return Err(DesignOptError::InvalidInput(
                "objective evaluation index is out of range".into(),
            ));
        }
        let residuals = &self.constraints[index];
        Ok(ObjectiveEvaluation {
            point: self.points.row(index).to_owned(),
            base_objectives: self.base_objectives.row(index).to_owned(),
            unconstrained_objective: self.unconstrained_objective[index],
            objective: self.objective[index],
            constraints: self.constraint_source.then(|| residuals.clone()),
            inequality_penalty: self.inequality_penalty[index],
            equality_penalty: self.equality_penalty[index],
            barrier: self.barrier[index],
            inequality_penalty_terms: self.inequality_penalty_terms.row(index).to_owned(),
            equality_penalty_terms: self.equality_penalty_terms.row(index).to_owned(),
            barrier_terms: self.barrier_terms.row(index).to_owned(),
        })
    }
}

/// Compute the merit of one observed design without any objective or constraint callback.
///
/// Inputs: the design `point` (copied into the record), its raw objective columns (finite, or
/// `+inf` for a rejected observation), its residuals (`None` without a constraint source), the
/// validated policy, and `records`. `records == true` runs the penalty and barrier policies also
/// at `penalty_constant == 0`, so the record holds the full decomposition. The scalarizer runs for
/// two or more finite columns. Output: the record; its `objective` field is the merit.
///
/// Errors: `Evaluation` for an objective without columns, a NaN or `-inf` objective value, a
/// scalarizer value or default row sum that is not one finite number, a multiplier or weight
/// vector whose width fits neither one value nor one per residual of a nonempty group, a policy
/// value that is NaN or `-inf` or has another length, and a merit that is NaN or `-inf`.
///
/// A rejected observation (a `+inf` objective, a `+inf` inequality, or an infinite equality) gets
/// merit `+inf` and zero terms, and runs no policy. An inactive `-inf` inequality is left out of
/// every term, so `0 * -inf` never forms NaN. The term arrays have one entry per residual of the
/// record: the policy value at each active entry, and `0.0` at an inactive `-inf` inequality, at
/// every entry of a rejected row, and wherever no policy ran. The totals are the sums of these
/// arrays. This is the one merit formula of the crate: the evaluator and the workflows call it
/// for each row.
pub(crate) fn merit_record(
    point: ArrayView1<'_, f64>,
    base_objectives: ArrayView1<'_, f64>,
    residuals: Option<&ConstraintResiduals>,
    options: &EvaluationOptions,
    records: bool,
) -> Result<ObjectiveEvaluation> {
    if base_objectives.is_empty() {
        return Err(DesignOptError::Evaluation(
            "objective must contain at least one column".into(),
        ));
    }
    if base_objectives
        .iter()
        .any(|value| value.is_nan() || *value == f64::NEG_INFINITY)
    {
        return Err(DesignOptError::Evaluation(
            "objective returned non-finite values".into(),
        ));
    }
    let objective_rejected = base_objectives.iter().any(|value| *value == f64::INFINITY);
    let unconstrained = if objective_rejected {
        f64::INFINITY
    } else {
        scalarized(base_objectives, options)?
    };
    let empty = Array1::zeros(0);
    let (inequality, equality) =
        residuals.map_or((&empty, &empty), |r| (&r.inequality, &r.equality));
    let mut record = ObjectiveEvaluation {
        point: point.to_owned(),
        base_objectives: base_objectives.to_owned(),
        unconstrained_objective: unconstrained,
        objective: f64::INFINITY,
        constraints: residuals.cloned(),
        inequality_penalty: 0.0,
        equality_penalty: 0.0,
        barrier: 0.0,
        inequality_penalty_terms: Array1::zeros(inequality.len()),
        equality_penalty_terms: Array1::zeros(equality.len()),
        barrier_terms: Array1::zeros(inequality.len()),
    };
    let residuals_rejected = residuals.is_some_and(|r| {
        r.inequality.iter().any(|&c| c == f64::INFINITY)
            || r.equality.iter().any(|h| !h.is_finite())
    });
    if objective_rejected || residuals_rejected {
        return Ok(record);
    }
    // An inactive -inf inequality is removed before any term, as the native solvers remove it.
    let active: Vec<usize> = (0..inequality.len())
        .filter(|&i| inequality[i] != f64::NEG_INFINITY)
        .collect();
    let lambda_i = coefficients(
        &options.inequality_lagrange,
        inequality.len(),
        "inequality_lagrange",
    )?;
    let weight_i = coefficients(
        &options.inequality_merit_weight,
        inequality.len(),
        "inequality_merit_weight",
    )?;
    let lambda_e = coefficients(
        &options.equality_lagrange,
        equality.len(),
        "equality_lagrange",
    )?;
    let weight_e = coefficients(
        &options.equality_merit_weight,
        equality.len(),
        "equality_merit_weight",
    )?;

    if options.penalty_constant > 0.0 || records {
        let active_inequality = Array1::from_iter(active.iter().map(|&i| inequality[i]));
        if !active_inequality.is_empty() {
            if options.inequality_penalty.is_none()
                && let Some(barrier) = &options.inequality_barrier
            {
                let values = checked_policy(
                    barrier.call(&active_inequality)?,
                    active_inequality.len(),
                    "inequality_barrier",
                )?;
                record.barrier = scatter_terms(&mut record.barrier_terms, &active, &values);
            } else {
                let values = match &options.inequality_penalty {
                    Some(penalty) => penalty.call(&active_inequality)?,
                    None => squared_inequality_penalty(&active_inequality)?,
                };
                let values = checked_policy(values, active_inequality.len(), "inequality_penalty")?;
                record.inequality_penalty =
                    scatter_terms(&mut record.inequality_penalty_terms, &active, &values);
            }
        }
        if !equality.is_empty() {
            let values = match &options.equality_penalty {
                Some(penalty) => penalty.call(equality)?,
                None => squared_equality_penalty(equality)?,
            };
            record.equality_penalty_terms =
                checked_policy(values, equality.len(), "equality_penalty")?;
            record.equality_penalty = record.equality_penalty_terms.sum();
        }
    }

    // The group sums are added in the term order of the module formula.
    let mut merit = unconstrained;
    if !inequality.is_empty() {
        merit += active
            .iter()
            .map(|&i| lambda_i(i) * inequality[i])
            .sum::<f64>();
        merit += active
            .iter()
            .map(|&i| weight_i(i) * inequality[i].max(0.0))
            .sum::<f64>();
    }
    if !equality.is_empty() {
        merit += (0..equality.len())
            .map(|i| lambda_e(i) * equality[i])
            .sum::<f64>();
        merit += (0..equality.len())
            .map(|i| weight_e(i) * equality[i].abs())
            .sum::<f64>();
    }
    if options.penalty_constant > 0.0 {
        merit += options.penalty_constant * record.barrier;
        merit += (record.inequality_penalty + record.equality_penalty) / options.penalty_constant;
    }
    if merit.is_nan() || merit == f64::NEG_INFINITY {
        return Err(DesignOptError::Evaluation(
            "merit must contain finite values or positive infinity".into(),
        ));
    }
    record.objective = merit;
    Ok(record)
}

/// Reduce the finite objective columns of one design to its scalar `u`.
///
/// One column passes unchanged. Two or more columns use the scalarizer of `options`, or the
/// row sum. Error: `Evaluation` when the scalarizer, or the default row sum, does not give one
/// finite value. Finite columns can still overflow to an infinite sum (for example two values
/// of `1e308`); that sum is an invalid scalarization, not a rejected design.
fn scalarized(base_objectives: ArrayView1<'_, f64>, options: &EvaluationOptions) -> Result<f64> {
    if base_objectives.len() == 1 {
        return Ok(base_objectives[0]);
    }
    let value = match &options.scalarizer {
        None => base_objectives.iter().sum(),
        Some(scalarizer) => {
            let values = scalarizer.call(base_objectives.insert_axis(Axis(0)))?;
            match values.as_slice() {
                Some([value]) => *value,
                _ => f64::NAN,
            }
        }
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DesignOptError::Evaluation(
            "scalarizer must return one finite scalar per design row".into(),
        ))
    }
}

/// Return the coefficient of residual `i`: a length-one vector broadcasts to every residual.
///
/// Inputs: the coefficient vector, the residual count of its group, and the option name for the
/// error. An empty group needs no check, because it has no terms.
/// Error: `Evaluation` when a nonempty group has another width than one or the residual count.
fn coefficients<'a>(
    values: &'a Array1<f64>,
    residuals: usize,
    name: &str,
) -> Result<impl Fn(usize) -> f64 + 'a> {
    if residuals > 0 && values.len() != 1 && values.len() != residuals {
        return Err(DesignOptError::Evaluation(format!(
            "{name} must have one value or one per constraint"
        )));
    }
    Ok(move |index: usize| {
        if values.len() == 1 {
            values[0]
        } else {
            values[index]
        }
    })
}

/// Check one policy output and return it unchanged.
///
/// Inputs: the policy values, the residual count, and the option name. Every value must be finite
/// or `+inf` (a saturated penalty or a barrier at or beyond its boundary). No sign check applies.
/// Error: `Evaluation` for another length, NaN, or `-inf`.
fn checked_policy(values: Array1<f64>, residuals: usize, name: &str) -> Result<Array1<f64>> {
    if values.len() != residuals
        || values
            .iter()
            .any(|value| value.is_nan() || *value == f64::NEG_INFINITY)
    {
        return Err(DesignOptError::Evaluation(format!(
            "{name} must return valid values with the residual shape"
        )));
    }
    Ok(values)
}

/// Write the policy values of the active inequalities into their term entries and return the sum.
///
/// Inputs: the zero-filled term array of every inequality, the indices of the active entries, and
/// one checked policy value per active entry. Output: the sum of the term array, which is the
/// total that enters the merit. An inactive entry keeps its zero.
fn scatter_terms(terms: &mut Array1<f64>, active: &[usize], values: &Array1<f64>) -> f64 {
    for (&index, &value) in active.iter().zip(values) {
        terms[index] = value;
    }
    terms.sum()
}

/// Merits of one batch, its residuals (`None` without a constraint source), and its records.
type BatchMerits = (
    Array1<f64>,
    Option<Vec<ConstraintResiduals>>,
    Vec<ObjectiveEvaluation>,
);

/// Select the objective callback form of an evaluator.
enum ObjectiveSource<'a> {
    /// One scalar per design.
    Scalar(&'a mut dyn Objective),
    /// One or more columns per design.
    Vector(&'a mut dyn MultiObjective),
}

/// Evaluate merit values of design batches from an objective, optional constraints, and a policy.
///
/// The evaluator counts every callback row and batch that it invokes in [`Self::counts`], including
/// failed calls. It enforces no budget. A solver that minimizes it as an [`Objective`] counts each
/// merit row as one objective row; pass counted callbacks when the physical rows must be limited.
pub struct ObjectiveEvaluator<'a, 'c> {
    /// Objective callback in its scalar or vector form.
    objective: ObjectiveSource<'a>,
    /// Optional residual source; its tolerances and nonfinite policy stay with it.
    constraints: Option<&'a mut NonlinearConstraints<'c>>,
    /// Validated merit policy.
    options: EvaluationOptions,
    /// Invoked objective and constraint rows and batches.
    counts: EvaluationCounts,
    /// Objective column count of the latest successful objective call: always 1 for a scalar
    /// objective, 0 for a vector objective before its first call. A zero-row batch reads it.
    objective_width: usize,
}

impl<'a, 'c> ObjectiveEvaluator<'a, 'c> {
    /// Bind a scalar objective, optional constraints, and a merit policy.
    ///
    /// Inputs: the objective (one value per design), an optional residual source, and the policy.
    /// Output: an evaluator with zero counts. No callback runs.
    ///
    /// # Errors
    ///
    /// `InvalidInput` from [`EvaluationOptions::validate`].
    pub fn new(
        objective: &'a mut dyn Objective,
        constraints: Option<&'a mut NonlinearConstraints<'c>>,
        options: EvaluationOptions,
    ) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            objective: ObjectiveSource::Scalar(objective),
            constraints,
            options,
            counts: EvaluationCounts::default(),
            objective_width: 1,
        })
    }

    /// Bind a vector objective with one or more columns, optional constraints, and a merit policy.
    ///
    /// Inputs, output, and errors follow [`Self::new`]. Two or more columns are scalarized by the
    /// policy.
    pub fn with_vector_objective(
        objective: &'a mut dyn MultiObjective,
        constraints: Option<&'a mut NonlinearConstraints<'c>>,
        options: EvaluationOptions,
    ) -> Result<Self> {
        options.validate()?;
        Ok(Self {
            objective: ObjectiveSource::Vector(objective),
            constraints,
            options,
            counts: EvaluationCounts::default(),
            objective_width: 0,
        })
    }

    /// Evaluate design rows and return their merits and one decomposition record per row.
    ///
    /// Input: finite design rows, one design per row. Output: the merits (finite or `+inf`) and
    /// the records, in row order. The penalty and barrier policies always run here, also at
    /// `penalty_constant == 0`, so the records hold the full decomposition.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` for nonfinite or empty design rows.
    /// - `Evaluation` for an objective without columns, a NaN or `-inf` objective value, a
    ///   scalarizer value or default row sum that is not one finite number, a multiplier or weight
    ///   vector whose width fits neither one value nor one residual count, a policy value that is
    ///   NaN or `-inf` or has another length, or a merit that is NaN or `-inf`.
    /// - Errors of the callbacks pass through.
    pub fn evaluate(
        &mut self,
        points: ArrayView2<'_, f64>,
    ) -> Result<(Array1<f64>, Vec<ObjectiveEvaluation>)> {
        let (values, _, records) = self.run(points, true)?;
        Ok((values, records))
    }

    /// Evaluate design rows and return their merit decomposition as one batch record.
    ///
    /// Input: finite design rows, one design per row. Output: an [`ObjectiveEvaluationBatch`]
    /// with one sample row per design. The callbacks, counts, policy calls, and errors are those
    /// of [`Self::evaluate`]; only the layout differs (sample-row arrays instead of per-design
    /// records).
    ///
    /// A zero-row batch calls no callback, because native callbacks never receive an empty
    /// matrix. Its arrays have zero rows, `d` point columns, and the widths that earlier calls of
    /// this evaluator established: one objective column for a scalar objective, the latest column
    /// count for a vector objective (0 before any call), and the residual counts of the constraint
    /// source when its rows are known (0 before the first residual evaluation or without a source).
    pub fn evaluate_batch(
        &mut self,
        points: ArrayView2<'_, f64>,
    ) -> Result<ObjectiveEvaluationBatch> {
        let (values, _, records) = self.run(points, true)?;
        let rows = points.nrows();
        let (objectives, inequalities, equalities) = match records.first() {
            Some(first) => (
                first.base_objectives.len(),
                first.inequality_penalty_terms.len(),
                first.equality_penalty_terms.len(),
            ),
            None => {
                let (inequalities, equalities) = self
                    .constraints
                    .as_ref()
                    .filter(|source| source.rows_known())
                    .map_or((0, 0), |source| {
                        (
                            source.tolerances.inequality.len(),
                            source.tolerances.equality.len(),
                        )
                    });
                (self.objective_width, inequalities, equalities)
            }
        };
        let mut batch = ObjectiveEvaluationBatch {
            points: points.to_owned(),
            base_objectives: Array2::zeros((rows, objectives)),
            unconstrained_objective: Array1::zeros(rows),
            objective: values,
            constraints: Vec::with_capacity(rows),
            inequality_penalty: Array1::zeros(rows),
            equality_penalty: Array1::zeros(rows),
            barrier: Array1::zeros(rows),
            inequality_penalty_terms: Array2::zeros((rows, inequalities)),
            equality_penalty_terms: Array2::zeros((rows, equalities)),
            barrier_terms: Array2::zeros((rows, inequalities)),
            constraint_source: self.constraints.is_some(),
        };
        for (row, record) in records.into_iter().enumerate() {
            batch
                .base_objectives
                .row_mut(row)
                .assign(&record.base_objectives);
            batch.unconstrained_objective[row] = record.unconstrained_objective;
            batch.inequality_penalty[row] = record.inequality_penalty;
            batch.equality_penalty[row] = record.equality_penalty;
            batch.barrier[row] = record.barrier;
            batch
                .inequality_penalty_terms
                .row_mut(row)
                .assign(&record.inequality_penalty_terms);
            batch
                .equality_penalty_terms
                .row_mut(row)
                .assign(&record.equality_penalty_terms);
            batch
                .barrier_terms
                .row_mut(row)
                .assign(&record.barrier_terms);
            batch
                .constraints
                .push(record.constraints.unwrap_or_else(|| ConstraintResiduals {
                    inequality: Array1::zeros(0),
                    equality: Array1::zeros(0),
                }));
        }
        Ok(batch)
    }

    /// Evaluate design rows and return only their merits.
    ///
    /// Inputs, outputs, and errors follow [`Self::evaluate`]. At `penalty_constant == 0` no penalty
    /// or barrier policy runs; the merit is the same.
    pub fn values(&mut self, points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        Ok(self.run(points, false)?.0)
    }

    /// Evaluate design rows and return their merits with the residuals of the same calls.
    ///
    /// Row `i` of the residuals is the constraint witness of design row `i`: the observation made
    /// together with its objective value. Without a constraint source every record is empty, which
    /// is feasible. Inputs, merits, and errors follow [`Self::values`].
    pub fn values_and_constraints(
        &mut self,
        points: ArrayView2<'_, f64>,
    ) -> Result<(Array1<f64>, Vec<ConstraintResiduals>)> {
        let (values, residuals, _) = self.run(points, false)?;
        let residuals = residuals.unwrap_or_else(|| {
            (0..values.len())
                .map(|_| ConstraintResiduals {
                    inequality: Array1::zeros(0),
                    equality: Array1::zeros(0),
                })
                .collect()
        });
        Ok((values, residuals))
    }

    /// Evaluate one finite design and return its merit, finite or `+inf`.
    ///
    /// Errors follow [`Self::values`].
    pub fn scalar(&mut self, point: ArrayView1<'_, f64>) -> Result<f64> {
        Ok(self.values(point.insert_axis(Axis(0)))?[0])
    }

    /// Return the objective and constraint rows and batches that this evaluator invoked.
    ///
    /// Failed calls count. Derivative and subproblem counters stay zero.
    pub fn counts(&self) -> EvaluationCounts {
        self.counts
    }

    /// Evaluate the callbacks once for a batch and compute every row merit.
    ///
    /// Inputs: design rows and the record flag. Output: merits, the residuals of the batch (`None`
    /// without a constraint source), and the records (empty when `records` is false). A zero-row
    /// batch calls no callback. The objective runs first, then the constraints.
    fn run(&mut self, points: ArrayView2<'_, f64>, records: bool) -> Result<BatchMerits> {
        if points.ncols() == 0 || points.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "evaluator input must be nonempty finite design rows".into(),
            ));
        }
        let rows = points.nrows();
        if rows == 0 {
            return Ok((Array1::zeros(0), None, Vec::new()));
        }
        let base = self.objective_rows(points)?;
        let allow_positive_infinity = self
            .constraints
            .as_ref()
            .is_some_and(|c| c.nonfinite_policy == NonfiniteModelPolicy::Reject)
            || matches!(&self.objective, ObjectiveSource::Scalar(f) if f.allows_positive_infinity());
        if base.iter().any(|value| {
            !value.is_finite() && !(allow_positive_infinity && *value == f64::INFINITY)
        }) {
            return Err(DesignOptError::Evaluation(
                "objective returned non-finite values".into(),
            ));
        }
        let residuals = match self.constraints.as_deref_mut() {
            None => None,
            Some(constraints) => {
                let records = if constraints.accepts_row_batches() {
                    self.counts.constraints += rows;
                    self.counts.constraint_batches += 1;
                    constraints.evaluate_rows(points)?
                } else {
                    let mut records = Vec::with_capacity(rows);
                    for point in points.rows() {
                        self.counts.constraints += 1;
                        self.counts.constraint_batches += 1;
                        records.push(constraints.evaluate(point)?);
                    }
                    records
                };
                Some(records)
            }
        };
        let mut values = Array1::zeros(rows);
        let mut evaluations = Vec::with_capacity(if records { rows } else { 0 });
        for row in 0..rows {
            let record = merit_record(
                points.row(row),
                base.row(row),
                residuals.as_ref().map(|r| &r[row]),
                &self.options,
                records,
            )?;
            values[row] = record.objective;
            if records {
                evaluations.push(record);
            }
        }
        Ok((values, residuals, evaluations))
    }

    /// Call the objective for every row and return one row of columns per design.
    ///
    /// A source that accepts row batches gets one call; otherwise each row is one call. Rows and
    /// batches are counted before each call, so a failed call still counts.
    /// Error: `Evaluation` for a wrong row count, a vector without columns, or unequal widths.
    fn objective_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
        let rows = points.nrows();
        match &mut self.objective {
            ObjectiveSource::Scalar(objective) => {
                let values = if objective.accepts_row_batches() {
                    self.counts.objective += rows;
                    self.counts.objective_batches += 1;
                    objective.evaluate_rows(points)?
                } else {
                    let mut values = Array1::zeros(rows);
                    for (value, point) in values.iter_mut().zip(points.rows()) {
                        self.counts.objective += 1;
                        self.counts.objective_batches += 1;
                        *value = objective.evaluate(point)?;
                    }
                    values
                };
                if values.len() != rows {
                    return Err(DesignOptError::Evaluation(
                        "row-batch objective must return one value per design row".into(),
                    ));
                }
                Ok(values.insert_axis(Axis(1)))
            }
            ObjectiveSource::Vector(objective) => {
                let values = if objective.accepts_row_batches() {
                    self.counts.objective += rows;
                    self.counts.objective_batches += 1;
                    objective.evaluate_rows(points)?
                } else {
                    let mut collected: Vec<Array1<f64>> = Vec::with_capacity(rows);
                    for point in points.rows() {
                        self.counts.objective += 1;
                        self.counts.objective_batches += 1;
                        collected.push(objective.evaluate(point)?);
                    }
                    let width = collected.first().map_or(0, Array1::len);
                    if collected.iter().any(|row| row.len() != width) {
                        return Err(DesignOptError::Evaluation(
                            "vector objective must return a constant vector length".into(),
                        ));
                    }
                    let mut values = Array2::zeros((rows, width));
                    for (mut target, row) in values.rows_mut().into_iter().zip(&collected) {
                        target.assign(row);
                    }
                    values
                };
                if values.nrows() != rows {
                    return Err(DesignOptError::Evaluation(
                        "vector objective must return one row per design row".into(),
                    ));
                }
                if values.ncols() == 0 {
                    return Err(DesignOptError::Evaluation(
                        "objective must contain at least one column".into(),
                    ));
                }
                self.objective_width = values.ncols();
                Ok(values)
            }
        }
    }
}

impl Objective for ObjectiveEvaluator<'_, '_> {
    /// A positive infinite merit marks an exclusion after the inner callbacks passed validation.
    fn allows_positive_infinity(&self) -> bool {
        true
    }

    /// Return the merit of one design, as [`ObjectiveEvaluator::scalar`] does.
    fn evaluate(&mut self, point: ArrayView1<'_, f64>) -> Result<f64> {
        self.scalar(point)
    }

    /// Accept row batches when the objective and the constraint callback both accept them.
    fn accepts_row_batches(&self) -> bool {
        let objective = match &self.objective {
            ObjectiveSource::Scalar(objective) => objective.accepts_row_batches(),
            ObjectiveSource::Vector(objective) => objective.accepts_row_batches(),
        };
        objective
            && self
                .constraints
                .as_ref()
                .is_none_or(|constraints| constraints.accepts_row_batches())
    }

    /// Return the merits of a batch, as [`ObjectiveEvaluator::values`] does.
    fn evaluate_rows(&mut self, points: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        self.values(points)
    }
}
