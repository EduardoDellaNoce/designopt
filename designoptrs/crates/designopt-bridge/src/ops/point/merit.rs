//! Native merit-evaluation policies of the scalar solvers: scalarizer, penalties, barrier, and weights.
//!
//! The record `evaluation` has the field names of `designopt_point::merit::EvaluationOptions`. Host
//! callbacks replace the native closures. Numerical rules and validation stay in `designopt-point`.

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, Value};
use designopt_point::constrained::PenaltyFunction;
use designopt_point::merit::{EvaluationOptions, Scalarizer};
use ndarray::{Array1, Array2};
use std::rc::Rc;

/// Own a host transform over one residual row. Native code validates its elementwise domain.
///
/// The host receives the residuals as a one-row matrix and returns a matrix of the same shape.
pub(super) fn transform(value: &Value, callbacks: &Rc<Callbacks>) -> BridgeResult<PenaltyFunction> {
    let callback = value.as_callback()?.clone();
    let callbacks = Rc::clone(callbacks);
    Ok(PenaltyFunction::new(move |residuals| {
        let row = Array2::from_shape_vec((1, residuals.len()), residuals.to_vec())
            .map_err(|error| designopt_core::DesignOptError::InvalidInput(error.to_string()))?;
        let result = callbacks.call::<Array2<f64>>(&callback, vec![row.value()], None)?;
        if result.dim() != row.dim() {
            return Err(designopt_core::DesignOptError::Evaluation(
                "Constraint transform must retain the residual row shape".into(),
            ));
        }
        Ok(result.row(0).to_owned())
    }))
}

/// Own a host scalarizer: objective rows (one row per design) -> one finite scalar per row.
fn scalarizer(value: &Value, callbacks: &Rc<Callbacks>) -> BridgeResult<Scalarizer> {
    let callback = value.as_callback()?.clone();
    let callbacks = Rc::clone(callbacks);
    Ok(Scalarizer::new(move |rows| {
        callbacks.call::<Array1<f64>>(&callback, vec![rows.value()], None)
    }))
}

/// Read one scalar or vector coefficient of the policy. A scalar applies to every residual.
fn coefficient(value: &Value) -> BridgeResult<Array1<f64>> {
    match value {
        Value::RealArray { .. } => Array1::read(value),
        _ => Ok(Array1::from_elem(1, value.as_real()?)),
    }
}

/// Read the merit-evaluation policy record of one scalar solve.
///
/// Inputs: None (the native default: row sum, no penalty constant, default penalties, no barrier, zero
/// multipliers and weights) or the record `{scalarizer, penalty_constant, inequality_penalty,
/// equality_penalty, inequality_barrier, inequality_lagrange, equality_lagrange, inequality_merit_weight,
/// equality_merit_weight}`. `scalarizer`, the two penalties, and the barrier are host callbacks or None;
/// the coefficients are finite reals or vectors. Output: the validated native policy. Errors: an unknown
/// key, a wrong kind, and the native `EvaluationOptions::validate` errors.
pub(super) fn evaluation_options(
    value: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<EvaluationOptions> {
    let mut options = EvaluationOptions::default();
    let Some(value) = value.filter(|value| !matches!(value, Value::None)) else {
        return Ok(options);
    };
    let present = |value: &Value| !matches!(value, Value::None);
    for (name, value) in Args::options(
        value,
        "evaluation",
        &[
            "scalarizer",
            "penalty_constant",
            "inequality_penalty",
            "equality_penalty",
            "inequality_barrier",
            "inequality_lagrange",
            "equality_lagrange",
            "inequality_merit_weight",
            "equality_merit_weight",
        ],
    )? {
        match name.as_str() {
            "scalarizer" => {
                options.scalarizer = present(value)
                    .then(|| scalarizer(value, callbacks))
                    .transpose()?
            }
            "penalty_constant" => options.penalty_constant = f64::read(value)?,
            "inequality_penalty" => {
                options.inequality_penalty = present(value)
                    .then(|| transform(value, callbacks))
                    .transpose()?
            }
            "equality_penalty" => {
                options.equality_penalty = present(value)
                    .then(|| transform(value, callbacks))
                    .transpose()?
            }
            "inequality_barrier" => {
                options.inequality_barrier = present(value)
                    .then(|| transform(value, callbacks))
                    .transpose()?
            }
            "inequality_lagrange" => options.inequality_lagrange = coefficient(value)?,
            "equality_lagrange" => options.equality_lagrange = coefficient(value)?,
            "inequality_merit_weight" => options.inequality_merit_weight = coefficient(value)?,
            "equality_merit_weight" => options.equality_merit_weight = coefficient(value)?,
            _ => unreachable!("validated evaluation key"),
        }
    }
    options.validate()?;
    Ok(options)
}

/// Split the key `evaluation` off a solver options record.
///
/// Input: the optional `options` argument. Output: the record without `evaluation`, for the native option
/// reader, and the `evaluation` value. The native solver options keep the policy outside their struct, so
/// this key is read separately. A record without the key returns a copy and None.
pub(super) fn split_evaluation(
    options: Option<&Value>,
) -> BridgeResult<(Option<Value>, Option<Value>)> {
    let Some(value) = options.filter(|value| !matches!(value, Value::None)) else {
        return Ok((None, None));
    };
    let entries = value.as_record()?;
    let evaluation = entries
        .iter()
        .find(|(name, _)| name == "evaluation")
        .map(|(_, value)| value.clone());
    let rest = entries
        .iter()
        .filter(|(name, _)| name != "evaluation")
        .cloned()
        .collect();
    Ok((Some(Value::Record(rest)), evaluation))
}

/// Reject an `evaluation` policy or constraint tolerances without a `constraints` callback.
///
/// A policy and tolerances act on constraint residuals only, so without the callback they would change
/// nothing; an unused input is an error.
pub(super) fn require_constraints(args: &Args, evaluation: Option<&Value>) -> BridgeResult<()> {
    if args.optional("constraints").is_none() {
        if evaluation.is_some_and(|value| !matches!(value, Value::None)) {
            return Err(BridgeError::invalid(
                "evaluation requires a constraints callback",
            ));
        }
        super::constrained::reject_unused_tolerances(args)?;
    }
    Ok(())
}
