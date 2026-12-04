//! Counted native solver requests and prepared product-family assignments.

use super::family::{assignment, linear_rows};
use super::shared::*;
use crate::ops::evidence::to_value;
use crate::*;
use designopt_sso::family::*;
use ndarray::ArrayView1;
use rand::RngCore;
use std::collections::BTreeMap;

/// Parse an optional custom proposal and explicitly reported solver evidence.
fn optimizer_report(value: &Value) -> BridgeResult<ContinuousOptimizerOutput> {
    let mut output = ContinuousOptimizerOutput::default();
    if matches!(value, Value::None) {
        return Ok(output);
    }
    for (key, value) in value.as_record()? {
        match key.as_str() {
            "proposal" => output.proposal = read(value)?,
            "reported_iterations" => output.reported_iterations = read(value)?,
            "detail" => output.detail = read(value)?,
            name => {
                return Err(BridgeError::invalid(format!(
                    "unknown family optimizer report field: {name}"
                )));
            }
        }
    }
    Ok(output)
}
/// Host proposal adapter with synchronous native evaluation probes and owner-thread callbacks.
///
/// The host requests the scope service `evaluate` with a raw sample-major real matrix. Native work
/// admission and the final qualification of the proposal stay authoritative.
pub(super) struct HostOptimizer {
    callback: CallbackRef,
    options: Option<Value>,
    latch: FailureLatch,
}
impl HostOptimizer {
    /// Retain an explicit callback and optional callback options record for the current operation.
    pub(super) fn new(
        callback: &Value,
        options: Option<&Value>,
        context: &CallContext,
    ) -> BridgeResult<Self> {
        if let Some(options) = options {
            options.as_record()?;
        }
        Ok(Self {
            callback: callback.as_callback()?.clone(),
            options: options.cloned(),
            latch: context.failure_latch.clone(),
        })
    }
}
impl FamilyContinuousOptimizer for HostOptimizer {
    /// Evaluate host probe rows through native budgets. Native code independently validates any final proposal.
    fn optimize(
        &mut self,
        request: ContinuousOptimizerRequest<'_>,
        rng: &mut dyn RngCore,
        evaluate: &mut dyn FnMut(
            ArrayView1<'_, f64>,
        ) -> designopt_core::Result<Option<FamilyTrial>>,
    ) -> designopt_core::Result<ContinuousOptimizerOutput> {
        let result = (|| {
            let inputs = Value::Record(vec![
                ("bounds".into(), box_value(request.bounds)),
                (
                    "initial_designs".into(),
                    Value::List(
                        request
                            .initial_designs
                            .iter()
                            .map(to_value)
                            .collect::<BridgeResult<_>>()?,
                    ),
                ),
                ("options".into(), to_value(request.options)?),
                (
                    "feasibility_tolerance".into(),
                    Value::Real(request.feasibility_tolerance),
                ),
            ]);
            let mut values = vec![inputs, Value::UInt(rng.next_u64())];
            if let Some(options) = &self.options {
                values.push(options.clone());
            }
            let mut exhausted = false;
            let mut services = Services(|name: &str, args: &Value| {
                if name != "evaluate" {
                    return Err(BridgeError::invalid(
                        "family optimizer supports only evaluate requests",
                    ));
                }
                let queries = matrix(args)?;
                if queries.nrows() == 0 {
                    return Err(BridgeError::invalid(
                        "family optimizer queries require at least one design row",
                    ));
                }
                if exhausted {
                    return Ok(Value::None);
                }
                let mut feedback = Vec::with_capacity(queries.nrows());
                for row in queries.rows() {
                    match evaluate(row)? {
                        Some(trial) => feedback.push(to_value(&trial)?),
                        None => {
                            exhausted = true;
                            return Ok(Value::None);
                        }
                    }
                }
                Ok(Value::List(feedback))
            });
            let value = self.callback.call(
                Value::List(values),
                &mut CallScope::new(self.latch.clone(), Some(&mut services)),
            )?;
            if exhausted {
                return Ok(ContinuousOptimizerOutput::default());
            }
            optimizer_report(&value)
        })();
        result.map_err(|error| {
            self.latch.capture(HostFailure::new(error.message.clone()));
            native_callback(error)
        })
    }
}
/// Host outer assignment search of the `custom` family search (the step protocol).
///
/// Behavior: the family call invokes the host callback once as `metaheuristic(lower_bounds,
/// upper_bounds[, metaheuristic_options])`. For `n` products both bounds are index arrays with `n - 1`
/// entries: zeros and `[1, ..., n - 1]`. During that call the host asks for the cost of one label
/// vector at a time with the scope service `sso_regions.assignment_cost`. Its argument is a list or an
/// index array of labels: `n - 1` reduced labels inside the bounds, or `n` full labels. The reply is
/// the verified finite cost of the decoded assignment, or `+inf` when it has no verified design or the
/// call already stopped (budget or cancellation). Invalid labels and model failures make the request
/// fail; the family call then returns that first error, also when the host ignores it. The callback
/// returns the record `{assignment_values, output}`: the selected labels (same forms) and optional
/// text (or None).
///
/// Theory: the native objective is a borrowed closure that lives only during `search`, so it cannot
/// become a stored host callable. A scope service gives the host the same objective as a counted
/// probe that expires with the callback. The native code still decodes, canonicalizes, budgets, and
/// memoizes every request, so the host cannot change an assignment cost.
pub(super) struct HostMetaheuristic {
    callback: CallbackRef,
    options: Option<Value>,
    latch: FailureLatch,
}
impl HostMetaheuristic {
    /// Retain the host search callback, its optional options record, and the operation latch.
    pub(super) fn new(
        callback: &Value,
        options: Option<&Value>,
        context: &CallContext,
    ) -> BridgeResult<Self> {
        if let Some(options) = options {
            options.as_record()?;
        }
        Ok(Self {
            callback: callback.as_callback()?.clone(),
            options: options.cloned(),
            latch: context.failure_latch.clone(),
        })
    }
}
/// Read the `{assignment_values, output}` reply of a host outer search.
fn metaheuristic_report(value: &Value) -> BridgeResult<AssignmentMetaheuristicResult> {
    let mut output = AssignmentMetaheuristicResult::default();
    let mut labels = false;
    for (key, value) in value.as_record()? {
        match key.as_str() {
            "assignment_values" => {
                output.assignment_values = read(value)?;
                labels = true;
            }
            "output" => output.output = read(value)?,
            name => {
                return Err(BridgeError::invalid(format!(
                    "unknown metaheuristic result field: {name}"
                )));
            }
        }
    }
    if !labels {
        return Err(BridgeError::invalid(
            "metaheuristic result requires assignment_values",
        ));
    }
    Ok(output)
}
/// Copy zero-based label bounds into a one-dimensional index array.
fn label_bounds(values: &[usize]) -> Value {
    Value::IndexArray {
        shape: vec![values.len()],
        data: values.iter().map(|value| *value as u64).collect(),
    }
}
impl AssignmentMetaheuristic for HostMetaheuristic {
    /// Call the host once and answer its `sso_regions.assignment_cost` requests with the native objective.
    fn search(
        &mut self,
        objective: &mut dyn FnMut(&[usize]) -> designopt_core::Result<f64>,
        lower_bounds: &[usize],
        upper_bounds: &[usize],
    ) -> designopt_core::Result<AssignmentMetaheuristicResult> {
        let mut values = vec![label_bounds(lower_bounds), label_bounds(upper_bounds)];
        if let Some(options) = &self.options {
            values.push(options.clone());
        }
        let mut services = Services(|name: &str, args: &Value| {
            if name != "sso_regions.assignment_cost" {
                return Err(BridgeError::invalid(format!(
                    "unknown metaheuristic service: {name}"
                )));
            }
            let labels: Vec<usize> = read(args)?;
            objective(&labels)
                .map(Value::Real)
                .map_err(BridgeError::from)
        });
        let result = self
            .callback
            .call(
                Value::List(values),
                &mut CallScope::new(self.latch.clone(), Some(&mut services)),
            )
            .and_then(|value| metaheuristic_report(&value));
        result.map_err(|error| {
            self.latch.capture(HostFailure::new(error.message.clone()));
            native_callback(error)
        })
    }
}
/// Parse canonical prepared assignments with optional bounds, starts, and hard linear rows.
///
/// Each list entry is a record `{assignment, bounds=None, initial_design=None, linear_inequalities=None,
/// linear_equalities=None}`. Every field acts on the packed design of the assignment (one block of component
/// coordinates per group). The linear rows use the record form `{matrix, rhs}` of the common-design options:
/// `A x <= b` and `E x = e`, checked with the family `feasibility_tolerance`. Native validation checks the
/// widths, the finiteness, and the row counts before any solve. Errors: a repeated assignment, an unknown
/// field (`unknown prepared family field: <name>`), and the errors of the field readers.
pub(super) fn prepared_assignments(
    values: Option<&Value>,
) -> BridgeResult<BTreeMap<AssignmentScheme, PreparedFamilyAssignment>> {
    let mut output = BTreeMap::new();
    if let Some(values) = values {
        for item in values.as_list()? {
            let assignment = assignment(required(item, "assignment")?)?;
            let mut prepared = PreparedFamilyAssignment::default();
            for (key, value) in item.as_record()? {
                match key.as_str() {
                    "assignment" => {}
                    "bounds" => {
                        prepared.bounds = if matches!(value, Value::None) {
                            None
                        } else {
                            Some(design_box(value)?)
                        }
                    }
                    "initial_design" => prepared.initial_design = read(value)?,
                    "linear_inequalities" => {
                        prepared.linear_inequalities = linear_rows(value, "linear_inequalities")?
                            .map(|(matrix, rhs)| LinearInequalities { matrix, rhs })
                    }
                    "linear_equalities" => {
                        prepared.linear_equalities = linear_rows(value, "linear_equalities")?
                            .map(|(matrix, rhs)| LinearEqualities { matrix, rhs })
                    }
                    name => {
                        return Err(BridgeError::invalid(format!(
                            "unknown prepared family field: {name}"
                        )));
                    }
                }
            }
            if output.insert(assignment, prepared).is_some() {
                return Err(BridgeError::invalid(
                    "prepared family assignments must be unique",
                ));
            }
        }
    }
    Ok(output)
}
