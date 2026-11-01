//! Counted native solver requests and prepared product-family assignments.
//!
//! Solver callbacks request evaluate with a raw sample-major real matrix.
//! Native work admission and final qualification stay authoritative.

use super::family::assignment;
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
                &Value::List(values),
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
/// Parse canonical prepared assignments, optional checked bounds, and finite starts for native dimension validation.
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
