//! Expose the multi-fidelity objective, rung observations and full resource charges.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::successive_halving::*;
use designopt_point::{EvaluationBudget, MultiFidelityProblem};
use ndarray::{Array1, ArrayView2};

evidence_record!(SuccessiveHalvingIteration);
evidence_record!(SuccessiveHalvingResult);

impl FromValue for SuccessiveHalvingBrackets {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "brackets",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

option_record!(SuccessiveHalvingOptions, "SuccessiveHalvingOptions" {
    brackets, reduction_factor, n_designs, max_iterations, max_evaluations, seed,
    history_stride, history_limit
});

/// Accept one column as well as a vector without flattening a matrix of multiple objectives.
struct ObjectiveRows(Array1<f64>);

impl FromValue for ObjectiveRows {
    fn read(value: &Value) -> BridgeResult<Self> {
        let (shape, data) = value.as_real_array()?;
        if !matches!(shape, [_] | [_, 1]) {
            return Err(BridgeError::invalid(
                "objective must return a vector or a single column of values",
            ));
        }
        Ok(Self(Array1::from_vec(data.to_vec())))
    }
}

/// Share the failure latch between the objective and the progress observer.
fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let objective = args.callback("objective")?;
    let settings = options::<SuccessiveHalvingOptions>(args)?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let mut evaluate = |points: ArrayView2<'_, f64>, resource: f64| {
        callbacks
            .call::<ObjectiveRows>(objective, vec![points.value(), resource.value()], None)
            .map(|rows| rows.0)
    };
    let mut observer = |record: &SuccessiveHalvingIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    let mut problem = MultiFidelityProblem::new(
        &mut evaluate,
        bounds(args.required("bounds")?)?,
        args.real("min_resource")?,
        args.real("max_resource")?,
        EvaluationBudget {
            total: optional(args, "evaluation_budget")?,
        },
        optional(args, "resource_budget")?,
    )?;
    let result = successive_halving(
        &mut problem,
        &settings,
        progress.map(|_| &mut observer as &mut SuccessiveHalvingProgressCallback<'_>),
    );
    Ok(callbacks.finish(result)?.value())
}

/// Register the multi-fidelity solver outside the scalar solve workflow.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "successive_halving",
        const {
            &[
                p("objective", K::Callback),
                p("bounds", K::Object),
                p("min_resource", K::Real),
                p("max_resource", K::Real),
                k("evaluation_budget", K::Any, "None"),
                k("resource_budget", K::Any, "None"),
                k("options", K::Any, "None"),
                k("progress", K::Any, "None"),
            ]
        },
        "Minimize a multi-fidelity objective over finite bounds. objective(points, resource) receives a design matrix and a positive resource per row. Return one finite value per row as a vector or single column. options.brackets selects hyperband (default) or single. Only single accepts n_designs. reduction_factor sets the resource multiplier (default 3). Each promotion consumes another row and the full new resource. progress receives each complete rung and can stop the run. The result retains all observations, including any partial last rung. planned_size is an unsigned integer or a decimal string above the unsigned 64-bit range. objective_value is absent until a row reaches max_resource. Completion does not certify convergence.",
        solve,
    );
}
