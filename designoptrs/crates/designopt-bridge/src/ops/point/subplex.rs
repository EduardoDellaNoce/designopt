//! Subplex and the common callback adapters for bounded derivative-free searches.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::rc::Rc;

use super::support::*;
use crate::{Args, BridgeResult, CallContext, Param, ParamKind as K, Registry, Value};
use designopt_point::constrained::NonlinearConstraints;
use designopt_point::subplex::{SubplexIteration, SubplexOptions, SubplexResult, subplex};
use designopt_point::{EvaluationOptions, Objective, PointBounds};
use ndarray::{Array1, ArrayView1};

evidence_record!(SubplexIteration, evaluation);
evidence_record!(SubplexResult, final_constraints, history);
option_record!(SubplexOptions, "SubplexOptions" {
    max_iterations, max_evaluations, initial_step, step_tolerance, simplex_reduction,
    step_reduction, history_stride, history_limit, retain_evaluations
});

/// Standalone and workflow calls use the same nested merit policy.
pub(super) fn options_from_value<O: Default + FromValue>(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
    set_evaluation: fn(&mut O, EvaluationOptions),
) -> BridgeResult<O> {
    let (settings, evaluation) = super::merit::split_evaluation(record)?;
    let mut options = settings
        .as_ref()
        .map(O::read)
        .transpose()?
        .unwrap_or_default();
    set_evaluation(
        &mut options,
        super::merit::evaluation_options(evaluation.as_ref(), callbacks)?,
    );
    Ok(options)
}

fn set_policy(options: &mut SubplexOptions, evaluation: EvaluationOptions) {
    options.evaluation = evaluation;
}

pub(super) fn read_options(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<SubplexOptions> {
    options_from_value(record, callbacks, set_policy)
}

/// Common call signature for the local derivative-free solvers.
type Solver<O, I, R> = fn(
    &mut dyn Objective,
    ArrayView1<'_, f64>,
    &PointBounds,
    Option<&mut NonlinearConstraints<'_>>,
    &O,
    Option<&mut (dyn FnMut(&I) -> bool + '_)>,
) -> designopt_core::Result<R>;

/// Adapt physical design rows and preserve host exceptions from progress and merit callbacks.
pub(super) fn solve<O: Default + FromValue, I: ToValue, R: ToValue>(
    args: &Args,
    context: &mut CallContext,
    set_evaluation: fn(&mut O, EvaluationOptions),
    solver: Solver<O, I, R>,
) -> BridgeResult<Value> {
    let domain = bounds(args.required("bounds")?)?;
    let initial = Array1::read(args.required("initial_point")?)?;
    let callbacks = Rc::new(Callbacks::new(context));
    let record = args.optional("options");
    let evaluation = record.map(|r| r.field("evaluation")).transpose()?.flatten();
    super::merit::require_constraints(args, evaluation)?;
    let options = options_from_value(record, &callbacks, set_evaluation)?;
    let vectorized = vectorized(args)?;
    let mut objective = HostObjective {
        callbacks: &callbacks,
        callback: args.callback("objective")?,
        vectorized,
    };
    let mut residuals = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?
        .map(|callback| HostConstraints {
            callbacks: &callbacks,
            callback,
            vectorized,
        });
    let mut constraints = residuals
        .as_mut()
        .map(|residual| super::constrained::nonlinear_constraints(args, residual))
        .transpose()?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let mut observer =
        |iteration: &I| callbacks.observe(progress.expect("supplied progress"), iteration.value());
    let result = solver(
        &mut objective,
        initial.view(),
        &domain,
        constraints.as_mut(),
        &options,
        if progress.is_some() {
            Some(&mut observer)
        } else {
            None
        },
    );
    Ok(callbacks.finish(result)?.value())
}

pub(super) const PARAMETERS: &[Param] = &[
    p("objective", K::Callback),
    p("initial_point", K::RealArray),
    p("bounds", K::Object),
    k("constraints", K::Any, "None"),
    k("nonfinite_policy", K::Text, "error"),
    k("inequality_tolerances", K::Any, "None"),
    k("equality_tolerances", K::Any, "None"),
    k("options", K::Any, "None"),
    k("progress", K::Any, "None"),
    k("vectorized", K::Bool, "False"),
];

pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "subplex",
        PARAMETERS,
        "Minimize a scalar merit over a finite box by adaptive subspace searches. With vectorized=True the objective returns a vector and constraints return one residual record per row. options.evaluation sets the merit policy with constraints. progress receives each complete cycle before the step test. Return the best observation, counts of rows and subproblems, and cycle history with zero-based coordinate groups. Small steps do not prove stationarity.",
        |args, context| solve(args, context, set_policy, subplex),
    );
}
