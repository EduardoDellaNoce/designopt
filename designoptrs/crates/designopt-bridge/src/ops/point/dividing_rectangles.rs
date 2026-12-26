//! DIRECT evidence and shared host callbacks for global scalar searches.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::rc::Rc;

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, Param, ParamKind as K, Registry, Value};
use designopt_point::dividing_rectangles::{
    DirectConstraintHandling, DividingRectanglesIteration, DividingRectanglesOptions,
    DividingRectanglesResult, dividing_rectangles,
};
use designopt_point::workflow::PointProblem;
use ndarray::{Array1, Array2, Axis};

evidence_record!(DividingRectanglesIteration);
evidence_record!(DividingRectanglesResult, final_constraints);
named_enum!(DirectConstraintHandling {
    "barrier" => Barrier,
    "auxiliary-function" => AuxiliaryFunction,
});
option_record!(DividingRectanglesOptions, "DividingRectanglesOptions" {
    max_iterations, max_evaluations, epsilon, locally_biased, lipschitz_constant,
    gap_tolerance, constraint_handling, retain_history, history_stride, history_limit, retain_trials
});

/// Read the same controls for the standalone operation and the solve workflow.
pub(super) fn options_from_value(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<DividingRectanglesOptions> {
    super::subplex::options_from_value(
        record,
        callbacks,
        |o: &mut DividingRectanglesOptions, policy| {
            o.evaluation = policy;
        },
    )
}

type GlobalSolver<O, I, R> = fn(
    &mut PointProblem<'_, '_>,
    &O,
    Option<&mut (dyn FnMut(&I) -> bool + '_)>,
) -> designopt_core::Result<R>;

/// Share callback errors, physical tolerances and progress across one global search.
pub(super) fn solve_global<O, I: ToValue, R: ToValue>(
    args: &Args,
    context: &mut CallContext,
    read_options: fn(Option<&Value>, &Rc<Callbacks>) -> BridgeResult<O>,
    solver: GlobalSolver<O, I, R>,
) -> BridgeResult<Value> {
    let domain = bounds(args.required("bounds")?)?;
    let initial_design = if let Some(point) = args.get("initial_point") {
        Array1::read(point)?.insert_axis(Axis(0))
    } else if let Some(rows) = args.optional("initial_design") {
        super::workflow::design_rows(rows)?
    } else {
        Array2::zeros((0, domain.dimension()))
    };
    let callbacks = Rc::new(Callbacks::new(context));
    let record = args.optional("options");
    let evaluation = record.map(|r| r.field("evaluation")).transpose()?.flatten();
    super::merit::require_constraints(args, evaluation)?;
    let options = read_options(record, &callbacks)?;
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
        .map(|source| super::constrained::nonlinear_constraints(args, source))
        .transpose()?;
    let mut problem = PointProblem {
        objective: &mut objective,
        constraints: constraints.as_mut(),
        bounds: domain,
        initial_design,
        integer_variables: optional::<Vec<usize>>(args, "integer_variables")?.unwrap_or_default(),
        evaluation_budget: Default::default(),
    };
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let mut observer =
        |iteration: &I| callbacks.observe(progress.expect("supplied progress"), iteration.value());
    let result = solver(
        &mut problem,
        &options,
        if progress.is_some() {
            Some(&mut observer)
        } else {
            None
        },
    );
    Ok(callbacks.finish(result)?.value())
}

/// Global searches starting from a single design have the same keywords as Subplex.
pub(super) const START_PARAMETERS: &[Param] = super::subplex::PARAMETERS;

/// Multistart accepts a vector or a matrix with one start per row.
pub(super) const DESIGN_PARAMETERS: &[Param] = &[
    p("objective", K::Callback),
    p("initial_design", K::RealArray),
    p("bounds", K::Object),
    k("constraints", K::Any, "None"),
    k("nonfinite_policy", K::Text, "error"),
    k("inequality_tolerances", K::Any, "None"),
    k("equality_tolerances", K::Any, "None"),
    k("options", K::Any, "None"),
    k("progress", K::Any, "None"),
    k("vectorized", K::Bool, "False"),
];

/// DIRECT always starts at the box center.
const PARAMETERS: &[Param] = &[
    p("objective", K::Callback),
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
        "dividing_rectangles",
        PARAMETERS,
        "Search a finite box by dividing rectangles (DIRECT). Set options.locally_biased to use DIRECT-L. The barrier skips infeasible objectives. The auxiliary-function policy uses all center values. With vectorized=True callbacks receive a matrix and return one scalar or constraint record per row. progress receives each update and returns true to stop. Return the best observation, selected centers, counts and optional gap. Only a supplied valid Euclidean lipschitz_constant and a verified feasible gap within gap_tolerance support optimality.",
        |args, context| solve_global(args, context, options_from_value, dividing_rectangles),
    );
}
