//! Nonlinear integer searches with checked derivatives and nested local evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::rc::Rc;

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, ParamKind as K, Registry, Value};
use designopt_point::constrained::ConstrainedCallbacks;
use designopt_point::intervals::Interval;
use designopt_point::nonlinear_branch_and_bound::{
    NonlinearBranchAndBoundIteration, NonlinearBranchAndBoundOptions,
    NonlinearBranchAndBoundResult, nonlinear_branch_and_bound_with_callbacks,
};
use designopt_point::outer_approximation::{
    OuterApproximationIteration, OuterApproximationOptions, OuterApproximationResult,
    outer_approximation_with_callbacks,
};
use designopt_point::spatial_branch_and_bound::{
    IntervalHessians, SpatialBranchAndBoundIteration, SpatialBranchAndBoundOptions,
    SpatialBranchAndBoundResult, spatial_branch_and_bound_with_callbacks,
};
use designopt_point::workflow::{PointProblem, PointSolver};

option_record!(NonlinearBranchAndBoundOptions, "nonlinear-branch-and-bound" {
    assume_convex, absolute_gap, relative_gap, max_iterations, max_evaluations,
    retain_history, history_stride, history_limit
});
option_record!(OuterApproximationOptions, "outer-approximation" {
    assume_convex, absolute_gap, relative_gap, max_iterations, max_evaluations,
    retain_history, history_stride, history_limit, master_options
});
option_record!(SpatialBranchAndBoundOptions, "spatial-branch-and-bound" {
    absolute_gap, relative_gap, max_iterations, max_evaluations,
    retain_history, history_stride, history_limit
});

evidence_record!(NonlinearBranchAndBoundIteration, constraints);
evidence_record!(OuterApproximationIteration, constraints, master);
evidence_record!(SpatialBranchAndBoundIteration, constraints, bounds);

value_record!(NonlinearBranchAndBoundResult {
    point,
    objective_value,
    final_constraints,
    status,
    solver_status,
    success,
    feasible,
    constraint_violation,
    message,
    n_iterations,
    counts,
    initial_point,
    initial_objective_value,
    history,
    local_runs,
    stationarity_evidence,
    lower_bound,
    absolute_gap,
    relative_gap,
    heuristic_gap,
    elapsed_seconds
});
value_record!(OuterApproximationResult {
    point,
    objective_value,
    final_constraints,
    status,
    solver_status,
    success,
    feasible,
    constraint_violation,
    message,
    n_iterations,
    counts,
    initial_point,
    initial_objective_value,
    history,
    local_runs,
    feasibility_runs,
    stationarity_evidence,
    lower_bound,
    absolute_gap,
    relative_gap,
    heuristic_gap,
    elapsed_seconds
});
value_record!(SpatialBranchAndBoundResult {
    point,
    objective_value,
    final_constraints,
    status,
    solver_status,
    success,
    feasible,
    constraint_violation,
    message,
    n_iterations,
    counts,
    initial_point,
    initial_objective_value,
    history,
    local_runs,
    relaxation_runs,
    bound_rigorous,
    lower_bound,
    absolute_gap,
    relative_gap,
    elapsed_seconds
});

/// Restrict the nested solver before reading its options so outer methods cannot recurse.
fn settings<O: Default + FromValue>(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<(O, Box<PointSolver>)> {
    let mut controls = record.cloned();
    let mut name = "sqp";
    let mut local = None;
    if let Some(Value::Record(fields)) = &controls {
        for (key, value) in fields {
            match key.as_str() {
                "local_solver" => name = value.as_text()?,
                "local_options" => local = Some(value),
                _ => {}
            }
        }
    }
    let name = designopt_core::choice!(name, ["sqp", "interior-point"])
        .ok_or_else(|| BridgeError::invalid("local_solver must be sqp or interior-point"))?;
    let solver = super::workflow::point_solver(name, local, callbacks)?;
    if let Some(Value::Record(fields)) = &mut controls {
        fields.retain(|(key, _)| !matches!(key.as_str(), "local_solver" | "local_options"));
    }
    let options = controls
        .as_ref()
        .map(O::read)
        .transpose()?
        .unwrap_or_default();
    Ok((options, Box::new(solver)))
}

/// Read the same convex tree options for the direct and workflow operations.
pub(super) fn nonlinear_options(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<NonlinearBranchAndBoundOptions> {
    let (mut options, solver) = settings::<NonlinearBranchAndBoundOptions>(record, callbacks)?;
    options.local_solver = solver;
    Ok(options)
}

/// Read the nested continuous solver and the optional linear master controls.
pub(super) fn outer_options(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<OuterApproximationOptions> {
    let (mut options, solver) = settings::<OuterApproximationOptions>(record, callbacks)?;
    options.local_solver = solver;
    Ok(options)
}

/// Read spatial search controls without manufacturing a convexity assumption.
pub(super) fn spatial_options(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<SpatialBranchAndBoundOptions> {
    let (mut options, solver) = settings::<SpatialBranchAndBoundOptions>(record, callbacks)?;
    options.local_solver = solver;
    Ok(options)
}

/// Borrow the host channels for one search. The native solver owns every evaluation count.
fn solve<I: ToValue, R: ToValue>(
    args: &Args,
    callbacks: &Callbacks,
    run: impl FnOnce(
        &mut PointProblem<'_, '_>,
        &mut ConstrainedCallbacks<'_>,
        Option<&mut (dyn FnMut(&I) -> bool + '_)>,
    ) -> designopt_core::Result<R>,
) -> BridgeResult<Value> {
    let domain = bounds(args.required("bounds")?)?;
    let initial_design = super::workflow::design_rows(args.required("initial_design")?)?;
    let vectorized = vectorized(args)?;
    let mut objective = HostObjective {
        callbacks,
        callback: args.callback("objective")?,
        vectorized,
    };
    let mut linear = super::interpolation::linear_rows(args, domain.dimension())?;
    let mut residual = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?
        .map(|callback| HostConstraints {
            callbacks,
            callback,
            vectorized,
        });
    if args.optional("jacobian").is_some() && residual.is_none() {
        return Err(BridgeError::invalid(
            "jacobian requires a constraints callback",
        ));
    }
    let mut constraints = if let Some(rows) = &mut linear {
        Some(super::interpolation::bind_linear(args, rows)?)
    } else if let Some(source) = &mut residual {
        Some(super::constrained::nonlinear_constraints(args, source)?)
    } else {
        super::constrained::reject_unused_tolerances(args)?;
        None
    };
    let mut problem = PointProblem {
        objective: &mut objective,
        constraints: constraints.as_mut(),
        bounds: domain.clone(),
        initial_design,
        integer_variables: optional::<Vec<usize>>(args, "integer_variables")?.unwrap_or_default(),
        evaluation_budget: Default::default(),
    };

    let derivatives = Value::Record(
        ["gradient", "jacobian"]
            .into_iter()
            .filter_map(|name| {
                args.optional(name)
                    .map(|value| (name.into(), value.clone()))
            })
            .collect(),
    );
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let mut observe =
        |iteration: &I| callbacks.observe(progress.expect("supplied progress"), iteration.value());
    let result = super::constrained_callbacks::with_callbacks(
        Some(&derivatives),
        &domain,
        callbacks,
        |hooks| {
            run(
                &mut problem,
                hooks,
                if progress.is_some() {
                    Some(&mut observe)
                } else {
                    None
                },
            )
        },
    );
    Ok(callbacks.finish(result)?.value())
}

/// Only the spatial method accepts an interval Hessian provider.
macro_rules! parameters {
    ($($extra:expr),*) => {
        const { &[
            p("objective", K::Callback),
            p("initial_design", K::RealArray),
            p("bounds", K::Object),
            k("integer_variables", K::Any, "None"),
            k("constraints", K::Any, "None"),
            k("linear_constraints", K::Any, "None"),
            k("linear_tolerance", K::Any, "None"),
            k("nonfinite_policy", K::Text, "error"),
            k("inequality_tolerances", K::Any, "None"),
            k("equality_tolerances", K::Any, "None"),
            k("options", K::Any, "None"),
            k("gradient", K::Any, "None"),
            k("jacobian", K::Any, "None"),
            $($extra,)*
            k("progress", K::Any, "None"),
            k("vectorized", K::Bool, "False"),
        ] }
    };
}

pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "nonlinear_branch_and_bound",
        parameters!(),
        "Branch on integer coordinates and solve continuous relaxations. Supply one initial design and at least one zero-based index in integer_variables. Optional constraints come from linear_constraints or a constraints callback. options.local_solver selects sqp or interior-point with local_options. A certified gap requires assume_convex, an exact gradient and an exact jacobian for nonlinear constraints. heuristic_gap is only an estimate. Return true from progress(node) to stop. Each local_runs entry keeps its own result.",
        |args, context| {
            let callbacks = Rc::new(Callbacks::new(context));
            let options = nonlinear_options(args.optional("options"), &callbacks)?;
            solve::<NonlinearBranchAndBoundIteration, _>(
                args,
                &callbacks,
                |problem, hooks, progress| {
                    nonlinear_branch_and_bound_with_callbacks(problem, &options, hooks, progress)
                },
            )
        },
    );
    add(
        registry,
        "outer_approximation",
        parameters!(),
        "Alternate fixed-integer local solves and linear masters. Supply one initial design and at least one zero-based index in integer_variables. options.master_options controls branch_and_bound. options.local_solver selects sqp or interior-point with local_options. A certified gap requires assume_convex, an exact gradient and an exact jacobian for nonlinear constraints. Return true from progress(iteration) to stop. History includes the master results. feasibility_runs indexes the feasibility searches in local_runs.",
        |args, context| {
            let callbacks = Rc::new(Callbacks::new(context));
            let options = outer_options(args.optional("options"), &callbacks)?;
            solve::<OuterApproximationIteration, _>(args, &callbacks, |problem, hooks, progress| {
                outer_approximation_with_callbacks(problem, &options, hooks, progress)
            })
        },
    );
    add(
        registry,
        "spatial_branch_and_bound",
        parameters!(k("interval_hessians", K::Any, "None")),
        "Split a finite box and solve convex relaxations. Supply one initial design. integer_variables uses zero-based indices. options.local_solver selects sqp or interior-point with local_options. interval_hessians receives a list of Interval coordinates. Return a list of square Interval matrices as rows, one for the objective, then each nonlinear inequality and equality. Omit linear_constraints rows. A certified gap requires rigorous enclosures and exact first derivatives. Return true from progress(node) to stop. The result separates relaxation_runs from local_runs.",
        |args, context| {
            let callbacks = Rc::new(Callbacks::new(context));
            let options = spatial_options(args.optional("options"), &callbacks)?;
            let provider = args
                .optional("interval_hessians")
                .map(Value::as_callback)
                .transpose()?;
            let mut intervals = |coordinates: &[Interval]| {
                super::intervals::call_interval_hessians(
                    &callbacks,
                    provider.expect("supplied interval_hessians"),
                    coordinates,
                )
            };
            let hessians = provider.map(|_| &mut intervals as &mut IntervalHessians<'_>);
            solve::<SpatialBranchAndBoundIteration, _>(
                args,
                &callbacks,
                |problem, hooks, progress| {
                    spatial_branch_and_bound_with_callbacks(
                        problem, &options, hooks, hessians, progress,
                    )
                },
            )
        },
    );
}
