//! Native derivative-free coordinate polling over finite DesignBox bounds.

use super::support::*;
use crate::{Args, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::*;
use ndarray::Array1;

option_record!(PatternSearchOptions, "pattern-search" { max_iterations, max_evaluations,
    initial_mesh_size, mesh_expansion, mesh_contraction, mesh_tolerance, objective_tolerance,
    complete_poll, randomize_poll, random_seed, retain_history, history_stride, history_limit });
value_record!(PatternSearchOptions {
    max_iterations,
    max_evaluations,
    initial_mesh_size,
    mesh_expansion,
    mesh_contraction,
    mesh_tolerance,
    objective_tolerance,
    complete_poll,
    randomize_poll,
    random_seed,
    retain_history,
    history_stride,
    history_limit
});
value_record!(PollEvaluation {
    point,
    objective_value,
    accepted
});
value_record!(PatternSearchIteration {
    iteration,
    starting_point,
    point,
    objective_value,
    mesh_size,
    next_mesh_size,
    poll_complete,
    n_poll_evaluations,
    poll_evaluations,
    accepted,
    counts,
    elapsed_seconds
});
value_record!(PatternSearchResult {
    point,
    objective_value,
    initial_point,
    initial_objective_value,
    status,
    solver_status,
    success,
    feasible,
    message,
    n_iterations,
    counts,
    final_mesh_size,
    elapsed_seconds,
    history
});

/// Return native mesh, polling, budget, and history defaults.
fn defaults(_: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(PatternSearchOptions::default().value())
}

/// Minimize a finite scalar with native mesh polling. Return geometric termination and actual work.
fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let domain = design_box(args.required("bounds")?)?;
    let initial = Array1::read(args.required("initial_point")?)?;
    let settings = options::<PatternSearchOptions>(args)?;
    let objective = args.callback("objective")?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let mut scalar = HostObjective {
        callbacks: &callbacks,
        callback: objective,
        vectorized: vectorized(args)?,
    };
    let mut observer = |record: &PatternSearchIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    Ok(callbacks
        .finish(pattern_search(
            &mut scalar,
            initial.view(),
            &domain,
            &settings,
            progress.map(|_| &mut observer as &mut PatternSearchProgressCallback<'_>),
        ))?
        .value())
}

/// Register coordinate polling and its real native defaults.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "pattern_search_defaults",
        &[],
        "Return native first-improvement polling defaults.",
        defaults,
    );
    add(
        registry,
        "pattern_search",
        const {
            &[
                p("objective", K::Callback),
                p("initial_point", K::RealArray),
                p("bounds", K::Object),
                k("options", K::Any, "None"),
                k("progress", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
            ]
        },
        "Poll finite box coordinates without derivatives. Complete polling can cost more and change the solution path. Native status and unavailable initial evidence remain explicit. With vectorized=True the objective receives one matrix of design rows per call and returns one value per row; a complete poll then forms one call.",
        solve,
    );
}
