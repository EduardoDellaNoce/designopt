//! Native coordinate and mesh adaptive direct search over finite DesignBox bounds.

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::*;
use ndarray::Array1;

value_name!(PatternSearchPoll, PatternSearchConstraintHandling);

impl FromValue for PatternSearchPoll {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "poll",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

impl FromValue for PatternSearchConstraintHandling {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "constraint_handling",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

option_record!(PatternSearchOptions, "pattern-search" { poll, constraint_handling, max_iterations, max_evaluations,
    initial_mesh_size, mesh_expansion, mesh_contraction, mesh_tolerance, objective_tolerance,
    complete_poll, randomize_poll, random_seed, reuse_poll_values, retain_history, history_stride, history_limit });
value_record!(PatternSearchOptions {
    poll,
    constraint_handling,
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
    reuse_poll_values,
    retain_history,
    history_stride,
    history_limit
});
evidence_record!(PollEvaluation);
value_record!(PatternSearchIteration {
    iteration,
    starting_point,
    point,
    objective_value,
    mesh_size,
    frame_size,
    h_max,
    infeasible_point,
    next_mesh_size,
    poll_complete,
    n_poll_evaluations,
    n_reused_values,
    poll_evaluations,
    accepted,
    counts,
    elapsed_seconds
});
evidence_record!(PatternSearchResult, history);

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

/// Register bounded polling and its native defaults.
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
        "Poll a finite box without derivatives. Choose coordinate (default), ltmads or orthomads in options.poll. Adaptive bases require the default mesh factors. Complete polling can cost more and change the solution path. Set options.reuse_poll_values to true for deterministic objectives to skip callbacks at exact repeats. With vectorized=True the objective receives a matrix of new design rows and returns one value per row.",
        solve,
    );
}
