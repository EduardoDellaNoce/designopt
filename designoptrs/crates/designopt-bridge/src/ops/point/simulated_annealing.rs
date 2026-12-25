//! Expose annealing blocks and their separate local refinement records.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::rc::Rc;

use super::dividing_rectangles::{START_PARAMETERS, solve_global};
use super::support::*;
use crate::{Args, BridgeError, BridgeResult, Registry, Value};
use designopt_point::simulated_annealing::{
    AnnealingSchedule, AnnealingVisiting, SimulatedAnnealingIteration, SimulatedAnnealingOptions,
    SimulatedAnnealingResult, simulated_annealing,
};

named_enum!(AnnealingVisiting {
    "gaussian" => Gaussian, "cauchy" => Cauchy, "tsallis" => Tsallis
});
named_enum!(AnnealingSchedule {
    "logarithmic" => Logarithmic, "geometric" => Geometric, "tsallis" => Tsallis
});
option_record!(SimulatedAnnealingOptions, "SimulatedAnnealingOptions" {
    visiting, schedule, initial_temperature, step_scale, visiting_q, acceptance_q,
    cooling_rate, block_size, reanneal_ratio, max_reanneals, max_iterations, max_evaluations,
    seed, retain_history, history_stride, history_limit, retain_evaluations
});
evidence_record!(SimulatedAnnealingIteration, evaluation);
value_record!(SimulatedAnnealingResult {
    point,
    objective_value,
    initial_point,
    initial_objective_value,
    final_constraints,
    status,
    solver_status,
    success,
    budget_exhausted,
    feasible,
    constraint_violation,
    message,
    n_iterations,
    counts,
    elapsed_seconds,
    history,
    local_runs,
    initial_rng_state
});

/// Use the same callback scope for the outer merit and any local runs.
pub(super) fn options_from_value(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<SimulatedAnnealingOptions> {
    let (mut settings, evaluation) = super::merit::split_evaluation(record)?;
    if let Some(Value::Record(entries)) = &mut settings {
        entries.retain(|(key, _)| !matches!(key.as_str(), "local_solver" | "local_options"));
    }
    let mut options = settings
        .as_ref()
        .map(SimulatedAnnealingOptions::read)
        .transpose()?
        .unwrap_or_default();
    options.evaluation = super::merit::evaluation_options(evaluation.as_ref(), callbacks)?;
    options.local_solver = super::local_run::optional_solver_from_value(record, callbacks)?;
    Ok(options)
}

pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "simulated_annealing",
        START_PARAMETERS,
        "Search a finite box by simulated annealing. With vectorized=True callbacks receive a design matrix and return one scalar or constraint record per row. Set visiting, schedule, block_size, seed and optional local_solver with local_options in options. Progress receives each complete block with current and best merit. Return the best outer observation, counts, history, separate local runs and initial generator state. Schedule completion does not certify convergence.",
        |args, context| solve_global(args, context, options_from_value, simulated_annealing),
    );
}
