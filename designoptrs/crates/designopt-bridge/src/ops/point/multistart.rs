//! Expose multistart batches and their nested local solves.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::rc::Rc;

use super::dividing_rectangles::{DESIGN_PARAMETERS, solve_global};
use super::support::*;
use crate::{Args, BridgeError, BridgeResult, Registry, Value};
use designopt_point::multistart::{
    MultistartIteration, MultistartOptions, MultistartResult, StartSelection, multistart,
};

named_enum!(StartSelection {
    "all" => All, "mlsl" => Mlsl, "scatter-search" => ScatterSearch
});
option_record!(MultistartOptions, "MultistartOptions" {
    start_selection, batch_size, max_iterations, max_evaluations, sigma, penalty_weight,
    distance_factor, wait_cycle, threshold_factor, candidate_tolerance, estimate_unseen,
    constraint_selection, seed, retain_history, history_stride, history_limit, retain_evaluations
});
evidence_record!(MultistartIteration, evaluation);
value_record!(MultistartResult {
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
    initial_rng_state,
    history,
    local_runs,
    candidate_indices,
    estimated_unseen_minima,
    elapsed_seconds
});

/// Read the outer settings and local solver with a shared callback error slot.
pub(super) fn options_from_value(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<MultistartOptions> {
    let (mut settings, evaluation) = super::merit::split_evaluation(record)?;
    if let Some(Value::Record(fields)) = &mut settings {
        fields.retain(|(name, _)| !matches!(name.as_str(), "local_solver" | "local_options"));
    }
    let mut options = settings
        .as_ref()
        .map(MultistartOptions::read)
        .transpose()?
        .unwrap_or_default();
    options.evaluation = super::merit::evaluation_options(evaluation.as_ref(), callbacks)?;
    options.local_solver = Box::new(super::local_run::solver_from_value(
        record,
        "nelder-mead",
        callbacks,
    )?);
    Ok(options)
}

pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "multistart",
        DESIGN_PARAMETERS,
        "Minimize a scalar objective with local searches in a finite box. Supply one design or a matrix of rows. start_selection uses all samples, multi-level single linkage (mlsl), or scatter-search. Screening saves local solves but can miss minima. local_solver and local_options select the nested solver. With vectorized=True the objective returns a vector and constraints return one residual record per row. progress receives each complete batch. candidate_indices select distinct endpoints in local_runs by zero-based index. Reaching a limit does not certify a global minimum.",
        |args, context| solve_global(args, context, options_from_value, multistart),
    );
}
