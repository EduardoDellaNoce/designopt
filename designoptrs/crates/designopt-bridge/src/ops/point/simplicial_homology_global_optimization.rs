//! Expose simplicial grids, local runs and distinct candidate indices.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::rc::Rc;

use super::dividing_rectangles::{DESIGN_PARAMETERS, solve_global};
use super::support::*;
use crate::{Args, BridgeResult, Registry, Value};
use designopt_point::simplicial_homology_global_optimization::{
    SimplicialHomologyIteration, SimplicialHomologyOptions, SimplicialHomologyResult,
    simplicial_homology_global_optimization,
};

option_record!(SimplicialHomologyOptions, "SimplicialHomologyOptions" {
    initial_subdivisions, stable_iterations, max_iterations, max_evaluations,
    candidate_tolerance, constraint_selection, retain_history, history_stride,
    history_limit, retain_evaluations
});
evidence_record!(SimplicialHomologyIteration, evaluation);
value_record!(SimplicialHomologyResult {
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
    candidate_indices
});

/// Read both merit policies in the same callback scope for standalone and workflow calls.
pub(super) fn options_from_value(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<SimplicialHomologyOptions> {
    let (mut settings, evaluation) = super::merit::split_evaluation(record)?;
    if let Some(Value::Record(fields)) = &mut settings {
        fields.retain(|(name, _)| !matches!(name.as_str(), "local_solver" | "local_options"));
    }
    let mut options = settings
        .as_ref()
        .map(SimplicialHomologyOptions::read)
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
        "simplicial_homology_global_optimization",
        DESIGN_PARAMETERS,
        "Refine a triangulation of a finite continuous box. Sampling starts at the lower corner. The first supplied design is a fallback if no observation fits. Each strict graph minimum starts a local_solver with local_options. With vectorized=True callbacks receive a design matrix and return one scalar or constraint record per row. progress receives each complete grid. Return the best outer observation, history, local_runs and zero-based candidate_indices. A stable pool size does not certify global optimality.",
        |args, context| {
            solve_global(
                args,
                context,
                options_from_value,
                simplicial_homology_global_optimization,
            )
        },
    );
}
