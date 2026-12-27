//! Bind the Metropolis hop decisions and local solve evidence to the host registry.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{Args, BridgeResult, Registry, Value};
use designopt_point::basin_hopping::{
    BasinHoppingIteration, BasinHoppingOptions, BasinHoppingResult, basin_hopping,
};
use std::rc::Rc;

evidence_record!(BasinHoppingIteration, evaluation);
option_record!(BasinHoppingOptions, "BasinHoppingOptions" {
    max_iterations, max_evaluations, step_size, temperature, target_acceptance_rate,
    adaptation_interval, step_factor, constraint_selection, seed, retain_evaluations,
    retain_history, history_stride, history_limit
});

/// Read independent local and outer merit policies in the same callback context.
pub(super) fn options_from_value(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<BasinHoppingOptions> {
    let Some(record) = record.filter(|value| !matches!(value, Value::None)) else {
        return Ok(BasinHoppingOptions::default());
    };
    let settings = Value::Record(
        record
            .as_record()?
            .iter()
            .filter(|(name, _)| {
                !matches!(
                    name.as_str(),
                    "local_solver" | "local_options" | "evaluation"
                )
            })
            .cloned()
            .collect(),
    );
    Ok(BasinHoppingOptions {
        local_solver: Box::new(super::local_run::solver_from_value(
            Some(record),
            "limited-memory-bfgs",
            callbacks,
        )?),
        evaluation: super::merit::evaluation_options(record.field("evaluation")?, callbacks)?,
        ..BasinHoppingOptions::read(&settings)?
    })
}

impl ToValue for BasinHoppingResult {
    fn value(&self) -> Value {
        Value::Record(vec![
            ("point".into(), self.point.value()),
            ("objective_value".into(), self.objective_value.value()),
            ("initial_point".into(), self.initial_point.value()),
            (
                "initial_objective_value".into(),
                self.initial_objective_value.value(),
            ),
            ("final_constraints".into(), self.final_constraints.value()),
            ("status".into(), self.status.value()),
            ("solver_status".into(), self.solver_status.value()),
            ("success".into(), self.success.value()),
            ("feasible".into(), self.feasible.value()),
            (
                "constraint_violation".into(),
                self.constraint_violation.value(),
            ),
            ("message".into(), self.message.value()),
            ("n_iterations".into(), self.n_iterations.value()),
            ("counts".into(), self.counts.value()),
            ("elapsed_seconds".into(), self.elapsed_seconds.value()),
            ("initial_rng_state".into(), self.initial_rng_state.value()),
            ("history".into(), self.history.value()),
            ("local_runs".into(), self.local_runs.value()),
            ("best_run_index".into(), self.best_run_index.value()),
            ("best_run".into(), self.best_run().value()),
        ])
    }
}

/// Register basin hopping with the bounded scalar callback interface.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "basin_hopping",
        super::dividing_rectangles::START_PARAMETERS,
        "Search from one finite design by displacing the current endpoint and minimizing locally. Each local run uses options.local_solver (default limited-memory-bfgs) and local_options. The local solver must support the supplied bounds. The outer search reserves one endpoint score from max_evaluations before each local solve. Temperature controls uphill acceptance. Zero rejects increases. With vectorized=True objective and constraints take a matrix of design rows and return one scalar or ConstraintResiduals per row. The progress callback receives each completed hop and returns true to stop. The result keeps every local run and the zero-based best_run_index when available. Local convergence gives no global guarantee.",
        |args, context| {
            super::dividing_rectangles::solve_global(
                args,
                context,
                options_from_value,
                basin_hopping,
            )
        },
    );
}
