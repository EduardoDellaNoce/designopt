//! Bounded implicit filtering with optional stencil evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{Args, BridgeResult, CallContext, Registry, Value};
use designopt_point::EvaluationOptions;
use designopt_point::implicit_filtering::{
    ImplicitFilteringIteration, ImplicitFilteringOptions, ImplicitFilteringResult,
    implicit_filtering,
};
use std::rc::Rc;

evidence_record!(ImplicitFilteringIteration);
evidence_record!(ImplicitFilteringResult, final_constraints);
option_record!(ImplicitFilteringOptions, "ImplicitFilteringOptions" {
    initial_scale, minimum_scale, max_backtracks, max_iterations, max_evaluations,
    retain_history, history_stride, history_limit, retain_stencil
});

/// Keep the merit transforms bound to the callback context of the current solve.
fn set_evaluation(options: &mut ImplicitFilteringOptions, evaluation: EvaluationOptions) {
    options.evaluation = evaluation;
}

/// Read workflow controls with the same merit policy as the standalone solver.
pub(super) fn options_from_value(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<ImplicitFilteringOptions> {
    super::subplex::options_from_value(record, callbacks, set_evaluation)
}

/// Apply the native stencil and projected line search to host observations.
fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    super::subplex::solve(args, context, set_evaluation, implicit_filtering)
}

/// Register implicit filtering for a scalar objective with optional residuals.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "implicit_filtering",
        super::subplex::PARAMETERS,
        "Minimize a scalar merit in a finite box. The default initial_scale is 0.125 of each bound width. An unsuccessful stencil halves the scale. Convergence requires a complete unsuccessful stencil at minimum_scale (default 1e-6) and a feasible center. Set options.retain_stencil to keep probes and merits. With vectorized=True the objective takes a matrix of design rows and returns one value per row. Optional constraints return one ConstraintResiduals per design. options.evaluation sets their merit terms. progress receives each completed iteration and returns true to stop.",
        solve,
    );
}
