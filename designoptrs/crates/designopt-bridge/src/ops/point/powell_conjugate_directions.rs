//! Bounded Powell cycles and the accepted line and constraint observations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{Args, BridgeResult, CallContext, Registry, Value};
use designopt_point::powell_conjugate_directions::*;

option_record!(PowellConjugateDirectionsOptions, "PowellConjugateDirectionsOptions" {
    max_iterations, max_evaluations, objective_tolerance, line_search, history_stride, history_limit
});
evidence_record!(
    PowellConjugateDirectionsIteration,
    evaluation,
    line_searches
);
evidence_record!(PowellConjugateDirectionsResult, final_constraints, history);

fn set_policy(
    options: &mut PowellConjugateDirectionsOptions,
    evaluation: designopt_point::EvaluationOptions,
) {
    options.evaluation = evaluation;
}

pub(super) fn read_options(
    record: Option<&Value>,
    callbacks: &std::rc::Rc<Callbacks>,
) -> BridgeResult<PowellConjugateDirectionsOptions> {
    super::subplex::options_from_value(record, callbacks, set_policy)
}

fn powell(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    super::subplex::solve(args, context, set_policy, powell_conjugate_directions)
}

pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "powell_conjugate_directions",
        super::subplex::PARAMETERS,
        "Minimize a scalar merit on a finite box with Powell's conjugate directions. Use options.line_search for Brent controls. Each cycle searches both signs of every direction. A small merit change over a complete cycle measures progress without proving stationarity. Progress receives each completed cycle, including cycles omitted from history.",
        powell,
    );
}
