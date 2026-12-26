//! Expose mixed-integer linear search, optional Gomory cuts and node evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, ParamKind as K, Registry, Value};
use designopt_point::branch_and_bound::{
    BranchAndBoundIteration, BranchAndBoundOptions, BranchAndBoundProgressCallback,
    BranchAndBoundResult, Branching, Cuts, NodeSelection, branch_and_bound_with_progress,
};
use designopt_point::programming::LinearProgram;

named_enum!(NodeSelection { "best-bound" => BestBound, "depth-first" => DepthFirst });
named_enum!(Branching { "most-fractional" => MostFractional, "pseudo-costs" => PseudoCosts });
named_enum!(Cuts { "none" => None, "gomory" => Gomory });
option_record!(BranchAndBoundOptions, "branch-and-bound" {
    node_selection, branching, cuts, cut_rounds, absolute_gap, relative_gap,
    max_nodes, max_pivots, integrality_tolerance, history_stride, history_limit
});
evidence_record!(BranchAndBoundIteration);
evidence_record!(BranchAndBoundResult);

/// Register the coefficient solver with a synchronous observer for each completed node.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "branch_and_bound",
        const {
            &[
                p("program", K::Object),
                k("options", K::Any, "None"),
                k("progress", K::Any, "None"),
            ]
        },
        "Minimize a LinearProgram with integer_variables. The default uses best-bound node selection and most-fractional branching. Set cuts='gomory' for up to cut_rounds cut trials per node. Cuts can save nodes at the cost of more relaxation solves. Larger absolute_gap or relative_gap can stop earlier with a weaker objective bound. Return the checked incumbent, remaining gap, open nodes, cut counts and history. True from progress(node) requests a stop even when history_limit is zero.",
        |args, context| {
            let program = LinearProgram::read(args.required("program")?)?;
            let settings = options::<BranchAndBoundOptions>(args)?;
            let progress = args
                .optional("progress")
                .map(Value::as_callback)
                .transpose()?;
            let callbacks = Callbacks::new(context);
            let mut observe = |step: &BranchAndBoundIteration| {
                callbacks.observe(progress.expect("supplied progress"), step.value())
            };
            let observer =
                progress.map(|_| &mut observe as &mut BranchAndBoundProgressCallback<'_>);
            let result = branch_and_bound_with_progress(&program, &settings, observer);
            Ok(callbacks.finish(result)?.value())
        },
    );
}
