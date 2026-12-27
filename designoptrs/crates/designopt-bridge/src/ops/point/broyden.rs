//! Expose Broyden's direct and inverse secant methods for square systems.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::equations;
use super::support::*;
use crate::{Args, BridgeError, BridgeResult, Registry, Value};
use designopt_point::EquationResult;
use designopt_point::broyden::{BroydenIteration, BroydenOptions, BroydenUpdate, broyden};

named_enum!(BroydenUpdate { "good" => Good, "bad" => Bad });
option_record!(BroydenOptions, "BroydenOptions" {
    common, update, initial_allowance, sufficient_decrease, max_backtracks, update_tolerance
});
evidence_record!(BroydenIteration);
evidence_record!(EquationResult<BroydenIteration>);

pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "broyden",
        equations::PARAMETERS,
        "Find a root of a square system. residual(point) returns one finite value per variable. \
         The optional jacobian(point) returns a square matrix with one row per equation. \
         Use options.common for equation tolerances, work limits and history. \
         Set options.update to 'good' (default) for a Jacobian or 'bad' for an inverse. \
         Set initial_allowance, sufficient_decrease, max_backtracks and update_tolerance in options. \
         The smaller of evaluation_budget and options.common.max_evaluations caps residual calls. \
         progress(record) sees each complete search before stop tests. \
         Return the last accepted design, residuals, counts and search history. \
         A stationary non-root is unsuccessful.",
        |args, context| equations::run(args, context, &options::<BroydenOptions>(args)?, broyden),
    );
}
