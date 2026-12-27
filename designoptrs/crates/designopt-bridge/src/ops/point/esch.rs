//! Convert controls and generation evidence for the evolutionary strategy with Cauchy distribution (ESCH).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::{FromValue, ToValue};
use crate::{Args, BridgeResult, Value};
use designopt_point::population::{EschIteration, EschOptions};

option_alias_record!(EschOptions, "esch" {
    "population_size" => population_size,
    "offspring_count" => offspring_count,
    "mutation_count" => mutation_count,
    "cauchy_scale" => cauchy_scale,
    "max_iterations" => max_iterations,
    "max_evaluations" => max_evaluations,
    "evaluation_budget" => evaluation_ledger,
    "history" => history,
});

evidence_record!(EschIteration);
