//! Convert controlled random search options and the trials of one simplex.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::{FromValue, ToValue};
use crate::{Args, BridgeResult, Value};
use designopt_point::population::{ControlledRandomSearchIteration, ControlledRandomSearchOptions};

option_alias_record!(ControlledRandomSearchOptions, "controlled-random-search" {
    "population_size" => population_size,
    "max_iterations" => max_iterations,
    "max_evaluations" => max_evaluations,
    "evaluation_budget" => evaluation_ledger,
    "history" => history,
});

value_record!(ControlledRandomSearchIteration {
    starting_population,
    simplex_indices,
    worst_index,
    trials,
    trial_objectives,
    trial_constraint_excess,
    accepted,
});
