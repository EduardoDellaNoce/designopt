//! Convert continuous ant colony controls and the evidence of each kernel draw.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::{FromValue, ToValue};
use crate::{Args, BridgeResult, Value};
use designopt_point::population::{AntColonyIteration, AntColonyOptions};

option_alias_record!(AntColonyOptions, "ant-colony" {
    "archive_size" => archive_size,
    "ants" => ants,
    "q" => q,
    "xi" => xi,
    "rotate" => rotate,
    "max_iterations" => max_iterations,
    "max_evaluations" => max_evaluations,
    "evaluation_budget" => evaluation_ledger,
    "retain_populations" => retain_populations,
    "history" => history,
});

value_record!(AntColonyIteration {
    starting_population,
    rank_probabilities,
    center_indices,
    directions,
    standard_deviations,
    trials,
    trial_objectives,
    trial_constraint_excess,
    trial_evaluations,
});
