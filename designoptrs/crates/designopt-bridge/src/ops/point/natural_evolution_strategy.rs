//! Convert natural evolution strategy controls and Gaussian distribution evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, Value};
use designopt_point::population::{
    NaturalEvolutionCovariance, NaturalEvolutionStrategyIteration, NaturalEvolutionStrategyOptions,
};

named_enum!(NaturalEvolutionCovariance { "full" => Full, "separable" => Separable });
option_alias_record!(NaturalEvolutionStrategyOptions, "natural-evolution-strategy" {
    "covariance" => covariance,
    "initial_step_size" => initial_step_size,
    "population_size" => population_size,
    "max_iterations" => max_iterations,
    "max_evaluations" => max_evaluations,
    "evaluation_budget" => evaluation_ledger,
    "invalid_objective" => invalid_objective,
    "retain_populations" => retain_populations,
    "history" => history,
});
value_record!(NaturalEvolutionStrategyIteration {
    free_indices,
    natural_samples,
    utilities,
    starting_mean,
    mean,
    starting_step_size,
    step_size,
    starting_shape_factor,
    shape_factor,
});
