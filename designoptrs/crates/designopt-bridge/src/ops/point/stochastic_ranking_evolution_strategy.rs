//! Read stochastic ranking controls and preserve the native parent and offspring evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::population::population_options;
use super::support::{FromValue, ToValue};
use crate::{Args, BridgeError, BridgeResult, Value};
use designopt_point::population::{
    StochasticRankingEvolutionStrategyIteration, StochasticRankingEvolutionStrategyOptions,
    StochasticRankingVariant,
};

named_enum!(StochasticRankingVariant { "isres" => Isres, "sres" => Sres });

impl FromValue for StochasticRankingEvolutionStrategyOptions {
    /// Apply partial population controls to this strategy's defaults.
    fn read(value: &Value) -> BridgeResult<Self> {
        let mut options = Self::default();
        for (name, value) in Args::options(
            value,
            "stochastic ranking",
            &[
                "population",
                "variant",
                "parent_count",
                "objective_probability",
            ],
        )? {
            match name.as_str() {
                "population" => population_options(value, &mut options.population)?,
                "variant" => options.variant = StochasticRankingVariant::read(value)?,
                "parent_count" => options.parent_count = Option::<usize>::read(value)?,
                "objective_probability" => options.objective_probability = f64::read(value)?,
                _ => unreachable!("validated stochastic ranking option"),
            }
        }
        options.validate()?;
        Ok(options)
    }
}

value_record!(StochasticRankingEvolutionStrategyIteration {
    starting_population,
    selected_indices,
    step_sizes,
    ranking_violation
});
