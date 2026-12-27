//! Bind decomposition evolution and its per-child neighborhood decisions.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::strength_pareto_evolution;
use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, Registry, Value};
use designopt_point::population::{
    DecompositionEvolutionIteration, DecompositionEvolutionOptions, DecompositionScalarization,
    DecompositionVariation, decomposition_evolution,
};

impl FromValue for DecompositionScalarization {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "scalarization",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

impl FromValue for DecompositionVariation {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "variation",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

option_alias_record!(DecompositionEvolutionOptions, "decomposition evolution" {
    "population_size" => population_size,
    "weights" => weights,
    "neighborhood_size" => neighborhood_size,
    "neighborhood_probability" => neighborhood_probability,
    "max_replacements" => max_replacements,
    "scalarization" => scalarization,
    "boundary_penalty" => boundary_penalty,
    "variation" => variation,
    "differential_weight" => differential_weight,
    "mutation_rate" => mutation_rate,
    "mutation_index" => mutation_index,
    "max_iterations" => max_iterations,
    "max_evaluations" => max_evaluations,
    "evaluation_budget" => evaluation_ledger,
    "archive_size_limit" => archive_size_limit,
    "history" => history,
});

impl ToValue for DecompositionEvolutionIteration {
    /// Signed rows preserve the -1 padding that an unsigned index array cannot represent.
    fn value(&self) -> Value {
        let mut record = crate::ops::evidence::to_value_replacing(
            self,
            &["population", "archive", "offspring", "replacements"],
        )
        .expect("supported decomposition evidence");
        if let Value::Record(entries) = &mut record {
            for (name, value) in entries {
                *value = match name.as_str() {
                    "population" => self.population.value(),
                    "archive" => self.archive.value(),
                    "offspring" => self.offspring.value(),
                    "replacements" => self.replacements.as_ref().map_or(Value::None, |matrix| {
                        Value::List(
                            matrix
                                .rows()
                                .into_iter()
                                .map(|row| {
                                    Value::List(row.iter().copied().map(Value::Int).collect())
                                })
                                .collect(),
                        )
                    }),
                    _ => continue,
                };
            }
        }
        record
    }
}

/// Register the standalone multiobjective search with the shared domain callbacks.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "decomposition_evolution",
        strength_pareto_evolution::PARAMETERS,
        "Minimize finite objective vectors in a box by decomposition. Supply one weights row per population slot and one column per objective. Omit weights to generate simplex directions. The default uses Tchebycheff scores and crossover. Each child can replace only nearby slots after the ideal point updates. With vectorized=True callbacks receive matrices with one design per row. Progress and history report parent indices and signed replacement rows with -1 for unused entries. The archive reports nondominance only among its members. Tradeoff: skipping final verification saves constraint rows but leaves the archive unchecked.",
        solve,
    );
}

fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let settings = options::<DecompositionEvolutionOptions>(args)?;
    strength_pareto_evolution::solve(
        args,
        context,
        "decomposition-evolution",
        &settings,
        decomposition_evolution,
    )
}
