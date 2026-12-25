//! Bind the single-child hypervolume selection rule to host callbacks.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::strength_pareto_evolution;
use super::support::*;
use crate::{Args, BridgeResult, CallContext, Registry, Value};
use designopt_point::population::{
    HypervolumeEvolutionIteration, HypervolumeEvolutionOptions, hypervolume_evolution,
};

option_alias_record!(HypervolumeEvolutionOptions, "hypervolume evolution" {
    "population_size" => population_size,
    "max_iterations" => max_iterations,
    "max_evaluations" => max_evaluations,
    "evaluation_budget" => evaluation_ledger,
    "hypervolume_reference_point" => hypervolume_reference_point,
    "monte_carlo_samples" => monte_carlo_samples,
    "crossover_rate" => crossover_rate,
    "mutation_rate" => mutation_rate,
    "crossover_index" => crossover_index,
    "mutation_index" => mutation_index,
    "retain_populations" => retain_populations,
    "history" => history,
});

evidence_record!(
    HypervolumeEvolutionIteration,
    population,
    archive,
    offspring
);

/// Evaluate and verify the survivor archive through the shared Pareto callback adapters.
fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let settings = options::<HypervolumeEvolutionOptions>(args)?;
    strength_pareto_evolution::solve(
        args,
        context,
        "hypervolume-evolution",
        &settings,
        hypervolume_evolution,
    )
}

/// Register hypervolume evolution as a standalone multiobjective method.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "hypervolume_evolution",
        strength_pareto_evolution::PARAMETERS,
        "Minimize finite objective vectors in a box. Add one child per generation. Compare exclusive hypervolume only in the worst front. A fixed hypervolume_reference_point overrides protection of the two extremes. Exact geometry is the default. Tradeoff: a positive monte_carlo_samples count can reduce cost but change the survivors. The progress record includes the child, deletion indices, contributions and reference. With vectorized=True callbacks receive matrices with one design per row. The result reports the survivor archive, verification evidence and callback counts. Nondominance applies only within the observed population.",
        solve,
    );
}
