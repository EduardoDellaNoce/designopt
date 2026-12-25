//! Strength Pareto evolution and the common callback boundary for vector evolution methods.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, Param, ParamKind as K, Registry, Value};
use designopt_point::population::{
    FeasibleParetoResult, ParetoProblem, StrengthParetoEvolutionIteration,
    StrengthParetoEvolutionOptions, strength_pareto_evolution,
};
use ndarray::{Array2, ArrayView2};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

option_alias_record!(StrengthParetoEvolutionOptions, "strength-pareto-evolution" {
    "population_size" => population_size,
    "archive_size" => archive_size,
    "max_iterations" => max_iterations,
    "max_evaluations" => max_evaluations,
    "evaluation_budget" => evaluation_ledger,
    "crossover_rate" => crossover_rate,
    "mutation_rate" => mutation_rate,
    "mutation_scale" => mutation_scale,
    "retain_pool" => retain_pool,
    "history" => history,
});
evidence_record!(
    StrengthParetoEvolutionIteration,
    archive,
    population,
    offspring,
    pool
);

/// Each method takes a vector objective and the same finite mixed domain.
pub(super) const PARAMETERS: &[Param] = &[
    p("objective", K::Callback),
    p("bounds", K::Object),
    k("initial", K::Any, "None"),
    k("constraints", K::Any, "None"),
    k("nonfinite_policy", K::Text, "error"),
    k("inequality_tolerances", K::Any, "None"),
    k("equality_tolerances", K::Any, "None"),
    k("integer_variables", K::Any, "None"),
    k("seed", K::UInt, "0"),
    k("options", K::Any, "None"),
    k("verify_final_archive", K::Bool, "True"),
    k("progress", K::Any, "None"),
    k("vectorized", K::Bool, "False"),
];

type EvolutionSolver<O, I> = for<'a> fn(
    &mut ParetoProblem<'_, '_>,
    Option<ArrayView2<'_, f64>>,
    &mut ChaCha8Rng,
    &O,
    Option<&mut (dyn FnMut(&I) -> bool + 'a)>,
) -> designopt_core::Result<FeasibleParetoResult<I>>;

/// Preserve callback failures, including an exception from a progress observer.
pub(super) fn solve<O, I: ToValue>(
    args: &Args,
    context: &mut CallContext,
    method: &str,
    settings: &O,
    solver: EvolutionSolver<O, I>,
) -> BridgeResult<Value> {
    let bounds = design_box(args.required("bounds")?)?;
    let initial = optional::<Array2<f64>>(args, "initial")?;
    let rows = vectorized(args)?;
    let callbacks = Callbacks::new(context);
    let mut objective = HostMultiObjective {
        callbacks: &callbacks,
        callback: args.callback("objective")?,
        vectorized: rows,
    };
    let mut residual = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?
        .map(|callback| HostConstraints {
            callbacks: &callbacks,
            callback,
            vectorized: rows,
        });
    let mut nonlinear = if let Some(residual) = residual.as_mut() {
        Some(super::constrained::nonlinear_constraints(args, residual)?)
    } else {
        super::constrained::reject_unused_tolerances(args)?;
        if let Some(policy) = args.optional("nonfinite_policy")
            && !matches!(policy.as_text()?, "error" | "reject")
        {
            return Err(BridgeError::invalid(
                "nonfinite_policy must be error or reject",
            ));
        }
        None
    };
    let mut problem = ParetoProblem::new(&mut objective, &bounds);
    problem.constraints = nonlinear.as_mut();
    problem.integer_variables = optional(args, "integer_variables")?.unwrap_or_default();
    problem.verify_final_archive = optional(args, "verify_final_archive")?.unwrap_or(true);
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let mut observer =
        |record: &I| callbacks.observe(progress.expect("supplied progress"), record.value());
    let seed = optional(args, "seed")?.unwrap_or(0);
    let result = solver(
        &mut problem,
        initial.as_ref().map(|plan| plan.view()),
        &mut ChaCha8Rng::seed_from_u64(seed),
        settings,
        if progress.is_some() {
            Some(&mut observer)
        } else {
            None
        },
    );
    Ok(super::population::result(
        callbacks.finish(result)?.value(),
        method,
        seed,
    ))
}

/// Expose the mating archive separately from the reported tradeoffs.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "strength_pareto_evolution",
        PARAMETERS,
        "Approximate a feasible front by strength Pareto evolution (SPEA2). Supply two or more minimized objectives per design. With vectorized=True, callbacks receive design rows and return one objective vector or constraint reply per row. Set options.archive_size for the number of mating parents and options.retain_pool for complete observations in each record. final_population holds the mating parents. archive reports distinct feasible nondominated observations. Skipping verification saves constraint calls but loses the independent archive check.",
        |args, context| {
            solve(
                args,
                context,
                "strength-pareto-evolution",
                &options::<StrengthParetoEvolutionOptions>(args)?,
                strength_pareto_evolution,
            )
        },
    );
}
