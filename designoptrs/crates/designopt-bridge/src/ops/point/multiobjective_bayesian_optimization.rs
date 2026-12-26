//! Bind the Bayesian tradeoff search and keep its fitted models available for prediction.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::strength_pareto_evolution;
use super::support::*;
use crate::{Args, BridgeError, BridgeResult, Registry, Value};
use designopt_point::bayesian::{GaussianProcess, SurrogateModel};
use designopt_point::multiobjective_bayesian_optimization::{
    MultiobjectiveBayesianAcquisition, MultiobjectiveBayesianIteration,
    MultiobjectiveBayesianOptions, MultiobjectiveBayesianResult,
    multiobjective_bayesian_optimization,
};
use std::rc::Rc;

impl FromValue for MultiobjectiveBayesianAcquisition {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "acquisition",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}
value_name!(MultiobjectiveBayesianAcquisition);

option_alias_record!(MultiobjectiveBayesianOptions, "multiobjective Bayesian optimization" {
    "acquisition" => acquisition,
    "initial_evaluations" => initial_evaluations,
    "trial_batch_size" => trial_batch_size,
    "max_iterations" => max_iterations,
    "max_evaluations" => max_evaluations,
    "evaluation_budget" => evaluation_ledger,
    "augmentation" => augmentation,
    "hypervolume_reference_point" => hypervolume_reference_point,
    "monte_carlo_samples" => monte_carlo_samples,
    "fit_hyperparameters" => fit_hyperparameters,
    "retain_surrogates" => retain_surrogates,
    "history_stride" => history_stride,
    "history_limit" => history_limit,
});

impl ToValue for GaussianProcess {
    fn value(&self) -> Value {
        let model: Rc<dyn SurrogateModel> = Rc::new(self.clone());
        model.value()
    }
}

value_record!(MultiobjectiveBayesianIteration {
    iteration,
    counts,
    elapsed_seconds,
    front_change,
    stall_iterations,
    offspring,
    offspring_objectives,
    population,
    population_objectives,
    population_violations,
    nondominated,
    pareto_designs,
    pareto_objectives,
    hypervolume,
    acquisition,
    weights,
    trial_points,
    predicted_improvement,
    surrogates,
    log_marginal_likelihoods,
    training_sample_count,
});

value_record!(MultiobjectiveBayesianResult {
    pareto_designs,
    pareto_objectives,
    status,
    solver_status,
    success,
    feasible,
    budget_exhausted,
    qualification_available,
    constraint_violation,
    message,
    n_iterations,
    counts,
    elapsed_seconds,
    history,
    final_population,
    final_population_objectives,
    final_population_constraints,
    initial_rng_state,
    hypervolume_reference_point,
    final_hypervolume,
    model_fits,
    acquisition_rows,
});

/// Register both acquisitions with the standard Pareto domain and callback interface.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "multiobjective_bayesian_optimization",
        strength_pareto_evolution::PARAMETERS,
        "Minimize at least two finite costs in a finite box. The default acquisition 'parego' models a new weighted score at each step. 'ehvi' maximizes expected hypervolume improvement. It uses exact planar integration and requires positive monte_carlo_samples above two objectives. Fewer samples can change the ranking. With vectorized=True callbacks receive one design per row. Constraints filter the archive, so objectives must accept infeasible designs. Progress receives each new observation. The result includes the feasible observed front, model diagnostics and callback counts. A denied final check leaves qualification unavailable. No stop certifies Pareto optimality.",
        |args, context| {
            strength_pareto_evolution::solve(
                args,
                context,
                "multiobjective-bayesian-optimization",
                &options::<MultiobjectiveBayesianOptions>(args)?,
                multiobjective_bayesian_optimization,
            )
        },
    );
}
