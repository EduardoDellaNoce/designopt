//! Owned native population records. Fields and optional evidence come directly from native results.
use super::support::*;
use crate::Value;
use designopt_point::population::*;
/// Declare a result record whose `status` has the public name, and whose `solver_status` keeps the detail.
macro_rules! population_result_record {
    ($(@ $i:ident)? $ty:ty { $($field:ident),* $(,)? } $(; $method:ident())?) => {
        impl $(<$i: ToValue>)? ToValue for $ty {
            fn value(&self) -> Value {
                Value::Record(vec![
                    $((stringify!($field).into(), self.$field.value()),)*
                    $((stringify!($method).into(), self.$method().value()),)?
                    ("status".into(), self.public_status().as_str().value()),
                ])
            }
        }
    };
}
evidence_record!(ScalarPopulation);
evidence_record!(DifferentialEvolutionAdaptation);
value_record!(PopulationIteration {
    iteration,
    point,
    objective_value,
    evaluations,
    invalid_evaluations,
    elapsed_seconds,
    population,
    details
});
value_name!(CmaRegime);
value_record!(CovarianceMatrixAdaptationRun {
    regime,
    population_size,
    initial_step_size,
    status,
    best_value,
    evaluations,
    n_iterations
});
population_result_record!(PopulationResult {
    restart_summaries,
    solver_status,
    counts,
    planned_initial_population,
    qualification_available,
    point,
    objective_value,
    success,
    feasible,
    n_iterations,
    evaluations,
    invalid_evaluations,
    elapsed_seconds,
    initial_population,
    final_population,
    history,
    initial_rng_state
});
evidence_record!(MultiobjectivePopulation);
evidence_record!(ParetoIteration);
population_result_record!(ParetoResult {
    solver_status,
    counts,
    planned_initial_population,
    qualification_available,
    pareto_designs,
    pareto_objectives,
    objective_count,
    success,
    feasible,
    n_iterations,
    evaluations,
    invalid_evaluations,
    elapsed_seconds,
    initial_population,
    final_population,
    history,
    final_hypervolume,
    hypervolume_target,
    initial_rng_state
}; budget_exhausted());
value_record!(FeasiblePopulationCandidate {
    point,
    objective_value,
    objective_skipped,
    residuals,
    domain_feasible,
    physically_feasible,
    raw_violation,
    violation,
    merit,
    evaluation
});
value_record!(FeasiblePopulationIteration {
    iteration,
    best_feasible,
    best_violation,
    best_infeasible,
    best_objective,
    best_merit,
    counts,
    invalid_objectives,
    population_spread_satisfied,
    all_physical_feasible,
    population,
    evaluation,
    details,
    elapsed_seconds
});
population_result_record!(FeasiblePopulationResult {
    restart_summaries,
    solver_status,
    planned_initial_population,
    qualification_available,
    point,
    objective_value,
    feasible,
    success,
    best_feasible,
    best_violation,
    best_infeasible,
    best_objective,
    counts,
    invalid_objectives,
    reused_evaluations,
    n_iterations,
    population_spread_satisfied,
    all_physical_feasible,
    bounds,
    integer_variables,
    constraint_tolerances,
    integer_projection,
    outside_points,
    initial_population,
    final_population,
    history,
    elapsed_seconds,
    constraint_violation,
    best_merit,
    final_evaluation,
    initial_rng_state
});
evidence_record!(FeasibleParetoCandidate, residuals);
evidence_record!(FeasibleParetoIteration, archive, population, offspring);
population_result_record!(@ I FeasibleParetoResult<I> {
    verify_final_archive,
    planned_initial_population,
    qualification_available,
    archive,
    observed_archive,
    archive_verification_complete,
    verification_rejections,
    feasible,
    success,
    solver_status,
    objective_count,
    counts,
    invalid_objectives,
    reused_evaluations,
    best_violation,
    best_infeasible,
    n_iterations,
    bounds,
    integer_variables,
    constraint_tolerances,
    integer_projection,
    violation_ties,
    initial_population,
    final_population,
    history,
    elapsed_seconds,
    final_hypervolume,
    hypervolume_target,
    constraint_violation,
    initial_rng_state
}; budget_exhausted());
value_name!(PopulationStop, FeasiblePopulationStop);

evidence_record!(designopt_point::constrained::ConstraintTolerances);

impl ToValue for PopulationDetails {
    /// Copy every variant's actual retained fields, including observation reuse and coordinate decisions.
    fn value(&self) -> Value {
        macro_rules! details { ($kind:literal; $($field:ident),*) => { Value::Record(vec![
            ("kind".into(), $kind.value()), $((stringify!($field).into(), $field.value())),*
        ]) }; }
        fn tagged(kind: &str, record: &impl ToValue) -> Value {
            let Value::Record(mut fields) = record.value() else {
                unreachable!("population details are records")
            };
            fields.insert(0, ("kind".into(), kind.value()));
            Value::Record(fields)
        }
        match self {
            Self::ControlledRandomSearch(record) => {
                tagged("controlled-random-search", record.as_ref())
            }
            Self::Esch(record) => tagged("esch", record.as_ref()),
            Self::StochasticRankingEvolutionStrategy(record) => {
                tagged("stochastic-ranking-evolution-strategy", record.as_ref())
            }
            Self::NaturalEvolutionStrategy(record) => {
                tagged("natural-evolution-strategy", record.as_ref())
            }
            Self::ArtificialBeeColony(record) => tagged("artificial-bee-colony", record.as_ref()),
            Self::AntColony(record) => tagged("ant-colony", record.as_ref()),
            Self::DifferentialEvolution {
                starting_population,
                donor_indices,
                strategy_indices,
                starting_best_index,
                adaptation,
                base_vectors,
                difference_vectors,
                donors,
                trials,
                trial_evaluations,
                donor_coordinates,
                recombination_factors,
                forced_coordinates,
                accepted,
            } => {
                let donor_indices: Vec<_> = donor_indices
                    .rows()
                    .into_iter()
                    .map(|row| row.to_vec())
                    .collect();
                details!("differential-evolution"; starting_population, donor_indices, strategy_indices, starting_best_index, adaptation, base_vectors, difference_vectors, donors, trials, trial_evaluations, donor_coordinates, recombination_factors, forced_coordinates, accepted)
            }
            Self::ParticleSwarm {
                starting_population,
                velocities,
                starting_personal_best,
                starting_global_best,
                personal_best,
                improved,
            } => {
                details!("particle-swarm"; starting_population, velocities, starting_personal_best, starting_global_best, personal_best, improved)
            }
            Self::Genetic {
                starting_population,
                fitness,
                parent_indices,
                offspring,
                candidates,
                crossed,
                crossover_factors,
                mutated,
                mutation_factors,
                evaluation_is_reused,
                accepted,
                ages,
            } => {
                details!("genetic-algorithm"; starting_population, fitness, parent_indices, offspring, candidates, crossed, crossover_factors, mutated, mutation_factors, evaluation_is_reused, accepted, ages)
            }
            Self::CovarianceMatrixAdaptation {
                free_indices,
                starting_mean,
                mean,
                starting_covariance,
                covariance,
                starting_step_size,
                step_size,
                covariance_path,
                step_size_path,
                selected_indices,
                recombination_weights,
            } => {
                details!("covariance-matrix-adaptation"; free_indices, starting_mean, mean, starting_covariance, covariance,
                    starting_step_size, step_size, covariance_path, step_size_path, selected_indices, recombination_weights)
            }
        }
    }
}

impl ToValue for PopulationConvergenceState<'_> {
    /// Copy current and previous populations and optima. Missing previous observations remain None.
    fn value(&self) -> Value {
        Value::Record(vec![
            ("iteration".into(), self.iteration.value()),
            ("population".into(), self.population.value()),
            (
                "population_previous".into(),
                self.population_previous.value(),
            ),
            ("optimum".into(), self.optimum.value()),
            ("optimum_previous".into(), self.optimum_previous.value()),
            ("counts".into(), self.counts.value()),
        ])
    }
}
