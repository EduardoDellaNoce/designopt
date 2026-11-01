//! Owned native population records. Fields and optional evidence come directly from native results.
use super::support::*;
use crate::Value;
use designopt_point::population::*;
value_record!(ScalarPopulation { points, objectives });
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
value_record!(PopulationResult {
    solver_status,
    counts,
    planned_initial_population,
    qualification_available,
    point,
    objective_value,
    status,
    success,
    feasible,
    n_iterations,
    evaluations,
    invalid_evaluations,
    elapsed_seconds,
    initial_population,
    final_population,
    history
});
value_record!(MultiobjectivePopulation { points, objectives });
value_record!(ParetoIteration {
    iteration,
    evaluations,
    invalid_evaluations,
    front_change,
    stall_iterations,
    pareto_designs,
    pareto_objectives,
    population,
    selection_ranks,
    selection_crowding,
    elapsed_seconds
});
value_record!(ParetoResult {
    solver_status,
    counts,
    planned_initial_population,
    qualification_available,
    pareto_designs,
    pareto_objectives,
    objective_count,
    status,
    success,
    feasible,
    n_iterations,
    evaluations,
    invalid_evaluations,
    elapsed_seconds,
    initial_population,
    final_population,
    history
});
value_record!(FeasiblePopulationCandidate {
    point,
    objective_value,
    residuals,
    domain_feasible,
    physically_feasible,
    raw_violation,
    violation,
    violation_scale,
    scaled_violation
});
value_record!(FeasiblePopulationIteration {
    iteration,
    best_feasible,
    best_violation,
    best_infeasible,
    best_objective,
    counts,
    invalid_objectives,
    population_spread_satisfied,
    all_physical_feasible,
    population,
    details,
    elapsed_seconds
});
value_record!(FeasiblePopulationResult {
    solver_status,
    planned_initial_population,
    qualification_available,
    point,
    objective_value,
    feasible,
    success,
    status,
    best_feasible,
    best_violation,
    best_infeasible,
    best_objective,
    counts,
    invalid_objectives,
    n_iterations,
    population_spread_satisfied,
    all_physical_feasible,
    bounds,
    integer_variables,
    constraint_tolerances,
    violation_measure,
    integer_projection,
    outside_points,
    initial_population,
    final_population,
    history,
    elapsed_seconds
});
value_record!(FeasibleParetoCandidate {
    point,
    objectives,
    residuals,
    domain_feasible,
    physically_feasible,
    raw_violation,
    violation,
    violation_scale,
    scaled_violation
});
value_record!(FeasibleParetoIteration {
    iteration,
    counts,
    invalid_objectives,
    front_change,
    stall_iterations,
    archive,
    population,
    selection_ranks,
    selection_crowding,
    elapsed_seconds
});
value_record!(FeasibleParetoResult {
    planned_initial_population,
    qualification_available,
    archive,
    observed_archive,
    archive_verification_complete,
    verification_rejections,
    feasible,
    success,
    status,
    solver_status,
    objective_count,
    counts,
    invalid_objectives,
    best_violation,
    best_infeasible,
    n_iterations,
    bounds,
    integer_variables,
    constraint_tolerances,
    violation_measure,
    integer_projection,
    violation_ties,
    initial_population,
    final_population,
    history,
    elapsed_seconds
});
value_name!(PopulationStop, FeasiblePopulationStop);

value_record!(designopt_point::constrained::ConstraintTolerances {
    inequality,
    equality
});

impl ToValue for PopulationDetails {
    /// Copy every variant's actual retained fields, including observation reuse and coordinate decisions.
    fn value(&self) -> Value {
        macro_rules! details { ($kind:literal; $($field:ident),*) => { Value::Record(vec![
            ("kind".into(), $kind.value()), $((stringify!($field).into(), $field.value())),*
        ]) }; }
        match self {
            Self::DifferentialEvolution {
                starting_population,
                donor_indices,
                donors,
                trials,
                donor_coordinates,
                forced_coordinates,
                accepted,
            } => {
                details!("differential-evolution"; starting_population, donor_indices, donors, trials, donor_coordinates, forced_coordinates, accepted)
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
                mutated,
                evaluation_is_reused,
                accepted,
                ages,
            } => {
                details!("genetic-algorithm"; starting_population, fitness, parent_indices, offspring, candidates, crossed, mutated, evaluation_is_reused, accepted, ages)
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
