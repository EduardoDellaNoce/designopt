//! Point family handlers. Inputs and callback arguments are owned copies.

#[macro_use]
mod support;
mod ant_colony;
mod artificial_bee_colony;
mod basin_hopping;
mod bayesian;
mod benchmarks;
mod broyden;
mod constrained;
mod constrained_callbacks;
mod controlled_random_search;
mod decomposition_evolution;
mod dividing_rectangles;
mod equations;
mod factorization;
mod goal_attainment;
mod gradient;
mod hypervolume_evolution;
mod implicit_filtering;
#[path = "point.rs"]
mod limited_memory_bfgs;
mod line_search;
mod linear_least_squares;
mod local_methods;
mod local_run;
mod merit;
mod multiobjective;
mod multistart;
mod natural_evolution_strategy;
mod normal_boundary_intersection;
mod pattern;
mod pattern_constraints;
mod point_bounds;
mod population;
mod population_domain;
mod population_extra;
mod population_operators;
mod population_records;
mod powell_conjugate_directions;
mod programming;
mod programming_callbacks;
mod proximal_gradient;
mod scalarized_pareto_front;
mod simulated_annealing;
mod spectral_projected_gradient;
mod stochastic_gradient;
mod stochastic_ranking_evolution_strategy;
mod strength_pareto_evolution;
mod subplex;
mod truncated_newton;
mod workflow;

use crate::Registry;

/// Register the point operations and native objects in the supplied registry.
pub(crate) fn register(registry: &mut Registry) {
    point_bounds::register(registry);
    limited_memory_bfgs::register(registry);
    pattern::register(registry);
    pattern_constraints::register(registry);
    line_search::register(registry);
    factorization::register(registry);
    gradient::register(registry);
    local_methods::register(registry);
    equations::register(registry);
    broyden::register(registry);
    proximal_gradient::register(registry);
    powell_conjugate_directions::register(registry);
    subplex::register(registry);
    implicit_filtering::register(registry);
    truncated_newton::register(registry);
    spectral_projected_gradient::register(registry);
    linear_least_squares::register(registry);
    stochastic_gradient::register(registry);
    programming::register(registry);
    programming_callbacks::register(registry);
    constrained::register(registry);
    constrained_callbacks::register(registry);
    bayesian::register(registry);
    benchmarks::register(registry);
    population::register(registry);
    population_domain::register(registry);
    population_extra::register(registry);
    multiobjective::register(registry);
    population_operators::register(registry);
    dividing_rectangles::register(registry);
    simulated_annealing::register(registry);
    basin_hopping::register(registry);
    multistart::register(registry);
    strength_pareto_evolution::register(registry);
    decomposition_evolution::register(registry);
    hypervolume_evolution::register(registry);
    scalarized_pareto_front::register(registry);
    normal_boundary_intersection::register(registry);
    goal_attainment::register(registry);
    workflow::register(registry);
}
