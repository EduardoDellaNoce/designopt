//! Point family handlers. Inputs and callback arguments are owned copies.

#[macro_use]
mod support;
mod bayesian;
mod benchmarks;
mod broyden;
mod constrained;
mod constrained_callbacks;
mod equations;
mod factorization;
mod gradient;
mod implicit_filtering;
#[path = "point.rs"]
mod limited_memory_bfgs;
mod line_search;
mod linear_least_squares;
mod local_methods;
mod merit;
mod multiobjective;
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
mod spectral_projected_gradient;
mod stochastic_gradient;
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
    workflow::register(registry);
}
