//! Native point optimization bindings. Inputs and callback arguments own their data.
//!
//! Numerical algorithms remain in `designopt-point`. Result records retain native
//! termination, unavailable evidence, callback counts, and optional diagnostics.

#[macro_use]
mod support;
mod bayesian;
mod constrained;
mod constrained_callbacks;
mod gradient;
#[path = "point.rs"]
mod limited_memory_bfgs;
mod line_search;
mod local_methods;
mod merit;
mod pattern;
mod pattern_constraints;
mod point_bounds;
mod population;
mod population_domain;
mod population_extra;
mod population_operators;
mod population_records;
mod programming;
mod programming_callbacks;
mod workflow;

use crate::Registry;

/// Register implemented point operations and native objects in the supplied registry.
pub(crate) fn register(registry: &mut Registry) {
    point_bounds::register(registry);
    limited_memory_bfgs::register(registry);
    pattern::register(registry);
    pattern_constraints::register(registry);
    line_search::register(registry);
    gradient::register(registry);
    local_methods::register(registry);
    programming::register(registry);
    programming_callbacks::register(registry);
    constrained::register(registry);
    constrained_callbacks::register(registry);
    bayesian::register(registry);
    population::register(registry);
    population_domain::register(registry);
    population_extra::register(registry);
    population_operators::register(registry);
    workflow::register(registry);
}
