//! Solution space optimization (SSO), region, and product-family handlers. Arrays hold one sample per row.

mod batch;
mod component_strategies;
mod components;
mod dynamic_regions;
mod error_details;
mod evaluators;
mod family;
mod family_execution;
mod point_hull;
mod regions;
mod shared;
mod sso;

use crate::Registry;

pub(crate) use evaluators::compensation_diagnostics_value;

/// Register the native operations and classes.
pub(crate) fn register(registry: &mut Registry) {
    regions::register(registry);
    point_hull::register(registry);
    dynamic_regions::register(registry);
    sso::register(registry);
    components::register(registry);
    component_strategies::register(registry);
    evaluators::register(registry);
    family::register(registry);
    batch::register(registry);
}
