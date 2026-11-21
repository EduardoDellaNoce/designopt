//! Native solution-space optimization, regions, and product-family workflows.
//!
//! All numerical decisions remain in designopt-sso and designopt-regions.
//! Arrays contain row-major, sample-major data. Handles stay on their owner thread.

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

/// Register implemented native operations and classes. No unsupported handler enters this inventory.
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
