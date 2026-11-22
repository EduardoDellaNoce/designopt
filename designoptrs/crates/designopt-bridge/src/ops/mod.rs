//! Fixed family routes. Each owner supplies only its own family directory.
//!
//! Missing family files are an integration prerequisite, not unsupported operation stubs.

pub(crate) mod core;
pub(crate) mod evidence;
pub(crate) mod foundation;
pub(crate) mod metadata;
pub(crate) mod point;
pub(crate) mod sso_regions;
pub(crate) mod surrogate;
pub(crate) mod truss;

use crate::Registry;

/// Register actual native handlers in a fixed order. Duplicate names fail during registration.
pub(crate) fn register(registry: &mut Registry) {
    foundation::register(registry);
    core::register(registry);
    point::register(registry);
    sso_regions::register(registry);
    surrogate::register(registry);
    truss::register(registry);
}
