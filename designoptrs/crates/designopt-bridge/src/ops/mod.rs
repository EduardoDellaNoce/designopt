//! The handlers of the operation families.
//!
//! The families are foundation, core, point, solution space optimization (SSO) and regions,
//! surrogates, and truss. Their modules are private. [`Registry::standard`] registers every
//! family, and [`Registry::describe`] lists the operations and classes.

pub(crate) mod core;
pub(crate) mod evidence;
pub(crate) mod foundation;
pub(crate) mod metadata;
pub(crate) mod point;
pub(crate) mod sso_regions;
pub(crate) mod surrogate;
pub(crate) mod truss;

use crate::Registry;

/// Register the handlers of every family in a fixed order. A repeated name fails during registration.
pub(crate) fn register(registry: &mut Registry) {
    foundation::register(registry);
    core::register(registry);
    point::register(registry);
    sso_regions::register(registry);
    surrogate::register(registry);
    truss::register(registry);
}
