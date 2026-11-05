//! DesignOptRs C ABI version 1.
//!
//! The safe bridge owns all numerical methods. Only `ffi` reads host pointers.
//! The C header defines pointer validity, ownership, and owner-thread rules.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

#[allow(unsafe_code)]
pub mod ffi;
