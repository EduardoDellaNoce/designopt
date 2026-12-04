//! C interface of DesignOptRs: C ABI (application binary interface) version 1.0.
//!
//! The crate adapts the operation registry of [`designopt_bridge`] to C99. It holds no numerical
//! method: every operation runs in the bridge, and only the [`ffi`] module reads host pointers.
//! The header `include/designopt.h` is the contract for C callers. It defines pointer validity,
//! ownership, owner threads, and the callback protocol. The [`ffi`] module explains how the
//! exports keep that contract.
#![deny(unsafe_code)]
#![deny(clippy::undocumented_unsafe_blocks)]

#[allow(unsafe_code)]
pub mod ffi;
