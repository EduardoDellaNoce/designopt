//! Optional Python bindings for native DesignOptRs algorithms.
//!
//! Enable the `python` feature to build the extension. Numerical crates do not
//! depend on this crate, Python, or NumPy. Inputs are copied before callbacks.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(feature = "python")]
mod bindings;
