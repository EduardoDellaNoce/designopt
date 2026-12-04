//! Optional Python bindings for native DesignOptRs algorithms.
//!
//! Enable the `python` feature to build the extension. Numerical crates do not
//! depend on this crate, Python, or NumPy. Inputs are copied before callbacks.
//!
//! The bindings hold no numerical method. They convert NumPy and Python values, call the native crates, and
//! convert the results. The numerical crates check every input domain.
//!
//! - Ownership: inputs are copied into native storage, and result records own their arrays. A callback cannot
//!   change retained algorithm state through a shared NumPy buffer.
//! - Interpreter: callback adapters stay attached to Python. A few calls without callbacks release the
//!   interpreter lock while they compute (`Python::detach`); their results do not change.
//! - Errors: native errors become Python exceptions. The first Python callback exception is kept and raised
//!   again unchanged.
//! - Threads: a live Python region or model provider stays on its creating thread. A native region with a Python
//!   provider can move to another thread, but a query there fails without a Python call. No binding asserts
//!   `Send` or `Sync` with `unsafe` code.
//! - Shared policy: scoring and SSO policy names, constrained callback applicability, and named evaluation counters
//!   come from the native types that `designopt-bridge` also uses. NumPy coercion, generator probes, opaque
//!   metadata identity, and callback exceptions stay in this adapter; no generic bridge value tree is inserted.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(feature = "python")]
mod bindings;
