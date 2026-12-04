//! Python bindings of the native DesignOptRs algorithms: the `designoptrs._native` extension module.
//!
//! Enable the `python` feature to build the extension. The numerical crates do not
//! depend on this crate, Python, or NumPy.
//!
//! The bindings hold no numerical method. They convert NumPy and Python values, call the native crates, and
//! convert the results. The numerical crates check every input domain. The `designoptrs._native` module
//! docstring states the copy, error, and name-matching rules that Python users see.
//!
//! - Ownership: a callback cannot change retained algorithm state through a shared NumPy buffer, because the
//!   inputs are copied.
//! - Interpreter: callback adapters stay attached to Python. Some calls without callbacks release the
//!   global interpreter lock (GIL) while they compute, so other Python threads can run. Their results do not
//!   change.
//! - Threads: a live Python region or model provider stays on its creating thread. A native region with a
//!   Python provider can move to another thread, but a query there fails without a Python call. No binding
//!   asserts `Send` or `Sync` with `unsafe` code.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[cfg(feature = "python")]
mod bindings;
