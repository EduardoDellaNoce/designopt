//! Native engineering models with explicit units, a bundled quadrotor component catalogue, and
//! caller-supplied component boundaries.

#![doc = include_str!("../README.md")]

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod catalogue;
mod quadrotor;

#[cfg(feature = "catalogue-io")]
mod catalogue_io;

pub use catalogue::*;
#[cfg(feature = "catalogue-io")]
pub use catalogue_io::*;
pub use quadrotor::*;
