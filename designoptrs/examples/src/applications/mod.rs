//! Native engineering models with explicit units, a bundled quadrotor component catalogue, and
//! caller-supplied component boundaries. The UAV lessons of this crate use them.

#![doc = include_str!("../../quadrotor_applications.md")]

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod catalogue;
mod catalogue_io;
mod quadrotor;

pub use catalogue::*;
pub use catalogue_io::*;
pub use quadrotor::*;
