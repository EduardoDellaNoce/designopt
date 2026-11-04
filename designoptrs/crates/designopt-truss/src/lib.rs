//! Native sparse analysis of pin-jointed, linear elastic trusses.
//!
//! Coordinates, forces, and material properties use consistent engineering units.
//! Each design occupies one array row in the parametric models.

#![doc = include_str!("../README.md")]

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod analysis;
mod models;

pub use analysis::*;
pub use models::*;
