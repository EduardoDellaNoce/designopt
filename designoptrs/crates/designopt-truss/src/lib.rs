//! Native sparse analysis of pin-jointed, linear elastic trusses.
//!
//! Coordinates, forces, and material properties use consistent engineering units.
//! Each design occupies one array row in the parametric models.
//! The tube models expose their section formulas and can add a local (thin-shell) buckling ratio.
//! The topology catalogues provide named truss geometries with the starts, design spaces, and
//! settings of the truss teaching studies.

#![doc = include_str!("../README.md")]

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod analysis;
mod models;
mod topologies;

pub use analysis::*;
pub use models::*;
pub use topologies::*;
