//! Solution space optimization: approximate regions of good and physically feasible designs from samples.
//!
//! A solution space is a region of the design domain in which every design should be valid. This crate
//! estimates such regions from evaluated samples. Finite samples do not certify validity at unsampled
//! designs; [`purity`] estimates the fraction of valid designs in a result.
//!
//! - [`optimize_box`] grows and trims one axis-aligned box.
//! - [`components`] builds a product of lower-dimensional component regions.
//! - [`family`] groups product variants and optimizes the component designs that they share.
//! - [`evaluation`] holds evaluator adapters: compensation in the B-space, multiple fidelities, and prediction.
//! - [`batch`] runs repeated cases with common random numbers and compares their results.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod evaluation;
mod models;
mod trimming;
mod workflow;

pub mod batch;
pub mod component_strategies;
pub mod components;
pub mod family;
pub mod purity;

pub use purity::{
    PurityRegion, SolutionSpacePurityEstimate, estimate_solution_space_purity,
    estimate_solution_space_purity_with_sampling,
};

pub use models::*;
pub use trimming::{
    PARALLEL_BOX_WORK, SyncBoxMeasure, box_measure_minimum_length,
    box_measure_minimum_length_with_weights, box_measure_volume, box_measure_volume_with_reference,
    box_measure_volume_with_weights, leanness_bounding_box, make_box_lean, trim_box,
    trim_box_until, trim_box_with_measure, trim_box_with_sync_measure, trimming_bounding_box,
    trimming_order, trimming_order_with,
};
pub use workflow::{
    growth_rate_multiplier, label_evaluation, label_evaluation_with_callbacks,
    label_evaluation_with_policy, optimize_box, optimize_box_seeded, optimize_box_with,
};
