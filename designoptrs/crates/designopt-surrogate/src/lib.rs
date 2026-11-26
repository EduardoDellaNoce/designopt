//! Native response approximation and sequential learning.
//!
//! Matrices use one design or response per row. All numerical values use `f64`.
//! Fit methods remove paired rows containing nonfinite values. Prediction requires finite inputs.
//! Models retain their last successful fit when replacement fitting fails.
//!
//! Unavailable uncertainty is `None`. Zero standard deviation means available, deterministic uncertainty.

#![doc = include_str!("../README.md")]

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod acquisition;
mod bayesian_workflow;
// Boundary-band selection of the training designs near a requirement limit for a local refit (P36).
mod boundary_band;
mod classification;
mod classifier_learning;
mod classifier_workflow;
mod dual_certificate;
mod gaussian_optimizer;
mod gaussian_process;
mod kernel_ridge;
mod learning;
mod learning_controls;
mod linalg;
mod mapping_learning;
mod metrics;
mod neural;
mod nonlinear;
mod optimal_sampling;
mod protocol;
mod radial_basis;
mod random_feature_kernel;
mod regional_pool;
mod regression;
mod regression_factory;
mod sampling;
mod sampling_optimizer;
mod scheduled_learning;
mod stepwise_linear;
mod support_vector_regression;
mod svm;
mod top_down_presets;
mod trees;
mod uncertainty_validation;
mod validation;

pub use acquisition::*;
pub use bayesian_workflow::*;
pub use boundary_band::*;
pub use classification::*;
pub use classifier_learning::*;
pub use classifier_workflow::*;
pub use designopt_core::{DesignOptError, Result};
pub use gaussian_optimizer::*;
pub use gaussian_process::*;
pub use kernel_ridge::*;
pub use learning::*;
pub use learning_controls::*;
pub use mapping_learning::*;
pub use metrics::*;
pub use neural::*;
pub use nonlinear::*;
pub use optimal_sampling::*;
pub use protocol::*;
pub use radial_basis::*;
pub use random_feature_kernel::*;
pub use regional_pool::*;
pub use regression::*;
pub use regression_factory::*;
pub use sampling::*;
pub use sampling_optimizer::*;
pub use scheduled_learning::*;
pub use stepwise_linear::*;
pub use support_vector_regression::*;
pub use svm::*;
pub use top_down_presets::*;
pub use trees::*;
pub use uncertainty_validation::*;
pub use validation::*;
