//! Inspect two-variable sections using Rust evaluators or named stored observations.
//! Hidden coordinates stay inside the selected solution box, through sampling or stored-row selection.
//! Finite samples do not certify the continuous box or establish global optimality.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// The Matplotlib color names and the default cycle, generated for the color reader.
mod color_names;
// The color text rules of the workbook reader, shared with DesignOptPy.
mod colors;
mod diagnostics;
mod digest;
// The display options of the native window: the portable plotting keys of the workbook.
mod display;
mod domain;
mod evaluator;
mod export;
mod inputs;
mod jobs;
mod projection;
mod relabel;
mod reuse;
mod sampling;
mod session;
mod stored;
mod wire;
pub mod workbook;

pub mod demo;
#[cfg(feature = "gui")]
pub mod gui;

pub use diagnostics::read_diagnostic_archive;
pub use digest::ObservationDigest;
pub use display::*;
pub use domain::*;
pub use evaluator::*;
pub use export::projection_style;
#[cfg(feature = "gui")]
pub(crate) use export::{INFEASIBLE_COLOR, REJECTED_COLOR, SampleLayer, VALID_COLOR};
pub use inputs::{ConfigurationStatus, InputProvider, InputSnapshot};
pub use jobs::*;
pub use projection::*;
pub use relabel::*;
pub use reuse::*;
pub use sampling::*;
pub use session::*;
pub use stored::*;

/// A configuration, numerical, worker, freshness, or file failure.
#[derive(Debug, thiserror::Error)]
pub enum XRayError {
    /// A core numerical contract or evaluator failed.
    #[error(transparent)]
    Core(#[from] designopt_core::DesignOptError),
    /// A complete configuration or serialized record is invalid.
    #[error("invalid X-Ray input: {0}")]
    InvalidInput(String),
    /// A cooperative check observed cancellation. No partial result is committed.
    #[error("X-Ray calculation cancelled")]
    Cancelled,
    /// A cooperative check observed the elapsed-time limit.
    #[error(
        "X-Ray cooperative deadline exceeded; running model calls and solver stages cannot be interrupted"
    )]
    DeadlineExceeded,
    /// The live configuration differs from the producing configuration.
    #[error("X-Ray result belongs to different or changed inputs")]
    StaleResult,
    /// A worker panicked, disconnected, or was already busy.
    #[error("X-Ray worker failure: {0}")]
    Worker(String),
    /// An input/output operation failed.
    #[error("X-Ray input/output failure: {0}")]
    Io(String),
}

/// Return a complete value or a typed X-Ray failure.
pub type Result<T> = std::result::Result<T, XRayError>;
