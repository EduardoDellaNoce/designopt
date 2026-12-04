//! Box X-Ray: see why a box of designs is, or is not, a solution space, one pair of variables at a time.
//!
//! # Principle
//!
//! Each design variable has a design-space interval and, inside it, a box interval. The box is a *solution space*
//! when every design in it is valid: good (it meets all performance requirements) and physically feasible.
//! A *projection* of a variable pair draws samples whose two *shown* coordinates span the design space and whose
//! other, *hidden* coordinates stay inside the box. Each sample is evaluated and labeled. A bad sample whose shown
//! coordinates lie inside the box rectangle is a design of the box that fails. A sample outside the rectangle
//! shows what a wider interval of the two shown variables would admit.
//!
//! An evaluator returns one signed *deficit* per quantity of interest. A nonpositive deficit meets the requirement,
//! a positive deficit violates it, and positive infinity marks a *rejected* evaluation (the model gave no usable
//! response). Performance deficits decide good and bad; physical feasibility deficits decide physical feasibility.
//! A [`RequirementSpace`](designopt_sso::RequirementSpace) combines both into the acceptable and useful labels
//! that box optimization uses. [`MarkerCriterion`] picks the one requirement that marks a bad sample.
//!
//! # Evidence and freshness
//!
//! A computation works on a copy of the configuration and returns a complete result, the *evidence*, with a
//! [`ConfigurationStamp`] of its producing inputs. [`XRaySession`] commits a result only when the stamp still
//! matches the live [`XRayDomain`]. Display-only edits keep evidence current. A stamp covers the configuration and
//! the declared collaborator inputs ([`InputSnapshot`]); undeclared model state cannot be compared, and
//! [`ConfigurationStatus`] reports that.
//!
//! # Sources
//!
//! A model domain evaluates a registered compiled evaluator ([`EvaluatorRegistry`]). A stored domain holds named
//! observations ([`XRaySampleData`]); its projections select existing rows and evaluate nothing.
//!
//! # Limits
//!
//! Finite samples are evidence. They do not certify every design of a continuous box, and box optimization does
//! not establish global optimality. Cancellation and deadlines are cooperative: no check interrupts a running
//! model call.
//!
//! # Example
//!
//! ```
//! use designopt_xray::{JobControl, XRayDomain, XRaySession, compute_projections, demo};
//!
//! let domain = XRayDomain::new(demo::configuration()?)?;
//! let mut model = demo::registry()?.create(domain.config())?;
//! let control = JobControl::new(60.0)?; // cooperative time limit in seconds
//! let result = compute_projections(&domain, model.as_mut(), 4, &control)?; // seed 4
//! let mut session = XRaySession::new(domain);
//! session.commit_projections(result)?;
//! assert!(session.projections_current());
//! # Ok::<(), designopt_xray::XRayError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// The Matplotlib color names and the default cycle, generated for the color reader.
mod color_names;
// The color text rules of the workbook reader.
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
pub use export::{BundleEvidence, projection_style};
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
