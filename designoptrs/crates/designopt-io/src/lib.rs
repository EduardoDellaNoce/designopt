//! Native input and output for DesignOptRs numerical workflows.
//!
//! Archives retain all floating-point bit patterns. Workbook and comma-separated
//! value readers use explicit size limits. They never run formulas or external programs.

#![doc = include_str!("../README.md")]

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod archive;
mod bounded_zip;
pub mod csv;
pub mod literals;
pub mod model_data;
// Bounded OpenDocument spreadsheet input, reached through the format-neutral readers of `workbook`.
mod opendocument;
pub mod outputs;
pub mod workbook;
// XML 1.0 syntax checks for the parts that the OpenDocument preflight reads.
mod xml_syntax;

pub use bounded_zip::ZipLimits;
pub use designopt_core::{DesignOptError, Result};

/// Convert a dependency or operating-system error into a contextual input/output error.
/// `context` identifies the operation. `error` supplies the original failure text.
fn io_error(context: &str, error: impl std::fmt::Display) -> DesignOptError {
    DesignOptError::Io(format!("{context}: {error}"))
}

/// Return an input error with the supplied contract violation.
fn invalid(message: impl Into<String>) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}
