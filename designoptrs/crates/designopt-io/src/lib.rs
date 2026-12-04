//! Native input and output for DesignOptRs numerical workflows.

#![doc = include_str!("../README.md")]

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

pub mod archive;
mod bounded_zip;
pub mod csv;
pub mod literals;
pub mod model_data;
// OpenDocument spreadsheet input behind the readers of `workbook`. Its rules are documented there.
mod opendocument;
pub mod outputs;
pub mod workbook;
// XML 1.0 well-formedness checks for the OpenDocument preflight.
mod xml_syntax;

pub use bounded_zip::ZipLimits;
pub use designopt_core::{DesignOptError, Result};

/// Return an `Io` error with the operation `context` and the original failure text of `error`.
fn io_error(context: &str, error: impl std::fmt::Display) -> DesignOptError {
    DesignOptError::Io(format!("{context}: {error}"))
}

/// Return an input error with the supplied contract violation.
fn invalid(message: impl Into<String>) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}
