//! Typed bridge failures. Algorithm termination remains in native result fields.
//!
//! A completed call does not imply optimization success: read the native `status`, `solver_status`, `success`,
//! `feasible`, and `message` fields. The first host callback failure keeps its category and message, and language
//! wrappers rethrow the original host exception. Native errors can add plain evidence under
//! [`ERROR_DETAILS_SCHEMA`], such as case or region context and the `truss_rejection` signal; the evidence holds no
//! object or callback handle. Malformed evidence becomes a checked `details_validation_error` text; it cannot replace
//! an earlier host failure. A later native panic can add `native_panic.message`, and the earlier host failure stays
//! authoritative.

use crate::PlainValue;
use std::fmt;

/// The required top-level schema for typed error evidence.
pub const ERROR_DETAILS_SCHEMA: &str = "designopt.error-details/1";

/// Stable bridge failure categories. The discriminants match C ABI version 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ErrorKind {
    InvalidInput = 1,
    Type = 2,
    Numerical = 3,
    Evaluation = 4,
    Io = 5,
    CallbackFailed = 6,
    Unsupported = 7,
    Busy = 8,
    WrongThread = 9,
    AbiMisuse = 10,
    Panic = 11,
}

/// A bridge failure with its stable category and human-readable message.
/// Optional details contain only validated plain data. PartialEq includes those details.
/// Eq is unavailable because real evidence can contain NaN.
#[derive(Clone, Debug, PartialEq)]
pub struct BridgeError {
    pub kind: ErrorKind,
    pub message: String,
    pub details: Option<Box<PlainValue>>,
}

/// A completed bridge operation or a typed failure. Success does not imply optimality.
pub type BridgeResult<T> = Result<T, BridgeError>;

impl BridgeError {
    /// Construct a failure from its category and message.
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            details: None,
        }
    }

    /// Attach schema-qualified plain evidence and return the updated error.
    /// Validate every nested value. Merge top-level fields in order; existing fields win duplicates.
    /// Require schema Text equal to ERROR_DETAILS_SCHEMA. Preserve unavailable fields as PlainValue::None.
    pub fn with_details(mut self, details: PlainValue) -> BridgeResult<Self> {
        self.details = merge_details(self.details.as_deref(), Some(&details))?;
        Ok(self)
    }

    /// Check optional details without copying them. Direct public-field construction must satisfy this contract.
    pub fn validate_details(&self) -> BridgeResult<()> {
        if let Some(details) = self.details.as_deref() {
            details_entries(details)?;
        }
        Ok(())
    }

    /// Return an error safe for publication while preserving its category and original message.
    /// Keep valid details unchanged. Replace malformed details with checked text explaining their rejection.
    pub fn into_checked(mut self) -> Self {
        self.details = sanitize_error_details(self.details);
        self
    }

    /// Construct an invalid-input failure from a message.
    pub fn invalid(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::InvalidInput, message)
    }

    /// Construct a strict-type failure from a message.
    pub fn type_error(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Type, message)
    }

    /// Convert a caught panic payload into a bridge failure without resuming it.
    /// Isolate payload destruction. Forget a destructor's panic payload to prevent a second unwind.
    pub fn from_panic(payload: Box<dyn std::any::Any + Send>) -> Self {
        let message = if let Some(message) = payload.downcast_ref::<String>() {
            message.clone()
        } else if let Some(message) = payload.downcast_ref::<&str>() {
            (*message).to_owned()
        } else {
            "Rust panic with a non-text payload".to_owned()
        };
        let destroyed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(payload)));
        if let Err(destructor_panic) = destroyed {
            std::mem::forget(destructor_panic);
        }
        Self::new(ErrorKind::Panic, message)
    }
}

/// Make optional plain evidence safe for publication without changing its owner's error identity.
/// Keep None and valid evidence unchanged, including every real bit pattern.
/// Replace malformed evidence with schema and details_validation_error Text; retain no invalid subtrees.
pub fn sanitize_error_details(details: Option<Box<PlainValue>>) -> Option<Box<PlainValue>> {
    if let Some(value) = details.as_deref()
        && let Err(error) = details_entries(value)
    {
        return Some(Box::new(PlainValue::Record(vec![
            (
                "schema".into(),
                PlainValue::Text(ERROR_DETAILS_SCHEMA.into()),
            ),
            (
                "details_validation_error".into(),
                PlainValue::Text(error.message),
            ),
        ])));
    }
    details
}

/// Validate one details tree and borrow its ordered top-level record entries.
fn details_entries(details: &PlainValue) -> BridgeResult<&[(String, PlainValue)]> {
    details.validate()?;
    let PlainValue::Record(entries) = details else {
        return Err(BridgeError::invalid("error details must be a record"));
    };
    match entries
        .iter()
        .find(|(name, _)| name == "schema")
        .map(|(_, value)| value)
    {
        Some(PlainValue::Text(schema)) if schema == ERROR_DETAILS_SCHEMA => Ok(entries),
        _ => Err(BridgeError::invalid(format!(
            "error details require schema Text '{ERROR_DETAILS_SCHEMA}'"
        ))),
    }
}

/// Merge validated evidence without mutating either input. Keep the first value for each top-level key.
/// Reject malformed records or schemas explicitly. None means no evidence, not an empty result record.
pub(crate) fn merge_details(
    first: Option<&PlainValue>,
    additional: Option<&PlainValue>,
) -> BridgeResult<Option<Box<PlainValue>>> {
    let first = first.map(details_entries).transpose()?;
    let additional = additional.map(details_entries).transpose()?;
    if first.is_none() && additional.is_none() {
        return Ok(None);
    }
    let mut entries = first.unwrap_or(&[]).to_vec();
    for (name, value) in additional.unwrap_or(&[]) {
        if !entries.iter().any(|(existing, _)| existing == name) {
            entries.push((name.clone(), value.clone()));
        }
    }
    Ok(Some(Box::new(PlainValue::Record(entries))))
}

impl fmt::Display for BridgeError {
    /// Write the existing message without changing native failure text.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for BridgeError {}

impl From<designopt_core::DesignOptError> for BridgeError {
    /// Preserve the native category and its complete Display message.
    fn from(error: designopt_core::DesignOptError) -> Self {
        use designopt_core::DesignOptError;
        let kind = match &error {
            DesignOptError::InvalidInput(_) => ErrorKind::InvalidInput,
            DesignOptError::Numerical(_) => ErrorKind::Numerical,
            DesignOptError::Evaluation(_) => ErrorKind::Evaluation,
            DesignOptError::Io(_) => ErrorKind::Io,
        };
        Self::new(kind, error.to_string())
    }
}
