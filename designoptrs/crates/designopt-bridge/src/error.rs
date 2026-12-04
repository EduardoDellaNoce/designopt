//! Typed bridge failures and their plain error evidence.
//!
//! A [`BridgeError`] means that a call could not complete. Algorithm termination is not an error:
//! a completed call can still report a failed or stopped run. Read the native `status`,
//! `solver_status`, `success`, `feasible`, and `message` fields of the result.
//!
//! # Host failure precedence
//!
//! The first host callback failure of a call wins. It keeps its message, the call fails with
//! [`ErrorKind::CallbackFailed`], and a language wrapper rethrows the original host exception.
//! A later native error or panic cannot replace it.
//!
//! # Error evidence
//!
//! An error can carry plain evidence in [`BridgeError::details`]: a [`PlainValue`] record with
//! the `schema` field [`ERROR_DETAILS_SCHEMA`]. Examples are the `case_id` of a failed batch case,
//! the `region_operation` of a failed region callback, and the `truss_rejection` flag of a
//! rejected truss design. The evidence holds no object or callback handle. Malformed evidence
//! becomes a checked `details_validation_error` text, and it cannot replace an earlier host
//! failure. A native panic after a host failure adds `native_panic.message`, and the host failure
//! stays the error.

use crate::PlainValue;
use std::fmt;

/// The required value of the top-level `schema` field of error evidence.
pub const ERROR_DETAILS_SCHEMA: &str = "designopt.error-details/1";

/// The stable category of a bridge failure. The discriminants are those of C ABI version 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ErrorKind {
    /// An argument breaks its documented domain, shape, or argument-binding rule.
    InvalidInput = 1,
    /// A value has the wrong variant, for example a Boolean where a real number is required.
    Type = 2,
    /// A numerical method could not produce its result, or region geometry is unavailable.
    Numerical = 3,
    /// A model evaluation failed, for example a rejected truss design or a failed region callback.
    Evaluation = 4,
    /// An input or output operation failed.
    Io = 5,
    /// A host callback failed. The error of the outer operation has the message of the first host
    /// failure of the call. A later [`CallbackCell::call`](crate::CallbackCell::call) in the same
    /// call does not reach the host and has the fixed message "host callback already failed".
    CallbackFailed = 6,
    /// The operation, class, member, family, or probe service is not registered, or a native
    /// value has no bridge form.
    Unsupported = 7,
    /// The object is already in use by this call, for example during callback reentry.
    Busy = 8,
    /// An object or a callback was used outside its owner thread.
    WrongThread = 9,
    /// The caller broke the calling protocol, for example with a callback scope used outside its
    /// one host invocation, or with host state that is no longer available.
    AbiMisuse = 10,
    /// Native code panicked, or an earlier panic poisoned the object state.
    Panic = 11,
}

/// A bridge failure: its category, its message, and optional plain evidence.
///
/// `PartialEq` compares the evidence too. `Eq` is not implemented, because evidence can hold NaN.
#[derive(Clone, Debug, PartialEq)]
pub struct BridgeError {
    /// The stable category.
    pub kind: ErrorKind,
    /// The human-readable message. Native messages pass through unchanged.
    pub message: String,
    /// Plain evidence under [`ERROR_DETAILS_SCHEMA`], or `None`. Code that sets this field
    /// directly must keep that contract; [`BridgeError::validate_details`] checks it.
    pub details: Option<Box<PlainValue>>,
}

/// A completed bridge operation or a typed failure. `Ok` does not mean that a run succeeded.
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

    /// Attach plain evidence and return the updated error.
    ///
    /// The new top-level fields are appended in order. For a repeated field name, the existing
    /// field wins. A `PlainValue::None` field stays as an unavailable value.
    ///
    /// # Errors
    ///
    /// `InvalidInput` when `details` (or the existing evidence) is not a valid record whose
    /// `schema` field is the text [`ERROR_DETAILS_SCHEMA`].
    pub fn with_details(mut self, details: PlainValue) -> BridgeResult<Self> {
        self.details = merge_details(self.details.as_deref(), Some(&details))?;
        Ok(self)
    }

    /// Check the evidence contract of [`BridgeError::details`] without a copy.
    ///
    /// # Errors
    ///
    /// The errors of [`BridgeError::with_details`] for malformed evidence.
    pub fn validate_details(&self) -> BridgeResult<()> {
        if let Some(details) = self.details.as_deref() {
            details_entries(details)?;
        }
        Ok(())
    }

    /// Return the error with publishable evidence. The category and the message stay unchanged.
    /// Malformed evidence is replaced as described in [`sanitize_error_details`].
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

    /// Convert a caught panic payload into a [`ErrorKind::Panic`] failure without resuming the panic.
    ///
    /// A text payload becomes the message. A panic in the destructor of the payload is caught and
    /// its own payload is leaked, so no second unwind starts.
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

/// Make optional error evidence safe for publication.
///
/// `None` and valid evidence return unchanged, with every real bit pattern. Malformed evidence
/// becomes the record `{schema, details_validation_error}`, where the second field is the text of
/// the validation error. No part of the malformed tree is kept.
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
    /// Write the message unchanged.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for BridgeError {}

impl From<designopt_core::DesignOptError> for BridgeError {
    /// Map the native category to its [`ErrorKind`] and keep the complete `Display` message.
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
