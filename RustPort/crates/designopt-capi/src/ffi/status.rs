//! C status values describe transport completion, never solver quality.
use designopt_bridge::PlainValue;
use std::any::Any;
use std::sync::atomic::{AtomicU64, Ordering};

pub type Status = i32;
pub const OK: Status = 0;
pub const INVALID_INPUT: Status = 1;
pub const TYPE_ERROR: Status = 2;
pub const NUMERICAL_ERROR: Status = 3;
pub const EVALUATION_ERROR: Status = 4;
pub const IO_ERROR: Status = 5;
pub const CALLBACK_FAILED: Status = 6;
pub const UNSUPPORTED: Status = 7;
pub const BUSY: Status = 8;
pub const WRONG_THREAD: Status = 9;
pub const ABI_MISUSE: Status = 10;
pub const PANIC: Status = 11;

pub(crate) static LEAKED: AtomicU64 = AtomicU64::new(0);
pub(crate) static PANICS: AtomicU64 = AtomicU64::new(0);
pub(crate) static CALLBACK_FAILURES: AtomicU64 = AtomicU64::new(0);

/// A binding failure with a stable C status and UTF-8 message.
#[derive(Clone, Debug)]
pub(crate) struct Fault {
    pub(crate) kind: Status,
    pub(crate) message: String,
    pub(crate) details: Option<Box<PlainValue>>,
}
pub(crate) type Result<T> = std::result::Result<T, Fault>;

impl Fault {
    /// Create a failure; `kind` must be a non-OK ABI status.
    pub(crate) fn new(kind: Status, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            details: None,
        }
    }
    /// Report malformed size, shape, key, or Boolean data.
    pub(crate) fn input(message: impl Into<String>) -> Self {
        Self::new(INVALID_INPUT, message)
    }
    /// Report an invalid pointer contract or handle ownership request.
    pub(crate) fn misuse(message: impl Into<String>) -> Self {
        Self::new(ABI_MISUSE, message)
    }
    /// Report exact-kind mismatch without numerical coercion.
    pub(crate) fn expected(name: &str) -> Self {
        Self::new(TYPE_ERROR, format!("expected {name}"))
    }
    /// Convert a caught Rust panic to a failure and increment diagnostics.
    pub(crate) fn panic(payload: Box<dyn Any + Send>) -> Self {
        let fault = Self::caught_panic(payload.as_ref());
        // Panic payload destructors are untrusted too. Leak the payload so its
        // destructor cannot cause a second unwind across the C boundary.
        std::mem::forget(payload);
        fault
    }

    /// Record one actual catch while the caller retains its original payload.
    /// This permits a deferred Rust-only resume after a foreign invoke returns.
    pub(crate) fn caught_panic(payload: &(dyn Any + Send)) -> Self {
        PANICS.fetch_add(1, Ordering::Relaxed);
        let message = if let Some(message) = payload.downcast_ref::<String>() {
            message.clone()
        } else if let Some(message) = payload.downcast_ref::<&str>() {
            (*message).to_owned()
        } else {
            "Rust panic with a non-text payload".to_owned()
        };
        Self::new(PANIC, message)
    }
}
