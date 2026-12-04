//! C status codes, binding failures, and the process diagnostic counters.
use designopt_bridge::{ErrorKind, PlainValue};
use std::any::Any;
use std::sync::atomic::{AtomicU64, Ordering};

/// C status code, `dopt_status`, of a binding call.
///
/// A status reports whether the binding call completed, never the quality of a numerical result.
/// The algorithm status, convergence, and feasibility stay in the native result fields.
/// The constants are the `DOPT_*` values of `include/designopt.h`. Each failure code is the
/// number of an [`ErrorKind`] variant, which states its meaning.
pub type Status = i32;
/// `DOPT_OK`: the binding call completed.
pub const OK: Status = 0;
/// `DOPT_INVALID_INPUT`: [`ErrorKind::InvalidInput`].
pub const INVALID_INPUT: Status = ErrorKind::InvalidInput as Status;
/// `DOPT_TYPE_ERROR`: [`ErrorKind::Type`].
pub const TYPE_ERROR: Status = ErrorKind::Type as Status;
/// `DOPT_NUMERICAL_ERROR`: [`ErrorKind::Numerical`].
pub const NUMERICAL_ERROR: Status = ErrorKind::Numerical as Status;
/// `DOPT_EVALUATION_ERROR`: [`ErrorKind::Evaluation`].
pub const EVALUATION_ERROR: Status = ErrorKind::Evaluation as Status;
/// `DOPT_IO_ERROR`: [`ErrorKind::Io`].
pub const IO_ERROR: Status = ErrorKind::Io as Status;
/// `DOPT_CALLBACK_FAILED`: [`ErrorKind::CallbackFailed`].
pub const CALLBACK_FAILED: Status = ErrorKind::CallbackFailed as Status;
/// `DOPT_UNSUPPORTED`: [`ErrorKind::Unsupported`].
pub const UNSUPPORTED: Status = ErrorKind::Unsupported as Status;
/// `DOPT_BUSY`: [`ErrorKind::Busy`].
pub const BUSY: Status = ErrorKind::Busy as Status;
/// `DOPT_WRONG_THREAD`: [`ErrorKind::WrongThread`].
pub const WRONG_THREAD: Status = ErrorKind::WrongThread as Status;
/// `DOPT_ABI_MISUSE`: [`ErrorKind::AbiMisuse`].
pub const ABI_MISUSE: Status = ErrorKind::AbiMisuse as Status;
/// `DOPT_PANIC`: [`ErrorKind::Panic`].
pub const PANIC: Status = ErrorKind::Panic as Status;

/// `leaked_handles` of `dopt_diagnostics`.
pub(crate) static LEAKED: AtomicU64 = AtomicU64::new(0);
/// `caught_panics` of `dopt_diagnostics`.
pub(crate) static PANICS: AtomicU64 = AtomicU64::new(0);
/// `callback_failures` of `dopt_diagnostics`.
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

    /// Count one caught panic while the caller keeps the payload.
    /// The caller can then resume the panic in Rust after a host `invoke` function returns.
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
