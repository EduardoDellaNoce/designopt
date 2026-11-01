//! Synchronous host callbacks with one failure latch per outer native call.
//!
//! A scope becomes active only inside CallbackCell::call. It expires before
//! that method returns. Services own their native probe and accounting rules.

use crate::error::merge_details;
use crate::{BridgeError, BridgeResult, ErrorKind, PlainValue, Value};
use std::cell::RefCell;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::sync::Arc;
use std::thread::{self, ThreadId};

/// The host's failure message. Language wrappers retain their original exception separately.
/// Optional plain evidence participates in PartialEq. Eq is unavailable because evidence can contain NaN.
#[derive(Clone, Debug, PartialEq)]
pub struct HostFailure {
    pub message: String,
    pub details: Option<Box<PlainValue>>,
}

impl HostFailure {
    /// Construct a host failure from the message supplied by the host trampoline.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            details: None,
        }
    }

    /// Attach checked plain evidence using the shared schema and first-field precedence.
    /// Return an explicit validation error for malformed input. Keep unavailable fields as None.
    pub fn with_details(mut self, details: PlainValue) -> BridgeResult<Self> {
        self.details = merge_details(self.details.as_deref(), Some(&details))?;
        Ok(self)
    }

    /// Return the same host message with publication-safe plain evidence.
    /// Replace malformed public-field evidence with checked rejection text; preserve valid values and None.
    pub fn into_checked(mut self) -> Self {
        self.details = crate::sanitize_error_details(self.details);
        self
    }
}

/// A synchronous host callable. No Send or Sync bound is imposed.
pub trait HostCallback {
    /// Call with positional arguments in a Value::List and the active probe scope.
    /// Return a typed value or the host failure. None is an explicit Value::None.
    fn call(&self, args: &Value, scope: &mut CallScope<'_>) -> Result<Value, HostFailure>;

    /// Report host capability only. The initial bridge keeps every callback owner-thread-affine.
    fn thread_safe(&self) -> bool;
}

/// Shared callback ownership. This Arc does not make a host callable Send or Sync.
pub type CallbackRef = Arc<CallbackCell>;

/// An opaque host callable and its creating thread.
pub struct CallbackCell {
    host: Box<dyn HostCallback>,
    owner_thread: ThreadId,
}

/// The first host failure shared by every callback in one outer operation.
#[derive(Clone, Debug, Default)]
pub struct FailureLatch {
    first: Rc<RefCell<Option<HostFailure>>>,
}

impl FailureLatch {
    /// Create an empty latch for one outer operation.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the first failure without consuming it.
    pub fn first(&self) -> Option<HostFailure> {
        self.first.borrow().clone()
    }

    /// Keep the first failure and return it. Sanitize public-field evidence before storing it.
    /// Later messages never replace the first message or its checked evidence.
    pub fn capture(&self, failure: HostFailure) -> HostFailure {
        self.first
            .borrow_mut()
            .get_or_insert_with(|| failure.into_checked())
            .clone()
    }

    /// Add checked evidence to an already captured host failure without changing its message.
    /// Append new top-level fields. Existing fields win duplicates; the schema must match exactly.
    /// Reject an empty latch or invalid evidence without changing the captured failure.
    pub fn annotate_details(&self, details: PlainValue) -> BridgeResult<()> {
        let mut first = self.first.borrow_mut();
        let failure = first.as_mut().ok_or_else(|| {
            BridgeError::invalid("cannot annotate details before a host failure is captured")
        })?;
        let merged = merge_details(failure.details.as_deref(), Some(&details))?;
        failure.details = merged;
        Ok(())
    }

    /// Return CallbackFailed when a host failure was captured, otherwise return success.
    pub fn check(&self) -> BridgeResult<()> {
        match self.first() {
            Some(failure) => Err(BridgeError {
                kind: ErrorKind::CallbackFailed,
                message: failure.message,
                details: failure.details,
            }
            .into_checked()),
            None => Ok(()),
        }
    }
}

/// Native probes available during one callback. Families provide the implementation.
pub trait ScopeServices {
    /// Execute a named native probe using its raw typed argument value.
    /// Own probe counts in the native adapter; do not call a host objective a second time.
    fn request(&mut self, service: &str, args: &Value) -> BridgeResult<Value>;
}

/// A single-use callback scope. Safe Rust lifetimes prevent retention of native service borrows.
pub struct CallScope<'a> {
    latch: FailureLatch,
    services: Option<&'a mut dyn ScopeServices>,
    active: bool,
    used: bool,
    message: Option<String>,
    requests: Vec<(String, u64)>,
}

impl<'a> CallScope<'a> {
    /// Create an inactive scope with the outer latch and optional family-owned probe adapter.
    pub fn new(latch: FailureLatch, services: Option<&'a mut dyn ScopeServices>) -> Self {
        Self {
            latch,
            services,
            active: false,
            used: false,
            message: None,
            requests: Vec::new(),
        }
    }

    /// Request one probe while active. Pass raw Value arguments directly to the native adapter.
    /// Count attempted dispatches, including adapter failures; unknown services remain adapter errors.
    /// Sanitize service error evidence before publication. An earlier host failure keeps its identity.
    pub fn request(&mut self, service: &str, args: &Value) -> BridgeResult<Value> {
        self.require_active()?;
        self.latch.check()?;
        args.validate()?;
        let services = self.services.as_mut().ok_or_else(|| {
            BridgeError::new(
                ErrorKind::Unsupported,
                "this callback has no native probe services",
            )
        })?;
        if let Some((_, count)) = self.requests.iter_mut().find(|(name, _)| name == service) {
            *count = count
                .checked_add(1)
                .ok_or_else(|| BridgeError::invalid("scope request count overflow"))?;
        } else {
            self.requests.push((service.to_owned(), 1));
        }
        let value = match services
            .request(service, args)
            .map_err(BridgeError::into_checked)
        {
            Ok(value) => value,
            Err(error) => {
                if let Some(first) = self.latch.first() {
                    let details =
                        merge_details(first.details.as_deref(), error.details.as_deref())?;
                    return Err(BridgeError {
                        kind: ErrorKind::CallbackFailed,
                        message: first.message,
                        details,
                    }
                    .into_checked());
                }
                return Err(error);
            }
        };
        value.validate()?;
        self.latch.check()?;
        Ok(value)
    }

    /// Set the host error message while active. Return AbiMisuse after callback return.
    pub fn set_message(&mut self, message: impl Into<String>) -> BridgeResult<()> {
        self.require_active()?;
        self.message = Some(message.into());
        Ok(())
    }

    /// Borrow the host message, including after the scope expires.
    pub fn message(&self) -> Option<&str> {
        self.message.as_deref()
    }

    /// Borrow per-service attempted dispatch counts for diagnostics after callback return.
    pub fn request_counts(&self) -> &[(String, u64)] {
        &self.requests
    }

    /// Return whether this scope is currently inside its one host invocation.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Check that the scope is inside the host invocation.
    fn require_active(&self) -> BridgeResult<()> {
        if self.active {
            Ok(())
        } else {
            Err(BridgeError::new(
                ErrorKind::AbiMisuse,
                "callback scope is not active",
            ))
        }
    }
}

impl CallbackCell {
    /// Own a host callable on the current thread. Return its shared callback reference.
    #[allow(
        clippy::arc_with_non_send_sync,
        reason = "The bridge contract requires Arc ownership; every host callback remains owner-thread-affine."
    )]
    pub fn new(host: impl HostCallback + 'static) -> CallbackRef {
        Arc::new(Self {
            host: Box::new(host),
            owner_thread: thread::current().id(),
        })
    }

    /// Return the callback's creating thread for foreign-handle metadata.
    pub fn owner_thread(&self) -> ThreadId {
        self.owner_thread
    }

    /// Return the host's declared capability. It does not relax initial affinity.
    pub fn thread_safe(&self) -> bool {
        self.host.thread_safe()
    }

    /// Reject use from another thread before accessing the host callable.
    pub fn check_thread(&self) -> BridgeResult<()> {
        if self.owner_thread != thread::current().id() {
            return Err(BridgeError::new(
                ErrorKind::WrongThread,
                "callback used outside its owner thread",
            ));
        }
        Ok(())
    }

    /// Invoke once with a positional list and a fresh scope; expire the scope on every return.
    /// Keep the first host failure. Later invocations never call the failed host again.
    /// A Rust panic resumes after scope expiry. The outer registry catches it after object locks unwind.
    pub fn call(&self, args: &Value, scope: &mut CallScope<'_>) -> BridgeResult<Value> {
        self.check_thread()?;
        if let Some(first) = scope.latch.first() {
            return Err(BridgeError {
                kind: ErrorKind::CallbackFailed,
                message: "host callback already failed".into(),
                details: first.details,
            }
            .into_checked());
        }
        if scope.used {
            return Err(BridgeError::new(
                ErrorKind::AbiMisuse,
                "callback scope was already used",
            ));
        }
        args.validate()?;
        args.as_list()?;
        scope.used = true;
        scope.active = true;
        let result = catch_unwind(AssertUnwindSafe(|| self.host.call(args, scope)));
        scope.active = false;
        match result {
            Err(payload) => std::panic::resume_unwind(payload),
            Ok(Err(mut failure)) => {
                if let Some(message) = &scope.message {
                    failure.message = message.clone();
                }
                let first = scope.latch.capture(failure);
                Err(BridgeError {
                    kind: ErrorKind::CallbackFailed,
                    message: first.message,
                    details: first.details,
                }
                .into_checked())
            }
            Ok(Ok(value)) => {
                scope.latch.check()?;
                value.validate()?;
                Ok(value)
            }
        }
    }
}

impl fmt::Debug for CallbackCell {
    /// Describe callback ownership without calling the host.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CallbackCell")
            .field("owner_thread", &self.owner_thread)
            .finish_non_exhaustive()
    }
}
