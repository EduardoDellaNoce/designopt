//! Synchronous host callbacks with one failure latch per outer native call.
//!
//! A scope becomes active only inside CallbackCell::call. It expires before
//! that method returns. Services own their native probe and accounting rules.
//! `OwnerThreadCell` keeps host state on its creating thread behind a handle
//! that native values, such as a frozen dynamic region, can carry across threads.
//!
//! Host callback protocol:
//! - Every callback receives a positional list and a temporary native scope. The arguments are borrowed for that
//!   invocation; clone a value before keeping it. Scope services take raw arguments without the operation envelope,
//!   and they expire when the callback returns.
//! - Objects and callbacks stay on their creating thread. A frozen dynamic region is the exception: native code can
//!   move it to a worker thread, but a query there returns a region callback failure and runs no host code. A region
//!   dropped on another thread releases its host state on the owner thread at the next region construction there.
//! - A probe that the native ledger denies returns None, and the callback must then return None at once. The adapter
//!   restores the native denial before it parses a derivative or a selected point.
//! - With `vectorized=True`, a point objective receives one matrix with one design per row and returns one value per
//!   row. The solver then sends each complete independent batch in one call (a population generation, a derivative
//!   stencil, or a complete poll). The counted rows stay the same; `objective_batches` and `constraint_batches` count
//!   the calls.
//! - Plain-value callbacks: a distance function maps `[first, second]` to the distance matrix; a variant scorer
//!   (`variant_good`, `variant_bad`) maps `[deficits, weights]` to one score per row; a truss modulus function maps
//!   the modulus matrix to a matrix of the same shape; a `training_weight_function` maps
//!   `[measures, lower_limits, upper_limits]` to one weight per fit row.
//! - The custom method of moving asymptotes (MMA) solver receives the objective, the initial variables, the bounds,
//!   and the constraints as four separate arguments.
//! - Foreign family callbacks receive each supplied option channel as a separate appended record, in place of
//!   Python keyword expansion.
//! - Callback surrogates need explicit fit, predict, and snapshot providers. The snapshot provider must detach
//!   mutable captures, because fitted models are retained.
//! - A dynamic region takes a working copy of its provider for each query; by default the copy calls the host
//!   snapshot callback. `stateless=true` promises that no provider callback keeps mutable state, so copies share the
//!   callbacks without a host call. A wrong promise lets one query change the result of another.

use crate::error::merge_details;
use crate::{BridgeError, BridgeResult, ErrorKind, PlainValue, Value};
use std::any::Any;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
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
    /// Call with owned positional arguments in a Value::List and the active probe scope.
    /// The host owns the arguments for this call. A foreign adapter can store them without a copy.
    /// Return a typed value or the host failure. None is an explicit Value::None.
    fn call(&self, args: Value, scope: &mut CallScope<'_>) -> Result<Value, HostFailure>;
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

    /// Invoke once with an owned positional list and a fresh scope; expire the scope on every return.
    /// The list moves to the host, so no adapter needs to copy it. Callers build a new list per call.
    /// Keep the first host failure. Later invocations never call the failed host again.
    /// A Rust panic resumes after scope expiry. The outer registry catches it after object locks unwind.
    pub fn call(&self, args: Value, scope: &mut CallScope<'_>) -> BridgeResult<Value> {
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

/// Host state that stays on its creating thread, behind a handle that can cross threads.
///
/// Behavior: `new` stores a value in a table of the current thread, the owner thread, and returns
/// a handle. `get` returns the value on the owner thread. On any other thread it returns a
/// `WrongThread` error and reads no host state. Dropping the handle on the owner thread drops the
/// value there. A handle that drops on another thread cannot reach the table. It queues its key,
/// and the owner thread drops the queued values at its next `new`. Values that remain when the
/// owner thread ends are leaked without their destructors, as the C interface does with its
/// handles, because host destructors cannot run safely during thread teardown.
///
/// Theory: Rust lets a value cross threads (`Send`) or be shared by threads (`Sync`) only when every
/// field allows it. Host callbacks and objects allow neither. The handle holds only a key and the
/// owner thread identity, so it is `Send + Sync` without `unsafe` code, while the host value never
/// leaves the thread-local table of its owner. This construction is called a thread-affine handle.
/// A frozen dynamic region uses it so that native code can move the region to a worker thread,
/// while its host callbacks still run only on the owner thread.
pub(crate) struct OwnerThreadCell<T: 'static> {
    key: u64,
    owner: ThreadId,
    // A function-pointer marker keeps the type parameter without storing a value of it,
    // so the handle stays `Send + Sync` for every `T`.
    value: PhantomData<fn() -> T>,
}

/// Values of the owner-thread cells of one thread. Each entry holds the value of one cell.
struct OwnerThreadTable(RefCell<HashMap<u64, Rc<dyn Any>>>);

impl Drop for OwnerThreadTable {
    /// Leak the values that remain at thread exit. Their host destructors could reenter
    /// thread-local storage that is already destroyed.
    fn drop(&mut self) {
        for (_, value) in std::mem::take(self.0.get_mut()) {
            std::mem::forget(value);
        }
    }
}

thread_local! {
    static OWNER_THREAD_VALUES: OwnerThreadTable = OwnerThreadTable(RefCell::new(HashMap::new()));
}

/// The next key of an owner-thread cell. Keys are never reused within one process.
static NEXT_OWNER_THREAD_KEY: AtomicU64 = AtomicU64::new(1);
/// Keys of cells that dropped outside their owner thread, with that owner thread.
static ORPHANED_OWNER_THREAD_KEYS: Mutex<Vec<(ThreadId, u64)>> = Mutex::new(Vec::new());
/// Number of queued keys. It lets `new` skip the queue lock when the queue is empty.
static ORPHANED_OWNER_THREAD_COUNT: AtomicUsize = AtomicUsize::new(0);

impl<T: 'static> OwnerThreadCell<T> {
    /// Store `value` on the current thread and return its handle.
    /// First drop the values of this thread whose handles dropped on another thread.
    pub(crate) fn new(value: T) -> Self {
        let owner = thread::current().id();
        let orphans = take_orphaned_values(owner);
        let key = NEXT_OWNER_THREAD_KEY.fetch_add(1, Ordering::Relaxed);
        let value: Rc<dyn Any> = Rc::new(value);
        let stored = OWNER_THREAD_VALUES.try_with(|table| {
            table.0.borrow_mut().insert(key, Rc::clone(&value));
        });
        // During thread teardown the table no longer exists. The value then leaks, as the
        // table does with its remaining values.
        if stored.is_err() {
            std::mem::forget(value);
        }
        // Host destructors run after the table borrow has ended, so they can create cells.
        drop(orphans);
        Self {
            key,
            owner,
            value: PhantomData,
        }
    }

    /// Return the value on the owner thread, or a `WrongThread` error on any other thread.
    /// The returned reference count keeps the value alive during a host call that drops the handle.
    pub(crate) fn get(&self) -> BridgeResult<Rc<T>> {
        if self.owner != thread::current().id() {
            return Err(BridgeError::new(
                ErrorKind::WrongThread,
                "host callback state used outside its owner thread",
            ));
        }
        OWNER_THREAD_VALUES
            .try_with(|table| table.0.borrow().get(&self.key).cloned())
            .ok()
            .flatten()
            .and_then(|value| value.downcast::<T>().ok())
            .ok_or_else(|| {
                BridgeError::new(
                    ErrorKind::AbiMisuse,
                    "host callback state is no longer available",
                )
            })
    }
}

impl<T: 'static> Drop for OwnerThreadCell<T> {
    /// Drop the value on its owner thread, or queue the key for the owner thread.
    fn drop(&mut self) {
        if self.owner == thread::current().id() {
            // The removed value drops after the table borrow has ended.
            let removed = OWNER_THREAD_VALUES
                .try_with(|table| table.0.borrow_mut().remove(&self.key))
                .ok()
                .flatten();
            drop(removed);
        } else {
            ORPHANED_OWNER_THREAD_KEYS
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push((self.owner, self.key));
            ORPHANED_OWNER_THREAD_COUNT.fetch_add(1, Ordering::Release);
        }
    }
}

impl<T: 'static> fmt::Debug for OwnerThreadCell<T> {
    /// Describe the key and the owner thread without reading host state.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OwnerThreadCell")
            .field("key", &self.key)
            .field("owner_thread", &self.owner)
            .finish()
    }
}

/// Remove the values of `owner` whose handles dropped on other threads, and return them.
/// The caller drops them after every table borrow has ended.
fn take_orphaned_values(owner: ThreadId) -> Vec<Rc<dyn Any>> {
    if ORPHANED_OWNER_THREAD_COUNT.load(Ordering::Acquire) == 0 {
        return Vec::new();
    }
    let keys: Vec<u64> = {
        let mut queue = ORPHANED_OWNER_THREAD_KEYS
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut keys = Vec::new();
        queue.retain(|&(thread, key)| {
            if thread == owner {
                keys.push(key);
                false
            } else {
                true
            }
        });
        ORPHANED_OWNER_THREAD_COUNT.fetch_sub(keys.len(), Ordering::AcqRel);
        keys
    };
    OWNER_THREAD_VALUES
        .try_with(|table| {
            let mut table = table.0.borrow_mut();
            keys.iter().filter_map(|key| table.remove(key)).collect()
        })
        .unwrap_or_default()
}
