//! Synchronous host callbacks, their scopes, and the failure latch of one outer call.
//!
//! A host callback ([`HostCallback`]) runs inside [`CallbackCell::call`] with a [`CallScope`].
//! The scope is active only during that one invocation. While it is active, the callback can
//! request native probes, for example a counted objective evaluation, through
//! [`CallScope::request`]. Each family supplies the probes and their counting rules
//! ([`ScopeServices`]). A [`FailureLatch`] keeps the first host failure of the outer call, so a
//! later failure cannot hide it.
//!
//! # Host callback protocol
//!
//! - Every callback receives a positional list and a temporary native scope. Rust host implementations own the
//!   argument value. C interface callback argument handles are borrowed for one invocation. Scope services take raw
//!   arguments without the operation envelope, and they expire when the callback returns.
//! - Objects and callbacks stay on their creating thread. A frozen dynamic region is the exception: native code can
//!   move it to a worker thread, but a query there fails with an `Evaluation` error and runs no host code. A region
//!   dropped on another thread releases its host state on the owner thread at the next region construction there.
//! - A probe that the native ledger denies returns None, and the callback must then return None at once. The adapter
//!   restores the native denial before it parses a derivative or a selected point.
//! - With `vectorized = true`, a point objective receives one matrix with one design per row and returns one value
//!   per row. The solver then sends each complete independent batch in one call (a population generation, a
//!   derivative stencil, or a complete poll). The counted rows stay the same; `objective_batches` and
//!   `constraint_batches` count the calls.
//! - Plain-value callbacks: a distance function maps `[first, second]` to the distance matrix; a variant scorer
//!   (`variant_good`, `variant_bad`) maps `[deficits, weights]` to one score per row; a truss modulus function maps
//!   the modulus matrix to a matrix of the same shape; a `training_weight_function` maps
//!   `[measures, lower_limits, upper_limits]` to one weight per fit row.
//! - The custom method of moving asymptotes (MMA) solver receives the objective, the initial variables, the bounds,
//!   and the constraints as four separate arguments.
//! - A product-family callback receives each supplied options record as one more positional argument, not as
//!   keyword arguments.
//! - Callback surrogates need explicit fit, predict, and snapshot providers. The snapshot provider must detach
//!   mutable captures, because fitted models are retained.
//! - A dynamic region takes a working copy of its provider for each query; by default the copy calls the host
//!   snapshot callback. `stateless = true` promises that no provider callback keeps mutable state, so copies share
//!   the callbacks without a host call. A wrong promise lets one query change the result of another.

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

/// The failure of one host callback. A language wrapper keeps the original exception separately.
///
/// `PartialEq` compares the evidence too. `Eq` is not implemented, because evidence can hold NaN.
#[derive(Clone, Debug, PartialEq)]
pub struct HostFailure {
    /// The host message.
    pub message: String,
    /// Plain evidence with the contract of [`BridgeError::details`], or `None`.
    pub details: Option<Box<PlainValue>>,
}

impl HostFailure {
    /// Create a failure with the host message and no evidence.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            details: None,
        }
    }

    /// Attach plain evidence with the rules of [`BridgeError::with_details`].
    ///
    /// # Errors
    ///
    /// The errors of [`BridgeError::with_details`].
    pub fn with_details(mut self, details: PlainValue) -> BridgeResult<Self> {
        self.details = merge_details(self.details.as_deref(), Some(&details))?;
        Ok(self)
    }

    /// Return the failure with publishable evidence (see [`crate::sanitize_error_details`]).
    pub fn into_checked(mut self) -> Self {
        self.details = crate::sanitize_error_details(self.details);
        self
    }
}

/// A synchronous host callable. It needs no `Send` or `Sync` bound.
pub trait HostCallback {
    /// Call the host with a [`Value::List`] of positional arguments and the active scope.
    ///
    /// The adapter owns `args`, so a foreign adapter can store them without a copy. Return the
    /// host result, or the host failure. A host result of None is [`Value::None`].
    fn call(&self, args: Value, scope: &mut CallScope<'_>) -> Result<Value, HostFailure>;
}

/// A shared handle to a host callback. It works only on the owner thread of the callback.
/// The `Arc` gives shared ownership only, not thread safety.
pub type CallbackRef = Arc<CallbackCell>;

/// An opaque host callable and its owner thread.
pub struct CallbackCell {
    host: Box<dyn HostCallback>,
    owner_thread: ThreadId,
}

/// The first host failure of one outer call, shared by every callback of that call.
///
/// Clones share one slot. The slot keeps the first failure; later failures do not replace it.
#[derive(Clone, Debug, Default)]
pub struct FailureLatch {
    first: Rc<RefCell<Option<HostFailure>>>,
}

impl FailureLatch {
    /// Create an empty latch for one outer call.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the first failure without consuming it.
    pub fn first(&self) -> Option<HostFailure> {
        self.first.borrow().clone()
    }

    /// Store `failure` if the latch is empty, and return the stored first failure.
    /// The evidence is made publishable before it is stored.
    pub fn capture(&self, failure: HostFailure) -> HostFailure {
        self.first
            .borrow_mut()
            .get_or_insert_with(|| failure.into_checked())
            .clone()
    }

    /// Add evidence to the captured failure, with the rules of [`BridgeError::with_details`].
    /// The message stays unchanged.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for an empty latch or for invalid evidence. The captured failure then stays unchanged.
    pub fn annotate_details(&self, details: PlainValue) -> BridgeResult<()> {
        let mut first = self.first.borrow_mut();
        let failure = first.as_mut().ok_or_else(|| {
            BridgeError::invalid("cannot annotate details before a host failure is captured")
        })?;
        let merged = merge_details(failure.details.as_deref(), Some(&details))?;
        failure.details = merged;
        Ok(())
    }

    /// Check that no host failure was captured.
    ///
    /// # Errors
    ///
    /// `CallbackFailed` with the message and evidence of the captured failure.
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

/// The native probes that a callback can request during one invocation. Each family implements them.
pub trait ScopeServices {
    /// Run the probe `service` with its raw argument value.
    ///
    /// The implementation counts its own probes in the native adapter. It must not call the host
    /// objective a second time.
    fn request(&mut self, service: &str, args: &Value) -> BridgeResult<Value>;
}

/// The scope of one host invocation. It serves exactly one [`CallbackCell::call`].
///
/// The lifetime `'a` ties the scope to the borrowed native services, so a callback cannot keep them.
pub struct CallScope<'a> {
    latch: FailureLatch,
    services: Option<&'a mut dyn ScopeServices>,
    active: bool,
    used: bool,
    message: Option<String>,
    requests: Vec<(String, u64)>,
}

impl<'a> CallScope<'a> {
    /// Create an inactive scope with the latch of the outer call and optional probe services.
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

    /// Request the probe `service` with `args`. The scope must be active.
    ///
    /// Every attempted dispatch counts in [`CallScope::request_counts`], also when the probe fails.
    ///
    /// # Errors
    ///
    /// - `AbiMisuse` when the scope is not active.
    /// - `CallbackFailed` when the latch holds a host failure, before or after the probe.
    /// - The errors of [`Value::validate`] for `args` and for the probe result.
    /// - `Unsupported` when the scope has no services.
    /// - `InvalidInput` when the count of the service overflows.
    /// - The error of the probe, with publishable evidence. An unknown service name is an error
    ///   of the probe. When the latch holds a host failure, the error is `CallbackFailed` with
    ///   that failure and the probe evidence merged after it.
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

    /// Set the message that replaces the message of a host failure of this invocation.
    ///
    /// # Errors
    ///
    /// `AbiMisuse` when the scope is not active.
    pub fn set_message(&mut self, message: impl Into<String>) -> BridgeResult<()> {
        self.require_active()?;
        self.message = Some(message.into());
        Ok(())
    }

    /// Borrow the message of [`CallScope::set_message`]. It stays readable after the scope expires.
    pub fn message(&self) -> Option<&str> {
        self.message.as_deref()
    }

    /// Borrow the attempted dispatch count of each service, in first-request order.
    pub fn request_counts(&self) -> &[(String, u64)] {
        &self.requests
    }

    /// Return whether the scope is inside its one host invocation.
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
    /// Store `host`. The current thread becomes the owner thread.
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

    /// Return the owner thread: the thread that created the callback.
    pub fn owner_thread(&self) -> ThreadId {
        self.owner_thread
    }

    /// Check that the current thread is the owner thread. The host callable is not touched.
    ///
    /// # Errors
    ///
    /// `WrongThread` on any other thread.
    pub fn check_thread(&self) -> BridgeResult<()> {
        if self.owner_thread != thread::current().id() {
            return Err(BridgeError::new(
                ErrorKind::WrongThread,
                "callback used outside its owner thread",
            ));
        }
        Ok(())
    }

    /// Invoke the host once with the positional list `args` and the unused scope `scope`.
    ///
    /// `args` moves to the host, so no adapter copies it. The scope is active only during the host
    /// call. A host failure is stored in the latch, and a message from [`CallScope::set_message`]
    /// replaces its message. After a failure, no later invocation in the call reaches a host.
    /// A Rust panic in the host resumes after the scope expires; the registry catches it.
    ///
    /// # Errors
    ///
    /// - `WrongThread` outside the owner thread.
    /// - `CallbackFailed` when the latch already holds a failure; the host is not called.
    /// - `AbiMisuse` when `scope` was already used.
    /// - The errors of [`Value::validate`] for `args` and the result, and `Type` when `args` is not a list.
    /// - `CallbackFailed` for a host failure, with the first failure of the call.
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
    /// Show the owner thread. The host is not called.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CallbackCell")
            .field("owner_thread", &self.owner_thread)
            .finish_non_exhaustive()
    }
}

/// Host state that stays on its creating thread, behind a handle that can cross threads.
///
/// `new` stores a value in a table of the current thread, the owner thread, and returns
/// a handle. `get` returns the value on the owner thread. On any other thread it returns a
/// `WrongThread` error and reads no host state. Dropping the handle on the owner thread drops the
/// value there. A handle that drops on another thread cannot reach the table. It queues its key,
/// and the owner thread drops the queued values at its next `new`. Values that remain when the
/// owner thread ends are leaked without their destructors, as the C interface does with its
/// handles, because host destructors cannot run safely during thread teardown.
///
/// Rust lets a value cross threads (`Send`) or be shared by threads (`Sync`) only when every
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
