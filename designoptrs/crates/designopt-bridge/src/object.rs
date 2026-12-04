//! Native object state with checked owner-thread access.
//!
//! An [`ObjectCell`] holds the state of one native object behind its registered class name.
//! The state is `Any` without a `Send` bound, so a host object can hold state that must not
//! leave its thread. Every access checks the owner thread first. The mutex inside the cell
//! detects reentry and poisoning only; it does not make the state transferable between threads.

use crate::{BridgeError, BridgeResult, ErrorKind};
use std::any::Any;
use std::fmt;
use std::sync::{Arc, Mutex, TryLockError};
use std::thread::{self, ThreadId};

/// A shared handle to a native object. It works only on the owner thread of the object.
/// The `Arc` gives shared ownership only, not thread safety.
pub type ObjectRef = Arc<ObjectCell>;

/// The opaque state of a native object, its registered class name, and its owner thread.
pub struct ObjectCell {
    class: &'static str,
    state: Mutex<Box<dyn Any>>,
    owner_thread: ThreadId,
}

impl ObjectCell {
    /// Store `state` with the class name `class`. The current thread becomes the owner thread.
    #[allow(
        clippy::arc_with_non_send_sync,
        reason = "The bridge contract requires Arc ownership; every native object remains owner-thread-affine."
    )]
    pub fn new<T: Any>(class: &'static str, state: T) -> ObjectRef {
        Arc::new(Self {
            class,
            state: Mutex::new(Box::new(state)),
            owner_thread: thread::current().id(),
        })
    }

    /// Return the registered class name. The owner thread is not checked: a foreign caller must
    /// call [`ObjectCell::check_thread`] first.
    pub fn class(&self) -> &'static str {
        self.class
    }

    /// Return the owner thread: the thread that created the object.
    pub fn owner_thread(&self) -> ThreadId {
        self.owner_thread
    }

    /// Check that the current thread is the owner thread. The state is not locked or read.
    ///
    /// # Errors
    ///
    /// `WrongThread` on any other thread.
    pub fn check_thread(&self) -> BridgeResult<()> {
        if self.owner_thread != thread::current().id() {
            return Err(BridgeError::new(
                ErrorKind::WrongThread,
                "object used outside its owner thread",
            ));
        }
        Ok(())
    }

    /// Borrow the state as type `T` during `run`. The borrow cannot escape `run`.
    ///
    /// # Errors
    ///
    /// The errors of [`ObjectCell::with_mut`], and the error of `run`.
    pub fn with<T: Any, R>(&self, run: impl FnOnce(&T) -> BridgeResult<R>) -> BridgeResult<R> {
        self.with_mut::<T, R>(|state| run(state))
    }

    /// Mutably borrow the state as type `T` during `run`. The call never blocks.
    ///
    /// A callback that runs inside `run` and uses the same object gets `Busy`. A panic during
    /// `run` poisons the object, and every later access fails.
    ///
    /// # Errors
    ///
    /// - `WrongThread` outside the owner thread.
    /// - `Busy` while another borrow of the object is active.
    /// - `Panic` when an earlier panic poisoned the state.
    /// - `Type` when the state is not of type `T`.
    /// - The error of `run`.
    pub fn with_mut<T: Any, R>(
        &self,
        run: impl FnOnce(&mut T) -> BridgeResult<R>,
    ) -> BridgeResult<R> {
        self.check_thread()?;
        let mut state = match self.state.try_lock() {
            Ok(state) => state,
            Err(TryLockError::WouldBlock) => {
                return Err(BridgeError::new(
                    ErrorKind::Busy,
                    "object is already in use",
                ));
            }
            Err(TryLockError::Poisoned(_)) => {
                return Err(BridgeError::new(
                    ErrorKind::Panic,
                    "object state was poisoned by a panic",
                ));
            }
        };
        let typed = state.downcast_mut::<T>().ok_or_else(|| {
            BridgeError::type_error(format!(
                "native state type does not match class {}",
                self.class
            ))
        })?;
        run(typed)
    }
}

impl fmt::Debug for ObjectCell {
    /// Show the class name and the owner thread. The state is not locked or read.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ObjectCell")
            .field("class", &self.class)
            .field("owner_thread", &self.owner_thread)
            .finish_non_exhaustive()
    }
}
