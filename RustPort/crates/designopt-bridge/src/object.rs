//! Checked owner-thread access to native object state.
//!
//! State deliberately uses `Any` without Send. The mutex detects reentry and
//! poisoning; it does not make non-Send state transferable between threads.

use crate::{BridgeError, BridgeResult, ErrorKind};
use std::any::Any;
use std::fmt;
use std::sync::{Arc, Mutex, TryLockError};
use std::thread::{self, ThreadId};

/// An owner-thread-affine reference to a native object. Arc supplies shared ownership only.
pub type ObjectRef = Arc<ObjectCell>;

/// An opaque native state with an exact registered class name and creating thread.
pub struct ObjectCell {
    class: &'static str,
    state: Mutex<Box<dyn Any>>,
    owner_thread: Option<ThreadId>,
}

impl ObjectCell {
    /// Own native state on the current thread. Return its shared object reference.
    #[allow(
        clippy::arc_with_non_send_sync,
        reason = "The bridge contract requires Arc ownership; every native object remains owner-thread-affine."
    )]
    pub fn new<T: Any>(class: &'static str, state: T) -> ObjectRef {
        Arc::new(Self {
            class,
            state: Mutex::new(Box::new(state)),
            owner_thread: Some(thread::current().id()),
        })
    }

    /// Return the registered class name. Foreign callers must check handle ownership first.
    pub fn class(&self) -> &'static str {
        self.class
    }

    /// Return the creating thread. Every initial bridge object has an owner.
    pub fn owner_thread(&self) -> Option<ThreadId> {
        self.owner_thread
    }

    /// Reject use outside the creating thread without locking or accessing native state.
    pub fn check_thread(&self) -> BridgeResult<()> {
        if self
            .owner_thread
            .is_some_and(|owner| owner != thread::current().id())
        {
            return Err(BridgeError::new(
                ErrorKind::WrongThread,
                "object used outside its owner thread",
            ));
        }
        Ok(())
    }

    /// Borrow state of exact type T during `run`. Reject wrong type, reentry, and poisoned state.
    /// The borrow cannot escape. A panic during `run` poisons this object.
    pub fn with<T: Any, R>(&self, run: impl FnOnce(&T) -> BridgeResult<R>) -> BridgeResult<R> {
        self.with_mut::<T, R>(|state| run(state))
    }

    /// Mutably borrow state of exact type T during `run`. Never block on a busy object.
    /// Keep callbacks inside `run` when the same object must reject callback reentry.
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
    /// Describe identity metadata without accessing, formatting, or locking native state.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ObjectCell")
            .field("class", &self.class)
            .field("owner_thread", &self.owner_thread)
            .finish_non_exhaustive()
    }
}
