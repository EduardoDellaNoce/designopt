//! Synchronous owner-thread callback frames. No native pointer escapes its frame.
use super::{
    DoptScope, DoptValue, Pending, adapter,
    handles::{self, Kind},
    pointers,
    status::{self, Fault, Result, Status},
    values::StoredValue,
};
use designopt_bridge::{CallScope, CallbackCell, HostCallback, HostFailure, Value};
use std::any::Any;
use std::cell::Cell;
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::thread::{self, ThreadId};

/// Host `invoke` function of a [`DoptCallback`]. It must catch every host exception.
///
/// # Safety
/// Host code must honor the borrowed args/scope lifetime and the owned result
/// contract in designopt.h. It must never unwind a host exception through C.
pub type Invoke = unsafe extern "C-unwind" fn(
    *mut c_void,
    *const DoptValue,
    *mut DoptScope,
    *mut *mut DoptValue,
) -> Status;
/// Host destructor. Host code must not unwind or perform a nonlocal jump.
///
/// # Safety
/// user_data must identify the one transferred host reference. Release it once
/// without accessing expired scopes or unwinding any host exception.
pub type Release = unsafe extern "C-unwind" fn(*mut c_void);

/// Host callback descriptor, `dopt_callback` in C. Its layout matches `include/designopt.h`.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct DoptCallback {
    /// Size of this descriptor in bytes. Another size than `size_of::<DoptCallback>()` is
    /// [`ABI_MISUSE`](super::ABI_MISUSE).
    pub struct_size: u32,
    /// Reserved. A nonzero value is [`INVALID_INPUT`](super::INVALID_INPUT).
    pub flags: u32,
    /// Host state passed to `invoke` and `release`.
    pub user_data: *mut c_void,
    /// Required callback function. NULL is [`ABI_MISUSE`](super::ABI_MISUSE).
    pub invoke: Option<Invoke>,
    /// Optional destructor of `user_data`. After a successful registration, it runs at most once,
    /// on the owner thread, when the last reference drops. A drop on another thread leaks it.
    pub release: Option<Release>,
}

struct Host {
    callback: DoptCallback,
    owner: ThreadId,
    armed: Rc<Cell<bool>>,
}

/// Scope pointer erasure is confined to the synchronous callback frame.
/// Store operations cannot fail here: only this owner thread changes
/// the live frame, and no store borrow crosses a host call or payload drop.
/// Expiry and capture rely on that invariant, so do not hold a store borrow across a host call.
struct ScopeFrame {
    scope: *mut CallScope<'static>,
    busy: bool,
    failure: Option<Fault>,
    native_panic: Option<NativePanic>,
}

/// Retain an original Rust payload until the host call returns into Rust.
/// Unconsumed payloads are forgotten so their destructors cannot double-panic.
struct NativePanic {
    payload: Option<Box<dyn Any + Send>>,
    signal: Fault,
}
impl NativePanic {
    /// Take the original payload immediately before a Rust-only resume.
    fn into_payload(mut self) -> Box<dyn Any + Send> {
        self.payload
            .take()
            .expect("saved native panic payload is present")
    }
}
impl Drop for NativePanic {
    /// Isolate payload destruction when a frame is abandoned during another failure.
    fn drop(&mut self) {
        if let Some(payload) = self.payload.take() {
            std::mem::forget(payload);
        }
    }
}

/// Borrowed tokens are expired before returning to the bridge, even on a panic.
struct FrameGuard {
    args: usize,
    scope: usize,
}
impl Drop for FrameGuard {
    /// Expire scopes first, then release argument copies outside local borrows.
    fn drop(&mut self) {
        for (key, kind) in [(self.scope, Kind::Scope), (self.args, Kind::Value)] {
            let result = catch_unwind(AssertUnwindSafe(|| handles::expire(key, kind)));
            if let Err(payload) = result {
                status::PANICS.fetch_add(1, Ordering::Relaxed);
                std::mem::forget(payload);
            }
        }
    }
}

/// Temporarily reserve a scope. The native mutable borrow ends before this lease.
struct ScopeLease {
    key: usize,
    pointer: *mut CallScope<'static>,
}
impl ScopeLease {
    /// Reject wrong-thread, expired, failed, or reentrant access before reading native state.
    fn acquire(key: usize) -> Result<Self> {
        let pointer = handles::with_mut::<ScopeFrame, _>(key, Kind::Scope, |frame| {
            if frame.busy {
                return Err(Fault::new(status::BUSY, "scope is already in use"));
            }
            if let Some(panic) = &frame.native_panic {
                return Err(panic.signal.clone());
            }
            if let Some(failure) = &frame.failure {
                return Err(failure.clone());
            }
            frame.busy = true;
            Ok(frame.scope)
        })?;
        Ok(Self { key, pointer })
    }
}
impl Drop for ScopeLease {
    /// Allow another request only after the native mutable borrow has ended.
    fn drop(&mut self) {
        let _ = handles::with_mut::<ScopeFrame, _>(self.key, Kind::Scope, |frame| {
            frame.busy = false;
            Ok(())
        });
    }
}

/// Save the first callback-frame failure without replacing earlier host information.
fn capture(key: usize, failure: Fault) -> Fault {
    handles::with_mut::<ScopeFrame, _>(key, Kind::Scope, |frame| {
        Ok(frame.failure.get_or_insert(failure.clone()).clone())
    })
    .unwrap_or(failure)
}

/// Keep the original native panic and poison the frame, preserving any first failure.
fn capture_panic(key: usize, failure: Fault, payload: Box<dyn Any + Send>) -> Result<()> {
    let mut payload = Some(NativePanic {
        payload: Some(payload),
        signal: failure.clone(),
    });
    handles::with_mut::<ScopeFrame, _>(key, Kind::Scope, |frame| {
        frame.failure.get_or_insert(failure);
        if frame.native_panic.is_none() {
            frame.native_panic = payload.take();
        }
        Ok(())
    })
}

/// Build a callback value and transfer user_data only when output publication succeeds.
///
/// # Safety
/// `callback` must identify a readable descriptor with its declared full size.
/// `out` must identify writable, unaliased pointer storage. Host function
/// pointers must use the declared calling convention and contain exceptions.
pub(crate) unsafe fn register(
    callback: *const DoptCallback,
    out: *mut *mut DoptValue,
) -> Result<()> {
    // Read the size prefix before the full descriptor, so a version mismatch
    // does not read beyond a smaller descriptor supplied by a host.
    // SAFETY: A descriptor starts with one readable aligned u32 size field.
    let size = unsafe { pointers::read_slice(callback.cast::<u32>(), 1)? }[0];
    if size as usize != std::mem::size_of::<DoptCallback>() {
        return Err(Fault::misuse("callback struct_size does not match ABI v1"));
    }
    // SAFETY: The caller provides a full descriptor with the checked ABI size.
    let callback = unsafe { pointers::read_slice(callback, 1)? }[0];
    if callback.flags != 0 {
        return Err(Fault::input("callback flags are reserved and must be zero"));
    }
    if callback.invoke.is_none() {
        return Err(Fault::misuse("callback invoke must not be NULL"));
    }
    let armed = Rc::new(Cell::new(false));
    let host = Host {
        callback,
        owner: thread::current().id(),
        armed: armed.clone(),
    };
    let value = Value::Callback(CallbackCell::new(host));
    let pending = Pending::new(Kind::Value, StoredValue::new(value))?;
    // SAFETY: The export validated and cleared the writable output slot.
    unsafe { pending.publish(out)? };
    armed.set(true);
    Ok(())
}

impl HostCallback for Host {
    /// Invoke once with owned positional arguments and one active native scope.
    /// The arguments move into a borrowed handle for this frame, without a copy.
    /// Return a fresh owned host Value or the first failure from this frame.
    fn call(
        &self,
        args: Value,
        scope: &mut CallScope<'_>,
    ) -> std::result::Result<Value, HostFailure> {
        let result = self.invoke(args, scope);
        result.map_err(|fault| {
            status::CALLBACK_FAILURES.fetch_add(1, Ordering::Relaxed);
            HostFailure {
                message: fault.message,
                details: fault.details,
            }
        })
    }
}

impl Host {
    /// Run a host function with no handle-store borrow or metadata lock held.
    fn invoke(&self, args: Value, scope: &mut CallScope<'_>) -> Result<Value> {
        if self.owner != thread::current().id() {
            return Err(Fault::new(
                status::WRONG_THREAD,
                "callback belongs to another thread",
            ));
        }
        let args_key = handles::insert(Kind::Value, StoredValue::new(args), false)?;
        // The cast erases only a lifetime, not the layout. FrameGuard expires
        // this token synchronously before this borrow can return to the bridge.
        let scope_pointer = (scope as *mut CallScope<'_>).cast::<CallScope<'static>>();
        let scope_key = match handles::insert(
            Kind::Scope,
            ScopeFrame {
                scope: scope_pointer,
                busy: false,
                failure: None,
                native_panic: None,
            },
            false,
        ) {
            Ok(key) => key,
            Err(fault) => {
                handles::expire(args_key, Kind::Value)?;
                return Err(fault);
            }
        };
        let frame = FrameGuard {
            args: args_key,
            scope: scope_key,
        };
        let invoke = self
            .callback
            .invoke
            .ok_or_else(|| Fault::misuse("missing host invoke"))?;
        let mut returned = std::ptr::null_mut();
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: Registration checked the function pointer and ABI layout.
            // Borrowed tokens live for this call; returned is writable storage.
            // Host exceptions must be contained by the host trampoline.
            unsafe {
                invoke(
                    self.callback.user_data,
                    args_key as *const DoptValue,
                    scope_key as *mut DoptScope,
                    &mut returned,
                )
            }
        }))
        .map_err(Fault::panic);
        let frame_state = handles::with_mut::<ScopeFrame, _>(scope_key, Kind::Scope, |frame| {
            Ok((frame.failure.take(), frame.native_panic.take()))
        });
        let host_message = scope.message().map(str::to_owned);
        // The foreign invocation has returned. Expire borrowed tokens before
        // taking or dropping returned host storage, including failure storage.
        drop(frame);
        // Consume a valid owned result on every status, including host panic.
        // Borrowed arguments cannot be consumed by the handle store.
        let value = if returned.is_null() {
            Ok(Value::None)
        } else {
            handles::take::<StoredValue>(returned as usize, Kind::Value)
                .map(StoredValue::into_value)
        };
        let (local_failure, native_panic) = frame_state?;
        if let Some(panic) = native_panic {
            // Secondary result destructors run under their own catch. They
            // cannot replace the original native panic or cross the C caller.
            let _ = handles::drop_all(vec![Box::new(value)]);
            std::panic::resume_unwind(panic.into_payload());
        }
        if let Some(failure) = local_failure {
            if failure.kind == status::PANIC {
                let _ = handles::drop_all(vec![Box::new(value)]);
                // A bridge poison response has no new caught payload. Resume
                // its signal inside Rust so an active object borrow poisons.
                std::panic::resume_unwind(Box::new(failure.message));
            }
            // A later destructor panic must not replace the first host error.
            let _ = handles::drop_all(vec![Box::new(value)]);
            return Err(failure);
        }
        let code = match outcome {
            Ok(code) => code,
            Err(failure) => {
                let _ = handles::drop_all(vec![Box::new(value)]);
                return Err(failure);
            }
        };
        if code != status::OK {
            // The bridge's active scope message overrides this default. The
            // bridge captures it in its shared outer-operation FailureLatch.
            let message = host_message.unwrap_or_else(|| "host callback failed".to_owned());
            let _ = handles::drop_all(vec![Box::new(value)]);
            return Err(Fault::new(status::CALLBACK_FAILED, message));
        }
        value.map_err(|mut fault| {
            fault.kind = status::CALLBACK_FAILED;
            fault
        })
    }
}

impl Drop for Host {
    /// Release user_data exactly once on its owner thread after ownership transfer.
    fn drop(&mut self) {
        if !self.armed.replace(false) {
            return;
        }
        if self.owner != thread::current().id() {
            // Opaque release guards count the identity before native access.
            // This unreachable defensive path must not invent another ID.
            return;
        }
        if let Some(release) = self.callback.release {
            let already_unwinding = std::thread::panicking();
            let result = catch_unwind(AssertUnwindSafe(|| {
                // SAFETY: Registration transfers one user_data reference.
                // Owner affinity was checked. Host release must catch all host
                // exceptions and must never access an expired callback scope.
                unsafe { release(self.callback.user_data) };
            }));
            if let Err(payload) = result {
                if already_unwinding {
                    // Prevent a destructor panic from becoming a double panic.
                    status::PANICS.fetch_add(1, Ordering::Relaxed);
                    std::mem::forget(payload);
                } else {
                    // The export or detached-payload guard owns this unwind.
                    std::panic::resume_unwind(payload);
                }
            }
        }
    }
}

/// Request a counted native service without keeping the TLS store borrowed.
///
/// # Safety
/// A live frame was created from one exclusively borrowed native CallScope.
/// No scope pointer is retained after this synchronous request completes.
pub(crate) unsafe fn scope_request(key: usize, name: &str, args: &Value) -> Result<Value> {
    let lease = ScopeLease::acquire(key)?;
    let result = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: The live owner-thread frame and its busy lease keep the
        // native scope valid and exclusively borrowed for this request.
        unsafe { (&mut *lease.pointer).request(name, args) }
    }));
    drop(lease);
    let result = match result {
        Ok(result) => result.map_err(adapter::fault),
        Err(payload) => {
            let failure = Fault::caught_panic(payload.as_ref());
            capture_panic(key, failure.clone(), payload)?;
            return Err(failure);
        }
    };
    if let Err(fault) = &result
        && (fault.kind == status::CALLBACK_FAILED || fault.kind == status::PANIC)
    {
        capture(key, fault.clone());
    }
    result
}

/// Set the active native scope message without retaining its mutable borrow.
///
/// # Safety
/// The token must come from a live synchronous callback frame.
pub(crate) unsafe fn set_message(key: usize, message: String) -> Result<()> {
    let lease = ScopeLease::acquire(key)?;
    // SAFETY: The owner-thread live frame and exclusive busy lease prove the
    // native scope remains valid and has no competing mutable FFI borrow.
    unsafe { (&mut *lease.pointer).set_message(message) }.map_err(adapter::fault)
}
