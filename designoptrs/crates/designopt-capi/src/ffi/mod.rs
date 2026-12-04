//! Foreign-function interface (FFI): the `extern "C"` exports of `include/designopt.h`.
//!
//! This is the only module that reads or writes host pointers. The header states what a caller
//! must guarantee. This documentation explains the mechanisms that keep the library side.
//!
//! - Handles. A C handle, such as `dopt_value *`, is an opaque token: a nonzero identity that is
//!   cast to a pointer. The library never dereferences it and never reissues it. The payload
//!   stays in a store local to the thread that created it (its owner thread). A global table
//!   holds only metadata: the owner thread, the domain (value, error, object, or scope), the
//!   reference count, and a leak flag. Each export checks the domain and the owner thread before
//!   it touches a payload.
//! - Owned and borrowed handles. An owned handle is released by the caller. A borrowed handle
//!   (a list or record entry, a callback argument, a scope) is released by the library when its
//!   parent is mutated or freed, or when its call frame ends. Borrowed handles cannot be consumed
//!   or freed.
//! - Panic boundary. Each export, including queries and release functions, catches Rust panics
//!   and reports [`PANIC`]. The library leaks the panic payload instead of dropping it, because
//!   its destructor could panic again across the C boundary.
//! - Copy-on-write. Value handles share one tree through a reference count, so a clone or the
//!   input copy of a native call costs O(1). A mutation first copies a tree that another handle
//!   or call still shares, so no handle sees the mutation of another handle.
//! - Callback frames. A host callback runs synchronously on its owner thread. Its arguments and
//!   scope are borrowed tokens that expire when the callback returns, so no native pointer
//!   leaves the frame.
mod adapter;
mod callbacks;
mod checked;
mod handles;
mod pointers;
mod status;
#[cfg(test)]
mod tests;
mod values;

pub use callbacks::{DoptCallback, Invoke, Release};
use designopt_bridge::{Value, sanitize_error_details};
use handles::Kind;
pub use status::{
    ABI_MISUSE, BUSY, CALLBACK_FAILED, EVALUATION_ERROR, INVALID_INPUT, IO_ERROR, NUMERICAL_ERROR,
    OK, PANIC, Status, TYPE_ERROR, UNSUPPORTED, WRONG_THREAD,
};
use status::{Fault, Result};
use std::ffi::{c_char, c_void};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;
use std::rc::Rc;
use std::sync::atomic::Ordering;
use values::StoredValue;

/// Opaque value handle, `dopt_value` in C.
#[repr(C)]
pub struct DoptValue {
    _private: [u8; 0],
}
/// Opaque error handle, `dopt_error` in C.
#[repr(C)]
pub struct DoptError {
    _private: [u8; 0],
}
/// Opaque handle of a native object, `dopt_object` in C. It counts its references atomically.
#[repr(C)]
pub struct DoptObject {
    _private: [u8; 0],
}
/// Opaque callback scope, `dopt_scope` in C. It expires when the host `invoke` function returns.
#[repr(C)]
pub struct DoptScope {
    _private: [u8; 0],
}

/// Publish a failure to the optional error output after all native borrows end.
/// Malformed evidence is replaced; the status and message stay.
///
/// # Safety
/// Non-NULL `error` must identify writable storage for one error pointer.
unsafe fn publish_error(error: *mut *mut DoptError, fault: Fault) -> Status {
    let mut fault = fault;
    fault.details = sanitize_error_details(fault.details);
    let kind = fault.kind;
    if !error.is_null() {
        match handles::insert(Kind::Error, fault, true) {
            Ok(key) => {
                // SAFETY: The boundary validated the caller's error-output storage.
                let _ = unsafe { pointers::put(error, key as *mut DoptError) };
            }
            Err(failure) => return failure.kind,
        }
    }
    kind
}

/// Catch operation, cleanup, and error-publication panics at the ABI boundary.
///
/// # Safety
/// The optional error output must be valid, writable, and unaliased.
unsafe fn boundary(error: *mut *mut DoptError, run: impl FnOnce() -> Result<()>) -> Status {
    // SAFETY: The caller supplies the documented optional error-output slot.
    unsafe { boundary_prepared(error, || Ok(()), run) }
}

/// Clear valid owned outputs before validating an optional error output.
///
/// # Safety
/// `prepare` must access only caller-guaranteed output storage. Non-NULL
/// `error` must satisfy the C header's readable/writable storage contract.
unsafe fn boundary_prepared(
    error: *mut *mut DoptError,
    prepare: impl FnOnce() -> Result<()>,
    run: impl FnOnce() -> Result<()>,
) -> Status {
    let outer = catch_unwind(AssertUnwindSafe(|| {
        let prepared = prepare();
        if !error.is_null() {
            // SAFETY: The caller supplies writable output storage.
            if let Err(fault) = unsafe { pointers::put(error, ptr::null_mut()) } {
                return fault.kind;
            }
        }
        let result = match prepared {
            Err(fault) => Err(fault),
            Ok(()) => match catch_unwind(AssertUnwindSafe(run)) {
                Ok(result) => result,
                Err(payload) => Err(Fault::panic(payload)),
            },
        };
        match result {
            Ok(()) => status::OK,
            // SAFETY: Error storage was checked and cleared above.
            Err(fault) => unsafe { publish_error(error, fault) },
        }
    }));
    match outer {
        Ok(status) => status,
        Err(payload) => {
            // No allocations or payload destructors may unwind on this path.
            status::PANICS.fetch_add(1, Ordering::Relaxed);
            std::mem::forget(payload);
            status::PANIC
        }
    }
}

/// Roll back an allocated token if output publication does not complete.
struct Pending {
    key: usize,
    kind: Kind,
    armed: bool,
}
impl Pending {
    /// Register a payload for publication; its owner remains this thread.
    fn new<T: 'static>(kind: Kind, payload: T) -> Result<Self> {
        Ok(Self {
            key: handles::insert(kind, payload, true)?,
            kind,
            armed: true,
        })
    }
    /// Transfer an owned token to a validated host output.
    ///
    /// # Safety
    /// `out` must identify writable, unaliased pointer storage.
    unsafe fn publish<T>(mut self, out: *mut *mut T) -> Result<()> {
        // SAFETY: The caller validates the output before allocating the token.
        unsafe { pointers::put(out, self.key as *mut T)? };
        self.armed = false;
        Ok(())
    }
}
impl Drop for Pending {
    /// Release an unpublished token outside all handle-store borrows.
    fn drop(&mut self) {
        if self.armed {
            let outcome = catch_unwind(AssertUnwindSafe(|| handles::expire(self.key, self.kind)));
            if let Err(payload) = outcome {
                status::PANICS.fetch_add(1, Ordering::Relaxed);
                std::mem::forget(payload);
            }
        }
    }
}

/// Validate and clear a required owned output before work begins.
///
/// # Safety
/// `out` must identify writable, unaliased storage for a pointer.
unsafe fn clear<T>(out: *mut *mut T) -> Result<()> {
    // SAFETY: Output storage is supplied by the foreign caller.
    unsafe { pointers::put(out, ptr::null_mut()) }
}

/// Create a value after validating its output storage.
///
/// # Safety
/// `out` must identify writable, unaliased pointer storage.
unsafe fn new_value(out: *mut *mut DoptValue, value: Value) -> Result<()> {
    // SAFETY: The export's output contract supplies writable pointer storage.
    unsafe { publish_value(out, StoredValue::new(value)) }
}

/// Publish a stored value, which can share its tree with other handles, after validating its output.
///
/// # Safety
/// `out` must identify writable, unaliased pointer storage.
unsafe fn publish_value(out: *mut *mut DoptValue, stored: StoredValue) -> Result<()> {
    // SAFETY: The export's output contract supplies writable pointer storage.
    unsafe { clear(out)? };
    let pending = Pending::new(Kind::Value, stored)?;
    // SAFETY: clear validated this output; there has been no host callback.
    unsafe { pending.publish(out) }
}

/// Share a borrowed native Value before releasing store access or calling native code.
/// The shared tree stays alive and unchanged during the call, even when a host callback
/// mutates or frees the handle: a mutation copies the tree first (copy-on-write).
fn copy_value(value: *const DoptValue) -> Result<Rc<Value>> {
    handles::with::<StoredValue, _>(value as usize, Kind::Value, |stored| Ok(stored.shared()))
}

/// Return the registry description of [`dopt_describe`] as one JSON document.
///
/// No operation runs. The `designopt-describe` program prints this document.
///
/// # Errors
///
/// Returns the failure message when the description fails validation, holds a nonfinite real,
/// an array, or a handle, or when a Rust panic is caught.
///
/// # Examples
///
/// ```
/// let json = designopt_c::ffi::metadata_json().unwrap();
/// assert!(json.starts_with('{'));
/// ```
pub fn metadata_json() -> std::result::Result<String, String> {
    catch_unwind(AssertUnwindSafe(adapter::metadata_json))
        .map_err(|payload| Fault::panic(payload).message)?
        .map_err(|fault| fault.message)
}

// Each expansion has one audited block for its raw-pointer arguments. Keeping
// guards here prevents a query or release export from missing panic isolation.
macro_rules! export {
    ($(#[$doc:meta])* fn $name:ident($($arg:ident: $ty:ty),* $(,)?) error = $error:expr;
        outputs = [$($output:ident),+ $(,)?]; $body:block) => {
        $(#[$doc])*
        ///
        /// # Safety
        /// Follow designopt.h pointer validity, ownership, and nonalias rules.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name($($arg: $ty),*) -> Status {
            // SAFETY: The caller supplies valid output slots. Clear each valid
            // slot before rejecting a detectable error-output alignment fault.
            // The caller still owns foreign allocation validity and nonaliasing.
            unsafe { boundary_prepared($error, || {
                let mut first = None;
                $(if let Err(fault) = clear($output) {
                    if first.is_none() { first = Some(fault); }
                })+
                match first { Some(fault) => Err(fault), None => Ok(()) }
            }, || $body) }
        }
    };
    ($(#[$doc:meta])* fn $name:ident($($arg:ident: $ty:ty),* $(,)?) error = $error:expr; $body:block) => {
        $(#[$doc])*
        ///
        /// # Safety
        /// Follow designopt.h pointer validity, ownership, and nonalias rules.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name($($arg: $ty),*) -> Status {
            // SAFETY: The foreign caller guarantees the documented pointer
            // storage contract. The body checks handles, sizes, and threads.
            unsafe { boundary($error, || $body) }
        }
    };
}

/// Return the ABI version as `(major << 16) | minor`, so `0x0001_0000` for version 1.0.
/// Zero means that a panic was caught.
#[unsafe(no_mangle)]
pub extern "C" fn dopt_abi_version() -> u32 {
    match catch_unwind(|| 1_u32 << 16) {
        Ok(version) => version,
        Err(payload) => {
            status::PANICS.fetch_add(1, Ordering::Relaxed);
            std::mem::forget(payload);
            0
        }
    }
}

export! {
    /// Write the registry description of all operations and classes to `out` as an owned value.
    /// No operation runs.
    fn dopt_describe(out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        new_value(out, adapter::describe()?)
    }
}

/// Return the status stored in an error, or the failure status when `e` is not a readable error.
///
/// # Safety
/// `e` must be a live library error token. It is borrowed, never consumed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dopt_error_kind(e: *const DoptError) -> Status {
    let mut kind = status::ABI_MISUSE;
    // SAFETY: No host memory is dereferenced; e is checked by the handle store.
    let code = unsafe {
        boundary(ptr::null_mut(), || {
            kind = handles::with::<Fault, _>(e as usize, Kind::Error, |fault| Ok(fault.kind))?;
            Ok(())
        })
    };
    if code == status::OK { kind } else { code }
}

export! {
    /// Borrow the UTF-8 message of an error, without a NUL terminator, until [`dopt_error_free`].
    fn dopt_error_message(e: *const DoptError, utf8: *mut *const c_char, len: *mut usize) error = ptr::null_mut(); {
        pointers::put(utf8, ptr::null())?;
        pointers::put(len, 0)?;
        let (text, size) = handles::with::<Fault, _>(e as usize, Kind::Error,
            |fault| Ok(pointers::string_view(&fault.message)))?;
        pointers::put(utf8, text)?;
        pointers::put(len, size)
    }
}

export! {
    /// Write an owned copy of the typed error evidence to `out`, or an owned None without evidence.
    /// The evidence is checked again before the copy.
    fn dopt_error_details(e: *const DoptError, out: *mut *mut DoptValue, error: *mut *mut DoptError)
        error = error; outputs = [out]; {
        let details = handles::with::<Fault, _>(e as usize, Kind::Error, |fault| {
            let details = sanitize_error_details(fault.details.clone());
            Ok(details.map(|details| Value::from(*details)).unwrap_or(Value::None))
        })?;
        new_value(out, details)
    }
}

/// Release an owned error. NULL is a no-op. A call on another thread leaks the error.
///
/// # Safety
/// `e` must be NULL or a live owned error. It must not have been freed already.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dopt_error_free(e: *mut DoptError) {
    // SAFETY: The handle store validates e before touching an owner payload.
    let _ = unsafe {
        boundary(ptr::null_mut(), || {
            if !e.is_null() {
                drop(handles::take::<Fault>(e as usize, Kind::Error)?);
            }
            Ok(())
        })
    };
}

export! { /// Construct None, which is distinct from every numeric value.
    fn dopt_value_new_none(out: *mut *mut DoptValue) error = ptr::null_mut(); { new_value(out, Value::None) }
}
export! { /// Construct a Boolean. A byte other than 0 or 1 is [`INVALID_INPUT`].
    fn dopt_value_new_bool(v: u8, out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        if v > 1 { return Err(Fault::input("Boolean byte must be 0 or 1")); }
        new_value(out, Value::Bool(v != 0))
    }
}
export! { /// Construct an exact signed 64-bit integer.
    fn dopt_value_new_int(v: i64, out: *mut *mut DoptValue) error = ptr::null_mut(); { new_value(out, Value::Int(v)) }
}
export! { /// Construct an exact unsigned 64-bit integer.
    fn dopt_value_new_uint(v: u64, out: *mut *mut DoptValue) error = ptr::null_mut(); { new_value(out, Value::UInt(v)) }
}
export! { /// Construct a real. NaN and both infinities are kept.
    fn dopt_value_new_real(v: f64, out: *mut *mut DoptValue) error = ptr::null_mut(); { new_value(out, Value::Real(v)) }
}
export! { /// Copy `len` bytes of UTF-8 text, embedded NUL bytes included. Invalid UTF-8 is [`INVALID_INPUT`].
    fn dopt_value_new_text(utf8: *const c_char, len: usize, out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        new_value(out, Value::Text(pointers::text(utf8, len)?))
    }
}

export! { /// Copy a strided real array into a new value in row-major order.
    fn dopt_value_new_real_array(data: *const f64, data_len: usize, ndim: usize, shape: *const usize, strides: *const isize, out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        let (shape, data) = values::read_array(data, data_len, ndim, shape, strides)?;
        new_value(out, adapter::real_array(shape, data)?)
    }
}
export! { /// Copy a strided Boolean array. An addressed byte other than 0 or 1 is [`INVALID_INPUT`].
    fn dopt_value_new_bool_array(data: *const u8, data_len: usize, ndim: usize, shape: *const usize, strides: *const isize, out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        let (shape, data) = values::read_array(data, data_len, ndim, shape, strides)?;
        if data.iter().any(|value| *value > 1) { return Err(Fault::input("Boolean byte must be 0 or 1")); }
        new_value(out, adapter::bool_array(shape, data)?)
    }
}
export! { /// Copy a strided array of unsigned 64-bit indices in row-major order.
    fn dopt_value_new_index_array(data: *const u64, data_len: usize, ndim: usize, shape: *const usize, strides: *const isize, out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        let (shape, data) = values::read_array(data, data_len, ndim, shape, strides)?;
        new_value(out, adapter::index_array(shape, data)?)
    }
}
export! { /// Construct an empty ordered list.
    fn dopt_value_new_list(out: *mut *mut DoptValue) error = ptr::null_mut(); { new_value(out, Value::List(Vec::new())) }
}
export! { /// Append an owned item to an owned list.
    ///
    /// The call consumes a valid owned item, also when it fails later. If `item` equals `list`, the
    /// call returns [`ABI_MISUSE`] and consumes nothing.
    fn dopt_value_list_push(list: *mut DoptValue, item: *mut DoptValue, error: *mut *mut DoptError) error = error; {
        if list == item { return Err(Fault::misuse("destination and item must not alias")); }
        let item = handles::take::<StoredValue>(item as usize, Kind::Value)?;
        let mut item = Some(item.into_value());
        handles::invalidate_children(list as usize)?;
        handles::with_mut::<StoredValue, _>(list as usize, Kind::Value, |list| match list.value_mut() {
            Value::List(entries) => {
                entries.push(item.take().ok_or_else(|| Fault::misuse("item was already consumed"))?);
                Ok(())
            },
            _ => Err(Fault::expected("List")),
        })
    }
}
export! { /// Construct an empty insertion-ordered record.
    fn dopt_value_new_record(out: *mut *mut DoptValue) error = ptr::null_mut(); { new_value(out, adapter::empty_record()) }
}
export! { /// Append an owned item under a new UTF-8 key to an owned record.
    ///
    /// A duplicate key is [`INVALID_INPUT`]. The item is consumed as in [`dopt_value_list_push`].
    fn dopt_value_record_insert(record: *mut DoptValue, key: *const c_char, key_len: usize, item: *mut DoptValue, error: *mut *mut DoptError) error = error; {
        if record == item { return Err(Fault::misuse("destination and item must not alias")); }
        // A readable key may be borrowed from a cached descendant of item.
        // Keep its copied Result before take invalidates those descendants.
        let key = pointers::text(key, key_len);
        let item = handles::take::<StoredValue>(item as usize, Kind::Value)?;
        let mut item = Some(item.into_value());
        let key = key?;
        handles::invalidate_children(record as usize)?;
        handles::with_mut::<StoredValue, _>(record as usize, Kind::Value,
            |record| adapter::record_insert(record.value_mut(), key, &mut item))
    }
}
export! { /// Wrap a new reference to `object` in an owned value. The caller keeps its own reference.
    fn dopt_value_new_object(object: *mut DoptObject, out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        new_value(out, adapter::object_value(adapter::copy_object(object as usize)?))
    }
}
export! { /// Wrap a host callback descriptor in an owned value.
    ///
    /// The library takes ownership of `user_data` only when the call returns [`OK`].
    fn dopt_value_new_callback(callback: *const DoptCallback, out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        callbacks::register(callback, out)
    }
}

/// Return the kind number of a value (`DOPT_NONE` to `DOPT_CALLBACK`), or the negated failure status.
///
/// # Safety
/// `v` must be a live library value. It is borrowed and must not be freed concurrently.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dopt_value_kind(v: *const DoptValue) -> i32 {
    let mut kind = 0;
    // SAFETY: The handle store checks the opaque token without dereferencing it.
    let code = unsafe {
        boundary(ptr::null_mut(), || {
            kind = handles::with::<StoredValue, _>(v as usize, Kind::Value, |v| {
                Ok(adapter::kind(v.value()))
            })?;
            Ok(())
        })
    };
    if code == status::OK { kind } else { -code }
}

macro_rules! scalar_accessor {
    ($name:ident, $ty:ty, $variant:ident, $convert:expr, $label:literal) => {
        export! {
            #[doc = concat!("Write a ", $label, " value to `out`. Another kind is [`TYPE_ERROR`]; no coercion occurs.")]
            fn $name(v: *const DoptValue, out: *mut $ty) error = ptr::null_mut(); {
                pointers::span(out, 1)?;
                let value = handles::with::<StoredValue, _>(v as usize, Kind::Value, |v| match v.value() {
                    Value::$variant(value) => Ok(($convert)(*value)),
                    _ => Err(Fault::expected($label)),
                })?;
                pointers::put(out, value)
            }
        }
    };
}
scalar_accessor!(dopt_value_as_bool, u8, Bool, u8::from, "Bool");
scalar_accessor!(dopt_value_as_int, i64, Int, |v: i64| v, "Int");
scalar_accessor!(dopt_value_as_uint, u64, UInt, |v: u64| v, "UInt");
scalar_accessor!(dopt_value_as_real, f64, Real, |v: f64| v, "Real");

export! { /// Borrow the UTF-8 bytes of a text value, without a NUL terminator.
    ///
    /// The view lasts until the value or its parent is mutated or freed.
    fn dopt_value_as_text(v: *const DoptValue, utf8: *mut *const c_char, len: *mut usize) error = ptr::null_mut(); {
        pointers::put(utf8, ptr::null())?;
        pointers::put(len, 0)?;
        let (text, size) = handles::with::<StoredValue, _>(v as usize, Kind::Value, |v| match v.value() {
            Value::Text(text) => Ok(pointers::string_view(text)),
            _ => Err(Fault::expected("Text")),
        })?;
        pointers::put(utf8, text)?;
        pointers::put(len, size)
    }
}
export! { /// Borrow the shape and the row-major data of an array value.
    ///
    /// A Boolean array gives one byte, 0 or 1, per element. The views last until the value or its
    /// parent is mutated or freed.
    fn dopt_value_array(v: *const DoptValue, ndim: *mut usize, shape: *mut *const usize, row_major_data: *mut *const c_void) error = ptr::null_mut(); {
        pointers::put(ndim, 0)?;
        pointers::put(shape, ptr::null())?;
        pointers::put(row_major_data, ptr::null())?;
        let (rank, dims, data) = handles::with::<StoredValue, _>(v as usize, Kind::Value, values::array_view)?;
        pointers::put(ndim, rank)?;
        pointers::put(shape, dims)?;
        pointers::put(row_major_data, data)
    }
}
export! { /// Write the length of a list value. Another kind is [`TYPE_ERROR`].
    fn dopt_value_list_len(v: *const DoptValue, len: *mut usize) error = ptr::null_mut(); {
        pointers::put(len, 0)?;
        let size = handles::with::<StoredValue, _>(v as usize, Kind::Value, |v| match v.value() {
            Value::List(items) => Ok(items.len()), _ => Err(Fault::expected("List")),
        })?;
        pointers::put(len, size)
    }
}
export! { /// Borrow the list entry at a zero-based index until the list is mutated or freed.
    ///
    /// An index out of range is [`INVALID_INPUT`]. Repeated calls with one index give the same token.
    fn dopt_value_list_get(v: *const DoptValue, index: usize, item: *mut *const DoptValue) error = ptr::null_mut(); {
        pointers::put(item, ptr::null())?;
        // A cached child token for this index is reused. Only a cache miss copies the entry.
        let child = handles::child(v as usize, index, || handles::with::<StoredValue, _>(v as usize, Kind::Value, |v| match v.value() {
            Value::List(items) => items.get(index).cloned().map(StoredValue::new).ok_or_else(|| Fault::input("list index is out of bounds")),
            _ => Err(Fault::expected("List")),
        }))?;
        pointers::put(item, child as *const DoptValue)
    }
}
export! { /// Write the number of entries of a record value.
    fn dopt_value_record_len(v: *const DoptValue, len: *mut usize) error = ptr::null_mut(); {
        pointers::put(len, 0)?;
        let size = handles::with::<StoredValue, _>(v as usize, Kind::Value, |v| adapter::record_len(v.value()))?;
        pointers::put(len, size)
    }
}
export! { /// Borrow the key and the entry at a zero-based index of a record, in insertion order.
    ///
    /// The views last until the record is mutated or freed.
    fn dopt_value_record_entry(v: *const DoptValue, index: usize, key: *mut *const c_char, key_len: *mut usize, item: *mut *const DoptValue) error = ptr::null_mut(); {
        pointers::put(key, ptr::null())?;
        pointers::put(key_len, 0)?;
        pointers::put(item, ptr::null())?;
        let (text, size) = handles::with::<StoredValue, _>(v as usize, Kind::Value, |v| {
            let (key, _) = adapter::record_entry(v.value(), index)?;
            Ok(pointers::string_view(key))
        })?;
        // A cached child token for this index is reused. Only a cache miss copies the entry.
        let child = handles::child(v as usize, index, || handles::with::<StoredValue, _>(v as usize, Kind::Value,
            |v| adapter::record_entry(v.value(), index).map(|(_, entry)| StoredValue::new(entry.clone()))))?;
        pointers::put(key, text)?;
        pointers::put(key_len, size)?;
        pointers::put(item, child as *const DoptValue)
    }
}
export! { /// Borrow the record entry under a UTF-8 key. A missing key is [`INVALID_INPUT`].
    fn dopt_value_record_get(v: *const DoptValue, key: *const c_char, key_len: usize, item: *mut *const DoptValue) error = ptr::null_mut(); {
        pointers::put(item, ptr::null())?;
        let key = pointers::text(key, key_len)?;
        let index = handles::with::<StoredValue, _>(v as usize, Kind::Value,
            |v| adapter::record_get(v.value(), &key).map(|(index, _)| index))?;
        // A cached child token for this index is reused. Only a cache miss copies the entry.
        let child = handles::child(v as usize, index, || handles::with::<StoredValue, _>(v as usize, Kind::Value,
            |v| adapter::record_entry(v.value(), index).map(|(_, entry)| StoredValue::new(entry.clone()))))?;
        pointers::put(item, child as *const DoptValue)
    }
}
export! { /// Write a new owned reference to the object of an object value. The value stays unchanged.
    fn dopt_value_as_object(v: *const DoptValue, retained_out: *mut *mut DoptObject) error = ptr::null_mut(); {
        clear(retained_out)?;
        let object = handles::with::<StoredValue, _>(v as usize, Kind::Value,
            |v| adapter::as_object(v.value()))?;
        Pending::new(Kind::Object, adapter::StoredObject::new(object))?.publish(retained_out)
    }
}
export! { /// Write an owned copy of an owned or borrowed value to `out`. The copy costs O(1) (copy-on-write).
    fn dopt_value_clone(v: *const DoptValue, out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        let stored = handles::with::<StoredValue, _>(v as usize, Kind::Value, |stored| Ok(stored.clone()))?;
        publish_value(out, stored)
    }
}
export! { /// Release an owned value. NULL is a no-op, a borrowed value is [`ABI_MISUSE`], and a call on
    /// another thread leaks the value.
    fn dopt_value_free(v: *mut DoptValue) error = ptr::null_mut(); {
        if !v.is_null() {
            let value = handles::take::<StoredValue>(v as usize, Kind::Value)?;
            handles::drop_all(vec![Box::new(value)])?;
        }
        Ok(())
    }
}
export! { /// Add one owned reference to an object handle.
    fn dopt_object_retain(o: *mut DoptObject) error = ptr::null_mut(); { handles::retain(o as usize) }
}
export! { /// Release one object reference. The last reference drops the native object. NULL is a no-op.
    fn dopt_object_release(o: *mut DoptObject) error = ptr::null_mut(); {
        if !o.is_null() && handles::release_reference(o as usize)? {
            let object = handles::take::<adapter::StoredObject>(o as usize, Kind::Object)?;
            handles::drop_all(vec![Box::new(object)])?;
        }
        Ok(())
    }
}
export! { /// Borrow the UTF-8 class name of an object until its last reference is released.
    fn dopt_object_class(o: *const DoptObject, utf8: *mut *const c_char, len: *mut usize) error = ptr::null_mut(); {
        pointers::put(utf8, ptr::null())?;
        pointers::put(len, 0)?;
        let (text, size) = handles::with::<adapter::StoredObject, _>(o as usize, Kind::Object,
            |object| Ok(pointers::string_view(&object.class)))?;
        pointers::put(utf8, text)?;
        pointers::put(len, size)
    }
}

/// Allocate both tokens before publishing either, so an allocation failure publishes neither.
///
/// # Safety
/// Both outputs must identify distinct writable pointer storage.
unsafe fn publish_call(
    value: Value,
    warning_values: Value,
    result: *mut *mut DoptValue,
    warnings: *mut *mut DoptValue,
) -> Result<()> {
    let value = Pending::new(Kind::Value, StoredValue::new(value))?;
    let warning_values = Pending::new(Kind::Value, StoredValue::new(warning_values))?;
    // SAFETY: The export cleared and checked both distinct output slots first.
    unsafe {
        value.publish(result)?;
        warning_values.publish(warnings)
    }
}

export! { /// Run the registered operation `op` and write its owned result and warnings.
    ///
    /// [`OK`] means that the call completed. The result holds the native status fields.
    fn dopt_call(op: *const c_char, op_len: usize, args: *const DoptValue, result: *mut *mut DoptValue, warnings: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [result, warnings]; {
        clear(result)?;
        clear(warnings)?;
        let name = pointers::text(op, op_len)?;
        let args = copy_value(args)?;
        let (value, warning_values) = adapter::call(&name, &args)?;
        publish_call(value, warning_values, result, warnings)
    }
}
export! { /// Construct an object of the registered class `cls` and write it and the warnings.
    fn dopt_new(cls: *const c_char, cls_len: usize, args: *const DoptValue, out: *mut *mut DoptObject, warnings: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out, warnings]; {
        clear(out)?;
        clear(warnings)?;
        let name = pointers::text(cls, cls_len)?;
        let args = copy_value(args)?;
        let (object, warning_values) = adapter::new_object(&name, &args)?;
        let object = Pending::new(Kind::Object, adapter::StoredObject::new(object))?;
        let warning_values = Pending::new(Kind::Value, StoredValue::new(warning_values))?;
        object.publish(out)?;
        warning_values.publish(warnings)
    }
}
export! { /// Call a method or getter of a native object and write its owned result and warnings.
    ///
    /// A reentrant call on an object that is already in use returns [`BUSY`].
    fn dopt_call_method(o: *mut DoptObject, method: *const c_char, len: usize, args: *const DoptValue, result: *mut *mut DoptValue, warnings: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [result, warnings]; {
        clear(result)?;
        clear(warnings)?;
        let object = adapter::copy_object(o as usize)?;
        let name = pointers::text(method, len)?;
        let args = copy_value(args)?;
        let (value, warning_values) = adapter::call_method(&object, &name, &args)?;
        publish_call(value, warning_values, result, warnings)
    }
}
export! { /// Request a counted native probe service from inside a host callback.
    fn dopt_scope_request(s: *mut DoptScope, service: *const c_char, len: usize, args: *const DoptValue, result: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [result]; {
        clear(result)?;
        let name = pointers::text(service, len)?;
        let args = copy_value(args)?;
        new_value(result, callbacks::scope_request(s as usize, &name, &args)?)
    }
}
export! { /// Set the failure message of the current host callback.
    fn dopt_scope_set_message(s: *mut DoptScope, utf8: *const c_char, len: usize) error = ptr::null_mut(); {
        let text = pointers::text(utf8, len)?;
        callbacks::set_message(s as usize, text)
    }
}
export! { /// Write a record of the process counters and the live handle counts to `out`.
    fn dopt_diagnostics(out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        let counts = handles::live_counts();
        new_value(out, adapter::record(vec![
            ("leaked_handles", Value::UInt(status::LEAKED.load(Ordering::Relaxed))),
            ("caught_panics", Value::UInt(status::PANICS.load(Ordering::Relaxed))),
            ("callback_failures", Value::UInt(status::CALLBACK_FAILURES.load(Ordering::Relaxed))),
            ("live_values", Value::UInt(counts[0])),
            ("live_errors", Value::UInt(counts[1])),
            ("live_objects", Value::UInt(counts[2])),
            ("live_scopes", Value::UInt(counts[3])),
        ])?)
    }
}
