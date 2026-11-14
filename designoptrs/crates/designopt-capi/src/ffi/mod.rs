//! Audited foreign-function interface (FFI). Only this module reads C pointers.
//!
//! Each export uses a panic boundary, including queries and release functions.
//! All pointer callers must satisfy `include/designopt.h` storage contracts.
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

/// Opaque C value identity. This nonaddress token is never dereferenced.
#[repr(C)]
pub struct DoptValue {
    _private: [u8; 0],
}
/// Opaque owner-thread error token.
#[repr(C)]
pub struct DoptError {
    _private: [u8; 0],
}
/// Opaque atomically retained owner-thread object token.
#[repr(C)]
pub struct DoptObject {
    _private: [u8; 0],
}
/// Opaque callback-frame token. It expires when the host invocation returns.
#[repr(C)]
pub struct DoptScope {
    _private: [u8; 0],
}

/// Sanitize typed evidence and publish a failure after all native borrows end.
/// Preserve the original kind/message when malformed evidence needs replacement.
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

/// Build finite registry metadata JSON, without running an operation.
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

/// Return ABI version 1.0; zero indicates a caught panic.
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
    /// Return descriptive registry metadata as an owned Value tree.
    fn dopt_describe(out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        new_value(out, adapter::describe()?)
    }
}

/// Return a stored error status, or a failure to read the error handle.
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
    /// Borrow length-delimited UTF-8 from a live error until error-free.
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
    /// Revalidate evidence before returning an owned tree, or owned None when unavailable.
    fn dopt_error_details(e: *const DoptError, out: *mut *mut DoptValue, error: *mut *mut DoptError)
        error = error; outputs = [out]; {
        let details = handles::with::<Fault, _>(e as usize, Kind::Error, |fault| {
            let details = sanitize_error_details(fault.details.clone());
            Ok(details.map(|details| Value::from(*details)).unwrap_or(Value::None))
        })?;
        new_value(out, details)
    }
}

/// Release an owned error, or intentionally leak it on a wrong-thread call.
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
export! { /// Construct a Boolean; reject bytes outside 0 and 1.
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
export! { /// Construct a real, preserving NaN and positive/negative infinity.
    fn dopt_value_new_real(v: f64, out: *mut *mut DoptValue) error = ptr::null_mut(); { new_value(out, Value::Real(v)) }
}
export! { /// Copy validated UTF-8 bytes, including embedded NUL bytes.
    fn dopt_value_new_text(utf8: *const c_char, len: usize, out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        new_value(out, Value::Text(pointers::text(utf8, len)?))
    }
}

export! { /// Copy checked real-array elements in logical row-major order.
    fn dopt_value_new_real_array(data: *const f64, data_len: usize, ndim: usize, shape: *const usize, strides: *const isize, out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        let (shape, data) = values::read_array(data, data_len, ndim, shape, strides)?;
        new_value(out, adapter::real_array(shape, data)?)
    }
}
export! { /// Copy checked Boolean-array elements; reject addressed bytes above 1.
    fn dopt_value_new_bool_array(data: *const u8, data_len: usize, ndim: usize, shape: *const usize, strides: *const isize, out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        let (shape, data) = values::read_array(data, data_len, ndim, shape, strides)?;
        if data.iter().any(|value| *value > 1) { return Err(Fault::input("Boolean byte must be 0 or 1")); }
        new_value(out, adapter::bool_array(shape, data)?)
    }
}
export! { /// Copy checked unsigned-index-array elements without narrowing.
    fn dopt_value_new_index_array(data: *const u64, data_len: usize, ndim: usize, shape: *const usize, strides: *const isize, out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        let (shape, data) = values::read_array(data, data_len, ndim, shape, strides)?;
        new_value(out, adapter::index_array(shape, data)?)
    }
}
export! { /// Construct an empty ordered list.
    fn dopt_value_new_list(out: *mut *mut DoptValue) error = ptr::null_mut(); { new_value(out, Value::List(Vec::new())) }
}
export! { /// Consume an owned item, including type/ownership-valid insertion failures.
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
export! { /// Consume an owned item and insert a unique UTF-8 key into a record.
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
export! { /// Copy an object reference into a new owned Value; borrow the input object.
    fn dopt_value_new_object(object: *mut DoptObject, out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        new_value(out, adapter::object_value(adapter::copy_object(object as usize)?))
    }
}
export! { /// Register a callback; transfer host user_data only after successful publication.
    fn dopt_value_new_callback(callback: *const DoptCallback, out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        callbacks::register(callback, out)
    }
}

/// Return a kind number, or the negative failure status for an invalid handle.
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
            #[doc = concat!("Read an exact ", $label, " value into caller storage; reject other kinds.")]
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

export! { /// Borrow text storage until parent mutation/free; do not append a terminator.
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
export! { /// Borrow typed row-major array data and shape until parent mutation/free.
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
export! { /// Return list length without converting another Value kind.
    fn dopt_value_list_len(v: *const DoptValue, len: *mut usize) error = ptr::null_mut(); {
        pointers::put(len, 0)?;
        let size = handles::with::<StoredValue, _>(v as usize, Kind::Value, |v| match v.value() {
            Value::List(items) => Ok(items.len()), _ => Err(Fault::expected("List")),
        })?;
        pointers::put(len, size)
    }
}
export! { /// Borrow a checked zero-based list entry until parent mutation/free.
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
export! { /// Return the number of unique insertion-ordered record entries.
    fn dopt_value_record_len(v: *const DoptValue, len: *mut usize) error = ptr::null_mut(); {
        pointers::put(len, 0)?;
        let size = handles::with::<StoredValue, _>(v as usize, Kind::Value, |v| adapter::record_len(v.value()))?;
        pointers::put(len, size)
    }
}
export! { /// Borrow one zero-based record key and entry until parent mutation/free.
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
export! { /// Borrow a unique UTF-8 record key; reject a missing key explicitly.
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
export! { /// Extract a new owned object reference without consuming the Value.
    fn dopt_value_as_object(v: *const DoptValue, retained_out: *mut *mut DoptObject) error = ptr::null_mut(); {
        clear(retained_out)?;
        let object = handles::with::<StoredValue, _>(v as usize, Kind::Value,
            |v| adapter::as_object(v.value()))?;
        Pending::new(Kind::Object, adapter::StoredObject::new(object))?.publish(retained_out)
    }
}
export! { /// Copy a borrowed Value into a separately owned handle. Both handles share the tree until one mutates.
    fn dopt_value_clone(v: *const DoptValue, out: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [out]; {
        clear(out)?;
        let stored = handles::with::<StoredValue, _>(v as usize, Kind::Value, |stored| Ok(stored.clone()))?;
        publish_value(out, stored)
    }
}
export! { /// Release an owned Value; reject borrowed tokens and leak wrong-thread tokens.
    fn dopt_value_free(v: *mut DoptValue) error = ptr::null_mut(); {
        if !v.is_null() {
            let value = handles::take::<StoredValue>(v as usize, Kind::Value)?;
            handles::drop_all(vec![Box::new(value)])?;
        }
        Ok(())
    }
}
export! { /// Add an atomic owned reference to an owner-thread object handle.
    fn dopt_object_retain(o: *mut DoptObject) error = ptr::null_mut(); { handles::retain(o as usize) }
}
export! { /// Release one object reference, dropping native state after the last reference.
    fn dopt_object_release(o: *mut DoptObject) error = ptr::null_mut(); {
        if !o.is_null() && handles::release_reference(o as usize)? {
            let object = handles::take::<adapter::StoredObject>(o as usize, Kind::Object)?;
            handles::drop_all(vec![Box::new(object)])?;
        }
        Ok(())
    }
}
export! { /// Borrow the object's class name until the last retained reference is released.
    fn dopt_object_class(o: *const DoptObject, utf8: *mut *const c_char, len: *mut usize) error = ptr::null_mut(); {
        pointers::put(utf8, ptr::null())?;
        pointers::put(len, 0)?;
        let (text, size) = handles::with::<adapter::StoredObject, _>(o as usize, Kind::Object,
            |object| Ok(pointers::string_view(&object.class)))?;
        pointers::put(utf8, text)?;
        pointers::put(len, size)
    }
}

/// Publish result and warnings atomically with respect to validation failures.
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

export! { /// Run a named safe-bridge operation; preserve native termination result fields.
    fn dopt_call(op: *const c_char, op_len: usize, args: *const DoptValue, result: *mut *mut DoptValue, warnings: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [result, warnings]; {
        clear(result)?;
        clear(warnings)?;
        let name = pointers::text(op, op_len)?;
        let args = copy_value(args)?;
        let (value, warning_values) = adapter::call(&name, &args)?;
        publish_call(value, warning_values, result, warnings)
    }
}
export! { /// Construct a registered native class through the safe bridge.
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
export! { /// Call a native object method; reentrant native locks report Busy.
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
export! { /// Run a counted native probe within a live host callback frame.
    fn dopt_scope_request(s: *mut DoptScope, service: *const c_char, len: usize, args: *const DoptValue, result: *mut *mut DoptValue, error: *mut *mut DoptError) error = error; outputs = [result]; {
        clear(result)?;
        let name = pointers::text(service, len)?;
        let args = copy_value(args)?;
        new_value(result, callbacks::scope_request(s as usize, &name, &args)?)
    }
}
export! { /// Save a UTF-8 failure message in the current callback frame.
    fn dopt_scope_set_message(s: *mut DoptScope, utf8: *const c_char, len: usize) error = ptr::null_mut(); {
        let text = pointers::text(utf8, len)?;
        callbacks::set_message(s as usize, text)
    }
}
export! { /// Snapshot process leak/panic counters and current handle-domain counts.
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
