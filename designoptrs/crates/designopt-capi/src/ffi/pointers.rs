//! Host pointer reads and writes. Callers provide valid storage per designopt.h.
use super::{
    checked,
    status::{Fault, Result},
};
use std::ffi::{c_char, c_void};

/// Check alignment, non-NULL storage, byte bounds, and address overflow.
/// This cannot prove that a foreign allocation exists or is writable.
pub(crate) fn span<T>(ptr: *const T, len: usize) -> Result<()> {
    let bytes = checked::bytes::<T>(len)?;
    if len == 0 {
        return Ok(());
    }
    if ptr.is_null() || !(ptr as usize).is_multiple_of(std::mem::align_of::<T>()) {
        return Err(Fault::misuse("NULL or misaligned host pointer"));
    }
    (ptr as usize)
        .checked_add(bytes)
        .ok_or_else(|| Fault::misuse("host pointer span wraps the address space"))?;
    Ok(())
}

/// Borrow a host slice. Empty spans accept NULL and produce an empty slice.
///
/// # Safety
/// `ptr` must identify initialized, readable `len` elements in one allocation.
/// The caller must prevent mutation for the returned borrow's duration.
pub(crate) unsafe fn read_slice<'a, T>(ptr: *const T, len: usize) -> Result<&'a [T]> {
    span(ptr, len)?;
    if len == 0 {
        Ok(&[])
    } else {
        // SAFETY: The caller guarantees the allocation and read lifetime;
        // span checked alignment, non-NULL, isize byte limits, and wrapping.
        Ok(unsafe { std::slice::from_raw_parts(ptr, len) })
    }
}

/// Copy and validate length-delimited UTF-8. Embedded NUL bytes are kept.
///
/// # Safety
/// `ptr` must identify `len` readable bytes, with no concurrent mutation.
pub(crate) unsafe fn text(ptr: *const c_char, len: usize) -> Result<String> {
    // SAFETY: The caller provides readable bytes for the stated span.
    let bytes = unsafe { read_slice(ptr.cast::<u8>(), len)? };
    std::str::from_utf8(bytes)
        .map(str::to_owned)
        .map_err(|_| Fault::input("text is not valid UTF-8"))
}

/// Write one initialized output after validating its pointer arithmetic.
///
/// # Safety
/// `out` must identify writable aligned storage for `T`, without aliases.
pub(crate) unsafe fn put<T>(out: *mut T, value: T) -> Result<()> {
    span(out, 1)?;
    // SAFETY: The caller guarantees valid writable output storage; span checks
    // the non-NULL, alignment, and byte arithmetic requirements.
    unsafe { out.write(value) };
    Ok(())
}

/// Return a borrowed byte view without adding a NUL terminator.
pub(crate) fn string_view(text: &str) -> (*const c_char, usize) {
    (text.as_ptr().cast(), text.len())
}

/// Return row-major array storage as an untyped borrowed pointer.
pub(crate) fn data_view<T>(data: &[T]) -> *const c_void {
    if data.is_empty() {
        std::ptr::null()
    } else {
        data.as_ptr().cast()
    }
}
