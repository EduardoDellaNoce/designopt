//! Owned bridge values and stable Boolean byte views for C.
use super::{
    checked::{Layout, MAX_RANK},
    pointers,
    status::{Fault, Result},
};
use designopt_bridge::Value;
use std::ffi::c_void;

/// Keep native data and a C-compatible byte view for Boolean arrays.
#[derive(Clone)]
pub(crate) struct StoredValue {
    pub(crate) value: Value,
    bool_data: Vec<u8>,
}
impl StoredValue {
    /// Own a bridge Value. Keep Boolean bytes stable until this value mutates.
    pub(crate) fn new(value: Value) -> Self {
        let bool_data = match &value {
            Value::BoolArray { data, .. } => data.iter().copied().map(u8::from).collect(),
            _ => Vec::new(),
        };
        Self { value, bool_data }
    }
}

/// Read one array and copy logical elements to row-major owned storage.
/// Zero logical elements accept NULL data even with a nonzero capacity.
///
/// # Safety
/// Nonempty shape/stride/data spans must be readable initialized allocations.
/// Host data must remain unchanged for this synchronous copy.
pub(crate) unsafe fn read_array<T: Copy>(
    data: *const T,
    data_len: usize,
    ndim: usize,
    shape: *const usize,
    strides: *const isize,
) -> Result<(Vec<usize>, Vec<T>)> {
    if ndim > MAX_RANK {
        return Err(Fault::input("array rank exceeds 32"));
    }
    // SAFETY: The caller supplies ndim readable shape elements; rank is bounded.
    let shape = unsafe { pointers::read_slice(shape, ndim)? };
    let strides = if strides.is_null() {
        None
    } else {
        // SAFETY: Non-NULL strides identifies ndim readable element strides.
        Some(unsafe { pointers::read_slice(strides, ndim)? })
    };
    let layout = Layout::new::<T>(shape, strides, data_len)?;
    let output = if layout.count == 0 {
        Vec::new()
    } else {
        // SAFETY: The host guarantees the full readable allocation. Layout
        // checked every addressed element, byte bounds, and pointer arithmetic.
        let source = unsafe { pointers::read_slice(data, data_len)? };
        layout.gather(source)
    };
    Ok((layout.shape, output))
}

/// Borrow array shape and typed C storage; reject non-array Values.
pub(crate) fn array_view(stored: &StoredValue) -> Result<(usize, *const usize, *const c_void)> {
    let (shape, data) = match &stored.value {
        Value::RealArray { shape, data } => (shape, pointers::data_view(data)),
        Value::BoolArray { shape, .. } => (shape, pointers::data_view(&stored.bool_data)),
        Value::IndexArray { shape, data } => (shape, pointers::data_view(data)),
        _ => return Err(Fault::expected("array")),
    };
    Ok((
        shape.len(),
        if shape.is_empty() {
            std::ptr::null()
        } else {
            shape.as_ptr()
        },
        data,
    ))
}
