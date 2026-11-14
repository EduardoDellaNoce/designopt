//! Typed surrogate conversion. Numerical values never pass through JSON.

use crate::{Args, BridgeError, BridgeResult, CallbackRef, Value};
use ndarray::{Array1, Array2, ArrayBase, Data, Dimension};
use serde::Serialize;

/// Extract a checked scalar, optional value, or sequence from its typed bridge value.
pub(super) trait Extract: Sized {
    /// Reject Boolean reals and fractional integers. Return an owned native value.
    fn extract(value: &Value) -> BridgeResult<Self>;
}

/// Apply the numerical scalar contract using the destination field's actual Rust type.
pub(super) fn checked_extract<T: Extract>(value: &Value) -> BridgeResult<T> {
    T::extract(value)
}

macro_rules! extract_scalar {
    ($type:ty, $method:ident) => {
        impl Extract for $type {
            /// Extract the exact scalar domain through the shared checked bridge conversion.
            fn extract(value: &Value) -> BridgeResult<Self> {
                value.$method()
            }
        }
    };
}
extract_scalar!(f64, as_real);
extract_scalar!(bool, as_bool);
extract_scalar!(usize, as_usize);
extract_scalar!(u64, as_uint);
extract_scalar!(i64, as_int);
impl Extract for u32 {
    /// Accept an integer in the unsigned 32-bit domain.
    fn extract(value: &Value) -> BridgeResult<Self> {
        u32::try_from(value.as_uint()?).map_err(|_| BridgeError::invalid("integer exceeds u32"))
    }
}
impl Extract for i32 {
    /// Accept an integer in the signed 32-bit status-code domain.
    fn extract(value: &Value) -> BridgeResult<Self> {
        i32::try_from(value.as_int()?).map_err(|_| BridgeError::invalid("integer exceeds i32"))
    }
}
impl Extract for String {
    /// Copy a text value without numeric coercion.
    fn extract(value: &Value) -> BridgeResult<Self> {
        Ok(value.as_text()?.to_owned())
    }
}
impl<T: Extract> Extract for Option<T> {
    /// Preserve explicit None as unavailable.
    fn extract(value: &Value) -> BridgeResult<Self> {
        if matches!(value, Value::None) {
            Ok(None)
        } else {
            T::extract(value).map(Some)
        }
    }
}
impl<T: Extract> Extract for Vec<T> {
    /// Read a list or a rank-one typed array, preserving element validation.
    fn extract(value: &Value) -> BridgeResult<Self> {
        match value {
            Value::List(values) => values.iter().map(T::extract).collect(),
            Value::RealArray { shape, data } if shape.len() == 1 => {
                data.iter().map(|&v| T::extract(&Value::Real(v))).collect()
            }
            Value::IndexArray { shape, data } if shape.len() == 1 => {
                data.iter().map(|&v| T::extract(&Value::UInt(v))).collect()
            }
            Value::BoolArray { shape, data } if shape.len() == 1 => {
                data.iter().map(|&v| T::extract(&Value::Bool(v))).collect()
            }
            _ => Err(BridgeError::type_error(
                "expected a list or rank-one typed array",
            )),
        }
    }
}
impl<A: Extract, B: Extract> Extract for (A, B) {
    /// Read exactly two typed fields, such as one parameter bound pair.
    fn extract(value: &Value) -> BridgeResult<Self> {
        let items = value.as_list()?;
        if items.len() != 2 {
            return Err(BridgeError::invalid("expected two values"));
        }
        Ok((A::extract(&items[0])?, B::extract(&items[1])?))
    }
}

/// Copy one sample-major matrix. Rank and shape are checked before native work.
pub(super) fn matrix(value: &Value) -> BridgeResult<Array2<f64>> {
    let (shape, data) = value.as_real_array()?;
    if shape.len() != 2 {
        return Err(BridgeError::type_error("expected a rank-two real array"));
    }
    Array2::from_shape_vec((shape[0], shape[1]), data.to_vec())
        .map_err(|e| BridgeError::invalid(e.to_string()))
}

/// Move one sample-major matrix out of an owned callback result. Checks and errors equal `matrix`.
pub(super) fn owned_matrix(value: Value) -> BridgeResult<Array2<f64>> {
    let (shape, _) = value.as_real_array()?;
    if shape.len() != 2 {
        return Err(BridgeError::type_error("expected a rank-two real array"));
    }
    let Value::RealArray { shape, data } = value else {
        unreachable!("checked real array")
    };
    Array2::from_shape_vec((shape[0], shape[1]), data)
        .map_err(|e| BridgeError::invalid(e.to_string()))
}

/// Copy one real vector. None is handled by the owning optional argument.
pub(super) fn vector(value: &Value) -> BridgeResult<Array1<f64>> {
    let (shape, data) = value.as_real_array()?;
    if shape.len() != 1 {
        return Err(BridgeError::type_error("expected a rank-one real array"));
    }
    Ok(Array1::from_vec(data.to_vec()))
}

/// Read an optional matrix without replacing unavailable evidence with an empty array.
pub(super) fn optional_matrix(value: Option<&Value>) -> BridgeResult<Option<Array2<f64>>> {
    value
        .filter(|v| !matches!(v, Value::None))
        .map(matrix)
        .transpose()
}

/// Read an optional vector without replacing unavailable evidence with zeros.
pub(super) fn optional_vector(value: Option<&Value>) -> BridgeResult<Option<Array1<f64>>> {
    value
        .filter(|v| !matches!(v, Value::None))
        .map(vector)
        .transpose()
}

/// Read a supplied scalar or return the binding default when omitted.
pub(super) fn defaulted<T: Extract>(args: &Args, name: &str, default: T) -> BridgeResult<T> {
    args.get(name).map(T::extract).unwrap_or(Ok(default))
}

/// Copy an optional callback handle. No callback can leave its creating thread.
pub(super) fn callback(args: &Args, name: &str) -> BridgeResult<Option<CallbackRef>> {
    args.optional(name)
        .map(|v| v.as_callback().cloned())
        .transpose()
}

/// Copy native outputs into typed bridge values, preserving None and floating-point bits.
pub(super) trait ToValue {
    /// Return an owned typed value. Arrays keep sample-major logical order.
    fn to_value(&self) -> Value;
    /// Return the same typed value as `to_value`, consuming `self`.
    /// Owned trees (Value, Record, List, and containers of them) move instead of copying.
    /// Borrowed inputs, arrays, and scalars keep the copying conversion.
    fn into_value(self) -> Value
    where
        Self: Sized,
    {
        self.to_value()
    }
}
impl ToValue for Value {
    /// Clone an already typed value.
    fn to_value(&self) -> Value {
        self.clone()
    }
    /// Move an already typed value without a copy.
    fn into_value(self) -> Value {
        self
    }
}
impl<T: ToValue + ?Sized> ToValue for &T {
    /// Copy a borrowed native output using its owning type's conversion.
    fn to_value(&self) -> Value {
        (*self).to_value()
    }
}
macro_rules! scalar_value {
    ($type:ty, $variant:ident) => {
        impl ToValue for $type {
            /// Copy a scalar with its original numerical kind.
            fn to_value(&self) -> Value {
                Value::$variant((*self).into())
            }
        }
    };
}
scalar_value!(f64, Real);
scalar_value!(bool, Bool);
scalar_value!(u64, UInt);
scalar_value!(u32, UInt);
scalar_value!(i64, Int);
scalar_value!(i32, Int);
impl ToValue for usize {
    /// Copy a native index as an unsigned bridge integer.
    fn to_value(&self) -> Value {
        Value::UInt(*self as u64)
    }
}
impl ToValue for str {
    /// Copy UTF-8 text without case changes.
    fn to_value(&self) -> Value {
        Value::Text(self.to_owned())
    }
}
impl ToValue for String {
    /// Copy UTF-8 text without case changes.
    fn to_value(&self) -> Value {
        self.as_str().to_value()
    }
}
impl<T: ToValue> ToValue for Option<T> {
    /// Keep unavailable values distinct from all numerical values.
    fn to_value(&self) -> Value {
        self.as_ref().map_or(Value::None, ToValue::to_value)
    }
    /// Move an available value with its own consuming conversion.
    fn into_value(self) -> Value {
        self.map_or(Value::None, ToValue::into_value)
    }
}
impl<T: ToValue> ToValue for Vec<T> {
    /// Keep ordinary native vectors as lists when the Python contract returns a list.
    fn to_value(&self) -> Value {
        Value::List(self.iter().map(ToValue::to_value).collect())
    }
    /// Move each element with its own consuming conversion.
    fn into_value(self) -> Value {
        Value::List(self.into_iter().map(ToValue::into_value).collect())
    }
}
impl<T: ToValue> ToValue for [T] {
    /// Copy a native slice as an ordered list.
    fn to_value(&self) -> Value {
        Value::List(self.iter().map(ToValue::to_value).collect())
    }
}
impl<A: ToValue, B: ToValue> ToValue for (A, B) {
    /// Copy a documented pair as a two-element list.
    fn to_value(&self) -> Value {
        Value::List(vec![self.0.to_value(), self.1.to_value()])
    }
}

/// Select the typed array storage for one native array element kind.
pub(super) trait ArrayElement: Clone {
    /// Build a row-major array with the supplied checked native shape.
    fn array(shape: Vec<usize>, values: Vec<Self>) -> Value;
}
impl ArrayElement for f64 {
    /// Copy real array storage without serializing its numbers.
    fn array(shape: Vec<usize>, data: Vec<Self>) -> Value {
        Value::RealArray { shape, data }
    }
}
impl ArrayElement for bool {
    /// Copy Boolean array storage without integer coercion.
    fn array(shape: Vec<usize>, data: Vec<Self>) -> Value {
        Value::BoolArray { shape, data }
    }
}
impl ArrayElement for usize {
    /// Copy native indices into unsigned 64-bit storage.
    fn array(shape: Vec<usize>, values: Vec<Self>) -> Value {
        Value::IndexArray {
            shape,
            data: values.into_iter().map(|v| v as u64).collect(),
        }
    }
}
impl ArrayElement for u32 {
    /// Copy polynomial exponents into unsigned 64-bit storage.
    fn array(shape: Vec<usize>, values: Vec<Self>) -> Value {
        Value::IndexArray {
            shape,
            data: values.into_iter().map(u64::from).collect(),
        }
    }
}
impl<S: Data, D: Dimension> ToValue for ArrayBase<S, D>
where
    S::Elem: ArrayElement,
{
    /// Copy logical array iteration order, including noncontiguous native views.
    fn to_value(&self) -> Value {
        S::Elem::array(self.shape().to_vec(), self.iter().cloned().collect())
    }
}

/// A small ordered result builder. Duplicate keys remain a bridge validation error.
pub(super) struct Record(Vec<(String, Value)>);
impl Record {
    /// Start an empty result record.
    pub(super) fn new() -> Self {
        Self(Vec::new())
    }
    /// Store one documented field, preserving its typed representation.
    /// An owned Value, Record, or List moves into the record. A borrowed value is copied.
    pub(super) fn set_item(&mut self, key: &str, value: impl ToValue) -> BridgeResult<()> {
        if let Some((_, previous)) = self.0.iter_mut().find(|(name, _)| name == key) {
            *previous = value.into_value();
        } else {
            self.0.push((key.to_owned(), value.into_value()));
        }
        Ok(())
    }
    /// Add fields from native serialized evidence without JSON conversion.
    pub(super) fn update(&mut self, value: Value) -> BridgeResult<()> {
        value.as_record()?;
        let Value::Record(entries) = value else {
            unreachable!("checked record")
        };
        for (key, value) in entries {
            self.set_item(&key, value)?;
        }
        Ok(())
    }
    /// Return the ordered result tree.
    pub(super) fn finish(self) -> Value {
        Value::Record(self.0)
    }
}
impl ToValue for Record {
    /// Copy a nested record.
    fn to_value(&self) -> Value {
        Value::Record(self.0.clone())
    }
    /// Move a nested record without a copy.
    fn into_value(self) -> Value {
        self.finish()
    }
}

/// Ordered nested result list with the same conversion rules as a record field.
pub(super) struct List(Vec<Value>);
impl List {
    /// Start an empty list.
    pub(super) fn new() -> Self {
        Self(Vec::new())
    }
    /// Store one typed result in the list. An owned Value, Record, or List moves; a borrowed value is copied.
    pub(super) fn append(&mut self, value: impl ToValue) -> BridgeResult<()> {
        self.0.push(value.into_value());
        Ok(())
    }
}
impl ToValue for List {
    /// Copy an ordered result list.
    fn to_value(&self) -> Value {
        Value::List(self.0.clone())
    }
    /// Move an ordered result list without a copy.
    fn into_value(self) -> Value {
        Value::List(self.0)
    }
}

/// Serialize existing native diagnostic contracts directly into a typed Value tree.
/// Native Serde names stay exact. NaN, infinity, integer width, and unavailable values survive.
pub(super) fn evidence(value: &(impl Serialize + ?Sized)) -> BridgeResult<Value> {
    crate::ops::evidence::to_value(value)
}
