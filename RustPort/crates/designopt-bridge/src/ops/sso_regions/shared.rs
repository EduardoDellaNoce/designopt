//! Checked copies and callback conversion shared by this operation family.

use crate::{
    Args, BridgeError, BridgeResult, CallScope, CallbackRef, FailureLatch, ObjectCell, Param,
    ParamKind, Value,
};
use designopt_core::{DesignBox, DesignEvaluation, DesignOptError};
use ndarray::{Array1, Array2};
use std::{cell::RefCell, rc::Rc};

/// Shared observational callback state. This never changes native mathematical state.
#[derive(Clone, Default)]
pub(super) struct LatchSlot(Rc<RefCell<FailureLatch>>);
impl LatchSlot {
    /// Attach callbacks to the current outer operation's first-failure latch.
    pub(super) fn activate(&self, context: &crate::CallContext) {
        *self.0.borrow_mut() = context.failure_latch.clone();
    }
    /// Copy the current operation latch before calling the host.
    pub(super) fn latch(&self) -> FailureLatch {
        self.0.borrow().clone()
    }
    /// Attach one operation until its guard drops. Nested operations restore their enclosing latch.
    pub(super) fn scoped(&self, latch: &FailureLatch) -> LatchGuard {
        let previous = self.0.replace(latch.clone());
        LatchGuard {
            slot: self.clone(),
            previous,
        }
    }
    /// Invoke a host with copied positional arguments.
    pub(super) fn invoke(&self, callback: &CallbackRef, values: Vec<Value>) -> BridgeResult<Value> {
        invoke(callback, values, &self.latch())
    }
}

/// Restore one observational callback latch during return or unwinding.
pub(super) struct LatchGuard {
    slot: LatchSlot,
    previous: FailureLatch,
}
impl Drop for LatchGuard {
    /// Restore the enclosing operation without touching numerical state.
    fn drop(&mut self) {
        self.slot.0.replace(self.previous.clone());
    }
}
/// Keep shared graph activations alive and restore them in reverse order, including repeated child handles.
#[derive(Default)]
pub(super) struct Activation(pub(super) Vec<LatchGuard>);
impl Activation {
    /// Join a child activation without restoring any of its guards early.
    pub(super) fn append(&mut self, mut other: Self) {
        self.0.append(&mut other.0);
    }
}
impl Drop for Activation {
    /// Reverse activation order so aliases restore the original enclosing latch exactly once per guard.
    fn drop(&mut self) {
        while self.0.pop().is_some() {}
    }
}

/// Convert one typed value without accepting Boolean reals or fractional integers.
pub(super) trait ReadValue: Sized {
    /// Return a checked owned native value or a type error.
    fn read(value: &Value) -> BridgeResult<Self>;
}

/// Copy a value into its declared native type. Optional None remains unavailable.
pub(super) fn read<T: ReadValue>(value: &Value) -> BridgeResult<T> {
    T::read(value)
}

macro_rules! scalar_read {
    ($type:ty, $method:ident) => {
        impl ReadValue for $type {
            /// Extract the exact scalar domain declared by the bridge.
            fn read(value: &Value) -> BridgeResult<Self> {
                value.$method()
            }
        }
    };
}
scalar_read!(f64, as_real);
scalar_read!(bool, as_bool);
scalar_read!(usize, as_usize);
scalar_read!(u64, as_uint);
impl ReadValue for u32 {
    /// Extract an unsigned 32-bit integer, rejecting overflow and real variants.
    fn read(value: &Value) -> BridgeResult<Self> {
        u32::try_from(value.as_uint()?)
            .map_err(|_| BridgeError::invalid("integer exceeds u32 range"))
    }
}
impl ReadValue for String {
    /// Copy UTF-8 text without converting arbitrary values to strings.
    fn read(value: &Value) -> BridgeResult<Self> {
        Ok(value.as_text()?.into())
    }
}
impl<T: ReadValue> ReadValue for Option<T> {
    /// Preserve explicit None; otherwise extract the declared inner domain.
    fn read(value: &Value) -> BridgeResult<Self> {
        if matches!(value, Value::None) {
            Ok(None)
        } else {
            T::read(value).map(Some)
        }
    }
}
impl<T: ReadValue> ReadValue for Vec<T> {
    /// Copy a list in order. Typed index arrays also supply strict integer elements.
    fn read(value: &Value) -> BridgeResult<Self> {
        match value {
            Value::IndexArray { shape, data } if shape.len() == 1 => {
                data.iter().map(|v| T::read(&Value::UInt(*v))).collect()
            }
            Value::BoolArray { shape, data } if shape.len() == 1 => {
                data.iter().map(|v| T::read(&Value::Bool(*v))).collect()
            }
            _ => value.as_list()?.iter().map(T::read).collect(),
        }
    }
}
impl<A: ReadValue, B: ReadValue> ReadValue for (A, B) {
    /// Read exactly two ordered values, preserving each scalar domain.
    fn read(value: &Value) -> BridgeResult<Self> {
        let values = value.as_list()?;
        if values.len() != 2 {
            return Err(BridgeError::invalid("expected exactly two values"));
        }
        Ok((A::read(&values[0])?, B::read(&values[1])?))
    }
}
impl ReadValue for Array1<f64> {
    /// Copy a one-dimensional real array, retaining nonfinite values for native validation.
    fn read(value: &Value) -> BridgeResult<Self> {
        let (shape, data) = value.as_real_array()?;
        if shape.len() != 1 {
            return Err(BridgeError::invalid(
                "expected a one-dimensional real array",
            ));
        }
        Ok(Array1::from_vec(data.to_vec()))
    }
}
impl ReadValue for Array2<f64> {
    /// Copy a two-dimensional real matrix. Rows represent samples.
    fn read(value: &Value) -> BridgeResult<Self> {
        let (shape, data) = value.as_real_array()?;
        if shape.len() != 2 {
            return Err(BridgeError::invalid(
                "expected a two-dimensional real array",
            ));
        }
        Array2::from_shape_vec((shape[0], shape[1]), data.to_vec())
            .map_err(|e| BridgeError::invalid(e.to_string()))
    }
}
impl ReadValue for Array1<bool> {
    /// Copy strict Boolean labels. Numeric labels cannot become Boolean evidence.
    fn read(value: &Value) -> BridgeResult<Self> {
        let (shape, data) = value.as_bool_array()?;
        if shape.len() != 1 {
            return Err(BridgeError::invalid(
                "expected a one-dimensional Boolean array",
            ));
        }
        Ok(Array1::from_vec(data.to_vec()))
    }
}

/// Read a one-dimensional real vector from a required argument.
pub(super) fn vector(value: &Value) -> BridgeResult<Array1<f64>> {
    read(value)
}
/// Read a sample-major real matrix from a required argument.
pub(super) fn matrix(value: &Value) -> BridgeResult<Array2<f64>> {
    read(value)
}
/// Read a scalar or vector for native scalar expansion. None remains unavailable.
pub(super) fn scalar_vector(value: &Value) -> BridgeResult<Option<Array1<f64>>> {
    if matches!(value, Value::None) {
        return Ok(None);
    }
    if let Value::RealArray { shape, data } = value {
        if shape.len() <= 1 {
            return Ok(Some(Array1::from_vec(data.clone())));
        }
        return Err(BridgeError::invalid("expected a real scalar or vector"));
    }
    Ok(Some(Array1::from_vec(vec![value.as_real()?])))
}
/// Borrow and copy the canonical native DesignBox state owned by core.
pub(super) fn design_box(value: &Value) -> BridgeResult<DesignBox> {
    value.as_object()?.with::<DesignBox, _>(|v| Ok(v.clone()))
}
/// Borrow and copy the canonical native DesignEvaluation state owned by core.
pub(super) fn evaluation(value: &Value) -> BridgeResult<DesignEvaluation> {
    value
        .as_object()?
        .with::<DesignEvaluation, _>(|v| Ok(v.clone()))
}
/// Own a copied canonical native box. The core class supplies its public methods.
pub(super) fn box_value(value: &DesignBox) -> Value {
    Value::Object(ObjectCell::new("DesignBox", value.clone()))
}
/// Own a copied canonical native evaluation. Disabled evidence remains None at its caller.
pub(super) fn evaluation_value(value: &DesignEvaluation) -> Value {
    Value::Object(ObjectCell::new("DesignEvaluation", value.clone()))
}
/// Replace a known record field or append a new derived field without duplicates.
pub(super) fn set(record: &mut Value, key: &str, value: Value) -> BridgeResult<()> {
    let Value::Record(entries) = record else {
        return Err(BridgeError::type_error("expected result record"));
    };
    if let Some(entry) = entries.iter_mut().find(|(name, _)| name == key) {
        entry.1 = value;
    } else {
        entries.push((key.into(), value));
    }
    Ok(())
}
/// Require a named field and preserve its absence as an explicit input error.
pub(super) fn required<'a>(value: &'a Value, name: &str) -> BridgeResult<&'a Value> {
    value
        .field(name)?
        .ok_or_else(|| BridgeError::invalid(format!("result requires {name}")))
}
/// Read an omitted argument using a native scalar default.
pub(super) fn default<T: ReadValue>(args: &Args, name: &str, fallback: T) -> BridgeResult<T> {
    args.get(name)
        .map(read)
        .transpose()
        .map(|value| value.unwrap_or(fallback))
}
/// Convert a required positional parameter into registry metadata.
pub(super) const fn p(name: &'static str, kind: ParamKind) -> Param {
    Param {
        name,
        kind,
        required: true,
        keyword_only: false,
        default_doc: None,
    }
}
/// Convert an optional positional parameter into registry metadata.
pub(super) const fn o(name: &'static str, kind: ParamKind, doc: &'static str) -> Param {
    Param {
        name,
        kind,
        required: false,
        keyword_only: false,
        default_doc: Some(doc),
    }
}
/// Convert an optional keyword-only parameter into registry metadata.
pub(super) const fn k(name: &'static str, kind: ParamKind, doc: &'static str) -> Param {
    Param {
        name,
        kind,
        required: false,
        keyword_only: true,
        default_doc: Some(doc),
    }
}
/// Invoke one host callback with positional arguments and one operation-wide failure latch.
pub(super) fn invoke(
    callback: &CallbackRef,
    values: Vec<Value>,
    latch: &FailureLatch,
) -> BridgeResult<Value> {
    callback.call(
        &Value::List(values),
        &mut CallScope::new(latch.clone(), None),
    )
}
/// Convert bridge adapter failures for a native callback boundary. The shared latch preserves host failure identity.
pub(super) fn native_callback(error: BridgeError) -> DesignOptError {
    DesignOptError::Evaluation(error.message)
}
/// Return optional object state through checked native type borrowing.
pub(super) fn cloned<T: Clone + 'static>(value: &Value) -> BridgeResult<T> {
    value.as_object()?.with::<T, _>(|v| Ok(v.clone()))
}

/// Synchronous adapter for borrowed native scope services. No borrowed state escapes the host callback.
pub(super) struct Services<F>(pub(super) F);
impl<F: FnMut(&str, &Value) -> BridgeResult<Value>> crate::ScopeServices for Services<F> {
    /// Dispatch raw service arguments to the current counted native probe.
    fn request(&mut self, service: &str, args: &Value) -> BridgeResult<Value> {
        (self.0)(service, args)
    }
}
