//! Owned bridge values. Real scalars and arrays retain all IEEE 754 bit patterns.
//!
//! Arrays use row-major data. Rank-zero arrays contain one element. An array
//! with a zero dimension contains no elements. Public enum variants permit
//! direct native construction; call `validate` at every external boundary.
//!
//! Boundary rules for hosts:
//! - Inputs are copied; native code never keeps a borrowed host array. The copy prevents a callback from changing
//!   retained algorithm state, at the cost of one copy per crossing.
//! - Real values keep NaN and signed infinity. A missing value is `Value::None`, never a number.
//!   A Boolean scalar is not a real number, and an integer control requires an integer value.
//! - A text that names one choice of a fixed set, such as a method, a metric, or a policy, follows the choice-name
//!   rule of `designopt_core::choice_names`: ASCII `A` to `Z` are lowered and `_` reads as `-`. The bridge passes
//!   the canonical name to the native code. Option keys and record keys stay exact.
//! - `PlainValue` holds no object or callback, so it can cross threads as owned data. Evaluator metadata uses it:
//!   a host attaches a plain tree to a `DesignEvaluation` (`metadata` keyword) or returns one from
//!   `evaluator_snapshot` and `start_batch_row_metadata`, and gets the same tree back from `evaluation_metadata`,
//!   `evaluator_snapshot`, and the `metadata` getter. An object or a callback in such a tree is a type error.

use crate::{BridgeError, BridgeResult, CallbackRef, ObjectRef};

/// Typed value tags. The discriminants match C ABI version 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum ValueKind {
    None = 0,
    Bool = 1,
    Int = 2,
    UInt = 3,
    Real = 4,
    Text = 5,
    List = 6,
    Record = 7,
    RealArray = 8,
    BoolArray = 9,
    IndexArray = 10,
    Object = 11,
    Callback = 12,
}

/// An owned typed tree. None, zero, infinity, and NaN remain distinct.
#[derive(Clone, Debug)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Real(f64),
    Text(String),
    List(Vec<Value>),
    Record(Vec<(String, Value)>),
    RealArray { shape: Vec<usize>, data: Vec<f64> },
    BoolArray { shape: Vec<usize>, data: Vec<bool> },
    IndexArray { shape: Vec<usize>, data: Vec<u64> },
    Object(ObjectRef),
    Callback(CallbackRef),
}

/// A shareable tree without objects or callbacks. Conversion preserves real bits.
/// PartialEq uses ordinary floating-point equality, including NaN != NaN.
#[derive(Clone, Debug, PartialEq)]
pub enum PlainValue {
    None,
    Bool(bool),
    Int(i64),
    UInt(u64),
    Real(f64),
    Text(String),
    List(Vec<PlainValue>),
    Record(Vec<(String, PlainValue)>),
    RealArray { shape: Vec<usize>, data: Vec<f64> },
    BoolArray { shape: Vec<usize>, data: Vec<bool> },
    IndexArray { shape: Vec<usize>, data: Vec<u64> },
}

impl PlainValue {
    /// Validate unique record keys and array shapes throughout a plain tree.
    /// Accept None and all real bit patterns. No object or callback variant exists.
    pub fn validate(&self) -> BridgeResult<()> {
        match self {
            Self::List(values) => {
                for value in values {
                    value.validate()?;
                }
            }
            Self::Record(entries) => {
                for (index, (key, value)) in entries.iter().enumerate() {
                    if entries[..index].iter().any(|(previous, _)| previous == key) {
                        return Err(BridgeError::invalid(format!("duplicate record key: {key}")));
                    }
                    value.validate()?;
                }
            }
            Self::RealArray { shape, data } => check_array(shape, data.len(), 8)?,
            Self::BoolArray { shape, data } => check_array(shape, data.len(), 1)?,
            Self::IndexArray { shape, data } => check_array(shape, data.len(), 8)?,
            _ => {}
        }
        Ok(())
    }
}

impl Value {
    /// Return the exact variant tag without numeric coercion.
    pub fn kind(&self) -> ValueKind {
        match self {
            Self::None => ValueKind::None,
            Self::Bool(_) => ValueKind::Bool,
            Self::Int(_) => ValueKind::Int,
            Self::UInt(_) => ValueKind::UInt,
            Self::Real(_) => ValueKind::Real,
            Self::Text(_) => ValueKind::Text,
            Self::List(_) => ValueKind::List,
            Self::Record(_) => ValueKind::Record,
            Self::RealArray { .. } => ValueKind::RealArray,
            Self::BoolArray { .. } => ValueKind::BoolArray,
            Self::IndexArray { .. } => ValueKind::IndexArray,
            Self::Object(_) => ValueKind::Object,
            Self::Callback(_) => ValueKind::Callback,
        }
    }

    /// Build an ordered record. Reject duplicate keys and invalid nested values.
    pub fn record(entries: Vec<(String, Value)>) -> BridgeResult<Self> {
        let value = Self::Record(entries);
        value.validate()?;
        Ok(value)
    }

    /// Build a real array from a checked shape and row-major data, including nonfinite values.
    pub fn real_array(shape: Vec<usize>, data: Vec<f64>) -> BridgeResult<Self> {
        check_array(&shape, data.len(), std::mem::size_of::<f64>())?;
        Ok(Self::RealArray { shape, data })
    }

    /// Build a Boolean array from a checked shape and row-major Boolean data.
    pub fn bool_array(shape: Vec<usize>, data: Vec<bool>) -> BridgeResult<Self> {
        check_array(&shape, data.len(), std::mem::size_of::<bool>())?;
        Ok(Self::BoolArray { shape, data })
    }

    /// Build an index array from a checked shape and row-major unsigned integer data.
    pub fn index_array(shape: Vec<usize>, data: Vec<u64>) -> BridgeResult<Self> {
        check_array(&shape, data.len(), std::mem::size_of::<u64>())?;
        Ok(Self::IndexArray { shape, data })
    }

    /// Check record uniqueness, array sizes, and owner threads throughout this tree.
    /// Nonfinite reals remain valid. Native operations own finite-domain restrictions.
    pub fn validate(&self) -> BridgeResult<()> {
        match self {
            Self::List(values) => {
                for value in values {
                    value.validate()?;
                }
            }
            Self::Record(entries) => {
                for (index, (key, value)) in entries.iter().enumerate() {
                    if entries[..index].iter().any(|(previous, _)| previous == key) {
                        return Err(BridgeError::invalid(format!("duplicate record key: {key}")));
                    }
                    value.validate()?;
                }
            }
            Self::RealArray { shape, data } => check_array(shape, data.len(), 8)?,
            Self::BoolArray { shape, data } => check_array(shape, data.len(), 1)?,
            Self::IndexArray { shape, data } => check_array(shape, data.len(), 8)?,
            Self::Object(object) => object.check_thread()?,
            Self::Callback(callback) => callback.check_thread()?,
            _ => {}
        }
        Ok(())
    }

    /// Accept Real, Int, or UInt as f64. Reject Boolean and all other variants.
    /// Integer conversion uses Rust's f64 rounding; nonfinite Real values retain their bits.
    pub fn as_real(&self) -> BridgeResult<f64> {
        match self {
            Self::Real(value) => Ok(*value),
            Self::Int(value) => Ok(*value as f64),
            Self::UInt(value) => Ok(*value as f64),
            _ => Err(BridgeError::type_error(
                "expected a real scalar, excluding Boolean values",
            )),
        }
    }

    /// Accept Int or an in-range UInt as i64. Reject Real, including integral Real values.
    pub fn as_int(&self) -> BridgeResult<i64> {
        match self {
            Self::Int(value) => Ok(*value),
            Self::UInt(value) => i64::try_from(*value)
                .map_err(|_| BridgeError::invalid("integer is outside i64 range")),
            _ => Err(BridgeError::type_error(
                "expected an integer scalar, excluding Boolean values",
            )),
        }
    }

    /// Accept UInt or a nonnegative Int as u64. Reject Real and Boolean values.
    pub fn as_uint(&self) -> BridgeResult<u64> {
        match self {
            Self::UInt(value) => Ok(*value),
            Self::Int(value) => u64::try_from(*value)
                .map_err(|_| BridgeError::invalid("integer is outside u64 range")),
            _ => Err(BridgeError::type_error(
                "expected an integer scalar, excluding Boolean values",
            )),
        }
    }

    /// Accept an integer scalar in the target platform's usize range.
    pub fn as_usize(&self) -> BridgeResult<usize> {
        usize::try_from(self.as_uint()?)
            .map_err(|_| BridgeError::invalid("integer is outside usize range"))
    }

    /// Accept an actual Boolean scalar and return its value.
    pub fn as_bool(&self) -> BridgeResult<bool> {
        if let Self::Bool(value) = self {
            Ok(*value)
        } else {
            Err(BridgeError::type_error("expected an actual Boolean scalar"))
        }
    }

    /// Borrow text. Reject every other variant.
    pub fn as_text(&self) -> BridgeResult<&str> {
        if let Self::Text(value) = self {
            Ok(value)
        } else {
            Err(BridgeError::type_error("expected text"))
        }
    }

    /// Borrow the ordered list entries. Reject every other variant.
    pub fn as_list(&self) -> BridgeResult<&[Value]> {
        if let Self::List(value) = self {
            Ok(value)
        } else {
            Err(BridgeError::type_error("expected a list"))
        }
    }

    /// Borrow unique ordered record entries. Reject duplicate keys or another variant.
    pub fn as_record(&self) -> BridgeResult<&[(String, Value)]> {
        if let Self::Record(value) = self {
            self.validate()?;
            Ok(value)
        } else {
            Err(BridgeError::type_error("expected a record"))
        }
    }

    /// Borrow a checked real array as (shape, row-major data), retaining nonfinite values.
    pub fn as_real_array(&self) -> BridgeResult<(&[usize], &[f64])> {
        if let Self::RealArray { shape, data } = self {
            check_array(shape, data.len(), 8)?;
            Ok((shape, data))
        } else {
            Err(BridgeError::type_error("expected a real array"))
        }
    }

    /// Borrow a checked Boolean array as (shape, row-major data).
    pub fn as_bool_array(&self) -> BridgeResult<(&[usize], &[bool])> {
        if let Self::BoolArray { shape, data } = self {
            check_array(shape, data.len(), 1)?;
            Ok((shape, data))
        } else {
            Err(BridgeError::type_error("expected a Boolean array"))
        }
    }

    /// Borrow a checked unsigned-index array as (shape, row-major data).
    pub fn as_index_array(&self) -> BridgeResult<(&[usize], &[u64])> {
        if let Self::IndexArray { shape, data } = self {
            check_array(shape, data.len(), 8)?;
            Ok((shape, data))
        } else {
            Err(BridgeError::type_error("expected an index array"))
        }
    }

    /// Borrow an object reference after checking its owner thread.
    pub fn as_object(&self) -> BridgeResult<&ObjectRef> {
        if let Self::Object(value) = self {
            value.check_thread()?;
            Ok(value)
        } else {
            Err(BridgeError::type_error("expected an object"))
        }
    }

    /// Borrow a callback reference after checking its owner thread.
    pub fn as_callback(&self) -> BridgeResult<&CallbackRef> {
        if let Self::Callback(value) = self {
            value.check_thread()?;
            Ok(value)
        } else {
            Err(BridgeError::type_error("expected a callback"))
        }
    }

    /// Borrow a record field by its exact key. Return None only for a missing key.
    pub fn field(&self, name: &str) -> BridgeResult<Option<&Value>> {
        Ok(self
            .as_record()?
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value))
    }

    /// Copy this tree into shareable storage. Reject any object or callback at any depth.
    pub fn to_plain(&self) -> BridgeResult<PlainValue> {
        self.validate()?;
        Ok(match self {
            Self::None => PlainValue::None,
            Self::Bool(v) => PlainValue::Bool(*v),
            Self::Int(v) => PlainValue::Int(*v),
            Self::UInt(v) => PlainValue::UInt(*v),
            Self::Real(v) => PlainValue::Real(*v),
            Self::Text(v) => PlainValue::Text(v.clone()),
            Self::List(values) => PlainValue::List(
                values
                    .iter()
                    .map(Self::to_plain)
                    .collect::<BridgeResult<_>>()?,
            ),
            Self::Record(entries) => PlainValue::Record(
                entries
                    .iter()
                    .map(|(key, value)| Ok((key.clone(), value.to_plain()?)))
                    .collect::<BridgeResult<_>>()?,
            ),
            Self::RealArray { shape, data } => PlainValue::RealArray {
                shape: shape.clone(),
                data: data.clone(),
            },
            Self::BoolArray { shape, data } => PlainValue::BoolArray {
                shape: shape.clone(),
                data: data.clone(),
            },
            Self::IndexArray { shape, data } => PlainValue::IndexArray {
                shape: shape.clone(),
                data: data.clone(),
            },
            Self::Object(_) | Self::Callback(_) => {
                return Err(BridgeError::type_error(
                    "objects and callbacks cannot become plain values",
                ));
            }
        })
    }
}

impl From<PlainValue> for Value {
    /// Move shareable data into a bridge tree without numeric conversion.
    /// Public PlainValue variants require validation at the next call boundary.
    fn from(value: PlainValue) -> Self {
        match value {
            PlainValue::None => Self::None,
            PlainValue::Bool(v) => Self::Bool(v),
            PlainValue::Int(v) => Self::Int(v),
            PlainValue::UInt(v) => Self::UInt(v),
            PlainValue::Real(v) => Self::Real(v),
            PlainValue::Text(v) => Self::Text(v),
            PlainValue::List(values) => Self::List(values.into_iter().map(Self::from).collect()),
            PlainValue::Record(entries) => Self::Record(
                entries
                    .into_iter()
                    .map(|(key, value)| (key, Self::from(value)))
                    .collect(),
            ),
            PlainValue::RealArray { shape, data } => Self::RealArray { shape, data },
            PlainValue::BoolArray { shape, data } => Self::BoolArray { shape, data },
            PlainValue::IndexArray { shape, data } => Self::IndexArray { shape, data },
        }
    }
}

/// Check rank, element count, and addressable byte size for one array.
fn check_array(shape: &[usize], length: usize, element_bytes: usize) -> BridgeResult<()> {
    if shape.len() > 32 {
        return Err(BridgeError::invalid("array rank exceeds 32"));
    }
    let count = if shape.contains(&0) {
        0
    } else {
        shape
            .iter()
            .try_fold(1usize, |count, dimension| count.checked_mul(*dimension))
            .ok_or_else(|| BridgeError::invalid("array shape product overflow"))?
    };
    let bytes = count
        .checked_mul(element_bytes)
        .ok_or_else(|| BridgeError::invalid("array byte size overflow"))?;
    if bytes > isize::MAX as usize {
        return Err(BridgeError::invalid("array byte size exceeds isize::MAX"));
    }
    if count != length {
        return Err(BridgeError::invalid(
            "array shape does not match data length",
        ));
    }
    Ok(())
}
