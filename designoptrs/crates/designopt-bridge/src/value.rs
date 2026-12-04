//! Owned value trees that carry arguments and results across the bridge.
//!
//! Every argument and result crosses the bridge as a [`Value`]. Real scalars and real arrays keep
//! every IEEE 754 bit pattern, including NaN, signed infinity, and signed zero. Arrays store their
//! data in row-major order. A rank-zero array holds one element, and an array with a zero
//! dimension holds none. The enum variants are public, so native code can build a value directly.
//! Call [`Value::validate`] at every external boundary.
//!
//! # Rules for hosts
//!
//! - A host input is copied into the tree. Native code never keeps a borrowed host array, so a
//!   callback cannot change retained algorithm state. The cost is one copy per crossing.
//! - A missing value is [`Value::None`], never a number. A Boolean scalar is not a real number,
//!   and an integer control requires an integer value.
//! - A text that names one choice of a fixed set, such as a method, a metric, or a policy, follows
//!   the choice-name rule of [`designopt_core::choice_names`]: ASCII `A` to `Z` read as lowercase,
//!   and `_` reads as `-`. The bridge passes the canonical name to native code. Option keys and
//!   record keys stay exact.
//! - Evaluator metadata is a [`PlainValue`] tree. A host attaches a tree to a `DesignEvaluation`
//!   (`metadata` keyword) or returns one from `evaluator_snapshot` and `start_batch_row_metadata`.
//!   The same tree, with every real bit unchanged, comes back from `evaluation_metadata`,
//!   `evaluator_snapshot`, and the `metadata` getter. A multi-fidelity evaluation returns the
//!   record `{is_uncertain, low_fidelity_evaluation_metadata, high_fidelity_evaluation_metadata}`,
//!   and a compensation evaluation returns its diagnostics record. An object or a callback in a
//!   metadata tree is a type error.

use crate::{BridgeError, BridgeResult, CallbackRef, ObjectRef};

/// The variant tag of a [`Value`]. The discriminants are those of C ABI version 1.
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

/// An owned typed tree. None, zero, infinity, and NaN stay distinct.
///
/// `None` is a missing value, never a number. A `Record` holds ordered entries with unique keys.
/// An array variant holds its `shape` and its row-major `data`. `Object` and `Callback` are
/// handles that work only on their owner thread.
///
/// # Examples
///
/// ```
/// use designopt_bridge::Value;
///
/// let matrix = Value::real_array(vec![2, 2], vec![1.0, 2.0, f64::NAN, f64::INFINITY]).unwrap();
/// let (shape, data) = matrix.as_real_array().unwrap();
/// assert_eq!(shape, [2, 2]);
/// assert!(data[2].is_nan());
/// assert!(Value::Bool(true).as_real().is_err());
/// ```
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

/// A [`Value`] tree without objects or callbacks, which can cross threads as owned data.
///
/// Native run records can move between threads, so native metadata must be `Send + Sync`.
/// Host objects and callbacks stay on their creating thread, so they cannot be metadata.
/// A plain tree owns only data, so it is `Send + Sync` without `unsafe` code.
/// Conversion to and from [`Value`] keeps every real bit pattern.
/// `PartialEq` uses ordinary floating-point equality, so `NaN != NaN`.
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
    /// Check record keys and array shapes throughout the tree. None and every real bit pattern are valid.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a repeated record key or an invalid array (see [`Value::validate`]).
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

    /// Build an ordered record.
    ///
    /// # Errors
    ///
    /// The errors of [`Value::validate`] for the new record.
    pub fn record(entries: Vec<(String, Value)>) -> BridgeResult<Self> {
        let value = Self::Record(entries);
        value.validate()?;
        Ok(value)
    }

    /// Build a real array from its shape and row-major data. Nonfinite values are valid.
    ///
    /// # Errors
    ///
    /// The array errors of [`Value::validate`].
    pub fn real_array(shape: Vec<usize>, data: Vec<f64>) -> BridgeResult<Self> {
        check_array(&shape, data.len(), std::mem::size_of::<f64>())?;
        Ok(Self::RealArray { shape, data })
    }

    /// Build a Boolean array from its shape and row-major data.
    ///
    /// # Errors
    ///
    /// The array errors of [`Value::validate`].
    pub fn bool_array(shape: Vec<usize>, data: Vec<bool>) -> BridgeResult<Self> {
        check_array(&shape, data.len(), std::mem::size_of::<bool>())?;
        Ok(Self::BoolArray { shape, data })
    }

    /// Build an unsigned-index array from its shape and row-major data.
    ///
    /// # Errors
    ///
    /// The array errors of [`Value::validate`].
    pub fn index_array(shape: Vec<usize>, data: Vec<u64>) -> BridgeResult<Self> {
        check_array(&shape, data.len(), std::mem::size_of::<u64>())?;
        Ok(Self::IndexArray { shape, data })
    }

    /// Check record keys, array sizes, and owner threads throughout this tree.
    ///
    /// Nonfinite reals are valid. Each native operation checks its own finite domain.
    ///
    /// # Errors
    ///
    /// - `InvalidInput` for a repeated record key.
    /// - `InvalidInput` for an array with rank above 32, a shape whose element count or byte size
    ///   overflows or exceeds `isize::MAX` bytes, or a shape that does not match the data length.
    /// - `WrongThread` for an object or a callback used outside its owner thread.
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

    /// Read `Real`, `Int`, or `UInt` as `f64`.
    ///
    /// An integer converts with the round-to-nearest rule of `as f64`. A nonfinite real keeps its bits.
    ///
    /// # Errors
    ///
    /// `Type` for a Boolean or any other variant.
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

    /// Read `Int`, or `UInt` up to `i64::MAX`, as `i64`.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a `UInt` above `i64::MAX`. `Type` for a `Real` (also an integral one),
    /// a Boolean, or any other variant.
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

    /// Read `UInt`, or a nonnegative `Int`, as `u64`.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a negative `Int`. `Type` for a `Real`, a Boolean, or any other variant.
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

    /// Read an integer scalar in the `usize` range of the target platform.
    ///
    /// # Errors
    ///
    /// The errors of [`Value::as_uint`], and `InvalidInput` for a value above `usize::MAX`.
    pub fn as_usize(&self) -> BridgeResult<usize> {
        usize::try_from(self.as_uint()?)
            .map_err(|_| BridgeError::invalid("integer is outside usize range"))
    }

    /// Read a Boolean scalar.
    ///
    /// # Errors
    ///
    /// `Type` for every other variant. A number is not a Boolean.
    pub fn as_bool(&self) -> BridgeResult<bool> {
        if let Self::Bool(value) = self {
            Ok(*value)
        } else {
            Err(BridgeError::type_error("expected an actual Boolean scalar"))
        }
    }

    /// Borrow text.
    ///
    /// # Errors
    ///
    /// `Type` for every other variant.
    pub fn as_text(&self) -> BridgeResult<&str> {
        if let Self::Text(value) = self {
            Ok(value)
        } else {
            Err(BridgeError::type_error("expected text"))
        }
    }

    /// Borrow the ordered list entries.
    ///
    /// # Errors
    ///
    /// `Type` for every other variant.
    pub fn as_list(&self) -> BridgeResult<&[Value]> {
        if let Self::List(value) = self {
            Ok(value)
        } else {
            Err(BridgeError::type_error("expected a list"))
        }
    }

    /// Borrow the ordered record entries after a check of the whole record.
    ///
    /// # Errors
    ///
    /// `Type` for another variant, and the errors of [`Value::validate`].
    pub fn as_record(&self) -> BridgeResult<&[(String, Value)]> {
        if let Self::Record(value) = self {
            self.validate()?;
            Ok(value)
        } else {
            Err(BridgeError::type_error("expected a record"))
        }
    }

    /// Borrow a real array as `(shape, row-major data)`. Nonfinite values stay unchanged.
    ///
    /// # Errors
    ///
    /// `Type` for another variant, and the array errors of [`Value::validate`].
    pub fn as_real_array(&self) -> BridgeResult<(&[usize], &[f64])> {
        if let Self::RealArray { shape, data } = self {
            check_array(shape, data.len(), 8)?;
            Ok((shape, data))
        } else {
            Err(BridgeError::type_error("expected a real array"))
        }
    }

    /// Borrow a Boolean array as `(shape, row-major data)`.
    ///
    /// # Errors
    ///
    /// `Type` for another variant, and the array errors of [`Value::validate`].
    pub fn as_bool_array(&self) -> BridgeResult<(&[usize], &[bool])> {
        if let Self::BoolArray { shape, data } = self {
            check_array(shape, data.len(), 1)?;
            Ok((shape, data))
        } else {
            Err(BridgeError::type_error("expected a Boolean array"))
        }
    }

    /// Borrow an unsigned-index array as `(shape, row-major data)`.
    ///
    /// # Errors
    ///
    /// `Type` for another variant, and the array errors of [`Value::validate`].
    pub fn as_index_array(&self) -> BridgeResult<(&[usize], &[u64])> {
        if let Self::IndexArray { shape, data } = self {
            check_array(shape, data.len(), 8)?;
            Ok((shape, data))
        } else {
            Err(BridgeError::type_error("expected an index array"))
        }
    }

    /// Borrow an object handle.
    ///
    /// # Errors
    ///
    /// `Type` for another variant. `WrongThread` outside the owner thread of the object.
    pub fn as_object(&self) -> BridgeResult<&ObjectRef> {
        if let Self::Object(value) = self {
            value.check_thread()?;
            Ok(value)
        } else {
            Err(BridgeError::type_error("expected an object"))
        }
    }

    /// Borrow a callback handle.
    ///
    /// # Errors
    ///
    /// `Type` for another variant. `WrongThread` outside the owner thread of the callback.
    pub fn as_callback(&self) -> BridgeResult<&CallbackRef> {
        if let Self::Callback(value) = self {
            value.check_thread()?;
            Ok(value)
        } else {
            Err(BridgeError::type_error("expected a callback"))
        }
    }

    /// Borrow a record field by its exact key. Return `None` only for a missing key.
    ///
    /// # Errors
    ///
    /// The errors of [`Value::as_record`].
    pub fn field(&self, name: &str) -> BridgeResult<Option<&Value>> {
        Ok(self
            .as_record()?
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value))
    }

    /// Copy this tree into a [`PlainValue`].
    ///
    /// # Errors
    ///
    /// The errors of [`Value::validate`], and `Type` for an object or a callback at any depth.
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
    /// Move plain data into a bridge tree without numeric conversion.
    /// The result is not checked; the next call boundary validates it.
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
