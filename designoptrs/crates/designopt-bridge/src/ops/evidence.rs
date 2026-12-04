//! Conversion of serializable native evidence into bridge values, without JSON.

use crate::{BridgeError, BridgeResult, Value};
use ndarray::{ArrayBase, Data, Dimension};
use serde::Serialize;
use serde::ser::{
    self, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant, SerializeTuple,
    SerializeTupleStruct, SerializeTupleVariant,
};
use std::fmt;

/// Copy serializable native evidence into typed records and arrays.
///
/// Numbers never pass through JSON text, so every real bit pattern survives. Field names, absent
/// values (None), array rank, and row order stay unchanged. An enum tag keeps the spelling that
/// the native type serializes; native option values are hyphenated.
pub(crate) fn to_value<T: Serialize + ?Sized>(value: &T) -> BridgeResult<Value> {
    value.serialize(Serializer(&[])).map_err(|error| error.0)
}

/// Serialize a native struct, but leave the named top-level fields as None placeholders.
///
/// Input: a serializable native struct and the names of fields that the caller replaces next.
/// Output: the same record as `to_value`, with each named field equal to None at its own position.
/// The caller then sets each named field with a typed conversion. Those fields are therefore
/// serialized once, not twice. Nested structs inside other fields serialize completely.
pub(crate) fn to_value_replacing<T: Serialize + ?Sized>(
    value: &T,
    replaced: &'static [&'static str],
) -> BridgeResult<Value> {
    value
        .serialize(Serializer(replaced))
        .map_err(|error| error.0)
}

/// An ndarray element type with one typed bridge array variant.
pub(crate) trait ArrayElement: Copy {
    /// Wrap a row-major element vector and its shape in the matching array variant.
    fn array(shape: Vec<usize>, data: Vec<Self>) -> Value;
}
impl ArrayElement for f64 {
    /// Keep every real bit pattern, including NaN, infinities, and signed zero.
    fn array(shape: Vec<usize>, data: Vec<Self>) -> Value {
        Value::RealArray { shape, data }
    }
}
impl ArrayElement for bool {
    /// Keep every Boolean entry without numeric conversion.
    fn array(shape: Vec<usize>, data: Vec<Self>) -> Value {
        Value::BoolArray { shape, data }
    }
}

/// Copy an ndarray of any rank into one typed array value in logical row-major order.
///
/// Input: a real or Boolean array or view of any shape, including zero dimensions.
/// Output: a real or Boolean array value with the same shape and element bits.
/// The result equals `to_value(&array.to_owned())`. That serde route builds one `Value` per element
/// and then collects them again. This direct route makes one pass and one allocation.
pub(crate) fn array_value<A, S, D>(array: &ArrayBase<S, D>) -> Value
where
    A: ArrayElement,
    S: Data<Elem = A>,
    D: Dimension,
{
    A::array(array.shape().to_vec(), array.iter().copied().collect())
}

#[derive(Debug)]
struct Error(BridgeError);
impl fmt::Display for Error {
    /// Describe conversion errors without dropping their underlying bridge message.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}
impl std::error::Error for Error {}
impl ser::Error for Error {
    /// Report unsupported native evidence as an explicit conversion error.
    fn custom<T: fmt::Display>(message: T) -> Self {
        Self(BridgeError::invalid(message.to_string()))
    }
}
impl From<BridgeError> for Error {
    /// Preserve typed bridge validation failures while traversing native evidence.
    fn from(value: BridgeError) -> Self {
        Self(value)
    }
}
/// The serializer. Its field names top-level struct fields that become None placeholders.
struct Serializer(&'static [&'static str]);
struct Sequence {
    values: Vec<Value>,
    tag: Option<String>,
}
struct Mapping {
    values: Vec<(String, Value)>,
    key: Option<String>,
    name: &'static str,
    dtype: Option<&'static str>,
    tag: Option<String>,
    replaced: &'static [&'static str],
}

macro_rules! primitive {
    ($method:ident, $ty:ty, $variant:ident, $convert:expr) => {
        /// Preserve one native scalar's declared domain in the copied evidence tree.
        fn $method(self, value: $ty) -> Result<Value, Error> {
            Ok(Value::$variant(($convert)(value)))
        }
    };
}
impl ser::Serializer for Serializer {
    type Ok = Value;
    type Error = Error;
    type SerializeSeq = Sequence;
    type SerializeTuple = Sequence;
    type SerializeTupleStruct = Sequence;
    type SerializeTupleVariant = Sequence;
    type SerializeMap = Mapping;
    type SerializeStruct = Mapping;
    type SerializeStructVariant = Mapping;
    primitive!(serialize_bool, bool, Bool, |v| v);
    primitive!(serialize_i8, i8, Int, i64::from);
    primitive!(serialize_i16, i16, Int, i64::from);
    primitive!(serialize_i32, i32, Int, i64::from);
    primitive!(serialize_i64, i64, Int, |v| v);
    primitive!(serialize_u8, u8, UInt, u64::from);
    primitive!(serialize_u16, u16, UInt, u64::from);
    primitive!(serialize_u32, u32, UInt, u64::from);
    primitive!(serialize_u64, u64, UInt, |v| v);
    primitive!(serialize_f32, f32, Real, f64::from);
    primitive!(serialize_f64, f64, Real, |v| v);
    primitive!(serialize_char, char, Text, |v: char| v.to_string());
    primitive!(serialize_str, &str, Text, |v: &str| v.to_owned());
    /// Reject integers outside the ABI's exact signed domain.
    fn serialize_i128(self, value: i128) -> Result<Value, Error> {
        Ok(Value::Int(
            i64::try_from(value).map_err(|_| Error::custom("i128 evidence exceeds i64"))?,
        ))
    }
    /// Reject integers outside the ABI's exact unsigned domain.
    fn serialize_u128(self, value: u128) -> Result<Value, Error> {
        Ok(Value::UInt(
            u64::try_from(value).map_err(|_| Error::custom("u128 evidence exceeds u64"))?,
        ))
    }
    /// Copy byte sequences as exact unsigned values.
    fn serialize_bytes(self, value: &[u8]) -> Result<Value, Error> {
        Ok(Value::List(
            value.iter().map(|v| Value::UInt(u64::from(*v))).collect(),
        ))
    }
    /// Preserve unavailable native evidence as None.
    fn serialize_none(self) -> Result<Value, Error> {
        Ok(Value::None)
    }
    /// Serialize available optional evidence without a wrapper.
    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<Value, Error> {
        value.serialize(self)
    }
    /// Represent native unit as None.
    fn serialize_unit(self) -> Result<Value, Error> {
        Ok(Value::None)
    }
    /// Represent a native marker without invented numeric evidence.
    fn serialize_unit_struct(self, _name: &'static str) -> Result<Value, Error> {
        Ok(Value::None)
    }
    /// Copy the enum tag as the native type serializes it.
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _index: u32,
        variant: &'static str,
    ) -> Result<Value, Error> {
        Ok(Value::Text(variant.to_owned()))
    }
    /// Preserve a native newtype's inner numerical domain.
    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        value: &T,
    ) -> Result<Value, Error> {
        value.serialize(self)
    }
    /// Retain a payload enum as one tagged record.
    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        _index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<Value, Error> {
        Ok(Value::Record(vec![(
            variant.to_owned(),
            value.serialize(self)?,
        )]))
    }
    /// Start an owned ordered list.
    fn serialize_seq(self, len: Option<usize>) -> Result<Sequence, Error> {
        Ok(Sequence {
            values: Vec::with_capacity(len.unwrap_or(0)),
            tag: None,
        })
    }
    /// Copy tuple elements in their native order.
    fn serialize_tuple(self, len: usize) -> Result<Sequence, Error> {
        self.serialize_seq(Some(len))
    }
    /// Copy tuple-struct elements without an added wrapper.
    fn serialize_tuple_struct(self, _name: &'static str, len: usize) -> Result<Sequence, Error> {
        self.serialize_seq(Some(len))
    }
    /// Retain tagged tuple payloads.
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Sequence, Error> {
        Ok(Sequence {
            values: Vec::with_capacity(len),
            tag: Some(variant.to_owned()),
        })
    }
    /// Start a native mapping with checked string keys.
    fn serialize_map(self, _len: Option<usize>) -> Result<Mapping, Error> {
        self.serialize_struct("", 0)
    }
    /// Retain native field names and identify ndarray records at completion.
    fn serialize_struct(self, name: &'static str, len: usize) -> Result<Mapping, Error> {
        Ok(Mapping {
            values: Vec::with_capacity(len),
            key: None,
            name,
            dtype: None,
            tag: None,
            replaced: if name == "Array" { &[] } else { self.0 },
        })
    }
    /// Retain tagged named payloads.
    fn serialize_struct_variant(
        self,
        name: &'static str,
        _index: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Mapping, Error> {
        let mut mapping = self.serialize_struct(name, len)?;
        mapping.tag = Some(variant.to_owned());
        Ok(mapping)
    }
}
use serde::ser::Error as _;
impl Sequence {
    /// Copy one element into an ordered owned list.
    fn push<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Error> {
        self.values.push(value.serialize(Serializer(&[]))?);
        Ok(())
    }
    /// Return plain or tagged list evidence.
    fn finish(self) -> Result<Value, Error> {
        let values = Value::List(self.values);
        Ok(if let Some(tag) = self.tag {
            Value::Record(vec![(tag, values)])
        } else {
            values
        })
    }
}
macro_rules! sequence_trait {
    ($trait:ident, $method:ident) => {
        impl $trait for Sequence {
            type Ok = Value;
            type Error = Error;
            /// Copy the next native element without numerical coercion.
            fn $method<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Error> {
                self.push(value)
            }
            /// Finish independent list evidence.
            fn end(self) -> Result<Value, Error> {
                self.finish()
            }
        }
    };
}
sequence_trait!(SerializeSeq, serialize_element);
sequence_trait!(SerializeTuple, serialize_element);
sequence_trait!(SerializeTupleStruct, serialize_field);
sequence_trait!(SerializeTupleVariant, serialize_field);
impl Mapping {
    /// Copy named evidence and retain ndarray element type even for empty arrays.
    fn field<T: Serialize + ?Sized>(&mut self, key: &'static str, value: &T) -> Result<(), Error> {
        if self.name == "Array" && key == "data" {
            let native_type = std::any::type_name::<T>();
            let scalar = native_type.split("Sequence<").nth(1).and_then(|part| {
                part.split(',')
                    .map(str::trim)
                    .find(|part| !part.starts_with('\''))
            });
            self.dtype = Some(match scalar {
                Some("f64") | Some("f32") => "real",
                Some("bool") => "bool",
                Some("usize") | Some("u64") | Some("u32") | Some("u8") => "index",
                _ => {
                    return Err(Error::custom(format!(
                        "unsupported native ndarray element type: {native_type}"
                    )));
                }
            });
        }
        if self.replaced.contains(&key) {
            // The caller replaces this field with a typed conversion. Skip its serialization.
            self.values.push((key.into(), Value::None));
            return Ok(());
        }
        self.values
            .push((key.into(), value.serialize(Serializer(&[]))?));
        Ok(())
    }
    /// Restore native ndarray rank, dtype, and logical row-major order.
    fn finish(self) -> Result<Value, Error> {
        if self.name == "Array" {
            // Read the fields directly. The elements were built by this serializer and need no validation.
            let values = self.values;
            let array_field = |name: &str| {
                values
                    .iter()
                    .find(|(key, _)| key == name)
                    .map(|(_, value)| value)
                    .ok_or_else(|| BridgeError::invalid("native ndarray record is incomplete"))
            };
            let shape = array_field("dim")?
                .as_list()?
                .iter()
                .map(Value::as_usize)
                .collect::<BridgeResult<Vec<_>>>()?;
            let data = array_field("data")?.as_list()?;
            return Ok(match self.dtype {
                Some("real") => Value::real_array(
                    shape,
                    data.iter()
                        .map(Value::as_real)
                        .collect::<BridgeResult<_>>()?,
                )?,
                Some("bool") => Value::bool_array(
                    shape,
                    data.iter()
                        .map(Value::as_bool)
                        .collect::<BridgeResult<_>>()?,
                )?,
                Some("index") => Value::index_array(
                    shape,
                    data.iter()
                        .map(Value::as_uint)
                        .collect::<BridgeResult<_>>()?,
                )?,
                _ => return Err(Error::custom("missing native ndarray element type")),
            });
        }
        // Every child was built and checked by this serializer, so only this level's keys need a check.
        // `Value::record` would validate the complete subtree again at every nesting level.
        unique_keys(&self.values)?;
        let value = Value::Record(self.values);
        Ok(if let Some(tag) = self.tag {
            Value::Record(vec![(tag, value)])
        } else {
            value
        })
    }
}
/// Reject a repeated key with the same error that `Value::validate` reports for it.
fn unique_keys(entries: &[(String, Value)]) -> BridgeResult<()> {
    for (index, (key, _)) in entries.iter().enumerate() {
        if entries[..index].iter().any(|(previous, _)| previous == key) {
            return Err(BridgeError::invalid(format!("duplicate record key: {key}")));
        }
    }
    Ok(())
}
macro_rules! mapping_trait {
    ($trait:ident) => {
        impl $trait for Mapping {
            type Ok = Value;
            type Error = Error;
            /// Preserve one named native field.
            fn serialize_field<T: Serialize + ?Sized>(
                &mut self,
                key: &'static str,
                value: &T,
            ) -> Result<(), Error> {
                self.field(key, value)
            }
            /// Finish a typed native record or ndarray.
            fn end(self) -> Result<Value, Error> {
                self.finish()
            }
        }
    };
}
mapping_trait!(SerializeStruct);
mapping_trait!(SerializeStructVariant);
impl SerializeMap for Mapping {
    type Ok = Value;
    type Error = Error;
    /// Require a text key. Native maps must have an exact record representation.
    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), Error> {
        self.key = Some(key.serialize(Serializer(&[]))?.as_text()?.into());
        Ok(())
    }
    /// Pair the value with its preceding key.
    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Error> {
        let key = self
            .key
            .take()
            .ok_or_else(|| Error::custom("mapping value has no key"))?;
        self.values.push((key, value.serialize(Serializer(&[]))?));
        Ok(())
    }
    /// Finish a checked owned record.
    fn end(self) -> Result<Value, Error> {
        self.finish()
    }
}
