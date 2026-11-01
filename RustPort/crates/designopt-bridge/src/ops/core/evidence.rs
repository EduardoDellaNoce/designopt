//! Direct typed evidence conversion for records that use the Python evidence serializer.
//!
//! This mirrors `bindings/regions.rs::evidence`. It never passes numerical data through JSON.
//! Other handlers explicitly construct records where Python adds fields or changes geometry wrappers.

use super::*;
use serde::ser::{
    self, Serialize, SerializeMap, SerializeSeq, SerializeStruct, SerializeStructVariant,
    SerializeTuple, SerializeTupleStruct, SerializeTupleVariant,
};
use std::fmt;

/// Copy a serializable native evidence tree. Preserve nonfinite reals, option absence, enum tags, and ndarray element types.
pub(super) fn evidence<T: Serialize + ?Sized>(value: &T) -> BridgeResult<Value> {
    value.serialize(Serializer).map_err(|e| e.0)
}

#[derive(Debug)]
struct Error(BridgeError);
impl fmt::Display for Error {
    /// Display the original typed conversion failure.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.message.fmt(f)
    }
}
impl std::error::Error for Error {}
impl ser::Error for Error {
    /// Convert unsupported serialization into an explicit input error.
    fn custom<T: fmt::Display>(message: T) -> Self {
        Self(BridgeError::invalid(message.to_string()))
    }
}
impl From<BridgeError> for Error {
    /// Preserve a typed value conversion error.
    fn from(error: BridgeError) -> Self {
        Self(error)
    }
}
struct Serializer;
struct Sequence {
    values: Vec<Value>,
    tag: Option<String>,
}
struct Mapping {
    values: Vec<(String, Value)>,
    key: Option<String>,
    name: &'static str,
    scalar: Option<String>,
    tag: Option<String>,
}

/// Normalize only enum tags. Arbitrary messages and metadata text remain unchanged.
fn tag(value: &str) -> String {
    let mut output = String::new();
    for (index, ch) in value.chars().enumerate() {
        if ch == '-' {
            output.push('_');
        } else {
            if index > 0 && ch.is_ascii_uppercase() {
                output.push('_');
            }
            output.push(ch.to_ascii_lowercase());
        }
    }
    output
}

macro_rules! scalar {
    ($method:ident, $ty:ty, $variant:ident, $cast:ty) => {
        #[doc = "Copy one native scalar without JSON conversion or Boolean coercion."]
        fn $method(self, value: $ty) -> Result<Value, Error> {
            Ok(Value::$variant(value as $cast))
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
    scalar!(serialize_bool, bool, Bool, bool);
    scalar!(serialize_i8, i8, Int, i64);
    scalar!(serialize_i16, i16, Int, i64);
    scalar!(serialize_i32, i32, Int, i64);
    scalar!(serialize_i64, i64, Int, i64);
    scalar!(serialize_u8, u8, UInt, u64);
    scalar!(serialize_u16, u16, UInt, u64);
    scalar!(serialize_u32, u32, UInt, u64);
    scalar!(serialize_u64, u64, UInt, u64);
    scalar!(serialize_f32, f32, Real, f64);
    scalar!(serialize_f64, f64, Real, f64);
    /// Reject out-of-range signed wide integers rather than rounding them.
    fn serialize_i128(self, v: i128) -> Result<Value, Error> {
        i64::try_from(v).map(Value::Int).map_err(ser::Error::custom)
    }
    /// Reject out-of-range unsigned wide integers rather than rounding them.
    fn serialize_u128(self, v: u128) -> Result<Value, Error> {
        u64::try_from(v)
            .map(Value::UInt)
            .map_err(ser::Error::custom)
    }
    /// Copy a character as text.
    fn serialize_char(self, v: char) -> Result<Value, Error> {
        Ok(Value::Text(v.to_string()))
    }
    /// Copy a string without normalizing its content.
    fn serialize_str(self, v: &str) -> Result<Value, Error> {
        Ok(Value::Text(v.to_owned()))
    }
    /// Copy bytes as strict unsigned values.
    fn serialize_bytes(self, v: &[u8]) -> Result<Value, Error> {
        Ok(Value::List(
            v.iter().map(|x| Value::UInt(u64::from(*x))).collect(),
        ))
    }
    /// Preserve missing evidence.
    fn serialize_none(self) -> Result<Value, Error> {
        Ok(Value::None)
    }
    /// Preserve present evidence without another wrapper.
    fn serialize_some<T: Serialize + ?Sized>(self, v: &T) -> Result<Value, Error> {
        v.serialize(self)
    }
    /// Preserve a unit value as unavailable.
    fn serialize_unit(self) -> Result<Value, Error> {
        Ok(Value::None)
    }
    /// Preserve a unit marker as unavailable.
    fn serialize_unit_struct(self, _: &'static str) -> Result<Value, Error> {
        Ok(Value::None)
    }
    /// Normalize an enum name using the Python evidence convention.
    fn serialize_unit_variant(
        self,
        _: &'static str,
        _: u32,
        v: &'static str,
    ) -> Result<Value, Error> {
        Ok(Value::Text(tag(v)))
    }
    /// Copy a newtype's payload.
    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        v: &T,
    ) -> Result<Value, Error> {
        v.serialize(self)
    }
    /// Copy a tagged payload into a one-entry record.
    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _: &'static str,
        _: u32,
        name: &'static str,
        v: &T,
    ) -> Result<Value, Error> {
        Ok(Value::Record(vec![(tag(name), v.serialize(self)?)]))
    }
    /// Start an ordered sequence.
    fn serialize_seq(self, len: Option<usize>) -> Result<Sequence, Error> {
        Ok(Sequence {
            values: Vec::with_capacity(len.unwrap_or(0)),
            tag: None,
        })
    }
    /// Start a tuple in source order.
    fn serialize_tuple(self, len: usize) -> Result<Sequence, Error> {
        self.serialize_seq(Some(len))
    }
    /// Start a tuple record in source order.
    fn serialize_tuple_struct(self, _: &'static str, len: usize) -> Result<Sequence, Error> {
        self.serialize_seq(Some(len))
    }
    /// Start a tagged tuple payload.
    fn serialize_tuple_variant(
        self,
        _: &'static str,
        _: u32,
        name: &'static str,
        len: usize,
    ) -> Result<Sequence, Error> {
        Ok(Sequence {
            values: Vec::with_capacity(len),
            tag: Some(tag(name)),
        })
    }
    /// Start an ordered string-keyed map.
    fn serialize_map(self, _: Option<usize>) -> Result<Mapping, Error> {
        self.serialize_struct("", 0)
    }
    /// Start a record and retain ndarray's structural marker.
    fn serialize_struct(self, name: &'static str, _: usize) -> Result<Mapping, Error> {
        Ok(Mapping {
            values: vec![],
            key: None,
            name,
            scalar: None,
            tag: None,
        })
    }
    /// Start a tagged record.
    fn serialize_struct_variant(
        self,
        name: &'static str,
        _: u32,
        variant: &'static str,
        len: usize,
    ) -> Result<Mapping, Error> {
        let mut m = self.serialize_struct(name, len)?;
        m.tag = Some(tag(variant));
        Ok(m)
    }
}
impl Sequence {
    /// Copy one ordered element.
    fn push<T: Serialize + ?Sized>(&mut self, v: &T) -> Result<(), Error> {
        self.values.push(v.serialize(Serializer)?);
        Ok(())
    }
    /// Finish an independent plain or tagged list.
    fn finish(self) -> Value {
        let v = Value::List(self.values);
        match self.tag {
            Some(tag) => Value::Record(vec![(tag, v)]),
            None => v,
        }
    }
}
macro_rules! sequence {
    ($trait:ident, $method:ident) => {
        impl $trait for Sequence {
            type Ok = Value;
            type Error = Error;
            #[doc = "Copy the next ordered native element."]
            fn $method<T: Serialize + ?Sized>(&mut self, v: &T) -> Result<(), Error> {
                self.push(v)
            }
            #[doc = "Finish the independent ordered list."]
            fn end(self) -> Result<Value, Error> {
                Ok(self.finish())
            }
        }
    };
}
sequence!(SerializeSeq, serialize_element);
sequence!(SerializeTuple, serialize_element);
sequence!(SerializeTupleStruct, serialize_field);
sequence!(SerializeTupleVariant, serialize_field);
impl Mapping {
    /// Detect ndarray element types from its data sequence, including empty arrays.
    fn field<T: Serialize + ?Sized>(&mut self, key: &'static str, value: &T) -> Result<(), Error> {
        if self.name == "Array" && key == "data" {
            let ty = std::any::type_name::<T>();
            self.scalar = ty
                .split("Sequence<")
                .nth(1)
                .and_then(|part| {
                    part.split(',')
                        .map(str::trim)
                        .find(|part| !part.starts_with('\''))
                })
                .map(str::to_owned);
        }
        self.values
            .push((key.to_owned(), value.serialize(Serializer)?));
        Ok(())
    }
    /// Restore ndarray rank and typed elements. Other records retain original field names.
    fn finish(self) -> Result<Value, Error> {
        if self.name == "Array" {
            let get = |key: &str| {
                self.values
                    .iter()
                    .find(|(name, _)| name == key)
                    .map(|(_, v)| v)
                    .ok_or_else(|| Error(BridgeError::invalid(format!("missing ndarray {key}"))))
            };
            let shape = indices(get("dim")?)?;
            let values = get("data")?.as_list()?;
            return Ok(match self.scalar.as_deref() {
                Some("f64" | "f32") => Value::real_array(
                    shape,
                    values
                        .iter()
                        .map(Value::as_real)
                        .collect::<BridgeResult<_>>()?,
                )?,
                Some("bool") => Value::bool_array(
                    shape,
                    values
                        .iter()
                        .map(Value::as_bool)
                        .collect::<BridgeResult<_>>()?,
                )?,
                Some("usize" | "u64" | "u32" | "u8") => Value::index_array(
                    shape,
                    values
                        .iter()
                        .map(Value::as_uint)
                        .collect::<BridgeResult<_>>()?,
                )?,
                other => {
                    return Err(Error(BridgeError::invalid(format!(
                        "unsupported native ndarray element type: {other:?}"
                    ))));
                }
            });
        }
        let value = Value::record(self.values)?;
        Ok(match self.tag {
            Some(tag) => Value::Record(vec![(tag, value)]),
            None => value,
        })
    }
}
macro_rules! structure {
    ($trait:ident) => {
        impl $trait for Mapping {
            type Ok = Value;
            type Error = Error;
            #[doc = "Copy a named native field without changing its numerical domain."]
            fn serialize_field<T: Serialize + ?Sized>(
                &mut self,
                key: &'static str,
                value: &T,
            ) -> Result<(), Error> {
                self.field(key, value)
            }
            #[doc = "Finish the typed array or record."]
            fn end(self) -> Result<Value, Error> {
                self.finish()
            }
        }
    };
}
structure!(SerializeStruct);
structure!(SerializeStructVariant);
impl SerializeMap for Mapping {
    type Ok = Value;
    type Error = Error;
    /// Retain a strict text key until its paired value arrives.
    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), Error> {
        self.key = Some(key.serialize(Serializer)?.as_text()?.to_owned());
        Ok(())
    }
    /// Copy the value paired with the preceding text key.
    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Error> {
        let key = self
            .key
            .take()
            .ok_or_else(|| Error(BridgeError::invalid("mapping value has no key")))?;
        self.values.push((key, value.serialize(Serializer)?));
        Ok(())
    }
    /// Finish an ordered record and reject duplicate keys.
    fn end(self) -> Result<Value, Error> {
        self.finish()
    }
}
