//! Encode signed infinity explicitly instead of silently replacing numerical signals with JSON null.
//!
//! Each numerical value is written as a JSON number when it is finite, and as the string
//! `+Infinity` or `-Infinity` when it is infinite. A reader accepts exactly these forms and returns
//! `f64` values directly, with no intermediate record per value.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::Array2;
use serde::de::{Error, IgnoredAny, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::{fmt, sync::Arc};

/// The message of a string that names no supported value, such as `NaN`.
const INVALID_ENTRY: &str = "expected a finite number or signed infinity";
/// The message of a value that is neither a number nor a string.
/// Earlier readers used an untagged serde enum named `Number`; this is its message, so the text stays the same.
const WRONG_TYPE: &str = "data did not match any variant of untagged enum Number";

/// Write one real or signed infinite value: a JSON number when finite, otherwise an explicit string.
/// NaN becomes the string `NaN`, which every reader rejects. Public boundaries reject NaN before this point.
fn serialize_number<S: Serializer>(
    value: f64,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    if value.is_finite() {
        serializer.serialize_f64(value)
    } else if value == f64::INFINITY {
        serializer.serialize_str("+Infinity")
    } else if value == f64::NEG_INFINITY {
        serializer.serialize_str("-Infinity")
    } else {
        serializer.serialize_str("NaN")
    }
}

/// One read value: a finite number or a signed infinity, or a string that names no supported value.
/// A list records an unsupported string and reports it after the whole list is read, so that the
/// shape check of a matrix comes first.
enum Entry {
    Value(f64),
    Unsupported,
}

/// What `EntryVisitor` read: an entry, or a value of another JSON type.
enum Read {
    Entry(Entry),
    WrongType,
}

impl<'de> Deserialize<'de> for Entry {
    /// Read one JSON number or string. Any other JSON type is an error at this value.
    ///
    /// The error is made here, after the reader returns, and not inside the reader. A JSON reader
    /// then gives it the position where the enclosing record stops, as for the earlier untagged
    /// enum. So the error text, with its line and column, stays the same.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        match deserializer.deserialize_any(EntryVisitor)? {
            Read::Entry(entry) => Ok(entry),
            Read::WrongType => Err(D::Error::custom(WRONG_TYPE)),
        }
    }
}

/// The reader of one `Entry`. Numbers convert as serde converts them to `f64`.
/// A value of another JSON type is read to its end and reported as `Read::WrongType`.
struct EntryVisitor;

impl<'de> Visitor<'de> for EntryVisitor {
    type Value = Read;

    /// Name the accepted forms in a type error.
    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a finite number or a signed-infinity string")
    }
    /// Accept a finite float. A nonfinite float is unsupported; JSON numbers are always finite.
    fn visit_f64<E: Error>(self, value: f64) -> std::result::Result<Read, E> {
        Ok(Read::Entry(if value.is_finite() {
            Entry::Value(value)
        } else {
            Entry::Unsupported
        }))
    }
    /// Accept a signed integer and convert it as `value as f64`.
    fn visit_i64<E: Error>(self, value: i64) -> std::result::Result<Read, E> {
        Ok(Read::Entry(Entry::Value(value as f64)))
    }
    /// Accept an unsigned integer and convert it as `value as f64`.
    fn visit_u64<E: Error>(self, value: u64) -> std::result::Result<Read, E> {
        Ok(Read::Entry(Entry::Value(value as f64)))
    }
    /// Accept `+Infinity` and `-Infinity`. Every other string is unsupported.
    fn visit_str<E: Error>(self, value: &str) -> std::result::Result<Read, E> {
        Ok(Read::Entry(match value {
            "+Infinity" => Entry::Value(f64::INFINITY),
            "-Infinity" => Entry::Value(f64::NEG_INFINITY),
            _ => Entry::Unsupported,
        }))
    }
    /// Report a Boolean value as the wrong type.
    fn visit_bool<E: Error>(self, _value: bool) -> std::result::Result<Read, E> {
        Ok(Read::WrongType)
    }
    /// Report JSON null as the wrong type.
    fn visit_unit<E: Error>(self) -> std::result::Result<Read, E> {
        Ok(Read::WrongType)
    }
    /// Report a missing optional value as the wrong type.
    fn visit_none<E: Error>(self) -> std::result::Result<Read, E> {
        Ok(Read::WrongType)
    }
    /// Read a list to its end and report it as the wrong type.
    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> std::result::Result<Read, A::Error> {
        while sequence.next_element::<IgnoredAny>()?.is_some() {}
        Ok(Read::WrongType)
    }
    /// Read an object to its end and report it as the wrong type.
    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Read, A::Error> {
        while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
        Ok(Read::WrongType)
    }
}

impl Entry {
    /// Return the value, or the error of an unsupported string.
    fn into_float<E: Error>(self) -> std::result::Result<f64, E> {
        match self {
            Self::Value(value) => Ok(value),
            Self::Unsupported => Err(E::custom(INVALID_ENTRY)),
        }
    }
}

/// A read list of values. `unsupported` records whether some entry was an unsupported string.
/// Its entry holds a placeholder, so `numbers.len()` counts every entry of the list.
struct Values {
    numbers: Vec<f64>,
    unsupported: bool,
}

impl<'de> Deserialize<'de> for Values {
    /// Read a JSON list of entries into `f64` values without an intermediate record per value.
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        deserializer.deserialize_seq(ValuesVisitor)
    }
}

/// The reader of a `Values` list.
struct ValuesVisitor;

impl<'de> Visitor<'de> for ValuesVisitor {
    type Value = Values;

    /// Name the accepted form in a type error, as the reader of a `Vec` does.
    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a sequence")
    }
    /// Read each entry in order. A type error stops the read at its entry.
    fn visit_seq<A: SeqAccess<'de>>(
        self,
        mut sequence: A,
    ) -> std::result::Result<Values, A::Error> {
        // A declared length can be untrusted input, so the first allocation stays small.
        let mut numbers = Vec::with_capacity(sequence.size_hint().unwrap_or(0).min(4096));
        let mut unsupported = false;
        while let Some(entry) = sequence.next_element::<Entry>()? {
            match entry {
                Entry::Value(value) => numbers.push(value),
                Entry::Unsupported => {
                    unsupported = true;
                    numbers.push(f64::NAN);
                }
            }
        }
        Ok(Values {
            numbers,
            unsupported,
        })
    }
}

impl Values {
    /// Return the values, or the error of the first unsupported string.
    fn into_numbers<E: Error>(self) -> std::result::Result<Vec<f64>, E> {
        if self.unsupported {
            return Err(E::custom(INVALID_ENTRY));
        }
        Ok(self.numbers)
    }
}

/// Serde support for a scalar with explicit infinity strings.
pub(crate) mod float {
    use super::*;
    /// Serialize one scalar without losing signed-infinity signals.
    pub fn serialize<S: Serializer>(
        value: &f64,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serialize_number(*value, serializer)
    }
    /// Deserialize one scalar; reject NaN and unsupported special tokens.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<f64, D::Error> {
        Entry::deserialize(deserializer)?.into_float()
    }
}

/// Serde support for a row-major matrix with validated shape metadata.
pub(crate) mod matrix {
    use super::*;
    /// The wire record of a matrix: its shape and its row-major values.
    #[derive(Deserialize)]
    struct Matrix {
        rows: usize,
        columns: usize,
        values: Values,
    }
    /// Serialize dimensions and all row-major values, preserving infinite deficits.
    pub fn serialize<S: Serializer>(
        value: &Array2<f64>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        use serde::ser::{SerializeSeq, SerializeStruct};
        struct Values<'a>(&'a Array2<f64>);
        impl Serialize for Values<'_> {
            /// Stream matrix entries without allocating a second channel-sized wire vector.
            fn serialize<T: Serializer>(
                &self,
                serializer: T,
            ) -> std::result::Result<T::Ok, T::Error> {
                let mut sequence = serializer.serialize_seq(Some(self.0.len()))?;
                for &value in self.0 {
                    sequence.serialize_element(&Number(value))?;
                }
                sequence.end()
            }
        }
        let mut record = serializer.serialize_struct("Matrix", 3)?;
        record.serialize_field("rows", &value.nrows())?;
        record.serialize_field("columns", &value.ncols())?;
        record.serialize_field("values", &Values(value))?;
        record.end()
    }
    /// Deserialize exact row-major dimensions and values; reject shape overflow and NaN.
    /// The shape check comes before the check of unsupported strings.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Array2<f64>, D::Error> {
        let wire = Matrix::deserialize(deserializer)?;
        if wire.rows.checked_mul(wire.columns) != Some(wire.values.numbers.len()) {
            return Err(D::Error::custom(
                "matrix dimensions do not match stored values",
            ));
        }
        let values = wire.values.into_numbers()?;
        Array2::from_shape_vec((wire.rows, wire.columns), values).map_err(D::Error::custom)
    }
}

/// One value to write with `serialize_number`.
struct Number(f64);

impl Serialize for Number {
    /// Write the value as a JSON number or an explicit signed-infinity string.
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serialize_number(self.0, serializer)
    }
}

/// Serde support for score vectors containing signed infinity.
pub(crate) mod vector {
    use super::*;
    /// Serialize every vector value with explicit infinity strings, one value at a time.
    pub fn serialize<S: Serializer>(
        value: &[f64],
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.collect_seq(value.iter().map(|&x| Number(x)))
    }
    /// Deserialize finite or signed infinite vector entries; reject NaN.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Vec<f64>, D::Error> {
        Values::deserialize(deserializer)?.into_numbers()
    }
}

/// Serde support for a shared, read-only value. The serialized form is the form of the value
/// itself, so sharing never changes a written record. A read value is new and shared by no other value.
pub(crate) mod shared {
    use super::*;
    /// Serialize the shared value as the value itself.
    pub fn serialize<S: Serializer, T: Serialize>(
        value: &Arc<T>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        T::serialize(value, serializer)
    }
    /// Deserialize one value into a new shared value.
    pub fn deserialize<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
        deserializer: D,
    ) -> std::result::Result<Arc<T>, D::Error> {
        T::deserialize(deserializer).map(Arc::new)
    }
}

/// Serde support for an optional shared value. The serialized form is that of the optional value.
pub(crate) mod shared_optional {
    use super::*;
    /// Serialize a missing value or the shared value itself.
    pub fn serialize<S: Serializer, T: Serialize>(
        value: &Option<Arc<T>>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        value.as_deref().serialize(serializer)
    }
    /// Deserialize a missing value or one value into a new shared value.
    pub fn deserialize<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
        deserializer: D,
    ) -> std::result::Result<Option<Arc<T>>, D::Error> {
        Ok(Option::<T>::deserialize(deserializer)?.map(Arc::new))
    }
}

/// Serde support for a shared matrix, with the form of `matrix`.
pub(crate) mod shared_matrix {
    use super::*;
    /// Serialize the shared matrix as `matrix` serializes a matrix.
    pub fn serialize<S: Serializer>(
        value: &Arc<Array2<f64>>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        super::matrix::serialize(value, serializer)
    }
    /// Deserialize a matrix as `matrix` does, into a new shared matrix.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Arc<Array2<f64>>, D::Error> {
        super::matrix::deserialize(deserializer).map(Arc::new)
    }
}

/// Serde support for an optional shared matrix. A missing matrix is JSON null; a present matrix
/// has the form of `matrix`, so missing and zero-column states stay separate.
pub(crate) mod shared_optional_matrix {
    use super::*;
    #[derive(Deserialize)]
    struct Wrapped(#[serde(with = "super::matrix")] Array2<f64>);
    #[derive(Serialize)]
    struct WrappedRef<'a>(#[serde(with = "super::matrix")] &'a Array2<f64>);
    /// Serialize a missing channel as null and a present channel as `matrix` does.
    pub fn serialize<S: Serializer>(
        value: &Option<Arc<Array2<f64>>>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        value
            .as_ref()
            .map(|matrix| WrappedRef(matrix))
            .serialize(serializer)
    }
    /// Deserialize a missing or fully shaped channel into a new shared matrix.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Option<Arc<Array2<f64>>>, D::Error> {
        Ok(Option::<Wrapped>::deserialize(deserializer)?.map(|x| Arc::new(x.0)))
    }
}

/// Serde support for a shared score vector, with the form of `vector`.
pub(crate) mod shared_vector {
    use super::*;
    /// Serialize the shared vector as `vector` serializes a vector.
    pub fn serialize<S: Serializer>(
        value: &Arc<Vec<f64>>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        super::vector::serialize(value, serializer)
    }
    /// Deserialize a vector as `vector` does, into a new shared vector.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Arc<Vec<f64>>, D::Error> {
        super::vector::deserialize(deserializer).map(Arc::new)
    }
}

/// Serde support for a shared, read-only text. The serialized form is a plain JSON string.
/// Sharing lets a configuration stamp hold a long configuration text without a copy.
pub(crate) mod shared_text {
    use super::*;
    /// Serialize the text as a JSON string.
    pub fn serialize<S: Serializer>(
        value: &Arc<str>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(value)
    }
    /// Deserialize a JSON string into a new shared text.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Arc<str>, D::Error> {
        String::deserialize(deserializer).map(Arc::from)
    }
}
