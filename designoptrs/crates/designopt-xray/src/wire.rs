//! Encode signed infinity explicitly instead of silently replacing numerical signals with JSON null.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::Array2;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

/// A JSON number or an explicit signed-infinity string. NaN is never valid evidence.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum Number {
    Finite(f64),
    Special(String),
}

impl Number {
    /// Encode one real or signed infinite value. NaN is rejected by public boundaries.
    fn from_float(value: f64) -> Self {
        if value.is_finite() {
            Self::Finite(value)
        } else {
            Self::Special(
                if value == f64::INFINITY {
                    "+Infinity"
                } else if value == f64::NEG_INFINITY {
                    "-Infinity"
                } else {
                    "NaN"
                }
                .into(),
            )
        }
    }
    /// Decode a finite number or supported signed-infinity token; reject NaN and unknown tokens.
    fn into_float(self) -> std::result::Result<f64, String> {
        match self {
            Self::Finite(x) if x.is_finite() => Ok(x),
            Self::Special(s) if s == "+Infinity" => Ok(f64::INFINITY),
            Self::Special(s) if s == "-Infinity" => Ok(f64::NEG_INFINITY),
            _ => Err("expected a finite number or signed infinity".into()),
        }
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
        Number::from_float(*value).serialize(serializer)
    }
    /// Deserialize one scalar; reject NaN and unsupported special tokens.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<f64, D::Error> {
        Number::deserialize(deserializer)?
            .into_float()
            .map_err(D::Error::custom)
    }
}

/// Serde support for a row-major matrix with validated shape metadata.
pub(crate) mod matrix {
    use super::*;
    #[derive(Serialize, Deserialize)]
    struct Matrix {
        rows: usize,
        columns: usize,
        values: Vec<Number>,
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
                    sequence.serialize_element(&Number::from_float(value))?;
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
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Array2<f64>, D::Error> {
        let wire = Matrix::deserialize(deserializer)?;
        if wire.rows.checked_mul(wire.columns) != Some(wire.values.len()) {
            return Err(D::Error::custom(
                "matrix dimensions do not match stored values",
            ));
        }
        let values = wire
            .values
            .into_iter()
            .map(Number::into_float)
            .collect::<std::result::Result<Vec<_>, _>>()
            .map_err(D::Error::custom)?;
        Array2::from_shape_vec((wire.rows, wire.columns), values).map_err(D::Error::custom)
    }
}

/// Serde support for an optional numerical matrix.
pub(crate) mod optional_matrix {
    use super::*;
    #[derive(Serialize, Deserialize)]
    struct Wrapped(#[serde(with = "super::matrix")] Array2<f64>);
    #[derive(Serialize)]
    struct WrappedRef<'a>(#[serde(with = "super::matrix")] &'a Array2<f64>);
    /// Serialize an optional aligned channel, retaining missing and zero-column states separately.
    pub fn serialize<S: Serializer>(
        value: &Option<Array2<f64>>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        value.as_ref().map(WrappedRef).serialize(serializer)
    }
    /// Deserialize a missing or fully shaped channel.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Option<Array2<f64>>, D::Error> {
        Ok(Option::<Wrapped>::deserialize(deserializer)?.map(|x| x.0))
    }
}

/// Serde support for score vectors containing signed infinity.
pub(crate) mod vector {
    use super::*;
    /// Serialize every vector value with explicit infinity strings.
    pub fn serialize<S: Serializer>(
        value: &[f64],
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        value
            .iter()
            .copied()
            .map(Number::from_float)
            .collect::<Vec<_>>()
            .serialize(serializer)
    }
    /// Deserialize finite or signed infinite vector entries; reject NaN.
    pub fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Vec<f64>, D::Error> {
        Vec::<Number>::deserialize(deserializer)?
            .into_iter()
            .map(|x| x.into_float().map_err(D::Error::custom))
            .collect()
    }
}
