//! Sellar feedback model and shared single-trial reference cases from DesignOptPy.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

#[path = "../../examples/support/sellar.rs"]
mod model;
pub use model::sellar;

use designopt_mdo::Architecture;
use ndarray::Array1;
use serde::{Deserialize, Deserializer, de::DeserializeOwned};

/// Decode plain Python lists without ndarray's serialization envelope.
fn vector<'de, D: Deserializer<'de>>(data: D) -> std::result::Result<Array1<f64>, D::Error> {
    Vec::deserialize(data).map(Array1::from_vec)
}

#[derive(Deserialize)]
pub struct Trial<T> {
    pub architecture: Architecture,
    #[serde(deserialize_with = "vector")]
    pub initial_couplings: Array1<f64>,
    #[serde(deserialize_with = "vector")]
    pub packed: Array1<f64>,
    #[serde(deserialize_with = "vector")]
    pub values: Array1<f64>,
    #[serde(flatten)]
    pub expected: T,
}

/// Load the same trial points for the value and derivative tests.
pub fn trials<T: DeserializeOwned>() -> Vec<Trial<T>> {
    #[derive(Deserialize)]
    struct Vectors<T> {
        cases: Vec<Trial<T>>,
    }
    let data = include_str!("../data/reference-vectors/sellar.json");
    serde_json::from_str::<Vectors<T>>(data).unwrap().cases
}
