//! Artificial bee colony controls and recorded source choices.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::population::population_options;
use super::support::{FromValue, ToValue};
use crate::{Args, BridgeResult, Value};
use designopt_point::population::{ArtificialBeeColonyIteration, ArtificialBeeColonyOptions};

impl FromValue for ArtificialBeeColonyOptions {
    /// Apply only the supplied population controls to the native colony defaults.
    fn read(value: &Value) -> BridgeResult<Self> {
        let mut options = Self::default();
        for (name, value) in
            Args::options(value, "artificial bee colony", &["population", "limit"])?
        {
            match name.as_str() {
                "population" => population_options(value, &mut options.population)?,
                "limit" => options.limit = Option::<usize>::read(value)?,
                _ => unreachable!("validated colony option"),
            }
        }
        Ok(options)
    }
}

evidence_record!(ArtificialBeeColonyIteration);
