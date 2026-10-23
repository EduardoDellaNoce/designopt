//! Bind the native constant-force crash model to an explicit X-Ray evaluator identity.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use designopt_core::{DesignOptError, Result};
use designopt_xray::{EvaluatorRegistry, MeasureResponse, MeasuresEvaluator};
use ndarray::ArrayView2;

use crate::crash_measures;

/// Stable identity of the actual compiled five-variable crash evaluator in this crate.
pub const CRASH_EVALUATOR_ID: &str = "examples.constant_force_crash";

/// Native evaluator contract version. It fixes the five input and three output column meanings.
pub const CRASH_EVALUATOR_VERSION: &str = "1";

/// Map finite five-column crash designs and one impact-speed parameter to raw X-Ray measures.
/// Input rows use `[force_1 N, force_2 N, mass kg, distance_1 m, distance_2 m]`.
/// Output rows use `[energy balance J, peak acceleration m/s^2, deformation order N]`.
/// Forces, strokes, and speed are nonnegative. Mass is positive. Arithmetic must remain finite.
/// See `crash_measures` for the constant-force energy model and its physical limitations.
pub fn evaluate_crash(samples: ArrayView2<'_, f64>, parameters: &[f64]) -> Result<MeasureResponse> {
    if parameters.len() != 1 {
        return Err(DesignOptError::InvalidInput(
            "X-Ray crash model requires one impact-speed parameter".into(),
        ));
    }
    let response = crash_measures(samples, parameters[0])?;
    Ok(MeasureResponse::performance_only(
        response.performance_measure().clone(),
    ))
}

/// Register the actual compiled crash evaluator and return an owned native registry.
/// Each factory call creates an independent model adapter. No workbook cell can import executable code.
pub fn crash_registry() -> designopt_xray::Result<EvaluatorRegistry> {
    let mut registry = EvaluatorRegistry::default();
    registry.register(
        CRASH_EVALUATOR_ID,
        CRASH_EVALUATOR_VERSION,
        Arc::new(|| {
            Box::new(MeasuresEvaluator {
                evaluator: evaluate_crash,
            })
        }),
    )?;
    Ok(registry)
}
