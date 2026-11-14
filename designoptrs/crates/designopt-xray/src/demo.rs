//! A compiled three-variable study. Squared radius and sum limits make each projection interpretable.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    DesignParameter, DesignVariable, EvaluatorRegistry, MeasureResponse, MeasuresEvaluator,
    QuantityOfInterest, Result, XRayConfig,
};
use ndarray::{Array2, ArrayView2};
use std::sync::Arc;

/// Return a three-variable domain with radius and sum measures, one finite radius-scale parameter, and all pairs.
pub fn configuration() -> Result<XRayConfig> {
    let variables = ["x", "y", "z"]
        .into_iter()
        .map(|name| DesignVariable::new(name, -1.0, 1.0, -0.3, 0.3))
        .collect::<Result<Vec<_>>>()?;
    let mut radius = QuantityOfInterest::new("squared_radius", f64::NEG_INFINITY, 0.65)?;
    radius.display_name = "Squared radius".into();
    radius.violation_color = [235, 95, 75];
    let mut sum = QuantityOfInterest::new("coordinate_sum", -0.8, 0.8)?;
    sum.display_name = "Coordinate sum".into();
    sum.violation_color = [180, 110, 235];
    let mut config = XRayConfig::new(variables, vec![radius, sum], "demo.sphere")?;
    config
        .parameters
        .push(DesignParameter::new("radius_scale", 1.0)?);
    config.samples_per_pair = 1000;
    config.batch_size = 256;
    config.validate()?;
    Ok(config)
}

/// Evaluate finite n-by-3 designs and one positive scale parameter; return n-by-2 raw performance measures.
/// Squared radius couples all coordinates. Hidden-coordinate sampling therefore changes each pair's evidence.
pub fn measures(
    samples: ArrayView2<'_, f64>,
    parameters: &[f64],
) -> designopt_core::Result<MeasureResponse> {
    if samples.ncols() != 3
        || parameters.len() != 1
        || !parameters[0].is_finite()
        || parameters[0] <= 0.0
    {
        return Err(designopt_core::DesignOptError::InvalidInput(
            "demo requires three variables and one finite positive radius_scale parameter".into(),
        ));
    }
    let mut values = Array2::zeros((samples.nrows(), 2));
    for (r, row) in samples.rows().into_iter().enumerate() {
        values[(r, 0)] = row.iter().map(|x| x * x).sum::<f64>() * parameters[0];
        values[(r, 1)] = row.sum();
    }
    Ok(MeasureResponse::performance_only(values))
}

/// Return a registry containing the actual compiled demo evaluator, version 1, with
/// limit-independent raw measures declared, so a limit edit can relabel the retained samples.
pub fn registry() -> Result<EvaluatorRegistry> {
    let mut registry = EvaluatorRegistry::default();
    registry.register(
        "demo.sphere",
        "1",
        Arc::new(|| {
            Box::new(MeasuresEvaluator {
                evaluator: measures,
            })
        }),
    )?;
    // The demo returns raw measures, which the limits do not change.
    registry.declare_limit_independent_measures("demo.sphere")?;
    Ok(registry)
}
