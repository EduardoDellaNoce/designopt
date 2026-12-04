//! The built-in demo study: three variables and two performance requirements that each projection can explain.
//!
//! The variables `x`, `y`, and `z` have the design space `[-1, 1]` and the box `[-0.3, 0.3]`. The squared radius
//! couples all three coordinates, so the hidden coordinate changes the evidence of every pair. The coordinate sum
//! has a lower and an upper limit, so it violates on two sides. The command-line option `--demo` opens this study.
//!
//! ```
//! use designopt_xray::{XRayDomain, demo};
//!
//! let domain = XRayDomain::new(demo::configuration()?)?;
//! let registry = demo::registry()?;
//! assert_eq!(registry.models(), vec![("demo.sphere", "1")]);
//! let _model = registry.create(domain.config())?;
//! # Ok::<(), designopt_xray::XRayError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::{
    DesignParameter, DesignVariable, EvaluatorRegistry, MeasureResponse, MeasuresEvaluator,
    QuantityOfInterest, Result, XRayConfig,
};
use ndarray::{Array2, ArrayView2};
use std::sync::Arc;

/// Return the demo configuration for the evaluator `demo.sphere`, version 1.
///
/// Requirements: `squared_radius <= 0.65` and `-0.8 <= coordinate_sum <= 0.8`. The parameter `radius_scale` is
/// `1.0`. The configuration shows all three unordered pairs, with 1000 samples per pair and 256 designs per
/// evaluator call.
///
/// # Errors
///
/// None for this fixed input; the `Result` comes from the checked constructors.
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

/// Return the raw demo measures of `n` designs: column 0 is `radius_scale * (x^2 + y^2 + z^2)`, column 1 is
/// `x + y + z`.
///
/// Inputs: an `n`-by-3 design matrix and one parameter, `radius_scale`. Output: an `n`-by-2 performance measure
/// matrix and no physical feasibility measure.
///
/// # Errors
///
/// `InvalidInput` when the designs do not have three columns, or when the parameter list is not one finite positive
/// value.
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

/// Return a registry that holds the demo evaluator `demo.sphere`, version 1, as a [`MeasuresEvaluator`] of
/// [`measures`].
///
/// The registry declares the measures limit-independent
/// ([`EvaluatorRegistry::declare_limit_independent_measures`]), so a limit edit can relabel the retained samples
/// without a model call.
///
/// # Errors
///
/// None for this fixed input; the `Result` comes from the checked registration.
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
