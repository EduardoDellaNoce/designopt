//! Bind the native constant-force crash model to an explicit X-Ray evaluator identity.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_xray::{EvaluatorRegistry, MeasureResponse, MeasuresEvaluator};
use ndarray::{Array1, Array2, ArrayView2, array};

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

/// Analytic feasible force polygon and largest axis-aligned box for the two-force crash model.
#[derive(Debug, Clone)]
pub struct CrashFeasibleGeometry {
    /// Closed force vertices in newtons. Four rows describe a triangle; five describe a quadrilateral.
    pub polygon: Array2<f64>,
    /// Inclusive force bounds in newtons, with F1 first and F2 second.
    pub bounds: DesignBox,
    /// Center of the largest box, a feasible interior seed in newtons.
    pub seed: Array1<f64>,
}

/// Return the analytic feasible force region, its largest box, and its center seed.
/// `system_parameters` is `[mass kg, stroke1 m, stroke2 m, impact_speed m/s]`.
/// Mass and strokes must be positive finite values; speed must be finite and nonnegative.
/// `maximum_acceleration` is positive and finite, in metres per second squared.
/// Return an input error when the permitted force cannot create a positive-area region.
/// Derived quantities must stay finite at ordinary engineering magnitudes.
///
/// Energy absorption requires `d1*F1+d2*F2>=E`, with `E=m*v^2/2`.
/// Force order and acceleration require `0<=F1<=F2<=M`, with `M=m*maximum_acceleration`.
/// A largest box has lower corner `(l,u)` and upper corner `(u,M)`.
/// On the energy boundary, `l=max(0,(E-d2*u)/d1)`. Maximize `(u-l)*(M-u)` on both quadratic intervals.
pub fn car_crash_feasible_geometry(
    system_parameters: [f64; 4],
    maximum_acceleration: f64,
) -> Result<CrashFeasibleGeometry> {
    let [mass, stroke1, stroke2, speed] = system_parameters;
    if system_parameters.iter().any(|value| !value.is_finite())
        || mass <= 0.0
        || stroke1 <= 0.0
        || stroke2 <= 0.0
        || speed < 0.0
        || !maximum_acceleration.is_finite()
        || maximum_acceleration <= 0.0
    {
        return Err(DesignOptError::InvalidInput(
            "crash geometry requires positive finite mass, strokes, acceleration, and nonnegative finite speed".into(),
        ));
    }
    // Step 1: energy and the maximum force permitted by the acceleration requirement.
    let energy = 0.5 * mass * speed * speed;
    let maximum_force = mass * maximum_acceleration;
    if !energy.is_finite() || !maximum_force.is_finite() {
        return Err(DesignOptError::Numerical(
            "crash kinetic energy or permitted force is not finite".into(),
        ));
    }
    let equal_force = energy / (stroke1 + stroke2);
    if maximum_force <= equal_force {
        return Err(DesignOptError::InvalidInput(
            "crash feasible region is empty: acceleration limit cannot absorb the energy".into(),
        ));
    }
    // Step 2: intersect the energy line with F2=M or F1=0, then close the polygon.
    let minimum_force1 = (energy - stroke2 * maximum_force) / stroke1;
    let transition = energy / stroke2;
    let polygon = if minimum_force1 >= 0.0 {
        array![
            [equal_force, equal_force],
            [maximum_force, maximum_force],
            [minimum_force1, maximum_force],
            [equal_force, equal_force]
        ]
    } else {
        array![
            [equal_force, equal_force],
            [maximum_force, maximum_force],
            [0.0, maximum_force],
            [0.0, transition],
            [equal_force, equal_force]
        ]
    };
    // Step 3: maximize box area while its lower-left corner lies on the energy line.
    let mut split_force = ((maximum_force + equal_force) / 2.0)
        .min(transition)
        .min(maximum_force)
        .max(equal_force);
    let mut lower_force1 = ((energy - stroke2 * split_force) / stroke1).max(0.0);
    let area = (split_force - lower_force1) * (maximum_force - split_force);
    // Step 4: after l reaches zero, the area is u*(M-u). Keep the larger optimum.
    if transition <= maximum_force {
        let alternative = (maximum_force / 2.0).max(equal_force).max(transition);
        if alternative * (maximum_force - alternative) > area {
            split_force = alternative;
            lower_force1 = 0.0;
        }
    }
    if polygon.iter().any(|value| !value.is_finite()) || !area.is_finite() {
        return Err(DesignOptError::Numerical(
            "crash geometry is outside the finite arithmetic range".into(),
        ));
    }
    let bounds = DesignBox::new(
        array![lower_force1, split_force],
        array![split_force, maximum_force],
    )?;
    let seed = bounds.lower() * 0.5 + bounds.upper() * 0.5;
    Ok(CrashFeasibleGeometry {
        polygon,
        bounds,
        seed,
    })
}
