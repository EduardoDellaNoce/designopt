//! Bind the native constant-force crash model to an explicit X-Ray evaluator identity.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_xray::{
    EvaluatorRegistry, MeasureResponse, MeasuresEvaluator, XRayConfig, XRayError,
};
use ndarray::{Array2, ArrayView2, array};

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
    // The crash model returns raw measures, which the limits do not change, so a limit edit
    // can relabel the retained samples without a model call.
    registry.declare_limit_independent_measures(CRASH_EVALUATOR_ID)?;
    Ok(registry)
}

/// Check that a workbook configuration declares the inputs and outputs of the five-variable crash model.
///
/// Input: a configuration read from an X-Ray workbook. Output: nothing when the configuration declares exactly
/// five design variables (`[F1, F2, m, d1, d2]` in model column order), one constant parameter (the impact speed), and
/// three performance quantities of interest (energy balance, peak acceleration, deformation order).
/// Errors: an input error with the DesignOptPy message "workbook must declare the five crash design variables, one
/// impact-speed parameter, and three crash quantities of interest" for any other count.
///
/// The crash model is fixed, so a workbook with other declarations cannot run. The check turns a late model error
/// inside a run folder into an input error before the folder exists. It counts the declarations only: their names,
/// bounds, and order remain the responsibility of the workbook.
pub fn check_crash_declarations(config: &XRayConfig) -> designopt_xray::Result<()> {
    if config.variables.len() != 5 || config.parameters.len() != 1 || config.quantities.len() != 3 {
        return Err(XRayError::InvalidInput(
            "workbook must declare the five crash design variables, one impact-speed parameter, and three crash quantities of interest".into(),
        ));
    }
    Ok(())
}

/// Replace the workbook's display monitor with an explicit one, or keep the workbook value.
///
/// Inputs: a configuration read from a workbook, and an optional one-based monitor ordinal.
/// `None` keeps the workbook value. `Some(n)` replaces it before a session or window starts.
/// Output: the monitor ordinal that the configuration now holds, which is the requested value.
/// Errors: an input error for `Some(0)`, because monitor ordinals start at one.
///
/// The monitor is a display control only. It changes no numerical evidence.
/// When a window opens, an ordinal above the number of connected monitors selects the last
/// monitor (see the `designopt-xray` monitor placement). The configuration keeps the requested value.
pub fn apply_monitor_override(
    config: &mut XRayConfig,
    monitor: Option<usize>,
) -> designopt_xray::Result<usize> {
    if let Some(ordinal) = monitor {
        if ordinal == 0 {
            return Err(XRayError::InvalidInput(
                "monitor must be a positive one-based ordinal".into(),
            ));
        }
        config.monitor = ordinal;
    }
    Ok(config.monitor)
}

/// Analytic good-force polygon and largest axis-aligned box for the two-force crash model.
/// Good designs satisfy the performance requirements. This model has no physical feasibility requirement.
#[derive(Debug, Clone)]
pub struct CrashGoodGeometry {
    /// Closed force vertices in newtons. Four rows describe a triangle; five describe a quadrilateral.
    pub polygon: Array2<f64>,
    /// Inclusive force bounds in newtons, with F1 first and F2 second.
    pub bounds: DesignBox,
}

/// Return the analytic good-force region and its largest box, without choosing an initial design.
/// `system_parameters` is `[mass kg, stroke1 m, stroke2 m, impact_speed m/s]`.
/// Mass and strokes must be positive finite values; speed must be finite and nonnegative.
/// `maximum_acceleration` is positive and finite, in metres per second squared.
/// Return an input error when the permitted force cannot create a positive-area region:
/// the region needs `M > E/(d1+d2)` (symbols below), and equality leaves zero area.
/// Derived quantities must stay finite at ordinary engineering magnitudes.
///
/// Energy absorption requires `d1*F1+d2*F2>=E`, with `E=m*v^2/2`.
/// Force order and acceleration require `0<=F1<=F2<=M`, with `M=m*maximum_acceleration`.
/// A largest box has lower corner `(l,u)` and upper corner `(u,M)`.
/// On the energy boundary, `l=max(0,(E-d2*u)/d1)`. Maximize `(u-l)*(M-u)` on both quadratic intervals.
pub fn car_crash_good_geometry(
    system_parameters: [f64; 4],
    maximum_acceleration: f64,
) -> Result<CrashGoodGeometry> {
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
            "crash good region is empty: acceleration limit cannot absorb the energy".into(),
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
    Ok(CrashGoodGeometry { polygon, bounds })
}

/// Return the exact share of a two-force box that holds good designs, or `None` for a box without area.
///
/// Inputs: the analytic geometry of `car_crash_good_geometry` and a box with two coordinates, F1 and F2 in newtons.
/// Output: `area(box ∩ good polygon) / area(box)`, a value in `[0, 1]`. `None` means unavailable:
/// a box with a zero-width side has no area, so the share is undefined.
/// Errors: an input error for a box that does not have two coordinates, and a numerical error when
/// the areas are not finite.
///
/// Behavior: the share is the purity of the box, the fraction of its area where every performance
/// requirement holds. It has no sampling error, unlike a share of random draws.
///
/// Theory: the good region is an intersection of half-planes, so its polygon is convex. The method
/// clips the polygon with the four half-planes of the box, one after another (Sutherland-Hodgman
/// clipping). Clipping a convex polygon by a half-plane gives the convex intersection, so the result
/// is the exact intersection polygon. The shoelace formula then gives its area. The result is exact
/// up to floating-point rounding, and it is clamped to `[0, 1]` against rounding.
pub fn good_area_fraction(
    geometry: &CrashGoodGeometry,
    candidate: &DesignBox,
) -> Result<Option<f64>> {
    if candidate.dimension() != 2 {
        return Err(DesignOptError::InvalidInput(
            "the good share of a crash box requires two force coordinates".into(),
        ));
    }
    let (lower, upper) = (candidate.lower(), candidate.upper());
    let box_area = (upper[0] - lower[0]) * (upper[1] - lower[1]);
    if box_area == 0.0 {
        return Ok(None);
    }
    // The stored polygon is closed: its last vertex repeats the first. Clip the open vertex list.
    let mut vertices: Vec<[f64; 2]> = geometry
        .polygon
        .rows()
        .into_iter()
        .take(geometry.polygon.nrows().saturating_sub(1))
        .map(|row| [row[0], row[1]])
        .collect();
    // Each half-plane keeps one side of `coordinate = bound`: lower bounds keep larger values.
    for (coordinate, bound, keep_larger) in [
        (0, lower[0], true),
        (0, upper[0], false),
        (1, lower[1], true),
        (1, upper[1], false),
    ] {
        let inside = |vertex: &[f64; 2]| {
            if keep_larger {
                vertex[coordinate] >= bound
            } else {
                vertex[coordinate] <= bound
            }
        };
        let mut clipped = Vec::with_capacity(vertices.len() + 1);
        for index in 0..vertices.len() {
            let current = vertices[index];
            let next = vertices[(index + 1) % vertices.len()];
            if inside(&current) {
                clipped.push(current);
            }
            if inside(&current) != inside(&next) {
                // The edge crosses the bound line, so its two coordinate values differ.
                let fraction =
                    (bound - current[coordinate]) / (next[coordinate] - current[coordinate]);
                let mut crossing = [0.0; 2];
                crossing[coordinate] = bound;
                let other = 1 - coordinate;
                crossing[other] = current[other] + fraction * (next[other] - current[other]);
                clipped.push(crossing);
            }
        }
        vertices = clipped;
        if vertices.is_empty() {
            return Ok(Some(0.0));
        }
    }
    // Shoelace formula, with coordinates relative to the lower box corner to limit cancellation.
    let twice_area: f64 = (0..vertices.len())
        .map(|index| {
            let (current, next) = (vertices[index], vertices[(index + 1) % vertices.len()]);
            let (x0, y0) = (current[0] - lower[0], current[1] - lower[1]);
            let (x1, y1) = (next[0] - lower[0], next[1] - lower[1]);
            x0 * y1 - x1 * y0
        })
        .sum();
    let share = (twice_area.abs() / 2.0) / box_area;
    if !share.is_finite() {
        return Err(DesignOptError::Numerical(
            "the good share of the crash box is outside the finite arithmetic range".into(),
        ));
    }
    Ok(Some(share.clamp(0.0, 1.0)))
}
