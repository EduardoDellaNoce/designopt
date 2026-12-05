//! Bind the native constant-force crash model to an explicit X-Ray evaluator identity, and give the analytic
//! good region of its two forces.
//!
//! X-Ray runs only evaluators that the program registers under an identity and a version
//! ([`crash_registry`]), so a workbook names a compiled model and cannot import executable code.
//!
//! With the mass, the strokes, and the impact speed fixed, the good designs of the two forces form a convex polygon.
//! Energy absorption requires `d1*F1 + d2*F2 >= E`, with the kinetic energy `E = m*v^2/2`. Force order and
//! acceleration require `0 <= F1 <= F2 <= M`, with the largest permitted force `M = m*a_max`. Each requirement is
//! a half-plane, so their intersection is convex. [`car_crash_good_geometry`] gives the polygon and its largest
//! axis-aligned box, and [`good_area_fraction`] gives the exact good share of any box. The model has no physical
//! feasibility requirement.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::sync::Arc;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_xray::{
    EvaluatorRegistry, MeasureResponse, MeasuresEvaluator, XRayConfig, XRayError,
};
use ndarray::{Array2, ArrayView2, array};

use crate::crash_measures;

/// Stable identity of the compiled five-variable crash evaluator of this crate.
pub const CRASH_EVALUATOR_ID: &str = "examples.constant_force_crash";

/// Native evaluator contract version. It fixes the five input and three output column meanings.
pub const CRASH_EVALUATOR_VERSION: &str = "1";

/// Map finite five-column crash designs and one impact-speed parameter to raw X-Ray measures.
///
/// Input rows use `[force_1 N, force_2 N, mass kg, distance_1 m, distance_2 m]`; `parameters` is
/// `[impact_speed m/s]`. Output rows use `[energy balance J, peak acceleration m/s^2, deformation order N]`.
/// [`crash_measures`] describes the constant-force energy model and its physical limits.
///
/// # Errors
///
/// `InvalidInput` when `parameters` does not hold one value, and the errors of
/// [`crash_measures`]: forces, strokes, and speed are nonnegative, mass is positive, and the
/// arithmetic must remain finite.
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

/// Register the compiled crash evaluator and return an owned native registry.
///
/// Each factory call creates an independent model adapter. The registry declares the measures independent of the
/// limits, so a limit edit relabels the retained samples without a model call.
///
/// # Errors
///
/// The registration errors of `EvaluatorRegistry`.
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
/// The configuration must declare exactly five design variables (`[F1, F2, m, d1, d2]` in model column order), one
/// constant parameter (the impact speed), and three performance quantities of interest (energy balance, peak
/// acceleration, deformation order). The crash model is fixed, so a workbook with other declarations cannot run. The
/// check turns a late model error inside a run folder into an input error before the folder exists. It counts the
/// declarations only: their names, bounds, and order remain the responsibility of the workbook.
///
/// # Errors
///
/// `InvalidInput` with the message "workbook must declare the five crash design variables, one impact-speed
/// parameter, and three crash quantities of interest" for any other count.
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
/// `monitor` is a one-based monitor ordinal. `None` keeps the workbook value; `Some(n)` replaces it before a session
/// or window starts. Returns the monitor ordinal that the configuration now holds. The monitor is a display control
/// only; it changes no numerical result. When a window opens, an ordinal above the number of connected monitors
/// selects the last monitor (see the `designopt-xray` monitor placement). The configuration keeps the requested value.
///
/// # Errors
///
/// `InvalidInput` for `Some(0)`, because monitor ordinals start at one.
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

/// Analytic good-force polygon and largest axis-aligned box for the two-force crash model ([module](self)).
#[derive(Debug, Clone)]
pub struct CrashGoodGeometry {
    /// Closed force vertices in newtons. Four rows describe a triangle; five describe a quadrilateral.
    pub polygon: Array2<f64>,
    /// Inclusive force bounds in newtons, with F1 first and F2 second.
    pub bounds: DesignBox,
}

/// Return the analytic good-force region and its largest box, without choosing an initial design.
///
/// `system_parameters` is `[mass kg, stroke1 m, stroke2 m, impact_speed m/s]`: mass and strokes positive and
/// finite, speed finite and nonnegative. `maximum_acceleration` is positive and finite, in metres per second
/// squared. Derived quantities must stay finite at ordinary engineering magnitudes. With the symbols of the
/// [module](self), a largest box has the lower corner `(l, u)` and the upper corner `(u, M)`. On the energy
/// boundary, `l = max(0, (E - d2*u)/d1)`, and the method maximizes `(u - l)*(M - u)` on both quadratic intervals.
///
/// # Errors
///
/// `InvalidInput` for an input outside its domain, and when the permitted force cannot create a positive-area
/// region: the region is empty for `M < E/(d1 + d2)`, and equality leaves the single good point `F1 = F2 = M`
/// with zero area. The two messages differ. `Numerical` when the energy, the permitted force, the polygon, or
/// the box area is not finite.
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
    if maximum_force < equal_force {
        return Err(DesignOptError::InvalidInput(
            "crash good region is empty: acceleration limit cannot absorb the energy".into(),
        ));
    }
    if maximum_force == equal_force {
        return Err(DesignOptError::InvalidInput(
            "crash good region has zero area: it is the single equal-force point F1 = F2 = E/(d1 + d2), and a box needs positive area".into(),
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
/// `geometry` comes from [`car_crash_good_geometry`]; `candidate` has two coordinates, F1 and F2 in newtons. The result
/// is `area(box ∩ good polygon) / area(box)` in `[0, 1]`: the purity of the box, the fraction of its area where every
/// performance requirement holds. It has no sampling error, unlike a share of random draws. `None` means
/// unavailable: a box with a zero-width side has no area, so the share is undefined.
///
/// The method clips the convex good polygon with the four half-planes of the box, one after another
/// (Sutherland-Hodgman clipping). Clipping a convex polygon by a half-plane gives the convex intersection, so the
/// result is the exact intersection polygon, and the shoelace formula gives its area. The share is exact up to
/// floating-point rounding, and it is clamped to `[0, 1]` against rounding.
///
/// # Errors
///
/// `InvalidInput` for a box that does not have two coordinates. `Numerical` when the areas are not finite.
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
