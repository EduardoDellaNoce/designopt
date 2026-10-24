//! Frictionless bead motion uses exact linear-segment travel times and a bracketed cycloid reference.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, InterpolationCurve, Result};
use ndarray::{Array1, Array2, ArrayView1};

/// Integrate frictionless bead travel along a finite piecewise-linear height curve, starting at rest.
///
/// `horizontal` and `height` have equal length, at least two nodes, and metre units.
/// Horizontal coordinates strictly increase. Heights may rise below the launch height, but cannot exceed it.
/// `gravity` is positive and finite, in metres per second squared. Return travel time in seconds.
/// A flat segment at the launch height has positive-infinite travel time because a resting bead cannot cross it.
/// Invalid geometry and nonrepresentable arithmetic return typed errors. Positive infinity is an explicit unreachable-curve signal.
///
/// Conservation of energy gives speed `v = sqrt(2*g*(launch_height-height))` at every node.
/// Gravity's tangential component is constant on a straight segment. Exact segment time is `2*length/(v_start+v_end)`.
/// This formula includes the finite launch limit when only the starting speed is zero.
/// It also treats uphill segments below launch height consistently as deceleration.
/// Assume constant gravity, no friction, no drag, and a bilateral track that holds the bead to the prescribed path.
/// The segment formula is exact for the specified polyline; approximation of a smooth curve requires refinement.
pub fn bead_polyline_time(
    horizontal: ArrayView1<'_, f64>,
    height: ArrayView1<'_, f64>,
    gravity: f64,
) -> Result<f64> {
    if horizontal.len() < 2
        || horizontal.len() != height.len()
        || horizontal
            .iter()
            .chain(height.iter())
            .any(|value| !value.is_finite())
        || horizontal
            .iter()
            .zip(horizontal.iter().skip(1))
            .any(|(first, second)| first >= second)
        || !gravity.is_finite()
        || gravity <= 0.0
        || height.iter().any(|value| *value > height[0])
    {
        return Err(DesignOptError::InvalidInput("bead path requires finite increasing horizontal nodes, aligned heights no higher than launch, and positive finite gravity".into()));
    }
    let mut speed = Array1::zeros(height.len());
    for (index, value) in height.iter().enumerate() {
        let drop = height[0] - value;
        let squared_speed = 2.0 * gravity * drop;
        if !drop.is_finite() || !squared_speed.is_finite() || (drop > 0.0 && squared_speed == 0.0) {
            return Err(DesignOptError::Numerical(
                "bead energy exceeds the representable numerical range".into(),
            ));
        }
        speed[index] = squared_speed.sqrt();
    }
    let mut total = 0.0;
    let mut compensation = 0.0;
    for segment in 0..horizontal.len() - 1 {
        let length = (horizontal[segment + 1] - horizontal[segment])
            .hypot(height[segment + 1] - height[segment]);
        let sum_speed = speed[segment] + speed[segment + 1];
        if sum_speed == 0.0 {
            return Ok(f64::INFINITY);
        }
        let time = 2.0 * (length / sum_speed);
        if !length.is_finite() || !sum_speed.is_finite() || !time.is_finite() || time <= 0.0 {
            return Err(DesignOptError::Numerical(
                "bead segment time is not positive and representable".into(),
            ));
        }
        let adjusted = time - compensation;
        let next = total + adjusted;
        compensation = (next - total) - adjusted;
        total = next;
    }
    if !total.is_finite() {
        return Err(DesignOptError::Numerical(
            "bead travel time overflowed".into(),
        ));
    }
    Ok(total)
}

/// Evaluate an actual native interpolation curve and return its refined-polyline bead travel time in seconds.
/// Use positive `subdivisions` per support interval and positive finite gravity in metres per second squared.
/// Heights and horizontal support locations use metres. Preserve every support knot in the integration grid.
/// The linear interpolation case is exact up to rounding for any positive subdivision count.
/// Cubic interpolation requires refinement: increasing subdivisions approximates the actual curve more closely.
/// Positive infinity retains the unreachable launch signal documented by `bead_polyline_time`.
pub fn bead_curve_time(
    curve: &InterpolationCurve,
    subdivisions: usize,
    gravity: f64,
) -> Result<f64> {
    if subdivisions == 0 || curve.locations().len() < 2 {
        return Err(DesignOptError::InvalidInput(
            "bead curve integration needs positive subdivisions and at least two support nodes"
                .into(),
        ));
    }
    let intervals = curve.locations().len() - 1;
    let count = intervals
        .checked_mul(subdivisions)
        .and_then(|value| value.checked_add(1))
        .filter(|value| *value <= isize::MAX as usize / std::mem::size_of::<f64>())
        .ok_or_else(|| {
            DesignOptError::InvalidInput("bead curve refinement size overflowed".into())
        })?;
    let horizontal = Array1::from_shape_fn(count, |index| {
        if index == count - 1 {
            curve.locations()[intervals]
        } else {
            let interval = index / subdivisions;
            let fraction = (index % subdivisions) as f64 / subdivisions as f64;
            curve.locations()[interval] * (1.0 - fraction)
                + curve.locations()[interval + 1] * fraction
        }
    });
    let height = curve.evaluate(horizontal.view())?;
    bead_polyline_time(horizontal.view(), height.view(), gravity)
}

/// First-arch cycloid joining an origin at height `vertical_distance` to a lower endpoint at height zero.
#[derive(Debug, Clone)]
pub struct CycloidReference {
    /// Positive rolling-circle radius in metres.
    pub radius: f64,
    /// Terminal parameter angle in radians, strictly between zero and two pi.
    pub angle: f64,
    /// Positive endpoint horizontal distance in metres.
    pub horizontal_distance: f64,
    /// Positive endpoint downward distance in metres.
    pub vertical_distance: f64,
}

impl CycloidReference {
    /// Return the analytic frictionless travel time `angle*sqrt(radius/gravity)` in seconds.
    /// Gravity, radius, and terminal angle must be positive and finite.
    pub fn travel_time(&self, gravity: f64) -> Result<f64> {
        if !gravity.is_finite()
            || gravity <= 0.0
            || !self.radius.is_finite()
            || self.radius <= 0.0
            || !self.angle.is_finite()
            || self.angle <= 0.0
            || self.angle >= std::f64::consts::TAU
        {
            return Err(DesignOptError::InvalidInput(
                "cycloid time requires positive finite radius, gravity, and a first-arch angle"
                    .into(),
            ));
        }
        let time = self.angle * (self.radius / gravity).sqrt();
        if !time.is_finite() || time <= 0.0 {
            return Err(DesignOptError::Numerical(
                "cycloid time is unrepresentable".into(),
            ));
        }
        Ok(time)
    }

    /// Return `count` finite `[horizontal position, absolute height]` rows sampled uniformly in angle.
    /// Require at least two rows. Force exact declared endpoints after verifying the solved endpoint relationship.
    /// Small launch-angle spacing resolves the steep initial cycloid with much denser horizontal spacing near launch.
    pub fn sample(&self, count: usize) -> Result<Array2<f64>> {
        if count < 2
            || !self.horizontal_distance.is_finite()
            || self.horizontal_distance <= 0.0
            || !self.vertical_distance.is_finite()
            || self.vertical_distance <= 0.0
        {
            return Err(DesignOptError::InvalidInput("cycloid sampling requires at least two nodes and positive finite endpoint distances".into()));
        }
        self.travel_time(1.0)?;
        let endpoint = cycloid_factors(self.angle);
        if (self.radius * endpoint.0 - self.horizontal_distance).abs()
            > 1e-8 * self.horizontal_distance
            || (self.radius * endpoint.1 - self.vertical_distance).abs()
                > 1e-8 * self.vertical_distance
        {
            return Err(DesignOptError::InvalidInput(
                "cycloid fields do not satisfy their declared endpoint relationship".into(),
            ));
        }
        let mut samples = Array2::from_shape_fn((count, 2), |(row, column)| {
            let angle = self.angle * row as f64 / (count - 1) as f64;
            let factors = cycloid_factors(angle);
            if column == 0 {
                self.radius * factors.0
            } else {
                self.vertical_distance - self.radius * factors.1
            }
        });
        samples[(0, 0)] = 0.0;
        samples[(0, 1)] = self.vertical_distance;
        samples[(count - 1, 0)] = self.horizontal_distance;
        samples[(count - 1, 1)] = 0.0;
        if samples.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::Numerical(
                "sampled cycloid coordinates are unrepresentable".into(),
            ));
        }
        Ok(samples)
    }
}

/// Solve the fastest frictionless descent cycloid between positive finite horizontal and downward metre distances.
/// Return radius, first-arch terminal angle, and endpoint data. Reject unresolved or nonrepresentable endpoint relationships.
///
/// Parametric geometry gives `x=r*(theta-sin(theta))` and downward distance `y=r*(1-cos(theta))`.
/// Remove radius and divide by `theta^2` to exclude the artificial zero-angle solution.
/// A bracket on `[0,2*pi]` has opposite residual signs for every ordinary positive endpoint pair.
/// Bisection reduces that bracket without an initial guess. Small-angle series avoid cancellation near launch.
/// The reference assumes constant gravity, no friction, and no additional geometric or contact constraints.
pub fn solve_cycloid(horizontal_distance: f64, vertical_distance: f64) -> Result<CycloidReference> {
    if !horizontal_distance.is_finite()
        || horizontal_distance <= 0.0
        || !vertical_distance.is_finite()
        || vertical_distance <= 0.0
    {
        return Err(DesignOptError::InvalidInput(
            "cycloid endpoint distances must be positive and finite".into(),
        ));
    }
    let scale = horizontal_distance.max(vertical_distance);
    let horizontal = horizontal_distance / scale;
    let vertical = vertical_distance / scale;
    if horizontal == 0.0 || vertical == 0.0 {
        return Err(DesignOptError::Numerical(
            "cycloid endpoint ratio is unrepresentable".into(),
        ));
    }
    let residual = |angle: f64| {
        let (h, v) = if angle < 1.0 {
            (
                angle / 6.0 * angle_minus_sine_series_ratio(angle),
                if angle == 0.0 {
                    0.5
                } else {
                    2.0 * ((angle / 2.0).sin() / angle).powi(2)
                },
            )
        } else {
            let factors = cycloid_factors(angle);
            (factors.0 / angle.powi(2), factors.1 / angle.powi(2))
        };
        horizontal * v - vertical * h
    };
    let mut lower = 0.0;
    let mut upper = std::f64::consts::TAU;
    for _ in 0..120 {
        let middle = 0.5 * lower + 0.5 * upper;
        if middle == lower || middle == upper {
            break;
        }
        if residual(middle) > 0.0 {
            lower = middle;
        } else {
            upper = middle;
        }
    }
    let angle = 0.5 * lower + 0.5 * upper;
    let (h, v) = cycloid_factors(angle);
    let radius = if h >= v {
        horizontal_distance / h
    } else {
        vertical_distance / v
    };
    let reference = CycloidReference {
        radius,
        angle,
        horizontal_distance,
        vertical_distance,
    };
    reference.sample(2)?;
    Ok(reference)
}

/// Return dimensionless horizontal and downward cycloid factors for a finite angle.
/// A series evaluates the cubic horizontal launch factor without subtracting nearly equal floating-point values.
fn cycloid_factors(angle: f64) -> (f64, f64) {
    let horizontal = if angle.abs() < 1.0 {
        angle.powi(3) / 6.0 * angle_minus_sine_series_ratio(angle)
    } else {
        angle - angle.sin()
    };
    (horizontal, 2.0 * (angle / 2.0).sin().powi(2))
}

/// Return the signed horizontal and vertical endpoint errors of a finite cycloid candidate.
/// `radius_angle` is `[radius, angle]`; `distance_xy` is `[horizontal distance, downward distance]`.
/// Return `[r*(theta-sin(theta))-x, y-r*2*sin(theta/2)^2]`, without requiring positive inputs.
/// Nonfinite input returns an input error. Unrepresentable reconstructed residuals return a numerical error.
/// Signed residuals retain the side of the endpoint. Squaring would erase signs and create double roots.
pub fn brachistochrone_endpoint_error(
    radius_angle: [f64; 2],
    distance_xy: [f64; 2],
) -> Result<[f64; 2]> {
    if radius_angle
        .iter()
        .chain(&distance_xy)
        .any(|value| !value.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "cycloid candidate and endpoint must be finite two-element vectors".into(),
        ));
    }
    let (horizontal, vertical) = cycloid_factors(radius_angle[1]);
    let residual = [
        radius_angle[0] * horizontal - distance_xy[0],
        distance_xy[1] - radius_angle[0] * vertical,
    ];
    if residual.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::Numerical(
            "cycloid endpoint residual is not finite".into(),
        ));
    }
    Ok(residual)
}

/// Evaluate `(theta-sin(theta))/(theta^3/6)` for `abs(theta)<1` with a nested Taylor series.
/// Return the dimensionless ratio. Terms through `theta^17/17!` avoid cancellation near zero.
fn angle_minus_sine_series_ratio(angle: f64) -> f64 {
    let square = angle * angle;
    let mut ratio = 1.0;
    for k in (2..=8).rev() {
        ratio = 1.0 - square / ((2 * k) * (2 * k + 1)) as f64 * ratio;
    }
    ratio
}
