//! Frictionless bead motion uses exact linear-segment travel times and a bracketed cycloid reference.
//!
//! Behavior: [`bead_polyline_time`] and [`bead_curve_time`] integrate the travel time along a
//! polyline or a sampled interpolation curve. [`bead_slide_time`] evaluates one curve on the
//! quadratic grid of the DesignOptPy time model, and [`bead_slide_mapping`] maps the interior
//! heights of a curve to its travel time. [`solve_cycloid_with`] solves the analytical reference,
//! the first-arch cycloid, with an evaluation allowance, a callback, and a solve evidence record;
//! [`solve_cycloid`] is its plain form with the default options.
//!
//! Theory: conservation of energy gives the speed `v = sqrt(2*g*drop)` of a bead that starts at
//! rest. On a straight segment the tangential acceleration is constant, so the segment time is
//! exactly `2*length/(v_start + v_end)`. The cycloid is the brachistochrone: no curve between the
//! same end points is faster. Every function of this module uses the gravity [`BEAD_GRAVITY`]
//! unless it takes gravity as an input.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    ContinuousVariableMapping, DesignBox, DesignOptError, FunctionalMapping, FunctionalVariable,
    InterpolationCurve, MappingResponse, Result,
};
use ndarray::{Array1, Array2, ArrayView1};

/// Gravitational acceleration of [`bead_slide_time`], [`BeadSlideTimeModel`], and the bead study,
/// in metres per second squared. DesignOptPy `bead_slide_time` uses the same value.
pub const BEAD_GRAVITY: f64 = 9.80;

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

/// Return the travel time of one bead curve on the quadratic grid, the port of DesignOptPy `bead_slide_time`.
///
/// Behavior: the function evaluates `curve` once, at the `number_points` horizontal positions
/// `x_k = H*(k/(P - 1))^2`, `k = 0..P-1`, with `H = horizontal_distance` and `P = number_points`.
/// It joins the returned heights by straight segments and sums the exact segment times in index
/// order with a compensated sum. The grid is densest near the start, where the bead starts at rest
/// and its speed changes fastest.
///
/// Inputs:
/// - `curve`: a function `height = f(x)` that receives the grid and returns one absolute height per
///   position, in metres. The heights must start at `vertical_distance`, end at zero (each within
///   `1e-8 * vertical_distance`), and never exceed `vertical_distance * (1 + 1e-12)`.
/// - `horizontal_distance` and `vertical_distance`: positive finite distances `H` and `V` from the
///   start point `(0, V)` to the end point `(H, 0)`, in metres.
/// - `number_points`: the grid size `P`, at least two.
///
/// Output: the travel time in seconds, positive. `f64::INFINITY` when a segment has the speed sum
/// zero, which a segment flat at the start height gives: a bead at rest cannot cross it. This
/// positive infinity is a model rejection signal, as in DesignOptPy. A segment time that overflows
/// also gives `f64::INFINITY`.
///
/// Errors (`InvalidInput`): `"bead_slide_time needs positive finite distances and at least two
/// points"`; `"each curve must return one finite height per horizontal point"` for a wrong length or
/// a nonfinite height; `"curve endpoints must join vertical_distance to zero without rising"`. Errors
/// of `curve` propagate.
///
/// Theory: energy conservation gives the speed `v = sqrt(2*g*max(V - h, 0))` with
/// `g = BEAD_GRAVITY`. On a straight segment the tangential acceleration is constant, so the mean
/// speed is exactly `(v0 + v1)/2` and the segment time is `2*length/(v0 + v1)`. The sum is exact for
/// a polyline and approximates a smooth curve by its chords; the error falls as `number_points`
/// grows. A straight line is exact for every grid size. The clamp `max(V - h, 0)` keeps the tiny
/// rise that the tolerance allows from giving an imaginary speed.
pub fn bead_slide_time(
    curve: &mut dyn FnMut(ArrayView1<'_, f64>) -> Result<Array1<f64>>,
    horizontal_distance: f64,
    vertical_distance: f64,
    number_points: usize,
) -> Result<f64> {
    if !horizontal_distance.is_finite()
        || horizontal_distance <= 0.0
        || !vertical_distance.is_finite()
        || vertical_distance <= 0.0
        || number_points < 2
    {
        return Err(DesignOptError::InvalidInput(
            "bead_slide_time needs positive finite distances and at least two points".into(),
        ));
    }
    // The unit grid of NumPy `linspace(0, 1, P)`: `k * (1/(P - 1))`, with the last point exactly 1.
    let step = 1.0 / (number_points - 1) as f64;
    let horizontal = Array1::from_shape_fn(number_points, |k| {
        let unit = if k == number_points - 1 {
            1.0
        } else {
            k as f64 * step
        };
        horizontal_distance * (unit * unit)
    });
    let height = curve(horizontal.view())?;
    if height.len() != number_points || height.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "each curve must return one finite height per horizontal point".into(),
        ));
    }
    if (height[0] - vertical_distance).abs() > 1e-8 * vertical_distance
        || height[number_points - 1].abs() > 1e-8 * vertical_distance
        || height
            .iter()
            .any(|value| *value > vertical_distance + 1e-12 * vertical_distance)
    {
        return Err(DesignOptError::InvalidInput(
            "curve endpoints must join vertical_distance to zero without rising".into(),
        ));
    }
    let speed =
        height.mapv(|value| (2.0 * BEAD_GRAVITY * (vertical_distance - value).max(0.0)).sqrt());
    let mut total = 0.0;
    let mut compensation = 0.0;
    for segment in 0..number_points - 1 {
        let length = (horizontal[segment + 1] - horizontal[segment])
            .hypot(height[segment + 1] - height[segment]);
        let speed_sum = speed[segment] + speed[segment + 1];
        let time = 2.0 * length / speed_sum;
        // A zero speed sum (a flat start) or an overflow gives an infinite time, the rejection signal.
        if speed_sum == 0.0 || time.is_infinite() {
            return Ok(f64::INFINITY);
        }
        let adjusted = time - compensation;
        let next = total + adjusted;
        compensation = (next - total) - adjusted;
        total = next;
    }
    Ok(total)
}

/// Functional model of the bead study: one interpolation curve per design row to its travel time.
///
/// [`FunctionalMapping::map_functions`] receives one curve per design and returns one performance
/// column of [`bead_slide_time`] values, in seconds, and zero physical feasibility columns. The model
/// has no physical feasibility requirement.
#[derive(Debug, Clone, Copy)]
pub struct BeadSlideTimeModel {
    /// Positive finite horizontal distance `H` from the start to the end point, in metres.
    pub horizontal_distance: f64,
    /// Positive finite drop `V` from the start to the end point, in metres.
    pub vertical_distance: f64,
    /// Points of the quadratic time grid, at least two.
    pub interpolation_points: usize,
}

impl FunctionalMapping for BeadSlideTimeModel {
    /// Return one travel time per functional design, as one performance column, and no physical column.
    ///
    /// Input: one vector per design that holds exactly one curve. Output: a `(n, 1)` performance
    /// measure in seconds (`+inf` for a curve that is flat at its start height) and a `(n, 0)`
    /// physical feasibility measure. Errors: `InvalidInput` for a design without exactly one curve,
    /// and the errors of [`bead_slide_time`] and of the curve evaluation.
    fn map_functions(&mut self, samples: &[Vec<InterpolationCurve>]) -> Result<MappingResponse> {
        let mut times = Array2::zeros((samples.len(), 1));
        for (row, curves) in samples.iter().enumerate() {
            let [curve] = curves.as_slice() else {
                return Err(DesignOptError::InvalidInput(
                    "each bead design must hold exactly one height curve".into(),
                ));
            };
            times[(row, 0)] = bead_slide_time(
                &mut |positions| curve.evaluate(positions),
                self.horizontal_distance,
                self.vertical_distance,
                self.interpolation_points,
            )?;
        }
        MappingResponse::new(times, Array2::zeros((samples.len(), 0)))
    }
}

/// The mapping from the interior heights of a bead curve to its travel time, with its node positions
/// and design space.
pub struct BeadSlideMapping {
    /// Mapping from design rows of `N` heights, in metres, to one travel-time column, in seconds. It
    /// joins the fixed start `(0, V)`, the heights, and the fixed end `(H, 0)` with piecewise cubic
    /// Hermite interpolation (PCHIP), with extrapolation on.
    pub mapping: ContinuousVariableMapping<BeadSlideTimeModel>,
    /// The `N` increasing horizontal positions of the free heights, in metres.
    pub node_positions: Array1<f64>,
    /// The design space `[-V, V]` of every height, in metres. The bounds apply to the nodes, not to
    /// the interpolant.
    pub design_space: DesignBox,
}

/// Build the mapping from the interior heights of a bead curve to its travel time, the port of
/// DesignOptPy `bead_slide_mapping`.
///
/// Behavior: the curve joins the start point `(0, V)` to the end point `(H, 0)`. Its design
/// variables are the heights at `N` equally spaced interior positions `x_i = i*H/(N + 1)`,
/// `i = 1..N`. With `step = H/(N + 1)`, the positions are the grid
/// `step + u_i*((H - step) - step)` of the unit grid `u_i` of NumPy `linspace(0, 1, N)`, with both
/// ends exact; one height (`N = 1`) sits at `H/2`. The mapping joins the fixed end points and the
/// heights of one design row into one PCHIP curve and returns its [`bead_slide_time`] on
/// `interpolation_points` quadratically spaced points.
///
/// Inputs: `horizontal_distance` (`H`) and `vertical_distance` (`V`), positive and finite, in metres;
/// `number_heights` (`N`), at least one and less than `usize::MAX`; `interpolation_points` (`P`), at
/// least two.
///
/// Output: the [`BeadSlideMapping`] with the mapping, the node positions, and the design space
/// `[-V, V]^N`.
///
/// Errors (`InvalidInput`): `"horizontal_distance must be positive and finite"`,
/// `"vertical_distance must be positive and finite"`, `"number_heights must be positive"`,
/// `"interpolation_points must be at least 2"`, `"number_heights must be less than usize::MAX"` (the
/// spacing `H/(N + 1)` needs `N + 1`; the check comes before any allocation), and the construction errors
/// of the functional variable.
///
/// Theory: PCHIP (piecewise cubic Hermite interpolation with shape-preserving slopes) adds no extremum
/// between two nodes, so a curve whose heights stay at most `V` never rises above its start. The
/// interpolant extrapolates, but the time model queries it only inside `[0, H]`. A segment flat at the
/// start height gives `+inf`, a model rejection.
pub fn bead_slide_mapping(
    horizontal_distance: f64,
    vertical_distance: f64,
    number_heights: usize,
    interpolation_points: usize,
) -> Result<BeadSlideMapping> {
    for (name, value) in [
        ("horizontal_distance", horizontal_distance),
        ("vertical_distance", vertical_distance),
    ] {
        if !value.is_finite() || value <= 0.0 {
            return Err(DesignOptError::InvalidInput(format!(
                "{name} must be positive and finite"
            )));
        }
    }
    if number_heights == 0 {
        return Err(DesignOptError::InvalidInput(
            "number_heights must be positive".into(),
        ));
    }
    if interpolation_points < 2 {
        return Err(DesignOptError::InvalidInput(
            "interpolation_points must be at least 2".into(),
        ));
    }
    // `N + 1` overflows `usize` for `N == usize::MAX`: a debug build panics, and a release build wraps to 0,
    // so the spacing would be `H / 0`. Such a count cannot run in any case, because the node and bound
    // arrays of `N` entries cannot be allocated, so it is an input error before any allocation.
    let intervals = number_heights.checked_add(1).ok_or_else(|| {
        DesignOptError::InvalidInput("number_heights must be less than usize::MAX".into())
    })?;
    let step = horizontal_distance / intervals as f64;
    let last = horizontal_distance - step;
    // The node grid of the DesignOptPy setup: `lower + u*(upper - lower)` on the unit grid of
    // `linspace(0, 1, N)`, with both ends assigned exactly.
    let unit_step = if number_heights > 1 {
        1.0 / (number_heights - 1) as f64
    } else {
        0.0
    };
    let node_positions = Array1::from_shape_fn(number_heights, |i| {
        if i == 0 {
            step
        } else if i == number_heights - 1 {
            last
        } else {
            step + i as f64 * unit_step * (last - step)
        }
    });
    let variable = FunctionalVariable::new(
        node_positions.clone(),
        ndarray::array![0.0, horizontal_distance],
        ndarray::array![vertical_distance, 0.0],
    )?;
    // The adapter keeps its defaults: PCHIP with extrapolation.
    let mapping = ContinuousVariableMapping::new(
        BeadSlideTimeModel {
            horizontal_distance,
            vertical_distance,
            interpolation_points,
        },
        vec![variable],
    )?;
    let design_space = DesignBox::new(
        Array1::from_elem(number_heights, -vertical_distance),
        Array1::from_elem(number_heights, vertical_distance),
    )?;
    Ok(BeadSlideMapping {
        mapping,
        node_positions,
        design_space,
    })
}

/// First-arch cycloid joining an origin at height `vertical_distance` to a lower endpoint at height zero.
///
/// [`solve_cycloid_with`] returns this record only for a qualified solve. A literal of this struct
/// is not checked; [`CycloidReference::sample`] checks its endpoint relationship.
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
    /// Positive finite relative endpoint tolerance that qualified the reference
    /// ([`CycloidSolveOptions::endpoint_tolerance`], default `1e-8`). [`CycloidReference::sample`]
    /// checks each reconstructed endpoint coordinate against this tolerance times its distance.
    pub endpoint_tolerance: f64,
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
    ///
    /// Require at least two rows. Before sampling, check the endpoint relationship: each
    /// reconstructed endpoint coordinate must lie within `endpoint_tolerance` times its distance.
    /// Then force the exact declared endpoints. Small launch-angle spacing resolves the steep initial
    /// cycloid with much denser horizontal spacing near launch.
    ///
    /// Errors: `InvalidInput` for fewer than two rows, nonpositive or nonfinite distances, a
    /// nonpositive or nonfinite `endpoint_tolerance`, the errors of [`CycloidReference::travel_time`],
    /// and `"cycloid fields do not satisfy their declared endpoint relationship"`; `Numerical` for
    /// unrepresentable sampled coordinates.
    pub fn sample(&self, count: usize) -> Result<Array2<f64>> {
        if count < 2
            || !self.horizontal_distance.is_finite()
            || self.horizontal_distance <= 0.0
            || !self.vertical_distance.is_finite()
            || self.vertical_distance <= 0.0
            || !self.endpoint_tolerance.is_finite()
            || self.endpoint_tolerance <= 0.0
        {
            return Err(DesignOptError::InvalidInput("cycloid sampling requires at least two nodes, positive finite endpoint distances, and a positive finite endpoint tolerance".into()));
        }
        self.travel_time(1.0)?;
        let endpoint = cycloid_factors(self.angle);
        if (self.radius * endpoint.0 - self.horizontal_distance).abs()
            > self.endpoint_tolerance * self.horizontal_distance
            || (self.radius * endpoint.1 - self.vertical_distance).abs()
                > self.endpoint_tolerance * self.vertical_distance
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

/// Options of [`solve_cycloid_with`]. The names and defaults equal the keywords of DesignOptPy
/// `solve_brachistochrone`.
#[derive(Debug, Clone, PartialEq)]
pub struct CycloidSolveOptions {
    /// Absolute angle tolerance of the bracketed solve, in radians. Positive and finite. Default `1e-14`.
    pub root_absolute_tolerance: f64,
    /// Relative angle tolerance of the bracketed solve. Finite and at least `4 * f64::EPSILON`.
    /// Default `1e-14`.
    pub root_relative_tolerance: f64,
    /// Most bisection steps after the two bracket ends, at least one. Default 100. With the default
    /// tolerances, about 47 to 50 steps reach convergence on `[0, 2*pi]`.
    pub max_iterations: usize,
    /// Evaluation allowance: the most residual evaluations, bracket ends included. `None` (default)
    /// sets no allowance; `Some(k)` needs `k >= 1`. A solve that needs one more evaluation stops with
    /// [`CycloidSolveTermination::EvaluationLimit`], which never qualifies.
    pub max_function_evaluations: Option<usize>,
    /// Relative tolerance of each reconstructed endpoint coordinate. Positive and finite. Default `1e-8`.
    pub endpoint_tolerance: f64,
}

impl Default for CycloidSolveOptions {
    /// Return the defaults of DesignOptPy `solve_brachistochrone`: root tolerances `1e-14`, 100
    /// iterations, no evaluation allowance, and the endpoint tolerance `1e-8`.
    fn default() -> Self {
        Self {
            root_absolute_tolerance: 1e-14,
            root_relative_tolerance: 1e-14,
            max_iterations: 100,
            max_function_evaluations: None,
            endpoint_tolerance: 1e-8,
        }
    }
}

impl CycloidSolveOptions {
    /// Check every option against its documented domain. Return an input error for the first violation.
    ///
    /// Errors (`InvalidInput`): `"root tolerances must be positive and finite, and
    /// root_relative_tolerance at least 4*eps"`, `"max_iterations must be positive"`,
    /// `"max_function_evaluations must be positive when given"`, and `"endpoint_tolerance must be
    /// positive and finite"`.
    pub fn validate(&self) -> Result<()> {
        let invalid = |message: &str| Err(DesignOptError::InvalidInput(message.into()));
        if !self.root_absolute_tolerance.is_finite()
            || self.root_absolute_tolerance <= 0.0
            || !self.root_relative_tolerance.is_finite()
            || self.root_relative_tolerance < 4.0 * f64::EPSILON
        {
            return invalid(
                "root tolerances must be positive and finite, and root_relative_tolerance at least 4*eps",
            );
        }
        if self.max_iterations == 0 {
            return invalid("max_iterations must be positive");
        }
        if self.max_function_evaluations == Some(0) {
            return invalid("max_function_evaluations must be positive when given");
        }
        if !self.endpoint_tolerance.is_finite() || self.endpoint_tolerance <= 0.0 {
            return invalid("endpoint_tolerance must be positive and finite");
        }
        Ok(())
    }
}

/// Why the angle solve of [`solve_cycloid_with`] stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CycloidSolveTermination {
    /// The bracket met its tolerances, or a residual was exactly zero, `"converged"`.
    Converged,
    /// `max_iterations` bisection steps ran without convergence, `"iteration-limit"`.
    IterationLimit,
    /// The next residual evaluation would exceed `max_function_evaluations`, `"evaluation-limit"`.
    EvaluationLimit,
    /// The callback returned true, `"callback-stop"`.
    CallbackStop,
}

impl CycloidSolveTermination {
    /// Return the DesignOptPy value: `converged`, `iteration-limit`, `evaluation-limit`, or `callback-stop`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Converged => "converged",
            Self::IterationLimit => "iteration-limit",
            Self::EvaluationLimit => "evaluation-limit",
            Self::CallbackStop => "callback-stop",
        }
    }

    /// Parse a name under the choice-name rule of `designopt_core::choice_names`, or return `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(
            name,
            [
                "converged",
                "iteration-limit",
                "evaluation-limit",
                "callback-stop"
            ]
        ) {
            Some("converged") => Some(Self::Converged),
            Some("iteration-limit") => Some(Self::IterationLimit),
            Some("evaluation-limit") => Some(Self::EvaluationLimit),
            Some("callback-stop") => Some(Self::CallbackStop),
            _ => None,
        }
    }
}

/// One qualification check of a cycloid reference, in the order of the checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CycloidCheck {
    /// The angle solve converged, `"termination"`.
    Termination,
    /// The radius is positive and finite, `"radius"`.
    Radius,
    /// The angle lies on the first arch, `0 < theta < 2*pi`, `"first-arch"`.
    FirstArch,
    /// Every endpoint error exists, is finite, and lies within `endpoint_tolerance` times its
    /// distance, `"endpoint-residual"`.
    EndpointResidual,
}

impl CycloidCheck {
    /// Return the DesignOptPy value: `termination`, `radius`, `first-arch`, or `endpoint-residual`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Termination => "termination",
            Self::Radius => "radius",
            Self::FirstArch => "first-arch",
            Self::EndpointResidual => "endpoint-residual",
        }
    }

    /// Parse a name under the choice-name rule of `designopt_core::choice_names`, or return `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(
            name,
            ["termination", "radius", "first-arch", "endpoint-residual"]
        ) {
            Some("termination") => Some(Self::Termination),
            Some("radius") => Some(Self::Radius),
            Some("first-arch") => Some(Self::FirstArch),
            Some("endpoint-residual") => Some(Self::EndpointResidual),
            _ => None,
        }
    }
}

/// One residual evaluation of the cycloid angle solve, as the callback of [`solve_cycloid_with`] receives it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CycloidSolveStep {
    /// One-based count of residual evaluations so far, bracket ends included. The first two
    /// steps are the bracket ends.
    pub evaluation: usize,
    /// Evaluated cycloid angle, in radians, in `[0, 2*pi]`.
    pub angle: f64,
    /// Scaled residual `f(angle)` of the angle equation. A positive value means that the angle lies
    /// below the root.
    pub residual: f64,
}

/// How the cycloid angle solve ended and which qualification checks it failed.
///
/// [`solve_cycloid_with`] returns this record for every solve that reaches the bracket test,
/// qualified or not, so a failed solve can be inspected. The fields equal the fields of
/// DesignOptPy `CycloidSolveEvidence`. The counts count bisection steps here and Brent steps in
/// DesignOptPy, so they differ between the languages while the solutions agree to the tolerances.
#[derive(Debug, Clone, PartialEq)]
pub struct CycloidSolveEvidence {
    /// Why the angle solve stopped.
    pub termination: CycloidSolveTermination,
    /// Completed bisection steps, at least zero. A stop during a step does not count that step.
    /// Rust always measures it; DesignOptPy reports `None` after an allowance or callback stop.
    pub iterations: usize,
    /// Residual evaluations, both bracket ends included. The count includes the evaluation that the
    /// callback stopped.
    pub function_evaluations: usize,
    /// Returned root of a converged or iteration-limited solve, or the last evaluated angle after a
    /// stop, in radians, in `[0, 2*pi]`.
    pub angle: f64,
    /// Scaled residual `f(angle)`, evaluated again without counting and without the callback.
    /// Dimensionless.
    pub angle_residual: f64,
    /// Generating-circle radius from the larger endpoint factor, in metres. `None` when the larger
    /// factor is zero or the radius is not positive and finite.
    pub radius: Option<f64>,
    /// Signed endpoint errors `[r*(theta - sin(theta)) - x, y - r*(1 - cos(theta))]`
    /// ([`brachistochrone_endpoint_error`]), in metres. `None` when `radius` is `None` or an error is
    /// not finite.
    pub endpoint_residual: Option<[f64; 2]>,
    /// Failed qualification checks, in the order of [`CycloidCheck`]. Empty for a qualified solve.
    pub failed_checks: Vec<CycloidCheck>,
    /// Evaluation allowance of the solve, or `None` for no allowance.
    pub max_function_evaluations: Option<usize>,
    /// Relative endpoint tolerance of the `endpoint-residual` check.
    pub endpoint_tolerance: f64,
}

/// The outcome of [`solve_cycloid_with`]: the reference of a qualified solve and the evidence of every solve.
#[derive(Debug, Clone)]
pub struct CycloidSolve {
    /// The qualified cycloid, or `None` when a qualification check failed.
    pub reference: Option<CycloidReference>,
    /// How the solve ended and which checks it failed.
    pub evidence: CycloidSolveEvidence,
}

/// Solve and check the first-arch cycloid to an endpoint, with an evaluation allowance, a callback,
/// and solve evidence, the port of DesignOptPy `solve_brachistochrone`.
///
/// Behavior: the function finds the cycloid that joins the origin to the endpoint
/// `horizontal_distance` to the side and `vertical_distance` below. It solves one equation for the
/// terminal angle on the bracket `[0, 2*pi]` by bisection, computes the radius, and checks the result.
///
/// 1. It checks the distances and the options before any evaluation.
/// 2. Each residual evaluation is one counted step: when the count equals the allowance, the solve
///    stops with `EvaluationLimit` before the evaluation; after the evaluation, the callback receives
///    a [`CycloidSolveStep`], and a `true` return stops the solve with `CallbackStop`.
/// 3. It evaluates `f(0)` (evaluation 1) and `f(2*pi)` (evaluation 2). A zero residual at an end
///    stops with `Converged` at that end after zero iterations. Two nonzero residuals of the same
///    sign are a bracket without a root (see the shallow case below).
/// 4. Then at most `max_iterations` bisection steps: `mid = 0.5*lower + 0.5*upper`; evaluate
///    `f(mid)`; replace `lower` when `f(mid) > 0`, else `upper`. The solve has converged when
///    `f(mid) == 0` or `upper - lower <= root_absolute_tolerance + root_relative_tolerance * |mid|`;
///    the angle is then `mid`. Without convergence, the termination is `IterationLimit` and the angle
///    is the last `mid`. After a stop, the angle is the last evaluated angle.
/// 5. The radius comes from the larger endpoint factor, the endpoint errors from
///    [`brachistochrone_endpoint_error`], and the checks run in the order of [`CycloidCheck`].
///
/// Inputs: positive finite distances in metres; `options` (see [`CycloidSolveOptions`]); `callback`,
/// `None` or a function of each step that returns `true` to stop.
///
/// Output: `Ok(CycloidSolve)` with `reference` `Some` for a qualified solve (termination `Converged`,
/// no failed check) and `None` otherwise; the evidence of every solve. An allowance stop is a budget
/// stop, not an error, so it returns `Ok` with evidence.
///
/// Errors:
/// - `InvalidInput` before any evaluation: `"cycloid endpoint distances must be positive and finite"`
///   and the errors of [`CycloidSolveOptions::validate`].
/// - `Numerical("cycloid endpoint ratio is unrepresentable")` before any evaluation, when a distance
///   divided by the larger distance underflows to zero (an aspect ratio beyond about `1e308`).
/// - `Numerical("cycloid residual has no sign change on [0, 2*pi]; the endpoint aspect ratio is beyond
///   the supported range")` after the two bracket-end evaluations, without evidence.
///
/// Theory: the end point of a cycloid of radius `r` at angle `theta` is `x = r*(theta - sin(theta))`,
/// `y = r*(1 - cos(theta))`. Their ratio eliminates `r`: `(theta - sin(theta))/(1 - cos(theta)) = x/y`.
/// On `0 < theta < 2*pi` the left side increases monotonically from 0 to infinity, so the equation has
/// exactly one root there. The solved function has no false root at zero: with `xs, ys` the distances
/// divided by their maximum, it is `f(theta) = xs*v(theta) - ys*h(theta)` with
/// `h = (theta - sin(theta))/theta^2` and `v = (1 - cos(theta))/theta^2`. Then `f(0) = xs/2 > 0` and
/// `f(2*pi) = -ys/(2*pi) < 0`, so `[0, 2*pi]` is a bracket. Below `theta = 1`, a series replaces the
/// direct difference in `h` to avoid the loss of digits of a subtraction of nearly equal values
/// (cancellation). The radius uses the larger endpoint factor (`x/(theta - sin(theta))` or
/// `y/(1 - cos(theta))`), because the smaller one vanishes at one end of the bracket and would amplify
/// its rounding error. The endpoint test is relative to each distance, so it does not depend on the
/// length unit.
///
/// Numeric domain and limits: beyond an aspect ratio `y/x` or `x/y` of about `1e14`, double precision
/// cannot resolve the smaller coordinate to the default endpoint tolerance, and the solve fails the
/// `endpoint-residual` check. Far beyond that limit, rounding at the bracket ends decides the outcome.
/// Shallow endpoint: a scaled vertical distance that underflows gives the `unrepresentable` error
/// before any evaluation; from `x/y` of about `2e32`, the computed `f(2*pi)` stays positive (`sin(pi)`
/// rounds to about `1.2e-16`), so the bracket has no sign change and the solve returns the
/// `no sign change` error after two evaluations, as DesignOptPy `brentq` raises its `ValueError`
/// without evidence. Steep endpoint: from `y/x` of about `1e16`, the solve is unqualified in both
/// languages, but the failed checks can differ: DesignOptPy converges at the angle 0 and fails
/// `radius`, `first-arch`, and `endpoint-residual`; the bisection stops near `5.6e-15` rad and fails
/// `endpoint-residual` only.
///
/// Counts: `iterations` and `function_evaluations` count bisection steps here and Brent steps in
/// DesignOptPy, so the counts differ between the languages (for the end point `(4, 2)`: 47 iterations
/// and 49 evaluations here, 11 iterations and 12 evaluations in DesignOptPy), while the solutions agree
/// to the tolerances. The reference assumes constant gravity, no friction, and no additional geometric
/// or contact constraints.
pub fn solve_cycloid_with(
    horizontal_distance: f64,
    vertical_distance: f64,
    options: &CycloidSolveOptions,
    mut callback: Option<&mut dyn FnMut(&CycloidSolveStep) -> bool>,
) -> Result<CycloidSolve> {
    if !horizontal_distance.is_finite()
        || horizontal_distance <= 0.0
        || !vertical_distance.is_finite()
        || vertical_distance <= 0.0
    {
        return Err(DesignOptError::InvalidInput(
            "cycloid endpoint distances must be positive and finite".into(),
        ));
    }
    options.validate()?;
    let scale = horizontal_distance.max(vertical_distance);
    let horizontal = horizontal_distance / scale;
    let vertical = vertical_distance / scale;
    if horizontal == 0.0 || vertical == 0.0 {
        return Err(DesignOptError::Numerical(
            "cycloid endpoint ratio is unrepresentable".into(),
        ));
    }

    // Step 1: count each residual evaluation. The allowance check runs before an evaluation,
    // and the callback runs after it. `Err(termination)` is a stop, not an error.
    let mut function_evaluations = 0_usize;
    let mut last_angle = f64::NAN;
    let mut evaluate = |angle: f64| -> std::result::Result<f64, CycloidSolveTermination> {
        if options.max_function_evaluations == Some(function_evaluations) {
            return Err(CycloidSolveTermination::EvaluationLimit);
        }
        let value = scaled_angle_residual(angle, horizontal, vertical);
        function_evaluations += 1;
        last_angle = angle;
        let step = CycloidSolveStep {
            evaluation: function_evaluations,
            angle,
            residual: value,
        };
        if callback.as_mut().is_some_and(|callback| callback(&step)) {
            return Err(CycloidSolveTermination::CallbackStop);
        }
        Ok(value)
    };

    // Step 2: the bracket ends, then bisection on [0, 2*pi].
    let mut iterations = 0_usize;
    let (termination, angle) = 'solve: {
        let mut lower = 0.0;
        let mut upper = std::f64::consts::TAU;
        let lower_value = match evaluate(lower) {
            Ok(value) => value,
            Err(stop) => break 'solve (stop, last_angle),
        };
        let upper_value = match evaluate(upper) {
            Ok(value) => value,
            Err(stop) => break 'solve (stop, last_angle),
        };
        // A zero residual at a bracket end is a root, as Brent's method returns it.
        if lower_value == 0.0 {
            break 'solve (CycloidSolveTermination::Converged, lower);
        }
        if upper_value == 0.0 {
            break 'solve (CycloidSolveTermination::Converged, upper);
        }
        // The rule of Brent's method: a bracket needs a sign change.
        if (lower_value > 0.0) == (upper_value > 0.0) {
            return Err(DesignOptError::Numerical(
                "cycloid residual has no sign change on [0, 2*pi]; the endpoint aspect ratio is beyond the supported range"
                    .into(),
            ));
        }
        let mut middle = upper;
        while iterations < options.max_iterations {
            middle = 0.5 * lower + 0.5 * upper;
            let value = match evaluate(middle) {
                Ok(value) => value,
                Err(stop) => break 'solve (stop, last_angle),
            };
            // A positive residual means that the angle lies below the root.
            if value > 0.0 {
                lower = middle;
            } else {
                upper = middle;
            }
            iterations += 1;
            if value == 0.0
                || upper - lower
                    <= options.root_absolute_tolerance
                        + options.root_relative_tolerance * middle.abs()
            {
                break 'solve (CycloidSolveTermination::Converged, middle);
            }
        }
        (CycloidSolveTermination::IterationLimit, middle)
    };
    // The residual at the returned angle, computed again without counting and without callback.
    let angle_residual = scaled_angle_residual(angle, horizontal, vertical);

    // Step 3: the radius from the larger endpoint factor, and the signed endpoint errors.
    let (horizontal_factor, vertical_factor) = cycloid_factors(angle);
    let radius = if horizontal_factor.max(vertical_factor) > 0.0 {
        let candidate = if horizontal_factor >= vertical_factor {
            horizontal_distance / horizontal_factor
        } else {
            vertical_distance / vertical_factor
        };
        (candidate.is_finite() && candidate > 0.0).then_some(candidate)
    } else {
        None
    };
    let endpoint_residual = match radius {
        None => None,
        Some(radius) => match brachistochrone_endpoint_error(
            [radius, angle],
            [horizontal_distance, vertical_distance],
        ) {
            Ok(residual) => Some(residual),
            // A residual that is not finite is unavailable evidence, not a failed call.
            Err(DesignOptError::Numerical(_)) => None,
            Err(error) => return Err(error),
        },
    };

    // Step 4: the qualification checks, in the order of CycloidCheck.
    let mut failed_checks = Vec::new();
    if termination != CycloidSolveTermination::Converged {
        failed_checks.push(CycloidCheck::Termination);
    }
    if radius.is_none() {
        failed_checks.push(CycloidCheck::Radius);
    }
    if !(angle > 0.0 && angle < std::f64::consts::TAU) {
        failed_checks.push(CycloidCheck::FirstArch);
    }
    let distances = [horizontal_distance, vertical_distance];
    let resolved = endpoint_residual.is_some_and(|residual| {
        residual
            .iter()
            .zip(distances)
            .all(|(error, distance)| error.abs() <= options.endpoint_tolerance * distance)
    });
    if !resolved {
        failed_checks.push(CycloidCheck::EndpointResidual);
    }
    let reference = match (failed_checks.is_empty(), radius) {
        (true, Some(radius)) => Some(CycloidReference {
            radius,
            angle,
            horizontal_distance,
            vertical_distance,
            endpoint_tolerance: options.endpoint_tolerance,
        }),
        _ => None,
    };
    Ok(CycloidSolve {
        reference,
        evidence: CycloidSolveEvidence {
            termination,
            iterations,
            function_evaluations,
            angle,
            angle_residual,
            radius,
            endpoint_residual,
            failed_checks,
            max_function_evaluations: options.max_function_evaluations,
            endpoint_tolerance: options.endpoint_tolerance,
        },
    })
}

/// Solve the fastest frictionless descent cycloid with the default [`CycloidSolveOptions`] and no callback.
///
/// Input: positive finite horizontal and downward distances, in metres. Output: the qualified
/// reference (radius, first-arch terminal angle, endpoint data, and the endpoint tolerance `1e-8`).
/// The behavior, theory, and limits are those of [`solve_cycloid_with`].
///
/// Errors: the errors of [`solve_cycloid_with`]; an unqualified solve returns
/// `Numerical("cycloid reference is unqualified: {reasons}")` with the reasons of the failed checks,
/// joined by `"; "`, in the order of the checks (the texts of DesignOptPy, in lowercase without a
/// final period).
pub fn solve_cycloid(horizontal_distance: f64, vertical_distance: f64) -> Result<CycloidReference> {
    let options = CycloidSolveOptions::default();
    let solve = solve_cycloid_with(horizontal_distance, vertical_distance, &options, None)?;
    match solve.reference {
        Some(reference) => Ok(reference),
        None => Err(unqualified_cycloid_error(&solve.evidence, &options)),
    }
}

/// Return the `Numerical` error of an unqualified cycloid solve: `"cycloid reference is unqualified: "`
/// and the reasons of the failed checks, joined by `"; "`, in the order of the checks.
///
/// Inputs: the evidence of the failed solve and the options that produced it (for the iteration and
/// evaluation limits of the reasons). The reasons are the DesignOptPy texts.
pub(crate) fn unqualified_cycloid_error(
    evidence: &CycloidSolveEvidence,
    options: &CycloidSolveOptions,
) -> DesignOptError {
    let reasons: Vec<String> = evidence
        .failed_checks
        .iter()
        .map(|check| match check {
            CycloidCheck::Termination => match evidence.termination {
                CycloidSolveTermination::IterationLimit => format!(
                    "the angle solve did not converge within max_iterations={}",
                    options.max_iterations
                ),
                CycloidSolveTermination::EvaluationLimit => format!(
                    "the angle solve reached the evaluation allowance of {} residual evaluations",
                    options
                        .max_function_evaluations
                        .unwrap_or(evidence.function_evaluations)
                ),
                CycloidSolveTermination::CallbackStop | CycloidSolveTermination::Converged => {
                    "the callback stopped the angle solve".into()
                }
            },
            CycloidCheck::Radius => "the radius is not positive and finite".into(),
            CycloidCheck::FirstArch => format!(
                "the angle {:?} is not on the first arch, between 0 and 2*pi",
                evidence.angle
            ),
            CycloidCheck::EndpointResidual => "the endpoint residual is unresolved: an endpoint error exceeds endpoint_tolerance times its distance".into(),
        })
        .collect();
    DesignOptError::Numerical(format!(
        "cycloid reference is unqualified: {}",
        reasons.join("; ")
    ))
}

/// Return the scaled cycloid angle residual `f(angle) = xs*v(angle) - ys*h(angle)`.
///
/// Inputs: an angle in `[0, 2*pi]`, in radians, and the distances `xs`, `ys` divided by their
/// maximum. Output: the dimensionless residual; positive below the root. `h = (theta -
/// sin(theta))/theta^2` and `v = (1 - cos(theta))/theta^2 = 2*(sin(theta/2)/theta)^2`, with
/// `v(0) = 1/2`. Below an angle of one, the series of [`angle_minus_sine_series_ratio`] replaces the
/// direct difference in `h`, which would lose digits to cancellation. The forms equal the DesignOptPy
/// residual of `solve_brachistochrone`.
fn scaled_angle_residual(angle: f64, horizontal: f64, vertical: f64) -> f64 {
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
        (
            (angle - angle.sin()) / angle.powi(2),
            2.0 * ((angle / 2.0).sin() / angle).powi(2),
        )
    };
    horizontal * v - vertical * h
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
