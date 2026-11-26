//! Two-ellipse requirement-space model: one ellipse measure for performance and one for physical feasibility.
//!
//! Behavior: [`two_ellipses_requirement_space`] maps design rows `[x_1, x_2]` to two measure columns.
//! The first column is the normalized measure of the performance ellipse, and the second column is the
//! normalized measure of the physical feasibility ellipse. A measure of at most one means that the design
//! lies inside or on that ellipse. So a design is good when its first measure is at most one, physically
//! feasible when its second measure is at most one, and valid when both hold. [`TwoEllipses::default`]
//! gives the ellipses `[11, 5, 7, 2, 1.8]` and `[5, 6, 7, 2, 0.2]` of the DesignOptPy model.
//! [`EllipseDefinition::outline`] gives the boundary points of an ellipse for a figure, and
//! [`parse_component_groups`] reads the component groups of the component lesson, such as `0,1` or `0+1`.
//! The lessons `two_ellipses_box_requirement_space` and `two_ellipses_component_requirement_space` use them.
//!
//! Theory: an ellipse has a center `v`, two semi-axes `a` and `b`, and a counterclockwise rotation `theta`.
//! A semi-axis is the distance from the center to the boundary along one principal direction.
//! The model subtracts the center from each design (the offset `x - v`), rotates the offset by `-theta` into the
//! principal-axis frame (the coordinates `u_1`, `u_2`), and divides each coordinate by its semi-axis.
//! The sum `m(x) = (u_1/a)^2 + (u_2/b)^2` is the normalized squared radius. This affine map takes the
//! boundary to the unit circle, so `m(x) = 1` exactly on the boundary.
//! Two separate measures let a requirement-space rule combine performance and physical feasibility in
//! different ways (for example, accept good designs but count only physically feasible ones as useful).
//! The requirement of each column has no lower limit (`-inf`) and the upper limit one.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, MappingResponse, Result, ellipse_2d};
use ndarray::{Array2, ArrayView2, Axis, array};

/// Input error text of an ellipse with a nonpositive or nonfinite semi-axis, or a nonfinite center or rotation.
const ELLIPSE_DOMAIN: &str =
    "ellipse semi-axes must be positive and finite, and the center and rotation finite";

/// One rotated ellipse in the plane of the two design variables.
///
/// The five values of a DesignOptPy ellipse row `[center_x, center_y, semi_axis_1, semi_axis_2, rotation]`
/// become named fields. [`EllipseDefinition::from_row`] reads that row form and checks it.
/// A literal of this struct is not checked; [`EllipseDefinition::validate`] and
/// [`two_ellipses_requirement_space`] check it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EllipseDefinition {
    /// Center coordinates `[x_1, x_2]`. Finite.
    pub center: [f64; 2],
    /// Semi-axis lengths along the first and the second principal direction, in design units. Positive and finite.
    /// Before rotation, the first principal direction is the `x_1` axis.
    pub semi_axes: [f64; 2],
    /// Counterclockwise rotation of the principal directions, in radians. Finite.
    pub rotation: f64,
}

impl EllipseDefinition {
    /// Read an ellipse from the row `[center_x, center_y, semi_axis_1, semi_axis_2, rotation]`.
    ///
    /// Input: five values; the center and rotation finite, the two semi-axes positive and finite.
    /// The rotation is counterclockwise, in radians.
    /// Output: the checked ellipse with the same values.
    /// Errors: `InvalidInput` (`"ellipse semi-axes must be positive and finite, and the center and rotation
    /// finite"`) when a value is outside its domain.
    pub fn from_row(row: [f64; 5]) -> Result<Self> {
        let definition = Self {
            center: [row[0], row[1]],
            semi_axes: [row[2], row[3]],
            rotation: row[4],
        };
        definition.validate()?;
        Ok(definition)
    }

    /// Check that the center and the rotation are finite and that both semi-axes are positive and finite.
    ///
    /// Input: the fields of `self`. Output: `Ok(())` when every field is inside its domain.
    /// Errors: `InvalidInput` (`"ellipse semi-axes must be positive and finite, and the center and rotation
    /// finite"`). A zero semi-axis is rejected, because it gives a degenerate ellipse without an interior.
    pub fn validate(&self) -> Result<()> {
        let finite_position = self
            .center
            .iter()
            .chain(std::iter::once(&self.rotation))
            .all(|value| value.is_finite());
        let positive_axes = self
            .semi_axes
            .iter()
            .all(|value| value.is_finite() && *value > 0.0);
        if finite_position && positive_axes {
            Ok(())
        } else {
            Err(DesignOptError::InvalidInput(ELLIPSE_DOMAIN.into()))
        }
    }

    /// Return `points` points of the boundary of the ellipse, a closed curve for a figure.
    ///
    /// Behavior: point `k` lies at the parameter `t_k = 2*pi*k/(points - 1)`, `k = 0..points-1`:
    /// `x = center + R(rotation) * [a*cos(t_k), b*sin(t_k)]`, with `R` the counterclockwise rotation and
    /// `a`, `b` the semi-axes. The last point repeats the first point exactly, so `points = 361` gives
    /// one point per degree of the parameter.
    ///
    /// Input: `points`, at least four (three distinct points and the closing point). Output: the
    /// `[x_1, x_2]` points in design units. Errors: `InvalidInput` (`"ellipse outline needs at least
    /// four points"`), and the error of [`EllipseDefinition::validate`].
    ///
    /// Theory: the parametric form maps the unit circle to the ellipse with the same affine map that
    /// [`two_ellipses_requirement_space`] inverts, so every point has the measure one up to rounding.
    /// The parameter is not the polar angle, so the points are denser near the ends of the major axis.
    pub fn outline(&self, points: usize) -> Result<Vec<[f64; 2]>> {
        self.validate()?;
        if points < 4 {
            return Err(DesignOptError::InvalidInput(
                "ellipse outline needs at least four points".into(),
            ));
        }
        let (sine, cosine) = self.rotation.sin_cos();
        let mut outline: Vec<[f64; 2]> = (0..points - 1)
            .map(|k| {
                let parameter = std::f64::consts::TAU * k as f64 / (points - 1) as f64;
                let u = self.semi_axes[0] * parameter.cos();
                let v = self.semi_axes[1] * parameter.sin();
                [
                    self.center[0] + cosine * u - sine * v,
                    self.center[1] + sine * u + cosine * v,
                ]
            })
            .collect();
        outline.push(outline[0]);
        Ok(outline)
    }
}

/// The two ellipses of the requirement-space model: performance first, then physical feasibility.
///
/// A design inside or on `performance_ellipse` is good. A design inside or on `physical_feasibility_ellipse`
/// is physically feasible. The DesignOptPy model takes the same two ellipses as the rows of its
/// `system_parameters` matrix, in this order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoEllipses {
    /// Ellipse of the performance requirement. It gives the first measure column.
    pub performance_ellipse: EllipseDefinition,
    /// Ellipse of the physical feasibility requirement. It gives the second measure column.
    pub physical_feasibility_ellipse: EllipseDefinition,
}

impl Default for TwoEllipses {
    /// The DesignOptPy defaults: performance `[11, 5, 7, 2, 1.8]` and physical feasibility `[5, 6, 7, 2, 0.2]`,
    /// each `[center_x, center_y, semi_axis_1, semi_axis_2, rotation]`.
    ///
    /// The design `[10, 6]` lies inside both ellipses (measures about 0.169 and 0.737), so it is valid.
    /// The center of each ellipse lies outside the other one.
    fn default() -> Self {
        Self {
            performance_ellipse: EllipseDefinition {
                center: [11.0, 5.0],
                semi_axes: [7.0, 2.0],
                rotation: 1.8,
            },
            physical_feasibility_ellipse: EllipseDefinition {
                center: [5.0, 6.0],
                semi_axes: [7.0, 2.0],
                rotation: 0.2,
            },
        }
    }
}

/// Map design rows to the normalized measures of the performance and the physical feasibility ellipse.
///
/// Inputs:
///
/// - `designs`: one design `[x_1, x_2]` per row; finite values and exactly two columns. Zero rows are valid.
/// - `ellipses`: the two ellipses. Both are checked as [`EllipseDefinition::validate`] does.
///
/// Output: a [`MappingResponse`] with one row per design. Its performance measure has one column, the
/// measure of `performance_ellipse`; its physical feasibility measure has one column, the measure of
/// `physical_feasibility_ellipse`. Each measure is nonnegative: zero at the center, at most one inside or on the
/// ellipse, and above one outside. Zero rows give two `(0, 1)` matrices. With the upper limit one for both
/// groups (`DeficitConversionPolicy { upper_limit: Some(array![1.0]), .. }`), the response plugs into
/// `designopt_core::MappedDesignEvaluator`: a nonpositive deficit then marks a good or a physically feasible design.
///
/// Theory: see the module documentation. The measure is `(u_1/a)^2 + (u_2/b)^2`, with `u` the offset `x - v`
/// rotated by `-theta`.
///
/// Errors:
///
/// - `InvalidInput` (`"designs must be a finite matrix with two columns"`) for another column count or a nonfinite
///   design value.
/// - `InvalidInput` (`"ellipse semi-axes must be positive and finite, and the center and rotation finite"`) for an
///   ellipse outside its domain. The check runs before any measure is computed.
/// - `Numerical` when a measure is not finite (propagated from `designopt_core::Ellipsoid::normalized_radius_squared`).
///
/// Numeric domain: a measure is finite when the offset length `|x - v|` and the ratio `|x - v| / min(a, b)` both
/// stay below `1e154`; the square of a larger ratio can overflow. The measure differs from the DesignOptPy sum of
/// squares only by rounding (a few units in the last place), because the core geometry accumulates the scaled
/// coordinates with `hypot`.
pub fn two_ellipses_requirement_space(
    designs: ArrayView2<'_, f64>,
    ellipses: &TwoEllipses,
) -> Result<MappingResponse> {
    ellipses.performance_ellipse.validate()?;
    ellipses.physical_feasibility_ellipse.validate()?;
    if designs.ncols() != 2 || designs.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "designs must be a finite matrix with two columns".into(),
        ));
    }
    let performance = ellipse_measure(designs, &ellipses.performance_ellipse)?;
    let physical_feasibility = ellipse_measure(designs, &ellipses.physical_feasibility_ellipse)?;
    MappingResponse::new(performance, physical_feasibility)
}

/// Read component groups of design variables from the command-line spelling of the component lessons.
///
/// Behavior: commas separate the groups, and `+` joins the zero-based variables of one group, in the
/// coordinate order of that component. `"0,1"` gives one component per variable, `[[0], [1]]`;
/// `"0+1"` gives one component of both variables, `[[0, 1]]`; `"1+0"` gives the same component with the
/// coordinate order `(x_2, x_1)`, `[[1, 0]]`. Spaces around a number are allowed. DesignOptPy takes the
/// same groups as `component_indices`, for example `((0,), (1,))` or `((0, 1),)`.
///
/// Inputs: `text`, the group specification; `dimension`, the number of design variables, at least one.
///
/// Output: the groups in the given order. They are disjoint and together hold every variable
/// `0..dimension` once.
///
/// Errors (`InvalidInput`): an empty text or group, a variable that is not a nonnegative integer, a
/// variable of `dimension` or more, a repeated variable, or a missing variable. The message names the
/// rule and gives an example.
pub fn parse_component_groups(text: &str, dimension: usize) -> Result<Vec<Vec<usize>>> {
    let invalid = || {
        DesignOptError::InvalidInput(format!(
            "component groups {text:?} must be disjoint groups of the variables 0 to {} that together hold each \
             variable once; separate groups by ',' and join the variables of one group by '+', for example 0,1 or 0+1",
            dimension.saturating_sub(1)
        ))
    };
    if dimension == 0 || text.trim().is_empty() {
        return Err(invalid());
    }
    let mut seen = vec![false; dimension];
    let mut groups = Vec::new();
    for group_text in text.split(',') {
        let mut group = Vec::new();
        for item in group_text.split('+') {
            let variable: usize = item.trim().parse().map_err(|_| invalid())?;
            if variable >= dimension || seen[variable] {
                return Err(invalid());
            }
            seen[variable] = true;
            group.push(variable);
        }
        groups.push(group);
    }
    if seen.iter().all(|&found| found) {
        Ok(groups)
    } else {
        Err(invalid())
    }
}

/// Return the normalized measure of one checked ellipse for checked design rows, as one `(n, 1)` column.
///
/// Inputs: finite two-column `designs` and an ellipse that passed [`EllipseDefinition::validate`].
/// Output: one nonnegative measure per row. Errors: `Numerical` for a nonfinite measure.
fn ellipse_measure(
    designs: ArrayView2<'_, f64>,
    ellipse: &EllipseDefinition,
) -> Result<Array2<f64>> {
    let geometry = ellipse_2d(
        array![ellipse.center[0], ellipse.center[1]],
        array![ellipse.semi_axes[0], ellipse.semi_axes[1]],
        ellipse.rotation,
    )?;
    Ok(geometry
        .normalized_radius_squared(designs)?
        .insert_axis(Axis(1)))
}
