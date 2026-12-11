//! Constrained optimization progress view.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    ARROW_HEAD, Captions, Placed, arrow_svg, at_end, check_background, check_records, compose,
    coordinate_limits, draw_bounds_outline, end_result, entry, fitted_canvas, group,
    pair_panel_limits, panel_options, ring_svg, shaped_cell, shown_frame, snapped_cell,
    unavailable_entry, variable_names,
};
use crate::diagnostic::label_check;
use crate::field::{FieldLimits, contours_2d};
use crate::frame::{
    Handle, ItemCount, LegendEntry, Omission, OpenShape, Shape, marker_svg, number, open_shape_svg,
};
use crate::landscape::ObjectiveBackground;
use crate::style::{BAD_COLOR, BLUE, GOOD_COLOR, NEUTRAL_COLOR, hex, item_color};
use crate::{AxesOptions, Axis, AxisScale, Canvas, Decor, FigureOptions, Result, SvgPlot, invalid};
use ndarray::{ArrayView1, ArrayView2};
use std::fmt::Write;

/// Constraint evidence of one path row.
#[derive(Clone, Copy, Debug)]
pub struct ConstraintRecord {
    /// Path row of the design (0 = evaluated start).
    pub path_row: usize,
    /// Largest raw violation, nonnegative: the largest positive inequality residual or absolute
    /// equality residual. NaN or `+inf` (a rejected residual) is omitted and counted as skipped.
    pub violation: f64,
    /// Physically feasible under the tolerances of the solver.
    pub feasible: bool,
}

/// Constraint residuals sampled on the background grid: `values[row, column]` at
/// `(x[column], y[row])`.
#[derive(Clone, Debug)]
pub struct ConstraintSlice<'a> {
    /// Finite, strictly increasing nodes of the first design variable, at least two.
    pub x: &'a [f64],
    /// Finite, strictly increasing nodes of the second design variable, at least two.
    pub y: &'a [f64],
    /// Inequality residuals `c(x) <= 0`, one finite grid of shape `[y.len(), x.len()]` per
    /// constraint.
    pub inequality: &'a [ArrayView2<'a, f64>],
    /// Equality residuals `h(x) = 0`, one finite grid of shape `[y.len(), x.len()]` per constraint.
    pub equality: &'a [ArrayView2<'a, f64>],
}

/// Retained designs, objective values, and constraint records of one constrained run.
#[derive(Clone, Debug)]
pub struct ConstraintProgressData<'a> {
    /// Start design, then the retained designs, one per row. Two columns draw the design panel;
    /// another width draws the history panels only. Coordinates are finite.
    pub path: ArrayView2<'a, f64>,
    /// Iteration identifier of each path row (0 for the start), as recorded by the solver.
    pub iterations: &'a [usize],
    /// Objective of each path row; nonfinite values are omitted and counted as skipped.
    pub objective: &'a [f64],
    /// At least one record, with strictly increasing path rows. A record with `path_row = 0` marks
    /// an evaluated start: the caller evaluated the constraints at the start design.
    pub records: &'a [ConstraintRecord],
    /// Lower bounds, one per path column; `-inf` allowed.
    pub lower: ArrayView1<'a, f64>,
    /// Upper bounds, one per path column; `+inf` allowed.
    pub upper: ArrayView1<'a, f64>,
    /// Shared feasibility tolerance (finite, nonnegative), or `None` when each constraint has its
    /// own tolerance.
    pub tolerance: Option<f64>,
    /// Objective background: bands and level lines of a grid of coordinates (0, 1). Two variables
    /// only.
    pub contour: Option<&'a ObjectiveBackground>,
    /// Constraint residuals on a grid, for the boundaries and the infeasible region. Two variables
    /// only.
    pub constraints: Option<&'a ConstraintSlice<'a>>,
}

impl ConstraintProgressData<'_> {
    /// Return the number of animation frames: one per path row.
    pub fn frame_count(&self) -> usize {
        self.path.nrows()
    }
}

/// Labels, arrow, and legend options of [`constraint_progress_svg`].
#[derive(Clone, Debug)]
pub struct ConstraintProgressOptions {
    /// Method name in the title. Default: `None`, which writes "Constrained optimization".
    pub optimization_method: Option<String>,
    /// Two names for the design panel. Default: `None`, which writes "$x_{1}$" and "$x_{2}$". The
    /// history-only view takes no names.
    pub design_variable_names: Option<Vec<String>>,
    /// Length of the schematic reference arrow as a fraction of the display spans, finite and
    /// nonnegative. Default: `0.01`, which hides the arrow; values below `0.03` hide it.
    pub arrow_scale: f64,
    /// Draw the legends and their titles. Default: `true`.
    pub include_legend: bool,
    /// Limit the design panel to the design limits of [`design_limits`](crate::design_limits)
    /// (`true`) or to the recorded designs (`false`). Default: `true`.
    pub use_design_space_as_axis_limits: bool,
    /// Name of the background quantity in the legend title. Default: `"objective"`.
    pub background_label: String,
}

impl Default for ConstraintProgressOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            optimization_method: None,
            design_variable_names: None,
            arrow_scale: 0.01,
            include_legend: true,
            use_design_space_as_axis_limits: true,
            background_label: "objective".into(),
        }
    }
}

impl ConstraintProgressOptions {
    /// Check the options.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput) when a text is too
    /// long or holds characters that XML forbids, or when `arrow_scale` is not finite and
    /// nonnegative.
    pub fn validate(&self) -> Result<()> {
        for text in self
            .optimization_method
            .iter()
            .chain(self.design_variable_names.iter().flatten())
            .chain([&self.background_label])
        {
            label_check(text)?;
        }
        if !self.arrow_scale.is_finite() || self.arrow_scale < 0.0 {
            return Err(invalid("arrow_scale must be finite and nonnegative"));
        }
        Ok(())
    }
}

/// Schematic reference arrow of the design panel.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReferenceArrow {
    /// Start: the lower display corner plus 10 % of each span.
    pub(crate) start: [f64; 2],
    /// Displacement `arrow_scale * span * d / |d|`, component-wise; zero for `d = 0`.
    pub(crate) displacement: [f64; 2],
    /// Drawn only when `d != 0` and `arrow_scale >= 0.03`.
    pub(crate) visible: bool,
}

/// Return the schematic reference arrow: `lower` and `span` are the lower design limit and the
/// span of each coordinate (no margin), `point` the path row `min(1, rows - 1)`. The direction `d`
/// runs from the lower corner to `point`.
pub(crate) fn reference_arrow(
    lower: [f64; 2],
    span: [f64; 2],
    point: [f64; 2],
    arrow_scale: f64,
) -> ReferenceArrow {
    let start = [lower[0] + 0.1 * span[0], lower[1] + 0.1 * span[1]];
    let reference = [point[0] - lower[0], point[1] - lower[1]];
    let length = reference[0].hypot(reference[1]);
    let direction = if length == 0.0 {
        [0.0, 0.0]
    } else {
        [reference[0] / length, reference[1] / length]
    };
    ReferenceArrow {
        start,
        displacement: [
            arrow_scale * span[0] * direction[0],
            arrow_scale * span[1] * direction[1],
        ],
        visible: direction.iter().any(|&d| d != 0.0) && arrow_scale >= 0.03,
    }
}

/// Axis decision of a violation panel.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ViolationAxis {
    /// Vertical scale: `SymmetricLog` with the linear threshold `t` (the shared tolerance when
    /// positive, else the smallest positive violation) when the largest positive violation exceeds
    /// `100 t`, else `Linear`.
    pub(crate) scale: AxisScale,
    /// Upper limit of the axis, which starts at 0: `30 max(top, tolerance)` on the symmetric
    /// logarithmic axis (1.5 decades of room above the largest value for the scale note),
    /// `1.05 max(top, tolerance)` on the linear axis; without a positive violation, twice the
    /// shared tolerance, or 1 without a positive shared tolerance.
    pub(crate) top: f64,
    /// Ticks at zero and the shared tolerance when no violation is positive and the tolerance is
    /// positive, as in DesignOptPy: these are the two meaningful values, and the axis top stays
    /// free for the power-of-ten factor. `None` gives automatic ticks.
    pub(crate) ticks: Option<[f64; 2]>,
    /// Draw the tolerance line: a positive shared tolerance, and a symmetric logarithmic axis or a
    /// tolerance above 1 % of the largest violation.
    pub(crate) tolerance_line: bool,
}

/// Return the axis decision of a violation panel from the largest raw violation of each record
/// (nonfinite values take no part) and the shared tolerance.
///
/// Errors: "the violation axis limit exceeds the floating-point range" when the upper limit is not
/// finite (a violation above about `6e306` on the symmetric logarithmic axis, or about `1.7e308` on
/// the linear axis).
pub(crate) fn violation_axis(violations: &[f64], tolerance: Option<f64>) -> Result<ViolationAxis> {
    let finite: Vec<f64> = violations
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    let top = finite.iter().copied().fold(0.0, f64::max);
    let positive: Vec<f64> = finite.iter().copied().filter(|&v| v > 0.0).collect();
    let shared = tolerance.filter(|&t| t > 0.0);
    let threshold = shared.or_else(|| positive.iter().copied().reduce(f64::min));
    let largest = positive.iter().copied().fold(0.0, f64::max);
    let scale = match threshold {
        Some(t) if !positive.is_empty() && largest > 100.0 * t => AxisScale::SymmetricLog {
            linear_threshold: t,
        },
        _ => AxisScale::Linear,
    };
    let symmetric = scale != AxisScale::Linear;
    // Without a positive violation, twice the tolerance keeps the tolerance line apart from the
    // zero line.
    let limit = if top > 0.0 {
        (if symmetric { 30.0 } else { 1.05 }) * top.max(tolerance.unwrap_or(0.0))
    } else {
        shared.map_or(1.0, |t| 2.0 * t)
    };
    if !limit.is_finite() {
        return Err(invalid(
            "the violation axis limit exceeds the floating-point range",
        ));
    }
    Ok(ViolationAxis {
        scale,
        top: limit,
        ticks: if top > 0.0 {
            None
        } else {
            shared.map(|t| [0.0, t])
        },
        tolerance_line: shared.is_some_and(|t| symmetric || t > 0.01 * top),
    })
}

/// Return the vertical scale of the objective panel of the design view: logarithmic when the
/// objective of the path rows spans more than two decades ([`AxisScale::log_if_wide`]), else
/// linear.
pub(crate) fn objective_scale(objective: &[f64]) -> AxisScale {
    AxisScale::log_if_wide(objective.iter().copied())
}

/// Vertical axis of the objective panel of the history-only view.
#[derive(Clone, Copy, Debug)]
pub(crate) struct HistoryAxis {
    /// Logarithmic when the record objectives span more than two decades, unless the start
    /// objective is finite and not positive; else linear.
    pub(crate) scale: AxisScale,
    /// On a linear axis, the start lies outside `[low - 3 pad, high + 3 pad]` of the finite record
    /// range and is drawn at the nearer edge.
    pub(crate) off_scale: bool,
    /// Axis range in scaled values: padded by 4 %, or `[low - pad, high + pad]` for an off-scale
    /// start.
    pub(crate) range: Axis,
    /// Vertical value of the start marker: the start, or the nearer edge for an off-scale start.
    pub(crate) shown_start: f64,
}

/// Return the objective axis of the history-only view from the record objectives (the values that
/// its history line draws) and the start objective.
///
/// A logarithmic axis cannot show a finite start at or below zero, so the axis then returns to
/// linear. The off-scale rule applies to a linear axis only: with `low` and `high` the finite record
/// range and `pad = 0.1 (high - low)` (or `0.1 max(1, |high|)` for a constant range), a finite
/// start outside `[low - 3 pad, high + 3 pad]` limits the axis to `[low - pad, high + pad]`. On a
/// logarithmic axis the start is drawn at its value, and the limits include it.
pub(crate) fn history_axis(records: &[f64], start: f64) -> HistoryAxis {
    let finite: Vec<f64> = records.iter().copied().filter(|v| v.is_finite()).collect();
    let scale = match AxisScale::log_if_wide(finite.iter().copied()) {
        AxisScale::Log if start.is_finite() && start <= 0.0 => AxisScale::Linear,
        scale => scale,
    };
    let (low, high) = finite
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    let pad = if high > low {
        0.1 * (high - low)
    } else {
        0.1 * high.abs().max(1.0)
    };
    let off_scale = scale == AxisScale::Linear
        && !finite.is_empty()
        && start.is_finite()
        && !(low - 3.0 * pad <= start && start <= high + 3.0 * pad);
    if off_scale {
        return HistoryAxis {
            scale,
            off_scale,
            range: Axis {
                low: low - pad,
                high: high + pad,
            },
            shown_start: if start > high { high + pad } else { low - pad },
        };
    }
    HistoryAxis {
        scale,
        off_scale,
        range: Axis::from_scaled_values(finite.iter().copied().chain([start]), None, scale)
            .padded(0.04),
        shown_start: start,
    }
}

/// Return the axes options of a panel whose vertical axis has `scale` over the scaled range `y`:
/// the vertical limits become data values, as `AxesOptions` requires.
fn scaled_panel(mut axes: AxesOptions, scale: AxisScale, y: Axis) -> AxesOptions {
    axes.y_scale = scale;
    axes.y_limits = Some((scale.unscaled(y.low), scale.unscaled(y.high)));
    axes
}

/// Draw the scale note of a symmetric logarithmic violation axis at the top right of the data
/// area: "scale: linear up to {t}," and "logarithmic above" on two lines, with a white halo. The
/// axis limit leaves 1.5 decades of room above the largest violation for it. The note has the
/// note size (the legend size of the canvas), and its lines are 2 pixels more than that size
/// apart.
fn symmetric_scale_note(canvas: &mut Canvas, threshold: f64) {
    let size = canvas.text.legend;
    let x = canvas.left + canvas.width - 6.0;
    let y = canvas.top + size + 3.0;
    let line = size + 2.0;
    write!(
        canvas.svg,
        "<text x=\"{x:.2}\" y=\"{y:.2}\" text-anchor=\"end\" font-size=\"{size}\" fill=\"{}\" stroke=\"{}\" stroke-width=\"2.5\" stroke-linejoin=\"round\" paint-order=\"stroke\"><tspan x=\"{x:.2}\">scale: linear up to {},</tspan><tspan x=\"{x:.2}\" dy=\"{line}\">logarithmic above</tspan></text>",
        hex(NEUTRAL_COLOR),
        crate::style::BACKGROUND,
        number(threshold)
    )
    .unwrap();
}

/// Return the polygons, in data units, where the largest inequality residual of the
/// piecewise-linear interpolant is positive.
///
/// Each grid cell splits along its lower-left to upper-right diagonal into two triangles, as
/// `contours_2d` does. The largest residual is linear in each triangle, so the clip of the triangle
/// at level 0 (Sutherland-Hodgman clipping against one linear function) gives the exact positive
/// part. The polygons keep the counterclockwise orientation of the triangles.
pub(crate) fn infeasible_region(
    x: &[f64],
    y: &[f64],
    inequality: &[ArrayView2<'_, f64>],
) -> Vec<Vec<[f64; 2]>> {
    if inequality.is_empty() {
        return Vec::new();
    }
    let largest = |j: usize, i: usize| {
        inequality
            .iter()
            .map(|grid| grid[[j, i]])
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let mut polygons = Vec::new();
    for j in 0..y.len().saturating_sub(1) {
        for i in 0..x.len().saturating_sub(1) {
            let p = [
                ([x[i], y[j]], largest(j, i)),
                ([x[i + 1], y[j]], largest(j, i + 1)),
                ([x[i + 1], y[j + 1]], largest(j + 1, i + 1)),
                ([x[i], y[j + 1]], largest(j + 1, i)),
            ];
            for triangle in [[p[0], p[1], p[2]], [p[0], p[2], p[3]]] {
                let mut polygon = Vec::new();
                for (index, &(a, va)) in triangle.iter().enumerate() {
                    let (b, vb) = triangle[(index + 1) % 3];
                    if va > 0.0 {
                        polygon.push(a);
                    }
                    if (va > 0.0) != (vb > 0.0) {
                        let t = va / (va - vb);
                        polygon.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
                    }
                }
                if polygon.len() >= 3 {
                    polygons.push(polygon);
                }
            }
        }
    }
    polygons
}

/// Return the feasibility flag of each path row: `Some(true)` feasible, `Some(false)` infeasible,
/// `None` unknown (no record).
fn row_flags(data: &ConstraintProgressData<'_>) -> Vec<Option<bool>> {
    let mut flags = vec![None; data.path.nrows()];
    for record in data.records {
        flags[record.path_row] = Some(record.feasible);
    }
    flags
}

/// Return the legend title line of the feasibility test.
fn feasibility_note(tolerance: Option<f64>) -> String {
    match tolerance {
        Some(t) => format!("feasible: largest violation at most {}", number(t)),
        None => "feasible: each constraint within its own tolerance".into(),
    }
}

/// Draw one feasibility marker: a green circle (feasible) or a red filled cross with a darker edge
/// (infeasible).
fn feasibility_marker(svg: &mut String, feasible: bool, x: f64, y: f64, radius: f64) {
    if feasible {
        crate::frame::marker_with_edge(
            svg,
            Shape::Circle,
            x,
            y,
            radius,
            GOOD_COLOR,
            1.0,
            Some([255, 255, 255]),
        );
    } else {
        crate::frame::marker_with_edge(
            svg,
            Shape::FilledCross,
            x,
            y,
            radius,
            BAD_COLOR,
            1.0,
            Some(crate::style::darker_color(BAD_COLOR, 0.6)),
        );
    }
}

/// Return the legend entries of the feasible and the infeasible marker.
fn feasibility_entries(feasible: bool, infeasible: bool) -> Vec<LegendEntry> {
    let mut entries = Vec::new();
    if feasible {
        entries.push(entry(
            "feasible design",
            Handle::Marker {
                color: GOOD_COLOR,
                shape: Shape::Circle,
            },
        ));
    }
    if infeasible {
        entries.push(entry(
            "infeasible design",
            Handle::OutlinedMarker {
                color: BAD_COLOR,
                shape: Shape::FilledCross,
            },
        ));
    }
    entries
}

/// Dash patterns of inequality boundaries 1, 2, 3, 4 (then repeated): solid, dash-dot, dotted,
/// dash-dot-dot, in pixels for a 1.6-pixel line.
const INEQUALITY_DASHES: [Option<&str>; 4] = [
    None,
    Some("6.4 2.4 1.6 2.4"),
    Some("1.6 2.4"),
    Some("4.8 1.9 1.6 1.9 1.6 1.9"),
];

/// Dash patterns of equality boundaries 1, 2, 3 (then repeated): dashed, long dashes, dash pairs.
const EQUALITY_DASHES: [&str; 3] = ["4.8 2.4", "9.6 3.2", "2.4 2.4 2.4 5.6"];

/// Largest number of boundaries of one kind that get one legend entry each.
const MAX_BOUNDARY_ENTRIES: usize = 4;

/// Radius of the open start circle and its stroke width, in pixels.
const START_RING: (f64, f64) = (5.5, 1.5);
/// Radius-equivalent of the open final diamond and its stroke width, in pixels.
const FINAL_DIAMOND: (f64, f64) = (6.5, 1.6);

/// Return the color of a constraint boundary: dark grey for inequalities, purple for equalities.
fn boundary_color(inequality: bool) -> [u8; 3] {
    if inequality {
        NEUTRAL_COLOR
    } else {
        item_color(3)
    }
}

/// Return the dash pattern of boundary `index` (zero-based) of one kind; `None` is solid.
fn boundary_dash(inequality: bool, index: usize) -> Option<&'static str> {
    if inequality {
        INEQUALITY_DASHES[index % INEQUALITY_DASHES.len()]
    } else {
        Some(EQUALITY_DASHES[index % EQUALITY_DASHES.len()])
    }
}

/// Draw the progress of a constrained optimization: design path, objective, and violation.
///
/// A design is physically feasible when every constraint holds within its tolerance, so a small
/// positive raw violation can still be feasible. The drawn boundaries are zero levels of the
/// sampled residuals and ignore the tolerances. An infeasible design can have an objective below
/// the final value only because it violates a constraint.
///
/// `frame: None` draws the static view; `frame: Some(k)` draws animation frame `k`, which needs two
/// variables. `figure.width` sets the width of each panel. With two variables, the figure is ISO
/// landscape (sqrt 2), which sets the panel heights; otherwise `figure.height` sets them.
/// `figure.max_points` bounds the drawn records, and a nonempty `figure.title` replaces the
/// generated title. Each panel names, limits, and scales its own axes. The [crate docs](crate) state the rules that all
/// progress views share.
///
/// # Panels
///
/// With two variables, the title is `optimization_method` or "Constrained optimization" (frames
/// add ", iteration {i}"), over three panels:
/// - Design panel: the contour background; the hatched red "infeasible region", where the largest
///   inequality residual of the slice is positive; inequality boundaries (dark grey; solid,
///   dash-dot, dotted, dash-dot-dot) and equality boundaries (dashed purple), named "{kind}
///   boundary {k}", or one entry "{kind} boundaries ({count})" above four of a kind; the blue
///   "design path" from the open "start" circle; green "feasible design" circles and red
///   "infeasible design" crosses; the open "final design" diamond on the last frame, around the
///   marker that tells the final status; a smaller marker inside the start circle for an evaluated
///   start; and the schematic "reference direction" arrow. The legend title names the background
///   and the feasibility test.
/// - Objective panel: the objective of each path row against its iteration, with the dotted
///   "final value, {v}" line and feasibility markers at the records.
/// - Violation panel: the largest violation of each record against its iteration, with the dotted
///   "feasibility tolerance, {t}" line when the shared tolerance is positive and the axis is
///   symmetric logarithmic or the tolerance exceeds 1 % of the largest violation.
///
/// Frame `k` reveals path rows `0..=k` and their records. It rings the "current design" in the
/// design and objective panels and the newest reached record in the violation panel.
///
/// With another variable count, the title is "{method}, {n} variables: history panels only" over
/// the objective and violation panels, against the record iterations. The start objective is an
/// open circle at row 0 (red edge for an infeasible evaluated start), beside the objectives of
/// the records of rows above 0. On a linear axis, a start outside `[low - 3 pad, high + 3 pad]` of
/// the finite record range (`pad = 0.1 (high - low)`, or `0.1 max(1, |high|)` for a constant
/// range) limits the axis to `[low - pad, high + pad]`. The start is then an open triangle at the
/// nearer edge, "start, {v} (above scale)" or "(below scale)", joined to the first record by a
/// dashed line. Without a drawn tolerance line, the legend title states the feasibility test.
///
/// # Axis scales
///
/// Each scale comes from the whole record, so the static view and every frame have one scale and
/// one size. The objective axis is base-10 logarithmic when [`AxisScale::log_if_wide`] selects it
/// for the drawn objectives; in the history-only view, a finite start at or below zero keeps it
/// linear. With the largest finite violation `top`, the violation axis is
/// `[0, 1.05 max(top, tolerance)]`. When no finite violation is positive, it is `[0, 2 tolerance]`
/// with ticks at zero and the tolerance only, or `[0, 1]` without a positive shared tolerance. With the
/// threshold `t` (the shared tolerance when positive, else the smallest positive violation), it is
/// symmetric logarithmic ([`AxisScale::SymmetricLog`], linear up to `t`) when `top > 100 t`, so
/// small violations stay apart from zero. Its limits are then `[0, 30 max(top, tolerance)]`, which
/// leaves room for a note at the top right that states the threshold. No finite drawn value lands
/// where its axis cannot show it.
///
/// # Counts
///
/// Each panel counts its records once: path rows in the design and objective panels (and the drawn
/// reference arrow), constraint records in the violation panel. Nonfinite objectives and
/// violations are omitted and counted in `skipped`.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput), before any drawing, when:
/// - there is no record, or the iterations, objectives, or bounds do not match the path;
/// - a bound is NaN, or a lower bound exceeds its upper bound;
/// - record rows are not strictly increasing or not below the path length;
/// - a violation is negative, a design coordinate is not finite, or the tolerance is not finite
///   and nonnegative;
/// - a background, a slice, or names are given without two variables, or there are not two names;
/// - the background grid has other coordinates than (0, 1);
/// - slice nodes are not finite and strictly increasing (at least two per axis), or a residual
///   grid has another shape or a nonfinite value;
/// - `options` fail [`ConstraintProgressOptions::validate`];
/// - `frame` is given without two variables, or is not below the path rows;
/// - the drawn records exceed `figure.max_points`;
/// - the violation axis limit leaves the floating-point range (a violation above about `6e306` on
///   the symmetric logarithmic axis);
/// - `figure` fails [`FigureOptions::validate`].
pub fn constraint_progress_svg(
    data: &ConstraintProgressData<'_>,
    frame: Option<usize>,
    options: &ConstraintProgressOptions,
    figure: &FigureOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    // Each panel chooses its own scales, so a caller scale would be an input without effect.
    options.validate()?;
    validate(data, options)?;
    let rows = data.path.nrows();
    check_records(2 * rows + data.records.len() + 1, figure.max_points)?;
    // The scales and limits come from the whole record, so every frame keeps them.
    let violations: Vec<f64> = data.records.iter().map(|r| r.violation).collect();
    let axis = violation_axis(&violations, data.tolerance)?;
    let two = data.path.ncols() == 2;
    if frame.is_some() && !two {
        return Err(invalid(
            "animated constrained progress requires exactly two variables",
        ));
    }
    let k = shown_frame(frame, data.frame_count())?;
    let method = options
        .optimization_method
        .clone()
        .unwrap_or_else(|| "Constrained optimization".into());
    if !two {
        // Two history panels side by side take the nearest figure shape.
        let size = snapped_cell(figure, 0, 1, 2);
        let title = if figure.title.is_empty() {
            format!(
                "{method}, {} variables: history panels only",
                data.path.ncols()
            )
        } else {
            figure.title.clone()
        };
        let objective = history_objective_panel(data, options, figure, size)?;
        let (violation, _) =
            violation_panel(data, options, &axis, figure, size, None, None, true, None)?;
        // The history panels draw the start and the rows of the constraint records.
        let rows: Vec<usize> = std::iter::once(0)
            .chain(
                data.records
                    .iter()
                    .map(|r| r.path_row)
                    .filter(|&row| row > 0),
            )
            .collect();
        let counts = [record_count(data, &rows)];
        return compose(
            std::slice::from_ref(&title),
            Captions {
                counts: &counts,
                bound: &counts,
                ..Captions::default()
            },
            figure.text(),
            size,
            1,
            2,
            vec![
                Placed {
                    plot: objective,
                    row: 0,
                    column: 0,
                },
                Placed {
                    plot: violation,
                    row: 0,
                    column: 1,
                },
            ],
        );
    }
    let animated = frame.is_some();
    let title = if !figure.title.is_empty() {
        figure.title.clone()
    } else if animated {
        format!("{method}, iteration {}", data.iterations[k])
    } else {
        method
    };
    let names = variable_names(
        2,
        options.design_variable_names.as_deref(),
        "design_variable_names",
    )?;
    let iteration_axis =
        Axis::from_values(data.iterations.iter().map(|&i| i as f64), None).padded(0.04);
    // The design panel spans two rows on the left; the objective and violation histories stack on
    // the right. The square design plot below its legend sets the shape: the figure is ISO
    // landscape (sqrt 2), as in DesignOptPy.
    let size = shaped_cell(figure, 0, 2, 2, crate::style::FigureShape::IsoLandscape);
    let design_size = (size.0, size.1 * 2);
    // The design panel sits at the top of its two cells, so its note and legend start on the line
    // of the legend of the objective history; the free height stays below the square plot.
    let design = design_panel(data, options, &names, k, animated, figure, design_size)?;
    // The two history panels share one left margin, the wider of the two, so their axis lines
    // and iteration ticks line up in the column.
    let histories = |margin: Option<f64>| -> Result<_> {
        Ok((
            objective_panel(
                data,
                options,
                k,
                animated,
                figure,
                size,
                iteration_axis,
                margin,
            )?,
            violation_panel(
                data,
                options,
                &axis,
                figure,
                size,
                frame,
                Some(iteration_axis),
                false,
                margin,
            )?,
        ))
    };
    let ((mut objective, objective_left), (mut violation, violation_left)) = histories(None)?;
    if objective_left != violation_left {
        ((objective, _), (violation, _)) = histories(Some(objective_left.max(violation_left)))?;
    }
    // The records only grow with the frame, so the last frame has the most.
    let counts = [record_count(data, &(0..=k).collect::<Vec<_>>())];
    let bound = [record_count(data, &(0..rows).collect::<Vec<_>>())];
    compose(
        std::slice::from_ref(&title),
        Captions {
            counts: &counts,
            bound: &bound,
            ..Captions::default()
        },
        figure.text(),
        size,
        2,
        2,
        vec![
            Placed {
                plot: design,
                row: 0,
                column: 0,
            },
            Placed {
                plot: objective,
                row: 0,
                column: 1,
            },
            Placed {
                plot: violation,
                row: 1,
                column: 1,
            },
        ],
    )
}

/// Return the count of the records of the path `rows` that the figure draws, for its count note.
/// The objective panel omits a record whose objective is not finite; the violation panel omits a
/// constraint record whose violation is not finite.
fn record_count(data: &ConstraintProgressData<'_>, rows: &[usize]) -> ItemCount {
    let mut nonfinite_violation = vec![false; data.path.nrows()];
    for record in data.records {
        nonfinite_violation[record.path_row] |= !record.violation.is_finite();
    }
    let reasons: Vec<Option<Omission>> = rows
        .iter()
        .map(|&row| {
            (!data.objective[row].is_finite() || nonfinite_violation[row])
                .then_some(Omission::Nonfinite)
        })
        .collect();
    ItemCount::of("records", &reasons, true)
}

/// Check the shapes, orders, and domains of the data of the constraint view.
fn validate(data: &ConstraintProgressData<'_>, options: &ConstraintProgressOptions) -> Result<()> {
    let (rows, columns) = data.path.dim();
    if data.records.is_empty() {
        return Err(invalid("constraint progress needs at least one record"));
    }
    if rows == 0 || columns == 0 || data.iterations.len() != rows || data.objective.len() != rows {
        return Err(invalid(
            "constraint progress needs one iteration and one objective per path row",
        ));
    }
    if data.lower.len() != columns
        || data.upper.len() != columns
        || data
            .lower
            .iter()
            .zip(data.upper.iter())
            .any(|(l, u)| l.is_nan() || u.is_nan() || l > u)
    {
        return Err(invalid(
            "lower and upper bounds must match the path columns and satisfy lower <= upper",
        ));
    }
    if data.path.iter().any(|v| !v.is_finite()) {
        return Err(invalid("design coordinates must be finite"));
    }
    if data
        .records
        .windows(2)
        .any(|pair| pair[0].path_row >= pair[1].path_row)
        || data.records.iter().any(|record| record.path_row >= rows)
    {
        return Err(invalid(
            "constraint records need strictly increasing path rows below the path length",
        ));
    }
    if data.records.iter().any(|record| record.violation < 0.0) {
        return Err(invalid("constraint violations must be nonnegative or NaN"));
    }
    if data.tolerance.is_some_and(|t| !t.is_finite() || t < 0.0) {
        return Err(invalid("tolerance must be finite and nonnegative"));
    }
    if columns != 2 {
        if data.contour.is_some() || data.constraints.is_some() {
            return Err(invalid(
                "a contour background and a constraint slice need two variables",
            ));
        }
        if options.design_variable_names.is_some() {
            return Err(invalid(
                "design_variable_names name the design panel, which needs two variables",
            ));
        }
    }
    if let Some(contour) = data.contour {
        check_background(contour)?;
    }
    if let Some(slice) = data.constraints {
        let increasing = |nodes: &[f64]| {
            nodes.len() >= 2
                && nodes.iter().all(|v| v.is_finite())
                && nodes.windows(2).all(|pair| pair[0] < pair[1])
        };
        if !increasing(slice.x) || !increasing(slice.y) {
            return Err(invalid(
                "constraint slice nodes must be finite and strictly increasing, at least two per axis",
            ));
        }
        for grid in slice.inequality.iter().chain(slice.equality) {
            if grid.dim() != (slice.y.len(), slice.x.len()) || grid.iter().any(|v| !v.is_finite()) {
                return Err(invalid(
                    "constraint residual grids must have shape [y, x] and finite values",
                ));
            }
        }
    }
    Ok(())
}

/// Draw the design panel of a two-variable run through frame `k`.
fn design_panel(
    data: &ConstraintProgressData<'_>,
    options: &ConstraintProgressOptions,
    names: &[String],
    k: usize,
    animated: bool,
    figure: &FigureOptions,
    size: (u32, u32),
) -> Result<SvgPlot> {
    let rows = data.path.nrows();
    let columns = [data.path.column(0).to_vec(), data.path.column(1).to_vec()];
    let flags = row_flags(data);
    // The reference arrow uses the design limits without margin.
    let x_design = coordinate_limits(Some(0), data.lower[0], data.upper[0], &columns[0], true)?;
    let y_design = coordinate_limits(Some(1), data.lower[1], data.upper[1], &columns[1], true)?;
    let arrow = reference_arrow(
        [x_design.0, y_design.0],
        [x_design.1 - x_design.0, y_design.1 - y_design.0],
        {
            let row = 1.min(rows - 1);
            [data.path[[row, 0]], data.path[[row, 1]]]
        },
        options.arrow_scale,
    );
    let (x, y, outline, equal) = if options.use_design_space_as_axis_limits {
        let limits = pair_panel_limits(
            [0, 1],
            [data.lower[0], data.lower[1]],
            [data.upper[0], data.upper[1]],
            [&columns[0], &columns[1]],
        )?;
        (
            Axis {
                low: limits.x.0,
                high: limits.x.1,
            },
            Axis {
                low: limits.y.0,
                high: limits.y.1,
            },
            limits.outline,
            limits.equal,
        )
    } else {
        let tip = [
            arrow.start[0] + arrow.displacement[0],
            arrow.start[1] + arrow.displacement[1],
        ];
        let with_arrow = |c: usize| {
            columns[c]
                .iter()
                .copied()
                .chain(
                    arrow
                        .visible
                        .then_some([arrow.start[c], tip[c]])
                        .into_iter()
                        .flatten(),
                )
                .collect::<Vec<f64>>()
        };
        (
            Axis::from_values(with_arrow(0).into_iter(), None).padded(0.04),
            Axis::from_values(with_arrow(1).into_iter(), None).padded(0.04),
            None,
            false,
        )
    };
    let (panel, panel_axes) = panel_options(
        figure,
        size,
        (&names[0], &names[1]),
        (Some((x.low, x.high)), Some((y.low, y.high))),
    );
    // Constraint slice: region polygons and boundary segments, in data units.
    let mut region = Vec::new();
    let mut inequality_segments = Vec::new();
    let mut equality_segments = Vec::new();
    if let Some(slice) = data.constraints {
        region = infeasible_region(slice.x, slice.y, slice.inequality);
        for grid in slice.inequality {
            inequality_segments.push(contours_2d(
                slice.x,
                slice.y,
                *grid,
                &[0.0],
                &FieldLimits::default(),
            )?);
        }
        for grid in slice.equality {
            equality_segments.push(contours_2d(
                slice.x,
                slice.y,
                *grid,
                &[0.0],
                &FieldLimits::default(),
            )?);
        }
    }
    let mut legend = Vec::new();
    let mut note = Vec::new();
    if options.include_legend {
        legend.push(entry(
            "design path",
            Handle::Line {
                color: BLUE,
                width: 1.3,
                dash: None,
                marker: None,
                open: false,
            },
        ));
        legend.push(entry(
            "start",
            Handle::OpenShapeMarker {
                edge: NEUTRAL_COLOR,
                shape: OpenShape::Circle,
                dash: None,
                radius: START_RING.0,
                width: START_RING.1,
            },
        ));
        legend.extend(feasibility_entries(
            flags.contains(&Some(true)),
            flags.contains(&Some(false)),
        ));
        legend.push(entry(
            &if animated {
                at_end("final design")
            } else {
                "final design".into()
            },
            Handle::OpenShapeMarker {
                edge: NEUTRAL_COLOR,
                shape: OpenShape::Diamond,
                dash: None,
                radius: FINAL_DIAMOND.0,
                width: FINAL_DIAMOND.1,
            },
        ));
        if !region.is_empty() {
            // The key uses the hatch pattern of the region, so the pattern cue holds in the key.
            legend.push(entry(
                "infeasible region",
                Handle::Patch {
                    fill: "url(#infeasible)".into(),
                    opacity: 1.0,
                    stroke: None,
                },
            ));
        }
        for (inequality, count) in [
            (true, inequality_segments.len()),
            (false, equality_segments.len()),
        ] {
            if count == 0 {
                continue;
            }
            let kind = if inequality { "inequality" } else { "equality" };
            let line = |index: usize| Handle::Line {
                color: boundary_color(inequality),
                width: 1.6,
                dash: boundary_dash(inequality, index),
                marker: None,
                open: false,
            };
            if count == 1 {
                legend.push(entry(&format!("{kind} boundary"), line(0)));
            } else if count <= MAX_BOUNDARY_ENTRIES {
                for index in 0..count {
                    legend.push(entry(
                        &format!("{kind} boundary {}", index + 1),
                        line(index),
                    ));
                }
            } else {
                legend.push(entry(&format!("{kind} boundaries ({count})"), line(0)));
            }
        }
        if data
            .contour
            .is_some_and(|c| !c.lines().omitted_cells.is_empty())
        {
            legend.push(unavailable_entry());
        }
        if arrow.visible {
            legend.push(entry(
                "reference direction (schematic)",
                Handle::VectorArrow {
                    color: NEUTRAL_COLOR,
                    dash: None,
                },
            ));
        }
        if data.contour.is_some() {
            note.push(format!(
                "background: {} (lighter = lower)",
                crate::escape(&options.background_label)
            ));
        }
        note.push(feasibility_note(data.tolerance));
    }
    let decor = Decor {
        legend,
        equal_aspect: equal,
        note: note.join("\n"),
        items: "records",
        // The figure writes one count note for all panels.
        count_note: crate::frame::CountNote::InFigure,
        // Under equal scaling, seven bins on both design axes, as in DesignOptPy.
        tick_count: equal.then_some(7),
        ..Decor::default()
    };
    // The legend sits directly above the square plot; the caller aligns the panel at the bottom.
    let mut canvas = fitted_canvas(&panel, &panel_axes, x, y, decor)?;
    if let Some(contour) = data.contour {
        contour.draw(&mut canvas, 1.0);
    }
    if !region.is_empty() {
        crate::chart::infeasible_pattern(&mut canvas.svg);
        let mut path = String::new();
        for polygon in &region {
            for (index, point) in polygon.iter().enumerate() {
                let (px, py) = canvas.point(point[0], point[1]);
                write!(
                    path,
                    "{}{px:.2},{py:.2}",
                    if index == 0 { "M" } else { "L" }
                )
                .unwrap();
            }
            path.push('Z');
        }
        let mut shape = String::new();
        write!(shape, "<path d=\"{path}\" fill=\"url(#infeasible)\"/>").unwrap();
        group(&mut canvas.svg, "infeasible-region", &shape);
    }
    for (class, segments, inequality) in [
        ("inequality-boundary", &inequality_segments, true),
        ("equality-boundary", &equality_segments, false),
    ] {
        for (index, contour) in segments.iter().enumerate() {
            let mut path = String::new();
            for segment in &contour.segments {
                let a = canvas.point(segment.points[0][0], segment.points[0][1]);
                let b = canvas.point(segment.points[1][0], segment.points[1][1]);
                write!(path, "M{:.2},{:.2}L{:.2},{:.2}", a.0, a.1, b.0, b.1).unwrap();
            }
            if path.is_empty() {
                continue;
            }
            let mut line = String::new();
            write!(
                line,
                "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"{:.2}\" fill=\"none\"{}/>",
                hex(boundary_color(inequality)),
                canvas.text.line_width(),
                boundary_dash(inequality, index)
                    .map(|d| format!(" stroke-dasharray=\"{d}\""))
                    .unwrap_or_default()
            )
            .unwrap();
            group(&mut canvas.svg, class, &line);
        }
    }
    if let Some(outline) = outline {
        draw_bounds_outline(&mut canvas, outline);
    }
    let points: Vec<(f64, f64)> = (0..rows)
        .map(|row| canvas.point(data.path[[row, 0]], data.path[[row, 1]]))
        .collect();
    let mut path = String::new();
    for (index, (px, py)) in points[..=k].iter().enumerate() {
        write!(
            path,
            "{}{px:.2},{py:.2}",
            if index == 0 { "M" } else { "L" }
        )
        .unwrap();
    }
    let mut line = String::new();
    write!(
        line,
        "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"1.3\" fill=\"none\" stroke-linejoin=\"round\"/>",
        hex(BLUE)
    )
    .unwrap();
    group(&mut canvas.svg, "design-path", &line);
    let mut marks = String::new();
    open_shape_svg(
        &mut marks,
        OpenShape::Circle,
        points[0].0,
        points[0].1,
        START_RING.0,
        NEUTRAL_COLOR,
        START_RING.1,
    );
    group(&mut canvas.svg, "start", &marks);
    // The start ring holds a smaller marker of the start (below), so a full-size marker does not
    // fill the ring and hide the shape that tells feasible from infeasible.
    for (class, wanted) in [("feasible-design", true), ("infeasible-design", false)] {
        let mut marks = String::new();
        for row in 1..=k {
            if flags[row] == Some(wanted) {
                feasibility_marker(&mut marks, wanted, points[row].0, points[row].1, 4.2);
            }
        }
        group(&mut canvas.svg, class, &marks);
    }
    if let Some(feasible) = flags[k].filter(|_| k > 0) {
        let mut marks = String::new();
        feasibility_marker(&mut marks, feasible, points[k].0, points[k].1, 4.2);
        group(&mut canvas.svg, "latest-design", &marks);
    }
    if let Some(feasible) = flags[0] {
        let mut marks = String::new();
        feasibility_marker(&mut marks, feasible, points[0].0, points[0].1, 3.0);
        group(&mut canvas.svg, "start-feasibility", &marks);
    }
    if k + 1 == rows {
        let mut marks = String::new();
        open_shape_svg(
            &mut marks,
            OpenShape::Diamond,
            points[k].0,
            points[k].1,
            FINAL_DIAMOND.0,
            NEUTRAL_COLOR,
            FINAL_DIAMOND.1,
        );
        group(&mut canvas.svg, "final-design", &marks);
    }
    let mut plotted = k + 1;
    if arrow.visible {
        let from = canvas.point(arrow.start[0], arrow.start[1]);
        let to = canvas.point(
            arrow.start[0] + arrow.displacement[0],
            arrow.start[1] + arrow.displacement[1],
        );
        let mut shape = String::new();
        if arrow_svg(&mut shape, from, to, NEUTRAL_COLOR, 1.5, ARROW_HEAD, None) {
            plotted += 1;
        }
        group(&mut canvas.svg, "reference-arrow", &shape);
    }
    if animated {
        let mut ring = String::new();
        ring_svg(&mut ring, points[k].0, points[k].1);
        group(&mut canvas.svg, "current-design", &ring);
    }
    Ok(canvas.finish(plotted, 0))
}

/// Draw an objective history: a blue line with markers through the finite `(x, y)` records, broken
/// at nonfinite values, with markers up to 40 records.
fn history_line(canvas: &mut Canvas, records: &[(f64, f64)]) -> String {
    let markers = records.len() <= super::DENSE_POINTS;
    let mut path = String::new();
    let mut active = false;
    let mut marks = String::new();
    for &(x, y) in records {
        if !y.is_finite() {
            active = false;
            continue;
        }
        let (px, py) = canvas.point(x, y);
        write!(path, "{}{px:.2},{py:.2}", if active { "L" } else { "M" }).unwrap();
        active = true;
        if markers {
            marker_svg(
                &mut marks,
                Shape::Circle,
                px,
                py,
                canvas.text.marker_radius(),
                BLUE,
                1.0,
            );
        }
    }
    let mut svg = String::new();
    write!(
        svg,
        "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"{}\" fill=\"none\" stroke-linejoin=\"round\"/>{marks}",
        hex(BLUE),
        if markers {
            canvas.text.line_width()
        } else {
            canvas.text.dense_line_width()
        }
    )
    .unwrap();
    svg
}

/// Draw the dotted final-value line at `value` across the data area.
fn final_value_line(canvas: &mut Canvas, value: f64) {
    let (_, py) = canvas.point(canvas.x.low, value);
    let mut line = String::new();
    write!(
        line,
        "<path d=\"M{:.2},{py:.2}h{:.2}\" stroke=\"{}\" stroke-width=\"1\" stroke-dasharray=\"1.5 3\" fill=\"none\"/>",
        canvas.left,
        canvas.width,
        hex(NEUTRAL_COLOR)
    )
    .unwrap();
    group(&mut canvas.svg, "final-value-line", &line);
}

/// Return the legend entries of an objective history: the line and the final-value line.
fn history_entries(final_value: Option<f64>, animated: bool) -> Vec<LegendEntry> {
    let mut entries = vec![entry(
        "objective",
        Handle::Line {
            color: BLUE,
            width: 1.5,
            dash: None,
            marker: Some(Shape::Circle),
            open: false,
        },
    )];
    if let Some(value) = final_value {
        let text = format!("final value, {}", number(value));
        entries.push(LegendEntry {
            text: if animated { end_result(&text) } else { text },
            handle: Handle::Line {
                color: NEUTRAL_COLOR,
                width: 1.0,
                dash: Some("1.5 3"),
                marker: None,
                open: false,
            },
        });
    }
    entries
}

/// Draw the objective panel of a two-variable run through frame `k`; `left_margin` fixes the left
/// margin (`None`: measured). Output: the panel and its left margin in pixels.
#[allow(
    clippy::too_many_arguments,
    reason = "Data, options, frame, frame kind, figure options, size, the shared iteration axis, and margin are distinct panel inputs."
)]
fn objective_panel(
    data: &ConstraintProgressData<'_>,
    options: &ConstraintProgressOptions,
    k: usize,
    animated: bool,
    figure: &FigureOptions,
    size: (u32, u32),
    iteration_axis: Axis,
    left_margin: Option<f64>,
) -> Result<(SvgPlot, f64)> {
    let rows = data.path.nrows();
    let final_value = Some(data.objective[rows - 1]).filter(|v| v.is_finite());
    // A wide positive history gets a logarithmic axis, chosen from the whole record.
    let scale = objective_scale(data.objective);
    let y = Axis::from_scaled_values(data.objective.iter().copied(), None, scale).padded(0.04);
    let (panel, panel_axes) = panel_options(
        figure,
        size,
        ("iteration", "objective"),
        (Some((iteration_axis.low, iteration_axis.high)), None),
    );
    let panel_axes = scaled_panel(panel_axes, scale, y);
    let flags = row_flags(data);
    let finite_record = |wanted: bool| {
        data.records
            .iter()
            .any(|record| record.feasible == wanted && data.objective[record.path_row].is_finite())
    };
    let mut legend = Vec::new();
    if options.include_legend {
        legend = history_entries(final_value, animated);
        legend.extend(feasibility_entries(
            finite_record(true),
            finite_record(false),
        ));
        if animated {
            legend.push(entry("current design", Handle::Ring));
        }
    }
    let decor = Decor {
        legend,
        integer_x: true,
        items: "records",
        // The figure writes one count note for all panels.
        count_note: crate::frame::CountNote::InFigure,
        axis_scales: true,
        left_margin,
        ..Decor::default()
    };
    let mut canvas = Canvas::new(&panel, &panel_axes, iteration_axis, y, &decor)?;
    let left = canvas.left;
    if let Some(value) = final_value {
        final_value_line(&mut canvas, value);
    }
    let records: Vec<(f64, f64)> = (0..=k)
        .map(|row| (data.iterations[row] as f64, data.objective[row]))
        .collect();
    let line = history_line(&mut canvas, &records);
    group(&mut canvas.svg, "objective-history", &line);
    for (class, wanted) in [("feasible-design", true), ("infeasible-design", false)] {
        let mut marks = String::new();
        for (flag, &(x, y)) in flags.iter().zip(&records) {
            if *flag == Some(wanted) && y.is_finite() {
                let (px, py) = canvas.point(x, y);
                feasibility_marker(&mut marks, wanted, px, py, 4.2);
            }
        }
        group(&mut canvas.svg, class, &marks);
    }
    if animated && data.objective[k].is_finite() {
        let (px, py) = canvas.point(data.iterations[k] as f64, data.objective[k]);
        let mut ring = String::new();
        ring_svg(&mut ring, px, py);
        group(&mut canvas.svg, "current-design", &ring);
    }
    let plotted = records.iter().filter(|(_, y)| y.is_finite()).count();
    Ok((canvas.finish(plotted, records.len() - plotted), left))
}

/// Draw the violation panel on the axis decision `axis` of the whole record. `frame` reveals the
/// records of rows `0..=frame` and rings the newest one (`None`: the static view with every record
/// and no ring); `iteration_axis` shares the horizontal axis of the objective panel;
/// `history_only` selects the legend texts of the history-only view; `left_margin` fixes the left
/// margin (`None`: measured). Output: the panel and its left margin in pixels.
#[allow(
    clippy::too_many_arguments,
    reason = "Data, options, axis decision, figure options, size, frame, shared axis, view kind, and margin are distinct panel inputs."
)]
fn violation_panel(
    data: &ConstraintProgressData<'_>,
    options: &ConstraintProgressOptions,
    axis: &ViolationAxis,
    figure: &FigureOptions,
    size: (u32, u32),
    frame: Option<usize>,
    iteration_axis: Option<Axis>,
    history_only: bool,
    left_margin: Option<f64>,
) -> Result<(SvgPlot, f64)> {
    let x = iteration_axis.unwrap_or_else(|| {
        Axis::from_values(
            data.records
                .iter()
                .map(|r| data.iterations[r.path_row] as f64)
                .chain([data.iterations[0] as f64]),
            None,
        )
        .padded(0.04)
    });
    // The axis starts just below 0, so the markers at zero stay whole; a symmetric logarithmic
    // axis maps 0 to the scaled value 0.
    let high = axis
        .scale
        .scaled(axis.top)
        .expect("a finite limit has a position on a linear or symmetric logarithmic axis");
    let y = Axis {
        low: -0.04 * high,
        high,
    };
    let (panel, panel_axes) = panel_options(
        figure,
        size,
        ("iteration", "largest constraint violation"),
        (Some((x.low, x.high)), None),
    );
    let panel_axes = scaled_panel(panel_axes, axis.scale, y);
    let tolerance_text = match data.tolerance {
        Some(t) => format!("feasibility tolerance, {}", number(t)),
        None => "feasibility tolerance".to_string(),
    };
    let mut legend = Vec::new();
    let mut note = Vec::new();
    if options.include_legend {
        legend.push(entry(
            "largest violation",
            Handle::Line {
                color: NEUTRAL_COLOR,
                width: 1.1,
                dash: None,
                marker: None,
                open: false,
            },
        ));
        // The entries name the marker kinds of the whole record, so every frame keeps them.
        let any = |wanted: bool| {
            data.records
                .iter()
                .any(|r| r.feasible == wanted && r.violation.is_finite())
        };
        legend.extend(feasibility_entries(any(true), any(false)));
        if axis.tolerance_line {
            legend.push(LegendEntry {
                text: tolerance_text,
                handle: Handle::Line {
                    color: NEUTRAL_COLOR,
                    width: 1.0,
                    dash: Some("1.5 3"),
                    marker: None,
                    open: false,
                },
            });
        }
        if history_only && !axis.tolerance_line {
            note.push(feasibility_note(data.tolerance));
        }
    }
    let decor = Decor {
        legend,
        integer_x: true,
        note: note.join("\n"),
        items: "records",
        // The figure writes one count note for all panels.
        count_note: crate::frame::CountNote::InFigure,
        axis_scales: true,
        y_ticks: axis.ticks.map(Vec::from),
        // Every decade of a symmetric logarithmic axis up to 15 ticks, as Matplotlib's
        // `SymmetricalLogLocator` places them in DesignOptPy: two neighboring ticks then bracket
        // each violation.
        y_tick_count: matches!(axis.scale, AxisScale::SymmetricLog { .. }).then_some(15),
        left_margin,
        ..Decor::default()
    };
    let mut canvas = Canvas::new(&panel, &panel_axes, x, y, &decor)?;
    let left = canvas.left;
    if let AxisScale::SymmetricLog { linear_threshold } = axis.scale {
        symmetric_scale_note(&mut canvas, linear_threshold);
    }
    if axis.tolerance_line
        && let Some(t) = data.tolerance
    {
        let (_, py) = canvas.point(x.low, t);
        let mut line = String::new();
        write!(
            line,
            "<path d=\"M{:.2},{py:.2}h{:.2}\" stroke=\"{}\" stroke-width=\"1\" stroke-dasharray=\"1.5 3\" fill=\"none\"/>",
            canvas.left,
            canvas.width,
            hex(NEUTRAL_COLOR)
        )
        .unwrap();
        group(&mut canvas.svg, "tolerance-line", &line);
    }
    let reached: Vec<&ConstraintRecord> = data
        .records
        .iter()
        .filter(|r| frame.is_none_or(|k| r.path_row <= k))
        .collect();
    let mut path = String::new();
    let mut active = false;
    for record in &reached {
        if !record.violation.is_finite() {
            active = false;
            continue;
        }
        let (px, py) = canvas.point(data.iterations[record.path_row] as f64, record.violation);
        write!(path, "{}{px:.2},{py:.2}", if active { "L" } else { "M" }).unwrap();
        active = true;
    }
    let mut line = String::new();
    write!(
        line,
        "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"1.1\" fill=\"none\"/>",
        hex(NEUTRAL_COLOR)
    )
    .unwrap();
    group(&mut canvas.svg, "violation-history", &line);
    for (class, wanted) in [("feasible-design", true), ("infeasible-design", false)] {
        let mut marks = String::new();
        for record in reached
            .iter()
            .filter(|r| r.feasible == wanted && r.violation.is_finite())
        {
            let (px, py) = canvas.point(data.iterations[record.path_row] as f64, record.violation);
            feasibility_marker(&mut marks, wanted, px, py, 4.2);
        }
        group(&mut canvas.svg, class, &marks);
    }
    if frame.is_some()
        && let Some(newest) = reached.last().filter(|r| r.violation.is_finite())
    {
        let (px, py) = canvas.point(data.iterations[newest.path_row] as f64, newest.violation);
        let mut ring = String::new();
        ring_svg(&mut ring, px, py);
        group(&mut canvas.svg, "current-design", &ring);
    }
    let plotted = reached.iter().filter(|r| r.violation.is_finite()).count();
    Ok((canvas.finish(plotted, reached.len() - plotted), left))
}

/// Draw the objective panel of the history-only view: the record objectives, the start, and the
/// off-scale rule.
fn history_objective_panel(
    data: &ConstraintProgressData<'_>,
    options: &ConstraintProgressOptions,
    figure: &FigureOptions,
    size: (u32, u32),
) -> Result<SvgPlot> {
    let records: Vec<&ConstraintRecord> = data.records.iter().filter(|r| r.path_row > 0).collect();
    let points: Vec<(f64, f64)> = records
        .iter()
        .map(|r| {
            (
                data.iterations[r.path_row] as f64,
                data.objective[r.path_row],
            )
        })
        .collect();
    let start = (data.iterations[0] as f64, data.objective[0]);
    let start_record = data.records.iter().find(|r| r.path_row == 0);
    let values: Vec<f64> = points.iter().map(|p| p.1).collect();
    let finite = values.iter().filter(|v| v.is_finite()).count();
    let HistoryAxis {
        scale,
        off_scale,
        range: y,
        shown_start,
    } = history_axis(&values, start.1);
    let x = Axis::from_values(points.iter().map(|p| p.0).chain([start.0]), None).padded(0.04);
    let (panel, panel_axes) = panel_options(
        figure,
        size,
        ("iteration", "objective"),
        (Some((x.low, x.high)), None),
    );
    let panel_axes = scaled_panel(panel_axes, scale, y);
    let final_value = points.last().map(|p| p.1).filter(|v| v.is_finite());
    let start_edge = if start_record.is_some_and(|r| !r.feasible) {
        BAD_COLOR
    } else {
        NEUTRAL_COLOR
    };
    let start_shape = if !off_scale {
        OpenShape::Circle
    } else if shown_start > start.1 {
        OpenShape::Down
    } else {
        OpenShape::Up
    };
    let mut legend = Vec::new();
    if options.include_legend {
        legend = history_entries(final_value, false);
        let any = |wanted: bool| {
            records
                .iter()
                .any(|r| r.feasible == wanted && data.objective[r.path_row].is_finite())
        };
        legend.extend(feasibility_entries(any(true), any(false)));
        legend.push(LegendEntry {
            text: if off_scale {
                format!(
                    "start, {} ({} scale)",
                    number(start.1),
                    if shown_start > start.1 {
                        "below"
                    } else {
                        "above"
                    }
                )
            } else {
                "start".into()
            },
            handle: Handle::OpenShapeMarker {
                edge: start_edge,
                shape: start_shape,
                dash: None,
                radius: START_RING.0,
                width: START_RING.1,
            },
        });
    }
    let decor = Decor {
        legend,
        integer_x: true,
        items: "records",
        // The figure writes one count note for all panels.
        count_note: crate::frame::CountNote::InFigure,
        axis_scales: true,
        ..Decor::default()
    };
    let mut canvas = Canvas::new(&panel, &panel_axes, x, y, &decor)?;
    if let Some(value) = final_value {
        final_value_line(&mut canvas, value);
    }
    let line = history_line(&mut canvas, &points);
    group(&mut canvas.svg, "objective-history", &line);
    for (class, wanted) in [("feasible-design", true), ("infeasible-design", false)] {
        let mut marks = String::new();
        for (record, point) in records.iter().zip(&points) {
            if record.feasible == wanted && point.1.is_finite() {
                let (px, py) = canvas.point(point.0, point.1);
                feasibility_marker(&mut marks, wanted, px, py, 4.2);
            }
        }
        group(&mut canvas.svg, class, &marks);
    }
    let mut plotted = finite;
    let mut skipped = points.len() - finite;
    if start.1.is_finite() {
        plotted += 1;
        let (sx, sy) = canvas.point(start.0, shown_start);
        if off_scale && let Some(first) = points.first().filter(|p| p.1.is_finite()) {
            let (fx, fy) = canvas.point(first.0, first.1);
            write!(
                canvas.svg,
                "<path d=\"M{sx:.2},{sy:.2}L{fx:.2},{fy:.2}\" stroke=\"{}\" stroke-width=\"1\" stroke-dasharray=\"2 2\" fill=\"none\"/>",
                hex(NEUTRAL_COLOR)
            )
            .unwrap();
        }
        // The start marker lies outside the clipped data group, so a mark at the edge stays whole.
        canvas.svg.push_str("</g>");
        let mut marks = String::new();
        open_shape_svg(
            &mut marks,
            start_shape,
            sx,
            sy,
            START_RING.0,
            start_edge,
            START_RING.1,
        );
        group(&mut canvas.svg, "start", &marks);
        canvas.svg.push_str("<g>");
    } else {
        skipped += 1;
    }
    Ok(canvas.finish(plotted, skipped))
}

#[cfg(test)]
#[path = "../../tests/private/infeasible_region.rs"]
mod infeasible_region_tests;

#[cfg(test)]
#[path = "../../tests/private/constraint_reference_arrow.rs"]
mod constraint_reference_arrow_tests;
