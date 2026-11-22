//! Constrained optimization progress view: design path with constraint boundaries, objective
//! history, and largest constraint violation.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    ARROW_HEAD, Placed, arrow_svg, at_end, check_contour, check_records, compose,
    coordinate_limits, draw_bounds_outline, draw_contour_background, end_result, entry, group,
    pair_panel_limits, panel_options, ring_svg, shown_frame, unavailable_entry, variable_names,
};
use crate::diagnostic::label_check;
use crate::field::{ContourData, FieldLimits, contours_2d};
use crate::frame::{Handle, LegendEntry, OpenShape, Shape, marker_svg, number, open_shape_svg};
use crate::style::{BAD_COLOR, BLUE, GOOD_COLOR, NEUTRAL_COLOR, hex, item_color};
use crate::{Axis, AxisScale, Canvas, Decor, PlotOptions, Result, SvgPlot, invalid};
use ndarray::{ArrayView1, ArrayView2};
use std::fmt::Write;

/// Constraint evidence of one path row.
#[derive(Clone, Copy, Debug)]
pub struct ConstraintRecord {
    /// Path row of the design (0 = evaluated start).
    pub path_row: usize,
    /// Largest raw violation, nonnegative (positive inequality residual or absolute equality
    /// residual). NaN or `+inf` (a rejected residual) is omitted and counted.
    pub violation: f64,
    /// Feasible under the source tolerances.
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
    /// Start then retained designs; two columns for the design panel, any width for the
    /// history-only view. Coordinates are finite.
    pub path: ArrayView2<'a, f64>,
    /// Iteration identifier of each path row (0 for the start), as recorded by the solver.
    pub iterations: &'a [usize],
    /// Objective of each path row; nonfinite values are omitted and counted.
    pub objective: &'a [f64],
    /// Records in path-row order, path rows strictly increasing; at least one.
    pub records: &'a [ConstraintRecord],
    /// Lower bounds, one per path column; `-inf` allowed.
    pub lower: ArrayView1<'a, f64>,
    /// Upper bounds, one per path column; `+inf` allowed.
    pub upper: ArrayView1<'a, f64>,
    /// Shared feasibility tolerance (finite, nonnegative), or `None` when constraints have their
    /// own.
    pub tolerance: Option<f64>,
    /// Background contours of the objective (two-variable runs only).
    pub contour: Option<&'a ContourData>,
    /// Constraint residuals on a grid, for the boundaries and the infeasible region (two-variable
    /// runs only).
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
    /// Method name of the title; `None` writes "Constrained optimization". It runs no solver.
    pub optimization_method: Option<String>,
    /// Two names for the design panel, or `None` for "x1", "x2". The history-only view takes none.
    pub design_variable_names: Option<Vec<String>>,
    /// Length of the schematic reference arrow as a fraction of the display spans, finite and
    /// nonnegative. Default 0.01; the arrow is drawn only from 0.03 on.
    pub arrow_scale: f64,
    /// Draw the legends and their titles. Default true.
    pub include_legend: bool,
    /// Use the design limits (true, default) or automatic limits for the design panel.
    pub use_design_space_as_axis_limits: bool,
    /// Name of the background quantity in the legend title. Default "objective".
    pub background_label: String,
}

impl Default for ConstraintProgressOptions {
    /// Return the DesignOptPy defaults: generic title, default names, arrow scale 0.01, legends,
    /// design-space axes, and the background label "objective".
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
    /// Validate the texts (bounded valid XML text) and a finite, nonnegative `arrow_scale`.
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

/// Return the schematic reference arrow (DesignOptPy rule): `lower` and `span` are the lower design
/// limit and the span of each coordinate (no margin), `point` the path row `min(1, rows - 1)`.
/// The direction `d` runs from the lower corner to `point`.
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
    /// Vertical scale: `SymmetricLog` whose linear threshold is the threshold `t` of the rule (the
    /// shared tolerance when positive, else the smallest positive violation) when some violation
    /// is positive and the largest positive violation exceeds `100 t`, else `Linear` (DesignOptPy
    /// `set_yscale("symlog", linthresh=t, linscale=0.6)`).
    pub(crate) scale: AxisScale,
    /// Upper limit of the axis, which starts at 0: `30 max(top, tolerance)` on the symmetric
    /// logarithmic axis (1.5 decades of room above the largest value for the scale note),
    /// `1.05 max(top, tolerance)` on the linear axis, or 1 when every violation is zero.
    pub(crate) top: f64,
    /// Draw the tolerance line: a positive shared tolerance, and a symmetric logarithmic axis or a
    /// tolerance above 1 % of the largest violation.
    pub(crate) tolerance_line: bool,
}

/// Return the axis decision of a violation panel from the finite violations and the shared
/// tolerance (DesignOptPy `_violation_panel`).
///
/// Inputs: the largest raw violation of each record (nonfinite values take no part) and the shared
/// tolerance, if any. Output: the [`ViolationAxis`]. Errors: "the violation axis limit exceeds the
/// floating-point range" when the upper limit is not finite (a violation above about `6e306` on
/// the symmetric logarithmic axis, or about `1.7e308` on the linear axis).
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
    let limit = if top > 0.0 {
        (if symmetric { 30.0 } else { 1.05 }) * top.max(tolerance.unwrap_or(0.0))
    } else {
        1.0
    };
    if !limit.is_finite() {
        return Err(invalid(
            "the violation axis limit exceeds the floating-point range",
        ));
    }
    Ok(ViolationAxis {
        scale,
        top: limit,
        tolerance_line: shared.is_some_and(|t| symmetric || t > 0.01 * top),
    })
}

/// Return the vertical scale of the objective panel of the design view: logarithmic when the
/// objective of the path rows spans more than two decades ([`AxisScale::log_if_wide`], the
/// DesignOptPy rule `_log_if_wide`), else linear.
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
/// its history line draws) and the start objective (DesignOptPy `_constraint_history_plot`).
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

/// Return the plot options of a panel whose vertical axis has `scale` over the scaled range `y`:
/// the vertical limits become data values, as `PlotOptions` requires.
fn scaled_panel(mut panel: PlotOptions, scale: AxisScale, y: Axis) -> PlotOptions {
    panel.y_scale = scale;
    panel.y_limits = Some((scale.unscaled(y.low), scale.unscaled(y.high)));
    panel
}

/// Draw the scale note of a symmetric logarithmic violation axis at the top right of the data
/// area: "scale: linear up to {t}," and "logarithmic above" on two lines, with a white halo. The
/// axis limit leaves 1.5 decades of room above the largest violation for it. The note is 11/12 of
/// the general text size of the canvas (11 pixels by default), and its lines are 2 pixels more
/// than that size apart.
fn symmetric_scale_note(canvas: &mut Canvas, threshold: f64) {
    let size = canvas.text.text * 11.0 / 12.0;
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

/// Draw one feasibility marker: a green circle (feasible) or a red cross (infeasible).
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
        marker_svg(svg, Shape::Cross, x, y, radius, BAD_COLOR, 1.0);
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
            Handle::Marker {
                color: BAD_COLOR,
                shape: Shape::Cross,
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

/// Draw the progress of a constrained optimization: the design path with feasibility markers and
/// constraint boundaries, the objective history, and the largest constraint violation.
///
/// Inputs: `data.path` holds the start and the retained designs (finite), one iteration identifier
/// and one objective per path row, at least one constraint record with strictly increasing path
/// rows, the bounds, an optional shared tolerance, and, for two variables, an optional contour
/// background and constraint slice. An evaluated start is a record with `path_row = 0`: the caller
/// evaluates the constraints once at the start design (DesignOptPy `evaluate_start_constraints`).
/// `frame: None` draws the static view; `frame: Some(k)` draws animation frame `k <` path rows and
/// needs two variables. `plot.width` and `plot.height` are the size of each panel,
/// `plot.max_points` bounds the records, and a nonempty `plot.title` replaces the generated title.
/// `plot.x_label`, `plot.y_label`, `plot.x_limits`, `plot.y_limits`, `plot.color_label`, and
/// `plot.equal_aspect` are not used, because each panel names, limits, and scales itself; for the
/// same reason `plot.x_scale` and `plot.y_scale` must stay linear.
///
/// Output for two variables, three panels, titled `optimization_method` or "Constrained
/// optimization" (frames add ", iteration {i}"):
/// - Design panel: the contour; the hatched red "infeasible region", where the largest inequality
///   residual of the sampled slice is positive; the inequality boundaries (dark grey, solid,
///   dash-dot, dotted, dash-dot-dot) and equality boundaries (dashed purple), named "inequality
///   boundary {k}", or "{kind} boundaries ({count})" above four of a kind; the blue "design path";
///   the open circle "start"; green circles "feasible design" and red crosses "infeasible design";
///   the marker of the latest shown design again on top, so the mark inside the final diamond tells
///   the final status; a smaller marker inside the start circle for an evaluated start; the open
///   diamond "final" on the last frame; and the schematic "reference direction" arrow. Its legend
///   title names the background and the feasibility test.
/// - Objective panel: the objective of every path row against its iteration, with the dotted line
///   "final value, {v}" and feasibility markers at the records.
/// - Violation panel: the largest violation of each record against its iteration, on `[0, 1.05
///   max(top, tolerance)]` (`[0, 1]` when every violation is zero), or on a symmetric logarithmic
///   axis (below), with the dotted "feasibility tolerance" line when the shared tolerance is
///   positive and the axis is symmetric logarithmic or the tolerance exceeds 1 % of the largest
///   violation.
///
/// Frame `k` reveals path rows `0..=k` and the records of those rows, shows the final diamond on
/// the last frame only, and rings the current design in the design and objective panels and the
/// newest reached record in the violation panel ("current design").
///
/// Output for other variable counts: the objective and violation panels only, against the record
/// iterations, titled "{method}, {n} variables: history panels only". The objective panel draws
/// the record objectives (the records of rows above 0) and the start objective at row 0 as an open
/// circle (red edge for an infeasible evaluated start). A start outside `[low - 3 pad, high + 3
/// pad]` of the finite record range (`pad = 0.1 (high - low)`, or `0.1 max(1, |high|)` for a
/// constant range) limits the axis to `[low - pad, high + pad]` and is drawn as an open triangle at
/// the nearer edge, "start, {v} (off scale, at the edge; dashed link)", joined to the first record
/// by a dashed line. The tolerance entry reads "feasibility tolerance, {t}"; without a drawn
/// tolerance line, the legend title states the feasibility test.
///
/// Axis scales (the DesignOptPy rules), chosen once from the whole record, so the static view and
/// every frame keep one scale and one size:
/// - Objective panel: a base-10 logarithmic vertical axis when the finite objectives (of every path
///   row in the design view, of the records in the history-only view) are at least two, all
///   positive, and the largest is more than 100 times the smallest ([`AxisScale::log_if_wide`]);
///   otherwise linear. In the history-only view a finite start at or below zero returns the axis to
///   linear, because a logarithmic axis cannot show it; the off-scale start rule applies to a
///   linear axis only, and on a logarithmic axis the start is drawn at its value inside the limits.
/// - Violation panel: with the threshold `t` (the shared tolerance when positive, else the smallest
///   positive violation), a symmetric logarithmic axis ([`AxisScale::SymmetricLog`], linear from 0
///   to `t`, logarithmic above, the linear part 2/3 of a decade long) when the largest positive
///   violation exceeds `100 t`. Its limits are `[0, 30 max(top, tolerance)]`, which leaves 1.5
///   decades of room for the note "scale: linear up to {t}," / "logarithmic above" at the top
///   right. Small violations of infeasible designs then stay apart from zero.
///
/// Counts: each panel counts its records once: path rows in the design and objective panels (and
/// the drawn reference arrow), constraint records in the violation panel. Nonfinite objectives and
/// violations are omitted and counted in `skipped`. The scale rules never put a finite drawn value
/// at a place that its axis cannot show.
///
/// Errors (`InvalidInput`): "constraint progress needs at least one record"; lengths of the
/// iterations, objectives, or bounds that do not match the path; record rows that are not strictly
/// increasing or not below the path length; a negative violation; a nonfinite design coordinate or
/// tolerance; a contour or slice without two variables; slice nodes that are not finite and strictly
/// increasing, or residual grids of another shape or with a nonfinite value; an `arrow_scale` that
/// is not finite and nonnegative; names that are not two for the design panel, or names for the
/// history-only view; "animated constrained progress requires exactly two variables"; a frame
/// outside the path rows; more records than `plot.max_points`; "the violation axis limit exceeds
/// the floating-point range" (a violation above about `6e306` on the symmetric logarithmic axis);
/// the errors of `plot.validate()`; and "this plot draws linear axes only: set x_scale and y_scale
/// to linear" for a caller scale that is not linear, before any drawing.
///
/// Theory: a design is physically feasible when every constraint holds within its tolerance, so a
/// small positive raw violation can still be feasible. The boundaries are zero levels of the sampled
/// residuals and ignore the tolerances. Objective values of infeasible designs can lie below the
/// final value only because they violate a constraint.
pub fn constraint_progress_svg(
    data: &ConstraintProgressData<'_>,
    frame: Option<usize>,
    options: &ConstraintProgressOptions,
    plot: &PlotOptions,
) -> Result<SvgPlot> {
    plot.validate()?;
    // Each panel chooses its own scales, so a caller scale would be an input without effect.
    crate::frame::require_linear_scales(plot)?;
    options.validate()?;
    validate(data, options)?;
    let rows = data.path.nrows();
    check_records(2 * rows + data.records.len() + 1, plot.max_points)?;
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
    let size = (plot.width, plot.height);
    if !two {
        let title = if plot.title.is_empty() {
            format!(
                "{method}, {} variables: history panels only",
                data.path.ncols()
            )
        } else {
            plot.title.clone()
        };
        let objective = history_objective_panel(data, options, plot, size)?;
        let violation = violation_panel(data, options, &axis, plot, size, None, None, true)?;
        return compose(
            &title,
            plot.text(),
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
    let title = if !plot.title.is_empty() {
        plot.title.clone()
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
    let design = design_panel(data, options, &names, k, animated, plot, size)?;
    let objective = objective_panel(data, options, k, animated, plot, size, iteration_axis)?;
    let violation = violation_panel(
        data,
        options,
        &axis,
        plot,
        size,
        frame,
        Some(iteration_axis),
        false,
    )?;
    compose(
        &title,
        plot.text(),
        size,
        1,
        3,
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
                row: 0,
                column: 2,
            },
        ],
    )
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
        check_contour(contour)?;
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
    plot: &PlotOptions,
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
    let panel = panel_options(
        plot,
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
            },
        ));
        legend.push(entry(
            "start",
            Handle::OpenShapeMarker {
                edge: NEUTRAL_COLOR,
                shape: OpenShape::Circle,
            },
        ));
        legend.extend(feasibility_entries(
            flags.contains(&Some(true)),
            flags.contains(&Some(false)),
        ));
        legend.push(entry(
            &if animated {
                at_end("final")
            } else {
                "final".into()
            },
            Handle::OpenShapeMarker {
                edge: NEUTRAL_COLOR,
                shape: OpenShape::Diamond,
            },
        ));
        if !region.is_empty() {
            legend.push(entry(
                "infeasible region",
                Handle::Patch {
                    fill: hex(BAD_COLOR),
                    opacity: 0.15,
                    stroke: Some(BAD_COLOR),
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
        if data.contour.is_some_and(|c| !c.omitted_cells.is_empty()) {
            legend.push(unavailable_entry());
        }
        if arrow.visible {
            legend.push(entry(
                "reference direction (schematic)",
                Handle::VectorArrow {
                    color: NEUTRAL_COLOR,
                },
            ));
        }
        if data.contour.is_some() {
            note.push(format!(
                "background: {}",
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
        ..Decor::default()
    };
    let mut canvas = Canvas::new(&panel, x, y, &decor)?;
    if let Some(contour) = data.contour {
        draw_contour_background(&mut canvas, contour);
    }
    if !region.is_empty() {
        let red = hex(BAD_COLOR);
        write!(
            canvas.svg,
            "<defs><pattern id=\"infeasible\" width=\"6\" height=\"6\" patternUnits=\"userSpaceOnUse\" patternTransform=\"rotate(45)\"><rect width=\"6\" height=\"6\" fill=\"{red}\" fill-opacity=\"0.06\"/><path d=\"M0,0v6\" stroke=\"{red}\" stroke-opacity=\"0.45\" stroke-width=\"1.2\"/></pattern></defs>"
        )
        .unwrap();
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
                "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"1.6\" fill=\"none\"{}/>",
                hex(boundary_color(inequality)),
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
        5.5,
        NEUTRAL_COLOR,
        1.5,
    );
    group(&mut canvas.svg, "start", &marks);
    for (class, wanted) in [("feasible-design", true), ("infeasible-design", false)] {
        let mut marks = String::new();
        for row in 0..=k {
            if flags[row] == Some(wanted) {
                feasibility_marker(&mut marks, wanted, points[row].0, points[row].1, 4.2);
            }
        }
        group(&mut canvas.svg, class, &marks);
    }
    if let Some(feasible) = flags[k] {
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
            6.5,
            NEUTRAL_COLOR,
            1.6,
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
        if arrow_svg(&mut shape, from, to, NEUTRAL_COLOR, 1.5, ARROW_HEAD) {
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
            marker_svg(&mut marks, Shape::Circle, px, py, 3.0, BLUE, 1.0);
        }
    }
    let mut svg = String::new();
    write!(
        svg,
        "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"{}\" fill=\"none\" stroke-linejoin=\"round\"/>{marks}",
        hex(BLUE),
        if markers { 1.5 } else { 1.1 }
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
            },
        });
    }
    entries
}

/// Draw the objective panel of a two-variable run through frame `k`.
#[allow(
    clippy::too_many_arguments,
    reason = "Data, options, frame, frame kind, plot options, size, and the shared iteration axis are distinct panel inputs."
)]
fn objective_panel(
    data: &ConstraintProgressData<'_>,
    options: &ConstraintProgressOptions,
    k: usize,
    animated: bool,
    plot: &PlotOptions,
    size: (u32, u32),
    iteration_axis: Axis,
) -> Result<SvgPlot> {
    let rows = data.path.nrows();
    let final_value = Some(data.objective[rows - 1]).filter(|v| v.is_finite());
    // A wide positive history gets a logarithmic axis, chosen from the whole record.
    let scale = objective_scale(data.objective);
    let y = Axis::from_scaled_values(data.objective.iter().copied(), None, scale).padded(0.04);
    let panel = scaled_panel(
        panel_options(
            plot,
            size,
            ("iteration", "objective"),
            (Some((iteration_axis.low, iteration_axis.high)), None),
        ),
        scale,
        y,
    );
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
        axis_scales: true,
        ..Decor::default()
    };
    let mut canvas = Canvas::new(&panel, iteration_axis, y, &decor)?;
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
    Ok(canvas.finish(plotted, records.len() - plotted))
}

/// Draw the violation panel on the axis decision `axis` of the whole record. `frame` reveals the
/// records of rows `0..=frame` and rings the newest one (`None`: the static view with every record
/// and no ring); `iteration_axis` shares the horizontal axis of the objective panel;
/// `history_only` selects the legend texts of the history-only view.
#[allow(
    clippy::too_many_arguments,
    reason = "Data, options, axis decision, plot options, size, frame, shared axis, and view kind are distinct panel inputs."
)]
fn violation_panel(
    data: &ConstraintProgressData<'_>,
    options: &ConstraintProgressOptions,
    axis: &ViolationAxis,
    plot: &PlotOptions,
    size: (u32, u32),
    frame: Option<usize>,
    iteration_axis: Option<Axis>,
    history_only: bool,
) -> Result<SvgPlot> {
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
    // The axis starts at 0; a symmetric logarithmic axis maps 0 to the scaled value 0.
    let y = Axis {
        low: 0.0,
        high: axis
            .scale
            .scaled(axis.top)
            .expect("a finite limit has a position on a linear or symmetric logarithmic axis"),
    };
    let panel = scaled_panel(
        panel_options(
            plot,
            size,
            ("iteration", "largest constraint violation"),
            (Some((x.low, x.high)), None),
        ),
        axis.scale,
        y,
    );
    let tolerance_text = match (history_only, data.tolerance) {
        (true, Some(t)) => format!("feasibility tolerance, {}", number(t)),
        _ => "feasibility tolerance".to_string(),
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
        axis_scales: true,
        ..Decor::default()
    };
    let mut canvas = Canvas::new(&panel, x, y, &decor)?;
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
    Ok(canvas.finish(plotted, reached.len() - plotted))
}

/// Draw the objective panel of the history-only view: the record objectives, the start, and the
/// off-scale rule.
fn history_objective_panel(
    data: &ConstraintProgressData<'_>,
    options: &ConstraintProgressOptions,
    plot: &PlotOptions,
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
    let panel = scaled_panel(
        panel_options(
            plot,
            size,
            ("iteration", "objective"),
            (Some((x.low, x.high)), None),
        ),
        scale,
        y,
    );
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
                    "start, {} (off scale, at the edge; dashed link)",
                    number(start.1)
                )
            } else {
                "start".into()
            },
            handle: Handle::OpenShapeMarker {
                edge: start_edge,
                shape: start_shape,
            },
        });
    }
    let decor = Decor {
        legend,
        integer_x: true,
        items: "records",
        axis_scales: true,
        ..Decor::default()
    };
    let mut canvas = Canvas::new(&panel, x, y, &decor)?;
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
        open_shape_svg(&mut marks, start_shape, sx, sy, 5.5, start_edge, 1.5);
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
