//! Optimization progress views: gradient steps, line-search trials, constrained progress,
//! objective progress, and population progress of a point optimization.
//!
//! Behavior: each view takes a plain data record that borrows the arrays of one run, and draws one
//! SVG figure of several panels. `frame: None` draws the static view; `frame: Some(k)` draws
//! animation frame `k`, which reveals the records up to step `k` only. Every frame of one data
//! record and its static view have one SVG width and height, because the panels sit in cells of
//! the fixed size `PlotOptions::width` by `PlotOptions::height` below a title band that every
//! figure reserves. [`crate::animation::write_frame_sequence`] writes the frames of a view, and the
//! run-folder index plays them with a slider.
//!
//! Each data group of a panel carries a `class` attribute in kebab case that names its legend role,
//! such as `feasible-design` or `gradient-arrow`, so readers and tests find the marks without
//! colors. Legend symbols carry no role class. Every panel ends with the count note of the crate.
//!
//! Axis scales: each view chooses the scale of each panel itself, with the DesignOptPy rules, from
//! the whole record, so the static view and every frame keep one scale and one size. Objective
//! panels take a logarithmic axis for a wide positive history or a logarithmic renderer, and the
//! violation panel a symmetric logarithmic axis for a wide range of violations; every other panel
//! keeps linear axes. A caller scale in `PlotOptions` that is not linear is an input error.
//!
//! Theory: the views port the content of the DesignOptPy progress plots (panels, series, color
//! roles, marker cues, legend texts, titles, notes, axis scales, and frame semantics), not their
//! Matplotlib layout. The axis ticks follow the scales of this crate; they need not equal the
//! Matplotlib tick choice.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod constraint;
mod gradient;
mod line_search;
mod objective;
mod population;

pub use constraint::{
    ConstraintProgressData, ConstraintProgressOptions, ConstraintRecord, ConstraintSlice,
    constraint_progress_svg,
};
pub use gradient::{
    GradientProgressData, GradientProgressOptions, GradientStep, gradient_progress_svg,
};
pub use line_search::{
    LineSearchSelection, LineSearchTrace, LineSearchTrial, line_search_progress_svg,
};
pub use objective::{
    ObjectiveProgressData, ObjectiveProgressOptions, PairContour, objective_progress_pairs,
    objective_progress_svg,
};
pub use population::{
    POPULATION_MATRIX_VARIABLES, PopulationFrame, PopulationProgressData,
    PopulationProgressOptions, population_matrix_pairs, population_progress_svg,
};

use crate::diagnostic::label_check;
use crate::field::ContourData;
use crate::frame::{Handle, LegendEntry};
use crate::style::{BACKGROUND, FONT_FAMILY, PHASE_COLOR, TEXT, hex};
use crate::{Canvas, FigureText, PlotOptions, Result, SvgPlot, escape, invalid};
use std::fmt::Write;

/// Display margin around the design bounds of a pair panel, as a fraction of each span
/// (DesignOptPy `DESIGN_MARGIN`).
pub(crate) const DESIGN_MARGIN: f64 = 0.03;

/// Largest ratio of two design spans that still gets one screen scale in a pair panel
/// (DesignOptPy `EQUAL_SCALE_SPAN_RATIO`).
pub(crate) const EQUAL_SCALE_SPAN_RATIO: f64 = 4.0;

/// Number of recorded designs above which a path shows landmark designs only
/// (DesignOptPy `DENSE_POINTS`).
pub(crate) const DENSE_POINTS: usize = 40;

/// Number of landmark designs of a dense path (DesignOptPy `LANDMARK_COUNT`).
pub(crate) const LANDMARK_COUNT: usize = 10;

/// Return finite display limits of one design coordinate from its bounds and its recorded values.
///
/// Inputs: `lower` and `upper` are the bounds of the coordinate, with `lower <= upper`; either may
/// be infinite, but not NaN. `history` holds the recorded values of the coordinate (start design
/// first); nonfinite entries are ignored. `use_design_space_limits` prefers the bounds.
///
/// Output: limits `(low, high)` with `low < high`, both finite:
/// - with `use_design_space_limits` and two finite bounds, the bounds;
/// - without `use_design_space_limits`, the finite history extremes;
/// - with `use_design_space_limits` and an infinite bound, that side takes the history extreme
///   padded by 5 % of the history range (for a constant history, the widened value below).
///
/// Equal limits widen by `0.05 * max(1, |a|)` on each side, so a fixed coordinate or a constant
/// history still gets a visible range. These limits affect the figure only; they add no
/// constraint. DesignOptPy has the same rule (`_design_limits`).
///
/// Errors: an input error when `lower > upper` or a bound is NaN, when the history is needed and
/// has no finite value, or when the history lies outside a finite bound so that the limits do not
/// increase (for example a finite lower bound above every history value with an infinite upper
/// bound). Solver designs lie inside their bounds, so that case means inconsistent input. The
/// limits also give an input error when they leave the floating-point range: equal values near
/// `f64::MAX` widen past it, and a history range wider than `f64::MAX` pads past it.
pub fn design_limits(
    lower: f64,
    upper: f64,
    history: &[f64],
    use_design_space_limits: bool,
) -> Result<(f64, f64)> {
    coordinate_limits(None, lower, upper, history, use_design_space_limits)
}

/// Return the display limits of [`design_limits`]; `coordinate` (zero-based), when given, names
/// the coordinate in the error messages (one-based, as a reader counts).
pub(crate) fn coordinate_limits(
    coordinate: Option<usize>,
    lower: f64,
    upper: f64,
    history: &[f64],
    use_design_space_limits: bool,
) -> Result<(f64, f64)> {
    let name = coordinate.map_or_else(
        || "this coordinate".to_string(),
        |k| format!("coordinate {}", k + 1),
    );
    if lower.is_nan() || upper.is_nan() || lower > upper {
        return Err(invalid(&format!(
            "bounds of {name} must not be NaN and must satisfy lower <= upper"
        )));
    }
    let (low, high) = history
        .iter()
        .filter(|v| v.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    let limits = if use_design_space_limits && lower.is_finite() && upper.is_finite() {
        finite_limits(lower, upper)
    } else if !low.is_finite() {
        return Err(invalid(&format!(
            "display limits of {name} need a finite recorded value"
        )));
    } else if !use_design_space_limits {
        finite_limits(low, high)
    } else {
        let (fallback_low, fallback_high) = if low == high {
            finite_limits(low, high)
        } else {
            let padding = 0.05 * (high - low);
            (low - padding, high + padding)
        };
        (
            if lower.is_finite() {
                lower
            } else {
                fallback_low
            },
            if upper.is_finite() {
                upper
            } else {
                fallback_high
            },
        )
    };
    // Widening equal values near the largest float, or padding a history range wider than it,
    // leaves the floating-point range.
    if !(limits.0.is_finite() && limits.1.is_finite()) {
        return Err(invalid(&format!(
            "display limits of {name} exceed the floating-point range"
        )));
    }
    if limits.0 >= limits.1 {
        return Err(invalid(&format!(
            "design history lies outside the bounds of {name}"
        )));
    }
    Ok(limits)
}

/// Return unequal limits unchanged, and widen equal limits by `0.05 * max(1, |a|)` on each side
/// (DesignOptPy `_finite_limits`).
pub(crate) fn finite_limits(lower: f64, upper: f64) -> (f64, f64) {
    if lower != upper {
        return (lower, upper);
    }
    let half = 0.05 * lower.abs().max(1.0);
    (lower - half, upper + half)
}

/// Display limits of one pair panel shown on the design space.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PairLimits {
    /// Horizontal limits, the design limits widened by [`DESIGN_MARGIN`] of the span.
    pub(crate) x: (f64, f64),
    /// Vertical limits, the design limits widened by [`DESIGN_MARGIN`] of the span.
    pub(crate) y: (f64, f64),
    /// The finite bounds `[lower, upper]` of the pair, drawn as a thin outline, when all four are
    /// finite.
    pub(crate) outline: Option<[[f64; 2]; 2]>,
    /// One screen scale on both axes: the two spans differ by at most [`EQUAL_SCALE_SPAN_RATIO`].
    pub(crate) equal: bool,
}

/// Return the pair-panel limits of coordinates `pair` on the design space: the design limits of
/// each coordinate (always with `use_design_space_limits`), widened by 3 % of each span, a bounds
/// outline when all four bounds are finite, and one screen scale when the spans differ by at most a
/// factor of 4 (DesignOptPy `_set_design_axis_limits`).
///
/// Inputs: the bounds and the recorded values of both coordinates (`histories[0]` across,
/// `histories[1]` up). Errors: those of [`coordinate_limits`].
pub(crate) fn pair_panel_limits(
    pair: [usize; 2],
    lower: [f64; 2],
    upper: [f64; 2],
    histories: [&[f64]; 2],
) -> Result<PairLimits> {
    let x = coordinate_limits(Some(pair[0]), lower[0], upper[0], histories[0], true)?;
    let y = coordinate_limits(Some(pair[1]), lower[1], upper[1], histories[1], true)?;
    let (x_span, y_span) = (x.1 - x.0, y.1 - y.0);
    let outline = lower
        .iter()
        .chain(&upper)
        .all(|v| v.is_finite())
        .then_some([[lower[0], lower[1]], [upper[0], upper[1]]]);
    Ok(PairLimits {
        x: (x.0 - DESIGN_MARGIN * x_span, x.1 + DESIGN_MARGIN * x_span),
        y: (y.0 - DESIGN_MARGIN * y_span, y.1 + DESIGN_MARGIN * y_span),
        outline,
        equal: x_span > 0.0
            && y_span > 0.0
            && x_span.max(y_span) <= EQUAL_SCALE_SPAN_RATIO * x_span.min(y_span),
    })
}

/// Return the frame index that a view draws: `frame` when it is below `count`, or the last frame
/// for the static view (`None`).
///
/// Errors: an input error when `frame` is not below `count`.
pub(crate) fn shown_frame(frame: Option<usize>, count: usize) -> Result<usize> {
    match frame {
        None => Ok(count.saturating_sub(1)),
        Some(k) if k < count => Ok(k),
        Some(k) => Err(invalid(&format!(
            "frame {k} is outside the {count} frames of this view"
        ))),
    }
}

/// Return the names of `count` design variables: the supplied names, or `x1`, `x2`, ... (one-based).
///
/// Errors: an input error, naming `field`, when the supplied list does not have one name per
/// variable, or when a name is too long or holds characters that XML forbids.
pub(crate) fn variable_names(
    count: usize,
    names: Option<&[String]>,
    field: &str,
) -> Result<Vec<String>> {
    match names {
        None => Ok((1..=count).map(|k| format!("x{k}")).collect()),
        Some(names) => {
            if names.len() != count {
                return Err(invalid(&format!(
                    "{field} must give one name per design variable"
                )));
            }
            for name in names {
                label_check(name)?;
            }
            Ok(names.to_vec())
        }
    }
}

/// Return a legend entry with escaped text.
pub(crate) fn entry(text: &str, handle: Handle) -> LegendEntry {
    LegendEntry {
        text: escape(text),
        handle,
    }
}

/// Return a legend text of an animation frame for a result that appears only at the end of the
/// run, such as the final design: `"{text} (at end)"` (DesignOptPy `_mark_end_of_run_entries`).
pub(crate) fn at_end(text: &str) -> String {
    format!("{text} (at end)")
}

/// Return a legend text of an animation frame for a reference of the end result that every frame
/// draws, such as the final-value line: `"{text} (end result)"`.
pub(crate) fn end_result(text: &str) -> String {
    format!("{text} (end result)")
}

/// Append one data group with a role `class` around `content`; empty content adds nothing, so
/// a count of the class counts drawn marks only.
pub(crate) fn group(svg: &mut String, class: &str, content: &str) {
    if !content.is_empty() {
        write!(svg, "<g class=\"{}\">{content}</g>", escape(class)).unwrap();
    }
}

/// Draw a straight arrow from `from` to `to` in screen pixels: a shaft and a filled triangular head
/// of `head_length` by `head_width` pixels whose point is the tip. The shaft stops at the base of
/// the head. An arrow shorter than its head gets a head of its own length.
///
/// Output: true when drawn. A zero-length or nonfinite arrow draws nothing and returns false; the
/// caller counts a nonfinite arrow in `skipped`.
pub(crate) fn arrow_svg(
    svg: &mut String,
    from: (f64, f64),
    to: (f64, f64),
    color: [u8; 3],
    shaft_width: f64,
    head: (f64, f64),
) -> bool {
    let (dx, dy) = (to.0 - from.0, to.1 - from.1);
    let length = dx.hypot(dy);
    if !length.is_finite() || length == 0.0 || ![from.0, from.1].iter().all(|v| v.is_finite()) {
        return false;
    }
    let (ux, uy) = (dx / length, dy / length);
    let head_length = head.0.min(length);
    let half_width = head.1 / 2.0 * head_length / head.0.max(f64::MIN_POSITIVE);
    let base = (to.0 - ux * head_length, to.1 - uy * head_length);
    let stroke = hex(color);
    if head_length < length {
        write!(
            svg,
            "<path d=\"M{:.2},{:.2}L{:.2},{:.2}\" stroke=\"{stroke}\" stroke-width=\"{shaft_width:.2}\" fill=\"none\"/>",
            from.0, from.1, base.0, base.1
        )
        .unwrap();
    }
    write!(
        svg,
        "<path d=\"M{:.2},{:.2}L{:.2},{:.2}L{:.2},{:.2}Z\" fill=\"{stroke}\"/>",
        to.0,
        to.1,
        base.0 - uy * half_width,
        base.1 + ux * half_width,
        base.0 + uy * half_width,
        base.1 - ux * half_width
    )
    .unwrap();
    true
}

/// Head length and head width, in pixels, of the vector arrows of the progress views.
pub(crate) const ARROW_HEAD: (f64, f64) = (10.0, 7.0);

/// Return the segments of a three-dimensional arrow from `start` along `delta`: the shaft and two
/// head strokes at 15 % of the arrow length (DesignOptPy `arrow_length_ratio=0.15`). A zero or
/// nonfinite arrow gives no segment.
pub(crate) fn arrow_lines_3d(
    start: [f64; 3],
    delta: [f64; 3],
    color: [u8; 3],
) -> Vec<crate::Line3d> {
    let length = (delta[0].powi(2) + delta[1].powi(2) + delta[2].powi(2)).sqrt();
    if !length.is_finite() || length == 0.0 || !start.iter().all(|v| v.is_finite()) {
        return Vec::new();
    }
    let tip: [f64; 3] = std::array::from_fn(|i| start[i] + delta[i]);
    let unit: [f64; 3] = delta.map(|v| v / length);
    // A direction perpendicular to the arrow: the cross product with the coordinate axis least
    // aligned with it.
    let axis = (0..3)
        .min_by(|&a, &b| unit[a].abs().total_cmp(&unit[b].abs()))
        .expect("three axes exist");
    let mut other = [0.0; 3];
    other[axis] = 1.0;
    let cross = [
        unit[1] * other[2] - unit[2] * other[1],
        unit[2] * other[0] - unit[0] * other[2],
        unit[0] * other[1] - unit[1] * other[0],
    ];
    let norm = (cross[0].powi(2) + cross[1].powi(2) + cross[2].powi(2)).sqrt();
    let side = cross.map(|v| v / norm);
    let head = 0.15 * length;
    let line = |points: [[f64; 3]; 2]| crate::Line3d {
        points,
        color,
        width: 1.5,
        pattern: crate::LinePattern::Solid,
    };
    let mut lines = vec![line([start, tip])];
    for sign in [1.0, -1.0] {
        let end: [f64; 3] =
            std::array::from_fn(|i| tip[i] - head * unit[i] + sign * 0.5 * head * side[i]);
        lines.push(line([tip, end]));
    }
    lines
}

/// Return the twelve edges of the box `[low, high]` as dashed light-grey segments, so a 3D panel
/// keeps one projected extent in every frame.
pub(crate) fn box_edges_3d(low: [f64; 3], high: [f64; 3]) -> Vec<crate::Line3d> {
    let corner = |bits: usize| -> [f64; 3] {
        std::array::from_fn(|i| if bits >> i & 1 == 1 { high[i] } else { low[i] })
    };
    let mut lines = Vec::with_capacity(12);
    for a in 0..8usize {
        for i in 0..3 {
            let b = a | 1 << i;
            if b != a {
                lines.push(crate::Line3d {
                    points: [corner(a), corner(b)],
                    color: PHASE_COLOR,
                    width: 0.8,
                    pattern: crate::LinePattern::Dashed,
                });
            }
        }
    }
    lines
}

/// Draw an open ring around a screen point: the current design of an animation frame
/// (DesignOptPy `_current_ring`).
pub(crate) fn ring_svg(svg: &mut String, x: f64, y: f64) {
    write!(
        svg,
        "<circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"7.5\" fill=\"none\" stroke=\"#1a1a1a\" stroke-width=\"1.4\"/>"
    )
    .unwrap();
}

/// Check that a contour background is drawable: finite segments and levels, at most 64 levels,
/// and finite ordered omitted cells, as `contour_svg` requires.
pub(crate) fn check_contour(data: &ContourData) -> Result<()> {
    let mut levels: Vec<f64> = Vec::new();
    for segment in &data.segments {
        if !segment.level.is_finite() || segment.points.iter().flatten().any(|v| !v.is_finite()) {
            return Err(invalid("contour geometry must be finite"));
        }
        if !levels.contains(&segment.level) {
            levels.push(segment.level);
            if levels.len() > 64 {
                return Err(invalid("contour display exceeds 64 levels"));
            }
        }
    }
    if data.omitted_cells.iter().any(|[low, high]| {
        low.iter().chain(high).any(|v| !v.is_finite()) || low[0] > high[0] || low[1] > high[1]
    }) {
        return Err(invalid(
            "omitted contour cells must be finite ordered rectangles",
        ));
    }
    Ok(())
}

/// Return the legend entry of the grey hatch over unavailable objective values: "objective
/// unavailable" (the DesignOptPy label). A view adds it once, to the legend that names its
/// background, when a drawn background has an omitted cell. The panel that draws that legend
/// defines the hatch pattern ([`draw_contour_background`] or [`draw_unavailable_pattern`]).
pub(crate) fn unavailable_entry() -> LegendEntry {
    entry(
        "objective unavailable",
        Handle::Patch {
            fill: "url(#missing)".into(),
            opacity: 1.0,
            stroke: Some(PHASE_COLOR),
        },
    )
}

/// Define the grey hatch pattern of [`unavailable_entry`] in a panel that draws that entry, unless
/// its own background `own` has omitted cells, for which [`draw_contour_background`] defines it.
pub(crate) fn draw_unavailable_pattern(canvas: &mut Canvas, own: Option<&ContourData>) {
    if own.is_none_or(|data| data.omitted_cells.is_empty()) {
        crate::chart::missing_pattern(&mut canvas.svg);
    }
}

/// Draw a contour background into the data group of `canvas`: the omitted source cells (cells with
/// an unavailable or nonfinite corner) as a grey hatch in a group of class `objective-unavailable`,
/// then thin lines of each level in the level colors of `contour_svg`. Contours are references,
/// not records, so they add no count.
pub(crate) fn draw_contour_background(canvas: &mut Canvas, data: &ContourData) {
    if !data.omitted_cells.is_empty() {
        crate::chart::missing_pattern(&mut canvas.svg);
        let mut cells = String::new();
        for [low, high] in &data.omitted_cells {
            let (x0, y0) = canvas.point(low[0], high[1]);
            let (x1, y1) = canvas.point(high[0], low[1]);
            write!(
                cells,
                "<rect x=\"{x0:.2}\" y=\"{y0:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"url(#missing)\"/>",
                (x1 - x0).max(0.0),
                (y1 - y0).max(0.0)
            )
            .unwrap();
        }
        group(&mut canvas.svg, "objective-unavailable", &cells);
    }
    let mut levels: Vec<f64> = Vec::new();
    for segment in &data.segments {
        if !levels.contains(&segment.level) {
            levels.push(segment.level);
        }
    }
    levels.sort_by(f64::total_cmp);
    for (index, &level) in levels.iter().enumerate() {
        let mut path = String::new();
        for segment in data.segments.iter().filter(|s| s.level == level) {
            let (a, b) = (
                canvas.point(segment.points[0][0], segment.points[0][1]),
                canvas.point(segment.points[1][0], segment.points[1][1]),
            );
            write!(path, "M{:.2},{:.2}L{:.2},{:.2}", a.0, a.1, b.0, b.1).unwrap();
        }
        write!(
            canvas.svg,
            "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"1\" stroke-opacity=\"0.75\" fill=\"none\"/>",
            hex(crate::field::contour_color(index, &levels))
        )
        .unwrap();
    }
}

/// Draw the thin grey outline of the design bounds `[low, high]` of a pair panel.
pub(crate) fn draw_bounds_outline(canvas: &mut Canvas, outline: [[f64; 2]; 2]) {
    let (x0, y0) = canvas.point(outline[0][0], outline[1][1]);
    let (x1, y1) = canvas.point(outline[1][0], outline[0][1]);
    write!(
        canvas.svg,
        "<rect x=\"{x0:.2}\" y=\"{y0:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"none\" stroke=\"#9a9a9a\" stroke-width=\"0.8\"/>",
        (x1 - x0).max(0.0),
        (y1 - y0).max(0.0)
    )
    .unwrap();
}

/// Optional explicit limits `(low, high)` of one axis.
pub(crate) type Limits = Option<(f64, f64)>;

/// Return the plot options of one panel of a composed figure: the given size, labels, and limits,
/// without a title, and the resource limit, axis scales, text sizes, and interpreter of the
/// figure. A panel with linear axes keeps the caller scales, so its canvas rejects a scale that is
/// not linear instead of ignoring it; a panel that chooses its own scales sets them on the
/// returned options and draws with `Decor::axis_scales`, after its view rejected a caller scale
/// that is not linear.
pub(crate) fn panel_options(
    plot: &PlotOptions,
    size: (u32, u32),
    labels: (&str, &str),
    limits: (Limits, Limits),
) -> PlotOptions {
    PlotOptions {
        title: String::new(),
        x_label: labels.0.to_string(),
        y_label: labels.1.to_string(),
        width: size.0,
        height: size.1,
        x_limits: limits.0,
        y_limits: limits.1,
        max_points: plot.max_points,
        color_label: String::new(),
        equal_aspect: None,
        // The panels draw linear axes; the canvas rejects another scale of `plot`.
        x_scale: plot.x_scale,
        y_scale: plot.y_scale,
        // The panels show the text sizes and the markup rule of the figure.
        text_font_size: plot.text_font_size,
        axes_font_size: plot.axes_font_size,
        label_font_size: plot.label_font_size,
        title_font_size: plot.title_font_size,
        legend_font_size: plot.legend_font_size,
        interpreter: plot.interpreter,
    }
}

/// One panel of a composed progress figure: its SVG and the cell of its upper-left corner.
pub(crate) struct Placed {
    /// Panel document; its root size is at most the size of the cells it spans.
    pub(crate) plot: SvgPlot,
    /// Zero-based cell row of the upper-left corner.
    pub(crate) row: usize,
    /// Zero-based cell column of the upper-left corner.
    pub(crate) column: usize,
}

/// Return the size in pixels of the note lines below the title of a composed figure: 13 pixels
/// beside the 12-pixel general text, so 13/12 of the general size of `text`.
pub(crate) fn title_note_size(text: FigureText) -> f64 {
    text.text * 13.0 / 12.0
}

/// Compose panels into one figure of `rows` by `columns` cells of `cell` pixels, below a title band
/// that every figure reserves, so the static view and every frame of a view have one root size
/// whatever their title. The band is the title size of `text` plus 16 pixels, rounded to whole
/// pixels (34 pixels for the default 18-pixel title). A panel is aligned to the top left of its
/// first cell; a panel spanning several cells is as large as those cells. Panel identifiers stay
/// unique.
///
/// Output: the figure with the summed panel counts. Errors: an input error when the figure exceeds
/// 32768 pixels per side or a panel is not a generated SVG document.
pub(crate) fn compose(
    title: &str,
    text: FigureText,
    cell: (u32, u32),
    rows: usize,
    columns: usize,
    panels: Vec<Placed>,
) -> Result<SvgPlot> {
    compose_with_notes(title, &[], text, cell, rows, columns, panels)
}

/// Compose panels as [`compose`] does, with `notes` as extra lines below the title, at 13/12 of
/// the general text size of `text` (13 pixels by default). The title band grows by one note line
/// per note, the note size plus 5 pixels (18 pixels by default), so only a figure with notes (for
/// example the zoom caption of a static population view) is taller than its frames. The band is
/// rounded to whole pixels.
pub(crate) fn compose_with_notes(
    title: &str,
    notes: &[String],
    text: FigureText,
    cell: (u32, u32),
    rows: usize,
    columns: usize,
    panels: Vec<Placed>,
) -> Result<SvgPlot> {
    let note_size = title_note_size(text);
    let note_line = note_size + 5.0;
    let band = (text.title + 16.0 + note_line * notes.len() as f64).round();
    let width = cell.0 as usize * columns;
    // The height stays a number until it passes the size check, so a huge title size gives the
    // size error instead of an integer overflow.
    let height = band + (cell.1 as usize * rows) as f64;
    if width > 32768 || height > 32768.0 {
        return Err(invalid("progress figure exceeds 32768 pixels per side"));
    }
    let height = height as usize;
    let full: String = std::iter::once(title)
        .chain(notes.iter().map(String::as_str))
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n");
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/>",
        escape(&full)
    );
    if !title.is_empty() {
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{}\" text-anchor=\"middle\" font-family=\"{FONT_FAMILY}\" font-size=\"{}\" fill=\"{TEXT}\">{}</text>",
            width as f64 / 2.0,
            text.title + 6.0,
            text.title,
            text.markup(title)
        )
        .unwrap();
    }
    for (index, note) in notes.iter().enumerate() {
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"{FONT_FAMILY}\" font-size=\"{note_size}\" fill=\"{TEXT}\">{}</text>",
            width as f64 / 2.0,
            text.title + 6.0 + note_line * (index + 1) as f64,
            escape(note)
        )
        .unwrap();
    }
    let (mut plotted, mut skipped) = (0usize, 0usize);
    for (index, placed) in panels.iter().enumerate() {
        let text = &placed.plot.svg;
        let end = text
            .find('>')
            .ok_or_else(|| invalid("panel has no SVG root"))?;
        if !text.starts_with("<svg ") || !text.ends_with("</svg>") {
            return Err(invalid("panel must be a generated SVG document"));
        }
        let root = &text[..end];
        let size = (
            crate::panels::dimension(root, "width")?,
            crate::panels::dimension(root, "height")?,
        );
        crate::panels::nest(
            &mut svg,
            &text[end + 1..text.len() - 6],
            index,
            (placed.column * cell.0 as usize) as f64,
            band + (placed.row * cell.1 as usize) as f64,
            size,
            size,
        );
        plotted += placed.plot.plotted;
        skipped += placed.plot.skipped;
    }
    svg.push_str("</svg>");
    Ok(SvgPlot {
        svg: crate::coordinate_band::bound_coordinates(svg),
        plotted,
        skipped,
        hidden_back_faces: 0,
    })
}

/// Check that a figure draws at most `limit` records in total.
pub(crate) fn check_records(records: usize, limit: usize) -> Result<()> {
    if records > limit {
        return Err(invalid(&format!(
            "progress figure needs {records} records, more than max_points ({limit})"
        )));
    }
    Ok(())
}

#[cfg(test)]
#[path = "../tests/private/progress_axis_scales.rs"]
mod progress_axis_scales_tests;
