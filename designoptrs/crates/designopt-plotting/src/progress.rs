//! Optimization progress views: gradient steps, line-search trials, constrained progress,
//! objective progress, and population progress of a point optimization. The crate docs state the
//! frame, role class, and axis scale rules that these views share.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod constraint;
mod gradient;
mod line_search;
mod objective;
mod population;
mod wolfe;
pub use wolfe::{WolfeTrace, WolfeTrial, wolfe_conditions_svg};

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
    ObjectiveProgressData, ObjectiveProgressOptions, objective_progress_pairs,
    objective_progress_svg,
};
pub use population::{
    POPULATION_MATRIX_VARIABLES, PopulationFrame, PopulationProgressData,
    PopulationProgressOptions, population_matrix_pairs, population_progress_svg,
};

use crate::diagnostic::label_check;
use crate::field::ContourData;
use crate::frame::{Handle, ItemCount, LegendEntry};
use crate::landscape::ObjectiveBackground;
use crate::style::{BACKGROUND, FONT_FAMILY, MUTED_TEXT, PHASE_COLOR, TEXT, hex};
use crate::{
    AxesOptions, AxisScale, Canvas, FigureOptions, FigureText, Result, SvgPlot, escape, invalid,
};
use std::fmt::Write;

/// Display margin around the design bounds of a pair panel, as a fraction of each span.
pub(crate) const DESIGN_MARGIN: f64 = 0.03;

/// Largest ratio of two design spans that still gets one screen scale in a pair panel.
pub(crate) const EQUAL_SCALE_SPAN_RATIO: f64 = 4.0;

/// Number of recorded designs above which a path shows landmark designs only.
pub(crate) const DENSE_POINTS: usize = 40;

/// Number of landmark designs of a dense path.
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
/// constraint.
///
/// # Errors
///
/// `InvalidInput` when:
/// - `lower > upper` or a bound is NaN;
/// - the history is needed and has no finite value;
/// - the history lies outside a finite bound so that the limits do not increase, for example a
///   finite lower bound above every history value with an infinite upper bound (solver designs lie
///   inside their bounds, so this means inconsistent input);
/// - the limits leave the floating-point range: equal values near `f64::MAX` widen past it, and a
///   history range wider than `f64::MAX` pads past it.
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

/// Return unequal limits unchanged, and widen equal limits by `0.05 * max(1, |a|)` on each side.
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
/// factor of 4.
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

/// Return the names of `count` design variables: the supplied names, or `$x_{1}$`, `$x_{2}$`, ... (one-based).
///
/// Errors: an input error, naming `field`, when the supplied list does not have one name per
/// variable, or when a name is too long or holds characters that XML forbids.
pub(crate) fn variable_names(
    count: usize,
    names: Option<&[String]>,
    field: &str,
) -> Result<Vec<String>> {
    match names {
        None => Ok((1..=count).map(|k| crate::default_name("x", k)).collect()),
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

/// Return a legend entry with the text markup of [`TextInterpreter::Tex`](crate::TextInterpreter::Tex).
pub(crate) fn entry(text: &str, handle: Handle) -> LegendEntry {
    LegendEntry {
        text: crate::label_markup(text, crate::TextInterpreter::Tex),
        handle,
    }
}

/// Return a legend text of an animation frame for a result that appears only at the end of the
/// run, such as the final design: `"{text} (at end)"`.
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
/// the head. An arrow shorter than its head gets a head of its own length. `dash` is the SVG dash
/// array of the shaft, such as [`GRADIENT_SHAFT_DASH`], or `None` for a solid shaft; the head is
/// always filled.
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
    dash: Option<&str>,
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
        let dash = dash.map_or(String::new(), |d| format!(" stroke-dasharray=\"{d}\""));
        write!(
            svg,
            "<path d=\"M{:.2},{:.2}L{:.2},{:.2}\" stroke=\"{stroke}\" stroke-width=\"{shaft_width:.2}\"{dash} fill=\"none\"/>",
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

/// SVG dash array of the gradient-arrow shaft: 3-pixel dashes with 2-pixel gaps. The short dash
/// tells the gradient apart from the solid search-direction arrow when color is lost, and from
/// the longer grey dashes of the step line.
pub(crate) const GRADIENT_SHAFT_DASH: &str = "3 2";

/// Add a three-dimensional arrow from `start` along `delta` to `scene`: the shaft and a filled
/// head `head` data units long (at most 30 % of the arrow) and 70 % as wide, as the heads of the
/// two-variable views. The head lies in the plane of the arrow and of the screen direction across
/// it, for the unit vector `toward_viewer` that points out of the screen, so it faces the viewer.
/// The shaft is the last segment of `scene.lines`, so a caller can dash it on the screen with
/// `SceneRenderExtras::line_dashes`. Return false, and add nothing, for a zero or nonfinite arrow.
pub(crate) fn push_arrow_3d(
    scene: &mut crate::Scene3d,
    start: [f64; 3],
    delta: [f64; 3],
    color: [u8; 3],
    toward_viewer: [f64; 3],
    head: f64,
) -> bool {
    let length = (delta[0].powi(2) + delta[1].powi(2) + delta[2].powi(2)).sqrt();
    if !length.is_finite() || length == 0.0 || !start.iter().all(|v| v.is_finite()) {
        return false;
    }
    let tip: [f64; 3] = std::array::from_fn(|i| start[i] + delta[i]);
    let unit: [f64; 3] = delta.map(|v| v / length);
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    // Across the arrow in the screen plane. An arrow along the view direction has none, so it
    // takes the coordinate axis least aligned with it.
    let mut side = cross(unit, toward_viewer);
    if side.iter().map(|v| v * v).sum::<f64>() < 1e-6 {
        let axis = (0..3)
            .min_by(|&a, &b| unit[a].abs().total_cmp(&unit[b].abs()))
            .expect("three axes exist");
        let mut other = [0.0; 3];
        other[axis] = 1.0;
        side = cross(unit, other);
    }
    let norm = side.iter().map(|v| v * v).sum::<f64>().sqrt();
    let side = side.map(|v| v / norm);
    let head = head.min(0.3 * length);
    let base: [f64; 3] = std::array::from_fn(|i| tip[i] - head * unit[i]);
    scene.lines.push(crate::Line3d {
        points: [start, base],
        color,
        width: 1.5,
        pattern: crate::LinePattern::Solid,
        opacity: 1.0,
        layer: crate::LineLayer::Data,
    });
    let corner =
        |sign: f64| -> [f64; 3] { std::array::from_fn(|i| base[i] + sign * 0.35 * head * side[i]) };
    scene.triangles.push(crate::Triangle3d {
        points: [tip, corner(1.0), corner(-1.0)],
        color,
        opacity: 1.0,
        closed_surface: false,
    });
    true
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
                    opacity: 1.0,
                    layer: crate::LineLayer::Reference,
                });
            }
        }
    }
    lines
}

/// Draw an open ring around a screen point: the current design of an animation frame.
pub(crate) fn ring_svg(svg: &mut String, x: f64, y: f64) {
    write!(
        svg,
        "<circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"7.5\" fill=\"none\" stroke=\"#1a1a1a\" stroke-width=\"1.4\"/>"
    )
    .unwrap();
}

/// Check that the background of a two-variable view lies in the design coordinates `[0, 1]`.
pub(crate) fn check_background(background: &ObjectiveBackground) -> Result<()> {
    if background.pair() == [0, 1] {
        Ok(())
    } else {
        Err(invalid(
            "the objective background of a two-variable view needs grid coordinates (0, 1)",
        ))
    }
}

/// Return the legend entry of the grey hatch over unavailable objective values: "objective
/// unavailable". A view adds it once, to the legend that names its
/// background, when a drawn background has an omitted cell. The panel that draws that legend
/// defines the hatch pattern ([`ObjectiveBackground`] drawing or [`draw_unavailable_pattern`]).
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
/// its own background `own` has omitted cells, whose drawing defines it.
pub(crate) fn draw_unavailable_pattern(canvas: &mut Canvas, own: Option<&ObjectiveBackground>) {
    if own.is_none_or(|background| background.lines().omitted_cells.is_empty()) {
        crate::chart::missing_pattern(&mut canvas.svg);
    }
}

/// Draw the hatch of omitted cells and the level lines of `data`: the omitted source cells (cells
/// with an unavailable or nonfinite corner) as a grey hatch in a group of class
/// `objective-unavailable`, then thin lines in the field line color over the bands of
/// [`ObjectiveBackground`]. The design path, the arrows, and the feasibility markers keep their
/// colors to themselves.
pub(crate) fn draw_contour_lines(svg: &mut String, canvas: &Canvas, data: &ContourData) {
    if !data.omitted_cells.is_empty() {
        crate::chart::missing_pattern(svg);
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
        group(svg, "objective-unavailable", &cells);
    }
    let mut path = String::new();
    for segment in &data.segments {
        let (a, b) = (
            canvas.point(segment.points[0][0], segment.points[0][1]),
            canvas.point(segment.points[1][0], segment.points[1][1]),
        );
        write!(path, "M{:.2},{:.2}L{:.2},{:.2}", a.0, a.1, b.0, b.1).unwrap();
    }
    if !path.is_empty() {
        write!(
            svg,
            "<path class=\"contour\" d=\"{path}\" stroke=\"{}\" stroke-width=\"0.5\" fill=\"none\"/>",
            hex(crate::style::FIELD_LINE_COLOR)
        )
        .unwrap();
    }
}

/// Grey of the outline of the design bounds in a pair panel.
pub(crate) const BOUNDS_OUTLINE_COLOR: [u8; 3] = [0x9a, 0x9a, 0x9a];

/// Draw the thin grey outline of the design bounds `[low, high]` of a pair panel.
pub(crate) fn draw_bounds_outline(canvas: &mut Canvas, outline: [[f64; 2]; 2]) {
    let (x0, y0) = canvas.point(outline[0][0], outline[1][1]);
    let (x1, y1) = canvas.point(outline[1][0], outline[0][1]);
    write!(
        canvas.svg,
        "<rect x=\"{x0:.2}\" y=\"{y0:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.8\"/>",
        (x1 - x0).max(0.0),
        (y1 - y0).max(0.0),
        hex(BOUNDS_OUTLINE_COLOR)
    )
    .unwrap();
}

/// Optional explicit limits `(low, high)` of one axis.
pub(crate) type Limits = Option<(f64, f64)>;

/// Return the figure and axes options of one panel of a composed figure: the given size, labels,
/// and limits, without a title, on linear axes, with the resource limit, text sizes, and
/// interpreter of `figure`. A panel that chooses its own scales sets them on the returned axes
/// options and draws with `Decor::axis_scales`.
pub(crate) fn panel_options(
    figure: &FigureOptions,
    size: (u32, u32),
    labels: (&str, &str),
    limits: (Limits, Limits),
) -> (FigureOptions, AxesOptions) {
    (
        FigureOptions {
            title: String::new(),
            width: size.0,
            height: size.1,
            ..figure.clone()
        },
        AxesOptions {
            x_label: labels.0.to_string(),
            y_label: labels.1.to_string(),
            x_limits: limits.0,
            y_limits: limits.1,
            x_scale: AxisScale::Linear,
            y_scale: AxisScale::Linear,
            equal_aspect: None,
            legend_columns: None,
        },
    )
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

/// Return the size in pixels of the note lines below the title of a composed figure: the legend
/// size of `text`, the size of every note.
pub(crate) fn title_note_size(text: FigureText) -> f64 {
    text.legend
}

/// Return the height in pixels of the title band of a composed figure with `title_lines` title
/// lines and `notes` note lines below them: the title size of `text` plus 16 pixels, one title
/// line step (the title size plus 5 pixels) per title line after the first, and one note line
/// (the note size plus 5 pixels) per note, rounded to whole pixels.
pub(crate) fn title_band(text: FigureText, title_lines: usize, notes: usize) -> f64 {
    (text.title
        + 16.0
        + (text.title + 5.0) * title_lines.saturating_sub(1) as f64
        + (title_note_size(text) + 5.0) * notes as f64)
        .round()
}

/// Write the title lines of a composed figure `width` pixels wide, centered at the title size of
/// `text`, and the note lines below them at the note size. Empty title lines are reserved room
/// (see [`title_band`]); they draw nothing.
pub(crate) fn write_title_band(
    svg: &mut String,
    title: &[String],
    notes: &[String],
    width: f64,
    text: FigureText,
) {
    let step = text.title + 5.0;
    for (index, line) in title.iter().enumerate() {
        if !line.is_empty() {
            write!(
                svg,
                "<text x=\"{:.1}\" y=\"{}\" text-anchor=\"middle\" font-family=\"{FONT_FAMILY}\" font-size=\"{}\" fill=\"{TEXT}\">{}</text>",
                width / 2.0,
                text.title + 6.0 + step * index as f64,
                text.title,
                text.markup(line)
            )
            .unwrap();
        }
    }
    let note_size = title_note_size(text);
    let last_title = text.title + 6.0 + step * title.len().saturating_sub(1) as f64;
    for (index, note) in notes.iter().enumerate() {
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"{FONT_FAMILY}\" font-size=\"{note_size}\" fill=\"{TEXT}\">{}</text>",
            width / 2.0,
            last_title + (note_size + 5.0) * (index + 1) as f64,
            text.markup(note)
        )
        .unwrap();
    }
}

/// Return the text of the `<title>` element of a composed figure: the title lines joined by
/// spaces, then each note on its own line.
pub(crate) fn accessible_title(title: &[String], notes: &[String]) -> String {
    let heading = title
        .iter()
        .filter(|line| !line.is_empty())
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(" ");
    std::iter::once(heading.as_str())
        .chain(notes.iter().map(String::as_str))
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

/// Return the cell size `(width, height)` in pixels of a composed figure of `rows` by `columns`
/// cells whose whole size has the shape nearest to its natural size.
///
/// The natural size is `columns` cells of `figure.width` by the title band (with `notes` note
/// lines) and the footer band of [`compose`] plus `rows` cells of `figure.height`. The cell width stays;
/// the cell height changes so that the band plus the rows have the height of
/// [`crate::style::nearest_shape_height`]. The cell height is at least 200 pixels, so a panel keeps
/// room for its axes when the nearest shape is low: the 200-pixel minimum height of
/// [`FigureOptions::validate`].
pub(crate) fn snapped_cell(
    figure: &FigureOptions,
    notes: usize,
    rows: usize,
    columns: usize,
) -> (u32, u32) {
    let text = figure.text();
    let band = title_band(text, 1, notes) + footer_band(0, 1, text);
    let width = figure.width.saturating_mul(columns as u32);
    let natural = band + f64::from(figure.height) * rows as f64;
    let target = f64::from(crate::style::nearest_shape_height(width, natural));
    let height = ((target - band) / rows as f64).round().max(200.0);
    (figure.width, height as u32)
}

/// Return the cell size `(width, height)` in pixels of a composed figure of `rows` by `columns`
/// cells whose whole size has the given `shape`, with `notes` note lines below the title.
///
/// The cell width is `figure.width`; the cells fill the height of the shape between the title band
/// and the footer band of [`compose`].
/// A view whose design panels hold an equal-scaled plot below a legend uses it: the height of such
/// a panel follows from its width, not from `figure.height`, and the view keeps the shape of the
/// same view in DesignOptPy.
pub(crate) fn shaped_cell(
    figure: &FigureOptions,
    notes: usize,
    rows: usize,
    columns: usize,
    shape: crate::style::FigureShape,
) -> (u32, u32) {
    let text = figure.text();
    let band = title_band(text, 1, notes) + footer_band(0, 1, text);
    let width = f64::from(figure.width.saturating_mul(columns as u32));
    let height = ((width / shape.ratio()).round() - band) / rows as f64;
    (figure.width, height.round().max(200.0) as u32)
}

/// Lay out a panel whose figure is as high as its bands plus its data area, with no blank band
/// between the legend and an equal-scaled plot.
///
/// [`Canvas::new`] centers an equal-scaled data area of wide content in the room below the
/// legend, so the legend could float far above a square plot. A first layout measures the data
/// area; the second caps the room at that height (`Decor::max_data_height`), so the legend sits
/// directly above the plot. The panel is then lower than `panel.height`; [`bottom_aligned`]
/// places it in its cell. A decor without `equal_aspect` gives the plain layout.
pub(crate) fn fitted_canvas(
    panel: &FigureOptions,
    axes: &AxesOptions,
    x: crate::Axis,
    y: crate::Axis,
    mut decor: crate::Decor,
) -> Result<Canvas> {
    if decor.equal_aspect && decor.max_data_height.is_none() {
        let probe = Canvas::new(panel, axes, x, y, &decor)?;
        decor.max_data_height = Some(probe.height);
    }
    Canvas::new(panel, axes, x, y, &decor)
}

/// Return `plot` as a panel of `height` pixels with the plot at its bottom; a plot at least that
/// high stays unchanged.
///
/// The panels of one figure then share the bottom edge, so a lower design panel puts its x axis on
/// the line of the x axis of the history panel beside it. Errors: an input error when `plot` is not
/// a generated SVG document.
pub(crate) fn bottom_aligned(plot: SvgPlot, height: u32) -> Result<SvgPlot> {
    let text = &plot.svg;
    let end = text
        .find('>')
        .ok_or_else(|| invalid("panel has no SVG root"))?;
    if !text.starts_with("<svg ") || !text.ends_with("</svg>") {
        return Err(invalid("panel must be a generated SVG document"));
    }
    let root = &text[..end];
    let width = crate::panels::dimension(root, "width")?;
    let own = crate::panels::dimension(root, "height")?;
    if own >= height {
        return Ok(plot);
    }
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/>",
        crate::root_title(text).unwrap_or_default()
    );
    crate::panels::nest(
        &mut svg,
        &text[end + 1..text.len() - 6],
        0,
        0.0,
        f64::from(height - own),
        (width, own),
        (width, own),
    );
    svg.push_str("</svg>");
    Ok(SvgPlot { svg, ..plot })
}

/// The texts of a composed figure around its cells, for [`compose`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Captions<'a> {
    /// Lines below the title, at the note size (see [`title_note_size`]) and with the markup of the
    /// text interpreter, such as the zoom caption of a static population view.
    pub(crate) notes: &'a [String],
    /// Plain footnotes below the cells, centered at the note size and wrapped to the figure width,
    /// such as what the contour bands mean. Every frame of a view passes the same footnotes, so
    /// the frames keep one size.
    pub(crate) footnotes: &'a [String],
    /// Distinct source items of the shown frame, one entry per kind, for the one count note of
    /// the figure ([`crate::frame::figure_count_note`]).
    pub(crate) counts: &'a [ItemCount],
    /// The largest counts of any frame of the view ([`ItemCount::max`]). Their note sets the
    /// lines of the count-note band, so every frame keeps one size. The static view passes its
    /// own counts.
    pub(crate) bound: &'a [ItemCount],
    /// Legend of the whole figure, in a band between the title band and the cells.
    pub(crate) key: Option<FigureKey<'a>>,
}

/// The legend of a whole composed figure: muted title lines, then the entries in aligned columns,
/// filled row by row. A key over all cells keeps its columns aligned where a cell is too narrow
/// for them.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FigureKey<'a> {
    /// Lines above the entries in the muted note color, such as what the point colors mean.
    pub(crate) title: &'a [String],
    /// Legend entries.
    pub(crate) entries: &'a [LegendEntry],
    /// Most columns; a figure too narrow for them takes fewer.
    pub(crate) columns: usize,
}

impl FigureKey<'_> {
    /// Return the grid of the key in a figure `width` pixels wide and the height in pixels of its
    /// band.
    pub(crate) fn layout(&self, width: f64, text: FigureText) -> (crate::frame::LegendGrid, f64) {
        let size = text.legend;
        let grid = (1..=self.columns.max(1))
            .rev()
            .map(|count| crate::frame::legend_columns(self.entries, count, size))
            .find(|grid| grid.width <= width - 24.0)
            .unwrap_or_else(|| crate::frame::legend_columns(self.entries, 1, size));
        let height = self.title.len() as f64 * (title_note_size(text) + 5.0)
            + crate::frame::legend_height(self.entries, &grid.rows, size)
            + 12.0;
        (grid, height.round())
    }
}

impl Captions<'_> {
    /// Return the count note of the shown frame and the number of lines that the band reserves
    /// for it in a figure `width` pixels wide at the note size `size`: the wrapped lines of the
    /// note of the largest counts, and at least one line.
    fn count_note(&self, width: f64, size: f64) -> (Vec<String>, usize) {
        let lines = |counts: &[ItemCount]| {
            let note = escape(&crate::frame::figure_count_note(counts));
            if note.is_empty() {
                Vec::new()
            } else {
                crate::panels::count_lines(&note, width, size)
            }
        };
        let note = lines(self.counts);
        let reserved = lines(self.bound).len().max(note.len()).max(1);
        (note, reserved)
    }
}

/// Return the height in pixels of the footer band of a composed figure: the footnote lines and
/// the `count_lines` lines of the count note (see [`compose`]).
pub(crate) fn footer_band(footnote_lines: usize, count_lines: usize, text: FigureText) -> f64 {
    crate::frame::count_band(footnote_lines + count_lines, title_note_size(text)).round()
}

/// Compose panels into one figure of `rows` by `columns` cells of `cell` pixels, between a title
/// band and a footer band that every figure reserves, so the static view and every frame of a
/// view have one root size whatever their title and counts.
///
/// The title band ([`title_band`]) holds the `title` lines and one note line per caption note; only
/// a figure with notes is taller than its frames. The caller wraps the title to the figure width;
/// an empty title line reserves its room, so animation frames with shorter titles keep one size.
/// The footer
/// band holds the footnote lines and one count-note line ([`footer_band`]). Both bands are rounded
/// to whole pixels. A panel is aligned to the top left of its first cell; a panel spanning several
/// cells is as large as those cells. Panel identifiers stay unique.
///
/// The panels write no count note of their own ([`crate::frame::CountNote::InFigure`]). The figure
/// writes one count note of the distinct source items in `captions`, wrapped to the figure width,
/// only when an item is omitted. Its band holds the note of the largest counts of the view
/// ([`Captions::bound`]), and at least one line.
///
/// Output: the figure with the summed panel counts. Errors: an input error when the figure exceeds
/// 32768 pixels per side or a panel is not a generated SVG document.
pub(crate) fn compose(
    title: &[String],
    captions: Captions<'_>,
    text: FigureText,
    cell: (u32, u32),
    rows: usize,
    columns: usize,
    panels: Vec<Placed>,
) -> Result<SvgPlot> {
    let notes = captions.notes;
    let note_size = title_note_size(text);
    let band = title_band(text, title.len(), notes.len());
    let width = cell.0 as usize * columns;
    let footnote_lines: Vec<String> = captions
        .footnotes
        .iter()
        .flat_map(|footnote| crate::panels::count_lines(&escape(footnote), width as f64, note_size))
        .collect();
    let (count, count_lines) = captions.count_note(width as f64, note_size);
    let footer = footer_band(footnote_lines.len(), count_lines, text);
    let key = captions
        .key
        .map(|key| (key, key.layout(width as f64, text)));
    let title_band = band;
    let band = band + key.as_ref().map_or(0.0, |(_, (_, height))| *height);
    // The height stays a number until it passes the size check, so a huge title size gives the
    // size error instead of an integer overflow.
    let height = band + (cell.1 as usize * rows) as f64 + footer;
    if width > 32768 || height > 32768.0 {
        return Err(invalid("progress figure exceeds 32768 pixels per side"));
    }
    let height = height as usize;
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/>",
        escape(&accessible_title(title, notes))
    );
    write_title_band(&mut svg, title, notes, width as f64, text);
    if let Some((key, (grid, _))) = &key {
        let mut key_svg =
            format!("<g class=\"figure-legend\" font-family=\"{FONT_FAMILY}\" fill=\"{TEXT}\">");
        let mut top = title_band;
        for line in key.title {
            top += note_size + 5.0;
            write!(
                key_svg,
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"{note_size}\" fill=\"{MUTED_TEXT}\">{}</text>",
                width as f64 / 2.0,
                top - 5.0,
                text.markup(line)
            )
            .unwrap();
        }
        crate::frame::draw_legend(
            &mut key_svg,
            key.entries,
            grid,
            width as f64,
            top + 2.0,
            None,
            text.legend,
        );
        key_svg.push_str("</g>");
        // The hatch entry of unavailable values needs the pattern in the figure itself: the
        // patterns of the cells are renamed when they are nested.
        if key_svg.contains("url(#missing)") {
            crate::chart::missing_pattern(&mut svg);
        }
        svg.push_str(&key_svg);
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
    // The footnotes stand above the count-note lines, which stay empty unless an item is omitted.
    let mut footer_text = String::new();
    crate::panels::write_count_lines(
        &mut footer_text,
        &footnote_lines,
        width as f64,
        height as f64 - count_lines as f64 * (note_size + crate::panels::COUNT_LINE_GAP),
        note_size,
    );
    crate::panels::write_count_lines(
        &mut footer_text,
        &count,
        width as f64,
        height as f64,
        note_size,
    );
    if !footer_text.is_empty() {
        write!(svg, "<g font-family=\"{FONT_FAMILY}\">{footer_text}</g>").unwrap();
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
