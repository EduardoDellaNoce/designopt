// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Labeled numerical diagnostics with explicit coordinates and counted missing data.

use crate::frame::{Handle, LegendEntry, Shape, marker_svg, scatter_marker};
use crate::style::{NEUTRAL_COLOR, is_light_color};
use crate::{
    Axis, Canvas, Decor, PlotOptions, Result, SvgPlot, escape, invalid, invalid_xml_character,
};
use std::fmt::Write;

/// Connection rule for a numerical curve. No rule sorts or renumbers samples.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CoordinateOrder {
    /// Preserve input order, including reversals. Useful for purity/measure trajectories.
    #[default]
    AsProvided,
    /// Require strictly increasing finite x coordinates, including missing-y records.
    StrictlyIncreasing,
    /// Permit repeated finite x coordinates, but reject decreasing coordinates.
    Nondecreasing,
}

/// Drawing method for one labeled numerical series.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeriesStyle {
    /// Connect finite consecutive records. Missing records break the line.
    Line(CoordinateOrder),
    /// Draw separate points without connecting or sorting them.
    Scatter,
    /// Draw both a curve and a marker at each finite record.
    LineAndMarkers(CoordinateOrder),
}

/// One numerical series with explicit coordinates, category color, and legend text.
#[derive(Clone, Debug)]
pub struct Series2d {
    /// Legend label. Empty text suppresses this legend entry.
    pub label: String,
    /// Numerical [x, y] records. Nonfinite required values are omitted and counted.
    pub points: Vec<[f64; 2]>,
    /// Red, green, and blue components.
    pub color: [u8; 3],
    /// Scatter or connected curve, with an explicit ordering policy.
    pub style: SeriesStyle,
    /// Draw the connecting line dashed. Use it for a "before" or alternative state; solid lines
    /// show the main or "after" state. Scatter series ignore it.
    pub dashed: bool,
}

/// A shaded numerical envelope. Bounds are supplied values, without probability interpretation.
#[derive(Clone, Debug)]
pub struct Band2d {
    /// Legend label, or empty text to suppress its entry.
    pub label: String,
    /// [x, lower, upper] records. Finite lower bounds must not exceed finite upper bounds.
    pub values: Vec<[f64; 3]>,
    /// Fill and outline color. Fill opacity is 0.2.
    pub color: [u8; 3],
    /// Finite-coordinate ordering policy. Missing rows split the envelope.
    pub order: CoordinateOrder,
}

/// A labeled reference line, such as a phase transition or target response.
#[derive(Clone, Debug)]
pub enum ReferenceLine {
    /// Vertical line at a finite x coordinate.
    Vertical {
        value: f64,
        label: String,
        color: [u8; 3],
    },
    /// Horizontal line at a finite y coordinate.
    Horizontal {
        value: f64,
        label: String,
        color: [u8; 3],
    },
}

/// Draw labeled curves, scatter samples, envelopes, and reference lines on shared linear axes.
/// The legend sits above the axes and wraps into rows. Series `i` uses marker shape `i mod 4`
/// (circle, square, diamond, triangle), all of equal area, so series also differ without color.
/// Series with more than 40 records drop their markers and use thinner lines.
/// Reference lines are dotted, drawn behind the data, and labeled directly at the line.
/// Several dense curves get about eight staggered markers each, so they differ without color.
/// In a curve with an increasing x order, a record with a finite x and a missing y is marked by a
/// triangle on the horizontal axis. `AsProvided` curves and scatters can use such records as breaks.
/// The combined input record count must fit `max_points`; at most 64 labeled layers are accepted.
/// Automatic x bounds retain finite coordinates even when their y values are missing.
/// Missing records break curves and bands. Counts include series and band records once each.
/// Reference lines do not count as samples. Coordinates retain supplied units and actual spacing.
/// This route supports metric comparisons and surrogate sections without depending on solver types.
/// Legend labels longer than 60 characters are abbreviated, with their complete text in SVG titles.
/// A legend that leaves no room for the data returns an error: increase the figure height or use a grid.
pub fn diagnostic_svg(
    series: &[Series2d],
    bands: &[Band2d],
    references: &[ReferenceLine],
    options: &PlotOptions,
) -> Result<SvgPlot> {
    diagnostic_layout(
        series,
        bands,
        references,
        options,
        &DiagnosticExtras::default(),
    )
}

/// Layout choices of other plot functions that draw through [`diagnostic_layout`].
pub(crate) struct DiagnosticExtras {
    /// One screen scale on both axes, for geometry in one physical unit.
    pub(crate) equal_aspect: bool,
    /// Line width that replaces the density rule, for example for contour segments, which are
    /// many short records but few visible lines.
    pub(crate) line_width: Option<f64>,
    /// Text labels at data coordinates, drawn above the data with a white halo, in a color.
    pub(crate) labels: Vec<([f64; 2], String, [u8; 3])>,
    /// Plural noun of the counted records in the count note.
    pub(crate) items: &'static str,
    /// Mark records with a finite x and a nonfinite y below the axis ("value unavailable").
    pub(crate) gap_marks: bool,
    /// Rectangles `[lower, upper]` without a finite value, drawn with a grey hatch.
    pub(crate) missing_cells: Vec<[[f64; 2]; 2]>,
}

impl Default for DiagnosticExtras {
    fn default() -> Self {
        Self {
            equal_aspect: false,
            line_width: None,
            labels: Vec::new(),
            items: "records",
            gap_marks: true,
            missing_cells: Vec::new(),
        }
    }
}

/// Draw a diagnostic as [`diagnostic_svg`] does, with the layout choices of `extras`.
pub(crate) fn diagnostic_layout(
    series: &[Series2d],
    bands: &[Band2d],
    references: &[ReferenceLine],
    options: &PlotOptions,
    extras: &DiagnosticExtras,
) -> Result<SvgPlot> {
    options.validate()?;
    let layers = series
        .len()
        .checked_add(bands.len())
        .and_then(|n| n.checked_add(references.len()))
        .ok_or_else(|| invalid("diagnostic layer count overflow"))?;
    if layers > 64 {
        return Err(invalid("diagnostic plot exceeds 64 layers"));
    }
    let mut count = 0usize;
    for s in series {
        label_check(&s.label)?;
        count = count
            .checked_add(s.points.len())
            .ok_or_else(|| invalid("diagnostic item count overflow"))?;
        if let SeriesStyle::Line(order) | SeriesStyle::LineAndMarkers(order) = s.style {
            check_order(s.points.iter().map(|p| p[0]), order)?;
        }
    }
    for b in bands {
        label_check(&b.label)?;
        count = count
            .checked_add(b.values.len())
            .ok_or_else(|| invalid("diagnostic item count overflow"))?;
        check_order(b.values.iter().map(|p| p[0]), b.order)?;
        if b.values
            .iter()
            .any(|p| p[1].is_finite() && p[2].is_finite() && p[1] > p[2])
        {
            return Err(invalid("band lower values exceed upper values"));
        }
    }
    if count > options.max_points {
        return Err(invalid("diagnostic records exceed point limit"));
    }
    for r in references {
        let (value, label) = match r {
            ReferenceLine::Vertical { value, label, .. }
            | ReferenceLine::Horizontal { value, label, .. } => (value, label),
        };
        label_check(label)?;
        if !value.is_finite() {
            return Err(invalid("reference coordinates must be finite"));
        }
    }
    let x = Axis::from_values(
        series
            .iter()
            .flat_map(|s| s.points.iter().map(|p| p[0]))
            .chain(bands.iter().flat_map(|s| s.values.iter().map(|p| p[0])))
            .chain(references.iter().filter_map(|r| {
                if let ReferenceLine::Vertical { value, .. } = r {
                    Some(*value)
                } else {
                    None
                }
            }))
            .chain(
                extras
                    .missing_cells
                    .iter()
                    .flat_map(|cell| [cell[0][0], cell[1][0]]),
            ),
        options.x_limits,
    );
    let y = Axis::from_values(
        series
            .iter()
            .flat_map(|s| s.points.iter().filter(|p| p[0].is_finite()).map(|p| p[1]))
            .chain(bands.iter().flat_map(|b| {
                b.values
                    .iter()
                    .filter(|p| p[0].is_finite())
                    .flat_map(|p| [p[1], p[2]])
            }))
            .chain(references.iter().filter_map(|r| {
                if let ReferenceLine::Horizontal { value, .. } = r {
                    Some(*value)
                } else {
                    None
                }
            }))
            .chain(
                extras
                    .missing_cells
                    .iter()
                    .flat_map(|cell| [cell[0][1], cell[1][1]]),
            ),
        options.y_limits,
    );
    // Dense series drop their per-record markers and use thinner lines.
    let dense = |s: &Series2d| s.points.len() > 40;
    let several = series
        .iter()
        .filter(|s| !matches!(s.style, SeriesStyle::Scatter))
        .count()
        > 1
        && extras.line_width.is_none();
    let marker_of = |index: usize, s: &Series2d| -> Option<Shape> {
        match s.style {
            SeriesStyle::Scatter => Some(Shape::of_series(index)),
            // Several dense curves get sparse markers, about eight per curve, so they differ
            // without color. A single dense curve needs none.
            _ if dense(s) && several => Some(Shape::of_series(index)),
            SeriesStyle::Line(_) => None,
            SeriesStyle::LineAndMarkers(_) if dense(s) => None,
            SeriesStyle::LineAndMarkers(_) => Some(Shape::of_series(index)),
        }
    };
    // Light colors (cyan, yellow) keep at least 1.5 px, so they stay visible on white.
    let fixed_width = extras.line_width;
    let line_width = |s: &Series2d| -> f64 {
        let width = fixed_width.unwrap_or(if dense(s) { 1.1 } else { 1.8 });
        if is_light_color(s.color) {
            width.max(1.5)
        } else {
            width
        }
    };
    let mut legend = Vec::new();
    for (index, s) in series.iter().enumerate() {
        if s.label.is_empty() {
            continue;
        }
        let handle = if matches!(s.style, SeriesStyle::Scatter) {
            Handle::Marker {
                color: s.color,
                shape: Shape::of_series(index),
            }
        } else {
            Handle::Line {
                color: s.color,
                width: line_width(s).max(1.6),
                dash: s.dashed.then_some(DASH),
                marker: marker_of(index, s),
            }
        };
        legend.push(legend_entry(&s.label, handle));
    }
    for b in bands.iter().filter(|b| !b.label.is_empty()) {
        legend.push(legend_entry(
            &b.label,
            Handle::Patch {
                fill: rgb(b.color),
                opacity: 0.2,
                stroke: None,
            },
        ));
    }
    // Reference lines carry direct labels at the line, not legend entries.
    // Each unavailable value keeps the color of its series; the legend names the series.
    let mut gaps: Vec<(f64, [u8; 3])> = Vec::new();
    if extras.gap_marks {
        for s in series {
            // Only ordered curves mark gaps. An `AsProvided` curve or a scatter may use a
            // missing record as a line break, for example between drawn shapes.
            let ordered = matches!(
                s.style,
                SeriesStyle::Line(
                    CoordinateOrder::StrictlyIncreasing | CoordinateOrder::Nondecreasing
                ) | SeriesStyle::LineAndMarkers(
                    CoordinateOrder::StrictlyIncreasing | CoordinateOrder::Nondecreasing
                )
            );
            if !ordered {
                continue;
            }
            let missing: Vec<f64> = s
                .points
                .iter()
                .filter(|p| p[0].is_finite() && !p[1].is_finite())
                .map(|p| p[0])
                .collect();
            if missing.is_empty() {
                continue;
            }
            let color = if series.len() > 1 {
                s.color
            } else {
                NEUTRAL_COLOR
            };
            let text = if series.len() > 1 && !s.label.is_empty() {
                format!("{}: value unavailable ({})", s.label, missing.len())
            } else {
                format!("value unavailable ({})", missing.len())
            };
            legend.push(legend_entry(
                &text,
                Handle::Marker {
                    color,
                    shape: Shape::Triangle,
                },
            ));
            gaps.extend(missing.into_iter().map(|x| (x, color)));
        }
    }
    if !extras.missing_cells.is_empty() {
        let count = extras.missing_cells.len();
        legend.push(LegendEntry {
            text: format!(
                "no finite value ({count} {})",
                if count == 1 { "cell" } else { "cells" }
            ),
            handle: Handle::Patch {
                fill: "url(#missing)".into(),
                opacity: 1.0,
                stroke: Some(crate::style::PHASE_COLOR),
            },
        });
    }
    let decor = Decor {
        legend,
        equal_aspect: extras.equal_aspect,
        items: extras.items,
        ..Decor::default()
    };
    let mut canvas = Canvas::new(options, x, y, &decor)?;
    let (x, y) = (canvas.x, canvas.y);
    // Cells without a finite value get the grey hatch of the heatmaps, behind everything else.
    if !extras.missing_cells.is_empty() {
        crate::chart::missing_pattern(&mut canvas.svg);
        let mut cells = String::new();
        for [low, high] in &extras.missing_cells {
            let (left, bottom) = canvas.point(low[0], low[1]);
            let (right, top) = canvas.point(high[0], high[1]);
            write!(
                cells,
                "M{left:.3},{bottom:.3}H{right:.3}V{top:.3}H{left:.3}Z"
            )
            .unwrap();
        }
        write!(
            canvas.svg,
            "<path d=\"{cells}\" fill=\"url(#missing)\" fill-opacity=\"0.6\" stroke=\"none\"/>"
        )
        .unwrap();
    }
    // Reference lines lie behind the data, as dotted lines with a direct label.
    for r in references {
        let (p1, p2, color, label) = match r {
            ReferenceLine::Vertical {
                value,
                label,
                color,
            } => (
                canvas.point(*value, y.low),
                canvas.point(*value, y.high),
                *color,
                label,
            ),
            ReferenceLine::Horizontal {
                value,
                label,
                color,
            } => (
                canvas.point(x.low, *value),
                canvas.point(x.high, *value),
                *color,
                label,
            ),
        };
        write!(
            canvas.svg,
            "<path d=\"M{:.3},{:.3}L{:.3},{:.3}\" stroke=\"{}\" stroke-width=\"1.4\" stroke-dasharray=\"{DOT}\" stroke-linecap=\"round\"><title>{}</title></path>",
            p1.0,
            p1.1,
            p2.0,
            p2.1,
            rgb(color),
            escape(label)
        )
        .unwrap();
    }
    let mut plotted = 0;
    // Screen positions of all drawn records, so that labels can avoid them.
    let mut occupied: Vec<(f64, f64)> = Vec::new();
    for b in bands {
        let fill = rgb(b.color);
        let mut run = Vec::new();
        for p in &b.values {
            if p.iter().all(|v| v.is_finite()) {
                run.push(*p);
                plotted += 1;
            } else {
                draw_band(&mut canvas, &run, &fill);
                run.clear();
            }
        }
        draw_band(&mut canvas, &run, &fill);
    }
    for (index, s) in series.iter().enumerate() {
        let stroke = rgb(s.color);
        let marker = marker_of(index, s);
        let (radius, opacity) = if matches!(s.style, SeriesStyle::Scatter) {
            scatter_marker(s.points.len())
        } else {
            (3.6, 1.0)
        };
        let mut path = String::new();
        let mut markers = Vec::new();
        let mut connected = false;
        // A finite record between two breaks has no segment; without its own marker it would
        // not show. Such records always get a small marker.
        let mut run: Vec<(f64, f64)> = Vec::new();
        let mut isolated = Vec::new();
        for p in &s.points {
            if p.iter().any(|v| !v.is_finite()) {
                if run.len() == 1 {
                    isolated.push(run[0]);
                }
                run.clear();
                connected = false;
                continue;
            }
            plotted += 1;
            let (px, py) = canvas.point(p[0], p[1]);
            occupied.push((px, py));
            if !matches!(s.style, SeriesStyle::Scatter) {
                write!(path, "{}{px:.3},{py:.3}", if connected { 'L' } else { 'M' }).unwrap();
                connected = true;
                run.push((px, py));
            }
            if marker.is_some() {
                markers.push((px, py));
            }
        }
        if !path.is_empty() {
            write!(
                canvas.svg,
                "<path d=\"{path}\" fill=\"none\" stroke=\"{stroke}\" stroke-width=\"{}\" stroke-linejoin=\"round\"{}/>",
                line_width(s),
                if s.dashed {
                    format!(" stroke-dasharray=\"{DASH}\"")
                } else {
                    String::new()
                }
            )
            .unwrap();
        }
        if run.len() == 1 {
            isolated.push(run[0]);
        }
        let all_marked =
            marker.is_some() && !(dense(s) && !matches!(s.style, SeriesStyle::Scatter));
        if !all_marked {
            for &(px, py) in &isolated {
                marker_svg(
                    &mut canvas.svg,
                    marker.unwrap_or(Shape::Circle),
                    px,
                    py,
                    2.4,
                    s.color,
                    1.0,
                );
            }
        }
        if let Some(shape) = marker {
            // Dense curves show every k-th marker, staggered between curves.
            let every = if dense(s) && !matches!(s.style, SeriesStyle::Scatter) {
                markers.len().div_ceil(8).max(1)
            } else {
                1
            };
            let offset = every * index / series.len().max(1);
            for (px, py) in markers.into_iter().skip(offset % every).step_by(every) {
                marker_svg(&mut canvas.svg, shape, px, py, radius, s.color, opacity);
            }
        }
    }
    // Direct labels of reference lines lie where the fewest records are, with a halo. Each
    // candidate place is a box of the label size; the place with the fewest records wins.
    let crowding = |x0: f64, y0: f64, anchor: &str, text: &str| {
        let width = crate::frame::text_width(text, 12.0);
        let left = match anchor {
            "end" => x0 - width,
            _ => x0,
        };
        occupied
            .iter()
            .filter(|(px, py)| {
                *px >= left - 4.0
                    && *px <= left + width + 4.0
                    && *py >= y0 - 14.0
                    && *py <= y0 + 5.0
            })
            .count()
    };
    let (left_edge, right_edge) = (canvas.left, canvas.left + canvas.width);
    let (top_edge, bottom_edge) = (canvas.top, canvas.top + canvas.height);
    for r in references {
        let (candidates, label, color) = match r {
            ReferenceLine::Vertical {
                value,
                label,
                color,
            } => {
                let (px, _) = canvas.point(*value, y.high);
                (
                    vec![
                        (px + 5.0, top_edge + 15.0, "start"),
                        (px - 5.0, top_edge + 15.0, "end"),
                        (px + 5.0, bottom_edge - 8.0, "start"),
                        (px - 5.0, bottom_edge - 8.0, "end"),
                    ],
                    label,
                    color,
                )
            }
            ReferenceLine::Horizontal {
                value,
                label,
                color,
            } => {
                let (_, py) = canvas.point(x.high, *value);
                (
                    vec![
                        (right_edge - 6.0, py - 6.0, "end"),
                        (left_edge + 6.0, py - 6.0, "start"),
                        (right_edge - 6.0, py + 15.0, "end"),
                        (left_edge + 6.0, py + 15.0, "start"),
                    ],
                    label,
                    color,
                )
            }
        };
        if label.is_empty() {
            continue;
        }
        let text = escape(label);
        let best = candidates
            .iter()
            .min_by_key(|(px, py, anchor)| crowding(*px, *py, anchor, &text))
            .expect("four candidate places");
        halo_text(&mut canvas.svg, best.0, best.1, best.2, &text, *color);
    }
    for (point, text, color) in &extras.labels {
        let (px, py) = canvas.point(point[0], point[1]);
        halo_text(
            &mut canvas.svg,
            px,
            py + 4.0,
            "middle",
            &escape(text),
            *color,
        );
    }
    // Unavailable values are marked on the horizontal axis, outside the data area, so the
    // marker cannot be read as a value.
    if !gaps.is_empty() {
        canvas.svg.push_str("</g>");
        let axis_y = canvas.top + canvas.height + 5.0;
        for (gap, color) in gaps {
            let (px, _) = canvas.point(gap, y.low);
            if px >= canvas.left - 0.5 && px <= canvas.left + canvas.width + 0.5 {
                marker_svg(
                    &mut canvas.svg,
                    Shape::Triangle,
                    px,
                    axis_y,
                    4.5,
                    color,
                    1.0,
                );
            }
        }
        canvas.svg.push_str("<g>");
    }
    Ok(canvas.finish(plotted, count - plotted))
}

/// Draw text with a white halo at screen coordinates, in a darker shade of `color`.
/// `text` is escaped markup.
pub(crate) fn halo_text(
    svg: &mut String,
    x: f64,
    y: f64,
    anchor: &str,
    text: &str,
    color: [u8; 3],
) {
    write!(
        svg,
        "<text x=\"{x:.2}\" y=\"{y:.2}\" text-anchor=\"{anchor}\" font-size=\"12\" fill=\"{}\" stroke=\"#ffffff\" stroke-width=\"3\" stroke-linejoin=\"round\" paint-order=\"stroke\">{text}</text>",
        rgb(if is_light_color(color) {
            crate::style::darker_color(color, 0.6)
        } else {
            color
        })
    )
    .unwrap();
}

/// Dash pattern of dashed series: the "before" or alternative state.
const DASH: &str = "7 4";
/// Dot pattern of reference lines.
const DOT: &str = "1.5 3.5";

/// Build one legend entry. Labels longer than 60 characters are abbreviated with an ellipsis;
/// the SVG title keeps the complete text.
fn legend_entry(label: &str, handle: Handle) -> LegendEntry {
    let text = if label.chars().count() > 60 {
        format!(
            "<title>{}</title>{}…",
            escape(label),
            escape(&label.chars().take(59).collect::<String>())
        )
    } else {
        escape(label)
    };
    LegendEntry { text, handle }
}

/// Validate a label before embedding it into XML.
pub(crate) fn label_check(label: &str) -> Result<()> {
    if label.len() > 4096 || label.chars().any(invalid_xml_character) {
        return Err(invalid(
            "diagnostic label exceeds text limit or contains invalid XML characters",
        ));
    }
    Ok(())
}

/// Check finite x coordinates without sorting or dropping missing-y records.
pub(crate) fn check_order(values: impl Iterator<Item = f64>, order: CoordinateOrder) -> Result<()> {
    let mut previous = None;
    for x in values.filter(|v| v.is_finite()) {
        if previous.is_some_and(|p| match order {
            CoordinateOrder::AsProvided => false,
            CoordinateOrder::StrictlyIncreasing => x <= p,
            CoordinateOrder::Nondecreasing => x < p,
        }) {
            return Err(invalid(
                "series coordinates violate the selected ordering rule",
            ));
        }
        previous = Some(x);
    }
    Ok(())
}

/// Format three bytes as a CSS hexadecimal color.
pub(crate) fn rgb([r, g, b]: [u8; 3]) -> String {
    format!("#{r:02x}{g:02x}{b:02x}")
}

/// Close one contiguous envelope, traversing its lower edge then its upper edge backwards.
fn draw_band(canvas: &mut Canvas, run: &[[f64; 3]], fill: &str) {
    if run.is_empty() {
        return;
    }
    let mut path = String::new();
    for (i, p) in run.iter().enumerate() {
        let (x, y) = canvas.point(p[0], p[1]);
        write!(path, "{}{x:.3},{y:.3}", if i == 0 { 'M' } else { 'L' }).unwrap();
    }
    for p in run.iter().rev() {
        let (x, y) = canvas.point(p[0], p[2]);
        write!(path, "L{x:.3},{y:.3}").unwrap();
    }
    write!(
        canvas.svg,
        "<path d=\"{path}Z\" fill=\"{fill}\" fill-opacity=\"0.2\" stroke=\"{fill}\" stroke-opacity=\"0.35\" stroke-width=\"0.6\"/>"
    )
    .unwrap();
}
