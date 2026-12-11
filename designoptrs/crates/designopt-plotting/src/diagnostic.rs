// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Labeled numerical diagnostics with explicit coordinates and counted missing data.

use crate::frame::{GlyphPaint, Handle, LegendEntry, Shape, glyph_svg, marker_svg, scatter_marker};
use crate::overlay::scaled_dash;
use crate::style::{MarkerShape, NEUTRAL_COLOR, darker_color, is_light_color};
use crate::{
    AxesOptions, Axis, AxisScale, Canvas, Decor, FigureOptions, FigureText, LinePattern, Result,
    SvgPlot, escape, invalid, invalid_xml_character,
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
    /// Draw separate points without connecting or sorting them, with the marker shape of the
    /// series index.
    Scatter,
    /// Draw separate points as [`SeriesStyle::Scatter`] does, with one given marker shape, such
    /// as [`MarkerShape::Cross`] for an initial design. A cross marks an exact position at its
    /// center, which a triangle does not.
    ScatterShape(MarkerShape),
    /// Draw both a curve and a marker at each finite record.
    LineAndMarkers(CoordinateOrder),
    /// Draw the records as a bar in the exact series color: a line 4 points wide with flat ends,
    /// for example an interval along an axis. A missing record breaks the bar.
    Bar,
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
        /// Finite x coordinate of the line.
        value: f64,
        /// Text drawn directly at the line.
        label: String,
        /// Red, green, and blue components.
        color: [u8; 3],
    },
    /// Horizontal line at a finite y coordinate.
    Horizontal {
        /// Finite y coordinate of the line.
        value: f64,
        /// Text drawn directly at the line.
        label: String,
        /// Red, green, and blue components.
        color: [u8; 3],
    },
}

/// Draw labeled curves, scatter samples, envelopes, and reference lines on shared axes.
///
/// The function takes plain records, not solver types, for metric comparisons and
/// caller-supplied sections; [`crate::surrogate_sections_svg`] builds the sections of a model.
/// Coordinates keep their supplied units and spacing. Missing records break curves and bands;
/// automatic x bounds keep finite coordinates even when their y values are missing. The counts
/// include series and band records once each; reference lines do not count.
///
/// The legend sits above the axes and wraps into rows; labels longer than 60 characters are
/// abbreviated, with their complete text in SVG titles. Series `i` uses marker shape `i mod 4`
/// (circle, square, diamond, triangle), all of equal area, so series also differ without color;
/// `i` counts only the series without a [`SeriesStyle::ScatterShape`], so a series with its own
/// shape does not shift the shapes of the series after it.
/// Series with more than 40 records drop their markers and use thinner lines; a dense curve that
/// shares its line style (solid or dashed) with another dense curve gets about eight staggered
/// markers, so the two differ without color. [`SeriesStyle::ScatterShape`] sets the marker shape of
/// a scatter series. Reference lines are dotted, drawn behind the data, and
/// labeled directly at the line. In a curve with an increasing x order, a record with a finite x
/// and a missing y is marked by an open triangle on the horizontal axis, a glyph that no series
/// uses; `AsProvided` curves and scatters can use such records as breaks.
/// `axes.equal_aspect == Some(true)` draws one screen scale on both axes, for geometry in one
/// physical unit such as ellipses or boundaries; `None` and `Some(false)` keep independent scales.
/// A data area that one scale makes narrower than the figure stands under the centered title, as
/// far as the axis margins allow.
///
/// `axes.x_scale` and `axes.y_scale` select the [`crate::AxisScale`]. On a logarithmic axis,
/// a series record or a band row whose value on that axis is zero or negative (for a band: its x,
/// or one of its bounds) has no position: it breaks the curve or splits the envelope, gets no
/// marker or gap mark, takes no part in the automatic range, counts in `skipped`, and is named in
/// the count note ("omitted as nonpositive on a log axis"). A record counts once: as nonfinite
/// when a value is not finite, else as nonpositive. Each symmetric logarithmic axis gets the note
/// "horizontal scale: linear up to t, logarithmic above" or the same for the vertical axis.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for invalid `figure` or `axes`, more than 64 labeled
/// layers, more records in total than `figure.max_points`, invalid labels, coordinates that violate
/// an ordering rule, band lower values above upper values, nonfinite reference coordinates, a
/// reference line at zero or below on a logarithmic axis, or a legend that leaves no room for the
/// data (increase the figure height or use a grid).
pub fn diagnostic_svg(
    series: &[Series2d],
    bands: &[Band2d],
    references: &[ReferenceLine],
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    diagnostic_svg_with_note(series, bands, references, figure, axes, "")
}

/// Draw a diagnostic as [`diagnostic_svg`] does, with a note centered below the plot.
///
/// `note` is text with the markup of `figure.interpreter`, at most 4096 bytes. It is drawn muted at
/// the legend size and wraps to the figure width after a "; " or ", " separator. An empty note
/// draws nothing. A note states a rule that the figure cannot show, such as what a requirement
/// space accepts.
///
/// # Errors
///
/// The errors of [`diagnostic_svg`], and [`crate::DesignOptError::InvalidInput`] for an invalid
/// note.
pub fn diagnostic_svg_with_note(
    series: &[Series2d],
    bands: &[Band2d],
    references: &[ReferenceLine],
    figure: &FigureOptions,
    axes: &AxesOptions,
    note: &str,
) -> Result<SvgPlot> {
    label_check(note)?;
    // `None` keeps independent scales, so no current figure changes. The shared-unit rule of the
    // spatial views would switch on one scale for figures whose axis labels share a unit.
    diagnostic_layout(
        series,
        bands,
        references,
        figure,
        axes,
        &DiagnosticExtras {
            equal_aspect: axes.equal_aspect.unwrap_or(false),
            axis_scales: true,
            note: axes.scale_notes().join("; "),
            footer: if note.is_empty() {
                String::new()
            } else {
                figure.text().markup(note)
            },
            ..DiagnosticExtras::default()
        },
    )
}

/// Plain lines drawn beneath the series of [`diagnostic_layout`], such as the contour layers of
/// [`crate::contour_overlay_svg`]. Their points set the automatic axis ranges, and they are not
/// counted in `plotted` or `skipped`.
pub(crate) struct LayerLines {
    /// Legend text; empty text gives no legend entry.
    pub(crate) label: String,
    /// Line color, drawn exactly, also in the legend key: a light color is not darkened, unlike
    /// the series lines, because a light background line is the caller's choice.
    pub(crate) color: [u8; 3],
    /// Stroke width in pixels, finite and positive.
    pub(crate) line_width: f64,
    /// Line pattern; dashes and dots scale with the stroke width.
    pub(crate) pattern: LinePattern,
    /// Finite polylines in data coordinates, each drawn as one connected line.
    pub(crate) polylines: Vec<Vec<[f64; 2]>>,
}

/// Layout choices of other plot functions that draw through [`diagnostic_layout`].
pub(crate) struct DiagnosticExtras {
    /// Lines drawn first in the data area, beneath the bands, reference lines, and series.
    /// Their legend entries come before the entries of the series.
    pub(crate) layers: Vec<LayerLines>,
    /// One screen scale on both axes, for geometry in one physical unit.
    pub(crate) equal_aspect: bool,
    /// Line width that replaces the density rule, for example for contour segments, which are
    /// many short records but few visible lines.
    pub(crate) line_width: Option<f64>,
    /// Text labels at data coordinates, drawn above the data on a white chip, in a color.
    pub(crate) labels: Vec<([f64; 2], String, [u8; 3])>,
    /// Plural noun of the counted records in the count note.
    pub(crate) items: &'static str,
    /// Count-note rule of the canvas ([`crate::frame::CountNote`]). With a known note, the figure
    /// writes that note in place of the record count, so a view can count its own items.
    pub(crate) count_note: crate::frame::CountNote,
    /// Mark records with a finite x and a nonfinite y below the axis ("value unavailable").
    pub(crate) gap_marks: bool,
    /// Name the gap marks in the legend (false when the figure explains them elsewhere).
    pub(crate) gap_legend: bool,
    /// Rectangles `[lower, upper]` without a finite value, drawn with a grey hatch.
    pub(crate) missing_cells: Vec<[[f64; 2]; 2]>,
    /// Fixed left margin in pixels, so that stacked panels align their vertical axes.
    pub(crate) left_margin: Option<f64>,
    /// Upper bound of the data-area height in pixels; the figure becomes shorter.
    pub(crate) max_data_height: Option<f64>,
    /// Integer ticks on the horizontal axis, for record or box numbers.
    pub(crate) integer_x: bool,
    /// Tick intervals of both axes in place of the density rule (see `Decor::tick_count`).
    pub(crate) tick_count: Option<usize>,
    /// Draw the horizontal tick labels (false for upper panels of a stack).
    pub(crate) x_tick_labels: bool,
    /// Escaped method note below the title.
    pub(crate) note: String,
    /// Escaped note below the plot, above the count note. Empty means no note.
    pub(crate) footer: String,
    /// Draw the markers of each line-and-markers series larger than those of the series after it,
    /// by half the base radius per later series, so the markers of series that coincide
    /// stay visible as nested shapes. The legend keys keep the base size.
    pub(crate) nested_markers: bool,
    /// Draw the axis scales of `AxesOptions::x_scale` and `y_scale` (true only for
    /// [`diagnostic_svg`]). False rejects a scale that is not linear (see `Decor::axis_scales`).
    pub(crate) axis_scales: bool,
}

impl Default for DiagnosticExtras {
    fn default() -> Self {
        Self {
            layers: Vec::new(),
            equal_aspect: false,
            line_width: None,
            labels: Vec::new(),
            items: "data points",
            count_note: crate::frame::CountNote::Drawn,
            gap_marks: true,
            gap_legend: true,
            missing_cells: Vec::new(),
            left_margin: None,
            max_data_height: None,
            integer_x: false,
            tick_count: None,
            x_tick_labels: true,
            note: String::new(),
            footer: String::new(),
            axis_scales: false,
            nested_markers: false,
        }
    }
}

/// Draw a diagnostic as [`diagnostic_svg`] does, with the layout choices of `extras`.
pub(crate) fn diagnostic_layout(
    series: &[Series2d],
    bands: &[Band2d],
    references: &[ReferenceLine],
    figure: &FigureOptions,
    axes: &AxesOptions,
    extras: &DiagnosticExtras,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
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
    if count > figure.max_points {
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
    // Only `diagnostic_svg` draws axis scales; for the other users of this layout, `Canvas::new`
    // rejects a scale that is not linear.
    let (x_scale, y_scale) = if extras.axis_scales {
        (axes.x_scale, axes.y_scale)
    } else {
        (AxisScale::Linear, AxisScale::Linear)
    };
    for r in references {
        let (value, scale) = match r {
            ReferenceLine::Vertical { value, .. } => (*value, x_scale),
            ReferenceLine::Horizontal { value, .. } => (*value, y_scale),
        };
        if scale.scaled(value).is_none() {
            return Err(invalid(
                "reference lines on a logarithmic axis need positive values",
            ));
        }
    }
    // The scaled positions of the checked reference lines.
    let at_x = |value: f64| x_scale.scaled(value).unwrap_or(value);
    let at_y = |value: f64| y_scale.scaled(value).unwrap_or(value);
    let shows_x = |value: f64| value.is_finite() && x_scale.scaled(value).is_some();
    // A band row with a zero or negative bound on a logarithmic vertical axis is omitted.
    let nonpositive_bound = |p: &[f64; 3]| {
        y_scale == AxisScale::Log && p[1..].iter().any(|b| b.is_finite() && *b <= 0.0)
    };
    let x = Axis::from_scaled_values(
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
            )
            .chain(layer_points(&extras.layers).map(|p| p[0])),
        axes.x_limits,
        x_scale,
    );
    // Vertical bounds use the records whose x the horizontal axis can show.
    let y = Axis::from_scaled_values(
        series
            .iter()
            .flat_map(|s| s.points.iter().filter(|p| shows_x(p[0])).map(|p| p[1]))
            .chain(bands.iter().flat_map(|b| {
                b.values
                    .iter()
                    .filter(|p| shows_x(p[0]) && !nonpositive_bound(p))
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
            )
            .chain(layer_points(&extras.layers).map(|p| p[1])),
        axes.y_limits,
        y_scale,
    );
    // Dense series drop their per-record markers and use thinner lines.
    let dense = |s: &Series2d| s.points.len() > 40;
    // A dense curve needs sparse markers only when another dense curve has its line style: a
    // solid and a dashed curve already differ without color, and a short reference line, such as
    // an identity line, does not make a single dense curve need them.
    let alike = |s: &Series2d| {
        extras.line_width.is_none()
            && series
                .iter()
                .filter(|other| !is_scatter(other) && dense(other) && other.dashed == s.dashed)
                .count()
                > 1
    };
    // Place of each series in the cycle of marker shapes: a series with its own shape takes none.
    let shape_index: Vec<usize> = series
        .iter()
        .scan(0usize, |next, s| {
            let index = *next;
            if !matches!(s.style, SeriesStyle::ScatterShape(_)) {
                *next += 1;
            }
            Some(index)
        })
        .collect();
    let marker_of = |index: usize, s: &Series2d| -> Option<Shape> {
        let index = shape_index[index];
        match s.style {
            SeriesStyle::Scatter | SeriesStyle::ScatterShape(_) => Some(Shape::of_series(index)),
            // Dense curves of one line style get sparse markers, about eight per curve, so they
            // differ without color.
            _ if dense(s) && alike(s) => Some(Shape::of_series(index)),
            SeriesStyle::Line(_) | SeriesStyle::Bar => None,
            SeriesStyle::LineAndMarkers(_) if dense(s) => None,
            SeriesStyle::LineAndMarkers(_) => Some(Shape::of_series(index)),
        }
    };
    // Light colors (cyan, yellow) keep at least 1.5 px, so they stay visible on white.
    let fixed_width = extras.line_width;
    let line_width = |s: &Series2d| -> f64 {
        let width = fixed_width.unwrap_or(if dense(s) {
            figure.text().dense_line_width()
        } else {
            figure.text().line_width()
        });
        if is_light_color(s.color) {
            width.max(1.5)
        } else {
            width
        }
    };
    // A bar is 4 points wide at the scale of the figure text.
    let bar_width = 4.0 * crate::style::PIXELS_PER_POINT * figure.text().scale;
    let mut legend = Vec::new();
    // Layer keys are at least one pixel wide, so a thin background line stays visible in the
    // legend; their dashes scale with the key width. They keep the exact layer color.
    for layer in extras.layers.iter().filter(|layer| !layer.label.is_empty()) {
        let width = layer.line_width.max(1.0);
        legend.push(legend_entry(
            &layer.label,
            Handle::ExactLine {
                color: layer.color,
                width,
                dash: scaled_dash(layer.pattern, width),
            },
            figure.text(),
        ));
    }
    for (index, s) in series.iter().enumerate() {
        if s.label.is_empty() {
            continue;
        }
        let handle = if let SeriesStyle::ScatterShape(shape) = s.style {
            Handle::Glyph {
                shape,
                paint: glyph_paint(shape, s.color),
            }
        } else if is_scatter(s) {
            Handle::Marker {
                color: s.color,
                shape: Shape::of_series(shape_index[index]),
            }
        } else if s.style == SeriesStyle::Bar {
            Handle::ExactLine {
                color: s.color,
                width: bar_width,
                dash: None,
            }
        } else {
            Handle::Line {
                color: s.color,
                width: line_width(s).max(1.6),
                dash: s.dashed.then_some(DASH),
                marker: marker_of(index, s),
                open: false,
            }
        };
        legend.push(legend_entry(&s.label, handle, figure.text()));
    }
    for b in bands.iter().filter(|b| !b.label.is_empty()) {
        legend.push(legend_entry(
            &b.label,
            Handle::Patch {
                fill: rgb(b.color),
                opacity: 0.2,
                stroke: None,
            },
            figure.text(),
        ));
    }
    // Reference lines carry direct labels at the line, not legend entries.
    // Each unavailable value keeps the color of its series; the legend names the series.
    let mut gaps: Vec<(f64, [u8; 3])> = Vec::new();
    let mut gap_texts: Vec<String> = Vec::new();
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
            // A value is unavailable at an x that the horizontal axis can show.
            let missing: Vec<f64> = s
                .points
                .iter()
                .filter(|p| shows_x(p[0]) && !p[1].is_finite())
                .map(|p| p[0])
                .collect();
            if missing.is_empty() {
                continue;
            }
            // Series of one color, such as the two bounds of an interval, get the grey mark of a
            // single series; distinct colors tell several series apart.
            let one_color = series.iter().all(|t| t.color == series[0].color);
            let color = if one_color { NEUTRAL_COLOR } else { s.color };
            let text = if series.len() > 1 && !s.label.is_empty() {
                format!("{}: value unavailable ({})", s.label, missing.len())
            } else {
                format!("value unavailable ({})", missing.len())
            };
            // Two unnamed series of one color, such as the bounds of one interval, share one
            // legend entry and one mark per record.
            if gap_texts.contains(&text) {
                continue;
            }
            if extras.gap_legend {
                legend.push(legend_entry(
                    &text,
                    Handle::Marker {
                        color,
                        shape: Shape::Gap,
                    },
                    figure.text(),
                ));
            }
            gap_texts.push(text);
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
        count_note: extras.count_note.clone(),
        left_margin: extras.left_margin,
        max_data_height: extras.max_data_height,
        integer_x: extras.integer_x,
        tick_count: extras.tick_count,
        x_tick_labels: extras.x_tick_labels,
        note: extras.note.clone(),
        reserved_note: (!extras.footer.is_empty()).then(|| extras.footer.clone()),
        axis_scales: extras.axis_scales,
        legend_columns: axes.legend_columns,
        // A data area narrowed by one screen scale stands under the centered title, legend, and
        // note, as far as the margins allow, not off center between unequal margins.
        center_under_title: extras.equal_aspect,
        ..Decor::default()
    };
    let mut canvas = Canvas::new(figure, axes, x, y, &decor)?;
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
    // Layers lie beneath everything else, one path per layer in its exact color, labeled by an
    // SVG title.
    for layer in &extras.layers {
        let mut path = String::new();
        for line in &layer.polylines {
            for (index, p) in line.iter().enumerate() {
                let (px, py) = canvas.point(p[0], p[1]);
                write!(
                    path,
                    "{}{px:.3},{py:.3}",
                    if index == 0 { 'M' } else { 'L' }
                )
                .unwrap();
            }
        }
        if path.is_empty() {
            continue;
        }
        write!(
            canvas.svg,
            "<path d=\"{path}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\"{} stroke-linejoin=\"round\">",
            rgb(layer.color),
            layer.line_width,
            scaled_dash(layer.pattern, layer.line_width)
                .map(|dash| format!(" stroke-dasharray=\"{dash}\""))
                .unwrap_or_default()
        )
        .unwrap();
        if !layer.label.is_empty() {
            write!(canvas.svg, "<title>{}</title>", escape(&layer.label)).unwrap();
        }
        canvas.svg.push_str("</path>");
    }
    // Reference lines lie behind the data, as dotted lines with a direct label.
    for r in references {
        let (p1, p2, color, label) = match r {
            ReferenceLine::Vertical {
                value,
                label,
                color,
            } => (
                canvas.screen(at_x(*value), y.low),
                canvas.screen(at_x(*value), y.high),
                *color,
                label,
            ),
            ReferenceLine::Horizontal {
                value,
                label,
                color,
            } => (
                canvas.screen(x.low, at_y(*value)),
                canvas.screen(x.high, at_y(*value)),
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
            figure.text().markup(label)
        )
        .unwrap();
    }
    let mut plotted = 0;
    // Finite records that a logarithmic axis cannot show.
    let mut nonpositive = 0;
    // Screen positions of all drawn records, so that labels can avoid them.
    let mut occupied: Vec<(f64, f64)> = Vec::new();
    for b in bands {
        let fill = rgb(b.color);
        let mut run = Vec::new();
        for p in &b.values {
            let finite = p.iter().all(|v| v.is_finite());
            let shown = finite
                && canvas.try_point(p[0], p[1]).is_some()
                && canvas.try_point(p[0], p[2]).is_some();
            if finite && !shown {
                nonpositive += 1;
            }
            if shown {
                run.push(*p);
                plotted += 1;
                // The band area counts as occupied, so reference labels avoid it.
                for fraction in [0.0, 0.25, 0.5, 0.75, 1.0] {
                    occupied.push(canvas.point(p[0], p[1] + (p[2] - p[1]) * fraction));
                }
            } else {
                draw_band(&mut canvas, &run, &fill);
                run.clear();
            }
        }
        draw_band(&mut canvas, &run, &fill);
    }
    for (index, s) in series.iter().enumerate() {
        // Light colors (cyan, yellow) draw their lines in a darker shade, for contrast on white.
        let stroke = rgb(crate::frame::line_color(s.color));
        let marker = marker_of(index, s);
        let (radius, opacity) = if is_scatter(s) {
            scatter_marker(s.points.len(), figure.text())
        } else if extras.nested_markers {
            let later = series[index + 1..]
                .iter()
                .filter(|other| matches!(other.style, SeriesStyle::LineAndMarkers(_)))
                .count();
            (3.6 * (1.0 + 0.5 * later as f64), 1.0)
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
            let finite = p.iter().all(|v| v.is_finite());
            let position = if finite {
                canvas.try_point(p[0], p[1])
            } else {
                None
            };
            let Some((px, py)) = position else {
                if finite {
                    nonpositive += 1;
                }
                if run.len() == 1 {
                    isolated.push(run[0]);
                }
                run.clear();
                connected = false;
                continue;
            };
            plotted += 1;
            occupied.push((px, py));
            if !is_scatter(s) {
                write!(path, "{}{px:.3},{py:.3}", if connected { 'L' } else { 'M' }).unwrap();
                connected = true;
                run.push((px, py));
            }
            if marker.is_some() {
                markers.push((px, py));
            }
        }
        if !path.is_empty() && s.style == SeriesStyle::Bar {
            write!(
                canvas.svg,
                "<path d=\"{path}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{bar_width:.2}\" stroke-linecap=\"butt\"/>",
                rgb(s.color)
            )
            .unwrap();
        } else if !path.is_empty() {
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
        let all_marked = marker.is_some() && !(dense(s) && !is_scatter(s));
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
            let every = if dense(s) && !is_scatter(s) {
                markers.len().div_ceil(8).max(1)
            } else {
                1
            };
            let offset = every * index / series.len().max(1);
            for (px, py) in markers.into_iter().skip(offset % every).step_by(every) {
                if let SeriesStyle::ScatterShape(glyph) = s.style {
                    let paint = GlyphPaint {
                        opacity,
                        ..glyph_paint(glyph, s.color)
                    };
                    glyph_svg(&mut canvas.svg, glyph, px, py, radius, paint);
                } else {
                    marker_svg(&mut canvas.svg, shape, px, py, radius, s.color, opacity);
                }
            }
        }
    }
    // Direct labels of reference lines lie where the fewest records are, with a halo. Each
    // candidate place is a box of the label size; the place with the fewest records wins.
    // Direct labels take the general text size.
    let size = canvas.text.text;
    let crowding = |x0: f64, y0: f64, anchor: &str, text: &str| {
        let width = crate::fonts::text_width(text, size);
        let left = match anchor {
            "end" => x0 - width,
            "middle" => x0 - width / 2.0,
            _ => x0,
        };
        occupied
            .iter()
            .filter(|(px, py)| {
                *px >= left - 4.0
                    && *px <= left + width + 4.0
                    && *py >= y0 - (size + 2.0)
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
                let (px, _) = canvas.screen(at_x(*value), y.high);
                (
                    vec![
                        (px + 5.0, top_edge + 3.0 + size, "start"),
                        (px - 5.0, top_edge + 3.0 + size, "end"),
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
                let (_, py) = canvas.screen(x.high, at_y(*value));
                (
                    vec![
                        (right_edge - 6.0, py - 6.0, "end"),
                        (left_edge + 6.0, py - 6.0, "start"),
                        (right_edge - 6.0, py + 3.0 + size, "end"),
                        (left_edge + 6.0, py + 3.0 + size, "start"),
                        ((left_edge + right_edge) / 2.0, py - 6.0, "middle"),
                        ((left_edge + right_edge) / 2.0, py + 3.0 + size, "middle"),
                    ],
                    label,
                    color,
                )
            }
        };
        if label.is_empty() {
            continue;
        }
        let text = figure.text().markup(label);
        let best = candidates
            .iter()
            .min_by_key(|(px, py, anchor)| crowding(*px, *py, anchor, &text))
            .expect("candidate places exist");
        halo_text(&mut canvas.svg, best.0, best.1, best.2, &text, *color, size);
    }
    for (point, text, color) in &extras.labels {
        let (px, py) = canvas.point(point[0], point[1]);
        label_chip(
            &mut canvas.svg,
            px,
            py,
            &figure.text().markup(text),
            *color,
            size,
        );
    }
    // Unavailable values are marked on the horizontal axis, outside the data area, so the
    // marker cannot be read as a value.
    if !gaps.is_empty() {
        canvas.svg.push_str("</g>");
        let axis_y = canvas.top + canvas.height + 5.0;
        for (gap, color) in gaps {
            let (px, _) = canvas.screen(at_x(gap), y.low);
            if px >= canvas.left - 0.5 && px <= canvas.left + canvas.width + 0.5 {
                marker_svg(&mut canvas.svg, Shape::Gap, px, axis_y, 4.5, color, 1.0);
            }
        }
        canvas.svg.push_str("<g>");
    }
    if !extras.footer.is_empty() {
        canvas.note_above_count(&extras.footer);
    }
    if let crate::frame::CountNote::Known(note) = &extras.count_note {
        return Ok(canvas.finish_with_note(note, plotted, count - plotted));
    }
    Ok(canvas.finish_scaled(plotted, count - plotted - nonpositive, nonpositive))
}

/// Return every point of every polyline of `layers`, in drawing order.
fn layer_points(layers: &[LayerLines]) -> impl Iterator<Item = [f64; 2]> + '_ {
    layers
        .iter()
        .flat_map(|layer| layer.polylines.iter().flatten().copied())
}

/// Draw text with a white halo at screen coordinates, in a darker shade of `color`.
/// `text` is escaped markup; `size` is the font size in pixels (the general text size of the
/// figure).
pub(crate) fn halo_text(
    svg: &mut String,
    x: f64,
    y: f64,
    anchor: &str,
    text: &str,
    color: [u8; 3],
    size: f64,
) {
    write!(
        svg,
        "<text x=\"{x:.2}\" y=\"{y:.2}\" text-anchor=\"{anchor}\" font-size=\"{size}\" fill=\"{}\" stroke=\"#ffffff\" stroke-width=\"3\" stroke-linejoin=\"round\" paint-order=\"stroke\">{text}</text>",
        rgb(if is_light_color(color) {
            crate::style::darker_color(color, 0.6)
        } else {
            color
        })
    )
    .unwrap();
}

/// Draw text centered on a screen point over an opaque white chip (a small rounded box), in a
/// darker shade of `color` for light colors. The chip hides the line under the text, so a line
/// does not show between the characters, as it would with a halo around the glyphs only.
/// `text` is escaped markup; `size` is the font size in pixels.
pub(crate) fn label_chip(svg: &mut String, x: f64, y: f64, text: &str, color: [u8; 3], size: f64) {
    let width = crate::fonts::text_width(text, size) + 6.0;
    let height = size + 3.0;
    write!(
        svg,
        "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{width:.2}\" height=\"{height:.2}\" rx=\"3\" fill=\"#ffffff\" fill-opacity=\"0.92\"/>",
        x - width / 2.0,
        y - height / 2.0,
    )
    .unwrap();
    centered_label(svg, x, y, text, color, size);
}

/// Draw text centered on a screen point without a chip or a halo, in a darker shade of `color`
/// (channels scaled by 0.6) for light colors. `text` is escaped markup; `size` is the font size
/// in pixels. The baseline sits 0.35 font sizes below `y`, so the text is centered vertically.
pub(crate) fn centered_label(
    svg: &mut String,
    x: f64,
    y: f64,
    text: &str,
    color: [u8; 3],
    size: f64,
) {
    write!(
        svg,
        "<text x=\"{x:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"{size}\" fill=\"{}\">{text}</text>",
        y + size * 0.35,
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

/// Build one legend entry with the markup of `text`. Labels longer than 60 characters are
/// abbreviated with an ellipsis and drawn literally, so a cut never splits a mathematics span;
/// the SVG title keeps the complete text.
/// Return whether a series draws separate points.
fn is_scatter(s: &Series2d) -> bool {
    matches!(s.style, SeriesStyle::Scatter | SeriesStyle::ScatterShape(_))
}

/// Return the paint of a [`SeriesStyle::ScatterShape`] glyph in `color`: a 1.6-pixel stroke for a
/// plus or cross, else a fill with the darker outline that a light color gets ([`marker_svg`]).
fn glyph_paint(shape: MarkerShape, color: [u8; 3]) -> GlyphPaint {
    if shape.is_stroke() {
        GlyphPaint {
            fill: None,
            edge: Some((color, 1.6)),
            opacity: 1.0,
        }
    } else {
        GlyphPaint {
            fill: Some(color),
            edge: is_light_color(color).then(|| (darker_color(color, 0.6), 0.8)),
            opacity: 1.0,
        }
    }
}

fn legend_entry(label: &str, handle: Handle, text: FigureText) -> LegendEntry {
    let text = if label.chars().count() > 60 {
        format!(
            "<title>{}</title>{}…",
            escape(label),
            escape(&label.chars().take(59).collect::<String>())
        )
    } else {
        text.markup(label)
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
        "<path d=\"{path}Z\" fill=\"{fill}\" fill-opacity=\"0.2\"/>"
    )
    .unwrap();
}
