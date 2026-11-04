// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Labeled numerical diagnostics with explicit coordinates and counted missing data.

use crate::{Axis, Canvas, PlotOptions, Result, SvgPlot, escape, invalid, invalid_xml_character};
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
/// The combined input record count must fit `max_points`; at most 64 labeled layers are accepted.
/// Automatic x bounds retain finite coordinates even when their y values are missing.
/// Missing records break curves and bands. Counts include series and band records once each.
/// Reference lines do not count as samples. Coordinates retain supplied units and actual spacing.
/// This route supports metric comparisons and surrogate sections without depending on solver types.
/// Long legend labels are abbreviated, with their complete text in SVG titles.
/// Increase figure height or use a figure grid if the legend cannot fit.
pub fn diagnostic_svg(
    series: &[Series2d],
    bands: &[Band2d],
    references: &[ReferenceLine],
    options: &PlotOptions,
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
            })),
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
            })),
        options.y_limits,
    );
    let mut canvas = Canvas::new(options, x, y);
    let mut plotted = 0;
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
    for s in series {
        let stroke = rgb(s.color);
        let mut path = String::new();
        let mut connected = false;
        for p in &s.points {
            if p.iter().any(|v| !v.is_finite()) {
                connected = false;
                continue;
            }
            plotted += 1;
            let (px, py) = canvas.point(p[0], p[1]);
            if !matches!(s.style, SeriesStyle::Scatter) {
                write!(path, "{}{px:.3},{py:.3}", if connected { 'L' } else { 'M' }).unwrap();
                connected = true;
            }
            if !matches!(s.style, SeriesStyle::Line(_)) {
                write!(
                    canvas.svg,
                    "<circle cx=\"{px:.3}\" cy=\"{py:.3}\" r=\"3\" fill=\"{stroke}\"/>"
                )
                .unwrap();
            }
        }
        if !path.is_empty() {
            write!(
                canvas.svg,
                "<path d=\"{path}\" fill=\"none\" stroke=\"{stroke}\" stroke-width=\"2\"/>"
            )
            .unwrap();
        }
    }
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
        write!(canvas.svg,"<path d=\"M{:.3},{:.3}L{:.3},{:.3}\" stroke=\"{}\" stroke-dasharray=\"5 4\"><title>{}</title></path>",p1.0,p1.1,p2.0,p2.1,rgb(color),escape(label)).unwrap();
    }
    let labels = series
        .iter()
        .map(|s| (&s.label, s.color))
        .chain(bands.iter().map(|s| (&s.label, s.color)))
        .chain(references.iter().map(|r| match r {
            ReferenceLine::Vertical { label, color, .. }
            | ReferenceLine::Horizontal { label, color, .. } => (label, *color),
        }));
    // Place a bounded, wrapped legend inside the figure, outside the data clip.
    canvas.svg.push_str("</g><g>");
    let mut legend_x = 95.0;
    let mut legend_y = 70.0;
    for (label, color) in labels.filter(|(label, _)| !label.is_empty()) {
        let maximum_characters = ((canvas.width - 45.0) / 7.0).floor().clamp(3.0, 35.0) as usize;
        let text = if label.chars().count() > maximum_characters {
            format!(
                "{}…",
                label
                    .chars()
                    .take(maximum_characters - 1)
                    .collect::<String>()
            )
        } else {
            label.clone()
        };
        let size = text.chars().count() as f64 * 7.0 + 35.0;
        if legend_x + size > 85.0 + canvas.width {
            legend_x = 95.0;
            legend_y += 18.0;
        }
        if legend_y > 55.0 + canvas.height - 5.0 {
            return Err(invalid(
                "legend does not fit: increase figure height or use a figure grid",
            ));
        }
        write!(canvas.svg,"<rect x=\"{legend_x:.3}\" y=\"{:.3}\" width=\"12\" height=\"4\" fill=\"{}\"/><text x=\"{:.3}\" y=\"{legend_y:.3}\" font-size=\"11\"><title>{}</title>{}</text>",legend_y-6.0,rgb(color),legend_x+17.0,escape(label),escape(&text)).unwrap();
        legend_x += size;
    }
    Ok(canvas.finish(plotted, count - plotted))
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
    write!(canvas.svg,"<path d=\"{path}Z\" fill=\"{fill}\" fill-opacity=\"0.2\" stroke=\"{fill}\" stroke-opacity=\"0.4\"/>").unwrap();
}
