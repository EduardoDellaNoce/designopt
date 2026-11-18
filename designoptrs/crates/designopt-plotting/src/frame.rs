// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Figure frame of every Cartesian plot: layout, axes, ticks, legend, color key, and markers.
//!
//! The frame places, from top to bottom, the title, an optional method note, the legend, the
//! data area, the tick labels, the horizontal-axis label, and the count note. The legend sits
//! above the data area, so it never covers data. An optional color key (colorbar) sits to the
//! right of the data area. Tick values are "nice" numbers (1, 2, or 5 times a power of ten),
//! so a reader can interpolate between ticks. Very large or very small values share one
//! power-of-ten factor written at the end of the axis, instead of an exponent on every label.

use crate::style::{AXIS, BACKGROUND, FONT_FAMILY, GRID, MUTED_TEXT, TEXT, hex, is_light_color};
use crate::{Axis, PlotOptions, Result, SvgPlot, escape, invalid};
use std::fmt::Write;

/// Base text size of tick labels and legend entries, in pixels.
const FONT_SIZE: f64 = 14.0;
/// Text size of axis labels, in pixels.
const LABEL_SIZE: f64 = 16.0;
/// Text size of the title, in pixels.
const TITLE_SIZE: f64 = 18.0;
/// Text size of method notes and counts, in pixels.
const NOTE_SIZE: f64 = 12.0;
/// Height of one legend row, in pixels.
const LEGEND_ROW: f64 = 21.0;

/// Marker shape. All shapes of one radius enclose the same area, so peers have equal weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    Circle,
    Square,
    Diamond,
    Triangle,
    /// An "x" cross. The crate uses it for the bad (red) category.
    Cross,
}

impl Shape {
    /// Return the shape of the series with a zero-based index: circle, square, diamond, triangle.
    pub(crate) fn of_series(index: usize) -> Self {
        [Self::Circle, Self::Square, Self::Diamond, Self::Triangle][index % 4]
    }
}

/// One legend sample: what the reader matches with the data.
#[derive(Clone, Debug)]
pub(crate) enum Handle {
    /// A short line with an optional dash pattern and optional marker.
    Line {
        color: [u8; 3],
        width: f64,
        dash: Option<&'static str>,
        marker: Option<Shape>,
    },
    /// A marker alone.
    Marker { color: [u8; 3], shape: Shape },
    /// A marker with a vertical error bar, for values with an uncertainty interval.
    ErrorBar { color: [u8; 3] },
    /// A filled patch, for bands, regions, and boxes.
    Patch {
        fill: String,
        opacity: f64,
        stroke: Option<[u8; 3]>,
    },
}

/// One legend entry. `text` is SVG text markup and must already be escaped.
#[derive(Clone, Debug)]
pub(crate) struct LegendEntry {
    pub(crate) text: String,
    pub(crate) handle: Handle,
}

/// Color map of a color key.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ColorMap {
    /// Light (low) to dark (high), see [`crate::style::sequential_color`].
    Sequential,
    /// Dark (low) to light (high), for ranks where the first front is the darkest. The light
    /// end stops at a quarter of the sequential ramp, so the last rank stays visible on white.
    Ranks,
    /// Blue (low), grey (center), ochre (high), see [`crate::style::diverging_color`].
    Diverging,
    /// Light (first) to dark (last) for an order, starting at a quarter of the sequential ramp so
    /// the first item stays visible on white.
    Order,
}

impl ColorMap {
    /// Return the color of a fraction of the key range.
    pub(crate) fn color(self, fraction: f64) -> [u8; 3] {
        match self {
            Self::Sequential => crate::style::sequential_color(fraction),
            Self::Ranks => crate::style::sequential_color(1.0 - 0.75 * fraction.clamp(0.0, 1.0)),
            Self::Diverging => crate::style::diverging_color(fraction),
            Self::Order => crate::style::sequential_color(0.25 + 0.75 * fraction.clamp(0.0, 1.0)),
        }
    }
}

/// A numerical color key to the right of the data area.
#[derive(Clone, Debug)]
pub(crate) struct Colorbar {
    pub(crate) axis: Axis,
    /// Escaped label text with units.
    pub(crate) label: String,
    pub(crate) map: ColorMap,
    /// Only integer ticks, for example for ranks.
    pub(crate) integer: bool,
}

/// Return the color of `value` on a key with `map` and range `axis`. A diverging key whose range
/// contains zero maps zero to the grey center and each sign onto its own arm, so asymmetric
/// limits such as [-1, 3] keep zero grey and every positive value on the positive arm.
pub(crate) fn key_color(map: ColorMap, axis: Axis, value: f64) -> [u8; 3] {
    map.color(key_fraction(map, axis, value))
}

/// Return the color-map fraction of `value`; see [`key_color`].
fn key_fraction(map: ColorMap, axis: Axis, value: f64) -> f64 {
    match map {
        ColorMap::Diverging if axis.low < 0.0 && axis.high > 0.0 => {
            if value >= 0.0 {
                0.5 + 0.5 * (value / axis.high).min(1.0)
            } else {
                0.5 - 0.5 * (value / axis.low).min(1.0)
            }
        }
        _ => axis.fraction(value),
    }
}

/// Choose a color map and a key range for a scalar: a symmetric diverging map when the finite
/// values have both signs, otherwise a sequential map over the finite range.
/// Explicit limits keep their range; the map is diverging when they straddle zero.
pub(crate) fn scalar_key(
    values: impl Iterator<Item = f64> + Clone,
    limits: Option<(f64, f64)>,
) -> (Axis, ColorMap) {
    let axis = Axis::from_values(values.clone(), limits);
    if limits.is_some() {
        let map = if axis.low < 0.0 && axis.high > 0.0 {
            ColorMap::Diverging
        } else {
            ColorMap::Sequential
        };
        return (axis, map);
    }
    let finite = values.filter(|v| v.is_finite());
    let (mut negative, mut positive) = (false, false);
    for v in finite {
        negative |= v < 0.0;
        positive |= v > 0.0;
    }
    if negative && positive {
        let bound = axis.low.abs().max(axis.high.abs());
        (
            Axis {
                low: -bound,
                high: bound,
            },
            ColorMap::Diverging,
        )
    } else {
        (axis, ColorMap::Sequential)
    }
}

/// Decorations and layout rules of one figure. Defaults suit a Cartesian data plot.
#[derive(Clone, Debug)]
pub(crate) struct Decor {
    /// Legend entries above the data area. Empty means no legend.
    pub(crate) legend: Vec<LegendEntry>,
    /// Optional color key right of the data area.
    pub(crate) colorbar: Option<Colorbar>,
    /// Equal screen scale on both axes, for geometry in one physical unit.
    pub(crate) equal_aspect: bool,
    /// Add 4 % of the span on each side of automatic axes, so edge markers stay whole.
    pub(crate) pad: bool,
    /// Draw ticks, tick labels, grid, axis lines, and axis labels. False for 3D scenes.
    pub(crate) axes: bool,
    /// Draw the vertical axis. False when the vertical coordinate carries no meaning.
    pub(crate) vertical_axis: bool,
    /// Integer ticks on the vertical axis, for example for variable indices.
    pub(crate) integer_y: bool,
    /// Escaped method note below the title. Empty means no note.
    pub(crate) note: String,
    /// Upper bound of the data-area height in pixels; the figure becomes shorter. For views
    /// whose vertical extent carries little information, such as a few interval rows.
    pub(crate) max_data_height: Option<f64>,
    /// Fixed left margin in pixels, so that panels of a matrix align their axes.
    pub(crate) left_margin: Option<f64>,
    /// Plural noun of the counted items in the count note, such as "samples" or "members".
    pub(crate) items: &'static str,
    /// Reserve the band of the horizontal-axis label also when the label is empty, so panels
    /// of one matrix row get the same data height.
    pub(crate) reserve_x_label: bool,
}

impl Default for Decor {
    fn default() -> Self {
        Self {
            legend: Vec::new(),
            colorbar: None,
            equal_aspect: false,
            pad: true,
            axes: true,
            vertical_axis: true,
            integer_y: false,
            note: String::new(),
            max_data_height: None,
            left_margin: None,
            items: "items",
            reserve_x_label: false,
        }
    }
}

/// An SVG document under construction with linear axes and a clipped data group.
pub(crate) struct Canvas {
    pub(crate) svg: String,
    pub(crate) x: Axis,
    pub(crate) y: Axis,
    pub(crate) left: f64,
    pub(crate) top: f64,
    pub(crate) width: f64,
    pub(crate) height: f64,
    figure_height: f64,
    items: &'static str,
}

/// Return whether both axis labels end with the same unit in parentheses, such as "(mm)".
/// Spatial views then use one screen scale, so shapes keep their proportions.
pub(crate) fn shared_unit(options: &PlotOptions) -> bool {
    let unit = |label: &str| {
        let label = label.trim_end();
        let start = label.rfind('(')?;
        label
            .ends_with(')')
            .then(|| label[start + 1..label.len() - 1].trim().to_string())
            .filter(|unit| !unit.is_empty())
    };
    matches!((unit(&options.x_label), unit(&options.y_label)), (Some(a), Some(b)) if a == b)
}

/// Return the count note of a figure: how many items are shown and how many were omitted
/// because a required value was not finite. Every figure ends with this note.
pub(crate) fn count_note(items: &str, shown: usize, omitted: usize) -> String {
    format!("{items} shown: {shown}; omitted as nonfinite: {omitted}")
}

/// Smallest figure height in pixels after a figure shrinks to fit its content.
const MIN_FIGURE_HEIGHT: f64 = 200.0;

impl Canvas {
    /// Lay out and draw the frame, then open the clipped data group.
    /// Return an input error when the title, legend, color key, and axes leave a data area
    /// smaller than 80 by 60 pixels.
    ///
    /// A figure with one screen scale on both axes (`equal_aspect`) and an automatic vertical
    /// axis becomes shorter when its content is wide, so no empty band remains above and below
    /// the content; `options.height` is then an upper bound. `max_data_height` shortens the
    /// figure in the same way. Tall content keeps the figure width and is centered, so text keeps
    /// one size in every figure of the same width.
    pub(crate) fn new(options: &PlotOptions, x: Axis, y: Axis, decor: &Decor) -> Result<Self> {
        let figure_width = options.width as f64;
        let mut figure_height = options.height as f64;
        // Vertical layout of the header.
        let mut top = 8.0;
        let mut title_y = None;
        if !options.title.is_empty() {
            top += TITLE_SIZE + 4.0;
            title_y = Some(top);
            top += 4.0;
        }
        let mut note_y = None;
        if !decor.note.is_empty() {
            top += NOTE_SIZE + 4.0;
            note_y = Some(top);
        }
        let rows = legend_rows(&decor.legend, figure_width - 40.0);
        let legend_top = top + 6.0;
        top = legend_top + rows.len() as f64 * LEGEND_ROW + if decor.axes { 12.0 } else { 6.0 };
        let has_x_label = decor.axes && !options.x_label.is_empty();
        let has_y_label = decor.axes && decor.vertical_axis && !options.y_label.is_empty();
        let bottom = if decor.axes {
            let label_band = has_x_label || decor.reserve_x_label;
            8.0 + FONT_SIZE + 6.0 + if label_band { LABEL_SIZE + 10.0 } else { 0.0 } + 18.0
        } else {
            24.0
        };
        // Horizontal layout: the color key on the right, the tick labels on the left.
        // The label column of the key holds the tick labels and the minimum and maximum labels.
        let colorbar_ticks = decor.colorbar.as_ref().map(|c| {
            let ticks = Ticks::new(c.axis, 6, c.integer);
            let ends = text_width(&number(c.axis.low), FONT_SIZE)
                .max(text_width(&number(c.axis.high), FONT_SIZE));
            let width = ticks.max_width().max(ends);
            (ticks, width)
        });
        let right = match &colorbar_ticks {
            Some((_, width)) => 18.0 + 14.0 + 7.0 + width + 10.0 + LABEL_SIZE + 12.0,
            None => 24.0,
        };
        let mut height = figure_height - top - bottom;
        if let Some(cap) = decor.max_data_height {
            height = height.min(cap.max(60.0));
        }
        if height < 60.0 {
            return Err(invalid(
                "figure is too small for its title, legend, and axes: increase the height or use a figure grid",
            ));
        }
        let pad = |axis: Axis, explicit: bool| {
            if decor.pad && !explicit {
                axis.padded(0.04)
            } else {
                axis
            }
        };
        let base_x = pad(x, options.x_limits.is_some());
        let base_y = pad(y, options.y_limits.is_some());
        let (mut x, mut y) = (base_x, base_y);
        let mut left = 70.0;
        let mut y_ticks = Ticks::new(y, 6, decor.integer_y);
        for pass in 0..5 {
            let width = figure_width - left - right;
            if width < 80.0 {
                return Err(invalid(
                    "figure is too narrow for its axes and color key: increase the width",
                ));
            }
            if decor.equal_aspect {
                // Once the margins have settled, shorten the data area to the content height.
                if pass == 2 && options.y_limits.is_none() {
                    let units_per_pixel = (base_x.high / width - base_x.low / width).abs();
                    let content = (base_y.high - base_y.low) / units_per_pixel;
                    // A color key needs some height to stay readable.
                    let key = if decor.colorbar.is_some() {
                        150.0
                    } else {
                        60.0
                    };
                    let lowest = (MIN_FIGURE_HEIGHT - top - bottom).max(key);
                    if content.is_finite() && content < height {
                        height = content.max(lowest).min(height);
                    }
                }
                (x, y) = equal_aspect(
                    base_x,
                    base_y,
                    width,
                    height,
                    options.x_limits.is_some(),
                    options.y_limits.is_some(),
                );
            }
            // Integer axes, such as variable indices, label every row when rows are 15 px apart.
            let count = if decor.integer_y {
                ((height / 15.0).floor() as usize).clamp(2, 40)
            } else {
                ((height / 48.0).floor() as usize).clamp(4, 10)
            };
            y_ticks = Ticks::new(y, count, decor.integer_y);
            left = if let Some(margin) = decor.left_margin {
                margin
            } else if !decor.axes {
                // A 3D scene keeps this margin for its orientation triad.
                150.0
            } else if decor.vertical_axis {
                14.0 + if has_y_label { LABEL_SIZE + 10.0 } else { 0.0 }
                    + y_ticks.max_width()
                    + 10.0
            } else {
                24.0
            };
        }
        figure_height = (top + height + bottom).round();
        let mut width = figure_width - left - right;
        // Tall content under one screen scale: center the data area and drop the side bands.
        if decor.equal_aspect && options.x_limits.is_none() {
            let units_per_pixel = (y.high / height - y.low / height).abs();
            let content = (base_x.high - base_x.low) / units_per_pixel;
            if content.is_finite() && content + 2.0 < width {
                // A data area narrower than 80 pixels widens the horizontal range instead, so
                // both axes keep one scale.
                left += (width - content.max(80.0)) / 2.0;
                width = content.max(80.0);
                x = base_x.around_center(units_per_pixel * width);
            }
        }
        let mut x_ticks = Ticks::new(x, ((width / 80.0).floor() as usize).clamp(2, 10), false);
        // Reduce the tick count until the horizontal labels leave a gap of at least 16 pixels.
        while x_ticks.values.len() > 2 {
            let spacing = width / (x.high - x.low) * x_ticks.step;
            if spacing >= x_ticks.max_width() + 16.0 {
                break;
            }
            let fewer = x_ticks.values.len() - 1;
            let next = Ticks::new(x, fewer.max(2), false);
            if next.values.len() >= x_ticks.values.len() {
                break;
            }
            x_ticks = next;
        }
        // Equal screen scales share one tick step, so equal distances look equal on both axes.
        // The finest nice step wins whose ticks are at least 48 pixels apart (as on free axes)
        // and whose horizontal labels do not collide, so the shorter axis keeps several ticks.
        if decor.equal_aspect && decor.axes {
            let pixels_per_unit = width / (x.high - x.low);
            let finest = x_ticks.step.min(y_ticks.step) / 10.0;
            let coarsest = x_ticks.step.max(y_ticks.step);
            for step in nice_steps(finest, coarsest) {
                let (Some(xs), Some(ys)) = (
                    Ticks::with_step(x, step, false),
                    Ticks::with_step(y, step, false),
                ) else {
                    continue;
                };
                let spacing = pixels_per_unit * step;
                if spacing >= 48.0 && spacing >= xs.max_width() + 16.0 {
                    x_ticks = xs;
                    y_ticks = ys;
                    break;
                }
            }
        }
        let mut svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" viewBox=\"0 0 {} {}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/><g font-family=\"{FONT_FAMILY}\" font-size=\"{FONT_SIZE}\" fill=\"{TEXT}\">",
            options.width,
            figure_height,
            options.width,
            figure_height,
            escape(&options.title),
        );
        if let Some(baseline) = title_y {
            write!(
                svg,
                "<text x=\"{:.1}\" y=\"{baseline:.1}\" text-anchor=\"middle\" font-size=\"{TITLE_SIZE}\">{}</text>",
                figure_width / 2.0,
                escape(&options.title)
            )
            .unwrap();
        }
        if let Some(baseline) = note_y {
            write!(
                svg,
                "<text x=\"{:.1}\" y=\"{baseline:.1}\" text-anchor=\"middle\" font-size=\"{NOTE_SIZE}\" fill=\"{MUTED_TEXT}\">{}</text>",
                figure_width / 2.0,
                decor.note
            )
            .unwrap();
        }
        draw_legend(&mut svg, &decor.legend, &rows, figure_width, legend_top);
        write!(
            svg,
            "<defs><clipPath id=\"data\"><rect x=\"{left:.3}\" y=\"{top:.3}\" width=\"{width:.3}\" height=\"{height:.3}\"/></clipPath></defs>"
        )
        .unwrap();
        let canvas_x = |value: f64| left + width * x.fraction(value);
        let canvas_y = |value: f64| top + height * (1.0 - y.fraction(value));
        if decor.axes {
            // Grid lines behind the data, then the two axis lines with outward ticks.
            let mut grid = String::new();
            for &value in &x_ticks.values {
                write!(grid, "M{:.2},{top:.2}v{height:.2}", canvas_x(value)).unwrap();
            }
            if decor.vertical_axis {
                for &value in &y_ticks.values {
                    write!(grid, "M{left:.2},{:.2}h{width:.2}", canvas_y(value)).unwrap();
                }
            }
            write!(
                svg,
                "<path d=\"{grid}\" stroke=\"{GRID}\" stroke-width=\"0.8\" fill=\"none\"/>"
            )
            .unwrap();
            let mut ticks = format!("M{left:.2},{:.2}h{width:.2}", top + height);
            for &value in &x_ticks.values {
                write!(ticks, "M{:.2},{:.2}v5", canvas_x(value), top + height).unwrap();
            }
            if decor.vertical_axis {
                write!(ticks, "M{left:.2},{top:.2}v{height:.2}").unwrap();
                for &value in &y_ticks.values {
                    write!(ticks, "M{left:.2},{:.2}h-5", canvas_y(value)).unwrap();
                }
            }
            write!(
                svg,
                "<path d=\"{ticks}\" stroke=\"{AXIS}\" stroke-width=\"1\" fill=\"none\"/>"
            )
            .unwrap();
            for (value, text) in x_ticks.values.iter().zip(&x_ticks.labels) {
                write!(
                    svg,
                    "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\">{text}</text>",
                    canvas_x(*value),
                    top + height + 8.0 + FONT_SIZE
                )
                .unwrap();
            }
            if let Some(factor) = &x_ticks.factor {
                write!(
                    svg,
                    "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"end\">{factor}</text>",
                    left + width,
                    top + height + 8.0 + 2.0 * FONT_SIZE + 4.0
                )
                .unwrap();
            }
            if decor.vertical_axis {
                for (value, text) in y_ticks.values.iter().zip(&y_ticks.labels) {
                    write!(
                        svg,
                        "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"end\">{text}</text>",
                        left - 9.0,
                        canvas_y(*value) + FONT_SIZE * 0.35
                    )
                    .unwrap();
                }
                if let Some(factor) = &y_ticks.factor {
                    write!(
                        svg,
                        "<text x=\"{left:.2}\" y=\"{:.2}\" text-anchor=\"start\">{factor}</text>",
                        top - 4.0
                    )
                    .unwrap();
                }
            }
            if has_x_label {
                write!(
                    svg,
                    "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"{LABEL_SIZE}\">{}</text>",
                    left + width / 2.0,
                    top + height + 8.0 + FONT_SIZE + 8.0 + LABEL_SIZE,
                    escape(&options.x_label)
                )
                .unwrap();
            }
            if has_y_label {
                write!(
                    svg,
                    "<text transform=\"translate({:.2},{:.2}) rotate(-90)\" text-anchor=\"middle\" font-size=\"{LABEL_SIZE}\">{}</text>",
                    left - y_ticks.max_width() - 19.0 - LABEL_SIZE * 0.2,
                    top + height / 2.0,
                    escape(&options.y_label)
                )
                .unwrap();
            }
        }
        if let (Some(colorbar), Some((ticks, tick_width))) = (&decor.colorbar, &colorbar_ticks) {
            draw_colorbar(
                &mut svg,
                colorbar,
                ticks,
                *tick_width,
                left + width + 18.0,
                top,
                height,
            );
        }
        svg.push_str("<g clip-path=\"url(#data)\">");
        Ok(Self {
            svg,
            x,
            y,
            left,
            top,
            width,
            height,
            figure_height,
            items: decor.items,
        })
    }

    /// Map one finite Cartesian pair into SVG screen coordinates.
    pub(crate) fn point(&self, x: f64, y: f64) -> (f64, f64) {
        (
            self.left + self.width * self.x.fraction(x),
            self.top + self.height * (1.0 - self.y.fraction(y)),
        )
    }

    /// Close the data group and the document, and report item counts in a visible note.
    pub(crate) fn finish(mut self, plotted: usize, skipped: usize) -> SvgPlot {
        write!(
            self.svg,
            "</g><text x=\"8\" y=\"{:.1}\" font-size=\"{NOTE_SIZE}\" fill=\"{MUTED_TEXT}\">{}</text></g></svg>",
            self.figure_height - 7.0,
            count_note(self.items, plotted, skipped)
        )
        .unwrap();
        SvgPlot {
            svg: self.svg,
            plotted,
            skipped,
        }
    }
}

/// Return the multiples of `step` inside `axis`, at most 41, or None when they are not distinct
/// finite numbers. Near very large magnitudes, `k` and `k + 1` can round to the same number; a
/// bounded integer counter keeps the loop finite in that case.
fn multiples(axis: Axis, step: f64) -> Option<Vec<f64>> {
    let first = (axis.low / step - 1e-9).ceil();
    let last = (axis.high / step + 1e-9).floor();
    if !first.is_finite() || !last.is_finite() || last < first || last - first > 40.0 {
        return None;
    }
    let count = (last - first) as usize + 1;
    let mut values = Vec::with_capacity(count);
    for i in 0..count {
        let value = (first + i as f64) * step;
        if !value.is_finite() || values.last().is_some_and(|&previous| value <= previous) {
            return None;
        }
        values.push(if value == 0.0 { 0.0 } else { value });
    }
    Some(values)
}

/// Return the nice steps (1, 2, or 5 times a power of ten) from `low` to `high`, ascending.
/// Bounds outside the normal floating-point range give no steps.
fn nice_steps(low: f64, high: f64) -> Vec<f64> {
    let mut steps = Vec::new();
    if !(low.is_normal() && high.is_finite() && low > 0.0 && high >= low) {
        return steps;
    }
    let mut magnitude = 10f64.powf(low.log10().floor());
    if !magnitude.is_normal() {
        return steps;
    }
    for _ in 0..700 {
        if steps.len() >= 40 {
            break;
        }
        for m in [1.0, 2.0, 5.0] {
            let step = m * magnitude;
            if step >= low * (1.0 - 1e-9) && step <= high * (1.0 + 1e-9) {
                steps.push(step);
            }
        }
        if magnitude > high || !(magnitude * 10.0).is_finite() {
            break;
        }
        magnitude *= 10.0;
    }
    steps
}

/// Expand the automatic axis so that one data unit has the same screen length on both axes.
fn equal_aspect(
    x: Axis,
    y: Axis,
    width: f64,
    height: f64,
    x_explicit: bool,
    y_explicit: bool,
) -> (Axis, Axis) {
    let x_scale = (x.high / width - x.low / width).abs();
    let y_scale = (y.high / height - y.low / height).abs();
    if !x_scale.is_finite() || !y_scale.is_finite() || x_scale == 0.0 || y_scale == 0.0 {
        return (x, y);
    }
    if x_scale > y_scale && !y_explicit {
        (x, y.around_center(x_scale * height))
    } else if y_scale > x_scale && !x_explicit {
        (x.around_center(y_scale * width), y)
    } else {
        (x, y)
    }
}

/// Nice tick values, their labels, and an optional shared power-of-ten factor.
pub(crate) struct Ticks {
    pub(crate) values: Vec<f64>,
    pub(crate) labels: Vec<String>,
    pub(crate) step: f64,
    /// Markup such as "×10<sup>5</sup>" for very large or small values.
    pub(crate) factor: Option<String>,
}

impl Ticks {
    /// Choose about `count` ticks at multiples of 1, 2, or 5 times a power of ten inside `axis`.
    /// When fewer than two such ticks fit, the count grows until two fit. `integer` keeps only
    /// integer ticks. An axis whose span is not representable keeps its two end values, labeled
    /// with three significant digits.
    pub(crate) fn new(axis: Axis, count: usize, integer: bool) -> Self {
        let mut values = Vec::new();
        let mut step = f64::NAN;
        for extra in 0..8 {
            values.clear();
            let count = (count.max(1) + extra) as f64;
            let raw = (axis.high / count - axis.low / count).abs();
            if !raw.is_finite() || raw <= 0.0 {
                break;
            }
            let magnitude = 10f64.powf(raw.log10().floor());
            step = [1.0, 2.0, 5.0, 10.0]
                .iter()
                .map(|m| m * magnitude)
                .find(|s| *s >= raw * (1.0 - 1e-9))
                .unwrap_or(10.0 * magnitude);
            if integer {
                step = step.max(1.0).round();
            }
            values = multiples(axis, step).unwrap_or_default();
            if values.len() >= 2 {
                break;
            }
        }
        // An integer axis with a single integer inside, such as one interval row, keeps it.
        if integer && values.len() < 2 {
            let only = axis.low.ceil();
            if only.is_finite() && only <= axis.high && (only + 1.0) > axis.high {
                return Self::labeled(axis, vec![only], 1.0, integer);
            }
        }
        if values.len() < 2 {
            let labels = vec![number(axis.low), number(axis.high)];
            return Self {
                values: vec![axis.low, axis.high],
                labels,
                step: (axis.high / 2.0 - axis.low / 2.0) * 2.0,
                factor: None,
            };
        }
        Self::labeled(axis, values, step, integer)
    }

    /// Return the ticks at multiples of a given `step` inside `axis`, or None when fewer than
    /// two or more than 40 multiples fit.
    pub(crate) fn with_step(axis: Axis, step: f64, integer: bool) -> Option<Self> {
        let values = multiples(axis, step)?;
        (values.len() >= 2).then(|| Self::labeled(axis, values, step, integer))
    }

    /// Label tick values with the decimals of the step. Values with magnitude from 10^-3 to
    /// below 10^5 are written plainly; others share one ×10^k factor shown at the axis end.
    fn labeled(axis: Axis, values: Vec<f64>, step: f64, integer: bool) -> Self {
        let largest = axis.low.abs().max(axis.high.abs());
        let exponent = if largest > 0.0 && largest.is_finite() {
            largest.log10().floor() as i32
        } else {
            0
        };
        let (scale, factor) = if (exponent >= 5 || exponent <= -3) && !integer {
            (
                10f64.powi(exponent),
                Some(format!(
                    "×10<tspan baseline-shift=\"super\" font-size=\"75%\">{}</tspan>",
                    signed(exponent as f64, 0)
                )),
            )
        } else {
            (1.0, None)
        };
        let scaled_step = step / scale;
        let decimals = if scaled_step.is_finite() && scaled_step > 0.0 {
            (-(scaled_step.log10() + 1e-9).floor()).clamp(0.0, 12.0) as usize
        } else {
            3
        };
        // One precision per axis: zero is written with the same decimals as its neighbors.
        let labels = values
            .iter()
            .map(|&value| signed(value / scale, decimals))
            .collect();
        Self {
            values,
            labels,
            step,
            factor,
        }
    }

    /// Estimated width of the widest label, in pixels.
    pub(crate) fn max_width(&self) -> f64 {
        self.labels
            .iter()
            .map(|label| text_width(label, FONT_SIZE))
            .fold(0.0, f64::max)
    }
}

/// Format a number with fixed decimals and a typographic minus sign, without "-0".
pub(crate) fn signed(value: f64, decimals: usize) -> String {
    let text = format!("{value:.decimals$}");
    if text
        .trim_start_matches('-')
        .chars()
        .all(|c| c == '0' || c == '.')
    {
        return text.trim_start_matches('-').to_string();
    }
    text.replace('-', "−")
}

/// Format a value with three significant digits as SVG text markup.
/// Values from 0.001 to below 100000 use plain decimals; others use "a.bc×10^k".
pub(crate) fn number(value: f64) -> String {
    if !value.is_finite() {
        return "unavailable".into();
    }
    if value == 0.0 {
        return "0".into();
    }
    let exponent = value.abs().log10().floor() as i32;
    if (-3..5).contains(&exponent) {
        let decimals = (2 - exponent).max(0) as usize;
        let mut text = signed(value, decimals);
        if text.contains('.') {
            text = text.trim_end_matches('0').trim_end_matches('.').to_string();
        }
        text
    } else {
        let mantissa = scale_by_power_of_ten(value, -exponent);
        let mut text = signed(mantissa, 2);
        text = text.trim_end_matches('0').trim_end_matches('.').to_string();
        format!(
            "{text}×10<tspan baseline-shift=\"super\" font-size=\"75%\">{}</tspan>",
            signed(exponent as f64, 0)
        )
    }
}

/// Multiply `value` by 10^`power` in two steps, so subnormal values and powers beyond the
/// floating-point range (up to about ±600) do not overflow or underflow on the way.
pub(crate) fn scale_by_power_of_ten(value: f64, power: i32) -> f64 {
    let half = power / 2;
    value * 10f64.powi(half) * 10f64.powi(power - half)
}

/// Estimate the width of text markup in a serif font, in pixels. Tags and `<title>` text,
/// which a viewer shows only on hover, do not count.
pub(crate) fn text_width(markup: &str, size: f64) -> f64 {
    let visible;
    let markup = match (markup.find("<title>"), markup.find("</title>")) {
        (Some(start), Some(end)) if end > start => {
            visible = format!("{}{}", &markup[..start], &markup[end + 8..]);
            visible.as_str()
        }
        _ => markup,
    };
    let mut inside = false;
    let mut count = 0.0;
    let mut entity = false;
    for c in markup.chars() {
        match c {
            '<' => inside = true,
            '>' => inside = false,
            '&' if !inside => {
                entity = true;
                count += 1.0;
            }
            ';' if entity => entity = false,
            _ if inside || entity => {}
            c if c.is_ascii_uppercase() => count += 1.25,
            c if " .,:;'|il1()[]".contains(c) => count += 0.6,
            _ => count += 1.0,
        }
    }
    count * size * 0.5
}

/// Split legend entries into rows that fit `available` pixels. Each row lists entry indices.
fn legend_rows(entries: &[LegendEntry], available: f64) -> Vec<Vec<usize>> {
    let mut rows: Vec<Vec<usize>> = Vec::new();
    let mut used = f64::INFINITY;
    for (index, entry) in entries.iter().enumerate() {
        let size = entry_width(entry);
        if used + size > available {
            rows.push(Vec::new());
            used = 0.0;
        }
        rows.last_mut().expect("a row exists").push(index);
        used += size;
    }
    rows
}

/// Width of a legend handle: 14 pixels for a marker, 30 pixels for a line or patch.
fn handle_width(handle: &Handle) -> f64 {
    match handle {
        Handle::Marker { .. } | Handle::ErrorBar { .. } => 14.0,
        Handle::Line { .. } | Handle::Patch { .. } => 30.0,
    }
}

/// Width of one legend entry: handle, gap, text, and the space before the next entry.
fn entry_width(entry: &LegendEntry) -> f64 {
    handle_width(&entry.handle) + 6.0 + text_width(&entry.text, FONT_SIZE) + 22.0
}

/// Draw the legend rows centered above the data area.
fn draw_legend(
    svg: &mut String,
    entries: &[LegendEntry],
    rows: &[Vec<usize>],
    figure_width: f64,
    top: f64,
) {
    for (row_index, row) in rows.iter().enumerate() {
        let total: f64 = row.iter().map(|&i| entry_width(&entries[i])).sum::<f64>() - 22.0;
        let mut x = (figure_width - total) / 2.0;
        let middle = top + row_index as f64 * LEGEND_ROW + LEGEND_ROW / 2.0;
        for &index in row {
            let entry = &entries[index];
            draw_handle(svg, &entry.handle, x, middle);
            write!(
                svg,
                "<text x=\"{:.2}\" y=\"{:.2}\">{}</text>",
                x + handle_width(&entry.handle) + 6.0,
                middle + FONT_SIZE * 0.35,
                entry.text
            )
            .unwrap();
            x += entry_width(entry);
        }
    }
}

/// Draw one legend handle 30 pixels wide, centered vertically on `middle`.
fn draw_handle(svg: &mut String, handle: &Handle, x: f64, middle: f64) {
    match handle {
        Handle::Line {
            color,
            width,
            dash,
            marker,
        } => {
            write!(
                svg,
                "<path d=\"M{x:.2},{middle:.2}h30\" stroke=\"{}\" stroke-width=\"{width}\" fill=\"none\"{}/>",
                hex(*color),
                dash.map(|d| format!(" stroke-dasharray=\"{d}\""))
                    .unwrap_or_default()
            )
            .unwrap();
            if let Some(shape) = marker {
                marker_svg(svg, *shape, x + 15.0, middle, 4.0, *color, 1.0);
            }
        }
        Handle::Marker { color, shape } => {
            marker_svg(svg, *shape, x + 7.0, middle, 4.5, *color, 1.0);
        }
        Handle::ErrorBar { color } => {
            write!(
                svg,
                "<path d=\"M{:.2},{:.2}v18\" stroke=\"{}\" stroke-width=\"1.1\"/>",
                x + 7.0,
                middle - 9.0,
                hex(*color)
            )
            .unwrap();
            marker_svg(svg, Shape::Circle, x + 7.0, middle, 4.0, *color, 1.0);
        }
        Handle::Patch {
            fill,
            opacity,
            stroke,
        } => {
            write!(
                svg,
                "<rect x=\"{x:.2}\" y=\"{:.2}\" width=\"30\" height=\"12\" fill=\"{fill}\" fill-opacity=\"{opacity}\"{}/>",
                middle - 6.0,
                stroke
                    .map(|c| format!(" stroke=\"{}\" stroke-width=\"1.2\"", hex(c)))
                    .unwrap_or_default()
            )
            .unwrap();
        }
    }
}

/// Draw a vertical color key with ticks and a rotated label.
/// An integer key with at most 12 classes is drawn as stepped blocks, one per integer, each
/// labeled at its center. A continuous key is a gradient with nice ticks; its minimum and
/// maximum are also labeled, in a muted color, when they are not close to a tick.
fn draw_colorbar(
    svg: &mut String,
    colorbar: &Colorbar,
    ticks: &Ticks,
    label_width: f64,
    x: f64,
    top: f64,
    height: f64,
) {
    let axis = colorbar.axis;
    let classes = axis.high - axis.low + 1.0;
    let mut path = String::new();
    if colorbar.integer && axis.low.fract() == 0.0 && axis.high.fract() == 0.0 && classes <= 12.0 {
        let count = classes as usize;
        let block = height / count as f64;
        for i in 0..count {
            let value = axis.low + i as f64;
            let fraction = if count > 1 {
                i as f64 / (count - 1) as f64
            } else {
                0.5
            };
            let y = top + height - (i as f64 + 1.0) * block;
            write!(
                svg,
                "<rect x=\"{x:.2}\" y=\"{y:.2}\" width=\"14\" height=\"{block:.2}\" fill=\"{}\" stroke=\"{BACKGROUND}\" stroke-width=\"1\"/>",
                hex(colorbar.map.color(fraction))
            )
            .unwrap();
            let middle = y + block / 2.0;
            write!(path, "M{:.2},{middle:.2}h4", x + 14.0).unwrap();
            write!(
                svg,
                "<text x=\"{:.2}\" y=\"{:.2}\">{}</text>",
                x + 21.0,
                middle + FONT_SIZE * 0.35,
                signed(value, 0)
            )
            .unwrap();
        }
    } else {
        write!(
            svg,
            "<defs><linearGradient id=\"key\" x1=\"0\" y1=\"1\" x2=\"0\" y2=\"0\">"
        )
        .unwrap();
        // Stops at evenly spaced key positions, each in the color of the value at that position.
        // A diverging key also gets stops at zero and at the middle of each arm, where its ramp
        // bends, so the gradient between stops matches the member colors exactly.
        // Each stop keeps its own value, so stops whose offsets coincide on an extreme range
        // keep their colors. Equal offsets are ordered by value, which gives a sharp step.
        let mut stops: Vec<(f64, f64)> = (0..=16)
            .map(|i| {
                let f = i as f64 / 16.0;
                (f, axis.tick(f))
            })
            .collect();
        if matches!(colorbar.map, ColorMap::Diverging) && axis.low < 0.0 && axis.high > 0.0 {
            stops.extend([axis.low * 0.5, 0.0, axis.high * 0.5].map(|v| (axis.fraction(v), v)));
            stops.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
            stops.dedup();
        }
        for (f, value) in stops {
            write!(
                svg,
                "<stop offset=\"{f:.4}\" stop-color=\"{}\"/>",
                hex(key_color(colorbar.map, axis, value))
            )
            .unwrap();
        }
        write!(
            svg,
            "</linearGradient></defs><rect x=\"{x:.2}\" y=\"{top:.2}\" width=\"14\" height=\"{height:.2}\" fill=\"url(#key)\" stroke=\"{AXIS}\" stroke-width=\"0.8\"/>"
        )
        .unwrap();
        let mut positions = Vec::new();
        for (value, text) in ticks.values.iter().zip(&ticks.labels) {
            let y = top + height * (1.0 - axis.fraction(*value));
            positions.push(y);
            write!(path, "M{:.2},{y:.2}h4", x + 14.0).unwrap();
            write!(
                svg,
                "<text x=\"{:.2}\" y=\"{:.2}\">{text}</text>",
                x + 21.0,
                y + FONT_SIZE * 0.35
            )
            .unwrap();
        }
        // The key ends show the actual minimum and maximum, in a muted color.
        for (value, y) in [(axis.low, top + height), (axis.high, top)] {
            if positions.iter().all(|p| (p - y).abs() > FONT_SIZE + 2.0) {
                write!(path, "M{:.2},{y:.2}h4", x + 14.0).unwrap();
                write!(
                    svg,
                    "<text x=\"{:.2}\" y=\"{:.2}\" fill=\"{MUTED_TEXT}\">{}</text>",
                    x + 21.0,
                    y + FONT_SIZE * 0.35,
                    number(value)
                )
                .unwrap();
            }
        }
        if let Some(factor) = &ticks.factor {
            write!(
                svg,
                "<text x=\"{x:.2}\" y=\"{:.2}\">{factor}</text>",
                top - 4.0
            )
            .unwrap();
        }
    }
    write!(
        svg,
        "<path d=\"{path}\" stroke=\"{AXIS}\" stroke-width=\"1\"/>"
    )
    .unwrap();
    write!(
        svg,
        "<text transform=\"translate({:.2},{:.2}) rotate(-90)\" text-anchor=\"middle\" font-size=\"{LABEL_SIZE}\">{}</text>",
        x + 21.0 + label_width + 10.0 + LABEL_SIZE * 0.8,
        top + height / 2.0,
        colorbar.label
    )
    .unwrap();
}

/// Draw one marker of radius-equivalent `radius` (all shapes enclose the area of that circle).
/// Light colors get a darker outline so they stay visible on white. The cross is drawn as
/// two strokes, so it stays visible where filled markers overlap.
pub(crate) fn marker_svg(
    svg: &mut String,
    shape: Shape,
    x: f64,
    y: f64,
    radius: f64,
    color: [u8; 3],
    opacity: f64,
) {
    let fill = hex(color);
    let edge = if is_light_color(color) {
        format!(
            " stroke=\"{}\" stroke-width=\"0.8\"",
            hex(crate::style::darker_color(color, 0.6))
        )
    } else {
        String::new()
    };
    let alpha = if opacity < 1.0 {
        format!(" opacity=\"{opacity:.2}\"")
    } else {
        String::new()
    };
    match shape {
        Shape::Circle => write!(
            svg,
            "<circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"{radius:.2}\" fill=\"{fill}\"{edge}{alpha}/>"
        ),
        Shape::Square => {
            let half = radius * 0.886;
            write!(
                svg,
                "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"{fill}\"{edge}{alpha}/>",
                x - half,
                y - half,
                2.0 * half,
                2.0 * half
            )
        }
        Shape::Diamond => {
            let half = radius * 1.253;
            write!(
                svg,
                "<path d=\"M{x:.2},{:.2}L{:.2},{y:.2}L{x:.2},{:.2}L{:.2},{y:.2}Z\" fill=\"{fill}\"{edge}{alpha}/>",
                y - half,
                x + half,
                y + half,
                x - half
            )
        }
        Shape::Triangle => {
            let side = radius * 2.694;
            let h = side * 0.866;
            write!(
                svg,
                "<path d=\"M{x:.2},{:.2}L{:.2},{:.2}L{:.2},{:.2}Z\" fill=\"{fill}\"{edge}{alpha}/>",
                y - h * 2.0 / 3.0,
                x + side / 2.0,
                y + h / 3.0,
                x - side / 2.0,
                y + h / 3.0
            )
        }
        Shape::Cross => {
            let arm = radius * 0.95;
            write!(
                svg,
                "<path d=\"M{:.2},{:.2}l{:.2},{:.2}M{:.2},{:.2}l{:.2},{:.2}\" stroke=\"{fill}\" stroke-width=\"{:.2}\" stroke-linecap=\"round\" fill=\"none\"{alpha}/>",
                x - arm,
                y - arm,
                2.0 * arm,
                2.0 * arm,
                x - arm,
                y + arm,
                2.0 * arm,
                -2.0 * arm,
                (radius * 0.55).max(1.2)
            )
        }
    }
    .unwrap();
}

/// Marker radius and opacity for a scatter of `count` points: smaller, translucent markers
/// for dense data, so overlapping points remain readable.
pub(crate) fn scatter_marker(count: usize) -> (f64, f64) {
    if count > 1000 {
        (2.4, 0.6)
    } else if count > 200 {
        (2.7, 0.7)
    } else if count > 40 {
        (3.6, 0.9)
    } else {
        (4.5, 1.0)
    }
}
