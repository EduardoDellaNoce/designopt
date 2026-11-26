// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Layered two-dimensional geometry overlays: polygons, polylines, and markers on shared axes.
//!
//! Behavior: [`overlay_svg`] draws a list of layers in input order, so later layers lie on top.
//! A layer is a closed polygon (a region outline with an optional fill), an open polyline, or a
//! set of separate markers, each in one color. A labeled layer gets one legend entry above the
//! axes, with a key that shows its geometry; a layer without points can carry a legend entry
//! alone. The axes cover every drawn finite coordinate.
//!
//! Theory: a convex region of two coordinates is fully described by its vertices in boundary
//! order, so a closed polygon draws it exactly; overlaying several regions on one pair of axes
//! shows where they intersect. Dash lengths are multiples of the line width (the Matplotlib rule
//! `lines.scale_dashes`), so a dashed or dotted line keeps its look at every width.

use crate::diagnostic::label_check;
use crate::frame::{GlyphPaint, Handle, LegendEntry, glyph_svg, line_color};
use crate::style::{MarkerShape, darker_color, hex, is_light_color};
use crate::{Axis, Canvas, Decor, LinePattern, PlotOptions, Result, SvgPlot, invalid};
use std::fmt::Write;

/// One layer of a 2D geometry overlay.
#[derive(Clone, Debug)]
pub struct OverlayLayer {
    /// Legend text. Empty text gives no legend entry. A labeled layer without points draws nothing and keeps its
    /// legend entry, so a legend can name a kind of geometry that other, unlabeled layers draw.
    pub label: String,
    /// Red, green, and blue components of the outline, fill, line, or markers. Lines of a light color
    /// (cyan, yellow) are drawn at 80 % of its lightness, so they keep their contrast on white.
    pub color: [u8; 3],
    /// What the layer draws.
    pub geometry: OverlayGeometry,
}

/// The geometry of one overlay layer.
#[derive(Clone, Debug)]
pub enum OverlayGeometry {
    /// Closed polygon; vertices in boundary order, the last joined to the first. `fill_opacity` in `[0, 1]`
    /// (zero draws no fill); `outline` the stroke pattern of the boundary, or `None` for no boundary line;
    /// `line_width` the stroke width in pixels, finite in `(0, 32]`. A polygon of two vertices draws a segment
    /// (solid when `outline` is `None`) and one of one vertex a dot of the line width.
    Polygon {
        /// Vertices in boundary order.
        vertices: Vec<[f64; 2]>,
        /// Fill opacity in `[0, 1]`.
        fill_opacity: f64,
        /// Boundary pattern, or `None` for no boundary line.
        outline: Option<LinePattern>,
        /// Boundary width in pixels, finite in `(0, 32]`.
        line_width: f64,
    },
    /// Open line through the points in input order. A nonfinite point breaks the line; a finite point
    /// without a finite neighbor has no segment, so it is drawn as a dot of the line width.
    Polyline {
        /// Points in drawing order.
        points: Vec<[f64; 2]>,
        /// Line pattern.
        pattern: LinePattern,
        /// Line width in pixels, finite in `(0, 32]`.
        line_width: f64,
    },
    /// Separate markers.
    Markers {
        /// Marker positions.
        points: Vec<[f64; 2]>,
        /// Glyph of every marker. Filled glyphs of a light color get a darker outline; the stroke glyphs
        /// (plus, cross) are drawn with 2-pixel strokes.
        shape: MarkerShape,
        /// Marker size in pixels, finite in `(0, 32]`: the diameter of the circle whose area every filled glyph
        /// encloses (the equal-area rule of the crate).
        size: f64,
    },
}

/// Overlay-specific settings of [`overlay_svg`].
#[derive(Clone, Debug, Default)]
pub struct OverlayOptions {
    /// Draw only integer ticks on the horizontal axis, for counts. Default false.
    pub integer_x_ticks: bool,
}

/// Return the SVG dash array of `pattern` for a line of `width` pixels, or `None` for a solid line.
///
/// Dashed lines use dashes of 3.7 and gaps of 1.6 line widths, dotted lines dots of 1 and gaps of 1.65 line widths,
/// the Matplotlib dash patterns scaled by the line width.
pub(crate) fn scaled_dash(pattern: LinePattern, width: f64) -> Option<String> {
    let (dash, gap) = match pattern {
        LinePattern::Solid => return None,
        LinePattern::Dashed => (3.7, 1.6),
        LinePattern::Dotted => (1.0, 1.65),
    };
    Some(format!("{:.2} {:.2}", dash * width, gap * width))
}

/// Return the stroke attributes of a line in `color` of `width` pixels with `pattern`.
fn stroke(color: [u8; 3], width: f64, pattern: LinePattern) -> String {
    format!(
        "stroke=\"{}\" stroke-width=\"{width}\"{}",
        hex(line_color(color)),
        scaled_dash(pattern, width)
            .map(|dash| format!(" stroke-dasharray=\"{dash}\""))
            .unwrap_or_default()
    )
}

/// Return the paint of a marker glyph in `color`: filled glyphs with a darker outline for light colors,
/// stroke glyphs as 2-pixel strokes in the line color.
fn marker_paint(shape: MarkerShape, color: [u8; 3]) -> GlyphPaint {
    if shape.is_stroke() {
        GlyphPaint {
            fill: Some(color),
            edge: Some((line_color(color), 2.0)),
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

/// Return whether both coordinates of a point are finite.
fn finite(point: &[f64; 2]) -> bool {
    point.iter().all(|value| value.is_finite())
}

/// Draw layers of 2D geometry (polygons, polylines, and markers) on one pair of linear axes.
///
/// Inputs: `layers` in drawing order (later layers on top); `overlay` the overlay settings; `options` the size,
/// texts, limits, and item limit. Every coordinate is in the units of the axis labels.
///
/// Output: an [`SvgPlot`] whose `plotted` counts the drawn finite points and vertices, and whose `skipped` counts
/// the omitted ones: a polygon with any nonfinite vertex is omitted whole, and all its vertices count as
/// skipped; a nonfinite polyline point or marker is omitted and counted, and a nonfinite polyline point breaks
/// the line. The count note names them as points.
///
/// Drawing: automatic axes cover every drawn finite coordinate, with 4 % margins; explicit limits clip the data
/// group. The axes use one screen scale when both axis labels end with the same unit in parentheses or
/// `options.equal_aspect` asks for it (the spatial-view rule). The legend above the axes holds one entry per
/// labeled layer, in input order: a patch with the fill and the outline pattern of a polygon, a line with the
/// pattern of a polyline, or the glyph of a marker layer. Text sizes come from the categories of `options`, and
/// `options.interpreter` applies to the title, the axis labels, and the legend labels.
///
/// Errors (`InvalidInput`): the errors of [`PlotOptions::validate`]; a scale that is not linear (this plot
/// draws linear axes only); a `fill_opacity` outside `[0, 1]`; a `line_width` or `size` that is not finite in
/// `(0, 32]`; more than 64 labeled layers; more points and vertices in total than `options.max_points`; a label
/// longer than 4096 bytes or with invalid XML characters; and the layout errors of the crate (a legend that
/// leaves less than 60 pixels of data height).
pub fn overlay_svg(
    layers: &[OverlayLayer],
    overlay: &OverlayOptions,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    let mut total = 0usize;
    let mut labeled = 0usize;
    for layer in layers {
        label_check(&layer.label)?;
        labeled += usize::from(!layer.label.is_empty());
        let (count, width) = match &layer.geometry {
            OverlayGeometry::Polygon {
                vertices,
                fill_opacity,
                line_width,
                ..
            } => {
                if !fill_opacity.is_finite() || !(0.0..=1.0).contains(fill_opacity) {
                    return Err(invalid("overlay fill opacity must be within [0, 1]"));
                }
                (vertices.len(), *line_width)
            }
            OverlayGeometry::Polyline {
                points, line_width, ..
            } => (points.len(), *line_width),
            OverlayGeometry::Markers { points, size, .. } => (points.len(), *size),
        };
        if !width.is_finite() || width <= 0.0 || width > 32.0 {
            return Err(invalid(
                "overlay line widths and marker sizes must be finite within (0, 32]",
            ));
        }
        total = total.saturating_add(count);
    }
    if labeled > 64 {
        return Err(invalid("an overlay accepts at most 64 labeled layers"));
    }
    if total > options.max_points {
        return Err(invalid("overlay points exceed max_points"));
    }
    // A layer is drawn from its finite points; a polygon with a nonfinite vertex is omitted whole.
    let drawn = |layer: &OverlayLayer| -> Vec<[f64; 2]> {
        match &layer.geometry {
            OverlayGeometry::Polygon { vertices, .. } => {
                if vertices.iter().all(finite) {
                    vertices.clone()
                } else {
                    Vec::new()
                }
            }
            OverlayGeometry::Polyline { points, .. } | OverlayGeometry::Markers { points, .. } => {
                points.iter().copied().filter(finite).collect()
            }
        }
    };
    let coordinates: Vec<[f64; 2]> = layers.iter().flat_map(drawn).collect();
    let x = Axis::from_values(coordinates.iter().map(|p| p[0]), options.x_limits);
    let y = Axis::from_values(coordinates.iter().map(|p| p[1]), options.y_limits);
    let text = options.text();
    let legend = layers
        .iter()
        .filter(|layer| !layer.label.is_empty())
        .map(|layer| LegendEntry {
            text: text.markup(&layer.label),
            handle: match &layer.geometry {
                OverlayGeometry::Polygon {
                    fill_opacity,
                    outline,
                    line_width,
                    ..
                } => Handle::Area {
                    color: layer.color,
                    fill_opacity: *fill_opacity,
                    outline: outline
                        .map(|pattern| (*line_width, scaled_dash(pattern, *line_width))),
                },
                OverlayGeometry::Polyline {
                    pattern,
                    line_width,
                    ..
                } => Handle::PatternLine {
                    color: layer.color,
                    width: *line_width,
                    dash: scaled_dash(*pattern, *line_width),
                },
                OverlayGeometry::Markers { shape, .. } => Handle::Glyph {
                    shape: *shape,
                    paint: marker_paint(*shape, layer.color),
                },
            },
        })
        .collect();
    let decor = Decor {
        legend,
        items: "points",
        equal_aspect: crate::frame::spatial_equal_aspect(options),
        integer_x: overlay.integer_x_ticks,
        ..Decor::default()
    };
    let mut canvas = Canvas::new(options, x, y, &decor)?;
    let mut plotted = 0usize;
    let mut skipped = 0usize;
    for layer in layers {
        match &layer.geometry {
            OverlayGeometry::Polygon {
                vertices,
                fill_opacity,
                outline,
                line_width,
            } => {
                if !vertices.iter().all(finite) {
                    skipped += vertices.len();
                    continue;
                }
                plotted += vertices.len();
                let screen: Vec<(f64, f64)> =
                    vertices.iter().map(|p| canvas.point(p[0], p[1])).collect();
                match screen.as_slice() {
                    [] => {}
                    [(px, py)] => write!(
                        canvas.svg,
                        "<circle cx=\"{px:.3}\" cy=\"{py:.3}\" r=\"{:.2}\" fill=\"{}\"/>",
                        line_width.max(1.5),
                        hex(line_color(layer.color))
                    )
                    .unwrap(),
                    [(x0, y0), (x1, y1)] => write!(
                        canvas.svg,
                        "<path d=\"M{x0:.3},{y0:.3}L{x1:.3},{y1:.3}\" fill=\"none\" {}/>",
                        stroke(
                            layer.color,
                            *line_width,
                            outline.unwrap_or(LinePattern::Solid)
                        )
                    )
                    .unwrap(),
                    _ => {
                        let mut path = String::new();
                        for (index, (px, py)) in screen.iter().enumerate() {
                            write!(
                                path,
                                "{}{px:.3},{py:.3}",
                                if index == 0 { 'M' } else { 'L' }
                            )
                            .unwrap();
                        }
                        path.push('Z');
                        let fill = if *fill_opacity > 0.0 {
                            format!(
                                "fill=\"{}\" fill-opacity=\"{fill_opacity}\"",
                                hex(layer.color)
                            )
                        } else {
                            "fill=\"none\"".to_string()
                        };
                        let line = outline
                            .map(|pattern| {
                                format!(
                                    " {} stroke-linejoin=\"round\"",
                                    stroke(layer.color, *line_width, pattern)
                                )
                            })
                            .unwrap_or_default();
                        write!(canvas.svg, "<path d=\"{path}\" {fill}{line}/>").unwrap();
                    }
                }
            }
            OverlayGeometry::Polyline {
                points,
                pattern,
                line_width,
            } => {
                // Runs of finite points between breaks. A run of one point has no segment, so it gets a dot.
                let mut runs: Vec<Vec<(f64, f64)>> = vec![Vec::new()];
                for point in points {
                    if finite(point) {
                        plotted += 1;
                        let screen = canvas.point(point[0], point[1]);
                        runs.last_mut().expect("a run exists").push(screen);
                    } else {
                        skipped += 1;
                        runs.push(Vec::new());
                    }
                }
                let mut path = String::new();
                for run in &runs {
                    if let [(px, py)] = run.as_slice() {
                        write!(
                            canvas.svg,
                            "<circle cx=\"{px:.3}\" cy=\"{py:.3}\" r=\"{:.2}\" fill=\"{}\"/>",
                            line_width.max(1.5),
                            hex(line_color(layer.color))
                        )
                        .unwrap();
                    } else {
                        for (index, (px, py)) in run.iter().enumerate() {
                            write!(
                                path,
                                "{}{px:.3},{py:.3}",
                                if index == 0 { 'M' } else { 'L' }
                            )
                            .unwrap();
                        }
                    }
                }
                if !path.is_empty() {
                    write!(
                        canvas.svg,
                        "<path d=\"{path}\" fill=\"none\" {} stroke-linejoin=\"round\"/>",
                        stroke(layer.color, *line_width, *pattern)
                    )
                    .unwrap();
                }
            }
            OverlayGeometry::Markers {
                points,
                shape,
                size,
            } => {
                let paint = marker_paint(*shape, layer.color);
                for point in points {
                    if !finite(point) {
                        skipped += 1;
                        continue;
                    }
                    plotted += 1;
                    let (px, py) = canvas.point(point[0], point[1]);
                    glyph_svg(&mut canvas.svg, *shape, px, py, size / 2.0, paint);
                }
            }
        }
    }
    Ok(canvas.finish(plotted, skipped))
}
