// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Contour lines of sampled fields beneath labeled series on one pair of linear axes.
//!
//! Behavior: [`contour_overlay_svg`] draws each [`ContourLayer`] (the segments of one
//! [`ContourData`] in one color, line width, and line pattern), then the labeled series with the
//! rules of [`crate::diagnostic_svg`]. A labeled layer gets one legend entry; the layer entries
//! come before the series entries. The count note counts the series records only.
//!
//! Theory: a contour segment is geometry that [`crate::contours_2d`] derived from a sampled
//! field, not a record that a reader compares with data. Counting the segments, or the line
//! breaks between them, as plotted or omitted records would misstate how much data the figure
//! shows. The segments of one level are joined into polylines (segments that share an endpoint
//! follow each other), so a dash pattern runs along a whole curve instead of restarting at every
//! short segment.

use crate::diagnostic::{DiagnosticExtras, LayerLines, Series2d, diagnostic_layout, label_check};
use crate::field::{ContourData, ContourSegment, polylines};
use crate::{LinePattern, PlotOptions, Result, SvgPlot, invalid};

/// One labeled set of contour segments, drawn as plain lines beneath the series of
/// [`contour_overlay_svg`].
#[derive(Clone, Debug)]
pub struct ContourLayer<'a> {
    /// Legend text. Empty text gives no legend entry.
    pub label: String,
    /// Segments to draw, for example the result of [`crate::contours_2d`]. The segments of each
    /// level are joined into polylines. Cells that the field omitted (`omitted_cells`) get the
    /// grey hatch of [`crate::contour_svg`].
    pub contour: &'a ContourData,
    /// Red, green, and blue components of the lines and of their legend key, drawn exactly.
    /// A light color, such as [`crate::style::FIELD_LINE_COLOR`], is not darkened, unlike the
    /// series lines: those are data and get a darker shade for contrast on white, while a light
    /// background layer is meant to recede behind the data.
    pub color: [u8; 3],
    /// Line pattern. Dashes and dots are multiples of the line width.
    pub pattern: LinePattern,
    /// Line width in pixels, finite in `(0, 32]`. The legend key is at least one pixel wide.
    pub line_width: f64,
}

/// Draw contour layers and then labeled series on one pair of linear axes.
///
/// Inputs: `layers` in drawing order (later layers on top, all beneath the series); `series`,
/// the labeled records with the [`Series2d`] rules of [`crate::diagnostic_svg`] (marker shape
/// `i mod 4` for series `i`, dashed lines, gap marks of ordered curves, light colors drawn
/// darker); `options` the size, texts, limits, item limit, and screen scale. Every coordinate is
/// in the units of the axis labels. An empty `layers` slice is valid: the figure then draws only
/// the series.
///
/// Output: an [`SvgPlot`] whose `plotted` and `skipped` count the series records only, with the
/// counting rules of [`crate::diagnostic_svg`]. Contour segments and layers are not counted.
///
/// Drawing: the axes cover `options.x_limits` and `options.y_limits`, or else every layer point
/// and finite series record with 4 % margins. One screen scale on both axes follows
/// `options.equal_aspect`; with `None`, both axis labels must end with the same unit in
/// parentheses (the spatial-view rule of [`crate::contour_svg`]). The legend above the axes lists
/// the labeled layers as line keys in input order, then the labeled series. Each layer is one SVG
/// `path` element in the exact layer color, with its label as a `title`. Omitted cells of the
/// layer fields get a grey hatch and the legend entry "no finite value (N cells)".
///
/// Errors (`InvalidInput`): the errors of [`PlotOptions::validate`]; a scale that is not linear
/// (this plot draws linear axes only); more than 64 layers and series together; a label longer
/// than 4096 bytes or with invalid XML characters; a `line_width` that is not finite in
/// `(0, 32]`; a nonfinite segment level or endpoint; an omitted cell that is not a finite ordered
/// rectangle; more segment endpoints, omitted cells, and series records in total than
/// `options.max_points`; and the errors of [`crate::diagnostic_svg`] for the series (ordering
/// rules, a legend that leaves no room for the data).
pub fn contour_overlay_svg(
    layers: &[ContourLayer<'_>],
    series: &[Series2d],
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    if layers.len().saturating_add(series.len()) > 64 {
        return Err(invalid(
            "a contour overlay accepts at most 64 layers and series together",
        ));
    }
    let mut total = 0usize;
    let mut omitted: Vec<[[f64; 2]; 2]> = Vec::new();
    for layer in layers {
        label_check(&layer.label)?;
        if !layer.line_width.is_finite() || layer.line_width <= 0.0 || layer.line_width > 32.0 {
            return Err(invalid(
                "contour layer line widths must be finite within (0, 32]",
            ));
        }
        let contour = layer.contour;
        if contour.segments.iter().any(|segment| {
            !segment.level.is_finite() || segment.points.iter().flatten().any(|v| !v.is_finite())
        }) {
            return Err(invalid("contour layer geometry must be finite"));
        }
        if contour.omitted_cells.iter().any(|[low, high]| {
            low.iter().chain(high).any(|v| !v.is_finite()) || low[0] > high[0] || low[1] > high[1]
        }) {
            return Err(invalid(
                "omitted contour cells must be finite ordered rectangles",
            ));
        }
        total = total
            .saturating_add(contour.segments.len().saturating_mul(2))
            .saturating_add(contour.omitted_cells.len());
        // Layers of one field share its omitted cells; each cell is hatched and counted once.
        for cell in &contour.omitted_cells {
            if !omitted.iter().any(|known| known == cell) {
                omitted.push(*cell);
            }
        }
    }
    total = series
        .iter()
        .fold(total, |sum, s| sum.saturating_add(s.points.len()));
    if total > options.max_points {
        return Err(invalid(
            "contour overlay endpoints, cells, and records exceed max_points",
        ));
    }
    let lines = layers
        .iter()
        .map(|layer| LayerLines {
            label: layer.label.clone(),
            color: layer.color,
            line_width: layer.line_width,
            pattern: layer.pattern,
            polylines: joined_levels(layer.contour),
        })
        .collect();
    diagnostic_layout(
        series,
        &[],
        &[],
        options,
        &DiagnosticExtras {
            layers: lines,
            equal_aspect: crate::frame::spatial_equal_aspect(options),
            missing_cells: omitted,
            ..DiagnosticExtras::default()
        },
    )
}

/// Join the segments of each level of `contour` into polylines, level by level in the order of
/// first appearance.
///
/// Input: finite contour geometry. Output: the polylines of every level; each segment is used
/// once. Endpoints count as shared when they agree to 10^-6 of the axis spans of all segments,
/// the rule of [`crate::contour_svg`].
fn joined_levels(contour: &ContourData) -> Vec<Vec<[f64; 2]>> {
    let span = |axis: usize| {
        let (low, high) = contour
            .segments
            .iter()
            .flat_map(|segment| segment.points)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), point| {
                (a.min(point[axis]), b.max(point[axis]))
            });
        (high - low).abs().max(f64::MIN_POSITIVE)
    };
    let spans = [span(0), span(1)];
    let mut levels: Vec<f64> = Vec::new();
    for segment in &contour.segments {
        if !levels.contains(&segment.level) {
            levels.push(segment.level);
        }
    }
    levels
        .iter()
        .flat_map(|&level| {
            let segments: Vec<&ContourSegment> = contour
                .segments
                .iter()
                .filter(|segment| segment.level == level)
                .collect();
            polylines(&segments, spans)
        })
        .collect()
}
