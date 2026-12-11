// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Contour lines of sampled fields beneath labeled series on one pair of linear axes.

use crate::diagnostic::{DiagnosticExtras, LayerLines, Series2d, diagnostic_layout, label_check};
use crate::field::{ContourData, ContourSegment, polylines};
use crate::{AxesOptions, FigureOptions, LinePattern, Result, SvgPlot, invalid};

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
/// `layers` are drawn in order (later layers on top, all beneath the series); an empty slice
/// draws only the series. `series` follow the [`Series2d`] rules of [`crate::diagnostic_svg`].
/// Every coordinate is in the units of the axis labels. The axes cover `axes.x_limits` and
/// `axes.y_limits`, or else every layer point and finite series record with 4 % margins; the
/// screen scale follows the spatial-view rule of [`AxesOptions::equal_aspect`]. Each axis has at
/// most five tick intervals. The legend above
/// the axes lists the labeled layers as line keys in input order, then the labeled series. Each
/// layer is one SVG `path` element in the exact layer color, with its label as a `title`. Omitted
/// cells of the layer fields get a grey hatch and the legend entry "no finite value (N cells)".
/// `key_title`, when not empty, is a muted line under the figure title, above the legend, that
/// says what a series marker is (for example "marker: best design of an iteration").
///
/// The markers of each line-and-markers series are larger than those of the series after it, by a
/// half the base radius per later series. Paths of several runs often end at one design;
/// their markers then stay visible as nested shapes. The legend keys keep the base size.
///
/// `plotted` and `skipped` count the series records only, with the rules of
/// [`crate::diagnostic_svg`]. A contour segment is geometry derived from a sampled field, not a
/// record that a reader compares with data, so counting segments would misstate how much data the
/// figure shows. The segments of one level are joined into polylines, so a dash pattern runs along
/// a whole curve instead of restarting at every short segment.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for:
/// - invalid `figure` or `axes`, or a scale that is not linear;
/// - more than 64 layers and series together;
/// - a label or `key_title` longer than 4096 bytes or with invalid XML characters;
/// - a `line_width` that is not finite in `(0, 32]`;
/// - a nonfinite segment level or endpoint, or an omitted cell that is not a finite ordered
///   rectangle;
/// - more segment endpoints, omitted cells, and series records in total than `figure.max_points`;
/// - the series errors of [`crate::diagnostic_svg`] (ordering rules, a legend that leaves no room
///   for the data).
pub fn contour_overlay_svg(
    layers: &[ContourLayer<'_>],
    series: &[Series2d],
    figure: &FigureOptions,
    axes: &AxesOptions,
    key_title: &str,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    label_check(key_title)?;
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
    if total > figure.max_points {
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
        figure,
        axes,
        &DiagnosticExtras {
            layers: lines,
            equal_aspect: crate::frame::spatial_equal_aspect(axes),
            missing_cells: omitted,
            note: figure.text().markup(key_title),
            nested_markers: true,
            // At most five tick intervals on both axes, as the DesignOptPy contour view
            // (`plot_point_optimization_contour_2d`) sets them: a square design box keeps
            // one coarse step, such as 2 on [-4, 4], and its contours stay uncluttered.
            tick_count: Some(5),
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
