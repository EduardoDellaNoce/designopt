//! Native scalable vector graphics (SVG) for generic numerical inputs.
//!
//! Plot functions return SVG text without opening a window. Missing or nonfinite samples
//! are skipped and counted. Axis limits are linear. These displays do not imply interpolation
//! accuracy, feasibility outside samples, or convergence of a numerical algorithm.
//! The separate [`output`] module creates run folders, writes a figure index page, and opens
//! a file in the default viewer for programs that save and show their figures.

#![doc = include_str!("../README.md")]

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod candidate;
mod chart;
mod diagnostic;
mod engineering;
mod field;
mod geometry;
pub mod output;
mod panels;
mod scene;
mod truss_diagnostic;

pub use candidate::{
    CandidateGridPlan, CandidatePlotOptions, CandidateSliceData, candidate_slice,
    candidate_slice_scene, candidate_slice_svg,
};
pub use chart::{
    BoxOverlay, HistoryOrder, boxes_svg, heatmap_svg, heatmap_with_colorbar_svg, history_svg,
    history_xy_svg, intervals_svg, scatter_svg, scatter_svg_colored,
    scatter_svg_colored_with_boxes,
};
pub use designopt_core::{DesignOptError, Result};
pub use diagnostic::{
    Band2d, CoordinateOrder, ReferenceLine, Series2d, SeriesStyle, diagnostic_svg,
};
pub use engineering::{population_svg, surrogate_svg, truss_svg};
pub use field::{
    ContourData, ContourSegment, FieldLimits, IsosurfaceData, LevelTriangle, contour_svg,
    contours_2d, isosurfaces_3d, level_crossings_1d,
};
pub use geometry::{ellipse_svg, ellipsoid_scene};
pub use panels::{scatter_matrix_svg, svg_grid};
pub use scene::{
    Camera3d, Label3d, Line3d, Point3d, Scene3d, Triangle3d, isosurface_scene, scene3d_svg,
};
use std::fmt::Write;
use std::io::Write as _;
pub use truss_diagnostic::{TrussData, TrussPlotOptions, truss_diagnostic_svg};

/// Linear Cartesian plot appearance and resource limits.
#[derive(Clone, Debug)]
pub struct PlotOptions {
    /// Escaped text above the plot.
    pub title: String,
    /// Escaped horizontal-axis label.
    pub x_label: String,
    /// Escaped vertical-axis label.
    pub y_label: String,
    /// SVG width in pixels, at least 240 to leave room for the plot margins.
    pub width: u32,
    /// SVG height in pixels, at least 200 to leave room for the plot margins.
    pub height: u32,
    /// Optional finite, strictly increasing horizontal bounds. Outside values are clipped.
    pub x_limits: Option<(f64, f64)>,
    /// Optional finite, strictly increasing vertical bounds. Outside values are clipped.
    pub y_limits: Option<(f64, f64)>,
    /// Maximum number of input points, intervals, cells, or members. No silent subsampling occurs.
    pub max_points: usize,
}

impl Default for PlotOptions {
    /// Return a 900 by 600 pixel dark plot, automatic axes, and a 100000-item limit.
    fn default() -> Self {
        Self {
            title: String::new(),
            x_label: "x".into(),
            y_label: "y".into(),
            width: 900,
            height: 600,
            x_limits: None,
            y_limits: None,
            max_points: 100_000,
        }
    }
}

impl PlotOptions {
    /// Validate finite increasing axes, image dimensions, nonzero item limit, and bounded label lengths.
    pub fn validate(&self) -> Result<()> {
        if self.width < 240 || self.height < 200 || self.max_points == 0 {
            return Err(invalid("plot dimensions or item limit are invalid"));
        }
        for (low, high) in [self.x_limits, self.y_limits].into_iter().flatten() {
            if !low.is_finite() || !high.is_finite() || low >= high {
                return Err(invalid(
                    "axis limits must be finite and strictly increasing",
                ));
            }
        }
        if [&self.title, &self.x_label, &self.y_label]
            .iter()
            .any(|text| text.len() > 4096 || text.chars().any(invalid_xml_character))
        {
            return Err(invalid(
                "plot labels exceed 4096 bytes or contain invalid XML characters",
            ));
        }
        Ok(())
    }
}

/// SVG text with truthful counts of finite plotted items and omitted nonfinite items.
#[derive(Clone, Debug)]
pub struct SvgPlot {
    /// A self-contained XML document with inline presentation attributes.
    pub svg: String,
    /// Number of finite items emitted. Explicit axis clipping can hide some emitted items.
    pub plotted: usize,
    /// Number of items omitted because a required numerical value was not finite.
    pub skipped: usize,
}

impl SvgPlot {
    /// Publish the complete SVG text at a caller-owned path. Parent directories must already exist.
    /// Return an error if temporary writing or publication fails. Handled failures preserve the old destination.
    /// Write a unique temporary sibling first, then replace the destination directory entry.
    /// An existing symbolic link is replaced; its target is unchanged. Failed temporary files are removed on drop.
    /// This does not provide crash durability or coordinate concurrent writers.
    pub fn write(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let path = path.as_ref();
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| std::path::Path::new("."));
        // A sibling uses the same filesystem. Creating it never creates a missing parent directory.
        let mut temporary = tempfile::Builder::new()
            .prefix(".designopt-svg-")
            .tempfile_in(parent)
            .map_err(|error| DesignOptError::Io(format!("stage SVG plot: {error}")))?;
        temporary
            .write_all(self.svg.as_bytes())
            .map_err(|error| DesignOptError::Io(format!("write SVG plot: {error}")))?;
        // Publish only completed bytes. A persistence error still owns and removes the temporary file.
        temporary
            .persist(path)
            .map(|_| ())
            .map_err(|error| DesignOptError::Io(format!("publish SVG plot: {error}")))
    }
}

/// Return a typed invalid-input error for plotting contracts.
fn invalid(message: &str) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}

/// Identify code points forbidden by XML 1.0, excluding allowed whitespace.
fn invalid_xml_character(character: char) -> bool {
    !matches!(character as u32, 0x9 | 0xA | 0xD | 0x20..=0xD7FF | 0xE000..=0xFFFD | 0x10000..=0x10FFFF)
}

/// Escape arbitrary valid text before inserting it into SVG elements or attributes.
fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// Track finite axis bounds without overflowing differences between opposite-sign extremes.
#[derive(Clone, Copy)]
struct Axis {
    low: f64,
    high: f64,
}

impl Axis {
    /// Choose explicit limits or finite sample extrema. Empty data uses [0, 1].
    fn from_values(values: impl Iterator<Item = f64>, limits: Option<(f64, f64)>) -> Self {
        if let Some((low, high)) = limits {
            return Self { low, high };
        }
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for value in values.filter(|value| value.is_finite()) {
            low = low.min(value);
            high = high.max(value);
        }
        if !low.is_finite() {
            return Self {
                low: 0.0,
                high: 1.0,
            };
        }
        if low == high {
            let margin = (low.abs() * 0.05).max(1.0);
            let lower = low - margin;
            let upper = high + margin;
            return Self {
                low: if lower.is_finite() { lower } else { low },
                high: if upper.is_finite() { upper } else { high },
            };
        }
        Self { low, high }
    }

    /// Map a finite value into axis fractions. Outside values stay outside the clip rectangle.
    /// Saturation limits extreme off-screen coordinates without moving them onto the boundary.
    fn fraction(self, value: f64) -> f64 {
        if value == self.low {
            return 0.0;
        }
        if value == self.high {
            return 1.0;
        }
        let scale = value
            .abs()
            .max(self.low.abs())
            .max(self.high.abs())
            .max(f64::MIN_POSITIVE);
        let numerator = value / scale - self.low / scale;
        let denominator = self.high / scale - self.low / scale;
        if denominator == 0.0 {
            return if value < self.low { -1.0e12 } else { 1.0e12 };
        }
        (numerator / denominator).clamp(-1.0e12, 1.0e12)
    }

    /// Return a convexly interpolated tick value without overflowing the axis span.
    fn tick(self, fraction: f64) -> f64 {
        self.low * (1.0 - fraction) + self.high * fraction
    }
}

/// An SVG document under construction with linear axes and a clipped data group.
struct Canvas {
    svg: String,
    x: Axis,
    y: Axis,
    width: f64,
    height: f64,
}

impl Canvas {
    /// Create a dark plot and five ticks per axis. All labels are XML escaped.
    fn new(options: &PlotOptions, x: Axis, y: Axis) -> Self {
        let width = options.width as f64 - 125.0;
        let height = options.height as f64 - 130.0;
        let mut svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\" viewBox=\"0 0 {} {}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"#111827\"/><g font-family=\"sans-serif\" font-size=\"12\" fill=\"#e5e7eb\"><text x=\"{}\" y=\"28\" text-anchor=\"middle\" font-size=\"18\">{}</text>",
            options.width,
            options.height,
            options.width,
            options.height,
            escape(&options.title),
            options.width / 2,
            escape(&options.title)
        );
        write!(svg, "<defs><clipPath id=\"data\"><rect x=\"85\" y=\"55\" width=\"{width}\" height=\"{height}\"/></clipPath></defs>").unwrap();
        for index in 0..=4 {
            let fraction = index as f64 / 4.0;
            let px = 85.0 + width * fraction;
            let py = 55.0 + height * (1.0 - fraction);
            write!(svg, "<path d=\"M{px:.3},55v{height:.3}M85,{py:.3}h{width:.3}\" stroke=\"#374151\" fill=\"none\"/><text x=\"{px:.3}\" y=\"{}\" text-anchor=\"middle\">{:.3e}</text><text x=\"78\" y=\"{:.3}\" text-anchor=\"end\">{:.3e}</text>", 55.0 + height + 20.0, x.tick(fraction), py + 4.0, y.tick(fraction)).unwrap();
        }
        write!(svg, "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\">{}</text><text transform=\"translate(18,{}) rotate(-90)\" text-anchor=\"middle\">{}</text><g clip-path=\"url(#data)\">", 85.0+width/2.0, options.height-20, escape(&options.x_label),55.0+height/2.0,escape(&options.y_label)).unwrap();
        Self {
            svg,
            x,
            y,
            width,
            height,
        }
    }

    /// Map one finite Cartesian pair into SVG screen coordinates.
    fn point(&self, x: f64, y: f64) -> (f64, f64) {
        (
            85.0 + self.width * self.x.fraction(x),
            55.0 + self.height * (1.0 - self.y.fraction(y)),
        )
    }

    /// Close the document and report item counts, including a visible omission note.
    fn finish(mut self, plotted: usize, skipped: usize) -> SvgPlot {
        write!(self.svg,"</g><text x=\"85\" y=\"45\" font-size=\"11\">plotted: {plotted}; omitted nonfinite: {skipped}</text></g></svg>").unwrap();
        SvgPlot {
            svg: self.svg,
            plotted,
            skipped,
        }
    }
}

/// Map a normalized finite scalar to a fixed blue-to-orange color without interpolating the data.
fn color(fraction: f64) -> String {
    let f = fraction.clamp(0.0, 1.0);
    format!(
        "#{:02x}{:02x}{:02x}",
        (59.0 + 190.0 * f) as u8,
        (130.0 - 15.0 * f) as u8,
        (246.0 - 224.0 * f) as u8
    )
}
