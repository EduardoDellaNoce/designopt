//! Native scalable vector graphics (SVG) for generic numerical inputs.
//!
//! Plot functions return SVG text without opening a window. Missing or nonfinite samples
//! are skipped and counted. Axes are linear unless `PlotOptions::x_scale` or `y_scale`
//! selects a logarithmic or symmetric logarithmic scale; the SSO run-history views set their own
//! logarithmic measure axes and axis break. These displays do not imply interpolation
//! accuracy, feasibility outside samples, or convergence of a numerical algorithm.
//! The separate [`output`] module creates run folders, writes a figure index page, and opens
//! a file in the default viewer for programs that save and show their figures. The [`animation`]
//! module writes numbered SVG frame sequences and, with the `gif-export` feature, GIF files.

#![doc = include_str!("../README.md")]

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// Frame sequences with a manifest and optional GIF export. Callers name it as `designopt_plotting::animation`.
pub mod animation;
// Progress frames of one-variable Bayesian optimization.
mod bayesian_progress;
mod candidate;
mod chart;
mod diagnostic;
mod engineering;
// Region-state evolution figures of component SSO runs (G017).
mod evolution;
mod field;
mod frame;
mod geometry;
pub mod output;
// Colorblind-safe categorical palettes: IBM, Okabe-Ito, and Paul Tol.
pub mod palettes;
mod panels;
// Result dashboards, per-variable summaries, scalarized-objective views, and Pareto archive views
// of point optimization, from plain data.
mod point_results;
// Stage views of differential evolution, genetic algorithms, and particle swarms.
mod population_stages;
mod progress;
// Styled projection figure (G022).
mod projection;
mod scene;
// SSO run-history comparison views (G016).
mod sso_comparison;
// Multi-panel figure frame of the SSO views.
mod sso_frame;
// Plain SSO run-history input types.
mod sso_history;
// Single-run SSO view suite (G015).
mod sso_metrics;
// Number text of the SSO views.
mod sso_text;
pub mod style;
// Model-driven surrogate figures that query a prediction closure.
mod surrogate_views;
mod truss_diagnostic;

pub use bayesian_progress::{
    AcquisitionZeroTest, BayesianAcquisitionPanel, BayesianCurve, BayesianFigureOptions,
    BayesianFrame, bayesian_frame_svg,
};
pub use candidate::{
    CandidateGridPlan, CandidatePlotOptions, CandidateSliceData, candidate_slice,
    candidate_slice_scene, candidate_slice_svg,
};
pub use chart::{
    BoxOverlay, ColorCategory, HistoryLine, HistoryOrder, HistoryRenderer, boxes_svg, heatmap_svg,
    history_svg, history_xy_svg, intervals_svg, scatter_svg, scatter_svg_colored,
    scatter_svg_colored_with_boxes,
};
pub use designopt_core::{DesignOptError, Result};
pub use diagnostic::{
    Band2d, CoordinateOrder, ReferenceLine, Series2d, SeriesStyle, diagnostic_svg,
};
pub use engineering::{
    population_svg, surrogate_calibration_svg, surrogate_residual_svg, surrogate_svg, truss_svg,
};
pub use evolution::{
    EvolutionLegend, EvolutionPanel, EvolutionRegion, EvolutionSampleClass, RegionState,
    RegionStyle, component_evolution_scene, component_evolution_svg,
};
pub use field::{
    ContourData, ContourSegment, FieldLimits, IsosurfaceData, LevelTriangle, contour_svg,
    contours_2d, isosurfaces_3d, level_crossings_1d,
};
pub(crate) use frame::{Canvas, Decor};
pub use geometry::{
    BoxSceneStyle, box_scene, convex_hull_scene, convex_hull_svg, ellipse_svg, ellipsoid_scene,
};
pub use panels::{box_history_svg, scatter_matrix_svg, svg_grid};
pub use point_results::{
    ContourLevels, DesignHistoryData, DesignVariableSummaryPlotOptions, GradientArrow,
    LandscapeData, ParetoArchiveData, ParetoArchivePlotOptions, PointHistoryData, PointResultData,
    PointResultFigure, PointResultPlotOptions, ResultPanel, ScalarizedObjectiveData,
    ScalarizedObjectivePlotOptions, SubplotStructure, design_variable_summaries_svg,
    pareto_archive_svg, point_optimization_results_svg, scalarized_objectives_svg,
};
pub use population_stages::{
    HighlightRing, MAX_CONNECTED_GROUPS, MAX_STAGE_PAIR_ROWS, MAX_SWARM_PANELS, ObjectiveGrid,
    PopulationStage, PopulationStageData, PopulationStageHistory, PopulationStageOptions,
    PopulationStageRecord, RingRole, STACK_TOLERANCE, StackNote, StageArrows, StageConnectors,
    StageHighlight, StageLayer, StageLegendEntry, StagePanel, population_stage_data,
    population_stage_svg,
};
pub use progress::{
    ConstraintProgressData, ConstraintProgressOptions, ConstraintRecord, ConstraintSlice,
    GradientProgressData, GradientProgressOptions, GradientStep, LineSearchSelection,
    LineSearchTrace, LineSearchTrial, ObjectiveProgressData, ObjectiveProgressOptions, PairContour,
    constraint_progress_svg, design_limits, gradient_progress_svg, line_search_progress_svg,
    objective_progress_pairs, objective_progress_svg,
};
pub use projection::{LineOptions, MarkerOptions, ProjectionData, ProjectionStyle, projection_svg};
pub use scene::{
    AzimuthRotationFrame, AzimuthRotationOptions, Camera3d, Label3d, Line3d, LinePattern, Point3d,
    Scene3d, SceneLegendEntry, SceneSymbol, Triangle3d, azimuth_rotation_frame, isosurface_scene,
    scene3d_svg,
};
pub use sso_comparison::{SsoComparisonOptions, SsoComparisonRun, sso_comparison_views};
pub use sso_history::{
    BOX_TIME_STAGES, COMPONENT_TIME_STAGES, GrowthTarget, NamedPlot, SsoBoxBounds, SsoPhase,
    SsoRunHistory, SsoRunKind, SsoStage, StageTimeSeries,
};
pub use sso_metrics::{SsoMetricOptions, sso_metric_views};
use std::io::Write as _;
pub use surrogate_views::{SectionPlotOptions, SectionPrediction, surrogate_sections_svg};
pub use truss_diagnostic::{
    TrussData, TrussLineStyle, TrussPlotOptions, TrussTextStyle, truss_diagnostic_svg,
};

/// Cartesian plot appearance, axis scales, and resource limits.
#[derive(Clone, Debug)]
pub struct PlotOptions {
    /// Text above the plot. Text is escaped; a power such as "^3" or "^-2" is drawn as a
    /// superscript, also in the axis labels and in `color_label`, so "volume (m^3)" reads as m³.
    pub title: String,
    /// Horizontal-axis label, escaped, with superscript powers as for `title`.
    pub x_label: String,
    /// Vertical-axis label, escaped, with superscript powers as for `title`.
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
    /// Label of the numerical color key, with units, such as "axial force (kN)".
    /// [`heatmap_svg`] and [`truss_svg`] color by caller values and draw this key. Empty text
    /// selects their generic labels "cell value" and "member value". [`contour_svg`] names its
    /// contoured quantity with it in a note ("contour levels of pressure (kPa)"). Other functions
    /// name their own keys and do not draw this label.
    pub color_label: String,
    /// One screen scale on both axes, so that one data unit has the same length horizontally and
    /// vertically. `None` keeps the rule of each plot function: geometry views (truss, ellipse,
    /// two-coordinate convex hull, surrogate parity, 3D scenes) always use one scale, and spatial
    /// views (scatter, boxes, heatmaps, contours, candidate slices) use one scale when both axis
    /// labels end with the same unit in parentheses, such as "(mm)". `Some(true)` or `Some(false)`
    /// sets it for the spatial views, for the surrogate parity plot, and for [`diagnostic_svg`];
    /// with `None`, `diagnostic_svg` keeps independent scales. Truss, ellipse,
    /// two-coordinate convex hull, and 3D views keep one scale. The contour and pairwise panels of
    /// [`point_optimization_results_svg`] use one scale when their two design spans differ by at
    /// most a factor of four (with bounds as design limits; otherwise independent scales), and the
    /// two-variable design panel of [`pareto_archive_svg`] and the projections of
    /// [`scalarized_objectives_svg`] keep independent scales; `Some(b)` sets one scale to `b` for
    /// these panels. The history panels of the point-result views, including
    /// the per-variable figures of [`design_variable_summaries_svg`], keep independent scales.
    /// With explicit `x_limits` and `y_limits`, no range can grow, so the data area shrinks and is
    /// centered instead; limits that would leave a data area under one pixel are an input error.
    /// `Some(true)` needs linear axes: one data unit has no fixed length on a logarithmic axis.
    pub equal_aspect: Option<bool>,
    /// Scale of the horizontal axis. Default [`AxisScale::Linear`].
    /// [`history_svg`], [`history_xy_svg`], and [`diagnostic_svg`] honor it. The point-result
    /// views ([`point_optimization_results_svg`], [`design_variable_summaries_svg`],
    /// [`scalarized_objectives_svg`], [`pareto_archive_svg`]) choose the scales of their panels
    /// from their `line_type` renderer instead. Every plot function other than the
    /// three honoring ones returns an input error for a scale that is not linear, so no scale is
    /// silently ignored. A record whose horizontal value is zero or negative on an [`AxisScale::Log`] axis
    /// has no position: it is omitted, counted in [`SvgPlot::skipped`], and named in the count note.
    /// `AxisScale::Log` with explicit `x_limits` needs a positive lower limit.
    pub x_scale: AxisScale,
    /// Scale of the vertical axis, with the rules of `x_scale` for vertical values and `y_limits`.
    /// Default [`AxisScale::Linear`].
    pub y_scale: AxisScale,
}

/// The default size gives text of 14 pixels on a 640-pixel width, the same ratio as the
/// Matplotlib defaults (10 pt on 6.4 in). Scaled to a 3.4 in journal column, the text is about
/// 5.4 pt and a 1.8-pixel line about 0.7 pt; set a smaller `width` and `height` for larger text
/// at that size. The SSO run-history views take a [`style::FigureColumn`] instead.
impl Default for PlotOptions {
    /// Return a 640 by 480 pixel plot on white, automatic linear axes (`AxisScale::Linear`), a
    /// 100000-item limit, the generic color-key label, and the equal-scale rule of each plot function.
    fn default() -> Self {
        Self {
            title: String::new(),
            x_label: "x".into(),
            y_label: "y".into(),
            width: 640,
            height: 480,
            x_limits: None,
            y_limits: None,
            max_points: 100_000,
            color_label: String::new(),
            equal_aspect: None,
            x_scale: AxisScale::Linear,
            y_scale: AxisScale::Linear,
        }
    }
}

impl PlotOptions {
    /// Validate finite increasing axes, image dimensions, nonzero item limit, bounded label
    /// lengths, and the axis scales.
    ///
    /// Errors (`InvalidInput`), in this order: too small dimensions or a zero item limit; nonfinite
    /// or not strictly increasing limits; long labels or invalid XML characters; a symmetric
    /// logarithmic threshold that is not finite and positive; a logarithmic axis with explicit
    /// limits whose lower limit is zero or negative; and `equal_aspect == Some(true)` with a scale
    /// that is not linear.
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
        if [&self.title, &self.x_label, &self.y_label, &self.color_label]
            .iter()
            .any(|text| text.len() > 4096 || text.chars().any(invalid_xml_character))
        {
            return Err(invalid(
                "plot labels exceed 4096 bytes or contain invalid XML characters",
            ));
        }
        let scales = [(self.x_scale, self.x_limits), (self.y_scale, self.y_limits)];
        for (scale, _) in scales {
            if let AxisScale::SymmetricLog { linear_threshold } = scale
                && !(linear_threshold.is_finite() && linear_threshold > 0.0)
            {
                return Err(invalid(
                    "the linear threshold of a symmetric logarithmic axis must be finite and positive",
                ));
            }
        }
        for (scale, limits) in scales {
            if scale == AxisScale::Log && limits.is_some_and(|(low, _)| low <= 0.0) {
                return Err(invalid("logarithmic axis limits must be positive"));
            }
        }
        if self.equal_aspect == Some(true)
            && (self.x_scale != AxisScale::Linear || self.y_scale != AxisScale::Linear)
        {
            return Err(invalid(
                "equal_aspect needs linear axes: set equal_aspect to false or both scales to linear",
            ));
        }
        Ok(())
    }

    /// Return the scale notes of the honoring plot functions: for each symmetric logarithmic axis,
    /// "horizontal scale: linear up to t, logarithmic above" or the same for the vertical axis.
    pub(crate) fn scale_notes(&self) -> Vec<String> {
        [(self.x_scale, "horizontal"), (self.y_scale, "vertical")]
            .into_iter()
            .filter_map(|(scale, axis)| match scale {
                AxisScale::SymmetricLog { linear_threshold } => Some(format!(
                    "{axis} scale: linear up to {}, logarithmic above",
                    frame::number(linear_threshold)
                )),
                _ => None,
            })
            .collect()
    }
}

/// Scale of one plot axis: where a data value lies along the axis.
///
/// Behavior: the position of a value between the axis limits `[low, high]` is the linear map of
/// its scaled value `s(v)` between `s(low)` and `s(high)`:
///
/// - `Linear`: `s(v) = v`.
/// - `Log`: `s(v) = log10(v)` for `v > 0`. A zero or negative value has no position.
/// - `SymmetricLog { linear_threshold: t }`: `s(v) = c v / t` for `|v| <= t`, and
///   `s(v) = sign(v) (c + log10(|v| / t))` beyond, with `c = 0.6 / (1 - 1/10) = 2/3`. Every finite
///   value has a position. The linear part `[0, t]` takes 2/3 of the length of one decade.
///
/// The symmetric logarithmic form is the Matplotlib transform of
/// `set_yscale("symlog", linthresh=t, linscale=0.6)`, which DesignOptPy uses, divided by `t`; the
/// division leaves every axis position unchanged and gives one decade the length 1 on both
/// logarithmic scales. [`history_svg`], [`history_xy_svg`], and [`diagnostic_svg`] honor the scales
/// of [`PlotOptions`]; there a value without a position is omitted, counted in
/// [`SvgPlot::skipped`], and named in the count note. A logarithmic axis labels its decades `10^k`;
/// a symmetric logarithmic axis labels 0 and `±10^k`, and these three functions name its
/// threshold in a note.
///
/// | `HistoryRenderer` | `line()` | `x_scale()` | `y_scale()` |
/// | --- | --- | --- | --- |
/// | `line` | `Straight` | `Linear` | `Linear` |
/// | `stairs` | `Step` | `Linear` | `Linear` |
/// | `stem` | `Stem` | `Linear` | `Linear` |
/// | `semilogx` | `Straight` | `Log` | `Linear` |
/// | `semilogy` | `Straight` | `Linear` | `Log` |
/// | `loglog` | `Straight` | `Log` | `Log` |
///
/// Theory: a logarithmic axis turns ratios into lengths. A history that falls from 10^4 to 1
/// shows each decade at the same height, so late progress stays readable, while a linear axis
/// presses the last values onto zero. The logarithm has no value at zero or below, so such
/// values cannot be shown. The symmetric logarithmic scale ("symlog") joins a linear part around
/// zero, where the logarithm fails, to logarithmic parts beyond the threshold, so zero, small
/// values, and large values share one axis. Its positions follow two rules, so a reader must know
/// the threshold; the figure names it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum AxisScale {
    /// Equal value differences get equal lengths. This is the default.
    #[default]
    Linear,
    /// Base-10 logarithmic: equal value ratios get equal lengths, so every decade has one length.
    /// Only positive values have a position.
    Log,
    /// Symmetric logarithmic: linear for `|v| <= linear_threshold` and logarithmic beyond it, for
    /// both signs. The linear part `[0, t]` takes 2/3 of the length of one decade (the DesignOptPy
    /// `linscale` 0.6, divided by `1 - 1/10` as Matplotlib does).
    SymmetricLog {
        /// Threshold `t` of the linear part, in data units; finite and positive. It is the
        /// Matplotlib `linthresh`.
        linear_threshold: f64,
    },
}

/// Length of the linear part `[0, t]` of a symmetric logarithmic axis, in decades: the
/// DesignOptPy `linscale` 0.6 divided by `1 - 1/10`, as in the Matplotlib transform.
const SYMLOG_LINEAR_DECADES: f64 = 0.6 / (1.0 - 0.1);

impl AxisScale {
    /// Return the shared name: `"linear"`, `"log"`, or `"symlog"` (the Matplotlib scale names).
    /// A name alone does not give the threshold of `SymmetricLog`, so no `from_name` exists.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Log => "log",
            Self::SymmetricLog { .. } => "symlog",
        }
    }

    /// Return `Log` when the finite values span more than two decades, otherwise `Linear`.
    ///
    /// Input: any values; nonfinite values are ignored.
    /// Output: `Log` when at least two finite values exist, all of them are positive, and the
    /// largest is more than 100 times the smallest (`max / min > 100`; a ratio that overflows to
    /// infinity counts as wide). A ratio of exactly 100 stays `Linear`.
    /// This is the wide-range rule of the DesignOptPy objective and SSO figures: a linear axis
    /// would press the small values of such data onto zero.
    pub fn log_if_wide(values: impl IntoIterator<Item = f64>) -> Self {
        let mut count = 0_usize;
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for value in values.into_iter().filter(|v| v.is_finite()) {
            if value <= 0.0 {
                return Self::Linear;
            }
            count += 1;
            low = low.min(value);
            high = high.max(value);
        }
        if count >= 2 && high / low > 100.0 {
            Self::Log
        } else {
            Self::Linear
        }
    }

    /// Return the scaled value `s(v)` of a value, or `None` when the value has no position.
    ///
    /// `Linear` returns every value unchanged, so linear figures keep their arithmetic exactly.
    /// `Log` returns `log10(v)` for a finite positive value and `None` otherwise. `SymmetricLog`
    /// returns the finite scaled value of every finite value and `None` for a nonfinite one.
    ///
    /// Overflow: the ratio `|v| / t` can exceed the `f64` range for a small threshold, for example
    /// `1e300 / 1e-300`, although its logarithm (600) is small. The logarithmic part then uses
    /// `log10(|v|) - log10(t)`, which is equal in exact arithmetic. Every other value keeps the
    /// ratio form.
    pub(crate) fn scaled(self, value: f64) -> Option<f64> {
        match self {
            Self::Linear => Some(value),
            Self::Log => (value.is_finite() && value > 0.0).then(|| value.log10()),
            Self::SymmetricLog { linear_threshold } => value.is_finite().then(|| {
                let ratio = value.abs() / linear_threshold;
                if ratio <= 1.0 {
                    SYMLOG_LINEAR_DECADES * (value / linear_threshold)
                } else {
                    let decades = if ratio.is_finite() {
                        ratio.log10()
                    } else {
                        value.abs().log10() - linear_threshold.log10()
                    };
                    value.signum() * (SYMLOG_LINEAR_DECADES + decades)
                }
            }),
        }
    }

    /// Return the data value of a scaled value: the inverse of [`AxisScale::scaled`].
    /// A result beyond the `f64` range is infinite.
    ///
    /// Overflow: on a symmetric logarithmic axis the power `10^(|s| - c)` can exceed the `f64`
    /// range although `t 10^(|s| - c)` does not, for example `1e-300 × 10^600`. The power then
    /// takes the exponent `|s| - c + log10(t)`, which is equal in exact arithmetic.
    pub(crate) fn unscaled(self, scaled: f64) -> f64 {
        match self {
            Self::Linear => scaled,
            Self::Log => 10f64.powf(scaled),
            Self::SymmetricLog { linear_threshold } => {
                if scaled.abs() <= SYMLOG_LINEAR_DECADES {
                    scaled / SYMLOG_LINEAR_DECADES * linear_threshold
                } else {
                    let decades = scaled.abs() - SYMLOG_LINEAR_DECADES;
                    let power = 10f64.powf(decades);
                    let magnitude = if power.is_finite() {
                        linear_threshold * power
                    } else {
                        10f64.powf(decades + linear_threshold.log10())
                    };
                    scaled.signum() * magnitude
                }
            }
        }
    }
}

/// SVG text with truthful counts of finite plotted items and omitted nonfinite items.
#[derive(Clone, Debug)]
pub struct SvgPlot {
    /// A self-contained XML document with inline presentation attributes.
    pub svg: String,
    /// Number of finite items emitted. Explicit axis clipping can hide some emitted items.
    pub plotted: usize,
    /// Number of items omitted because a required numerical value was not finite, or was zero or
    /// negative on a logarithmic axis.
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

/// Escape label text and write a power such as "^3" or "^-2" as a superscript, so units such as
/// "m^3" or "m s^-2" read as typeset units (m³, m s⁻²). A "^" without digits stays as it is.
fn label_markup(text: &str) -> String {
    let escaped = escape(text);
    let chars: Vec<char> = escaped.chars().collect();
    let mut out = String::with_capacity(escaped.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '^' {
            let sign = matches!(chars.get(i + 1), Some('-' | '\u{2212}'));
            let start = i + 1 + usize::from(sign);
            let digits = chars[start.min(chars.len())..]
                .iter()
                .take_while(|c| c.is_ascii_digit())
                .count();
            if digits > 0 {
                let power: String = chars[start..start + digits].iter().collect();
                out.push_str(&format!(
                    "<tspan baseline-shift=\"super\" font-size=\"75%\">{}{power}</tspan>",
                    if sign { "\u{2212}" } else { "" }
                ));
                i = start + digits;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Track finite axis bounds without overflowing differences between opposite-sign extremes.
#[derive(Clone, Copy, Debug)]
struct Axis {
    low: f64,
    high: f64,
}

impl Axis {
    /// Choose explicit limits or finite sample extrema of the scaled values of `scale`.
    ///
    /// Values without a position on that scale are ignored. The rules of [`Axis::from_values`]
    /// then act on the scaled values: on a logarithmic axis a constant value gets at least one
    /// decade on each side, and an axis without a positive value gets the decades `[1, 10]`.
    /// With `Linear`, this is [`Axis::from_values`].
    fn from_scaled_values(
        values: impl Iterator<Item = f64>,
        limits: Option<(f64, f64)>,
        scale: AxisScale,
    ) -> Self {
        // Validated limits always have a position: logarithmic limits are positive.
        let limits = limits.and_then(|(low, high)| Some((scale.scaled(low)?, scale.scaled(high)?)));
        Self::from_values(values.filter_map(|value| scale.scaled(value)), limits)
    }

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

    /// Return a convexly interpolated value without overflowing the axis span.
    fn tick(self, fraction: f64) -> f64 {
        self.low * (1.0 - fraction) + self.high * fraction
    }

    /// Widen both ends by `fraction` of the span, so markers at the data extremes stay whole.
    /// A widened end that is not finite keeps its original value.
    fn padded(self, fraction: f64) -> Self {
        let margin = (self.high * fraction - self.low * fraction).abs();
        let low = self.low - margin;
        let high = self.high + margin;
        Self {
            low: if low.is_finite() { low } else { self.low },
            high: if high.is_finite() { high } else { self.high },
        }
    }

    /// Return an axis with the same center and the given span, if both ends are finite.
    fn around_center(self, span: f64) -> Self {
        let center = self.tick(0.5);
        let (low, high) = (center - span / 2.0, center + span / 2.0);
        if low.is_finite() && high.is_finite() && low < high {
            Self { low, high }
        } else {
            self
        }
    }
}
