//! Native scalable vector graphics (SVG) for generic numerical inputs.
//!
//! Plot functions return SVG text without opening a window. Missing or nonfinite samples
//! are skipped and counted. Axes are linear unless [`AxesOptions::x_scale`] or
//! [`AxesOptions::y_scale`] selects another [`AxisScale`]. The solution space optimization (SSO)
//! run-history views set their own logarithmic measure axes and axis break, and the optimization
//! progress views choose the scale of each panel. A figure does not imply interpolation
//! accuracy, feasibility outside the samples, or convergence of a numerical algorithm.
//! [`output`] creates run folders, writes a figure index page, and opens a file in the default
//! viewer. [`animation`] writes numbered SVG frame sequences and, with the `gif-export` feature,
//! GIF files. [`FigureFormat`] names the saved figure formats; with the `figure-export` feature,
//! `FigureExporter` writes PNG copies of SVG figures.
//!
//! The five optimization progress views ([`gradient_progress_svg`], [`line_search_progress_svg`],
//! [`constraint_progress_svg`], [`objective_progress_svg`], and [`population_progress_svg`]) share
//! these rules. The animation frames of one data record share their SVG width, height, and axis
//! limits. Each view chooses the axis scale of each panel from the whole
//! record, so the static view and every frame keep one scale. These views take only
//! [`FigureOptions`]. Each data group of a panel carries a kebab-case `class`
//! attribute that names its legend role, such as `feasible-design` or `gradient-arrow`, so readers
//! and tests find the marks without colors. Legend symbols carry no role class.

#![doc = include_str!("../README.md")]

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

// Frame sequences with a manifest and optional GIF export.
pub mod animation;
// Progress frames of one-variable Bayesian optimization.
mod bayesian_progress;
// Batch comparison and sensitivity figures of several SSO runs, and their export folder names.
pub mod batch;
mod candidate;
mod chart;
// Contour lines of sampled fields beneath labeled series.
mod contour_overlay;
// Drawn coordinates of finished documents, kept in a band around the canvas.
mod coordinate_band;
mod diagnostic;
mod engineering;
// Region-state evolution figures of component SSO runs.
mod evolution;
// Saved figure formats and, with the `figure-export` feature, PNG copies of SVG figures.
mod export;
mod field;
// Bundled CMU Serif faces, text measurement, and the font subset of an SVG.
mod fonts;
mod frame;
mod geometry;
// Histograms of observed values with the NumPy bin rules.
mod histogram;
// Objective landscapes on a grid of two coordinates: evaluation cap, batches, reuse, and masking.
mod landscape;
// Progress figures of top-down active learning from retained rounds and model snapshots.
mod learning_progress;
pub mod output;
// Layered 2D geometry overlays: polygons, polylines, and markers.
mod overlay;
// Colorblind-safe categorical palettes: IBM, Okabe-Ito, and Paul Tol.
pub mod palettes;
mod panels;
// Result dashboards, per-variable summaries, scalarized-objective views, and Pareto archive views
// of point optimization, from plain data.
mod point_results;
// Stage views of differential evolution, genetic algorithms, and particle swarms.
mod population_stages;
mod progress;
// Styled projection figure.
mod projection;
mod scene;
// SSO run-history comparison views.
mod sso_comparison;
// Multi-panel figure frame of the SSO views.
mod sso_frame;
// Plain SSO run-history input types.
mod sso_history;
// Single-run SSO view suite.
mod sso_metrics;
// Number text of the SSO views.
mod sso_text;
pub mod style;
// Surrogate figures: model sections, cross-validation panels, and classifier training data.
mod surrogate_views;
mod truss_diagnostic;
// Truss structure figure with wall, loads, supports, sampled trusses, and region layers.
mod truss_structure;

pub use bayesian_progress::{
    AcquisitionZeroTest, BayesianAcquisitionPanel, BayesianCurve, BayesianFigureOptions,
    BayesianFrame, BayesianHistory, BayesianHistoryRecord, BayesianScoreKind, bayesian_frame_svg,
    bayesian_history_svg,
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
pub use contour_overlay::{ContourLayer, contour_overlay_svg};
pub use designopt_core::{DesignOptError, Result};
pub use diagnostic::{
    Band2d, CoordinateOrder, ReferenceLine, Series2d, SeriesStyle, diagnostic_svg,
    diagnostic_svg_with_note,
};
pub use engineering::{
    population_svg, surrogate_calibration_svg, surrogate_residual_svg, surrogate_svg,
    surrogate_validation_svg, truss_svg,
};
pub use evolution::{
    EvolutionLegend, EvolutionPanel, EvolutionRegion, EvolutionSampleClass, RegionState,
    RegionStyle, component_evolution_legend_height, component_evolution_scene,
    component_evolution_svg,
};
pub use export::{FigureFormat, png_raster_size};
// The PNG writer needs the renderer of the `figure-export` feature.
#[cfg(feature = "figure-export")]
pub use export::FigureExporter;
pub use field::{
    ContourData, ContourSegment, FieldLimits, IsosurfaceData, LevelTriangle, contour_svg,
    contours_2d, isosurfaces_3d, level_crossings_1d,
};
pub(crate) use frame::{Canvas, Decor};
pub use geometry::{
    BoxSceneStyle, ComponentProductMesh, box_scene, component_product_mesh, convex_hull_scene,
    convex_hull_svg, ellipse_svg, ellipsoid_scene,
};
pub use histogram::{
    HistogramBins, HistogramCounts, HistogramMarker, histogram_counts, histogram_svg,
};
pub use landscape::{
    LandscapeGrid, LandscapeOptions, ObjectiveBackground, check_landscape_budget,
    objective_landscape,
};
pub use learning_progress::{
    PlotDomain, ProgressFigure, ProgressHistory, ProgressPlotOptions, ProgressRound,
    ProgressSnapshot, top_down_iteration_progress_svg,
};
pub use overlay::{OverlayGeometry, OverlayLayer, OverlayOptions, overlay_svg};
pub use panels::{
    ComponentPlotOptions, MatrixLayout, MatrixPairs, box_history_svg, component_boxes_svg,
    component_regions_svg, scatter_matrix_svg, svg_grid, svg_grid_size, svg_grid_with_title,
};
pub use point_results::{
    ContourLevels, DesignHistoryData, DesignVariableSummaryPlotOptions, GradientArrow,
    LandscapeData, ParetoArchiveData, ParetoArchivePlotOptions, PointHistoryData, PointResultData,
    PointResultFigure, PointResultPlotOptions, ResultPanel, ScalarizedObjectiveData,
    ScalarizedObjectivePlotOptions, SubplotStructure, design_matrix_svg,
    design_variable_summaries_svg, pareto_archive_svg, point_optimization_results_svg,
    scalarized_objectives_svg,
};
pub use population_stages::{
    DifferentialStageAdaptation, HighlightRing, MAX_CONNECTED_GROUPS, MAX_STAGE_PAIR_ROWS,
    MAX_SWARM_PANELS, ObjectiveGrid, PopulationStage, PopulationStageData, PopulationStageHistory,
    PopulationStageOptions, PopulationStageRecord, RingRole, STACK_TOLERANCE, StackNote,
    StageArrows, StageConnectors, StageHighlight, StageLayer, StageLegendEntry, StagePanel,
    population_stage_data, population_stage_svg,
};
pub use progress::{
    ConstraintProgressData, ConstraintProgressOptions, ConstraintRecord, ConstraintSlice,
    GradientProgressData, GradientProgressOptions, GradientStep, LineSearchSelection,
    LineSearchTrace, LineSearchTrial, ObjectiveProgressData, ObjectiveProgressOptions,
    POPULATION_MATRIX_VARIABLES, PopulationFrame, PopulationProgressData,
    PopulationProgressOptions, WolfeTrace, WolfeTrial, constraint_progress_svg, design_limits,
    gradient_progress_svg, line_search_progress_svg, objective_progress_pairs,
    objective_progress_svg, population_matrix_pairs, population_progress_svg, wolfe_conditions_svg,
};
pub use projection::{
    LegendOptions, LineOptions, MarkerOptions, ProjectionData, ProjectionStyle, TextOptions,
    projection_svg,
};
pub use scene::{
    AzimuthRotationFrame, AzimuthRotationOptions, Camera3d, Label3d, Line3d, LineLayer,
    LinePattern, Point3d, PointRole, Scene3d, SceneLegendEntry, SceneMarker, SceneSymbol,
    Triangle3d, azimuth_rotation_frame, isosurface_scene, scene3d_svg,
};
// The GIF file of a turn needs the GIF writer of the `gif-export` feature.
#[cfg(feature = "gif-export")]
pub use scene::azimuth_rotation_gif;
pub use sso_comparison::{SsoComparisonOptions, SsoComparisonRun, sso_comparison_views};
pub use sso_history::{
    BOX_TIME_STAGES, COMPONENT_TIME_STAGES, GrowthTarget, NamedPlot, SsoBoxBounds, SsoPhase,
    SsoRunHistory, SsoRunKind, SsoStage, StageTimeSeries,
};
pub use sso_metrics::{SsoMetricOptions, sso_metric_views};
use std::io::Write as _;
pub use surrogate_views::{
    ClassLabels, CrossValidationData, CrossValidationPanels, CrossValidationPlotOptions,
    RegressionMetricsView, SectionPlotOptions, SectionPrediction, classifier_training_scene,
    classifier_training_svg, cross_validation_svg, surrogate_sections_svg,
};
pub use truss_diagnostic::{
    CompressionStyle, TrussData, TrussLineStyle, TrussPlotOptions, TrussTextStyle,
    truss_diagnostic_svg,
};
pub use truss_structure::{
    TrussDeformationOptions, TrussKeySymbol, TrussRegionLayer, TrussStructureData,
    TrussStructureOptions, truss_structure_scene, truss_structure_svg,
    truss_structure_with_regions_svg,
};

/// Figure appearance: title, size, text sizes, text markup, and the input limit.
///
/// Every view takes it. A view with Cartesian axes of its own choice also takes [`AxesOptions`];
/// a view that lays out its own panels takes only this record.
///
/// Text sizes are in pixels, the SVG user unit. A figure has 100 pixels per printed inch
/// ([`style::PIXELS_PER_INCH`]), so 1 point is 100/72 = 1.389 pixels. Each text of a figure belongs
/// to one of five size categories (`text_font_size`, `axes_font_size`, `label_font_size`,
/// `title_font_size`, `legend_font_size`). The defaults are the size table of [`style`] at the
/// full width: 10 points for general text, tick labels, and legends, 11 points for axis labels and
/// panel titles, and 12 points for figure titles. A text that the figures draw smaller or larger
/// than its category keeps its ratio to the category size. Layout bands (title, notes, legend rows, tick labels, axis
/// labels) grow with their text, so a larger size leaves a smaller data area. A text that no
/// longer fits gives an input error before any SVG is written, such as "figure is too small",
/// "figure is too narrow", or the 32768-pixel limit of a composed figure.
#[derive(Clone, Debug)]
pub struct FigureOptions {
    /// Text above the plot, escaped, with the markup of `interpreter`. Default: empty (no title).
    pub title: String,
    /// SVG width in pixels, at least 240 to leave room for the plot margins. Default: 640.
    pub width: u32,
    /// SVG height in pixels, at least 200 to leave room for the plot margins. Default: 396.
    pub height: u32,
    /// Maximum number of input points, intervals, cells, or members, at least 1. More input is an
    /// error; no silent subsampling occurs. Default: 100000.
    pub max_points: usize,
    /// Size of general text, in pixels; finite and positive. It covers direct line labels,
    /// annotation chips (such as truss member numbers and scene label chips), "interval
    /// unavailable" marks, axis-scale notes, and every other text without a category. Default:
    /// 13.89 (10 points).
    pub text_font_size: f64,
    /// Size of tick labels, in pixels; finite and positive. It covers the tick labels of axes and
    /// color keys and the numbers on scene box edges; the root `<g font-size>` of a figure carries
    /// it. Default: 13.89 (10 points).
    pub axes_font_size: f64,
    /// Size of axis labels, in pixels; finite and positive. It covers axis labels, color-key
    /// titles, scene axis names, and panel titles. Default: 15.28 (11 points).
    pub label_font_size: f64,
    /// Size of figure and grid titles, in pixels; finite and positive. Default: 16.67 (12 points).
    pub title_font_size: f64,
    /// Size of legend entries and of every figure note: the method notes under the title, the
    /// notes under the panels, and the count notes under the figure, in pixels; finite and
    /// positive. A legend row is 1.3 times this size high. Default: 13.89 (10 points).
    pub legend_font_size: f64,
    /// Markup rule of every title, axis label, color-key label, panel title, legend entry, and note
    /// of the figure, whether the caller or the figure writes it (see [`TextInterpreter`]). Scene
    /// labels ([`Label3d::text`]) stay plain text. Tick labels are numbers that the figure writes,
    /// so their powers of ten stay superscripts with both variants. Default:
    /// [`TextInterpreter::Tex`].
    pub interpreter: TextInterpreter,
    /// Width class of the size table. It scales the data line widths and marker sizes by
    /// [`style::FigureColumn::scale`]: 1 for `Full`, 0.8 for `Single`. Set it with
    /// [`FigureOptions::with_shape`], which also takes the width and the text sizes of the class.
    /// Default: [`style::FigureColumn::Full`].
    pub column: style::FigureColumn,
}

/// The default size is the full-width landscape figure of [`style::figure_size`] (width / height
/// is the golden ratio), 6.4 inches wide at 100 pixels per inch, with the full-width size table.
/// For a figure in one column of a two-column paper, use [`FigureOptions::with_shape`] with
/// [`style::FigureColumn::Single`]: it prints 3.4 inches wide with 8-point text. A 3D view or an
/// equal-scale view takes the square size of [`style::figure_size`] instead.
impl Default for FigureOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        let [width, height] = style::figure_size(
            style::FigureShape::GoldenLandscape,
            style::FigureColumn::Full,
        );
        Self {
            title: String::new(),
            width,
            height,
            max_points: 100_000,
            text_font_size: FigureText::STANDARD.text,
            axes_font_size: FigureText::STANDARD.axes,
            label_font_size: FigureText::STANDARD.label,
            title_font_size: FigureText::STANDARD.title,
            legend_font_size: FigureText::STANDARD.legend,
            interpreter: FigureText::STANDARD.interpreter,
            column: style::FigureColumn::Full,
        }
    }
}

impl FigureOptions {
    /// Return [`FigureOptions::default`] with `width` and `height` from [`style::figure_size`] and
    /// the text sizes and `column` of the width class.
    ///
    /// For example, `(FigureShape::Square, FigureColumn::Full)` gives 480 by 480 pixels, and
    /// `(FigureShape::GoldenLandscape, FigureColumn::Single)` gives 340 by 210 pixels with text,
    /// lines, and markers at 0.8 of their full size. Use it in a struct update for a 3D view:
    ///
    /// ```text
    /// FigureOptions {
    ///     title,
    ///     ..FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full)
    /// }
    /// ```
    pub fn with_shape(shape: style::FigureShape, column: style::FigureColumn) -> Self {
        let [width, height] = style::figure_size(shape, column);
        let text = FigureText::for_column(column);
        Self {
            width,
            height,
            text_font_size: text.text,
            axes_font_size: text.axes,
            label_font_size: text.label,
            title_font_size: text.title,
            legend_font_size: text.legend,
            column,
            ..Self::default()
        }
    }

    /// Check the options against the domains that the field docs state.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for the first failed check, in this order:
    /// - `width` under 240, `height` under 200, or `max_points` zero;
    /// - a title over 4096 bytes or with a character that XML 1.0 forbids;
    /// - a text size that is not finite and positive.
    pub fn validate(&self) -> Result<()> {
        if self.width < 240 || self.height < 200 || self.max_points == 0 {
            return Err(invalid("plot dimensions or item limit are invalid"));
        }
        validate_label(&self.title)?;
        let sizes = [
            self.text_font_size,
            self.axes_font_size,
            self.label_font_size,
            self.title_font_size,
            self.legend_font_size,
        ];
        if !sizes.iter().all(|size| size.is_finite() && *size > 0.0) {
            return Err(invalid("font sizes must be finite and positive"));
        }
        Ok(())
    }

    /// Set `width` and `height` from a physical figure size, at 100 pixels per inch
    /// ([`style::PIXELS_PER_INCH`]), rounded to whole pixels.
    ///
    /// `size` is `[width, height]` in `units`, two finite positive values. Each side becomes
    /// `(value * pixels_per_unit).round()`, with px 1, pt 100/72, in 100, cm 100/2.54, and mm
    /// 100/25.4. Other fields do not change, so the text sizes keep their pixel values and a
    /// smaller figure shows relatively larger text. The figure prints at the requested size when
    /// it is placed at 100 pixels per inch, the scale of all size tables of this crate. Rounding
    /// changes a side by at most half a pixel (0.13 mm).
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`], with no field changed, for a value that is not finite and
    /// positive, for a result under the 240 by 200 pixel minimum of [`FigureOptions::validate`],
    /// or for a result above `u32::MAX` pixels on a side.
    pub fn set_figure_size(&mut self, size: [f64; 2], units: LengthUnit) -> Result<()> {
        if !size.iter().all(|value| value.is_finite() && *value > 0.0) {
            return Err(invalid("size must contain two positive finite values"));
        }
        let factor = units.pixels_per_unit();
        let [width, height] = size.map(|value| (value * factor).round());
        if width < 240.0 || height < 200.0 {
            return Err(invalid(
                "figure size must convert to at least 240 by 200 pixels",
            ));
        }
        let largest = f64::from(u32::MAX);
        if width > largest || height > largest {
            return Err(invalid(
                "figure size must convert to at most 4294967295 pixels per side",
            ));
        }
        // Both sides are whole numbers in [200, u32::MAX], so the conversions are exact.
        self.width = width as u32;
        self.height = height as u32;
        Ok(())
    }

    /// Return the resolved text sizes and interpreter of these options.
    pub(crate) fn text(&self) -> FigureText {
        FigureText {
            text: self.text_font_size,
            axes: self.axes_font_size,
            label: self.label_font_size,
            title: self.title_font_size,
            legend: self.legend_font_size,
            interpreter: self.interpreter,
            scale: self.column.scale(),
        }
    }
}

/// Axis labels, limits, scales, and screen-scale rule of a view with one set of Cartesian axes.
///
/// A view that lays out its own panels chooses these values itself and does not take this record.
#[derive(Clone, Debug)]
pub struct AxesOptions {
    /// Horizontal-axis label, escaped, with the markup of [`FigureOptions::interpreter`].
    /// Default: `"x"`.
    pub x_label: String,
    /// Vertical-axis label, escaped, with the markup of [`FigureOptions::interpreter`].
    /// Default: `"y"`.
    pub y_label: String,
    /// Finite, strictly increasing horizontal bounds; outside values are clipped. Default: `None`
    /// (the range of the data).
    pub x_limits: Option<(f64, f64)>,
    /// Finite, strictly increasing vertical bounds; outside values are clipped. Default: `None`
    /// (the range of the data).
    pub y_limits: Option<(f64, f64)>,
    /// Scale of the horizontal axis. [`history_svg`], [`history_xy_svg`], and [`diagnostic_svg`]
    /// honor it. Every other view returns an input error for a scale that is not linear, so no
    /// scale is silently ignored. A record whose horizontal value is zero or negative on an
    /// [`AxisScale::Log`] axis has no position: it is omitted, counted in [`SvgPlot::skipped`],
    /// and named in the count note. `AxisScale::Log` with explicit `x_limits` needs a positive
    /// lower limit. Default: [`AxisScale::Linear`].
    pub x_scale: AxisScale,
    /// Scale of the vertical axis, with the rules of `x_scale` for vertical values and `y_limits`.
    /// Default: [`AxisScale::Linear`].
    pub y_scale: AxisScale,
    /// One screen scale on both axes, so that one data unit has the same length horizontally and
    /// vertically. Default: `None`, the rule of each view:
    ///
    /// - Truss, ellipse, two-coordinate convex hull, surrogate parity, and 3D views use one scale.
    /// - Spatial views (scatter, boxes, heatmaps, contours, contour overlays, candidate slices,
    ///   geometry overlays) use one scale when both axis labels end with the same unit in
    ///   parentheses, such as "(mm)".
    /// - [`diagnostic_svg`] keeps independent scales.
    ///
    /// `Some(b)` sets one scale to `b` for the spatial views, the surrogate parity plot, and
    /// [`diagnostic_svg`]. Truss, ellipse, two-coordinate convex hull, and 3D views always keep
    /// one scale. With explicit `x_limits` and `y_limits`, no range can grow, so the data area
    /// shrinks and is centered instead; limits that would leave a data area under one pixel are an
    /// input error. `Some(true)` needs linear axes: one data unit has no fixed length on a
    /// logarithmic axis.
    pub equal_aspect: Option<bool>,
    /// Number of legend columns, at least 1, filled row by row. `Some(1)` gives each entry its
    /// own row. [`diagnostic_svg`] honors it; the other views choose the legend layout of their
    /// content. A grid wider than the figure falls back to the automatic layout, in entry order.
    /// Default: `None` (the most columns that fit the figure width).
    pub legend_columns: Option<usize>,
}

impl Default for AxesOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            x_label: "x".into(),
            y_label: "y".into(),
            x_limits: None,
            y_limits: None,
            x_scale: AxisScale::Linear,
            y_scale: AxisScale::Linear,
            equal_aspect: None,
            legend_columns: None,
        }
    }
}

impl AxesOptions {
    /// Check the options against the domains that the field docs state.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for the first failed check, in this order:
    /// - limits that are not finite or not strictly increasing;
    /// - a label over 4096 bytes or with a character that XML 1.0 forbids;
    /// - a symmetric logarithmic threshold that is not finite and positive;
    /// - a logarithmic axis with explicit limits whose lower limit is zero or negative;
    /// - `equal_aspect == Some(true)` with a scale that is not linear;
    /// - `legend_columns == Some(0)`.
    pub fn validate(&self) -> Result<()> {
        for (low, high) in [self.x_limits, self.y_limits].into_iter().flatten() {
            if !low.is_finite() || !high.is_finite() || low >= high {
                return Err(invalid(
                    "axis limits must be finite and strictly increasing",
                ));
            }
        }
        validate_label(&self.x_label)?;
        validate_label(&self.y_label)?;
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
        if self.legend_columns == Some(0) {
            return Err(invalid("legend_columns must be at least 1"));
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

/// Return the input error "plot labels exceed 4096 bytes or contain invalid XML characters" for a
/// title or label text over 4096 bytes or with a character that XML 1.0 forbids.
pub(crate) fn validate_label(text: &str) -> Result<()> {
    if text.len() > 4096 || text.chars().any(invalid_xml_character) {
        return Err(invalid(
            "plot labels exceed 4096 bytes or contain invalid XML characters",
        ));
    }
    Ok(())
}

/// Whether text markup in titles and labels is processed.
///
/// [`FigureOptions::interpreter`] selects it and names the texts that carry markup. Every text is
/// XML-escaped with both variants. Full LaTeX typesetting needs an external engine that an SVG
/// writer does not have, so no LaTeX variant exists.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TextInterpreter {
    /// Process the TeX mathematics spans and power notation of every caller text. Default.
    ///
    /// A span between two dollar signs is mathematics, as in a Matplotlib label: `$V_{box}$`
    /// draws V in italics with an upright subscript "box". Inside a span, `_x` or `_{...}` is a
    /// subscript and `^x` or `^{...}` a superscript; a single letter is an italic variable, a run
    /// of two or more letters is an upright word (`after`, `ds`), and a hyphen is a minus sign.
    /// A single lowercase Greek letter, as in `$α$`, becomes its mathematical italic letter
    /// (`𝛼`, U+1D6FC), the TeX math italic of the bundled Latin Modern Math subset: the text
    /// italic α of CMU Serif reads as the letter "a". A capital Greek letter stays upright, as
    /// in TeX. `\mathrm{...}` keeps its letters upright, and `\ ` and `\,` are a space. Outside the
    /// spans, a power such as "^3" or "^-2" is a superscript, so "m^3" or "m s^-2" read as typeset
    /// units (m³, m s⁻²); a "^" without digits stays. `\$` is a literal dollar sign that does not
    /// open or close a span. An unpaired dollar sign and other TeX commands stay literal text.
    #[default]
    Tex,
    /// Show every character literally: "m^3" stays "m^3".
    None,
}

impl TextInterpreter {
    /// Return the shared name: `"tex"` or `"none"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Tex => "tex",
            Self::None => "none",
        }
    }

    /// Return the interpreter that a name selects under the rule of
    /// [`designopt_core::choice_names`]. `"latex"` and every other name give `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["tex", "none"]) {
            Some("tex") => Some(Self::Tex),
            Some("none") => Some(Self::None),
            _ => Option::None,
        }
    }
}

/// Physical length units of a figure size for [`FigureOptions::set_figure_size`].
///
/// The SVG user unit is the pixel, 1/100 printed inch ([`style::PIXELS_PER_INCH`]).
/// Screen-relative units (a fraction of the screen, or a multiple of the system font size) do not
/// exist: an SVG file has no screen and no system font.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LengthUnit {
    /// The pixel, 1/100 printed inch: the SVG user unit. Default.
    #[default]
    Pixels,
    /// The typographic point, 1/72 inch.
    Points,
    /// The inch, 2.54 centimeters.
    Inches,
    /// The centimeter, 1/2.54 inch.
    Centimeters,
    /// The millimeter, 1/25.4 inch.
    Millimeters,
}

impl LengthUnit {
    /// Return the shared name: `"px"`, `"pt"`, `"in"`, `"cm"`, or `"mm"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pixels => "px",
            Self::Points => "pt",
            Self::Inches => "in",
            Self::Centimeters => "cm",
            Self::Millimeters => "mm",
        }
    }

    /// Return the unit that a name selects under the rule of [`designopt_core::choice_names`].
    /// Long spellings such as `"inches"` give `None`.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["px", "pt", "in", "cm", "mm"]) {
            Some("px") => Some(Self::Pixels),
            Some("pt") => Some(Self::Points),
            Some("in") => Some(Self::Inches),
            Some("cm") => Some(Self::Centimeters),
            Some("mm") => Some(Self::Millimeters),
            _ => None,
        }
    }

    /// Return the SVG pixels in one unit: 1, 100/72, 100, 100/2.54, or 100/25.4.
    fn pixels_per_unit(self) -> f64 {
        let inch = style::PIXELS_PER_INCH;
        match self {
            Self::Pixels => 1.0,
            Self::Points => inch / 72.0,
            Self::Inches => inch,
            Self::Centimeters => inch / 2.54,
            Self::Millimeters => inch / 25.4,
        }
    }
}

/// Resolved text sizes, line scale, and markup rule of one figure: the five size categories of
/// [`FigureOptions`] in pixels, the [`style::FigureColumn::scale`] of its data lines and markers,
/// and its [`TextInterpreter`].
///
/// Every renderer takes its font sizes, line widths, and marker sizes from this record, so no
/// literal size remains in a renderer. [`FigureOptions::text`] fills it; views without
/// [`FigureOptions`] use [`FigureText::for_column`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FigureText {
    /// General text: notes, annotation chips, and every text without a category.
    pub(crate) text: f64,
    /// Tick labels of axes and color keys; the root `<g font-size>`.
    pub(crate) axes: f64,
    /// Axis labels, color-key titles, scene axis names, and panel captions.
    pub(crate) label: f64,
    /// Figure and grid titles.
    pub(crate) title: f64,
    /// Legend entries and notes.
    pub(crate) legend: f64,
    /// Markup rule of titles and labels.
    pub(crate) interpreter: TextInterpreter,
    /// Factor on the data line widths and marker sizes of the full-width table.
    pub(crate) scale: f64,
}

impl FigureText {
    /// The full-width size table with [`TextInterpreter::Tex`], the single source of the
    /// [`FigureOptions::default`] values.
    pub(crate) const STANDARD: Self = Self::for_column(style::FigureColumn::Full);

    /// Return the size table of a width class in pixels, with [`TextInterpreter::Tex`]: general
    /// text, tick labels, and legend entries [`style::FONT_SIZE`] points, axis labels
    /// [`style::LABEL_SIZE_FACTOR`] times that, and titles [`style::TITLE_SIZE_FACTOR`] times
    /// that, all scaled by [`style::FigureColumn::scale`].
    pub(crate) const fn for_column(column: style::FigureColumn) -> Self {
        let base = style::FONT_SIZE * style::PIXELS_PER_POINT * column.scale();
        Self {
            text: base,
            axes: base,
            label: base * style::LABEL_SIZE_FACTOR,
            title: base * style::TITLE_SIZE_FACTOR,
            legend: base,
            interpreter: TextInterpreter::Tex,
            scale: column.scale(),
        }
    }

    /// Return the width of a data line in pixels: [`style::LINE_WIDTH`] points times the scale
    /// (2.08 pixels at the full width).
    pub(crate) fn line_width(self) -> f64 {
        style::LINE_WIDTH * style::PIXELS_PER_POINT * self.scale
    }

    /// Return the width of a line among many (a dense history or many overlapping paths) in
    /// pixels: 0.7 data line widths, so neighboring lines stay apart.
    pub(crate) fn dense_line_width(self) -> f64 {
        0.7 * self.line_width()
    }

    /// Return the radius of a data marker in pixels: half of [`style::MARKER_SIZE`] points times
    /// the scale (3.13 pixels at the full width).
    pub(crate) fn marker_radius(self) -> f64 {
        0.5 * style::MARKER_SIZE * style::PIXELS_PER_POINT * self.scale
    }

    /// Escape label text and apply the markup of the interpreter (see [`label_markup`]).
    pub(crate) fn markup(self, text: &str) -> String {
        label_markup(text, self.interpreter)
    }

    /// Return the height of one legend row in pixels: the legend size and the row gap
    /// [`style::LEGEND_ROW_GAP`], 1.3 legend sizes (18.06 at the full width).
    pub(crate) fn legend_row(self) -> f64 {
        (1.0 + style::LEGEND_ROW_GAP) * self.legend
    }
}

/// Scale of one plot axis: where a data value lies along the axis.
///
/// The position of a value between the axis limits `[low, high]` is the linear map of its scaled
/// value `s(v)` between `s(low)` and `s(high)`:
///
/// - `Linear`: `s(v) = v`.
/// - `Log`: `s(v) = log10(v)` for `v > 0`. A zero or negative value has no position.
/// - `SymmetricLog { linear_threshold: t }`: `s(v) = c v / t` for `|v| <= t`, and
///   `s(v) = sign(v) (c + log10(|v| / t))` beyond, with `c = 0.6 / (1 - 1/10) = 2/3`. Every finite
///   value has a position. The linear part `[0, t]` takes 2/3 of the length of one decade.
///
/// The symmetric logarithmic form is the Matplotlib transform of
/// `set_yscale("symlog", linthresh=t, linscale=0.6)` divided by `t`; the division leaves every
/// axis position unchanged and gives one decade the length 1 on both logarithmic scales.
/// [`AxesOptions::x_scale`] names the plot functions that honor a caller scale; there a value
/// without a position is omitted and counted. A logarithmic axis labels its decades `10^k`; a
/// symmetric logarithmic axis labels 0 and `±10^k`, and the figure names its threshold in a note.
/// [`HistoryRenderer`] maps the renderer names to scales.
///
/// A logarithmic axis turns ratios into lengths. A history that falls from 10^4 to 1 shows each
/// decade at the same height, so late progress stays readable, while a linear axis presses the
/// last values onto zero. The logarithm has no value at zero or below, so such values cannot be
/// shown. The symmetric logarithmic scale ("symlog") joins a linear part around zero, where the
/// logarithm fails, to logarithmic parts beyond the threshold, so zero, small values, and large
/// values share one axis. Its positions follow two rules, so a reader must know the threshold.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum AxisScale {
    /// Equal value differences get equal lengths. This is the default.
    #[default]
    Linear,
    /// Base-10 logarithmic: equal value ratios get equal lengths, so every decade has one length.
    /// Only positive values have a position.
    Log,
    /// Symmetric logarithmic: linear for `|v| <= linear_threshold` and logarithmic beyond it, for
    /// both signs. The linear part `[0, t]` takes 2/3 of the length of one decade (the Matplotlib
    /// `linscale` 0.6, divided by `1 - 1/10`).
    SymmetricLog {
        /// Threshold `t` of the linear part, in data units; finite and positive. It is the
        /// Matplotlib `linthresh`.
        linear_threshold: f64,
    },
}

/// Length of the linear part `[0, t]` of a symmetric logarithmic axis, in decades: the
/// Matplotlib `linscale` 0.6 divided by `1 - 1/10`.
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
    /// Nonfinite values are ignored. The result is `Log` when at least two finite values exist,
    /// all of them are positive, and `max / min > 100` (a ratio that overflows to infinity counts
    /// as wide). A ratio of exactly 100 stays `Linear`. The objective and SSO figures use this
    /// rule, because a linear axis would press the small values of such data onto zero.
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
///
/// In a figure of this crate, every drawn coordinate lies near the canvas: an element with a coordinate more than
/// twice the larger figure side outside the canvas is clipped to the band one figure side around it. The clipping
/// keeps the visible part of each line and fill (within 0.01 px for endpoints up to about 1e28 px) and the dash phase
/// of each dashed line; it removes markers and texts that cannot reach the band. A figure without such a coordinate
/// keeps its exact SVG text. A renderer that computes in 32-bit floats, such as `resvg`, can therefore draw every figure.
#[derive(Clone, Debug)]
pub struct SvgPlot {
    /// A self-contained XML document with inline presentation attributes.
    pub svg: String,
    /// Number of finite items drawn. Explicit axis clipping can hide some drawn items. It includes
    /// the culled back faces of [`SvgPlot::hidden_back_faces`], which belong to drawn surfaces.
    pub plotted: usize,
    /// Number of items omitted because a required numerical value was not finite, or was zero or
    /// negative on a logarithmic axis. A figure can still draw such an item as reference geometry
    /// without the missing value, as [`truss_diagnostic_svg`] does.
    pub skipped: usize,
    /// Number of surface triangles that `plotted` counts but the document does not write: back
    /// faces of closed translucent surfaces, which nearer front faces of the same surfaces always
    /// cover (back-face culling, see [`scene3d_svg`]). Zero for every figure without such surfaces.
    pub hidden_back_faces: usize,
}

impl SvgPlot {
    /// Write the complete SVG text to `path`, replacing an existing file.
    ///
    /// The parent directory must exist. The bytes go to a unique temporary sibling first, which
    /// then replaces the destination directory entry, so a handled failure keeps the old file and
    /// removes the temporary file. An existing symbolic link is replaced; its target is unchanged.
    /// The write is not crash-durable and does not coordinate concurrent writers. On Unix, the file
    /// has the owner-only mode (0600) of the temporary file; the permissions of the previous
    /// destination are not kept.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::Io`] when the temporary file cannot be created or written, or when the
    /// replacement fails.
    pub fn write(&self, path: impl AsRef<std::path::Path>) -> Result<()> {
        let path = path.as_ref();
        let mut temporary = staged_sibling(path, ".designopt-svg-")
            .map_err(|error| DesignOptError::Io(format!("stage SVG plot: {error}")))?;
        temporary
            .write_all(self.svg.as_bytes())
            .map_err(|error| DesignOptError::Io(format!("write SVG plot: {error}")))?;
        // Publish only completed bytes. A failed publication removes the temporary file.
        persist_staged(temporary, path)
            .map_err(|error| DesignOptError::Io(format!("publish SVG plot: {error}")))
    }

    /// Return the figure size `[width, height]` in SVG pixels, read from the root `width` and
    /// `height` attributes.
    ///
    /// Use it with [`png_raster_size`] to check the size of a PNG copy before it is written.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] when the text does not start with an `<svg ` element, or
    /// when its `width` or `height` is missing or not an integer.
    pub fn size(&self) -> Result<[u32; 2]> {
        let end = self
            .svg
            .find('>')
            .filter(|_| self.svg.starts_with("<svg "))
            .ok_or_else(|| invalid("the plot is not a generated SVG document"))?;
        let root = &self.svg[..end];
        Ok([
            panels::dimension(root, "width")?,
            panels::dimension(root, "height")?,
        ])
    }

    /// Return a copy whose SVG embeds the CMU Serif glyphs that its text uses, so that every
    /// viewer shows the figure in CMU Serif.
    ///
    /// A figure names its fonts only ([`style::FONT_FAMILY`]), so a viewer without CMU Serif shows
    /// a fallback font. The copy adds a `<defs>` element after the root `<title>` with one
    /// `@font-face` rule per used face (Roman, Italic): an OpenType font with only the used glyphs,
    /// as a base64 `data:` URL. The counts and all other text stay the same. A typical figure grows
    /// by about 20 to 40 kB. A character that CMU Serif lacks keeps its fallback font, and bold
    /// text shows the Roman glyphs made bold by the viewer.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] when the text does not start with an `<svg` element.
    ///
    /// # Notes
    ///
    /// The SIL Open Font License of CMU Serif allows an embedded subset in a document without the
    /// license text (OFL FAQ 1.1). The subset leaves out the kerning table, so a viewer places the
    /// glyphs at their plain advance widths, the widths that the layout of this crate measures.
    pub fn with_embedded_font(&self) -> Result<Self> {
        Ok(Self {
            svg: fonts::embed_font_subset(&self.svg)?,
            ..self.clone()
        })
    }

    /// Return a copy with an accessible name and description that state what the figure shows.
    ///
    /// A figure names itself from its title or its axis labels, which state the topic but not the
    /// result. A caller that knows the result, such as the training counts of a classifier, writes
    /// it here. A non-empty `title` replaces the text of the root `<title>`. A non-empty
    /// `description` becomes a `<desc>` element after it, which the root references with
    /// `aria-describedby`, so a screen reader reads it with the name. Both are plain text, one
    /// line each; the method escapes them. The drawing and the counts stay the same.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] when the text does not start with an `<svg` element
    /// followed by its `<title>`, when the figure already has a description, or when `title` or
    /// `description` holds a line break or a character that XML 1.0 forbids.
    pub fn with_description(&self, title: &str, description: &str) -> Result<Self> {
        for text in [title, description] {
            if text.contains(['\n', '\r']) || text.chars().any(invalid_xml_character) {
                return Err(invalid(
                    "a figure title or description must be one line of valid XML text",
                ));
            }
        }
        let root_end = self
            .svg
            .find('>')
            .filter(|_| self.svg.starts_with("<svg "))
            .ok_or_else(|| invalid("the plot is not a generated SVG document"))?;
        let root = &self.svg[..root_end];
        if root.contains("aria-describedby") {
            return Err(invalid("the figure already has a description"));
        }
        let rest = &self.svg[root_end + 1..];
        let name_end = rest
            .strip_prefix("<title>")
            .and_then(|after| after.find("</title>"))
            .ok_or_else(|| invalid("the figure root has no <title> element"))?;
        let name = &rest["<title>".len()..][..name_end];
        let after_title = &rest["<title>".len() + name_end + "</title>".len()..];
        let name = if title.trim().is_empty() {
            name.to_string()
        } else {
            escape(title.trim())
        };
        let (attribute, desc) = if description.trim().is_empty() {
            ("", String::new())
        } else {
            (
                " aria-describedby=\"figure-description\"",
                format!(
                    "<desc id=\"figure-description\">{}</desc>",
                    escape(description.trim())
                ),
            )
        };
        Ok(Self {
            svg: format!("{root}{attribute}><title>{name}</title>{desc}{after_title}"),
            ..self.clone()
        })
    }
}

/// Create an empty temporary sibling of `path` whose file name starts with `prefix`.
///
/// A sibling uses the same filesystem, so [`persist_staged`] can rename it onto `path`. The sibling is created in
/// the extended-length form of the parent folder (see [`designopt_core::extended_length_path`]), so the rename
/// also works on Windows when a path has more than 260 characters. Creating the sibling never creates a missing
/// parent folder; a `path` without a parent folder has the current folder as its parent. Errors: the error of
/// [`designopt_core::extended_length_path`] or of the file creation.
pub(crate) fn staged_sibling(
    path: &std::path::Path,
    prefix: &str,
) -> std::io::Result<tempfile::NamedTempFile> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    tempfile::Builder::new()
        .prefix(prefix)
        .tempfile_in(designopt_core::extended_length_path(parent)?)
}

/// Persist a complete temporary file at `path`, and retry a rename that Windows refuses for a short time.
///
/// Inputs: a temporary sibling of `path` from [`staged_sibling`] that holds the complete bytes, and the
/// destination path. The rename uses the extended-length form of `path`, as the sibling does. An existing
/// file at `path` is replaced. Output: `Ok(())` after the rename. Errors: the `tempfile::PersistError` of the
/// last `NamedTempFile::persist` attempt, so the error text is the text of one `persist` call; dropping the
/// error removes the temporary file. The retry rule is the one of [`designopt_core::retry_staged_rename`]: on
/// Windows, up to 1.91 s of waits after an access-denied error or a sharing violation; elsewhere one attempt.
pub(crate) fn persist_staged(
    temporary: tempfile::NamedTempFile,
    path: &std::path::Path,
) -> std::result::Result<(), tempfile::PersistError> {
    // `tempfile` passes the destination to Windows unchanged, so it needs the extended-length form.
    let path = match designopt_core::extended_length_path(path) {
        Ok(path) => path,
        Err(error) => {
            return Err(tempfile::PersistError {
                error,
                file: temporary,
            });
        }
    };
    // A failed persist returns the temporary file, so the next attempt can repeat the rename.
    let mut staged = Some(temporary);
    designopt_core::retry_staged_rename(|| {
        let file = staged
            .take()
            .expect("each failed attempt returns the temporary file");
        file.persist(&path).map(|_| ()).map_err(|failure| {
            staged = Some(failure.file);
            failure.error
        })
    })
    // Rebuild the error of the last attempt with its file, as one `persist` call returns it.
    .map_err(|error| tempfile::PersistError {
        error,
        file: staged
            .take()
            .expect("the failed last attempt returned the temporary file"),
    })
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

/// Return the accessible name of a figure root `<title>` as escaped plain text: `title` without
/// its mathematics markup, or `fallback` when the title is empty.
///
/// A root with `role="img"` needs a name, or a screen reader announces an unnamed image. The name
/// is one line: the line breaks of wrapped labels become spaces.
pub(crate) fn figure_name(title: &str, fallback: impl FnOnce() -> String) -> String {
    let name = plain_text(title);
    let name = if name.is_empty() {
        plain_text(&fallback())
    } else {
        name
    };
    escape(&name)
}

/// Return caller text of the TeX interpreter (see [`TextInterpreter::Tex`]) as plain one-line
/// text, unescaped. A mathematics span loses its markup and writes its scripts as Unicode
/// characters; outside the spans, only powers become superscripts, so "growth_rate" keeps its
/// underscore. White space, line breaks included, becomes one space.
fn plain_text(text: &str) -> String {
    // Positions of the dollar signs that open or close a span; an unpaired last one stays.
    let chars: Vec<char> = text.chars().collect();
    let mut signs: Vec<usize> = (0..chars.len())
        .filter(|&i| chars[i] == '$' && (i == 0 || chars[i - 1] != '\\'))
        .collect();
    if signs.len() % 2 == 1 {
        signs.pop();
    }
    let mut out = String::new();
    let mut start = 0;
    for pair in signs.chunks(2) {
        let outside: String = chars[start..pair[0]].iter().collect();
        out.push_str(&plain_scripts(&outside.replace("\\$", "$"), false));
        let math: String = chars[pair[0] + 1..pair[1]].iter().collect();
        let math = math
            .replace("\\mathrm", "")
            .replace("\\,", " ")
            .replace("\\ ", " ");
        out.extend(
            plain_scripts(&math, true)
                .chars()
                .filter(|c| !matches!(c, '{' | '}')),
        );
        start = pair[1] + 1;
    }
    let rest: String = chars[start..].iter().collect();
    out.push_str(&plain_scripts(&rest.replace("\\$", "$"), false));
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Return `text` with each script of TeX notation (`_1`, `_{12}`, `^{-2}`) written in Unicode
/// subscript or superscript characters, so a plain name reads "x₁" and not "x1". In a
/// mathematics span (`math`), a script with a character that has no such form, such as `_{box}`,
/// stays as its plain characters. Outside a span, only a power of digits (`^3`, `^-2`) is a
/// script; every other `_` and `^` stays.
fn plain_scripts(text: &str, math: bool) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        // End of a power of digits that starts at `k` (an optional minus sign, then digits).
        let power = |k: usize| {
            let sign = usize::from(matches!(chars.get(k), Some('-' | '\u{2212}')));
            let digits = chars[(k + sign).min(chars.len())..]
                .iter()
                .take_while(|d| d.is_ascii_digit())
                .count();
            (digits > 0).then_some(k + sign + digits)
        };
        let script = if math && (c == '_' || c == '^') && i + 1 < chars.len() {
            Some(if chars[i + 1] == '{' {
                let close = chars[i + 1..]
                    .iter()
                    .position(|&d| d == '}')
                    .map_or(chars.len(), |k| i + 1 + k);
                (
                    chars[i + 2..close].iter().collect::<String>(),
                    (close + 1).min(chars.len()),
                )
            } else {
                (chars[i + 1].to_string(), i + 2)
            })
        } else if !math && c == '^' {
            power(i + 1).map(|end| (chars[i + 1..end].iter().collect(), end))
        } else {
            None
        };
        let Some((argument, next)) = script else {
            out.push(c);
            i += 1;
            continue;
        };
        let converted: Option<String> = argument
            .chars()
            .map(|d| match (d, c == '_') {
                ('0'..='9', true) => char::from_u32(0x2080 + (d as u32 - '0' as u32)),
                ('0'..='9', false) => Some(
                    ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'][d as usize - '0' as usize],
                ),
                ('+', true) => Some('₊'),
                ('-' | '\u{2212}', true) => Some('₋'),
                ('+', false) => Some('⁺'),
                ('-' | '\u{2212}', false) => Some('⁻'),
                _ => None,
            })
            .collect();
        out.push_str(&converted.unwrap_or(argument));
        i = next;
    }
    out
}

/// Return the plain name "`y` against `x`" of a plot from its axis names; a single name when the
/// other is empty, and "Plot" when both are empty.
///
/// The root `<title>` of a panel uses it when the panel has no title. Panels that hide a shared
/// axis label pass the hidden name here, so the `<title>` names both axes.
pub(crate) fn axes_name(y: &str, x: &str) -> String {
    // A label with a line break reads as one line in the name.
    let (y, x) = (y.replace('\n', " "), x.replace('\n', " "));
    match (y.trim().is_empty(), x.trim().is_empty()) {
        (false, false) => format!("{y} against {x}"),
        (false, true) => y,
        (true, false) => x,
        (true, true) => "Plot".into(),
    }
}

/// Reverse [`escape`] for the five entities that it writes.
pub(crate) fn unescape(text: &str) -> String {
    text.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// Return the text of the root `<title>` of a generated SVG document, still escaped; `None` when
/// the root has no title element right after its start tag.
pub(crate) fn root_title(svg: &str) -> Option<&str> {
    let end = svg.find('>')?;
    let rest = svg[end + 1..].strip_prefix("<title>")?;
    Some(&rest[..rest.find("</title>")?])
}

/// Return the default name of one-based item `k` with letter `prefix`, such as `$x_{1}$` or
/// `$f_{2}$`: the letter in italics with `k` as subscript, as DesignOptPy writes it.
pub(crate) fn default_name(prefix: &str, k: usize) -> String {
    format!("${prefix}_{{{k}}}$")
}

/// Escape a caller text and apply the markup of `interpreter` (see [`TextInterpreter::Tex`]).
/// Every title, axis label, legend entry, note, and annotation of a figure goes through this one
/// function.
fn label_markup(text: &str, interpreter: TextInterpreter) -> String {
    if interpreter == TextInterpreter::None {
        return escape(text);
    }
    let parts = math_parts(text);
    // An odd number of delimiters leaves the last one unpaired: it stays literal.
    let paired = if parts.len() % 2 == 1 {
        parts.len()
    } else {
        parts.len() - 1
    };
    let mut out = String::new();
    for (index, part) in parts[..paired].iter().enumerate() {
        if index % 2 == 1 {
            out.push_str(&math_markup(part));
        } else {
            out.push_str(&power_markup(part));
        }
    }
    if paired < parts.len() {
        out.push_str(&power_markup(&format!("${}", parts[paired])));
    }
    out
}

/// Split `text` at the dollar signs that delimit mathematics spans (see [`label_markup`]).
///
/// `\$` is a literal dollar sign: it does not delimit a span, and each part holds it as `$`.
/// The parts alternate between text outside and inside a span, starting outside.
pub(crate) fn math_parts(text: &str) -> Vec<String> {
    let mut parts = vec![String::new()];
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '$' {
            parts.push(String::new());
            continue;
        }
        let part = parts.last_mut().expect("parts starts with one part");
        if c == '\\' && chars.peek() == Some(&'$') {
            part.push('$');
            chars.next();
        } else {
            part.push(c);
        }
    }
    parts
}

/// Return the number of dollar signs of `text` that delimit mathematics spans (see
/// [`math_parts`]). An odd count means that a span opens in `text` and does not close.
pub(crate) fn math_delimiters(text: &str) -> usize {
    math_parts(text).len() - 1
}

/// Return the digit or sign of a Unicode subscript (`sub` true) or superscript character, such as
/// '1' for '₁' or '−' for '⁻'; `None` for another character.
///
/// The bundled faces have no glyphs for most of these characters, so the markup writes them as
/// ordinary characters in a smaller, shifted `tspan`.
fn script_character(c: char, sub: bool) -> Option<char> {
    let digit = |base: u32| char::from_digit(c as u32 - base, 10);
    match c {
        '\u{2080}'..='\u{2089}' if sub => digit(0x2080),
        '\u{208A}' if sub => Some('+'),
        '\u{208B}' if sub => Some('\u{2212}'),
        '\u{2070}' | '\u{2074}'..='\u{2079}' if !sub => digit(0x2070),
        '\u{00B9}' if !sub => Some('1'),
        '\u{00B2}' if !sub => Some('2'),
        '\u{00B3}' if !sub => Some('3'),
        '\u{207A}' if !sub => Some('+'),
        '\u{207B}' if !sub => Some('\u{2212}'),
        _ => None,
    }
}

/// Escape a text outside mathematics spans and write each power ("^3", "^-2") as a superscript
/// (see [`label_markup`]).
///
/// Unicode subscript and superscript characters become the same smaller, shifted `tspan`s as
/// `$x_{1}$` and "^2", because the bundled faces lack most of their glyphs. A single letter right
/// before a subscript, outside a word, is a variable and turns italic (Greek letters excepted),
/// so "x₁" draws as `$x_{1}$`. A nabla "∇" stays one character, which [`fonts::nabla_face`] draws.
fn power_markup(text: &str) -> String {
    let escaped = escape(text);
    let chars: Vec<char> = escaped.chars().collect();
    let mut out = String::with_capacity(escaped.len());
    let mut i = 0;
    while i < chars.len() {
        if let Some(sub) = [true, false]
            .into_iter()
            .find(|&sub| script_character(chars[i], sub).is_some())
        {
            let run: String = chars[i..]
                .iter()
                .map_while(|&c| script_character(c, sub))
                .collect();
            let variable = sub
                && i >= 1
                && italic_letter(chars[i - 1])
                && (i < 2 || !chars[i - 2].is_alphanumeric());
            if variable {
                let letter = out.pop().expect("the letter before the subscript");
                out.push_str(&format!("<tspan font-style=\"italic\">{letter}</tspan>"));
            }
            out.push_str(&script_open(sub));
            out.push_str(&run);
            out.push_str("</tspan>");
            i += run.chars().count();
            continue;
        }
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
                    "{}{}{power}</tspan>",
                    script_open(false),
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

/// Return true for a letter that a variable name draws in italics: any letter except Greek (see
/// [`TextInterpreter::Tex`]).
fn italic_letter(c: char) -> bool {
    c.is_alphabetic() && !('\u{0370}'..='\u{03FF}').contains(&c)
}

/// Return the SVG markup of the inside of one mathematics span (see [`label_markup`]).
///
/// `\mathrm{...}` sets its letters upright, as Matplotlib does, and `\ ` and the thin space `\,`
/// are a space. Spacing follows TeX where the text italic face needs it: a subscript or
/// superscript that a character other than a space follows gets the italic correction of its last
/// italic letter and the script space of TeX (`\scriptspace`, 0.05 em) after it, and an italic
/// letter after a slash moves left by its extra italic bearing ([`fonts::italic_extra_bearing`]).
/// So "$V_j/V_{j,ds}$" has even gaps on both sides of the slash. Each space is a zero-width
/// character with a `dx` shift, which [`fonts::text_width`] counts.
fn math_markup(math: &str) -> String {
    math_span(math, false)
}

/// Space after a subscript or superscript in em: `\scriptspace` of TeX, 0.5 pt at 10 pt.
const SCRIPT_SPACE: f64 = 0.05;

/// Size of a subscript or superscript relative to its base text: the script size of TeX and
/// Matplotlib.
const SCRIPT_SIZE: f64 = 0.7;

/// Drop of a subscript below the baseline in em of the base text: `sub1` of the Computer
/// Modern symbol font (cmsy10), as Matplotlib sets it.
const SUBSCRIPT_DROP: f64 = 0.15;

/// Space before a subscript in em of the base text, as Matplotlib sets it for Computer Modern
/// (`delta` times the x-height). The text italic face of CMU Serif has narrower letters than a
/// mathematics italic face, so without this space a subscript touches the letter ("x1").
const SUBSCRIPT_KERN: f64 = 0.057;

/// Return the start tag of a subscript (`sub` true) or superscript `tspan` at [`SCRIPT_SIZE`].
///
/// A subscript takes [`SUBSCRIPT_KERN`] before it and drops by [`SUBSCRIPT_DROP`]; both lengths
/// are written in em of the script, which SVG resolves at the script size. A superscript takes
/// the superscript offset of the font (`baseline-shift="super"`).
fn script_open(sub: bool) -> String {
    let percent = SCRIPT_SIZE * 100.0;
    if sub {
        format!(
            "<tspan baseline-shift=\"{:.3}em\" dx=\"{:.3}em\" font-size=\"{percent:.0}%\">",
            -SUBSCRIPT_DROP / SCRIPT_SIZE,
            SUBSCRIPT_KERN / SCRIPT_SIZE
        )
    } else {
        format!("<tspan baseline-shift=\"super\" font-size=\"{percent:.0}%\">")
    }
}

/// Return the markup of a mathematics text; `upright` keeps single letters upright.
fn math_span(math: &str, upright: bool) -> String {
    use std::fmt::Write as _;
    let chars: Vec<char> = math.chars().collect();
    // The group opened at `open`: its inside text and the index after its closing brace. A group
    // without a closing brace runs to the end of the text.
    let group = |open: usize| -> (String, usize) {
        let mut depth = 0;
        let close = (open..chars.len())
            .find(|&k| {
                depth += match chars[k] {
                    '{' => 1,
                    '}' => -1,
                    _ => 0,
                };
                depth == 0
            })
            .unwrap_or(chars.len());
        (
            chars[open + 1..close].iter().collect(),
            (close + 1).min(chars.len()),
        )
    };
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let rest: String = chars[i..].iter().take(8).collect();
        if rest == "\\mathrm{" {
            let (inside, next) = group(i + 7);
            out.push_str(&math_span(&inside, true));
            i = next;
            continue;
        }
        if c == '\\' && matches!(chars.get(i + 1), Some(' ' | ',')) {
            out.push(' ');
            i += 2;
            continue;
        }
        if (c == '_' || c == '^') && i + 1 < chars.len() {
            // The argument: a braced group, or a signed digit run, or one character.
            let (argument, next) = if chars[i + 1] == '{' {
                group(i + 1)
            } else if c == '^' && matches!(chars[i + 1], '-' | '\u{2212}' | '0'..='9') {
                let digits = chars[i + 2..]
                    .iter()
                    .take_while(|d| d.is_ascii_digit())
                    .count();
                (
                    chars[i + 1..i + 2 + digits].iter().collect(),
                    i + 2 + digits,
                )
            } else {
                (chars[i + 1].to_string(), i + 2)
            };
            write!(
                out,
                "{}{}</tspan>",
                script_open(c == '_'),
                math_span(&argument, upright)
            )
            .unwrap();
            if chars
                .get(next)
                .is_some_and(|following| !matches!(following, '_' | '^' | ' '))
            {
                // A single italic letter at the end of the script slants past its advance.
                let letters: Vec<char> = argument.chars().filter(|d| *d != '}').collect();
                let last = letters.last().copied().filter(|&d| {
                    !upright
                        && italic_letter(d)
                        && !letters
                            .iter()
                            .rev()
                            .nth(1)
                            .is_some_and(|e| e.is_alphabetic())
                });
                let space = SCRIPT_SPACE + last.map_or(0.0, fonts::italic_correction) * SCRIPT_SIZE;
                write!(out, "<tspan dx=\"{space:.3}em\">\u{200B}</tspan>").unwrap();
            }
            i = next;
            continue;
        }
        if c.is_alphabetic() {
            let run = chars[i..].iter().take_while(|d| d.is_alphabetic()).count();
            let word: String = chars[i..i + run].iter().collect();
            if let Some(letter) = fonts::math_italic(c).filter(|_| run == 1 && !upright) {
                out.push(letter);
            } else if run == 1 && !upright && italic_letter(chars[i]) {
                if i > 0 && chars[i - 1] == '/' {
                    let kern = fonts::italic_extra_bearing(chars[i]);
                    if kern > 0.0 {
                        write!(out, "<tspan dx=\"{:.3}em\">\u{200B}</tspan>", -kern).unwrap();
                    }
                }
                write!(
                    out,
                    "<tspan font-style=\"italic\">{}</tspan>",
                    escape(&word)
                )
                .unwrap();
            } else {
                out.push_str(&escape(&word));
            }
            i += run;
            continue;
        }
        match c {
            '-' => out.push('\u{2212}'),
            '{' | '}' => {}
            _ => out.push_str(&escape(&c.to_string())),
        }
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

// The SVG element reader of the behavior tests, shared with the private tests.
#[cfg(test)]
#[path = "../tests/support/svg_elements.rs"]
mod svg_elements;
