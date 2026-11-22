// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Result views of point optimization: the dashboard of one run and the Pareto archive view.
//!
//! Behavior: [`point_optimization_results_svg`] composes the histories of one run (design
//! variables, objective, optional normalized and per-variable panels) and, for two design
//! variables, the objective contour and surface of a caller-supplied landscape into one figure.
//! [`pareto_archive_svg`] draws a Pareto archive in objective space next to its designs. Both take
//! plain data: the caller converts solver results (for example with
//! `designopt_point::trajectory`) and evaluates the landscape. No function calls a model.
//!
//! Theory: the views are ports of the DesignOptPy views `plot_point_optimization_results` and
//! `plot_point_multiobjective_optimization_results`. A history shows recorded values against the
//! retained iteration numbers, so sparse retention keeps its gaps. Differences "final minus
//! current" measure the change that remained to the final design; they are not errors relative to
//! a known optimum. The contour levels sit at value quantiles of the sampled field, so each band
//! between two levels covers about the same area of the slice, and the color key states the band
//! limits.

use crate::chart::{HistoryLine, HistoryRenderer, draw_stems, has_position};
use crate::diagnostic::label_check;
use crate::field::{ContourSegment, FieldLimits, contours_2d, polylines};
use crate::frame::{
    ColorMap, Colorbar, Handle, LegendEntry, Shape, arrow_svg, key_color, line_color, marker_svg,
    marker_with_edge, number, open_marker_svg, require_linear_scales,
};
use crate::style::{
    BAD_COLOR, BOUNDS_OUTLINE_COLOR, FIELD_LINE_COLOR, GOOD_COLOR, NEUTRAL_COLOR, PHASE_COLOR,
    POPULATION_RING_COLOR, SURFACE_HIGH, SURFACE_LOW, blend, darker_color, hex, item_color,
};
use crate::{
    Axis, AxisScale, Camera3d, Canvas, Decor, PlotOptions, Point3d, Result, Scene3d, SvgPlot,
    Triangle3d, escape, invalid, label_markup, scene3d_svg, svg_grid,
};
use ndarray::{Array2, ArrayView1, ArrayView2};
use std::fmt::Write;

/// Record count above which a history or path drops its per-record markers and thins its line
/// (DesignOptPy `DENSE_POINTS`).
const DENSE_POINTS: usize = 40;
/// Display margin around the design bounds of the contour panel, as a fraction of each span
/// (DesignOptPy `DESIGN_MARGIN`).
const DESIGN_MARGIN: f64 = 0.03;
/// Largest ratio of the two design spans that still gets equal scaling in the contour panel
/// (DesignOptPy `EQUAL_SCALE_SPAN_RATIO`).
const EQUAL_SCALE_SPAN_RATIO: f64 = 4.0;
/// Largest number of constraint boundaries of one kind that get one legend entry each
/// (DesignOptPy `MAX_BOUNDARY_ENTRIES`).
const MAX_BOUNDARY_ENTRIES: usize = 4;
/// Largest number of panels of one figure (the [`svg_grid`] limit) and of contour levels.
const MAX_PANELS: usize = 64;
/// Dot pattern of reference lines, such as the final value and the zero line.
const DOT: &str = "1.5 3.5";
/// Dash patterns that tell apart the fifth and later design variables, which repeat the four item
/// colors: solid, dashed, dotted, dash-dot.
const SERIES_DASHES: [Option<&str>; 4] = [None, Some("6 3"), Some("1.5 3"), Some("6 3 1.5 3")];
/// Dash patterns of inequality boundaries 1, 2, 3, 4 (then repeated): solid, dash-dot, dotted,
/// dash-dot-dot (the DesignOptPy patterns scaled by the 1.6-pixel line width).
const INEQUALITY_DASHES: [Option<&str>; 4] = [
    None,
    Some("6.4 2.4 1.6 2.4"),
    Some("1.6 2.4"),
    Some("4.8 1.9 1.6 1.9 1.6 1.9"),
];
/// Dash patterns of equality boundaries 1, 2, 3 (then repeated): dashed, long dashes, dash pairs.
const EQUALITY_DASHES: [&str; 3] = ["4.8 2.4", "9.6 3.2", "2.4 2.4 2.4 5.6"];
/// Note of a step history (the note of `history_xy_svg`).
const STEP_NOTE: &str = "step line: each value holds until the next record";

/// Recorded designs and values of one point-optimization run, borrowed from the caller.
///
/// Row 0 is the initial design; each later row is one retained record. Every slice has one entry
/// per row of `designs`.
#[derive(Clone, Debug)]
pub struct PointHistoryData<'a> {
    /// Iteration number of each row: finite and strictly increasing; row 0 is usually 0.
    /// Retained numbers keep their gaps, for example `[0, 1, 2, 4]`.
    pub iterations: &'a [f64],
    /// Finite designs, one row per iteration and `n >= 1` columns.
    pub designs: ArrayView2<'a, f64>,
    /// Recorded scalar of each row. A nonfinite value is missing: it is skipped, counted, and
    /// breaks the history line.
    pub objective_values: &'a [f64],
    /// Lower bound of each design column; `-inf` allowed, NaN and `+inf` rejected.
    pub lower_bounds: &'a [f64],
    /// Upper bound of each design column; `+inf` allowed, NaN and `-inf` rejected; `lower <= upper`.
    pub upper_bounds: &'a [f64],
    /// Optional feasibility verdict of each row. `Some(false)` marks an infeasible design with a
    /// red cross on the objective history. `Some(true)` marks a feasible record (rows 1 and later)
    /// with a green circle. Row 0 gets a cross when it is infeasible and never a circle, as in
    /// DesignOptPy, which marks only an infeasible start. The plotting crate evaluates no
    /// constraint: the caller supplies the verdict of the start, for example from its own
    /// constraint evaluation (a `PointTrajectory` gives `None` for row 0).
    pub feasible: Option<&'a [Option<bool>]>,
}

/// Objective and constraint values on a rectangular grid of two design coordinates, indexed `[y, x]`.
///
/// `x` holds the nodes of design coordinate 0 and `y` those of coordinate 1. Borrowed plain data:
/// the caller evaluates the grid, so the view makes no model call.
#[derive(Clone, Debug)]
pub struct LandscapeData<'a> {
    /// Nodes of design coordinate 0: finite, strictly increasing, at least two.
    pub x: &'a [f64],
    /// Nodes of design coordinate 1: finite, strictly increasing, at least two.
    pub y: &'a [f64],
    /// Objective (or merit) values, shape `(y.len(), x.len())`, finite. Required for the contour
    /// field and the surface.
    pub objective: Option<ArrayView2<'a, f64>>,
    /// One finite matrix of shape `(y.len(), x.len())` per inequality residual `c(x) <= 0`.
    pub inequality: Vec<ArrayView2<'a, f64>>,
    /// One finite matrix of shape `(y.len(), x.len())` per equality residual `h(x) = 0`.
    pub equality: Vec<ArrayView2<'a, f64>>,
}

/// A gradient drawn as a schematic arrow at the design where it was evaluated.
#[derive(Clone, Debug)]
pub struct GradientArrow {
    /// Finite design at which the gradient was evaluated, inside the landscape grid box.
    pub origin: [f64; 2],
    /// Finite gradient of the drawn scalar at `origin`. A zero vector draws no arrow.
    pub gradient: [f64; 2],
    /// Legend text, such as "gradient at the start (ascent, schematic)". Empty gives no entry.
    pub label: String,
}

/// Inputs of [`point_optimization_results_svg`].
#[derive(Clone, Debug)]
pub struct PointResultData<'a> {
    /// Recorded designs and values.
    pub history: PointHistoryData<'a>,
    /// Evaluated landscape of a two-variable result; required for the contour and surface panels.
    pub landscape: Option<LandscapeData<'a>>,
    /// Optional schematic gradient arrow on the contour panel.
    pub gradient: Option<GradientArrow>,
}

/// Arrangement of the dashboard panels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SubplotStructure {
    /// Two columns, filled row by row. This is the default; every panel stays readable at one
    /// page width.
    #[default]
    Grid,
    /// One row with every panel.
    Horizontal,
    /// One column with every panel.
    Vertical,
}

impl SubplotStructure {
    /// Return the DesignOptPy spelling: `"grid"`, `"horizontal"`, or `"vertical"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Grid => "grid",
            Self::Horizontal => "horizontal",
            Self::Vertical => "vertical",
        }
    }

    /// Return the layout of an exact spelling of [`Self::as_str`], or `None`. No case folding.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "grid" => Some(Self::Grid),
            "horizontal" => Some(Self::Horizontal),
            "vertical" => Some(Self::Vertical),
            _ => None,
        }
    }
}

/// Contour levels of the dashboard objective field.
#[derive(Clone, Debug, PartialEq)]
pub enum ContourLevels {
    /// About this many levels (1 to 64) at value quantiles of the sampled field.
    Count(usize),
    /// Explicit level values: 1 to 64 finite, strictly increasing values.
    Values(Vec<f64>),
}

impl Default for ContourLevels {
    /// Return `Count(10)`, the DesignOptPy default.
    fn default() -> Self {
        Self::Count(10)
    }
}

/// Drawing choices of [`point_optimization_results_svg`].
#[derive(Clone, Debug)]
pub struct PointResultPlotOptions {
    /// Name of each design column; empty gives `x1`, `x2`, and so on.
    pub design_variable_names: Vec<String>,
    /// Name of the drawn landscape scalar, in the contour key, the legend heading, and the surface
    /// axis. Write `"merit"` for a merit landscape. Default `"objective"`.
    pub scalar_name: String,
    /// Draw the objective field and contour lines of a two-variable result (default true).
    pub show_contour: bool,
    /// Draw the objective surface of a two-variable result (default true).
    pub show_surface: bool,
    /// Draw the recorded designs at their recorded values on the surface (default false).
    pub show_surface_scatter: bool,
    /// Draw the constraint boundaries and the infeasible region of the landscape residual matrices
    /// on the contour panel (default true). False hides supplied residual matrices.
    pub show_constraints: bool,
    /// Contour levels; default `Count(10)` at value quantiles.
    pub contour_levels: ContourLevels,
    /// Use the bounds for the design axes (default true): the individual value panels and the
    /// contour panel take display limits from the bounds; an infinite bound is replaced by the
    /// padded history extreme. False fits the contour panel to the grid box and the path.
    pub use_design_space_as_axis_limits: bool,
    /// Renderer of the history panels (default `Line`): the DesignOptPy `line_type` values
    /// `line`, `stairs`, `stem`, `semilogx`, `semilogy`, and `loglog`. It sets the line shape and
    /// the axis scales of the history panels only; the contour, surface, and pairwise panels keep
    /// linear axes. With `Line` or `Stairs`, the objective panel takes a logarithmic vertical axis
    /// by [`AxisScale::log_if_wide`].
    pub line_type: HistoryRenderer,
    /// Panel arrangement (default `Grid`).
    pub subplot_structure: SubplotStructure,
    /// Finite, nonnegative length of the gradient arrow as a fraction of each grid side (default
    /// 0.25). Zero draws no arrow.
    pub gradient_arrow_scale: f64,
    /// Add a value panel and a "final minus current" panel per design variable (default false).
    pub make_individual_design_variable_plots: bool,
    /// Add a normalized history panel and its "final minus current" panel (default false).
    pub make_normalized_design_variable_plots: bool,
}

impl Default for PointResultPlotOptions {
    /// Return the DesignOptPy defaults: contour and surface on, ten quantile levels, bounds as
    /// design limits, the `line` renderer, a two-column grid, and an arrow scale of 0.25.
    fn default() -> Self {
        Self {
            design_variable_names: Vec::new(),
            scalar_name: "objective".into(),
            show_contour: true,
            show_surface: true,
            show_surface_scatter: false,
            show_constraints: true,
            contour_levels: ContourLevels::default(),
            use_design_space_as_axis_limits: true,
            line_type: HistoryRenderer::Line,
            subplot_structure: SubplotStructure::Grid,
            gradient_arrow_scale: 0.25,
            make_individual_design_variable_plots: false,
            make_normalized_design_variable_plots: false,
        }
    }
}

/// One panel of the dashboard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResultPanel {
    /// Every design variable against the iteration number.
    DesignHistory,
    /// Recorded scalar against the iteration number, with the final value.
    ObjectiveHistory,
    /// Normalized design variables.
    Normalized,
    /// Final minus current normalized design variables.
    NormalizedError,
    /// Values of one design variable (zero-based column).
    Individual(usize),
    /// Final minus current values of one design variable (zero-based column).
    IndividualError(usize),
    /// Objective field, contour lines, constraints, path, and arrow of a two-variable result.
    Contour,
    /// Objective surface of a two-variable result.
    Surface,
}

impl ResultPanel {
    /// Return the panel kind: `"design-history"`, `"objective-history"`, `"normalized"`,
    /// `"normalized-error"`, `"individual"`, `"individual-error"`, `"contour"`, or `"surface"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DesignHistory => "design-history",
            Self::ObjectiveHistory => "objective-history",
            Self::Normalized => "normalized",
            Self::NormalizedError => "normalized-error",
            Self::Individual(_) => "individual",
            Self::IndividualError(_) => "individual-error",
            Self::Contour => "contour",
            Self::Surface => "surface",
        }
    }
}

/// The composed dashboard and the panels it holds.
#[derive(Clone, Debug)]
pub struct PointResultFigure {
    /// The composed figure grid; its counts sum the panel counts.
    pub figure: SvgPlot,
    /// The drawn panels in drawing order.
    pub panels: Vec<ResultPanel>,
}

/// Draw the result dashboard of one point-optimization run from supplied plain data.
///
/// Inputs: `data` holds the history (row 0 the initial design), an optional landscape of a
/// two-variable result, and an optional gradient arrow; `style` holds the drawing choices; `options`
/// sets the size (`width`, `height`) and the item limit (`max_points`) of each panel, and its
/// `title`, when not empty, titles the first panel. Each panel sets its own axis labels.
/// Output: a [`PointResultFigure`] with the composed figure and the drawn panels.
///
/// Panels, in drawing order (the panels of DesignOptPy `plot_point_optimization_results`):
///
/// | Panel | Condition | Content |
/// | --- | --- | --- |
/// | `DesignHistory` | always | every design variable against the iteration; item colors, equal-area markers, a dash for the fifth and later variables; legend above |
/// | `ObjectiveHistory` | always | the recorded scalar, a dotted line at its final value, green circles at feasible records and red crosses at infeasible designs |
/// | `Normalized`, `NormalizedError` | `make_normalized_design_variable_plots` | each column normalized by its two finite bounds, otherwise by its history range (legend suffix `" (history range)"`); fixed intervals and constant histories map to zero; vertical range `[0, 1.05]`; then `normalized[last] - normalized` with a dotted zero line |
/// | `Individual(i)`, `IndividualError(i)` | `make_individual_design_variable_plots`, per column | the values (vertical range from the display limits with `use_design_space_as_axis_limits`) and `x[last] - x` with a dotted zero line; all difference panels share one vertical range |
/// | `Contour` | two columns and (`show_contour` or drawn constraints) | light objective field and contour lines with a banded color key, hatched infeasible region, constraint boundaries, gradient arrow, and design path with start (open circle) and final (open diamond) markers |
/// | `Surface` | two columns and `show_surface` | the objective surface over the landscape grid, optionally with the recorded designs at their recorded values |
///
/// Layout: two columns (`Grid`), one row (`Horizontal`), or one column (`Vertical`).
///
/// Visibility: `show_contour`, `show_surface`, and `show_constraints` hide supplied landscape
/// matrices. A hidden matrix is checked, but no panel draws or counts it.
///
/// Contour panel: the field is drawn cell-wise. Each landscape cell takes the shade of the band
/// that holds the mean of its four corner values; the bands lie between the field minimum, the
/// levels, and the field maximum, and band `b` of `B` takes the color `b / max(B - 1, 1)` of the
/// white-to-slate ramp. `Count(c)` places the levels at value quantiles (linear interpolation,
/// rounded to three significant digits, unique, strictly inside the sampled range) when at least two
/// remain; otherwise it uses `c` evenly spaced levels `low + (high - low) k / (c + 1)`. The color key
/// reads `"{scalar_name}, levels at quantiles"` only when the quantile rule set the levels, and
/// `"{scalar_name}"` otherwise. A constant field draws no shades, no lines, and no key, and the
/// panel notes "constant objective on this slice". Constraint boundaries are the zero level of
/// each residual matrix; the infeasible region hatches each cell whose corner mean of the largest
/// inequality residual is positive. With `use_design_space_as_axis_limits`, the axes show the
/// display limits widened by 3 %, a grey outline at the bounds when all four are finite, and one
/// screen scale when the two spans differ by at most a factor of four (`options.equal_aspect`
/// `Some(b)` overrides that rule); without it, the axes fit the grid box and the path, with one
/// scale only for `options.equal_aspect: Some(true)`.
///
/// Gradient arrow: with grid box corner `low` and side lengths `span`, the displacement is
/// `d = gradient_arrow_scale * span * g / ||g||` (componentwise), shortened so its head stays in the
/// grid box. The arrow is a schematic direction cue; its displacement is not a recorded solver step.
///
/// Surface panel: two triangles per landscape cell, shaded by the mean height between light and
/// dark slate, opacity 0.85, under the default camera with normalized axes. The scene spans the
/// landscape grid; `use_design_space_as_axis_limits` does not change it, because scenes take no
/// axis limits.
///
/// History renderers (`style.line_type`, the DesignOptPy `line_type` values): `Line` joins records
/// by straight segments, `Stairs` by steps, and `Stem` draws one stem from zero per record over a
/// grey baseline at zero (the automatic vertical range then includes zero); `SemilogX`, `SemilogY`,
/// and `LogLog` draw straight segments on a base-10 logarithmic iteration axis, value axis, or both.
/// The renderer sets the scales of the history panels only. With `Line` or `Stairs`, the objective
/// panel takes a logarithmic vertical axis when its finite values are at least two, all positive,
/// and the largest is more than 100 times the smallest ([`AxisScale::log_if_wide`], the DesignOptPy
/// rule); the other renderers keep the scales they set.
///
/// Values that a logarithmic axis cannot place: on a logarithmic iteration axis the initial row
/// (iteration 0) has no position, and on a logarithmic value axis a value that is not positive has
/// none. The panel omits the vertex and the marker of that record, breaks the line there, and
/// counts it in `skipped`; the count note adds "omitted as nonpositive on a log axis: k". A dotted
/// final-value or zero line and a feasibility mark without a position are not drawn, and their
/// legend entries are left out; they add no count. DesignOptPy lets Matplotlib clip such values,
/// which draws the line from the panel edge at a false height; the native panels omit and count
/// them instead.
///
/// Fixed ranges on a logarithmic value axis: the normalized range `[0, 1.05]`, the display limits
/// of the individual value panels, and the shared range of the individual difference panels apply
/// only when both limits are positive. Otherwise the panel takes the automatic logarithmic range of
/// its drawn positive values (an axis without one spans `[1, 10]`), and the difference panels share
/// the automatic logarithmic range of all their drawn positive values. DesignOptPy keeps a
/// positive upper limit such as 1.05 and lets Matplotlib choose the lower one.
///
/// Numerical domain: finite iterations, designs, and landscape values; objective values may be
/// nonfinite (missing). Bounds may be infinite outward.
///
/// Result signals: `panels` lists the drawn panels; `figure.plotted` and `figure.skipped` sum the
/// panel counts (records of the history panels, designs of the contour panel, and primitives of
/// the surface scene), so a design shown in several panels counts once per panel.
///
/// Limits: a cell-wise field and infeasible region; no callback evaluation. `options.color_label`
/// is not drawn: the panels name their own keys. The panels choose their own scales, so
/// `options.x_scale` and `options.y_scale` must stay linear.
///
/// Errors (`InvalidInput`): set `options.x_limits` or `y_limits`; an `options.x_scale` or
/// `options.y_scale` that is not linear ("this plot draws linear axes only: set x_scale and
/// y_scale to linear"); row counts that disagree; no row
/// or no design column; nonfinite or nonincreasing iterations; nonfinite designs; bounds of another
/// length, with NaN, with `lower > upper`, or with an inward infinity; a name count other than the
/// column count; a landscape for a result with other than two columns; landscape nodes that are not
/// finite, strictly increasing, and at least two per axis; more landscape nodes than
/// `options.max_points`; matrix shapes other than `[y, x]`; nonfinite landscape values; a
/// two-variable result with `show_contour` or `show_surface` and no landscape objective; a
/// landscape with neither an objective nor a residual matrix; a gradient arrow
/// without a drawn contour panel, outside the grid box, or with nonfinite values; a negative or
/// nonfinite `gradient_arrow_scale`; contour levels outside the count and value rules; more than
/// 64 panels; more history values or surface primitives than `options.max_points`; label texts with
/// invalid XML characters or above 4096 bytes. A legend that leaves no room for a panel's data is an
/// error of the frame: increase `options.height`.
pub fn point_optimization_results_svg(
    data: &PointResultData<'_>,
    style: &PointResultPlotOptions,
    options: &PlotOptions,
) -> Result<PointResultFigure> {
    let plan = DashboardPlan::new(data, style, options)?;
    let history = &data.history;
    let n = plan.names.len();
    let scales = HistoryScales::of(style.line_type);
    let dense = history.iterations.len() > DENSE_POINTS;
    let curve = |column: usize, label: &str, values: Vec<f64>| Curve {
        label: label.to_string(),
        values,
        color: item_color(column),
        shape: Shape::of_series(column),
        dash: series_dash(column, dense),
    };
    let (normalized, history_range) =
        normalized_histories(history.designs, history.lower_bounds, history.upper_bounds);
    let normalized_error = final_minus_current(normalized.view());
    let mut normalized_names = plan.names.clone();
    for (name, from_history) in normalized_names.iter_mut().zip(&history_range) {
        if *from_history {
            name.push_str(" (history range)");
        }
    }
    let individual_errors = final_minus_current(history.designs);
    // Peer difference panels share one vertical range, so their sizes compare directly.
    let shared_error_limits = shared_range(
        scales,
        (0..n).flat_map(|c| {
            history
                .iterations
                .iter()
                .copied()
                .zip(individual_errors.column(c).into_iter().copied())
        }),
        true,
    );
    let mut plots = Vec::with_capacity(plan.panels.len());
    for (index, &panel) in plan.panels.iter().enumerate() {
        let title = if index == 0 {
            options.title.clone()
        } else {
            String::new()
        };
        let panel_options = PlotOptions {
            title,
            x_label: "iteration".into(),
            x_limits: None,
            y_limits: None,
            color_label: String::new(),
            ..options.clone()
        };
        let history_panel = |curves: Vec<Curve>, y_label: &str| {
            HistoryPanel::new(history.iterations, curves, y_label.to_string(), scales)
        };
        let plot = match panel {
            ResultPanel::DesignHistory => draw_history_panel(
                &HistoryPanel {
                    legend: true,
                    ..history_panel(
                        (0..n)
                            .map(|c| curve(c, &plan.names[c], history.designs.column(c).to_vec()))
                            .collect(),
                        "design variable",
                    )
                },
                &panel_options,
            )?,
            ResultPanel::ObjectiveHistory => {
                let values = history.objective_values.to_vec();
                let references = values
                    .last()
                    .filter(|v| v.is_finite())
                    .map(|&last| vec![(last, format!("final value, {}", number(last)))])
                    .unwrap_or_default();
                // DesignOptPy applies its wide-range rule to the line and step renderers only.
                let y = match style.line_type {
                    HistoryRenderer::Line | HistoryRenderer::Stairs => {
                        AxisScale::log_if_wide(values.iter().copied())
                    }
                    _ => scales.y,
                };
                let objective = Curve {
                    label: "objective".into(),
                    values,
                    color: item_color(0),
                    shape: Shape::Circle,
                    dash: None,
                };
                draw_history_panel(
                    &HistoryPanel {
                        references,
                        verdicts: verdict_marks(history.feasible),
                        legend: true,
                        ..HistoryPanel::new(
                            history.iterations,
                            vec![objective],
                            "objective".into(),
                            HistoryScales { y, ..scales },
                        )
                    },
                    &panel_options,
                )?
            }
            ResultPanel::Normalized => draw_history_panel(
                &HistoryPanel {
                    legend: true,
                    y_limits: Some((0.0, 1.05)),
                    ..history_panel(
                        (0..n)
                            .map(|c| curve(c, &normalized_names[c], normalized.column(c).to_vec()))
                            .collect(),
                        "normalized design variable",
                    )
                },
                &panel_options,
            )?,
            ResultPanel::NormalizedError => draw_history_panel(
                &HistoryPanel {
                    references: vec![(0.0, String::new())],
                    ..history_panel(
                        (0..n)
                            .map(|c| {
                                curve(c, &normalized_names[c], normalized_error.column(c).to_vec())
                            })
                            .collect(),
                        "final minus current, normalized",
                    )
                },
                &panel_options,
            )?,
            ResultPanel::Individual(c) => draw_history_panel(
                &HistoryPanel {
                    y_limits: style
                        .use_design_space_as_axis_limits
                        .then(|| plan.display_limits[c]),
                    ..history_panel(
                        vec![curve(c, &plan.names[c], history.designs.column(c).to_vec())],
                        &plan.names[c],
                    )
                },
                &panel_options,
            )?,
            ResultPanel::IndividualError(c) => draw_history_panel(
                &HistoryPanel {
                    references: vec![(0.0, String::new())],
                    y_limits: Some(shared_error_limits),
                    ..history_panel(
                        vec![curve(
                            c,
                            &plan.names[c],
                            individual_errors.column(c).to_vec(),
                        )],
                        &format!("final minus current {}", plan.names[c]),
                    )
                },
                &panel_options,
            )?,
            ResultPanel::Contour => draw_contour_panel(data, style, &plan, &panel_options)?,
            ResultPanel::Surface => draw_surface_panel(data, style, &plan, &panel_options)?,
        };
        plots.push(plot);
    }
    let columns = match style.subplot_structure {
        SubplotStructure::Grid => 2.min(plots.len()),
        SubplotStructure::Horizontal => plots.len(),
        SubplotStructure::Vertical => 1,
    };
    Ok(PointResultFigure {
        figure: svg_grid(&plots, columns)?,
        panels: plan.panels,
    })
}

/// Validated inputs of one dashboard: names, display limits, and the panels to draw.
struct DashboardPlan {
    /// One name per design column.
    names: Vec<String>,
    /// Display limits of each design column (bounds, or padded history extremes for infinite
    /// bounds); empty without `use_design_space_as_axis_limits`.
    display_limits: Vec<(f64, f64)>,
    /// The panels in drawing order.
    panels: Vec<ResultPanel>,
    /// Whether the contour panel draws the constraint residual matrices.
    constraints_drawn: bool,
}

impl DashboardPlan {
    /// Validate every input of [`point_optimization_results_svg`] and choose its panels.
    /// See that function for the error list.
    fn new(
        data: &PointResultData<'_>,
        style: &PointResultPlotOptions,
        options: &PlotOptions,
    ) -> Result<Self> {
        options.validate()?;
        // Each panel chooses its own scales, so a caller scale would have no effect.
        require_linear_scales(options)?;
        if options.x_limits.is_some() || options.y_limits.is_some() {
            return Err(invalid(
                "the point-result dashboard sets its own axis limits: leave x_limits and y_limits unset",
            ));
        }
        let history = &data.history;
        let rows = history.iterations.len();
        let n = history.designs.ncols();
        if history.designs.nrows() != rows
            || history.objective_values.len() != rows
            || history.feasible.is_some_and(|f| f.len() != rows)
        {
            return Err(invalid(
                "point history needs one design row, one objective value, and one feasibility entry per iteration",
            ));
        }
        if rows == 0 || n == 0 {
            return Err(invalid(
                "point history needs at least one row and one design column",
            ));
        }
        if history.iterations.iter().any(|v| !v.is_finite())
            || history.iterations.windows(2).any(|pair| pair[1] <= pair[0])
        {
            return Err(invalid("iterations must be finite and strictly increasing"));
        }
        if history.designs.iter().any(|v| !v.is_finite()) {
            return Err(invalid("point history designs must be finite"));
        }
        check_bounds(history.lower_bounds, history.upper_bounds, n)?;
        if rows
            .checked_mul(n)
            .is_none_or(|values| values > options.max_points)
        {
            return Err(invalid("point history values exceed options.max_points"));
        }
        let names = variable_names(&style.design_variable_names, n, "x").ok_or_else(|| {
            invalid("design_variable_names must be empty or have one name per design column")
        })?;
        for name in names.iter().chain([&style.scalar_name]) {
            label_check(name)?;
        }
        if !style.gradient_arrow_scale.is_finite() || style.gradient_arrow_scale < 0.0 {
            return Err(invalid(
                "gradient_arrow_scale must be finite and nonnegative",
            ));
        }
        let levels_valid = match &style.contour_levels {
            ContourLevels::Count(count) => (1..=MAX_PANELS).contains(count),
            ContourLevels::Values(values) => {
                (1..=MAX_PANELS).contains(&values.len())
                    && values.iter().all(|v| v.is_finite())
                    && values.windows(2).all(|pair| pair[1] > pair[0])
            }
        };
        if !levels_valid {
            return Err(invalid(
                "contour_levels must be a count from 1 to 64 or 1 to 64 finite strictly increasing values",
            ));
        }
        // Display limits are needed only when the bounds set the design axes.
        let display_limits = if style.use_design_space_as_axis_limits {
            (0..n)
                .map(|c| {
                    design_limits(
                        history.lower_bounds[c],
                        history.upper_bounds[c],
                        &history.designs.column(c).to_vec(),
                        true,
                    )
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            Vec::new()
        };
        let mut constraints_drawn = false;
        if let Some(landscape) = &data.landscape {
            if n != 2 {
                return Err(invalid(
                    "a landscape grid applies only to two-variable results",
                ));
            }
            check_landscape(landscape, options)?;
            let residuals = !landscape.inequality.is_empty() || !landscape.equality.is_empty();
            // The show_* switches hide supplied matrices, as the DesignOptPy switches hide them.
            constraints_drawn = style.show_constraints && residuals;
            if landscape.objective.is_none() && !residuals {
                return Err(invalid(
                    "the landscape grid holds no objective and no residual matrix",
                ));
            }
        }
        let has_objective = data
            .landscape
            .as_ref()
            .is_some_and(|landscape| landscape.objective.is_some());
        if n == 2 && (style.show_contour || style.show_surface) && !has_objective {
            return Err(invalid(
                "the contour and surface panels need landscape objective values; set show_contour and show_surface to false to omit them",
            ));
        }
        let contour = n == 2 && (style.show_contour || constraints_drawn);
        let surface = n == 2 && style.show_surface;
        if let Some(arrow) = &data.gradient {
            if !contour {
                return Err(invalid("a gradient arrow needs the contour panel"));
            }
            label_check(&arrow.label)?;
            if arrow
                .origin
                .iter()
                .chain(&arrow.gradient)
                .any(|v| !v.is_finite())
            {
                return Err(invalid("gradient arrow origin and gradient must be finite"));
            }
            let landscape = data
                .landscape
                .as_ref()
                .expect("a contour panel has a landscape");
            let (x, y) = (landscape.x, landscape.y);
            let inside =
                |value: f64, nodes: &[f64]| value >= nodes[0] && value <= nodes[nodes.len() - 1];
            if !inside(arrow.origin[0], x) || !inside(arrow.origin[1], y) {
                return Err(invalid(
                    "gradient arrow origin must lie inside the landscape grid",
                ));
            }
        }
        if surface {
            let landscape = data
                .landscape
                .as_ref()
                .expect("a surface panel has a landscape");
            let cells = (landscape.x.len() - 1) * (landscape.y.len() - 1);
            let points = if style.show_surface_scatter { rows } else { 0 };
            if cells
                .checked_mul(2)
                .and_then(|triangles| triangles.checked_add(points))
                .is_none_or(|count| count > options.max_points)
            {
                return Err(invalid(
                    "the surface needs two triangles per landscape cell within options.max_points",
                ));
            }
        }
        let mut panels = vec![ResultPanel::DesignHistory, ResultPanel::ObjectiveHistory];
        if style.make_normalized_design_variable_plots {
            panels.extend([ResultPanel::Normalized, ResultPanel::NormalizedError]);
        }
        if style.make_individual_design_variable_plots {
            for c in 0..n {
                panels.extend([ResultPanel::Individual(c), ResultPanel::IndividualError(c)]);
            }
        }
        if contour {
            panels.push(ResultPanel::Contour);
        }
        if surface {
            panels.push(ResultPanel::Surface);
        }
        if panels.len() > MAX_PANELS {
            return Err(invalid("the dashboard has more than 64 panels"));
        }
        Ok(Self {
            names,
            display_limits,
            panels,
            constraints_drawn,
        })
    }
}

/// Check bound lengths and order: one value per column, no NaN, `lower <= upper`, and no inward
/// infinity (`+inf` lower or `-inf` upper bound).
fn check_bounds(lower: &[f64], upper: &[f64], columns: usize) -> Result<()> {
    if lower.len() != columns
        || upper.len() != columns
        || lower.iter().chain(upper).any(|v| v.is_nan())
        || lower
            .iter()
            .zip(upper)
            .any(|(&l, &u)| l > u || l == f64::INFINITY || u == f64::NEG_INFINITY)
    {
        return Err(invalid(
            "bounds need one value per design column, no nan, lower <= upper, and no +inf lower or -inf upper bound",
        ));
    }
    Ok(())
}

/// Check the nodes, size, matrix shapes, and finiteness of a landscape.
fn check_landscape(landscape: &LandscapeData<'_>, options: &PlotOptions) -> Result<()> {
    for nodes in [landscape.x, landscape.y] {
        if nodes.len() < 2
            || nodes.iter().any(|v| !v.is_finite())
            || nodes.windows(2).any(|pair| pair[1] <= pair[0])
        {
            return Err(invalid(
                "landscape nodes must be finite, strictly increasing, and at least two per axis",
            ));
        }
    }
    if landscape
        .x
        .len()
        .checked_mul(landscape.y.len())
        .is_none_or(|nodes| nodes > options.max_points)
    {
        return Err(invalid("landscape grid nodes exceed options.max_points"));
    }
    let shape = (landscape.y.len(), landscape.x.len());
    let matrices = landscape
        .objective
        .iter()
        .chain(&landscape.inequality)
        .chain(&landscape.equality);
    for matrix in matrices {
        if matrix.dim() != shape {
            return Err(invalid(
                "landscape matrices must have shape [y.len(), x.len()]",
            ));
        }
        if matrix.iter().any(|v| !v.is_finite()) {
            return Err(invalid("landscape values must be finite"));
        }
    }
    Ok(())
}

/// Return the given names, or `"{prefix}1"`, `"{prefix}2"`, ... when `names` is empty; `None` when
/// the count differs from `count`.
fn variable_names(names: &[String], count: usize, prefix: &str) -> Option<Vec<String>> {
    if names.is_empty() {
        Some((1..=count).map(|k| format!("{prefix}{k}")).collect())
    } else {
        (names.len() == count).then(|| names.to_vec())
    }
}

/// Return the dash of design-variable series `index`: the first four variables are solid, the next
/// four dashed, and so on. In a dense history, which has no markers, neighbors also differ:
/// variable `i` takes pattern `(i + i / 4) mod 4`.
fn series_dash(index: usize, dense: bool) -> Option<&'static str> {
    let group = index / 4;
    SERIES_DASHES[if dense { index + group } else { group } % SERIES_DASHES.len()]
}

/// Return the feasibility marks of the objective panel: `(row, feasible)` pairs. Row 0 gets a
/// mark only when it is infeasible; later rows get a mark for each recorded verdict.
fn verdict_marks(feasible: Option<&[Option<bool>]>) -> Vec<(usize, bool)> {
    feasible
        .unwrap_or_default()
        .iter()
        .enumerate()
        .filter_map(|(row, verdict)| match (row, verdict) {
            (0, Some(false)) => Some((0, false)),
            (0, _) | (_, None) => None,
            (_, Some(value)) => Some((row, *value)),
        })
        .collect()
}

/// Return finite display limits: unequal limits stay; equal limits widen by
/// `0.05 * max(1, |low|)` on each side (DesignOptPy `_finite_limits`).
///
/// Input: finite `low <= high`. Output: `(low, high)` with `low < high`.
pub(crate) fn finite_limits(low: f64, high: f64) -> (f64, f64) {
    if low != high {
        return (low, high);
    }
    let half_width = 0.05 * low.abs().max(1.0);
    (low - half_width, high + half_width)
}

/// Return finite display limits of one design coordinate from its bounds and its recorded values
/// (DesignOptPy `_design_limits`).
///
/// Inputs: the bounds (`-inf` lower and `+inf` upper allowed, `lower <= upper`), the recorded
/// values of the coordinate, and the rule. With `use_design_space_limits` and two finite bounds, the
/// result is [`finite_limits`] of the bounds. Otherwise the finite history extremes `h_lo` and `h_hi`
/// are used: without `use_design_space_limits`, `finite_limits(h_lo, h_hi)`; with it, each infinite
/// side takes `h_lo - 0.05 (h_hi - h_lo)` or `h_hi + 0.05 (h_hi - h_lo)`, and a constant history
/// takes the value of `finite_limits(h_lo, h_hi)` on that side.
/// Output: finite `(low, high)` with `low < high`.
/// Errors (`InvalidInput`): a NaN bound or `lower > upper`; no finite history value when the history
/// is needed; a history outside a finite bound that inverts the limits.
pub(crate) fn design_limits(
    lower: f64,
    upper: f64,
    history: &[f64],
    use_design_space_limits: bool,
) -> Result<(f64, f64)> {
    if lower.is_nan() || upper.is_nan() || lower > upper {
        return Err(invalid(
            "design bounds must not be nan and need lower <= upper",
        ));
    }
    if use_design_space_limits && lower.is_finite() && upper.is_finite() {
        return Ok(finite_limits(lower, upper));
    }
    let (h_lo, h_hi) = crate::frame::data_range(history.iter().copied())
        .ok_or_else(|| invalid("design history needs a finite value for its display limits"))?;
    if !use_design_space_limits {
        return Ok(finite_limits(h_lo, h_hi));
    }
    let (fallback_lo, fallback_hi) = if h_lo == h_hi {
        finite_limits(h_lo, h_hi)
    } else {
        let padding = 0.05 * (h_hi - h_lo);
        (h_lo - padding, h_hi + padding)
    };
    let low = if lower.is_finite() {
        lower
    } else {
        fallback_lo
    };
    let high = if upper.is_finite() {
        upper
    } else {
        fallback_hi
    };
    // Both limits are finite here, so `>=` also covers equal limits.
    if low >= high {
        return Err(invalid(
            "design history lies outside the bounds of its coordinate",
        ));
    }
    Ok((low, high))
}

/// Normalize each design column for the normalized panels (the DesignOptPy dashboard rule).
///
/// Inputs: finite designs, one row per record, and bounds per column. A column with two finite
/// bounds maps `lower` to 0 and `upper` to 1. Another column maps its history minimum to 0 and its
/// maximum to 1, and its flag is true ("history range"). A fixed interval (`lower == upper`) or a
/// constant history maps to zero. Output: the normalized matrix and one flag per column.
fn normalized_histories(
    designs: ArrayView2<'_, f64>,
    lower: &[f64],
    upper: &[f64],
) -> (Array2<f64>, Vec<bool>) {
    let mut normalized = Array2::zeros(designs.dim());
    let mut from_history = vec![false; designs.ncols()];
    for (c, column) in designs.columns().into_iter().enumerate() {
        let (mut low, mut high) = (lower[c], upper[c]);
        if !(low.is_finite() && high.is_finite()) {
            (low, high) = column
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
                    (a.min(v), b.max(v))
                });
            from_history[c] = true;
        }
        if high > low {
            for (row, &value) in column.iter().enumerate() {
                normalized[[row, c]] = (value - low) / (high - low);
            }
        }
    }
    (normalized, from_history)
}

/// Return `values[last] - values` per column: the change from each record to the final record.
fn final_minus_current(values: ArrayView2<'_, f64>) -> Array2<f64> {
    let last = values.nrows().saturating_sub(1);
    let mut difference = values.to_owned();
    for (c, mut column) in difference.columns_mut().into_iter().enumerate() {
        let final_value = values[[last, c]];
        column.mapv_inplace(|value| final_value - value);
    }
    difference
}

/// Return the value at quantile `q` of sorted finite samples by linear interpolation.
///
/// This is the NumPy `quantile` default ("linear", the seventh method of Hyndman and Fan): the
/// virtual index is `(n - 1) q`; the value interpolates between its two neighbors, from the upper
/// neighbor when the weight is at least one half, as NumPy does, so both agree to the last bit.
fn linear_quantile(sorted: &[f64], q: f64) -> f64 {
    let last = sorted.len() - 1;
    let virtual_index = last as f64 * q;
    if virtual_index >= last as f64 {
        return sorted[last];
    }
    if virtual_index < 0.0 {
        return sorted[0];
    }
    let previous = virtual_index.floor();
    let gamma = virtual_index - previous;
    let (a, b) = (sorted[previous as usize], sorted[previous as usize + 1]);
    let difference = b - a;
    if gamma >= 0.5 {
        b - difference * (1.0 - gamma)
    } else {
        a + difference * gamma
    }
}

/// Return about `count` contour levels at value quantiles of the finite samples, or `None` when the
/// quantile rule keeps the count (DesignOptPy `_contour_levels`).
///
/// Input: any samples (nonfinite samples are ignored) and a count. The levels are the quantiles
/// `k / (count + 1)`, `k = 1..=count` (linear interpolation), each rounded to three significant
/// digits, then sorted, made unique, and restricted to values strictly inside the sampled range.
/// Output: the levels when at least two remain; `None` for a count below one, no finite sample, a
/// constant field, or fewer than two remaining levels. The caller then chooses the levels itself, and
/// a color key must not name quantiles.
///
/// Theory: evenly spaced values put most levels where the field is steep and few where it is flat.
/// Quantile levels give each band between two levels about the same area of the sampled slice, so
/// the shape of the field stays visible everywhere. The bands then have unequal value steps, which
/// the color key states.
pub(crate) fn quantile_levels(values: impl Iterator<Item = f64>, count: usize) -> Option<Vec<f64>> {
    let mut finite: Vec<f64> = values.filter(|v| v.is_finite()).collect();
    if count < 1 || finite.is_empty() {
        return None;
    }
    finite.sort_by(f64::total_cmp);
    let (low, high) = (finite[0], finite[finite.len() - 1]);
    // A constant field has no quantile inside its range.
    if high <= low {
        return None;
    }
    let step = 1.0 / (count + 1) as f64;
    let mut rounded: Vec<f64> = (1..=count)
        .map(|k| round_significant(linear_quantile(&finite, k as f64 * step)))
        .collect();
    rounded.sort_by(f64::total_cmp);
    rounded.dedup();
    let inside: Vec<f64> = rounded
        .into_iter()
        .filter(|&v| v > low && v < high)
        .collect();
    (inside.len() >= 2).then_some(inside)
}

/// Round a finite value to three significant digits (Python `float(f"{value:.3g}")`).
/// Exact decimal ties round to even, as Python does: 1.125 gives 1.12.
fn round_significant(value: f64) -> f64 {
    format!("{value:.2e}").parse().unwrap_or(value)
}

/// Contour levels resolved for one field.
struct ResolvedLevels {
    /// Levels of the contour lines, strictly increasing.
    levels: Vec<f64>,
    /// True when the quantile rule set the levels; the key then names them.
    quantile: bool,
}

/// Resolve the requested levels of a field with finite range `[low, high]`, `low < high`.
/// A count takes the quantile levels when the rule gives them, otherwise `count` evenly spaced
/// levels `low + (high - low) k / (count + 1)`, `k = 1..=count`. Explicit values stay as given.
fn resolve_levels(
    values: ArrayView2<'_, f64>,
    requested: &ContourLevels,
    low: f64,
    high: f64,
) -> ResolvedLevels {
    match requested {
        ContourLevels::Values(levels) => ResolvedLevels {
            levels: levels.clone(),
            quantile: false,
        },
        ContourLevels::Count(count) => match quantile_levels(values.iter().copied(), *count) {
            Some(levels) => ResolvedLevels {
                levels,
                quantile: true,
            },
            None => ResolvedLevels {
                levels: (1..=*count)
                    .map(|k| low + (high - low) * k as f64 / (*count + 1) as f64)
                    .collect(),
                quantile: false,
            },
        },
    }
}

/// Return the displacement of the schematic gradient arrow (the DesignOptPy dashboard rule).
///
/// Inputs: the arrow origin inside the grid box `[low, low + span]`, a finite gradient, and a
/// finite nonnegative scale. The displacement is `d = scale * span * g / ||g||` (componentwise), then
/// `d` times `min_i r_i` clamped to `[0, 1]`, with `r_i = (clip(origin_i + d_i) - origin_i) / d_i`
/// for `d_i != 0` and 1 otherwise, so the head stays inside the box. Output: the displacement; a zero
/// gradient gives zero. Equal spans keep the gradient direction in design units; unequal spans can
/// turn it, because the arrow is scaled per coordinate.
pub(crate) fn arrow_displacement(
    origin: [f64; 2],
    gradient: [f64; 2],
    low: [f64; 2],
    span: [f64; 2],
    scale: f64,
) -> [f64; 2] {
    let norm = gradient[0].hypot(gradient[1]);
    if norm == 0.0 {
        return [0.0, 0.0];
    }
    let delta = [0, 1].map(|i| scale * span[i] * (gradient[i] / norm));
    let ratio = (0..2)
        .map(|i| {
            if delta[i] == 0.0 {
                1.0
            } else {
                let end = (origin[i] + delta[i]).clamp(low[i], low[i] + span[i]);
                (end - origin[i]) / delta[i]
            }
        })
        .fold(f64::INFINITY, f64::min)
        .clamp(0.0, 1.0);
    delta.map(|d| ratio * d)
}

/// One history curve of a panel.
struct Curve {
    /// Legend text (plain text); empty gives no legend entry.
    label: String,
    /// One value per iteration; a nonfinite value breaks the line and counts as skipped.
    values: Vec<f64>,
    /// Line and marker color.
    color: [u8; 3],
    /// Marker shape of sparse histories.
    shape: Shape,
    /// Optional dash pattern.
    dash: Option<&'static str>,
}

/// Line shape and axis scales of one history panel.
#[derive(Clone, Copy, Debug)]
struct HistoryScales {
    /// How the panel joins consecutive records.
    line: HistoryLine,
    /// Scale of the iteration axis.
    x: AxisScale,
    /// Scale of the value axis.
    y: AxisScale,
}

impl HistoryScales {
    /// Return the line shape and the two axis scales of a renderer (the table of [`AxisScale`]).
    fn of(renderer: HistoryRenderer) -> Self {
        Self {
            line: renderer.line(),
            x: renderer.x_scale(),
            y: renderer.y_scale(),
        }
    }
}

/// Return a fixed range that an axis of `scale` can place, or `None`.
///
/// Input: an optional range `(low, high)` with `low < high`. Output: the range when both limits
/// are finite and, on a logarithmic axis, positive; otherwise `None`, so the panel takes the
/// automatic range of its drawn values. A logarithmic axis has no position for a limit at zero or
/// below, so such a range cannot apply there.
fn placeable(limits: Option<(f64, f64)>, scale: AxisScale) -> Option<(f64, f64)> {
    limits.filter(|&(low, high)| {
        low.is_finite() && high.is_finite() && (scale != AxisScale::Log || low > 0.0)
    })
}

/// Return one fixed vertical range for history panels that share it.
///
/// Inputs: the panel scales, the `(iteration, value)` records of every sharing panel, and whether
/// the panels draw a dotted zero line. Output: the automatic range of the values whose iteration
/// the horizontal axis can show, of zero for a zero line or stems, padded by 4 % of the scaled span,
/// as data values. On a logarithmic value axis only positive values take part, so the range is
/// the automatic logarithmic range of all drawn positive values (`[1, 10]` without one).
fn shared_range(
    scales: HistoryScales,
    records: impl Iterator<Item = (f64, f64)>,
    zero_line: bool,
) -> (f64, f64) {
    let shown = records
        .filter(|&(iteration, _)| has_position(scales.x, iteration))
        .map(|(_, value)| value);
    let zero = (zero_line || scales.line == HistoryLine::Stem).then_some(0.0);
    let axis = Axis::from_scaled_values(shown.chain(zero), None, scales.y).padded(0.04);
    (scales.y.unscaled(axis.low), scales.y.unscaled(axis.high))
}

/// One history panel: curves against the iteration, dotted reference lines, and feasibility marks.
struct HistoryPanel<'a> {
    /// Iteration numbers, finite and strictly increasing.
    iterations: &'a [f64],
    /// Curves in drawing order.
    curves: Vec<Curve>,
    /// Dotted horizontal lines: value and legend markup (escaped text; empty: no entry). A line
    /// without a position on the value axis is not drawn and has no legend entry.
    references: Vec<(f64, String)>,
    /// Feasibility marks `(row, feasible)` on the first curve; a mark without a position is not
    /// drawn.
    verdicts: Vec<(usize, bool)>,
    /// Draw a legend above the panel.
    legend: bool,
    /// Method note below the title, as escaped markup, after the step note of a step history.
    note: String,
    /// Vertical-axis label.
    y_label: String,
    /// Optional fixed vertical range; see [`placeable`] for a logarithmic value axis.
    y_limits: Option<(f64, f64)>,
    /// Optional fixed horizontal range; see [`placeable`] for a logarithmic iteration axis.
    x_limits: Option<(f64, f64)>,
    /// Line shape and axis scales.
    scales: HistoryScales,
}

impl<'a> HistoryPanel<'a> {
    /// Return a panel of `curves` with the given label and scales, and no references, feasibility
    /// marks, legend, note, or fixed ranges.
    fn new(
        iterations: &'a [f64],
        curves: Vec<Curve>,
        y_label: String,
        scales: HistoryScales,
    ) -> Self {
        Self {
            iterations,
            curves,
            references: Vec::new(),
            verdicts: Vec::new(),
            legend: false,
            note: String::new(),
            y_label,
            y_limits: None,
            x_limits: None,
            scales,
        }
    }

    /// Return the axis ranges of the panel in scaled values and the fixed ranges that apply.
    ///
    /// The horizontal range covers the iterations. The automatic vertical range covers the
    /// values whose iteration the horizontal axis can show, the reference lines, and zero for
    /// stems; values without a position on the value axis take no part.
    fn axes(&self) -> PanelAxes {
        let scales = self.scales;
        let x_limits = placeable(self.x_limits, scales.x);
        let y_limits = placeable(self.y_limits, scales.y);
        let x = Axis::from_scaled_values(self.iterations.iter().copied(), x_limits, scales.x);
        let shown = |row: &usize| has_position(scales.x, self.iterations[*row]);
        let rows = self.iterations.len();
        let values = self
            .curves
            .iter()
            .flat_map(move |curve| (0..rows).filter(shown).map(|row| curve.values[row]))
            .chain(self.references.iter().map(|reference| reference.0))
            .chain((scales.line == HistoryLine::Stem).then_some(0.0));
        let y = Axis::from_scaled_values(values, y_limits, scales.y);
        PanelAxes {
            x,
            y,
            x_limits,
            y_limits,
        }
    }
}

/// Axis ranges of one history panel: scaled values, and the fixed ranges in data values.
struct PanelAxes {
    /// Horizontal range in scaled values.
    x: Axis,
    /// Vertical range in scaled values.
    y: Axis,
    /// Fixed horizontal range that applies, in data values.
    x_limits: Option<(f64, f64)>,
    /// Fixed vertical range that applies, in data values.
    y_limits: Option<(f64, f64)>,
}

/// Draw one history panel.
///
/// Counts: every value with a position on both axes is plotted; a nonfinite value is skipped as
/// nonfinite; a finite value without a position (the initial iteration on a logarithmic iteration
/// axis, or a value at zero or below on a logarithmic value axis) is skipped as nonpositive and
/// named in the count note. A nonfinite value at an iteration that the horizontal axis can show
/// gets the open grey triangle of missing values on the horizontal axis.
fn draw_history_panel(panel: &HistoryPanel<'_>, options: &PlotOptions) -> Result<SvgPlot> {
    let scales = panel.scales;
    let dense = panel.iterations.len() > DENSE_POINTS;
    let line_width: f64 = if dense { 1.3 } else { 1.5 };
    let axes = panel.axes();
    let has_x = |row: usize| has_position(scales.x, panel.iterations[row]);
    let placed = |row: usize, value: f64| has_x(row) && has_position(scales.y, value);
    let first = panel.curves.first();
    let drawn_verdicts: Vec<(usize, bool)> = panel
        .verdicts
        .iter()
        .copied()
        .filter(|&(row, _)| first.is_some_and(|curve| placed(row, curve.values[row])))
        .collect();
    let missing: Vec<usize> = panel
        .curves
        .iter()
        .flat_map(|curve| {
            curve
                .values
                .iter()
                .enumerate()
                .filter(|&(row, v)| !v.is_finite() && has_x(row))
                .map(|(row, _)| row)
        })
        .collect();
    let references: Vec<&(f64, String)> = panel
        .references
        .iter()
        .filter(|reference| has_position(scales.y, reference.0))
        .collect();
    let mut legend = Vec::new();
    if panel.legend {
        for curve in panel.curves.iter().filter(|curve| !curve.label.is_empty()) {
            legend.push(LegendEntry {
                text: escape(&curve.label),
                handle: Handle::Line {
                    color: curve.color,
                    width: line_width.max(1.6),
                    dash: curve.dash,
                    marker: (!dense).then_some(curve.shape),
                },
            });
        }
        for (_, label) in references.iter().filter(|r| !r.1.is_empty()) {
            legend.push(LegendEntry {
                text: label.clone(),
                handle: Handle::Line {
                    color: NEUTRAL_COLOR,
                    width: 1.2,
                    dash: Some(DOT),
                    marker: None,
                },
            });
        }
        if drawn_verdicts.iter().any(|v| v.1) {
            legend.push(LegendEntry {
                text: "feasible design".into(),
                handle: Handle::Marker {
                    color: GOOD_COLOR,
                    shape: Shape::Circle,
                },
            });
        }
        if drawn_verdicts.iter().any(|v| !v.1) {
            legend.push(LegendEntry {
                text: "infeasible design".into(),
                handle: Handle::Marker {
                    color: BAD_COLOR,
                    shape: Shape::Cross,
                },
            });
        }
        if !missing.is_empty() {
            legend.push(LegendEntry {
                text: format!("value unavailable ({})", missing.len()),
                handle: Handle::Marker {
                    color: NEUTRAL_COLOR,
                    shape: Shape::Gap,
                },
            });
        }
    }
    let mut notes = Vec::new();
    if scales.line == HistoryLine::Step {
        notes.push(STEP_NOTE.to_string());
    }
    if !panel.note.is_empty() {
        notes.push(panel.note.clone());
    }
    let decor = Decor {
        legend,
        integer_x: true,
        items: "records",
        note: notes.join("; "),
        axis_scales: true,
        ..Decor::default()
    };
    let panel_options = PlotOptions {
        y_label: panel.y_label.clone(),
        x_limits: axes.x_limits,
        y_limits: axes.y_limits,
        x_scale: scales.x,
        y_scale: scales.y,
        ..options.clone()
    };
    let mut canvas = Canvas::new(&panel_options, axes.x, axes.y, &decor)?;
    // Reference lines lie behind the data.
    for (value, _) in &references {
        let py = canvas
            .y_screen(*value)
            .expect("a drawn reference line has a position");
        write!(
            canvas.svg,
            "<path d=\"M{:.3},{py:.3}H{:.3}\" stroke=\"{}\" stroke-width=\"1\" stroke-dasharray=\"{DOT}\" fill=\"none\"/>",
            canvas.left,
            canvas.left + canvas.width,
            hex(NEUTRAL_COLOR)
        )
        .unwrap();
    }
    let (mut plotted, mut nonfinite, mut nonpositive) = (0, 0, 0);
    for curve in &panel.curves {
        let points: Vec<Option<(f64, f64)>> = panel
            .iterations
            .iter()
            .zip(&curve.values)
            .map(|(&i, &v)| canvas.try_point(i, v))
            .collect();
        for (point, value) in points.iter().zip(&curve.values) {
            match point {
                Some(_) => plotted += 1,
                None if !value.is_finite() => nonfinite += 1,
                None => nonpositive += 1,
            }
        }
        let drawn: Vec<(f64, f64)> = points.iter().flatten().copied().collect();
        let marked = if scales.line == HistoryLine::Stem {
            // Each stem stands alone, so a sparse history marks every value and a dense one none.
            draw_stems(
                &mut canvas,
                &drawn,
                line_width,
                line_color(curve.color),
                curve.dash,
            );
            if dense { Vec::new() } else { drawn }
        } else {
            let (path, isolated) = line_path(&points, scales.line == HistoryLine::Step);
            write!(
                canvas.svg,
                "<path d=\"{path}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{line_width}\" stroke-linejoin=\"round\"{}/>",
                hex(line_color(curve.color)),
                curve
                    .dash
                    .map(|d| format!(" stroke-dasharray=\"{d}\""))
                    .unwrap_or_default()
            )
            .unwrap();
            if dense { isolated } else { drawn }
        };
        let radius = if dense { 2.4 } else { 3.2 };
        for (px, py) in marked {
            marker_svg(
                &mut canvas.svg,
                curve.shape,
                px,
                py,
                radius,
                curve.color,
                1.0,
            );
        }
    }
    if let Some(curve) = first {
        for &(row, feasible) in &drawn_verdicts {
            let (px, py) = canvas
                .try_point(panel.iterations[row], curve.values[row])
                .expect("a drawn feasibility mark has a position");
            if feasible {
                marker_with_edge(
                    &mut canvas.svg,
                    Shape::Circle,
                    px,
                    py,
                    4.0,
                    GOOD_COLOR,
                    1.0,
                    Some([0xFF, 0xFF, 0xFF]),
                );
            } else {
                marker_svg(&mut canvas.svg, Shape::Cross, px, py, 4.0, BAD_COLOR, 1.0);
            }
        }
    }
    // Missing values are marked on the horizontal axis, outside the clipped data group.
    if !missing.is_empty() {
        canvas.svg.push_str("</g>");
        let axis_y = canvas.top + canvas.height + 5.0;
        let (left, right) = (canvas.left - 0.5, canvas.left + canvas.width + 0.5);
        for &row in &missing {
            let Some(px) = canvas
                .x_screen(panel.iterations[row])
                .filter(|px| (left..=right).contains(px))
            else {
                continue;
            };
            marker_svg(
                &mut canvas.svg,
                Shape::Gap,
                px,
                axis_y,
                4.5,
                NEUTRAL_COLOR,
                1.0,
            );
        }
        canvas.svg.push_str("<g>");
    }
    Ok(canvas.finish_scaled(plotted, nonfinite, nonpositive))
}

/// Return the SVG path data of a line through screen points; `None` breaks the line. `step` joins
/// two points by a horizontal segment and a vertical jump at the later point. Also return the
/// points that have no neighbor on either side, which need a marker to be seen.
fn line_path(points: &[Option<(f64, f64)>], step: bool) -> (String, Vec<(f64, f64)>) {
    let mut path = String::new();
    let mut isolated = Vec::new();
    let mut run: Vec<(f64, f64)> = Vec::new();
    let flush = |run: &mut Vec<(f64, f64)>, isolated: &mut Vec<(f64, f64)>| {
        if run.len() == 1 {
            isolated.push(run[0]);
        }
        run.clear();
    };
    for point in points {
        match point {
            Some((px, py)) => {
                if run.is_empty() {
                    write!(path, "M{px:.3},{py:.3}").unwrap();
                } else if step {
                    write!(path, "H{px:.3}V{py:.3}").unwrap();
                } else {
                    write!(path, "L{px:.3},{py:.3}").unwrap();
                }
                run.push((*px, *py));
            }
            None => flush(&mut run, &mut isolated),
        }
    }
    flush(&mut run, &mut isolated);
    (path, isolated)
}

/// Append the path data of axis-aligned data rectangles to `path`, one subpath per run of equal
/// cells in a grid row. `cells[j][i]` marks cell `i` of row `j` (between nodes `j` and `j + 1`).
/// Each rectangle reaches `overlap` pixels into its right and upper neighbors, which closes the
/// hairline seams that anti-aliasing leaves between abutting cells.
fn cell_runs(
    canvas: &Canvas,
    x: &[f64],
    y: &[f64],
    selected: impl Fn(usize, usize) -> bool,
    overlap: f64,
) -> String {
    let mut path = String::new();
    for j in 0..y.len() - 1 {
        let mut i = 0;
        while i < x.len() - 1 {
            if !selected(i, j) {
                i += 1;
                continue;
            }
            let start = i;
            while i < x.len() - 1 && selected(i, j) {
                i += 1;
            }
            let (left, bottom) = canvas.point(x[start], y[j]);
            let (right, top) = canvas.point(x[i], y[j + 1]);
            write!(
                path,
                "M{left:.2},{:.2}H{:.2}V{bottom:.2}H{left:.2}Z",
                top - overlap,
                right + overlap
            )
            .unwrap();
        }
    }
    path
}

/// Return the mean of the four corner values of cell `(i, j)` of a `[y, x]` matrix.
fn cell_mean(values: ArrayView2<'_, f64>, i: usize, j: usize) -> f64 {
    (values[[j, i]] + values[[j, i + 1]] + values[[j + 1, i]] + values[[j + 1, i + 1]]) / 4.0
}

/// Return the index of the band `[edges[b], edges[b + 1]]` that holds `value`, clamped to the bands.
fn band_index(edges: &[f64], value: f64) -> usize {
    let bands = edges.len() - 1;
    edges[1..bands]
        .iter()
        .take_while(|&&edge| edge <= value)
        .count()
        .min(bands - 1)
}

/// Return the zero-level boundary polylines of one residual matrix.
fn boundary_polylines(
    landscape: &LandscapeData<'_>,
    residual: ArrayView2<'_, f64>,
) -> Result<Vec<Vec<[f64; 2]>>> {
    let data = contours_2d(
        landscape.x,
        landscape.y,
        residual,
        &[0.0],
        &FieldLimits::default(),
    )?;
    let segments: Vec<&ContourSegment> = data.segments.iter().collect();
    let span = |nodes: &[f64]| (nodes[nodes.len() - 1] - nodes[0]).max(f64::MIN_POSITIVE);
    Ok(polylines(&segments, [span(landscape.x), span(landscape.y)]))
}

/// One drawn constraint boundary: its polylines in data units, its color, and its dash pattern.
type Boundary = (Vec<Vec<[f64; 2]>>, [u8; 3], Option<&'static str>);

/// Draw the contour panel of a two-variable dashboard. Counts: the recorded designs of the path.
fn draw_contour_panel(
    data: &PointResultData<'_>,
    style: &PointResultPlotOptions,
    plan: &DashboardPlan,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    let landscape = data
        .landscape
        .as_ref()
        .expect("the contour panel has a landscape");
    let history = &data.history;
    let path: Vec<[f64; 2]> = history
        .designs
        .rows()
        .into_iter()
        .map(|row| [row[0], row[1]])
        .collect();
    let (x_nodes, y_nodes) = (landscape.x, landscape.y);
    let grid_low = [x_nodes[0], y_nodes[0]];
    let grid_high = [x_nodes[x_nodes.len() - 1], y_nodes[y_nodes.len() - 1]];
    let mut notes = Vec::new();
    // The objective field, its levels, and its banded key.
    let mut field: Option<(ArrayView2<'_, f64>, Vec<f64>, ResolvedLevels)> = None;
    if style.show_contour {
        let values = landscape
            .objective
            .expect("validated: the contour field has values");
        let (low, high) =
            crate::frame::data_range(values.iter().copied()).expect("validated: finite values");
        if high > low {
            let resolved = resolve_levels(values, &style.contour_levels, low, high);
            let mut edges: Vec<f64> = std::iter::once(low)
                .chain(resolved.levels.iter().copied())
                .chain([high])
                .collect();
            edges.sort_by(f64::total_cmp);
            edges.dedup();
            field = Some((values, edges, resolved));
        } else {
            notes.push("constant objective on this slice".to_string());
        }
    }
    if style.show_contour {
        notes.insert(0, format!("background: {}", escape(&style.scalar_name)));
    }
    // Constraint boundaries and the infeasible region.
    let mut boundaries: Vec<Boundary> = Vec::new();
    let mut infeasible: Option<Array2<f64>> = None;
    let mut legend_constraints = Vec::new();
    if plan.constraints_drawn {
        if let Some(first) = landscape.inequality.first() {
            let mut largest = first.to_owned();
            for matrix in &landscape.inequality[1..] {
                largest.zip_mut_with(matrix, |a, &b| *a = a.max(b));
            }
            let cells = (x_nodes.len() - 1) * (y_nodes.len() - 1);
            let violated = (0..cells).any(|k| {
                cell_mean(
                    largest.view(),
                    k % (x_nodes.len() - 1),
                    k / (x_nodes.len() - 1),
                ) > 0.0
            });
            if violated {
                legend_constraints.push(LegendEntry {
                    text: "infeasible region".into(),
                    handle: Handle::Patch {
                        fill: "url(#infeasible)".into(),
                        opacity: 1.0,
                        stroke: None,
                    },
                });
                infeasible = Some(largest);
            }
        }
        for (kind, matrices, color) in [
            ("inequality", &landscape.inequality, NEUTRAL_COLOR),
            ("equality", &landscape.equality, item_color(3)),
        ] {
            let count = matrices.len();
            for (k, matrix) in matrices.iter().enumerate() {
                let dash = if kind == "inequality" {
                    INEQUALITY_DASHES[k % INEQUALITY_DASHES.len()]
                } else {
                    Some(EQUALITY_DASHES[k % EQUALITY_DASHES.len()])
                };
                boundaries.push((boundary_polylines(landscape, *matrix)?, color, dash));
                let label = if count == 1 {
                    Some(format!("{kind} boundary"))
                } else if count <= MAX_BOUNDARY_ENTRIES {
                    Some(format!("{kind} boundary {}", k + 1))
                } else if k == 0 {
                    Some(format!("{kind} boundaries ({count})"))
                } else {
                    None
                };
                if let Some(text) = label {
                    legend_constraints.push(LegendEntry {
                        text,
                        handle: Handle::Line {
                            color,
                            width: 1.6,
                            dash,
                            marker: None,
                        },
                    });
                }
            }
        }
    }
    // The schematic gradient arrow.
    let span = [grid_high[0] - grid_low[0], grid_high[1] - grid_low[1]];
    let arrow = data.gradient.as_ref().and_then(|arrow| {
        let norm = arrow.gradient[0].hypot(arrow.gradient[1]);
        (norm > 0.0 && style.gradient_arrow_scale > 0.0).then(|| {
            let displacement = arrow_displacement(
                arrow.origin,
                arrow.gradient,
                grid_low,
                span,
                style.gradient_arrow_scale,
            );
            (arrow, displacement)
        })
    });
    // Limits and scaling.
    let use_bounds = style.use_design_space_as_axis_limits;
    let (x_axis, y_axis, equal, outline) = if use_bounds {
        let [(x_lo, x_hi), (y_lo, y_hi)] = [plan.display_limits[0], plan.display_limits[1]];
        let (x_span, y_span) = (x_hi - x_lo, y_hi - y_lo);
        let x_limits = (x_lo - DESIGN_MARGIN * x_span, x_hi + DESIGN_MARGIN * x_span);
        let y_limits = (y_lo - DESIGN_MARGIN * y_span, y_hi + DESIGN_MARGIN * y_span);
        let comparable = x_span > 0.0
            && y_span > 0.0
            && x_span.max(y_span) <= EQUAL_SCALE_SPAN_RATIO * x_span.min(y_span);
        let bounds = [
            history.lower_bounds[0],
            history.upper_bounds[0],
            history.lower_bounds[1],
            history.upper_bounds[1],
        ];
        (
            Some(x_limits),
            Some(y_limits),
            options.equal_aspect.unwrap_or(comparable),
            bounds.iter().all(|v| v.is_finite()).then_some(bounds),
        )
    } else {
        (None, None, options.equal_aspect == Some(true), None)
    };
    let x = Axis::from_values(
        [grid_low[0], grid_high[0]]
            .into_iter()
            .chain(path.iter().map(|p| p[0])),
        x_axis,
    );
    let y = Axis::from_values(
        [grid_low[1], grid_high[1]]
            .into_iter()
            .chain(path.iter().map(|p| p[1])),
        y_axis,
    );
    let dense = path.len() > DENSE_POINTS;
    let path_color = item_color(0);
    let mut legend = vec![
        LegendEntry {
            text: "design path".into(),
            handle: Handle::Line {
                color: path_color,
                width: 1.6,
                dash: None,
                marker: (!dense).then_some(Shape::Circle),
            },
        },
        LegendEntry {
            text: "start".into(),
            handle: Handle::OpenMarker {
                color: NEUTRAL_COLOR,
                shape: Shape::Circle,
                width: 1.5,
            },
        },
        LegendEntry {
            text: "final".into(),
            handle: Handle::OpenMarker {
                color: NEUTRAL_COLOR,
                shape: Shape::Diamond,
                width: 1.6,
            },
        },
    ];
    if let Some((arrow, _)) = &arrow
        && !arrow.label.is_empty()
    {
        legend.push(LegendEntry {
            text: escape(&arrow.label),
            handle: Handle::Arrow {
                color: NEUTRAL_COLOR,
            },
        });
    }
    legend.extend(legend_constraints);
    let colorbar = field.as_ref().map(|(_, edges, resolved)| Colorbar {
        axis: Axis {
            low: edges[0],
            high: edges[edges.len() - 1],
        },
        label: label_markup(&if resolved.quantile {
            format!("{}, levels at quantiles", style.scalar_name)
        } else {
            style.scalar_name.clone()
        }),
        map: ColorMap::Field,
        integer: false,
        data: None,
        bands: Some(edges.clone()),
    });
    let decor = Decor {
        legend,
        colorbar,
        equal_aspect: equal,
        items: "designs",
        note: notes.join("; "),
        ..Decor::default()
    };
    let panel_options = PlotOptions {
        x_label: plan.names[0].clone(),
        y_label: plan.names[1].clone(),
        x_limits: x_axis,
        y_limits: y_axis,
        ..options.clone()
    };
    let mut canvas = Canvas::new(&panel_options, x, y, &decor)?;
    // The field: one path per band, each cell in the band of its corner mean.
    if let Some((values, edges, resolved)) = &field {
        let bands = edges.len() - 1;
        let mut band_of = Array2::<usize>::zeros((y_nodes.len() - 1, x_nodes.len() - 1));
        for ((j, i), band) in band_of.indexed_iter_mut() {
            *band = band_index(edges, cell_mean(*values, i, j));
        }
        for band in 0..bands {
            let cells = cell_runs(
                &canvas,
                x_nodes,
                y_nodes,
                |i, j| band_of[[j, i]] == band,
                0.6,
            );
            if cells.is_empty() {
                continue;
            }
            let fraction = if bands > 1 {
                band as f64 / (bands - 1) as f64
            } else {
                0.0
            };
            write!(
                canvas.svg,
                "<path d=\"{cells}\" fill=\"{}\" stroke=\"none\"/>",
                hex(ColorMap::Field.color(fraction))
            )
            .unwrap();
        }
        let lines = contours_2d(
            x_nodes,
            y_nodes,
            *values,
            &resolved.levels,
            &FieldLimits::default(),
        )?;
        let mut line_data = String::new();
        for segment in &lines.segments {
            let (a, b) = (
                canvas.point(segment.points[0][0], segment.points[0][1]),
                canvas.point(segment.points[1][0], segment.points[1][1]),
            );
            write!(line_data, "M{:.2},{:.2}L{:.2},{:.2}", a.0, a.1, b.0, b.1).unwrap();
        }
        if !line_data.is_empty() {
            write!(
                canvas.svg,
                "<path d=\"{line_data}\" stroke=\"{}\" stroke-width=\"0.5\" fill=\"none\"/>",
                hex(FIELD_LINE_COLOR)
            )
            .unwrap();
        }
    }
    // The infeasible region: a red hatch over the cells with a positive corner mean.
    if let Some(largest) = &infeasible {
        write!(
            canvas.svg,
            "<defs><pattern id=\"infeasible\" width=\"6\" height=\"6\" patternUnits=\"userSpaceOnUse\" patternTransform=\"rotate(45)\"><rect width=\"6\" height=\"6\" fill=\"{red}\" fill-opacity=\"0.06\"/><path d=\"M0,0v6\" stroke=\"{red}\" stroke-opacity=\"0.45\" stroke-width=\"1.2\"/></pattern></defs>",
            red = hex(BAD_COLOR)
        )
        .unwrap();
        let cells = cell_runs(
            &canvas,
            x_nodes,
            y_nodes,
            |i, j| cell_mean(largest.view(), i, j) > 0.0,
            0.0,
        );
        write!(
            canvas.svg,
            "<path d=\"{cells}\" fill=\"url(#infeasible)\" stroke=\"none\"/>"
        )
        .unwrap();
    }
    // The bounds outline uses the declared bounds, so a fixed coordinate shows as a line.
    if let Some([x_lo, x_hi, y_lo, y_hi]) = outline {
        let (left, bottom) = canvas.point(x_lo, y_lo);
        let (right, top) = canvas.point(x_hi, y_hi);
        write!(
            canvas.svg,
            "<path d=\"M{left:.2},{bottom:.2}H{right:.2}V{top:.2}H{left:.2}Z\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.8\"/>",
            hex(BOUNDS_OUTLINE_COLOR)
        )
        .unwrap();
    }
    for (chains, color, dash) in &boundaries {
        let mut boundary = String::new();
        for chain in chains {
            for (k, point) in chain.iter().enumerate() {
                let (px, py) = canvas.point(point[0], point[1]);
                write!(
                    boundary,
                    "{}{px:.2},{py:.2}",
                    if k == 0 { 'M' } else { 'L' }
                )
                .unwrap();
            }
        }
        if !boundary.is_empty() {
            write!(
                canvas.svg,
                "<path d=\"{boundary}\" stroke=\"{}\" stroke-width=\"1.6\" fill=\"none\" stroke-linejoin=\"round\"{}/>",
                hex(line_color(*color)),
                dash.map(|d| format!(" stroke-dasharray=\"{d}\""))
                    .unwrap_or_default()
            )
            .unwrap();
        }
    }
    // The design path, its start, and its end.
    let screen: Vec<Option<(f64, f64)>> = path
        .iter()
        .map(|p| Some(canvas.point(p[0], p[1])))
        .collect();
    let (line, _) = line_path(&screen, false);
    write!(
        canvas.svg,
        "<path d=\"{line}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\" stroke-linejoin=\"round\"/>",
        hex(path_color),
        if dense { 1.0 } else { 1.5 }
    )
    .unwrap();
    if !dense {
        for &(px, py) in screen.iter().flatten() {
            marker_with_edge(
                &mut canvas.svg,
                Shape::Circle,
                px,
                py,
                2.8,
                path_color,
                1.0,
                Some([0xFF, 0xFF, 0xFF]),
            );
        }
    }
    if let (Some(Some(start)), Some(Some(end))) = (screen.first(), screen.last()) {
        write!(
            canvas.svg,
            "<circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"5.5\" fill=\"#ffffff\" stroke=\"{}\" stroke-width=\"1.5\"/>",
            start.0,
            start.1,
            hex(NEUTRAL_COLOR)
        )
        .unwrap();
        open_marker_svg(
            &mut canvas.svg,
            Shape::Diamond,
            end.0,
            end.1,
            5.0,
            NEUTRAL_COLOR,
            1.6,
            None,
            1.0,
        );
    }
    if let Some((arrow, displacement)) = &arrow {
        let start = canvas.point(arrow.origin[0], arrow.origin[1]);
        let end = canvas.point(
            arrow.origin[0] + displacement[0],
            arrow.origin[1] + displacement[1],
        );
        arrow_svg(&mut canvas.svg, start, end, NEUTRAL_COLOR, 2.0);
    }
    Ok(canvas.finish(path.len(), 0))
}

/// Draw the surface panel of a two-variable dashboard as a 3D scene.
/// Counts: the scene primitives (two triangles per cell and the drawn designs); a design with a
/// nonfinite recorded value is skipped and counted.
fn draw_surface_panel(
    data: &PointResultData<'_>,
    style: &PointResultPlotOptions,
    plan: &DashboardPlan,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    let landscape = data
        .landscape
        .as_ref()
        .expect("the surface panel has a landscape");
    let values = landscape
        .objective
        .expect("validated: the surface has values");
    let (x, y) = (landscape.x, landscape.y);
    let (low, high) =
        crate::frame::data_range(values.iter().copied()).expect("validated: finite values");
    let mut scene = Scene3d::default();
    for j in 0..y.len() - 1 {
        for i in 0..x.len() - 1 {
            let corner = |a: usize, b: usize| [x[a], y[b], values[[b, a]]];
            let mean = cell_mean(values, i, j);
            let fraction = if high > low {
                (mean - low) / (high - low)
            } else {
                0.5
            };
            let color = blend(SURFACE_LOW, SURFACE_HIGH, fraction);
            let [p00, p10, p11, p01] = [
                corner(i, j),
                corner(i + 1, j),
                corner(i + 1, j + 1),
                corner(i, j + 1),
            ];
            for points in [[p00, p10, p11], [p00, p11, p01]] {
                scene.triangles.push(Triangle3d {
                    points,
                    color,
                    opacity: 0.85,
                });
            }
        }
    }
    if style.show_surface_scatter {
        let history = &data.history;
        for (row, &value) in history
            .designs
            .rows()
            .into_iter()
            .zip(history.objective_values)
        {
            scene.points.push(Point3d {
                position: [row[0], row[1], value],
                color: item_color(0),
                radius: 3.0,
            });
        }
    }
    let camera = Camera3d {
        normalize_axes: true,
        axis_labels: [
            plan.names[0].clone(),
            plan.names[1].clone(),
            style.scalar_name.clone(),
        ],
        ..Camera3d::default()
    };
    scene3d_svg(&scene, &camera, options)
}

/// A Pareto archive with its final population and the design bounds, borrowed from the caller.
///
/// A caller of `designopt_point::population::ParetoResult` passes `pareto_designs` and
/// `pareto_objectives` directly. For the population, it stacks `final_population.objectives` into a
/// matrix with `k` columns, with a row of NaN for each member whose objectives are `None`; this
/// view skips and counts such rows.
#[derive(Clone, Debug)]
pub struct ParetoArchiveData<'a> {
    /// Finite archive designs, one row per archive member.
    pub pareto_designs: ArrayView2<'a, f64>,
    /// Finite archive objectives, rows aligned with `pareto_designs`, `k >= 2` columns.
    pub pareto_objectives: ArrayView2<'a, f64>,
    /// Optional final population objectives with `k` columns. A row with a nonfinite value is an
    /// invalid member: it is skipped and counted.
    pub final_population_objectives: Option<ArrayView2<'a, f64>>,
    /// Lower bound of each design column; `-inf` allowed, NaN rejected.
    pub lower_bounds: &'a [f64],
    /// Upper bound of each design column; `+inf` allowed, NaN rejected; `lower <= upper`.
    pub upper_bounds: &'a [f64],
}

/// Drawing choices of [`pareto_archive_svg`].
#[derive(Clone, Debug)]
pub struct ParetoArchivePlotOptions {
    /// Name of each design column; empty gives `x1`, `x2`, and so on.
    pub design_variable_names: Vec<String>,
    /// Name of each objective column; empty gives `f1`, `f2`, and so on.
    pub objective_value_names: Vec<String>,
    /// Ring the final population members that are not in the archive (default true). False hides
    /// a supplied `final_population_objectives`: it is not drawn or counted.
    pub show_population: bool,
    /// Renderer of the front line on the objective panel (default `Line`): the DesignOptPy
    /// `line_type` values. `Stairs` joins the archive rows by steps, `Stem` draws one stem from
    /// zero per archive row, and `SemilogX`, `SemilogY`, and `LogLog` make the first objective
    /// axis, the second, or both logarithmic. The design panel keeps linear axes.
    pub line_type: HistoryRenderer,
    /// Set the design-panel axes to the bounds of the displayed design coordinates (default false):
    /// the first coordinate, and also the second when the archive has two or more design columns.
    /// These bounds must be finite; an infinite bound is an input error, because it has no position
    /// on an axis. False fits the axes to the Pareto designs, and the panel says so.
    pub use_design_space_as_axis_limits: bool,
}

impl Default for ParetoArchivePlotOptions {
    /// Return the DesignOptPy defaults: generated names, the population shown, the `line` front
    /// renderer, and design axes fitted to the designs.
    fn default() -> Self {
        Self {
            design_variable_names: Vec::new(),
            objective_value_names: Vec::new(),
            show_population: true,
            line_type: HistoryRenderer::Line,
            use_design_space_as_axis_limits: false,
        }
    }
}

/// Return the zero-based order of the archive rows by their first objective. The sort is stable:
/// rows with equal first objectives keep their input order.
fn archive_order(objectives: ArrayView2<'_, f64>) -> Vec<usize> {
    let mut order: Vec<usize> = (0..objectives.nrows()).collect();
    order.sort_by(|&a, &b| objectives[[a, 0]].total_cmp(&objectives[[b, 0]]));
    order
}

/// Return the population rows to ring and the number of invalid rows: a row with all values finite
/// that equals no archive row exactly is ringed; a row with a nonfinite value is invalid.
fn ringed_rows(
    population: ArrayView2<'_, f64>,
    archive: ArrayView2<'_, f64>,
) -> (Vec<usize>, usize) {
    let mut ringed = Vec::new();
    let mut invalid_rows = 0;
    for (index, row) in population.rows().into_iter().enumerate() {
        if row.iter().any(|v| !v.is_finite()) {
            invalid_rows += 1;
        } else if !archive.rows().into_iter().any(|member| member == row) {
            ringed.push(index);
        }
    }
    (ringed, invalid_rows)
}

/// Return the range of the value colors of the first objective: its finite range, widened by 0.5
/// on each side when constant, and `(-0.5, 0.5)` for an empty archive.
fn value_range(first_objective: ArrayView1<'_, f64>) -> (f64, f64) {
    let (low, high) =
        crate::frame::data_range(first_objective.iter().copied()).unwrap_or((0.0, 0.0));
    if high > low {
        (low, high)
    } else {
        (low - 0.5, high + 0.5)
    }
}

/// Return the magnification of fitted design axes: `(narrow, wide, ratio)` with zero-based design
/// columns, when the data spans of columns 0 and 1 are both positive and their ratio lies outside
/// `[0.25, 4]`; `None` otherwise. The ratio is the wider span over the narrower one.
fn magnification(designs: ArrayView2<'_, f64>) -> Option<(usize, usize, f64)> {
    let span = |c: usize| {
        crate::frame::data_range(designs.column(c).iter().copied()).map_or(0.0, |(a, b)| b - a)
    };
    let (x_span, y_span) = (span(0), span(1));
    if !(x_span > 0.0 && y_span > 0.0) || (0.25..=4.0).contains(&(x_span / y_span)) {
        return None;
    }
    Some(if x_span > y_span {
        (1, 0, x_span / y_span)
    } else {
        (0, 1, y_span / x_span)
    })
}

/// Draw a Pareto archive in objective space and its first design projection.
///
/// Inputs: `data` holds the archive designs and objectives, an optional final population, and
/// the bounds; `style` holds the names and choices; `options` sets the size and the item limit of
/// each of the two panels, and its `title`, when not empty, titles the objective panel.
/// Output: two panels composed with [`svg_grid`] (two columns).
///
/// Objective panel (heading "objective space"): the archive rows sorted by the first objective
/// (stable for ties), joined by a line ("Pareto front (archive, joined)", drawn with the renderer
/// `line_type`), and drawn as markers colored by their first objective on the light-to-dark blue
/// order ramp ("Pareto design"). With `show_population`, each final member with finite values
/// that equals no archive row exactly is an open grey ring ("final member not in the archive").
/// `Stem` draws one stem from zero per archive row instead of the line, and the vertical range
/// then includes zero. With `SemilogX`, `SemilogY`, or `LogLog`, an archive marker or a ring whose
/// displayed objective is not positive on a logarithmic axis has no position: it is omitted,
/// counted in `skipped`, and named in the count note, and the front line breaks there. A legend
/// entry appears only for a drawn mark.
///
/// Design panel: with one design variable, every objective of the archive over that variable (the
/// first objective in the value colors, the others as open markers of their own shape); with two
/// or more, the archive designs in the first two variables, in the value colors. A heading names
/// the panel, the projection of more than two variables, the fitted axes (without
/// `use_design_space_as_axis_limits`), and, when the two data spans differ by more than a factor
/// of four, how much the narrower axis is magnified ("x2 axis magnified 10 times against x1").
/// A color key labeled `"{f1 name} of the Pareto design"` explains the value colors, when the
/// archive is not empty. `options.equal_aspect: Some(true)` gives the two-variable design panel one
/// screen scale; it then has no magnification line.
///
/// Theory: a Pareto archive stores feasible objective tradeoffs. A design is nondominated when no
/// stored design improves an objective without worsening another. The joining line guides the eye;
/// it does not certify a continuous front or feasible intermediate designs. With more than two
/// objectives, the projection on the first two can make a nondominated row look dominated. The value
/// colors link each point of the front to its design.
///
/// Numerical domain: finite archive values; population rows may hold nonfinite values (invalid
/// members). Bounds may be infinite outward unless `use_design_space_as_axis_limits` displays them.
///
/// Result signals: `plotted` counts the drawn markers (archive markers in both panels, every
/// objective marker of the one-variable design panel, and the ringed members); the front line is
/// not counted. `skipped` counts population rows with a nonfinite value and the objective-panel
/// markers that a logarithmic axis cannot place. A population hidden by `show_population: false`
/// adds to neither count.
///
/// Limits: the design panel always has linear axes, as in DesignOptPy. The view chooses its own
/// scales, so `options.x_scale` and `options.y_scale` must stay linear.
///
/// Errors (`InvalidInput`): set `options.x_limits` or `y_limits`; an `options.x_scale` or
/// `options.y_scale` that is not linear; archive design and objective row
/// counts that differ; nonfinite archive values; no design column; fewer than two objective columns
/// ("multiobjective plotting requires at least two objectives"; an empty `ParetoResult` archive has
/// shape `(0, 0)`); population columns other than the objective count, also for a hidden
/// population; bounds of another length, with NaN, with `lower > upper`, or with an
/// inward infinity; name counts ("objective_value_names must match the objective count",
/// "design_variable_names must match the design dimension"); an infinite bound of a displayed design
/// coordinate with `use_design_space_as_axis_limits` ("use_design_space_as_axis_limits needs finite
/// bounds of the displayed design coordinates"); more archive and shown population rows than
/// `options.max_points`; label texts with invalid XML characters or above 4096 bytes.
pub fn pareto_archive_svg(
    data: &ParetoArchiveData<'_>,
    style: &ParetoArchivePlotOptions,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    // The renderer chooses the scales of the objective panel, so a caller scale would have no effect.
    require_linear_scales(options)?;
    if options.x_limits.is_some() || options.y_limits.is_some() {
        return Err(invalid(
            "the Pareto archive view sets its own axis limits: leave x_limits and y_limits unset",
        ));
    }
    let (designs, objectives) = (data.pareto_designs, data.pareto_objectives);
    if designs.nrows() != objectives.nrows() {
        return Err(invalid(
            "pareto_designs and pareto_objectives must have the same number of rows",
        ));
    }
    if designs
        .iter()
        .chain(objectives.iter())
        .any(|v| !v.is_finite())
    {
        return Err(invalid("the Pareto archive must be finite"));
    }
    let n = designs.ncols();
    let k = objectives.ncols();
    if k < 2 {
        return Err(invalid(
            "multiobjective plotting requires at least two objectives",
        ));
    }
    if n == 0 {
        return Err(invalid("pareto_designs needs at least one design column"));
    }
    if data
        .final_population_objectives
        .is_some_and(|population| population.ncols() != k)
    {
        return Err(invalid(
            "final_population_objectives must have one column per objective",
        ));
    }
    // `show_population: false` hides a supplied population: it is not drawn or counted.
    let population = data
        .final_population_objectives
        .filter(|_| style.show_population);
    check_bounds(data.lower_bounds, data.upper_bounds, n)?;
    let objective_names = variable_names(&style.objective_value_names, k, "f")
        .ok_or_else(|| invalid("objective_value_names must match the objective count"))?;
    let design_names = variable_names(&style.design_variable_names, n, "x")
        .ok_or_else(|| invalid("design_variable_names must match the design dimension"))?;
    for name in objective_names.iter().chain(&design_names) {
        label_check(name)?;
    }
    let displayed = if n == 1 { 1 } else { 2 };
    if style.use_design_space_as_axis_limits
        && (0..displayed)
            .any(|c| !data.lower_bounds[c].is_finite() || !data.upper_bounds[c].is_finite())
    {
        // An axis limit must be a finite number.
        return Err(invalid(
            "use_design_space_as_axis_limits needs finite bounds of the displayed design coordinates",
        ));
    }
    let population_rows = population.map_or(0, |p| p.nrows());
    if designs
        .nrows()
        .checked_add(population_rows)
        .is_none_or(|rows| rows > options.max_points)
    {
        return Err(invalid(
            "Pareto archive and population rows exceed options.max_points",
        ));
    }
    let order = archive_order(objectives);
    let front: Vec<[f64; 2]> = order
        .iter()
        .map(|&r| [objectives[[r, 0]], objectives[[r, 1]]])
        .collect();
    let dense = order.len() > DENSE_POINTS;
    let (value_low, value_high) = value_range(objectives.column(0));
    let value_axis = Axis {
        low: value_low,
        high: value_high,
    };
    let value_color = |value: f64| key_color(ColorMap::Order, value_axis, value);
    let (archive_radius, edge) = if dense {
        (2.2, None)
    } else {
        (4.2, Some(NEUTRAL_COLOR))
    };
    let (ringed, invalid_rows) = population.map_or((Vec::new(), 0), |population| {
        ringed_rows(population, objectives)
    });
    let middle_color = ColorMap::Order.color(0.5);

    // Objective panel. The renderer sets its scales; a mark that an axis cannot place is omitted.
    let scales = HistoryScales::of(style.line_type);
    let ring_points: Vec<[f64; 2]> = population.map_or_else(Vec::new, |p| {
        ringed.iter().map(|&r| [p[[r, 0]], p[[r, 1]]]).collect()
    });
    let placed = |p: &[f64; 2]| has_position(scales.x, p[0]) && has_position(scales.y, p[1]);
    let drawn_archive = front.iter().filter(|p| placed(p)).count();
    let drawn_rings = ring_points.iter().filter(|p| placed(p)).count();
    let mut legend = Vec::new();
    if drawn_archive > 0 {
        legend.push(LegendEntry {
            text: "Pareto design".into(),
            handle: Handle::Marker {
                color: middle_color,
                shape: Shape::Circle,
            },
        });
    }
    if drawn_rings > 0 {
        legend.push(LegendEntry {
            text: "final member not in the archive".into(),
            handle: Handle::OpenMarker {
                color: POPULATION_RING_COLOR,
                shape: Shape::Circle,
                width: 0.9,
            },
        });
    }
    let front_color = if dense { PHASE_COLOR } else { NEUTRAL_COLOR };
    if drawn_archive > 0 {
        legend.push(LegendEntry {
            text: "Pareto front (archive, joined)".into(),
            handle: Handle::Line {
                color: front_color,
                width: 1.2,
                dash: None,
                marker: None,
            },
        });
    }
    let objective_options = PlotOptions {
        x_label: objective_names[0].clone(),
        y_label: objective_names[1].clone(),
        color_label: String::new(),
        x_scale: scales.x,
        y_scale: scales.y,
        ..options.clone()
    };
    let decor = Decor {
        legend,
        items: "markers",
        note: "objective space".into(),
        axis_scales: true,
        ..Decor::default()
    };
    // The vertical range uses the marks that the horizontal axis can show; stems start at zero.
    let marks = || front.iter().chain(&ring_points);
    let x = Axis::from_scaled_values(marks().map(|p| p[0]), None, scales.x);
    let y = Axis::from_scaled_values(
        marks()
            .filter(|p| has_position(scales.x, p[0]))
            .map(|p| p[1])
            .chain((scales.line == HistoryLine::Stem).then_some(0.0)),
        None,
        scales.y,
    );
    let mut canvas = Canvas::new(&objective_options, x, y, &decor)?;
    let screen: Vec<Option<(f64, f64)>> =
        front.iter().map(|p| canvas.try_point(p[0], p[1])).collect();
    if scales.line == HistoryLine::Stem {
        let drawn: Vec<(f64, f64)> = screen.iter().flatten().copied().collect();
        draw_stems(&mut canvas, &drawn, 0.8, line_color(front_color), None);
    } else {
        let (line, _) = line_path(&screen, scales.line == HistoryLine::Step);
        write!(
            canvas.svg,
            "<path d=\"{line}\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.8\" stroke-linejoin=\"round\"/>",
            hex(line_color(front_color))
        )
        .unwrap();
    }
    for (&row, point) in order.iter().zip(&screen) {
        let Some((px, py)) = *point else {
            continue;
        };
        marker_with_edge(
            &mut canvas.svg,
            Shape::Circle,
            px,
            py,
            archive_radius,
            value_color(objectives[[row, 0]]),
            1.0,
            edge,
        );
    }
    let ring_radius = if dense { 2.6 } else { 3.8 };
    for point in &ring_points {
        let Some((px, py)) = canvas.try_point(point[0], point[1]) else {
            continue;
        };
        open_marker_svg(
            &mut canvas.svg,
            Shape::Circle,
            px,
            py,
            ring_radius,
            POPULATION_RING_COLOR,
            0.9,
            None,
            1.0,
        );
    }
    let omitted = front.len() + ring_points.len() - drawn_archive - drawn_rings;
    let objective_panel = canvas.finish_scaled(drawn_archive + drawn_rings, invalid_rows, omitted);

    // Design panel.
    let sorted_designs: Vec<usize> = order.clone();
    let mut notes = Vec::new();
    let mut legend = Vec::new();
    let mut equal = false;
    let (x_values, y_columns): (Vec<f64>, Vec<usize>) = (
        sorted_designs.iter().map(|&r| designs[[r, 0]]).collect(),
        if n == 1 { (0..k).collect() } else { vec![1] },
    );
    let column_values = |c: usize| -> Vec<f64> {
        if n == 1 {
            sorted_designs.iter().map(|&r| objectives[[r, c]]).collect()
        } else {
            sorted_designs.iter().map(|&r| designs[[r, c]]).collect()
        }
    };
    let (x_limits, y_limits) = if style.use_design_space_as_axis_limits {
        let limits = |c: usize| finite_limits(data.lower_bounds[c], data.upper_bounds[c]);
        (Some(limits(0)), (n > 1).then(|| limits(1)))
    } else {
        (None, None)
    };
    if n == 1 {
        notes.push(format!(
            "objectives of the Pareto designs over {}",
            escape(&design_names[0])
        ));
        for (c, name) in objective_names.iter().enumerate() {
            legend.push(LegendEntry {
                text: escape(name),
                handle: if c == 0 {
                    Handle::Marker {
                        color: middle_color,
                        shape: Shape::Circle,
                    }
                } else {
                    Handle::OpenMarker {
                        color: darker_color(item_color(c), 0.75),
                        shape: Shape::of_series(c),
                        width: 1.0,
                    }
                },
            });
        }
    } else {
        notes.push("design space of the Pareto designs".to_string());
        if n > 2 {
            notes.push(format!(
                "projection on {} and {} of {n} variables",
                escape(&design_names[0]),
                escape(&design_names[1])
            ));
        }
        equal = options.equal_aspect == Some(true);
        if !style.use_design_space_as_axis_limits {
            notes.push("axis ranges fitted to the designs (not the bounds)".to_string());
            if !equal && let Some((narrow, wide, ratio)) = magnification(designs) {
                notes.push(format!(
                    "{} axis magnified {} times against {}",
                    escape(&design_names[narrow]),
                    number(ratio),
                    escape(&design_names[wide])
                ));
            }
        }
    }
    let design_options = PlotOptions {
        title: String::new(),
        x_label: design_names[0].clone(),
        y_label: if n == 1 {
            "objective".into()
        } else {
            design_names[1].clone()
        },
        x_limits,
        y_limits,
        color_label: String::new(),
        ..options.clone()
    };
    let colorbar = (!order.is_empty()).then(|| Colorbar {
        axis: value_axis,
        label: label_markup(&format!("{} of the Pareto design", objective_names[0])),
        map: ColorMap::Order,
        integer: false,
        data: None,
        bands: None,
    });
    let decor = Decor {
        legend,
        colorbar,
        equal_aspect: equal,
        items: "markers",
        note: notes.join("; "),
        ..Decor::default()
    };
    let x = Axis::from_values(x_values.iter().copied(), x_limits);
    let y = Axis::from_values(y_columns.iter().flat_map(|&c| column_values(c)), y_limits);
    let mut canvas = Canvas::new(&design_options, x, y, &decor)?;
    let mut plotted = 0;
    // Later objectives first, so the value-colored first objective stays on top.
    for &c in y_columns.iter().rev() {
        let values = column_values(c);
        for ((&row, &px_value), &py_value) in sorted_designs.iter().zip(&x_values).zip(&values) {
            let (px, py) = canvas.point(px_value, py_value);
            if n == 1 && c > 0 {
                open_marker_svg(
                    &mut canvas.svg,
                    Shape::of_series(c),
                    px,
                    py,
                    if dense { 2.2 } else { 3.8 },
                    darker_color(item_color(c), 0.75),
                    1.0,
                    None,
                    1.0,
                );
            } else {
                marker_with_edge(
                    &mut canvas.svg,
                    Shape::Circle,
                    px,
                    py,
                    archive_radius,
                    value_color(objectives[[row, 0]]),
                    1.0,
                    edge,
                );
            }
            plotted += 1;
        }
    }
    let design_panel = canvas.finish(plotted, 0);
    svg_grid(&[objective_panel, design_panel], 2)
}

#[cfg(test)]
#[path = "../tests/private/point_result_vectors.rs"]
mod reference_vectors;
