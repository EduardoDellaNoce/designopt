// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Result views of point optimization: the dashboard of one run, the per-variable summaries, the
//! scalarized-objective views, and the Pareto archive view.

use crate::chart::{HistoryLine, HistoryRenderer, draw_stems, has_position};
use crate::diagnostic::label_check;
use crate::field::{ContourSegment, FieldLimits, contours_2d, polylines};
use crate::frame::{
    ColorMap, Colorbar, Handle, ItemCount, LegendEntry, Omission, OpenShape, Shape, arrow_svg,
    key_color, line_color, marker_svg, marker_with_edge, number, omit, open_marker_svg,
};
use crate::scene::{SceneRenderExtras, render_scene};
use crate::style::{
    BACKGROUND_COLOR, BAD_COLOR, BOUNDS_OUTLINE_COLOR, FIELD_LINE_COLOR, FigureColumn, GOOD_COLOR,
    ITEMS_PER_LINE_STYLE, NEUTRAL_COLOR, ORDER_EDGE_COLOR, PHASE_COLOR, POPULATION_RING_COLOR,
    SURFACE_HIGH, SURFACE_LOW, blend, darker_color, hex, item_color,
};
use crate::{
    AxesOptions, Axis, AxisScale, Camera3d, Canvas, Decor, FigureOptions, Point3d, PointRole,
    Result, Scene3d, SceneMarker, SvgPlot, Triangle3d, escape, invalid, svg_grid,
};
use ndarray::{Array2, ArrayView1, ArrayView2};
use std::fmt::Write;

/// Record count above which a history or path drops its per-record markers and thins its line.
const DENSE_POINTS: usize = 40;
/// Display margin around the design bounds of the contour panel, as a fraction of each span.
const DESIGN_MARGIN: f64 = 0.03;
/// Largest ratio of the two design spans that still gets equal scaling in the contour panel.
const EQUAL_SCALE_SPAN_RATIO: f64 = 4.0;
/// Largest number of constraint boundaries of one kind that get one legend entry each.
const MAX_BOUNDARY_ENTRIES: usize = 4;
/// Largest number of panels of one figure (the [`svg_grid`] limit) and of contour levels.
const MAX_PANELS: usize = 64;
/// Dot pattern of reference lines, such as the final value and the zero line.
const DOT: &str = "1.5 3.5";
/// Dash patterns of the groups of [`ITEMS_PER_LINE_STYLE`] design variables: solid, dashed, dotted,
/// dash-dot. The seventh and later variables take a dash in addition to their item color.
const SERIES_DASHES: [Option<&str>; 4] = [None, Some("6 3"), Some("1.5 3"), Some("6 3 1.5 3")];
/// Dash patterns of inequality boundaries 1, 2, 3, 4 (then repeated): solid, dash-dot, dotted,
/// dash-dot-dot, scaled by the 1.6-pixel line width.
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
    /// red cross on the objective history. `Some(true)` puts a green ring around the history
    /// marker of a feasible design. The plotting crate evaluates no constraint, so supply the
    /// verdict of the start, for example from your own constraint evaluation (a `PointTrajectory`
    /// gives `None` for row 0). `None` draws no marks.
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
    /// Objective (or merit) values, shape `(y.len(), x.len())`. Finite, or `+inf` for an unavailable
    /// value (for example a design that the model rejects), which the contour and surface panels
    /// mask; NaN and `-inf` are input errors, and at least one value is finite. Required for the
    /// contour field and the surface. [`crate::LandscapeGrid::data`] fills it from a prepared grid.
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
    /// Legend name of the gradient, such as "gradient at the start". The legend adds the drawn
    /// direction: "{label} (ascent, schematic)" for the gradient, or "negative {label} (descent,
    /// schematic)" when the arrow shows the negative gradient. Empty gives no entry.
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
    /// Two columns, filled row by row, or one column for a single-column figure. This is the
    /// default; every panel stays readable at one page width.
    #[default]
    Grid,
    /// One row with every panel.
    Horizontal,
    /// One column with every panel.
    Vertical,
}

impl SubplotStructure {
    /// Return the canonical name: `"grid"`, `"horizontal"`, or `"vertical"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Grid => "grid",
            Self::Horizontal => "horizontal",
            Self::Vertical => "vertical",
        }
    }

    /// Return the layout that a name selects, or `None`.
    ///
    /// The name matches under the choice-name rule of [`designopt_core::choice_names`].
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["grid", "horizontal", "vertical"]) {
            Some("grid") => Some(Self::Grid),
            Some("horizontal") => Some(Self::Horizontal),
            Some("vertical") => Some(Self::Vertical),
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
    /// Return `Count(10)`.
    fn default() -> Self {
        Self::Count(10)
    }
}

/// Drawing choices of [`point_optimization_results_svg`].
#[derive(Clone, Debug)]
pub struct PointResultPlotOptions {
    /// Name of each design column; empty gives `$x_{1}$`, `$x_{2}$`, and so on.
    pub design_variable_names: Vec<String>,
    /// Name of the drawn landscape scalar, in the contour key, the legend heading, and the surface
    /// axis. Write `"merit"` for a merit landscape. Default `"objective"`.
    pub scalar_name: String,
    /// Draw the objective field and contour lines of a two-variable result (default true).
    pub show_contour: bool,
    /// Draw the objective surface of a two-variable result: `Some(true)` draws it, `Some(false)`
    /// omits it, and `None` (default) draws it in a full-width figure only. In one column the
    /// surface box would be small, and the contour panel shows the same landscape.
    pub show_surface: Option<bool>,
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
    /// Renderer of the history panels (default `Line`), one of [`HistoryRenderer`]. It sets the
    /// line shape and the axis scales of the history panels only; the contour, surface, and
    /// pairwise panels keep linear axes. With `Line` or `Stairs`, the objective panel takes a logarithmic vertical axis
    /// by [`AxisScale::log_if_wide`].
    pub line_type: HistoryRenderer,
    /// Panel arrangement (default `Grid`).
    pub subplot_structure: SubplotStructure,
    /// Finite, nonnegative length of the gradient arrow as a fraction of each grid side (default
    /// 0.25). Zero draws no arrow.
    pub gradient_arrow_scale: f64,
    /// Add a value panel and a "final minus current" panel per design variable (default true).
    pub make_individual_design_variable_plots: bool,
    /// Add a normalized history panel and its "final minus current" panel (default true).
    pub make_normalized_design_variable_plots: bool,
    /// Add one pairwise projection panel per coordinate pair after the per-variable panels and
    /// before the contour panel (default true). Scalar histories have no pairs.
    pub pairwise_projections: bool,
    /// Zero-based `[x_index, y_index]` pairs of the pairwise panels, drawn in the given order and
    /// orientation; a repeated pair draws a repeated panel. `None` (default) draws every pair
    /// `[i, j]` with `i < j`. A selection needs `pairwise_projections` and at least one pair of
    /// two distinct indices below the design dimension.
    pub selected_pairs: Option<Vec<[usize; 2]>>,
    /// Largest number of iteration ticks of every history panel. `None` (default) keeps the
    /// automatic ticks. `Some(m)` with `m >= 2` places the ticks at retained iteration numbers:
    /// all of them when there are at most `m`, otherwise `m` evenly spread ones that keep the
    /// first and the last. A cap at least the retained count labels every retained iteration.
    pub maximum_history_ticks: Option<usize>,
    /// One screen scale for the contour and pairwise panels: `None` (default) applies the rule of
    /// [`point_optimization_results_svg`], `Some(true)` forces one scale, and `Some(false)` keeps
    /// independent scales. The history panels always keep independent scales.
    pub equal_aspect: Option<bool>,
}

impl Default for PointResultPlotOptions {
    /// Return the contour on, the surface of a full-width figure, ten quantile levels, bounds as design limits, the `line`
    /// renderer, a two-column grid, an arrow scale of 0.25, all history and pairwise panels, automatic
    /// history ticks, and the equal-scale rule of each panel.
    fn default() -> Self {
        Self {
            design_variable_names: Vec::new(),
            scalar_name: "objective".into(),
            show_contour: true,
            show_surface: None,
            show_surface_scatter: false,
            show_constraints: true,
            contour_levels: ContourLevels::default(),
            use_design_space_as_axis_limits: true,
            line_type: HistoryRenderer::Line,
            subplot_structure: SubplotStructure::Grid,
            gradient_arrow_scale: 0.25,
            make_individual_design_variable_plots: true,
            make_normalized_design_variable_plots: true,
            pairwise_projections: true,
            selected_pairs: None,
            maximum_history_ticks: None,
            equal_aspect: None,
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
    /// Projection of the recorded path on two design coordinates `[x_index, y_index]`
    /// (zero-based), with the designs colored by their recorded scalar.
    Pairwise([usize; 2]),
    /// Objective field, contour lines, constraints, path, and arrow of a two-variable result.
    Contour,
    /// Objective surface of a two-variable result.
    Surface,
}

impl ResultPanel {
    /// Return the panel kind: `"design-history"`, `"objective-history"`, `"normalized"`,
    /// `"normalized-error"`, `"individual"`, `"individual-error"`, `"pairwise"`, `"contour"`, or
    /// `"surface"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DesignHistory => "design-history",
            Self::ObjectiveHistory => "objective-history",
            Self::Normalized => "normalized",
            Self::NormalizedError => "normalized-error",
            Self::Individual(_) => "individual",
            Self::IndividualError(_) => "individual-error",
            Self::Pairwise(_) => "pairwise",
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
/// The dashboard composes the histories of one run and, for two design variables, the objective
/// contour and surface of a supplied landscape. A history shows recorded values against the
/// retained iteration numbers, so sparse retention keeps its gaps. Differences "final minus
/// current" measure the change that remained to the final design; they are not errors relative to
/// a known optimum. No view calls a model: convert solver results (for example with
/// `designopt_point::trajectory`), evaluate the landscape with [`crate::objective_landscape`], and
/// lend it with [`crate::LandscapeGrid::data`].
///
/// Inputs: `data` holds the history (row 0 the initial design), an optional landscape of a
/// two-variable result, and an optional gradient arrow; `style` holds the drawing choices; `figure`
/// sets the size (`width`, `height`) and the item limit (`max_points`) of each panel, and its
/// `title`, when not empty, titles the first panel. Each panel sets its own axis labels.
/// Output: a [`PointResultFigure`] with the composed figure and the drawn panels.
///
/// Panels, in drawing order:
///
/// | Panel | Condition | Content |
/// | --- | --- | --- |
/// | `DesignHistory` | always | every design variable against the iteration; item colors, equal-area markers, a dash for the seventh and later variables; legend above |
/// | `ObjectiveHistory` | always | the recorded scalar, a dotted line at its final value, green rings at feasible designs and filled red crosses with a darker edge at infeasible designs |
/// | `Normalized`, `NormalizedError` | `make_normalized_design_variable_plots` | each column normalized by its two finite bounds, otherwise by its history range (legend suffix `" (history range)"`); fixed intervals and constant histories map to zero; vertical range `[-0.05, 1.05]`, so markers at zero stay whole; then `normalized[last] - normalized` with a dotted zero line |
/// | `Individual(i)`, `IndividualError(i)` | `make_individual_design_variable_plots`, per column | the values (vertical range from the display limits with `use_design_space_as_axis_limits`) and `x[last] - x` with a dotted zero line; all difference panels share one vertical range |
/// | `Pairwise([i, j])` | `pairwise_projections`, per pair of `selected_pairs` (default every `[i, j]` with `i < j`) | the recorded path in coordinates `i` (across) and `j` (up) with start and final markers, and every design with a finite recorded scalar colored by that scalar on the order ramp, with a color key `"recorded {scalar_name}"` per panel; the first pairwise panel has the legend |
/// | `Contour` | two columns and (`show_contour` or drawn constraints) | light objective field and contour lines with a banded color key, hatched infeasible region, constraint boundaries, gradient arrow, and design path with start (open circle) and final (open diamond) markers |
/// | `Surface` | two columns and `show_surface` (default: a full-width figure) | the objective surface over the landscape grid, optionally with the recorded designs at their recorded values |
///
/// Layout: two columns (`Grid`), one row (`Horizontal`), or one column (`Vertical`). Each panel
/// takes the width of `figure`. A grid of several rows keeps the height of `figure` per row on
/// average and gives a row with a pairwise, contour, or surface panel 1.6 times the height of a
/// row of histories, so the equal-scale views get the room. `Grid` at `FigureColumn::Single`
/// stacks the panels in one column, so the figure keeps the single-column width. At most 64
/// panels: every pair of `n >= 12` variables exceeds that limit together with the history
/// panels, so `selected_pairs` keeps a large design inside it.
///
/// Pairwise panels: selecting two coordinates of every recorded design is a coordinate
/// projection. Designs that differ only in the other coordinates fall on one point, and the colors
/// belong to the full designs. One color range, the finite range of the recorded scalars (widened
/// by 0.5 on each side when constant, or by 10 % of the magnitude where 0.5 rounds away), serves
/// every pairwise panel. A design whose recorded scalar is not finite has no marker and counts in
/// `skipped`; the path still passes through it. With `use_design_space_as_axis_limits`, the axes
/// follow the contour-panel rule below; without it, they fit the path. The panels keep linear axes
/// for every renderer.
///
/// History ticks: `maximum_history_ticks: Some(m)` places the iteration ticks of every history
/// panel at retained iteration numbers, `u[floor(k (u.len() - 1) / (m - 1) + 1/2)]` for
/// `k = 0..m` of the sorted unique numbers `u`, with halves rounded up, so both ends stay. Each
/// tick inside the axis range is drawn without thinning; on a logarithmic iteration axis a tick
/// at 0 has no position and is left out. Limiting tick labels changes axis decoration only: every
/// retained record stays drawn, and a sparse history gets no label for an omitted iteration.
///
/// Visibility: `show_contour`, `show_surface`, and `show_constraints` hide supplied landscape
/// matrices. A hidden matrix is checked, but no panel draws or counts it.
///
/// Contour panel: quantile levels give each band between two levels about the same area of the
/// slice, so the shape of the field stays visible where it is flat and where it is steep; the
/// color key states the band limits. The field is drawn cell-wise. Each landscape cell takes the
/// shade of the band that holds the mean of its four corner values; the bands lie between the finite field minimum,
/// the levels, and the finite field maximum, and band `b` of `B` takes the color `b / max(B - 1, 1)`
/// of the white-to-slate ramp. Unavailable values (`+inf`, masking): a cell with an unavailable
/// corner gets no shade and no contour line; a grey hatch in a group of class
/// `objective-unavailable` covers exactly those cells, and the legend adds one entry "objective
/// unavailable". White is the low end of the ramp, so an unmasked blank cell would read as a low
/// value. The levels, the band limits, and the key use the finite values only. `Count(c)` places
/// the levels at value quantiles (linear interpolation, rounded to three significant digits,
/// unique, strictly inside the sampled range) when at least two remain; otherwise it uses `c`
/// evenly spaced levels `low + (high - low) k / (c + 1)`. The color key
/// reads `"{scalar_name}, levels at quantiles"` only when the quantile rule set the levels, and
/// `"{scalar_name}"` otherwise. A constant field draws no shades, no lines, and no key, and the
/// panel notes "constant objective on this slice". Constraint boundaries are the zero level of
/// each residual matrix; the infeasible region hatches each cell whose corner mean of the largest
/// inequality residual is positive. With `use_design_space_as_axis_limits`, the axes show the
/// display limits widened by 3 %, a grey outline at the bounds when all four are finite, and one
/// screen scale when the two spans differ by at most a factor of four (`style.equal_aspect`
/// `Some(b)` overrides that rule); without it, the axes fit the grid box and the path, with one
/// scale only for `style.equal_aspect: Some(true)`.
///
/// Gradient arrow: the arrow starts at its origin. With grid box corner `low` and side lengths
/// `span`, its displacement is `d = gradient_arrow_scale * span * g / ||g||` (componentwise),
/// shortened so its head stays in the grid box. When less than half of it fits and more of the
/// negative gradient `-g` fits, such as at a start in a corner where the ascent leaves the box, the
/// arrow shows `-g` and the legend says "descent". The arrow is a schematic direction cue; its
/// displacement is not a recorded solver step.
///
/// Surface panel: two triangles per landscape cell, shaded by the mean height between light and
/// dark slate, opacity 0.85, under the default camera with normalized axes, in an open wire box. A cell with an
/// unavailable corner has no triangles, so the surface has a hole there. The scene spans the
/// landscape grid; `use_design_space_as_axis_limits` does not change it, because scenes take no
/// axis limits.
///
/// History renderers (`style.line_type`): `Line` joins records by straight segments, `Stairs` by
/// steps, and `Stem` draws one stem from zero per record over a grey baseline at zero (the
/// automatic vertical range then includes zero); `SemilogX`, `SemilogY`, and `LogLog` draw
/// straight segments on a base-10 logarithmic iteration axis, value axis, or both. The renderer sets the scales of the history panels only. With `Line` or `Stairs`, the objective
/// panel takes a logarithmic vertical axis when its finite values are at least two, all positive,
/// and the largest is more than 100 times the smallest ([`AxisScale::log_if_wide`]); the other
/// renderers keep the scales they set.
///
/// Values that a logarithmic axis cannot place: on a logarithmic iteration axis the initial row
/// (iteration 0) has no position, and on a logarithmic value axis a value that is not positive has
/// none. The panel omits the vertex and the marker of that record, breaks the line there, and
/// counts it in `skipped`; the count note names it "omitted as nonpositive on a log axis". A dotted
/// final-value or zero line and a feasibility mark without a position are not drawn, and their
/// legend entries are left out; they add no count. Omission is chosen over clipping, which would
/// draw the line from the panel edge at a false height.
///
/// Fixed ranges on a logarithmic value axis: the normalized range `[-0.05, 1.05]`, the display limits
/// of the individual value panels, and the shared range of the individual difference panels apply
/// only when both limits are positive. Otherwise the panel takes the automatic logarithmic range of
/// its drawn positive values (an axis without one spans `[1, 10]`), and the difference panels share
/// the automatic logarithmic range of all their drawn positive values.
///
/// Numerical domain: finite iterations, designs, and landscape residual values; landscape
/// objective values finite or `+inf` (unavailable, masked), with at least one finite value; recorded
/// objective values may be nonfinite (missing). Bounds may be infinite outward. Unavailable
/// landscape cells are not records: they add no `plotted` or `skipped` count.
///
/// Result signals: `panels` lists the drawn panels; `figure.plotted` and `figure.skipped` sum the
/// panel counts (records of the history panels, designs of the contour panel, colored designs of
/// the pairwise panels, and primitives of the surface scene), so a design shown in several panels
/// counts once per panel. The one count note below the figure, written only when an item is
/// omitted, counts each record once: as omitted when at least one panel omits it. The grid values
/// of the surface have their own clause.
///
/// Limits: a cell-wise field and infeasible region; no callback evaluation. The panels name their
/// own axes, keys, limits, and scales.
///
/// # Errors
///
/// `InvalidInput` for:
/// - `figure` that fails [`FigureOptions::validate`];
/// - row counts that disagree; no row or no design column; nonfinite or nonincreasing
///   iterations; nonfinite designs;
/// - bounds of another length, with NaN, with `lower > upper`, or with an inward infinity;
/// - a name count other than the column count;
/// - `selected_pairs` without `pairwise_projections`; `pairwise_projections` with one design
///   variable; an empty `selected_pairs` or a pair that is not two distinct indices below the
///   dimension;
/// - `maximum_history_ticks` below two;
/// - a landscape for a result with other than two columns; landscape nodes that are not finite,
///   strictly increasing, and at least two per axis; more landscape nodes than
///   `figure.max_points`; matrix shapes other than `[y, x]`; nonfinite residual values; NaN or
///   `-inf` objective values, or an objective without a finite value;
/// - a two-variable result with `show_contour` or `show_surface` and no landscape objective; a
///   landscape with neither an objective nor a residual matrix;
/// - a gradient arrow without a drawn contour panel, outside the grid box, or with nonfinite
///   values; a negative or nonfinite `gradient_arrow_scale`;
/// - contour levels outside the count and value rules;
/// - more than 64 panels; more history values or surface primitives than `figure.max_points`;
/// - label texts with invalid XML characters or above 4096 bytes;
/// - a legend that leaves no room for the data of a panel (increase `figure.height`).
pub fn point_optimization_results_svg(
    data: &PointResultData<'_>,
    style: &PointResultPlotOptions,
    figure: &FigureOptions,
) -> Result<PointResultFigure> {
    let plan = DashboardPlan::new(data, style, figure)?;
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
        open: false,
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
    let columns = match style.subplot_structure {
        SubplotStructure::Grid if figure.column == FigureColumn::Single => 1,
        SubplotStructure::Grid => 2.min(plan.panels.len()),
        SubplotStructure::Horizontal => plan.panels.len(),
        SubplotStructure::Vertical => 1,
    };
    let row_heights = dashboard_row_heights(&plan.panels, columns, figure.height);
    let mut plots = Vec::with_capacity(plan.panels.len());
    // One omission reason per record, over all panels, and the grid values of the surface.
    let mut records = vec![None; history.iterations.len()];
    let mut grid = None;
    for (index, &panel) in plan.panels.iter().enumerate() {
        let title = if index == 0 {
            figure.title.clone()
        } else {
            String::new()
        };
        let panel_figure = FigureOptions {
            title,
            height: row_heights[index / columns],
            ..figure.clone()
        };
        let history_panel = |curves: Vec<Curve>, y_label: &str| HistoryPanel {
            ticks: plan.ticks.as_deref(),
            ..HistoryPanel::new(history.iterations, curves, y_label.to_string(), scales)
        };
        let plot = match panel {
            ResultPanel::DesignHistory => draw_history_panel(
                &HistoryPanel {
                    legend: true,
                    // A flat history gets about two automatic ticks; three let the reader read
                    // the start and final values, as in DesignOptPy.
                    min_y_ticks: 3,
                    ..history_panel(
                        (0..n)
                            .map(|c| curve(c, &plan.names[c], history.designs.column(c).to_vec()))
                            .collect(),
                        "design variable",
                    )
                },
                &panel_figure,
                "iteration",
                &mut records,
            )?,
            ResultPanel::ObjectiveHistory => {
                let values = history.objective_values.to_vec();
                let references = values
                    .last()
                    .filter(|v| v.is_finite())
                    .map(|&last| vec![(last, format!("final value, {}", number(last)))])
                    .unwrap_or_default();
                // The wide-range rule applies to the line and step renderers only.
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
                    open: false,
                };
                draw_history_panel(
                    &HistoryPanel {
                        references,
                        verdicts: verdict_marks(history.feasible),
                        legend: true,
                        ticks: plan.ticks.as_deref(),
                        ..HistoryPanel::new(
                            history.iterations,
                            vec![objective],
                            "objective".into(),
                            HistoryScales { y, ..scales },
                        )
                    },
                    &panel_figure,
                    "iteration",
                    &mut records,
                )?
            }
            ResultPanel::Normalized => draw_history_panel(
                &HistoryPanel {
                    legend: true,
                    y_limits: Some((-0.05, 1.05)),
                    ..history_panel(
                        (0..n)
                            .map(|c| curve(c, &normalized_names[c], normalized.column(c).to_vec()))
                            .collect(),
                        "normalized design variable",
                    )
                },
                &panel_figure,
                "iteration",
                &mut records,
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
                &panel_figure,
                "iteration",
                &mut records,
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
                &panel_figure,
                "iteration",
                &mut records,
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
                &panel_figure,
                "iteration",
                &mut records,
            )?,
            ResultPanel::Pairwise(pair) => {
                // One legend above the first pairwise panel explains the symbols of all of them,
                // and one color key beside the last one explains the colors.
                let first = plan.panels[..index]
                    .iter()
                    .all(|p| !matches!(p, ResultPanel::Pairwise(_)));
                let last = plan.panels[index + 1..]
                    .iter()
                    .all(|p| !matches!(p, ResultPanel::Pairwise(_)));
                draw_pairwise_panel(
                    data,
                    style,
                    &plan,
                    pair,
                    [first, last],
                    &panel_figure,
                    &mut records,
                )?
            }
            ResultPanel::Contour => draw_contour_panel(data, style, &plan, &panel_figure)?,
            ResultPanel::Surface => {
                let (plot, count) =
                    draw_surface_panel(data, style, &plan, &panel_figure, &mut records)?;
                grid = Some(count);
                plot
            }
        };
        plots.push(plot);
    }
    Ok(PointResultFigure {
        figure: with_count_note(
            stacked_rows(&plots, columns)?,
            &[
                Some(ItemCount::of("records", &records, plan.panels.len() > 1)),
                grid,
            ]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>(),
            figure,
        )?,
        panels: plan.panels,
    })
}

/// Height of a dashboard row with a spatial panel (pairwise, contour, or surface), relative to a
/// row of histories.
///
/// A spatial panel draws an equal-scale design slice or a box with its legend and color key, so
/// it needs the height; a history reads well wider and flatter. DesignOptPy uses the same ratio.
const SPATIAL_ROW_HEIGHT: f64 = 1.6;

/// Return the panel height of each row of the dashboard grid: the `rows * height` pixels of the
/// figure, split so that a row with a spatial panel is [`SPATIAL_ROW_HEIGHT`] times as high as a
/// row of histories. A single row keeps `height`. Each row is at least 200 pixels, the minimum of
/// [`FigureOptions::validate`].
fn dashboard_row_heights(panels: &[ResultPanel], columns: usize, height: u32) -> Vec<u32> {
    let rows: Vec<&[ResultPanel]> = panels.chunks(columns).collect();
    let ratios: Vec<f64> = rows
        .iter()
        .map(|row| {
            let spatial = row.iter().any(|panel| {
                matches!(
                    panel,
                    ResultPanel::Pairwise(_) | ResultPanel::Contour | ResultPanel::Surface
                )
            });
            if spatial && rows.len() > 1 {
                SPATIAL_ROW_HEIGHT
            } else {
                1.0
            }
        })
        .collect();
    let total = f64::from(height) * rows.len() as f64;
    let sum: f64 = ratios.iter().sum();
    ratios
        .iter()
        .map(|ratio| ((total * ratio / sum).round() as u32).max(200))
        .collect()
}

/// Compose the dashboard panels in rows of `columns`: [`svg_grid`] when all panels have one
/// height, otherwise one grid per row, stacked with each row at its own height.
fn stacked_rows(plots: &[SvgPlot], columns: usize) -> Result<SvgPlot> {
    let heights: Vec<u32> = plots
        .iter()
        .map(|plot| {
            crate::panels::dimension(&plot.svg[..plot.svg.find('>').unwrap_or(0)], "height")
        })
        .collect::<Result<_>>()?;
    if heights.windows(2).all(|pair| pair[0] == pair[1]) {
        return svg_grid(plots, columns);
    }
    let rows: Vec<SvgPlot> = plots
        .chunks(columns)
        .map(|row| svg_grid(row, columns.min(row.len())))
        .collect::<Result<_>>()?;
    let sizes: Vec<(usize, u32, u32)> = rows
        .iter()
        .map(|row| {
            let end = row.svg.find('>').unwrap_or(0);
            let root = &row.svg[..end];
            Ok((
                end,
                crate::panels::dimension(root, "width")?,
                crate::panels::dimension(root, "height")?,
            ))
        })
        .collect::<Result<_>>()?;
    let width = sizes.iter().map(|s| s.1).max().unwrap_or(0);
    let height: u32 = sizes.iter().map(|s| s.2).sum();
    let name = rows
        .iter()
        .filter_map(|row| crate::root_title(&row.svg))
        .collect::<Vec<_>>()
        .join("; ");
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>{name}</title><rect width=\"100%\" height=\"100%\" fill=\"{}\"/>",
        hex(BACKGROUND_COLOR)
    );
    let mut top = 0;
    for (index, (row, &(end, w, h))) in rows.iter().zip(&sizes).enumerate() {
        crate::panels::nest(
            &mut svg,
            &row.svg[end + 1..row.svg.len() - 6],
            index,
            f64::from(width - w) / 2.0,
            f64::from(top),
            (w, h),
            (w, h),
        );
        top += h;
    }
    svg.push_str("</svg>");
    Ok(SvgPlot {
        svg: crate::coordinate_band::bound_coordinates(svg),
        plotted: rows.iter().map(|row| row.plotted).sum(),
        skipped: rows.iter().map(|row| row.skipped).sum(),
        hidden_back_faces: rows.iter().map(|row| row.hidden_back_faces).sum(),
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
    /// Explicit iteration ticks of the history panels (`maximum_history_ticks`), or `None` for
    /// automatic ticks.
    ticks: Option<Vec<f64>>,
}

impl DashboardPlan {
    /// Validate every input of [`point_optimization_results_svg`] and choose its panels.
    /// See that function for the error list.
    fn new(
        data: &PointResultData<'_>,
        style: &PointResultPlotOptions,
        figure: &FigureOptions,
    ) -> Result<Self> {
        figure.validate()?;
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
        check_design_rows(
            history.iterations,
            history.designs,
            history.lower_bounds,
            history.upper_bounds,
        )?;
        if rows
            .checked_mul(n)
            .is_none_or(|values| values > figure.max_points)
        {
            return Err(invalid("point history values exceed figure.max_points"));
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
        let pairs = projection_pairs(
            n,
            style.pairwise_projections,
            style.selected_pairs.as_deref(),
        )?;
        let ticks = history_tick_cap(style.maximum_history_ticks)?
            .map(|maximum| history_ticks(history.iterations, maximum));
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
            check_landscape(landscape, figure)?;
            let residuals = !landscape.inequality.is_empty() || !landscape.equality.is_empty();
            // The show_* switches hide supplied matrices.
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
        let show_surface = style
            .show_surface
            .unwrap_or(figure.column == FigureColumn::Full);
        if n == 2 && (style.show_contour || show_surface) && !has_objective {
            return Err(invalid(
                "the contour and surface panels need landscape objective values; set show_contour to false and show_surface to Some(false) to omit them",
            ));
        }
        let contour = n == 2 && (style.show_contour || constraints_drawn);
        let surface = n == 2 && show_surface;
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
                .is_none_or(|count| count > figure.max_points)
            {
                return Err(invalid(
                    "the surface needs two triangles per landscape cell within figure.max_points",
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
        panels.extend(pairs.into_iter().map(ResultPanel::Pairwise));
        if contour {
            panels.push(ResultPanel::Contour);
        }
        if surface {
            panels.push(ResultPanel::Surface);
        }
        if panels.len() > MAX_PANELS {
            return Err(invalid(TOO_MANY_PANELS));
        }
        Ok(Self {
            names,
            display_limits,
            panels,
            constraints_drawn,
            ticks,
        })
    }
}

/// Message of a dashboard with more panels than [`svg_grid`] composes.
const TOO_MANY_PANELS: &str = "the dashboard has more than 64 panels";

/// Check the recorded designs of a history: at least one row and one design column, one design row
/// per iteration (checked by the caller), finite strictly increasing iterations, finite designs, and
/// the bound rule of [`check_bounds`].
fn check_design_rows(
    iterations: &[f64],
    designs: ArrayView2<'_, f64>,
    lower: &[f64],
    upper: &[f64],
) -> Result<()> {
    if iterations.is_empty() || designs.ncols() == 0 {
        return Err(invalid(
            "point history needs at least one row and one design column",
        ));
    }
    if iterations.iter().any(|v| !v.is_finite()) || iterations.windows(2).any(|w| w[1] <= w[0]) {
        return Err(invalid("iterations must be finite and strictly increasing"));
    }
    if designs.iter().any(|v| !v.is_finite()) {
        return Err(invalid("point history designs must be finite"));
    }
    check_bounds(lower, upper, designs.ncols())
}

/// Validate the pairwise-projection switch and resolve its coordinate pairs.
///
/// Inputs: the design dimension `n`, the switch, and the optional selection. Checks, in this
/// order: a selection without the switch; the switch with fewer than two variables; the pairs (the
/// shared check of the crate). Output: the selected pairs in their order and orientation, repeated
/// pairs included; every `[i, j]` with `i < j` in lexicographic order without a selection; empty
/// without the switch. All pairs of more variables than the panel limit allows are an input error
/// before the list is built.
fn projection_pairs(
    n: usize,
    switch: bool,
    selected: Option<&[[usize; 2]]>,
) -> Result<Vec<[usize; 2]>> {
    if selected.is_some() && !switch {
        return Err(invalid("selected_pairs requires pairwise_projections"));
    }
    if !switch || (n == 1 && selected.is_none()) {
        return Ok(Vec::new());
    }
    if n < 2 {
        return Err(invalid(
            "pairwise projections require at least two design variables",
        ));
    }
    match selected {
        Some(pairs) => {
            crate::population_stages::check_selected_pairs(pairs, Some(n))?;
            Ok(pairs.to_vec())
        }
        // From n = 12 on, the n (n - 1) / 2 pairs alone exceed the panel limit; a larger n fails
        // here, before the list is built.
        None if n >= 12 => Err(invalid(TOO_MANY_PANELS)),
        None => Ok((0..n)
            .flat_map(|a| (a + 1..n).map(move |b| [a, b]))
            .collect()),
    }
}

/// Validate the cap of explicit history ticks: `None`, or at least two.
fn history_tick_cap(maximum: Option<usize>) -> Result<Option<usize>> {
    if maximum.is_some_and(|m| m < 2) {
        return Err(invalid("maximum_history_ticks must be at least two"));
    }
    Ok(maximum)
}

/// Select at most `maximum` retained iteration coordinates as ticks, keeping both ends.
///
/// Inputs: the iteration coordinates of a history (finite, any order; a repeated value counts
/// once) and the cap, at least two. Output: the sorted unique coordinates `u` when there are at
/// most `maximum` of them; otherwise `u[floor(k (n - 1) / (m - 1) + 1/2)]` for `k = 0..m`, with
/// `n = u.len()` and `m = maximum`: positions spread evenly over the sorted list, which keep the
/// first and the last coordinate.
///
/// The index rounds halves up, computed exactly in integers as
/// `(2 k (n - 1) + m - 1) / (2 (m - 1))`. Rounding halves to even would select another
/// coordinate in the half-way case, for example the middle tick of three over `0, ..., 5`
/// (index 2.5 gives 3). Each tick is a retained coordinate, so a sparse history gets no label for
/// an omitted iteration.
pub(crate) fn history_ticks(iterations: &[f64], maximum: usize) -> Vec<f64> {
    let mut unique = iterations.to_vec();
    unique.sort_by(f64::total_cmp);
    unique.dedup();
    let count = unique.len();
    if count <= maximum {
        return unique;
    }
    let steps = (maximum - 1) as u128;
    let last = (count - 1) as u128;
    (0..maximum as u128)
        .map(|k| unique[((2 * k * last + steps) / (2 * steps)) as usize])
        .collect()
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

/// Check the nodes, size, matrix shapes, and values of a landscape: finite residual matrices, and an
/// objective whose values are finite or `+inf` (unavailable), with at least one finite value.
fn check_landscape(landscape: &LandscapeData<'_>, figure: &FigureOptions) -> Result<()> {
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
        .is_none_or(|nodes| nodes > figure.max_points)
    {
        return Err(invalid("landscape grid nodes exceed figure.max_points"));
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
    }
    if let Some(objective) = &landscape.objective {
        crate::landscape::check_landscape_values(objective.iter().copied())?;
    }
    for matrix in landscape.inequality.iter().chain(&landscape.equality) {
        if matrix.iter().any(|v| !v.is_finite()) {
            return Err(invalid("landscape residual values must be finite"));
        }
    }
    Ok(())
}

/// Return the given names, or `"{prefix}1"`, `"{prefix}2"`, ... when `names` is empty; `None` when
/// the count differs from `count`.
fn variable_names(names: &[String], count: usize, prefix: &str) -> Option<Vec<String>> {
    if names.is_empty() {
        Some(
            (1..=count)
                .map(|k| crate::default_name(prefix, k))
                .collect(),
        )
    } else {
        (names.len() == count).then(|| names.to_vec())
    }
}

/// Return the dash of design-variable series `index`: the first [`ITEMS_PER_LINE_STYLE`] (six)
/// variables are solid, the next six dashed, and so on. In a dense history, which has no markers,
/// neighbors also differ: variable `i` takes pattern `(i + i / 6) mod 4`.
fn series_dash(index: usize, dense: bool) -> Option<&'static str> {
    let group = index / ITEMS_PER_LINE_STYLE;
    SERIES_DASHES[if dense { index + group } else { group } % SERIES_DASHES.len()]
}

/// Return the feasibility marks of the objective panel: `(row, feasible)` pairs, one for each
/// recorded verdict.
fn verdict_marks(feasible: Option<&[Option<bool>]>) -> Vec<(usize, bool)> {
    feasible
        .unwrap_or_default()
        .iter()
        .enumerate()
        .filter_map(|(row, verdict)| verdict.map(|value| (row, value)))
        .collect()
}

/// Return finite display limits: unequal limits stay; equal limits widen by
/// `0.05 * max(1, |low|)` on each side.
///
/// Input: finite `low <= high`. Output: `(low, high)` with `low < high`.
pub(crate) fn finite_limits(low: f64, high: f64) -> (f64, f64) {
    if low != high {
        return (low, high);
    }
    let half_width = 0.05 * low.abs().max(1.0);
    (low - half_width, high + half_width)
}

/// Return finite display limits of one design coordinate from its bounds and its recorded values.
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

/// Normalize each design column for the normalized panels.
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
/// quantile rule keeps fewer than two levels.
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

/// Return the displacement of the schematic gradient arrow.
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

/// Return the displacement of the schematic gradient arrow that starts at `origin`, and whether
/// it shows the gradient (`true`, ascent) or the negative gradient (`false`, descent).
///
/// The arrow shows the gradient with [`arrow_displacement`] when at least half of its length fits
/// in the box. Otherwise, such as at a start in a corner where the ascent leaves the box, it shows
/// the negative gradient when more of that fits. So the arrow always starts at the design where
/// the gradient was evaluated, as a vector is read, and stays visible. Inputs as for
/// [`arrow_displacement`], with positive spans.
fn arrow_placement(
    origin: [f64; 2],
    gradient: [f64; 2],
    low: [f64; 2],
    span: [f64; 2],
    scale: f64,
) -> ([f64; 2], bool) {
    // The fraction of the full length `scale` (in box units) that a displacement keeps.
    let fraction = |d: [f64; 2]| (d[0] / span[0]).hypot(d[1] / span[1]) / scale;
    let ascent = arrow_displacement(origin, gradient, low, span, scale);
    if fraction(ascent) >= 0.5 {
        return (ascent, true);
    }
    let descent = arrow_displacement(origin, [-gradient[0], -gradient[1]], low, span, scale);
    if fraction(descent) > fraction(ascent) {
        (descent, false)
    } else {
        (ascent, true)
    }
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
    /// Draw open markers, for a curve that covers an earlier one (see [`reveal_coincident`]).
    open: bool,
}

/// Dash a curve that covers an earlier curve of its panel and give it open markers, so both stay
/// visible. Normalized objectives often share their end values (1 and 0), and two objectives that
/// change in proportion share the whole line. Two curves coincide when every value pair is the
/// same value (see [`same_value`]) on a value axis of `scale`.
fn reveal_coincident(curves: &mut [Curve], scale: AxisScale) {
    let tolerance = same_value_tolerance(curves, scale);
    let same = |a: &[f64], b: &[f64]| {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(&u, &v)| same_value(u, v, tolerance, scale))
    };
    for later in 1..curves.len() {
        if (0..later).any(|earlier| same(&curves[later].values, &curves[earlier].values)) {
            curves[later].dash = Some("4 3");
            curves[later].open = true;
        }
    }
}

/// Legend text of the open marker that [`nest_coincident_markers`] draws around a marker of
/// equal value.
const NESTED_MARKER_LABEL: &str = "same value as the marker inside";

/// Return the tolerance of [`same_value`] for the curves of one panel: `1e-9` of the span of
/// their scaled values (see [`AxisScale::scaled`]), so the test does not depend on an offset or a
/// unit of the values. A panel whose values are all equal gets zero.
fn same_value_tolerance(curves: &[Curve], scale: AxisScale) -> f64 {
    let (low, high) = curves
        .iter()
        .flat_map(|curve| curve.values.iter())
        .filter_map(|&value| scale.scaled(value))
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), value| {
            (low.min(value), high.max(value))
        });
    // Scale before the subtraction, so the span of -1e308 and 1e308 does not overflow.
    if high > low {
        1e-9 * high - 1e-9 * low
    } else {
        0.0
    }
}

/// Return true when two history values are the same value on a value axis of `scale`: equal, both
/// NaN, or with scaled values (see [`AxisScale::scaled`]) within `tolerance` (see
/// [`same_value_tolerance`]). A tolerance relative to the span, not to the magnitude, keeps
/// values that differ by a visible part of the panel apart, also on top of a large offset.
fn same_value(u: f64, v: f64, tolerance: f64, scale: AxisScale) -> bool {
    if (u.is_nan() && v.is_nan()) || u == v {
        return true;
    }
    match (scale.scaled(u), scale.scaled(v)) {
        (Some(a), Some(b)) => (a - b).abs() <= tolerance,
        _ => false,
    }
}

/// Return the nested markers of a panel, as `(earlier, later, row)`: where a later curve has
/// the finite value of an earlier one (see [`same_value`]), such as two variables with one start
/// value. The later marker would hide the earlier one, so [`nest_coincident_markers`] draws the
/// earlier one as a larger open marker around it. Curves that coincide everywhere are left to
/// [`reveal_coincident`].
fn nested_markers(panel: &HistoryPanel<'_>) -> Vec<(usize, usize, usize)> {
    let (curves, scale) = (&panel.curves, panel.scales.y);
    let tolerance = same_value_tolerance(curves, scale);
    let same_value = |u: f64, v: f64| same_value(u, v, tolerance, scale);
    let mut nested = Vec::new();
    for later in 1..curves.len() {
        for earlier in 0..later {
            let (a, b) = (&curves[earlier], &curves[later]);
            let everywhere = a.values.len() == b.values.len()
                && a.values
                    .iter()
                    .zip(&b.values)
                    .all(|(&u, &v)| same_value(u, v));
            if everywhere {
                continue;
            }
            for (row, (&u, &v)) in a.values.iter().zip(&b.values).enumerate() {
                if u.is_finite() && same_value(u, v) {
                    nested.push((earlier, later, row));
                }
            }
        }
    }
    nested
}

/// Draw the [`nested_markers`] of a panel: the earlier marker as an open marker on top, so both
/// stay visible. The open marker grows with the distance of the two curves in the panel order,
/// so three equal values give two rings. The legend names it (see [`NESTED_MARKER_LABEL`]).
fn nest_coincident_markers(canvas: &mut Canvas, panel: &HistoryPanel<'_>) {
    for (earlier, later, row) in nested_markers(panel) {
        let curve = &panel.curves[earlier];
        let radius = nested_radius(earlier, later);
        if let Some((px, py)) = canvas.try_point(panel.iterations[row], curve.values[row]) {
            open_marker_svg(
                &mut canvas.svg,
                curve.shape,
                px,
                py,
                radius,
                curve.color,
                NESTED_RING_WIDTH,
                None,
                1.0,
            );
        }
    }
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
    /// Explicit iteration ticks (see `Decor::x_ticks`), or `None` for automatic ticks.
    ticks: Option<&'a [f64]>,
    /// Draw the iteration tick labels. False for the upper panels of a stack that shares the
    /// iteration axis of its bottom panel.
    x_tick_labels: bool,
    /// Fixed left margin in pixels, so the panels of a stack align their data areas.
    left_margin: Option<f64>,
    /// Reserve the title band without a title. True for the lower panels of a stack whose first
    /// panel has the title, so the data areas of the stack keep one height.
    reserve_title: bool,
    /// Centered text over the data area, such as "final value unavailable".
    message: Option<&'static str>,
    /// Smallest band above the data area in pixels, so the panels of one grid row align their
    /// data areas when only one of them has a legend; `None` keeps the band of the panel.
    top_band: Option<f64>,
    /// About how many ticks both axes take (see `Decor::tick_count`), so a narrow panel keeps
    /// enough ticks; `None` keeps the automatic count.
    tick_count: Option<usize>,
    /// Smallest number of automatic ticks on a linear value axis (see `Decor::min_y_ticks`).
    min_y_ticks: usize,
    /// Color keys whose band the panel reserves right of its data area (see
    /// `Decor::colorbar_room`), so the panels of a grid column keep one data width beside a key.
    key_room: Vec<Colorbar>,
}

impl<'a> HistoryPanel<'a> {
    /// Return a panel of `curves` with the given label and scales, and no references, feasibility
    /// marks, legend, note, fixed ranges, explicit ticks, fixed margin, reserved title band, or
    /// message.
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
            ticks: None,
            x_tick_labels: true,
            left_margin: None,
            reserve_title: false,
            message: None,
            top_band: None,
            tick_count: None,
            min_y_ticks: 2,
            key_room: Vec::new(),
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
///
/// `records` holds one omission reason per row of the figure ([`crate::frame::ItemCount::of`]).
/// The panel adds the rows that it omits, unless it shows a message: the message then explains
/// why the whole curve is missing.
fn draw_history_panel(
    panel: &HistoryPanel<'_>,
    figure: &FigureOptions,
    x_label: &str,
    records: &mut [Option<Omission>],
) -> Result<SvgPlot> {
    Ok(draw_history_panel_with_top(panel, figure, x_label, records)?.0)
}

/// Draw one history panel as [`draw_history_panel`] does, and also return the height in pixels
/// of the band above its data area, so the other panels of its grid row can take the same band.
fn draw_history_panel_with_top(
    panel: &HistoryPanel<'_>,
    figure: &FigureOptions,
    x_label: &str,
    records: &mut [Option<Omission>],
) -> Result<(SvgPlot, f64)> {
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
                text: figure.text().markup(&curve.label),
                handle: Handle::Line {
                    color: curve.color,
                    width: line_width.max(1.6),
                    dash: curve.dash,
                    marker: (!dense).then_some(curve.shape),
                    open: curve.open,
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
                    open: false,
                },
            });
        }
        // The open marker around a marker of equal value has its own key, so it does not read
        // as the open ring of a feasible design.
        if !dense && let Some(&(earlier, later, _)) = nested_markers(panel).first() {
            let curve = &panel.curves[earlier];
            legend.push(LegendEntry {
                text: NESTED_MARKER_LABEL.into(),
                handle: Handle::OpenMarker {
                    color: curve.color,
                    shape: curve.shape,
                    width: NESTED_RING_WIDTH,
                    radius: Some(nested_radius(earlier, later)),
                },
            });
        }
        if drawn_verdicts.iter().any(|v| v.1) {
            legend.push(LegendEntry {
                text: "feasible design".into(),
                handle: Handle::OpenShapeMarker {
                    edge: GOOD_COLOR,
                    shape: OpenShape::Circle,
                    dash: None,
                    radius: FEASIBLE_RING,
                    width: FEASIBLE_RING_WIDTH,
                },
            });
        }
        if drawn_verdicts.iter().any(|v| !v.1) {
            legend.push(LegendEntry {
                text: "infeasible design".into(),
                handle: Handle::OutlinedMarker {
                    color: BAD_COLOR,
                    shape: Shape::FilledCross,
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
        y_pad_pixels: history_mark_room(panel, dense, !drawn_verdicts.is_empty()),
        x_tick_labels: panel.x_tick_labels,
        left_margin: panel.left_margin,
        colorbar_room: panel.key_room.clone(),
        reserve_title: panel.reserve_title,
        top_band: panel.top_band,
        tick_count: panel.tick_count,
        min_y_ticks: panel.min_y_ticks,
        // One curve has one value per record; several curves count their values.
        items: if panel.curves.len() > 1 {
            "values"
        } else {
            "records"
        },
        // The composed figure writes one count note for all panels.
        count_note: crate::frame::CountNote::InFigure,
        note: notes.join("; "),
        axis_scales: true,
        x_ticks: panel.ticks.map(<[f64]>::to_vec),
        ..Decor::default()
    };
    let panel_axes = AxesOptions {
        x_label: x_label.into(),
        y_label: panel.y_label.clone(),
        x_limits: axes.x_limits,
        y_limits: axes.y_limits,
        x_scale: scales.x,
        y_scale: scales.y,
        ..AxesOptions::default()
    };
    let mut canvas = Canvas::new(figure, &panel_axes, axes.x, axes.y, &decor)?;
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
        for (row, (point, value)) in points.iter().zip(&curve.values).enumerate() {
            let reason = match point {
                Some(_) => {
                    plotted += 1;
                    continue;
                }
                None if !value.is_finite() => {
                    nonfinite += 1;
                    Omission::Nonfinite
                }
                None => {
                    nonpositive += 1;
                    Omission::Nonpositive
                }
            };
            if panel.message.is_none() {
                omit(records, row, reason);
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
        let radius = if dense { 2.4 } else { HISTORY_MARKER };
        for (px, py) in marked {
            if curve.open {
                open_marker_svg(
                    &mut canvas.svg,
                    curve.shape,
                    px,
                    py,
                    radius,
                    curve.color,
                    1.2,
                    None,
                    1.0,
                );
            } else {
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
    }
    if !dense {
        nest_coincident_markers(&mut canvas, panel);
    }
    if let Some(curve) = first {
        for &(row, feasible) in &drawn_verdicts {
            let (px, py) = canvas
                .try_point(panel.iterations[row], curve.values[row])
                .expect("a drawn feasibility mark has a position");
            if feasible {
                // A green ring around the history marker: its shape, not only its color, tells
                // it from the marker of an unclassified record.
                write!(
                    canvas.svg,
                    "<circle cx=\"{px:.2}\" cy=\"{py:.2}\" r=\"{FEASIBLE_RING}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{FEASIBLE_RING_WIDTH}\"/>",
                    hex(GOOD_COLOR)
                )
                .unwrap();
            } else {
                // A filled cross with a darker edge, as DesignOptPy draws its "X" marker.
                crate::frame::marker_with_edge(
                    &mut canvas.svg,
                    Shape::FilledCross,
                    px,
                    py,
                    INFEASIBLE_ARM,
                    BAD_COLOR,
                    1.0,
                    Some(crate::style::darker_color(BAD_COLOR, 0.6)),
                );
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
    if let Some(message) = panel.message {
        write!(
            canvas.svg,
            "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\" fill=\"{}\">{}</text>",
            canvas.left + canvas.width / 2.0,
            canvas.top + canvas.height / 2.0,
            hex(NEUTRAL_COLOR),
            escape(message)
        )
        .unwrap();
    }
    let top = canvas.top;
    Ok((canvas.finish_scaled(plotted, nonfinite, nonpositive), top))
}

/// Half length of one arm of the infeasible-design cross, in pixels. With the feasible circle of
/// radius 4, the cross spans about 1.3 circle diameters, as in DesignOptPy.
const INFEASIBLE_ARM: f64 = 5.3;
/// Radius in pixels of the markers of a sparse history.
const HISTORY_MARKER: f64 = 3.2;
/// Radius in pixels of the green ring around a feasible design of a history.
const FEASIBLE_RING: f64 = 6.3;
/// Stroke width in pixels of the feasibility ring.
const FEASIBLE_RING_WIDTH: f64 = 1.6;
/// Stroke width in pixels of the open marker around a marker of equal value.
const NESTED_RING_WIDTH: f64 = 1.2;
/// Radius of the start ring of a design path and its stroke width, in pixels.
const START_RING: (f64, f64) = (5.5, 1.5);
/// Radius-equivalent of the final diamond of a design path and its stroke width, in pixels.
const FINAL_DIAMOND: (f64, f64) = (5.0, 1.6);

/// Gap in pixels between the largest mark at a panel edge and the axis line.
const MARK_GAP: f64 = 3.0;

/// Return the room in pixels between an end value of a history panel and its data-area edge:
/// the largest mark of the panel (a history marker, an open marker around an equal marker, or a
/// feasibility ring when `verdicts` holds), stroke included, and a gap of 3 pixels, so no mark
/// is cut or touches an axis line. A dense panel without markers keeps the 4 % pad (zero).
fn history_mark_room(panel: &HistoryPanel<'_>, dense: bool, verdicts: bool) -> f64 {
    let mut reach: f64 = 0.0;
    if !dense {
        for curve in &panel.curves {
            reach = reach.max(HISTORY_MARKER * curve.shape.reach() + 0.6);
        }
        for (earlier, later, _) in nested_markers(panel) {
            let shape = panel.curves[earlier].shape;
            reach =
                reach.max(nested_radius(earlier, later) * shape.reach() + NESTED_RING_WIDTH / 2.0);
        }
    }
    if verdicts {
        reach = reach.max(FEASIBLE_RING + FEASIBLE_RING_WIDTH / 2.0);
    }
    if reach > 0.0 { reach + MARK_GAP } else { 0.0 }
}

/// Return the radius in pixels of the open marker of curve `earlier` around the equal marker of
/// curve `later`: it grows with their distance in the panel order, so three equal values give
/// two rings.
fn nested_radius(earlier: usize, later: usize) -> f64 {
    HISTORY_MARKER * (1.0 + 0.5 * (later - earlier) as f64)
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
pub(crate) fn cell_runs(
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

/// Return the four corner values of cell `(i, j)` of a `[y, x]` matrix, bottom row first.
fn cell_corners(values: ArrayView2<'_, f64>, i: usize, j: usize) -> [f64; 4] {
    [
        values[[j, i]],
        values[[j, i + 1]],
        values[[j + 1, i]],
        values[[j + 1, i + 1]],
    ]
}

/// Return whether cell `(i, j)` of a `[y, x]` objective matrix has an unavailable corner (`+inf`).
///
/// The check reads the corners, not their mean, so a cell of large finite values whose corner sum
/// overflows stays available.
fn cell_unavailable(values: ArrayView2<'_, f64>, i: usize, j: usize) -> bool {
    cell_corners(values, i, j).contains(&f64::INFINITY)
}

/// Return the mean of the four corner values of cell `(i, j)` of a `[y, x]` matrix.
///
/// Domain: finite corners give a finite mean, also when their sum exceeds the float64 range (about
/// `1.8e308`; four corners above about `4.5e307` reach it). In that case the function sums the
/// quarters of the corners instead: each quarter is at most a quarter of the largest float64, so
/// no partial sum overflows. A division by four changes only the exponent of a normal float64, so
/// both paths round the same three additions. A `+inf` corner gives `+inf`.
fn cell_mean(values: ArrayView2<'_, f64>, i: usize, j: usize) -> f64 {
    let corners = cell_corners(values, i, j);
    let sum: f64 = corners.iter().sum();
    if sum.is_finite() {
        sum / 4.0
    } else {
        corners.iter().map(|value| value / 4.0).sum()
    }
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

/// Return the band of each cell `[j, i]` of a `[y, x]` landscape: the band of [`band_index`] that
/// holds the mean of its four corner values, or `None` for a cell with an unavailable corner
/// (`+inf`), so the field leaves it unshaded (masking).
pub(crate) fn cell_bands(values: ArrayView2<'_, f64>, edges: &[f64]) -> Array2<Option<usize>> {
    let (rows, columns) = values.dim();
    Array2::from_shape_fn((rows - 1, columns - 1), |(j, i)| {
        (!cell_unavailable(values, i, j)).then(|| band_index(edges, cell_mean(values, i, j)))
    })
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
    figure: &FigureOptions,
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
        notes.insert(
            0,
            format!(
                "background: {} (lighter = lower)",
                figure.text().markup(&style.scalar_name)
            ),
        );
    }
    // Cells with an unavailable corner (`+inf`) are masked: no shade, no line, a grey hatch.
    let unavailable: Option<Array2<bool>> = landscape
        .objective
        .filter(|_| style.show_contour)
        .map(|values| {
            Array2::from_shape_fn((y_nodes.len() - 1, x_nodes.len() - 1), |(j, i)| {
                cell_unavailable(values, i, j)
            })
        })
        .filter(|cells| cells.iter().any(|&masked| masked));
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
                            open: false,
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
            let (displacement, ascent) = arrow_placement(
                arrow.origin,
                arrow.gradient,
                grid_low,
                span,
                style.gradient_arrow_scale,
            );
            (arrow, displacement, ascent)
        })
    });
    // Limits and scaling.
    let DesignAxes {
        x: x_axis,
        y: y_axis,
        equal,
        outline,
    } = design_axes(
        plan,
        history,
        style.use_design_space_as_axis_limits,
        [0, 1],
        style.equal_aspect,
    );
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
    let mut legend = vec![LegendEntry {
        text: "design path".into(),
        handle: Handle::Line {
            color: path_color,
            width: 1.6,
            dash: None,
            marker: (!dense).then_some(Shape::Circle),
            open: false,
        },
    }];
    legend.extend(path_end_entries([true, true]));
    if let Some((arrow, _, ascent)) = &arrow
        && !arrow.label.is_empty()
    {
        let label = if *ascent {
            format!("{} (ascent, schematic)", arrow.label)
        } else {
            format!("negative {} (descent, schematic)", arrow.label)
        };
        legend.push(LegendEntry {
            text: figure.text().markup(&label),
            handle: Handle::Arrow {
                color: NEUTRAL_COLOR,
            },
        });
    }
    legend.extend(legend_constraints);
    if unavailable.is_some() {
        legend.push(crate::progress::unavailable_entry());
    }
    let colorbar = field.as_ref().map(|(_, edges, resolved)| Colorbar {
        axis: Axis {
            low: edges[0],
            high: edges[edges.len() - 1],
        },
        label: figure.text().markup(&if resolved.quantile {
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
        // The composed figure writes one count note for all panels.
        count_note: crate::frame::CountNote::InFigure,
        note: notes.join("; "),
        ..Decor::default()
    };
    let mut panel_axes = AxesOptions {
        x_label: plan.names[0].clone(),
        y_label: plan.names[1].clone(),
        x_limits: x_axis,
        y_limits: y_axis,
        ..AxesOptions::default()
    };
    let mut canvas = Canvas::new(figure, &panel_axes, x, y, &decor)?;
    // The display margin of the bounds keeps the start ring and the final diamond of a design
    // on a bound clear of the axis lines, by the gap of the history panels. A margin of `f`
    // times the span on each side gives `f / (1 + 2 f)` of the data length, so `room` pixels
    // need `f = room / (length - 2 room)`.
    if style.use_design_space_as_axis_limits {
        let room = (START_RING.0 + START_RING.1 / 2.0)
            .max(FINAL_DIAMOND.0 * Shape::Diamond.reach() + FINAL_DIAMOND.1 / 2.0)
            + MARK_GAP;
        let widen = |(low, high): (f64, f64), length: f64| {
            let fraction = room / (length - 2.0 * room);
            (fraction.is_finite() && fraction > DESIGN_MARGIN).then(|| {
                let span = high - low;
                (low - fraction * span, high + fraction * span)
            })
        };
        let wider = [
            widen(plan.display_limits[0], canvas.width).or(panel_axes.x_limits),
            widen(plan.display_limits[1], canvas.height).or(panel_axes.y_limits),
        ];
        if wider != [panel_axes.x_limits, panel_axes.y_limits] {
            [panel_axes.x_limits, panel_axes.y_limits] = wider;
            let x = Axis::from_values(std::iter::empty(), panel_axes.x_limits);
            let y = Axis::from_values(std::iter::empty(), panel_axes.y_limits);
            canvas = Canvas::new(figure, &panel_axes, x, y, &decor)?;
        }
    }
    // The field: one path per band, each cell in the band of its corner mean.
    if let Some((values, edges, resolved)) = &field {
        let bands = edges.len() - 1;
        let band_of = cell_bands(*values, edges);
        for band in 0..bands {
            let cells = cell_runs(
                &canvas,
                x_nodes,
                y_nodes,
                |i, j| band_of[[j, i]] == Some(band),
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
    // Unavailable values: a grey hatch over exactly the masked cells.
    if let Some(masked) = &unavailable {
        crate::chart::missing_pattern(&mut canvas.svg);
        let cells = cell_runs(&canvas, x_nodes, y_nodes, |i, j| masked[[j, i]], 0.0);
        write!(
            canvas.svg,
            "<g class=\"objective-unavailable\"><path d=\"{cells}\" fill=\"url(#missing)\" stroke=\"none\"/></g>"
        )
        .unwrap();
    }
    // The infeasible region: a red hatch over the cells with a positive corner mean.
    if let Some(largest) = &infeasible {
        crate::chart::infeasible_pattern(&mut canvas.svg);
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
    // The start and final markers stay whole at a corner of the bounds, where the 3 % margin is
    // narrower than a marker: they are drawn outside the clip of the data area.
    canvas.svg.push_str("</g>");
    draw_path_ends(
        &mut canvas,
        screen.first().copied().flatten(),
        screen.last().copied().flatten(),
    );
    canvas.svg.push_str("<g clip-path=\"url(#data)\">");
    if let Some((arrow, displacement, _)) = &arrow {
        let tail = arrow.origin;
        let start = canvas.point(tail[0], tail[1]);
        let end = canvas.point(tail[0] + displacement[0], tail[1] + displacement[1]);
        arrow_svg(&mut canvas.svg, start, end, NEUTRAL_COLOR, 2.0);
    }
    Ok(canvas.finish(path.len(), 0))
}

/// Fixed ranges, screen-scale decision, and bounds outline of a design panel of two coordinates.
struct DesignAxes {
    /// Fixed horizontal range, or `None` for the automatic range.
    x: Option<(f64, f64)>,
    /// Fixed vertical range, or `None` for the automatic range.
    y: Option<(f64, f64)>,
    /// One screen scale on both axes.
    equal: bool,
    /// The bounds `[x_lower, x_upper, y_lower, y_upper]`, outlined when all four are finite.
    outline: Option<[f64; 4]>,
}

/// Return the axes of a dashboard design panel of the coordinates `pair` (across, up).
///
/// With `use_bounds`: the display limits of both
/// coordinates widened by 3 % (`DESIGN_MARGIN`) of each span, a bounds outline when all four
/// bounds are finite, and one screen scale when the two spans differ by at most a factor of four
/// (`EQUAL_SCALE_SPAN_RATIO`); `equal_aspect` `Some(b)` overrides that rule. Without it:
/// automatic ranges, no outline, and one scale only for `equal_aspect: Some(true)`.
/// The contour and the pairwise panels use this one rule.
fn design_axes(
    plan: &DashboardPlan,
    history: &PointHistoryData<'_>,
    use_bounds: bool,
    pair: [usize; 2],
    equal_aspect: Option<bool>,
) -> DesignAxes {
    if !use_bounds {
        return DesignAxes {
            x: None,
            y: None,
            equal: equal_aspect == Some(true),
            outline: None,
        };
    }
    let [(x_lo, x_hi), (y_lo, y_hi)] = pair.map(|c| plan.display_limits[c]);
    let (x_span, y_span) = (x_hi - x_lo, y_hi - y_lo);
    let comparable = x_span > 0.0
        && y_span > 0.0
        && x_span.max(y_span) <= EQUAL_SCALE_SPAN_RATIO * x_span.min(y_span);
    let bounds = [
        history.lower_bounds[pair[0]],
        history.upper_bounds[pair[0]],
        history.lower_bounds[pair[1]],
        history.upper_bounds[pair[1]],
    ];
    DesignAxes {
        x: Some((x_lo - DESIGN_MARGIN * x_span, x_hi + DESIGN_MARGIN * x_span)),
        y: Some((y_lo - DESIGN_MARGIN * y_span, y_hi + DESIGN_MARGIN * y_span)),
        equal: equal_aspect.unwrap_or(comparable),
        outline: bounds.iter().all(|v| v.is_finite()).then_some(bounds),
    }
}

/// Return the legend entries of the start (open circle) and final (open diamond) markers of a
/// design path, for the markers that `drawn` marks as drawn.
fn path_end_entries(drawn: [bool; 2]) -> Vec<LegendEntry> {
    let start = LegendEntry {
        text: "start".into(),
        handle: Handle::OpenMarker {
            color: NEUTRAL_COLOR,
            shape: Shape::Circle,
            width: START_RING.1,
            radius: Some(START_RING.0),
        },
    };
    let end = LegendEntry {
        text: "final design".into(),
        handle: Handle::OpenMarker {
            color: NEUTRAL_COLOR,
            shape: Shape::Diamond,
            width: FINAL_DIAMOND.1,
            radius: Some(FINAL_DIAMOND.0),
        },
    };
    [(drawn[0], start), (drawn[1], end)]
        .into_iter()
        .filter_map(|(shown, entry)| shown.then_some(entry))
        .collect()
}

/// Draw the start marker (an open circle with a white center) and the final marker (an open
/// diamond, so the marker of the final design stays visible inside it) of a design path at their
/// screen points; `None` draws no marker.
fn draw_path_ends(canvas: &mut Canvas, start: Option<(f64, f64)>, end: Option<(f64, f64)>) {
    if let Some((px, py)) = start {
        write!(
            canvas.svg,
            "<circle cx=\"{px:.2}\" cy=\"{py:.2}\" r=\"{}\" fill=\"#ffffff\" stroke=\"{}\" stroke-width=\"{}\"/>",
            START_RING.0,
            hex(NEUTRAL_COLOR),
            START_RING.1
        )
        .unwrap();
    }
    if let Some((px, py)) = end {
        open_marker_svg(
            &mut canvas.svg,
            Shape::Diamond,
            px,
            py,
            FINAL_DIAMOND.0,
            NEUTRAL_COLOR,
            FINAL_DIAMOND.1,
            None,
            1.0,
        );
    }
}

/// One projection panel: a recorded path in two coordinates, its designs colored by a recorded
/// scalar, and its start and final markers. The pairwise panels of the dashboard and the
/// projections of the scalarized-objective view draw through it.
struct ProjectionPanel<'a> {
    /// Path points `[across, up]` in recorded order; a nonfinite coordinate breaks the line.
    points: Vec<[f64; 2]>,
    /// Recorded scalar of each point, which colors its marker.
    scalars: &'a [f64],
    /// Whether each point gets a colored marker.
    shown: Vec<bool>,
    /// Shared color key of the scalars, or `None` when no scalar is finite (no markers, no key).
    key: Option<ScalarKey>,
    /// Draw the color key beside this panel. One panel of a grid carries the shared key; the
    /// other panels reserve its band when `reserve_key` is true, so all panels keep the same data
    /// width.
    show_key: bool,
    /// Reserve the band of the color key when this panel does not draw it.
    reserve_key: bool,
    /// The panel shows the recorded scalar against the iteration: whole-number horizontal ticks,
    /// and, with a logarithmic key, a logarithmic vertical axis whose points are base-10
    /// logarithms.
    scalar_history: bool,
    /// Label of the color key, plain text, before the note of the key scale.
    key_label: String,
    /// Color, width in pixels, and legend text of the path line.
    line: ([u8; 3], f64, &'static str),
    /// Draw the start and the final marker.
    ends: [bool; 2],
    /// Draw the legend above the panel.
    legend: bool,
    /// Count the shown earlier records that the final marker covers: when one or more lie within
    /// one marker diameter of the final design on the page, a note "final + n earlier records
    /// here" points to the final marker. A converged search often ends on designs that it
    /// recorded before, and the final marker then hides them.
    stack_note: bool,
    /// Horizontal and vertical axis labels, plain text.
    labels: [String; 2],
    /// Fixed ranges, screen scale, and bounds outline.
    axes: DesignAxes,
    /// Smallest band above the data area in pixels (see [`HistoryPanel`]); `None` keeps the band
    /// of the panel.
    top_band: Option<f64>,
    /// About how many ticks both axes take (see [`HistoryPanel`]); `None` keeps the automatic
    /// count.
    tick_count: Option<usize>,
    /// Fixed left margin in pixels, so the panels of one row keep one data width; `None` keeps
    /// the margin of the panel's own tick labels.
    left_margin: Option<f64>,
}

/// Return the horizontal and vertical ranges of a projection panel: the fixed ranges, or the
/// range of its finite points with a margin of 5 % on each side, so the start ring and the final
/// diamond at a data extreme stay whole.
fn projection_ranges(panel: &ProjectionPanel<'_>) -> (Axis, Axis) {
    let finite: Vec<&[f64; 2]> = panel
        .points
        .iter()
        .filter(|p| p[0].is_finite() && p[1].is_finite())
        .collect();
    let range = |limits: Option<(f64, f64)>, coordinate: usize| {
        Axis::from_values(finite.iter().map(|p| p[coordinate]), limits)
            .padded(if limits.is_some() { 0.0 } else { 0.05 })
    };
    (range(panel.axes.x, 0), range(panel.axes.y, 1))
}

/// How a color key of recorded scalars maps a value onto the order ramp.
#[derive(Clone, Copy, Debug, PartialEq)]
enum ScalarKeyScale {
    /// The finite range of the scalars.
    Linear,
    /// The base-10 logarithm of the scalars: they are positive and span more than two decades,
    /// as a converging objective often does.
    Log,
    /// The range of the scalars after the start: the start lies outside it and the full range is
    /// more than four times as wide, so a linear key would give every later record one color.
    /// The start takes the color of the nearer key end, and the key gets a pointed end on that
    /// side.
    StartBeyond {
        /// The recorded start scalar, named in the key label.
        start: f64,
    },
}

/// The color key of recorded scalars: its range in key values and its scale.
#[derive(Clone, Copy, Debug)]
struct ScalarKey {
    /// Range of the key, in key values (base-10 logarithms for [`ScalarKeyScale::Log`]).
    axis: Axis,
    /// Map from a scalar to a key value.
    scale: ScalarKeyScale,
}

impl ScalarKey {
    /// Return the key of `scalars` (see [`ScalarKeyScale`] for the rule), or `None` when no
    /// scalar is finite.
    fn of(scalars: &[f64]) -> Option<Self> {
        let (low, high) = crate::frame::data_range(scalars.iter().copied())?;
        if low > 0.0 && high / low > 100.0 {
            let logs: Vec<f64> = scalars.iter().map(|v| v.log10()).collect();
            return scalar_key_range(&logs).map(|axis| Self {
                axis,
                scale: ScalarKeyScale::Log,
            });
        }
        let start = scalars[0];
        if let Some((rest_low, rest_high)) = crate::frame::data_range(scalars[1..].iter().copied())
            && start.is_finite()
            && rest_high > rest_low
            && !(rest_low..=rest_high).contains(&start)
            && high - low > 4.0 * (rest_high - rest_low)
        {
            return Some(Self {
                axis: Axis {
                    low: rest_low,
                    high: rest_high,
                },
                scale: ScalarKeyScale::StartBeyond { start },
            });
        }
        scalar_key_range(scalars).map(|axis| Self {
            axis,
            scale: ScalarKeyScale::Linear,
        })
    }

    /// Return the color of a finite scalar; a value beyond the key takes the nearer end color.
    fn color(&self, value: f64) -> [u8; 3] {
        let key_value = match self.scale {
            ScalarKeyScale::Log => value.log10(),
            _ => value,
        };
        key_color(
            ColorMap::Order,
            self.axis,
            key_value.clamp(self.axis.low, self.axis.high),
        )
    }

    /// Return the key label: `label`, with the scale named for a logarithmic key or a start
    /// beyond the key.
    fn label(&self, label: &str) -> String {
        match self.scale {
            ScalarKeyScale::Linear => label.to_string(),
            ScalarKeyScale::Log => format!("log10 of the {label}"),
            ScalarKeyScale::StartBeyond { start } => format!(
                "{label}; start ({}) beyond the scale",
                crate::field::number_text(start)
            ),
        }
    }

    /// Return true when the start lies above the key, false when it lies below, and `None` when
    /// the key covers the start.
    fn start_above(&self) -> Option<bool> {
        match self.scale {
            ScalarKeyScale::StartBeyond { start } => Some(start > self.axis.high),
            _ => None,
        }
    }
}

/// Return the shared color range of recorded scalars: their finite range, or `None` when no
/// scalar is finite.
///
/// A constant scalar `c` widens by 0.5 on each side. From `|c| = 2^52` (about `4.5e15`), `c - 0.5`
/// and `c + 0.5` can round back to `c`, which would give a key without span: one color and two
/// overlapping end labels. The range then widens by 10 % of `|c|` on each side; a widened end that
/// is not finite keeps `c`. The markers then take the middle color of the ramp.
///
/// Input: any scalars. Output: `None`, or a finite range with `low < high`.
fn scalar_key_range(scalars: &[f64]) -> Option<Axis> {
    crate::frame::data_range(scalars.iter().copied()).map(|(low, high)| {
        if high > low {
            return Axis { low, high };
        }
        let padded = Axis {
            low: low - 0.5,
            high: high + 0.5,
        };
        if padded.high > padded.low {
            return padded;
        }
        let margin = 0.1 * low.abs();
        let finite_or_constant = |end: f64| if end.is_finite() { end } else { low };
        Axis {
            low: finite_or_constant(low - margin),
            high: finite_or_constant(high + margin),
        }
    })
}

/// Draw one projection panel on linear axes, and return it with the height in pixels of the band
/// above its data area.
///
/// Drawing order: the bounds outline, the path line (breaking at a nonfinite point), the start
/// and final markers, and the colored markers on the order ramp with a dark navy edge
/// (`ORDER_EDGE_COLOR`), then the stack note of the final marker (see [`ProjectionPanel`]).
/// Counts: `plotted` is the number of colored markers; `skipped` counts the points without one
/// (a nonfinite scalar or coordinate). The panel adds these rows to `records`, one omission
/// reason per row of the figure. The automatic ranges cover the finite points.
fn draw_projection_panel(
    panel: &ProjectionPanel<'_>,
    figure: &FigureOptions,
    records: &mut [Option<Omission>],
) -> Result<(SvgPlot, f64)> {
    let rows = panel.points.len();
    let dense = rows > DENSE_POINTS;
    let markers = panel.key.is_some() && panel.shown.iter().any(|&s| s);
    // Radius of a recorded design in pixels; its legend key copies it.
    let radius = if dense { 2.2 } else { 3.5 };
    let (line_color_rgb, line_width, line_label) = panel.line;
    let mut legend = Vec::new();
    if panel.legend {
        legend.push(LegendEntry {
            text: line_label.into(),
            handle: Handle::Line {
                color: line_color_rgb,
                width: line_width.max(1.2),
                dash: None,
                marker: None,
                open: false,
            },
        });
        if markers {
            legend.push(LegendEntry {
                text: "recorded design".into(),
                handle: Handle::Marker {
                    color: ColorMap::Order.color(0.5),
                    shape: Shape::Circle,
                },
            });
        }
        legend.extend(path_end_entries(panel.ends));
    }
    let key = panel.key.filter(|_| markers).map(|key| Colorbar {
        axis: key.axis,
        label: figure.text().markup(&key.label(&panel.key_label)),
        map: ColorMap::Order,
        integer: false,
        data: None,
        bands: None,
    });
    let (colorbar, colorbar_room) = if panel.show_key {
        (key, Vec::new())
    } else {
        (
            None,
            key.filter(|_| panel.reserve_key).into_iter().collect(),
        )
    };
    let log_y = panel.scalar_history
        && panel
            .key
            .is_some_and(|key| key.scale == ScalarKeyScale::Log);
    // The panel pads an automatic range itself (below), so the canvas adds no second margin.
    let decor = Decor {
        legend,
        colorbar,
        colorbar_room,
        equal_aspect: panel.axes.equal,
        pad: false,
        top_band: panel.top_band,
        tick_count: panel.tick_count,
        left_margin: panel.left_margin,
        integer_x: panel.scalar_history,
        axis_scales: log_y,
        items: "designs",
        legend_marker: Some((radius, 1.0)),
        // The composed figure writes one count note for all panels.
        count_note: crate::frame::CountNote::InFigure,
        ..Decor::default()
    };
    let panel_axes = AxesOptions {
        x_label: panel.labels[0].clone(),
        y_label: panel.labels[1].clone(),
        x_limits: panel.axes.x,
        y_limits: panel.axes.y,
        y_scale: if log_y {
            AxisScale::Log
        } else {
            AxisScale::Linear
        },
        ..AxesOptions::default()
    };
    let (x, y) = projection_ranges(panel);
    let show_key = decor.colorbar.is_some();
    let mut canvas = Canvas::new(figure, &panel_axes, x, y, &decor)?;
    if let Some([x_lo, x_hi, y_lo, y_hi]) = panel.axes.outline {
        let (left, bottom) = canvas.point(x_lo, y_lo);
        let (right, top) = canvas.point(x_hi, y_hi);
        write!(
            canvas.svg,
            "<path d=\"M{left:.2},{bottom:.2}H{right:.2}V{top:.2}H{left:.2}Z\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.8\"/>",
            hex(BOUNDS_OUTLINE_COLOR)
        )
        .unwrap();
    }
    let screen: Vec<Option<(f64, f64)>> = panel
        .points
        .iter()
        .map(|p| canvas.try_point(p[0], p[1]))
        .collect();
    let (line, _) = line_path(&screen, false);
    write!(
        canvas.svg,
        "<path d=\"{line}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{line_width}\" stroke-linejoin=\"round\"/>",
        hex(line_color(line_color_rgb))
    )
    .unwrap();
    // The start ring and the final diamond go under the colored markers, so the scalar color of
    // the start and the final design stays visible inside them.
    let end = |index: usize, drawn: bool| screen.get(index).copied().flatten().filter(|_| drawn);
    let (start, last) = (
        end(0, panel.ends[0]),
        end(rows.wrapping_sub(1), panel.ends[1]),
    );
    draw_path_ends(&mut canvas, start, last);
    let mut plotted = 0;
    if let Some(key) = panel.key.filter(|_| markers) {
        for ((point, &shown), &scalar) in screen.iter().zip(&panel.shown).zip(panel.scalars) {
            if let (Some((px, py)), true) = (*point, shown) {
                marker_with_edge(
                    &mut canvas.svg,
                    Shape::Circle,
                    px,
                    py,
                    radius,
                    key.color(scalar),
                    1.0,
                    Some(ORDER_EDGE_COLOR),
                );
                plotted += 1;
            }
        }
    }
    if let Some(final_point) = last.filter(|_| panel.stack_note && markers) {
        let covered = |p: &Option<(f64, f64)>| {
            p.is_some_and(|(x, y)| (x - final_point.0).hypot(y - final_point.1) <= 2.0 * radius)
        };
        let earlier = screen[..rows - 1]
            .iter()
            .zip(&panel.shown)
            .filter(|&(p, &shown)| shown && covered(p))
            .count();
        if earlier > 0 {
            draw_final_stack_note(&mut canvas, final_point, earlier, &screen);
        }
    }
    // A start beyond the key gets a pointed key end on its side, outside the clipped data group.
    if let Some(above) = panel
        .key
        .and_then(|key| key.start_above())
        .filter(|_| show_key)
    {
        let key = panel.key.expect("a start beyond the key has a key");
        let (left, right) = (
            canvas.left + canvas.width + 18.0,
            canvas.left + canvas.width + 32.0,
        );
        let (base, tip, end) = if above {
            (canvas.top, canvas.top - 10.0, key.axis.high)
        } else {
            let bottom = canvas.top + canvas.height;
            (bottom, bottom + 10.0, key.axis.low)
        };
        canvas.svg.push_str("</g>");
        write!(
            canvas.svg,
            "<path d=\"M{left:.2},{base:.2}L{:.2},{tip:.2}L{right:.2},{base:.2}Z\" fill=\"{}\" stroke=\"{}\" stroke-width=\"0.8\"/>",
            (left + right) / 2.0,
            hex(key_color(ColorMap::Order, key.axis, end)),
            crate::style::AXIS
        )
        .unwrap();
        canvas.svg.push_str("<g>");
    }
    for (row, (point, &shown)) in screen.iter().zip(&panel.shown).enumerate() {
        if point.is_none() || !shown || !markers {
            omit(records, row, Omission::Nonfinite);
        }
    }
    let top = canvas.top;
    Ok((canvas.finish(plotted, rows - plotted), top))
}

/// Draw the note "final + n earlier records here" beside the final marker at `point`, with a thin
/// leader to it.
///
/// The note takes one line, or two lines broken at the space nearest its middle, and at most the
/// width of the data area. It takes the place that lies in the data area, 4 pixels inside its
/// edges, and covers the fewest points of `screen` and of the line between them; of equal places,
/// the first. The places are, nearest first, 12, 26, 40, 60, and 90 pixels above and below the
/// marker (on the side toward the panel center first): the two diagonal places, and the places
/// against the left and the right edge of the data area, each with one and with two lines. The
/// four inner corners of the data area come last. A near place thus wins over a corner, whose long
/// leader would read as a data line, unless it covers more marks. When no place fits, each place
/// moves inside the data area and the same rule chooses, so the data clip never cuts a line.
fn draw_final_stack_note(
    canvas: &mut Canvas,
    point: (f64, f64),
    earlier: usize,
    screen: &[Option<(f64, f64)>],
) {
    let text = format!(
        "final + {earlier} earlier record{} here",
        if earlier > 1 { "s" } else { "" }
    );
    let font = canvas.text.legend;
    let step = font + 2.0;
    // A 4-pixel inset on each side keeps the halo of the text inside the data area.
    let one = crate::surrogate_views::wrap_note(&escape(&text), canvas.width - 8.0, font);
    let middle = text.len() / 2;
    let two = text
        .match_indices(' ')
        .map(|(at, _)| at)
        .min_by_key(|at| at.abs_diff(middle))
        .map(|at| vec![escape(&text[..at]), escape(&text[at + 1..])]);
    // One line where it fits, then the balanced two lines; the wrapped form only when the
    // balanced lines are wider than the data area.
    let fits = |lines: &Vec<String>| {
        lines
            .iter()
            .all(|line| crate::fonts::text_width(line, font) <= canvas.width - 8.0)
    };
    let mut variants: Vec<Vec<String>> = std::iter::once(one.clone())
        .filter(|lines| lines.len() == 1)
        .chain(two.filter(fits))
        .collect();
    if variants.is_empty() {
        variants.push(one);
    }
    let size_of = |lines: &[String]| {
        let width = lines
            .iter()
            .map(|line| crate::fonts::text_width(line, font))
            .fold(0.0, f64::max);
        (width, lines.len() as f64 * step - 2.0)
    };
    let center = (
        canvas.left + 0.5 * canvas.width,
        canvas.top + 0.5 * canvas.height,
    );
    let toward = |offset: f64, middle: f64, at: f64| if at <= middle { offset } else { -offset };
    // The note keeps 4 pixels from the edges of the data area, so it does not touch an axis line.
    let area = [
        canvas.left + 4.0,
        canvas.top + 4.0,
        canvas.left + canvas.width - 4.0,
        canvas.top + canvas.height - 4.0,
    ];
    // Each place: its box [left, top, right, bottom] in screen pixels and its text variant.
    let mut places: Vec<([f64; 4], usize)> = Vec::new();
    for gap in [12.0, 26.0, 40.0, 60.0, 90.0] {
        let (across, up) = (
            toward(gap, center.0, point.0),
            toward(gap, center.1, point.1),
        );
        for dy in [up, -up] {
            for (variant, lines) in variants.iter().enumerate() {
                let (width, height) = size_of(lines);
                let top = if dy > 0.0 {
                    point.1 + dy
                } else {
                    point.1 + dy - height
                };
                // Diagonal from the marker, then level with it against the left or right edge of
                // the data area, where a short vertical leader reaches the marker.
                let beside = |dx: f64| {
                    if dx > 0.0 {
                        point.0 + dx
                    } else {
                        point.0 + dx - width
                    }
                };
                for left in [beside(across), beside(-across), area[0], area[2] - width] {
                    places.push(([left, top, left + width, top + height], variant));
                }
            }
        }
    }
    // The four inner corners of the data area come last, with one line.
    let (width, height) = size_of(&variants[0]);
    for (right, bottom) in [(false, false), (true, false), (false, true), (true, true)] {
        let left = if right { area[2] - width } else { area[0] };
        let top = if bottom { area[3] - height } else { area[1] };
        places.push(([left, top, left + width, top + height], 0));
    }
    let inside =
        |b: &[f64; 4]| b[0] >= area[0] && b[2] <= area[2] && b[1] >= area[1] && b[3] <= area[3];
    let moved_inside = |&(b, variant): &([f64; 4], usize)| {
        let (width, height) = (b[2] - b[0], b[3] - b[1]);
        let left = b[0].clamp(area[0], (area[2] - width).max(area[0]));
        let top = b[1].clamp(area[1], (area[3] - height).max(area[1]));
        ([left, top, left + width, top + height], variant)
    };
    // The records and points every 4 pixels along the recorded-order line between them, so the
    // note hides neither a marker nor the line.
    let mut marks: Vec<(f64, f64)> = screen.iter().flatten().copied().collect();
    for pair in screen.windows(2) {
        if let [Some(a), Some(b)] = pair {
            let steps = ((b.0 - a.0).hypot(b.1 - a.1) / 4.0)
                .ceil()
                .clamp(1.0, 500.0) as usize;
            marks.extend((1..steps).map(|k| {
                let t = k as f64 / steps as f64;
                (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
            }));
        }
    }
    let covers = |b: &[f64; 4]| {
        marks
            .iter()
            .filter(|(x, y)| {
                (b[0] - 4.0..=b[2] + 4.0).contains(x) && (b[1] - 4.0..=b[3] + 4.0).contains(y)
            })
            .count()
    };
    let fitting: Vec<([f64; 4], usize)> =
        places.iter().filter(|(b, _)| inside(b)).copied().collect();
    let candidates: Vec<([f64; 4], usize)> = if fitting.is_empty() {
        places.iter().map(moved_inside).collect()
    } else {
        fitting
    };
    let (spot, variant) = *candidates
        .iter()
        .min_by_key(|(b, _)| covers(b))
        .expect("at least four places");
    let lines = &variants[variant];
    canvas.svg.push_str("<g class=\"final-stack-note\">");
    // The leader starts at the edge of the final diamond, so the marker stays whole. A note that
    // touches the marker needs no leader.
    let end = (
        point.0.clamp(spot[0], spot[2]),
        point.1.clamp(spot[1], spot[3]),
    );
    let length = (end.0 - point.0).hypot(end.1 - point.1);
    if length > 5.0 {
        write!(
            canvas.svg,
            "<path d=\"M{:.2},{:.2}L{:.2},{:.2}\" stroke=\"{}\" stroke-width=\"0.6\"/>",
            point.0 + 5.0 * (end.0 - point.0) / length,
            point.1 + 5.0 * (end.1 - point.1) / length,
            end.0,
            end.1,
            // The note color: a light gray leader parallel to an axis reads as a grid line.
            crate::style::MUTED_TEXT,
        )
        .unwrap();
    }
    // An opaque chip under the note hides the grid lines between its words.
    write!(
        canvas.svg,
        "<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" rx=\"2\" fill=\"{}\" fill-opacity=\"0.92\"/>",
        spot[0] - 2.0,
        spot[1] - 1.0,
        spot[2] - spot[0] + 4.0,
        spot[3] - spot[1] + 2.0,
        hex(BACKGROUND_COLOR),
    )
    .unwrap();
    for (index, line) in lines.iter().enumerate() {
        write!(
            canvas.svg,
            "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"{font}\" fill=\"{}\" stroke=\"{}\" stroke-width=\"2.5\" stroke-linejoin=\"round\" paint-order=\"stroke\">{}</text>",
            0.5 * (spot[0] + spot[2]),
            spot[1] + index as f64 * step + 0.8 * font,
            crate::style::MUTED_TEXT,
            hex(BACKGROUND_COLOR),
            line,
        )
        .unwrap();
    }
    canvas.svg.push_str("</g>");
}

/// Draw one pairwise projection panel of the dashboard: the recorded path in coordinates `pair`
/// (across, up) with its start and final markers, and every design with a finite recorded scalar
/// colored by that scalar on one key shared by all pairwise panels ([`ScalarKey`]). `first` gives
/// the panel the legend, and `last` gives it the shared color key. The panel has no background
/// field and keeps linear axes.
fn draw_pairwise_panel(
    data: &PointResultData<'_>,
    style: &PointResultPlotOptions,
    plan: &DashboardPlan,
    pair: [usize; 2],
    [first, last]: [bool; 2],
    figure: &FigureOptions,
    records: &mut [Option<Omission>],
) -> Result<SvgPlot> {
    let history = &data.history;
    let scalars = history.objective_values;
    let dense = scalars.len() > DENSE_POINTS;
    let panel = ProjectionPanel {
        points: history
            .designs
            .rows()
            .into_iter()
            .map(|row| [row[pair[0]], row[pair[1]]])
            .collect(),
        scalars,
        shown: scalars.iter().map(|v| v.is_finite()).collect(),
        key: ScalarKey::of(scalars),
        show_key: last,
        reserve_key: true,
        scalar_history: false,
        key_label: format!("recorded {}", style.scalar_name),
        line: (item_color(0), if dense { 1.0 } else { 1.5 }, "design path"),
        // The start and the final design are always drawn: designs are finite.
        ends: [true, true],
        legend: first,
        stack_note: false,
        labels: [plan.names[pair[0]].clone(), plan.names[pair[1]].clone()],
        axes: design_axes(
            plan,
            history,
            style.use_design_space_as_axis_limits,
            pair,
            style.equal_aspect,
        ),
        top_band: None,
        tick_count: None,
        left_margin: None,
    };
    Ok(draw_projection_panel(&panel, figure, records)?.0)
}

/// Draw the surface panel of a two-variable dashboard as a 3D scene, and return it with the count
/// of its grid values for the count note of the dashboard.
///
/// Counts: the scene primitives (two triangles per cell and the drawn designs); a design with a
/// nonfinite recorded value is skipped and counted. The panel writes no count note. It adds an
/// undrawn recorded design to `records`, one omission reason per row of the figure.
fn draw_surface_panel(
    data: &PointResultData<'_>,
    style: &PointResultPlotOptions,
    plan: &DashboardPlan,
    figure: &FigureOptions,
    records: &mut [Option<Omission>],
) -> Result<(SvgPlot, ItemCount)> {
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
            // A cell with an unavailable corner (`+inf`) leaves a hole in the surface.
            if cell_unavailable(values, i, j) {
                continue;
            }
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
            // Opaque faces sort one by one from far to near; translucent faces of one color
            // would form one group and tear where the surface folds over itself.
            for points in [[p00, p10, p11], [p00, p11, p01]] {
                scene.triangles.push(Triangle3d {
                    points,
                    color,
                    opacity: 1.0,
                    closed_surface: false,
                });
            }
        }
    }
    if style.show_surface_scatter {
        let history = &data.history;
        for (index, (row, &value)) in history
            .designs
            .rows()
            .into_iter()
            .zip(history.objective_values)
            .enumerate()
        {
            // The scene draws a point only when all its coordinates are finite.
            if !value.is_finite() {
                omit(records, index, Omission::Nonfinite);
            }
            scene.points.push(Point3d {
                position: [row[0], row[1], value],
                color: item_color(0),
                radius: 3.0,
                opacity: 1.0,
                marker: SceneMarker::Disc,
                role: PointRole::Design,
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
    // The dashboard note counts grid values, the unit of the landscape, not the drawn triangles.
    // The counts of the panel stay the drawn primitives.
    let grid: Vec<Option<Omission>> = values
        .iter()
        .map(|v| (!v.is_finite()).then_some(Omission::Nonfinite))
        .collect();
    let plot = render_scene(
        &scene,
        &camera,
        figure,
        &AxesOptions::default(),
        SceneRenderExtras {
            count_note: Some(String::new()),
            // The view angles and the axis scaling, as the DesignOptPy dashboard states them.
            camera_note: false,
            extra_note: format!(
                "orthographic view, azimuth {}°, elevation {}°; each axis normalized separately",
                number(camera.azimuth),
                number(camera.elevation)
            ),
            // An open wire box: panes and grids would crowd the small surface panel.
            wire_box: true,
            ..SceneRenderExtras::default()
        },
    )?;
    Ok((plot, ItemCount::of("grid values", &grid, false)))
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
    /// Name of each design column; empty gives `$x_{1}$`, `$x_{2}$`, and so on.
    pub design_variable_names: Vec<String>,
    /// Name of each objective column; empty gives `f1`, `f2`, and so on.
    pub objective_value_names: Vec<String>,
    /// Ring the final population members that are not in the archive (default true). False hides
    /// a supplied `final_population_objectives`: it is not drawn or counted.
    pub show_population: bool,
    /// Renderer of the front line on the objective panel (default `Line`), one of
    /// [`HistoryRenderer`]. `Stairs` joins the archive rows by steps, `Stem` draws one stem from
    /// zero per archive row, and `SemilogX`, `SemilogY`, and `LogLog` make the first objective
    /// axis, the second, or both logarithmic. The design panel keeps linear axes.
    pub line_type: HistoryRenderer,
    /// Set the design-panel axes to the bounds of the displayed design coordinates (default false):
    /// the first coordinate, and also the second when the archive has two or more design columns.
    /// These bounds must be finite; an infinite bound is an input error, because it has no position
    /// on an axis. False fits the axes to the Pareto designs, and the panel says so.
    pub use_design_space_as_axis_limits: bool,
    /// `Some(true)` gives the two-variable design panel one screen scale; it then has no
    /// magnification line. `None` (default) and `Some(false)` keep independent scales.
    pub equal_aspect: Option<bool>,
}

impl Default for ParetoArchivePlotOptions {
    /// Return generated names, the population shown, the `line` front renderer, design axes
    /// fitted to the designs, and independent design-panel scales.
    fn default() -> Self {
        Self {
            design_variable_names: Vec::new(),
            objective_value_names: Vec::new(),
            show_population: true,
            line_type: HistoryRenderer::Line,
            use_design_space_as_axis_limits: false,
            equal_aspect: None,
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

/// Return the population rows in the archive, the rows outside it, and the number of invalid rows:
/// a row with all values finite is in the archive when it equals an archive row exactly, and
/// outside it otherwise; a row with a nonfinite value is invalid.
fn member_rows(
    population: ArrayView2<'_, f64>,
    archive: ArrayView2<'_, f64>,
) -> (Vec<usize>, Vec<usize>, usize) {
    let (mut inside, mut outside) = (Vec::new(), Vec::new());
    let mut invalid_rows = 0;
    for (index, row) in population.rows().into_iter().enumerate() {
        if row.iter().any(|v| !v.is_finite()) {
            invalid_rows += 1;
        } else if archive.rows().into_iter().any(|member| member == row) {
            inside.push(index);
        } else {
            outside.push(index);
        }
    }
    (inside, outside, invalid_rows)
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
/// `[0.25, 4]`; `None` otherwise. The ratio is the wider span over the narrower one; the heading
/// replaces it with the drawn ratio, which includes the shape of the data area.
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
/// the bounds; `style` holds the names and choices; `figure` sets the size and the item limit of
/// each of the two panels, and its `title`, when not empty, titles the objective panel.
/// Output: two panels composed with [`svg_grid`] (two columns).
///
/// Objective panel (heading "objective space; archive: non-dominated set found, not a certified
/// Pareto front"): the archive rows sorted by the first objective (stable for ties), drawn as
/// markers colored by their first objective on the light-to-dark blue order ramp ("archive
/// design"). An archive of at most 40 rows is also joined by a line, in the order of the first
/// objective ("archive, in first-objective order", drawn with the renderer `line_type`); a denser archive
/// covers such a line with its markers, so it has none. With `show_population`, each final member
/// with finite values that equals an archive row exactly gets an open dark circle around its
/// archive marker ("final, archived (m)"), and each other final member with finite values
/// is an open dark square ("final, not archived (m)"); `m` counts the members of the
/// entry, so members with one objective vector count separately. Both marks lie on a white halo, drawn last. `Stem` draws one stem from zero per archive row
/// instead of the line, and the vertical range then includes zero. With `SemilogX`, `SemilogY`, or `LogLog`, an archive marker or a ring whose
/// displayed objective is not positive on a logarithmic axis has no position: it is omitted,
/// counted in `skipped`, and named in the count note, and the front line breaks there. A legend
/// entry appears only for a drawn mark.
///
/// Design panel: with one design variable, every objective of the archive over that variable (the
/// first objective in the value colors, the others as open markers of their own shape); with two
/// or more, the archive designs in the first two variables, in the value colors. A heading names
/// the panel, the projection of more than two variables, the fitted axes (without
/// `use_design_space_as_axis_limits`), and, when the two data spans differ by more than a factor
/// of four, how much the narrower axis is magnified on the screen: its pixels per data unit over
/// those of the wider axis ("x2 axis magnified 10 times against x1"). Each part of a heading takes
/// its own line.
/// A color key labeled `"{f1 name} of the archive design"` explains the value colors, when the
/// archive is not empty. `style.equal_aspect` sets the scales of the two-variable design panel.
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
/// objective marker of the one-variable design panel, and the squares of the members outside the
/// archive); the front line and the circles of the members in the archive, which mark drawn
/// archive markers, are not counted. `skipped` counts population rows with a nonfinite value and
/// the objective-panel markers that a logarithmic axis cannot place. A population hidden by
/// `show_population: false` adds to neither count. The one count note below the figure, written
/// only when an item is omitted, counts archive designs and final members outside the archive.
///
/// Limits: the design panel always has linear axes.
///
/// # Errors
///
/// `InvalidInput` for:
/// - `figure` that fails [`FigureOptions::validate`];
/// - archive design and objective row counts that differ; nonfinite archive values; no design
///   column; fewer than two objective columns (an empty `ParetoResult` archive has shape
///   `(0, 0)`);
/// - population columns other than the objective count, also for a hidden population;
/// - bounds of another length, with NaN, with `lower > upper`, or with an inward infinity;
/// - name counts other than the objective count or the design dimension;
/// - an infinite bound of a displayed design coordinate with `use_design_space_as_axis_limits`;
/// - more archive and shown population rows than `figure.max_points`;
/// - label texts with invalid XML characters or above 4096 bytes.
pub fn pareto_archive_svg(
    data: &ParetoArchiveData<'_>,
    style: &ParetoArchivePlotOptions,
    figure: &FigureOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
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
        .is_none_or(|rows| rows > figure.max_points)
    {
        return Err(invalid(
            "Pareto archive and population rows exceed figure.max_points",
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
    let (inside, ringed, invalid_rows) = population
        .map_or((Vec::new(), Vec::new(), 0), |population| {
            member_rows(population, objectives)
        });
    let middle_color = ColorMap::Order.color(0.5);

    // Objective panel. The renderer sets its scales; a mark that an axis cannot place is omitted.
    let scales = HistoryScales::of(style.line_type);
    let member_points = |rows: &[usize]| -> Vec<[f64; 2]> {
        population.map_or_else(Vec::new, |p| {
            rows.iter().map(|&r| [p[[r, 0]], p[[r, 1]]]).collect()
        })
    };
    let (inside_points, ring_points) = (member_points(&inside), member_points(&ringed));
    let placed = |p: &[f64; 2]| has_position(scales.x, p[0]) && has_position(scales.y, p[1]);
    let drawn_archive = front.iter().filter(|p| placed(p)).count();
    let drawn_inside = inside_points.iter().filter(|p| placed(p)).count();
    let drawn_rings = ring_points.iter().filter(|p| placed(p)).count();
    let mut legend = Vec::new();
    if drawn_archive > 0 {
        legend.push(LegendEntry {
            text: "archive design".into(),
            handle: Handle::Marker {
                color: middle_color,
                shape: Shape::Circle,
            },
        });
    }
    if drawn_inside > 0 {
        legend.push(LegendEntry {
            text: format!("final, archived ({})", inside.len()),
            handle: Handle::OpenMarker {
                color: outside_member_color(),
                shape: Shape::Circle,
                width: OUTSIDE_MEMBER_WIDTH,
                radius: None,
            },
        });
    }
    if drawn_rings > 0 {
        legend.push(LegendEntry {
            text: format!("final, not archived ({})", ringed.len()),
            handle: Handle::OpenMarker {
                color: outside_member_color(),
                shape: Shape::Square,
                width: OUTSIDE_MEMBER_WIDTH,
                radius: None,
            },
        });
    }
    // Dense archive markers cover a joining line, so only a sparse archive has one.
    let joined = !dense;
    let front_color = NEUTRAL_COLOR;
    if drawn_archive > 0 && joined {
        legend.push(LegendEntry {
            text: "archive, in first-objective order".into(),
            handle: Handle::Line {
                color: front_color,
                width: 1.2,
                dash: None,
                marker: None,
                open: false,
            },
        });
    }
    let objective_axes = AxesOptions {
        x_label: objective_names[0].clone(),
        y_label: objective_names[1].clone(),
        x_scale: scales.x,
        y_scale: scales.y,
        ..AxesOptions::default()
    };
    let decor = Decor {
        legend,
        items: "designs",
        // The composed figure writes one count note for all panels.
        count_note: crate::frame::CountNote::InFigure,
        // Three lines, as in DesignOptPy: the note fits a 320-pixel panel without a break.
        note: "objective space;\narchive: non-dominated set found,\nnot a certified Pareto front"
            .into(),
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
    let mut canvas = Canvas::new(figure, &objective_axes, x, y, &decor)?;
    let screen: Vec<Option<(f64, f64)>> =
        front.iter().map(|p| canvas.try_point(p[0], p[1])).collect();
    if !joined {
        // No joining line: the markers of a dense archive would cover it.
    } else if scales.line == HistoryLine::Stem {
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
    // Final members come last, on a white halo, so they stay visible on a dense archive: an open
    // circle around the archive marker of a member in the archive, so the marker color stays
    // visible, and an open square for a member outside it.
    for (points, shape) in [
        (&inside_points, Shape::Circle),
        (&ring_points, Shape::Square),
    ] {
        for point in points {
            let Some((px, py)) = canvas.try_point(point[0], point[1]) else {
                continue;
            };
            for (color, width) in [
                (BACKGROUND_COLOR, OUTSIDE_MEMBER_WIDTH + 2.4),
                (outside_member_color(), OUTSIDE_MEMBER_WIDTH),
            ] {
                open_marker_svg(
                    &mut canvas.svg,
                    shape,
                    px,
                    py,
                    OUTSIDE_MEMBER_RADIUS,
                    color,
                    width,
                    None,
                    1.0,
                );
            }
        }
    }
    let omitted = front.len() + ring_points.len() - drawn_archive - drawn_rings;
    let objective_panel = canvas.finish_scaled(drawn_archive + drawn_rings, invalid_rows, omitted);

    // Design panel.
    let sorted_designs: Vec<usize> = order.clone();
    let mut notes = Vec::new();
    let mut legend = Vec::new();
    let mut equal = false;
    // Magnified narrow and wide design columns, and the index of their note line.
    let mut magnified: Option<(usize, usize, usize)> = None;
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
            "objectives of the archive designs over {}",
            figure.text().markup(&design_names[0])
        ));
        for (c, name) in objective_names.iter().enumerate() {
            legend.push(LegendEntry {
                text: figure.text().markup(name),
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
                        radius: None,
                    }
                },
            });
        }
    } else {
        notes.push("design space of the archive designs".to_string());
        if n > 2 {
            notes.push(format!(
                "projection on {} and {} of {n} variables",
                figure.text().markup(&design_names[0]),
                figure.text().markup(&design_names[1])
            ));
        }
        equal = style.equal_aspect == Some(true);
        if !style.use_design_space_as_axis_limits {
            notes.push("axis ranges fitted to the designs (not the bounds)".to_string());
            if !equal && let Some((narrow, wide, ratio)) = magnification(designs) {
                // The ratio of the data spans holds the place of the drawn ratio, which follows
                // from the canvas below.
                notes.push(format!(
                    "{} axis magnified {} times against {}",
                    figure.text().markup(&design_names[narrow]),
                    number(ratio),
                    figure.text().markup(&design_names[wide])
                ));
                magnified = Some((narrow, wide, notes.len() - 1));
            }
        }
    }
    let design_figure = FigureOptions {
        title: String::new(),
        ..figure.clone()
    };
    let design_axes = AxesOptions {
        x_label: design_names[0].clone(),
        y_label: if n == 1 {
            "objective".into()
        } else {
            design_names[1].clone()
        },
        x_limits,
        y_limits,
        ..AxesOptions::default()
    };
    let colorbar = (!order.is_empty()).then(|| Colorbar {
        axis: value_axis,
        label: figure
            .text()
            .markup(&format!("{} of the archive design", objective_names[0])),
        map: ColorMap::Order,
        integer: false,
        data: None,
        bands: None,
    });
    let mut decor = Decor {
        legend,
        colorbar,
        equal_aspect: equal,
        items: if n == 1 { "markers" } else { "designs" },
        // The composed figure writes one count note for all panels.
        count_note: crate::frame::CountNote::InFigure,
        note: notes.join("\n"),
        ..Decor::default()
    };
    let x = Axis::from_values(x_values.iter().copied(), x_limits);
    let y = Axis::from_values(y_columns.iter().flat_map(|&c| column_values(c)), y_limits);
    let mut canvas = Canvas::new(&design_figure, &design_axes, x, y, &decor)?;
    if let Some((narrow, wide, line)) = magnified {
        // Pixels per data unit of the narrow axis over those of the wide axis: the number then
        // includes the shape of the drawn data area, not only the ratio of the data spans.
        let (left, bottom) = canvas.point(x.low, y.low);
        let (right, top) = canvas.point(x.high, y.high);
        let x_pixels = (right - left).abs() / (x.high - x.low);
        let y_pixels = (bottom - top).abs() / (y.high - y.low);
        let ratio = if narrow == 1 {
            y_pixels / x_pixels
        } else {
            x_pixels / y_pixels
        };
        notes[line] = format!(
            "{} axis magnified {} times against {}",
            figure.text().markup(&design_names[narrow]),
            number(ratio),
            figure.text().markup(&design_names[wide])
        );
        decor.note = notes.join("\n");
        canvas = Canvas::new(&design_figure, &design_axes, x, y, &decor)?;
    }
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
    // The design panel draws every archive design; the objective panel omits a mark that a
    // logarithmic axis cannot place. Members in the archive are archive designs.
    let mut counts = vec![ItemCount {
        items: "archive designs",
        shown: drawn_archive,
        nonfinite: 0,
        nonpositive: front.len() - drawn_archive,
        shared: true,
    }];
    if population.is_some() {
        counts.push(ItemCount {
            items: "final members outside the archive",
            shown: drawn_rings,
            nonfinite: invalid_rows,
            nonpositive: ring_points.len() - drawn_rings,
            shared: false,
        });
    }
    with_count_note(
        svg_grid(&[objective_panel, design_panel], 2)?,
        &counts,
        figure,
    )
}

/// Radius in pixels of the open circle or square of a final member.
const OUTSIDE_MEMBER_RADIUS: f64 = 4.6;
/// Outline color of the open circle or square of a final member: the population ring color,
/// darkened so the mark stays visible on a dense archive.
fn outside_member_color() -> [u8; 3] {
    darker_color(POPULATION_RING_COLOR, 0.5)
}
/// Outline width in pixels of the open circle or square of a final member.
const OUTSIDE_MEMBER_WIDTH: f64 = 1.5;

/// Note above the normalized panels of the scalarized view: the reference range of each column.
const NORMALIZED_OBJECTIVES_NOTE: &str = "each objective scaled to [0, 1]\nover its recorded range";

/// About how many ticks each axis of the scalarized-objective panels takes, so narrow panels keep
/// at least four ticks.
const SCALARIZED_TICKS: usize = 6;

/// Largest finite base-objective magnitude that [`scalarized_objectives_svg`] draws.
///
/// The difference panels show `final - value`, which reaches twice the largest magnitude and
/// overflows for magnitudes above half the largest `f64`. The limit `1e307` keeps every
/// difference finite with a margin.
const SCALARIZED_MAGNITUDE_LIMIT: f64 = 1e307;

/// Largest objective count of [`scalarized_objectives_svg`]: `k^2 + k + 2` panels must fit the 64
/// panels of [`svg_grid`].
const MAX_SCALARIZED_OBJECTIVES: usize = 7;

/// Raw objective rows and recorded scalars of a scalarized run, borrowed from the caller: the
/// inputs of [`scalarized_objectives_svg`].
///
/// A caller of `designopt_point` evaluates the raw rows once on the recorded designs, for example
/// `objective.evaluate_rows(trajectory.points.view())` of a `MultiObjective`
/// (`designopt_point::population::MultiObjective`), and passes the recorded scalars converted with
/// `trajectory.objective_values.iter().map(|v| v.unwrap_or(f64::NAN))`. These evaluations are
/// outside the solver counts.
#[derive(Clone, Debug)]
pub struct ScalarizedObjectiveData<'a> {
    /// Iteration number of each row: finite and strictly increasing; row 0 is usually the initial
    /// design at 0. Retained numbers keep their gaps.
    pub iterations: &'a [f64],
    /// Raw objective values, one row per iteration and `k >= 2` columns. Entries are finite with a
    /// magnitude of at most `1e307`, or `+inf`, an unavailable value that shows as a gap. NaN and
    /// `-inf` are rejected.
    pub base_objectives: ArrayView2<'a, f64>,
    /// Recorded scalar of each row (the optimized scalarized objective or merit), which colors the
    /// projection markers. A nonfinite value is not drawn in the projections and counts as skipped.
    pub scalar_objectives: &'a [f64],
}

/// Drawing choices of [`scalarized_objectives_svg`].
#[derive(Clone, Debug)]
pub struct ScalarizedObjectivePlotOptions {
    /// Name of each objective column; empty gives `f1`, `f2`, and so on.
    pub objective_value_names: Vec<String>,
    /// Name of the recorded scalar in the color key `"recorded {scalar_name}"`. Default
    /// `"scalar objective"`; write `"merit"` for a merit with constraint terms.
    pub scalar_name: String,
    /// Renderer of the history panels (default `Line`), with the rules of
    /// [`PointResultPlotOptions::line_type`] for history panels. The projection panels keep linear
    /// axes.
    pub line_type: HistoryRenderer,
    /// Set every axis that shows objective `i` (the vertical axis of its history, and the axes of
    /// its projections) to the finite range of column `i`, widened when constant, or `(0, 1)`
    /// without a finite value (default false: automatic ranges).
    pub fit_objective_axis_limits: bool,
    /// `Some(true)` gives every projection panel one screen scale. `None` (default) and
    /// `Some(false)` keep independent scales. The history panels always keep independent scales.
    pub equal_aspect: Option<bool>,
}

impl Default for ScalarizedObjectivePlotOptions {
    /// Return generated names, the key "recorded scalar objective", the `line` renderer,
    /// automatic objective ranges, and independent projection scales.
    fn default() -> Self {
        Self {
            objective_value_names: Vec::new(),
            scalar_name: "scalar objective".into(),
            line_type: HistoryRenderer::Line,
            fit_objective_axis_limits: false,
            equal_aspect: None,
        }
    }
}

/// Return the binary exponent `e` of a finite value, with `|value| = m 2^e` and `m` in
/// `[0.5, 1)` (the C and NumPy `frexp`), read from the bits; zero gives 0.
fn binary_exponent(value: f64) -> i32 {
    let bits = value.abs().to_bits();
    let biased = (bits >> 52) as i32;
    if biased != 0 {
        return biased - 1022;
    }
    let mantissa = bits & ((1_u64 << 52) - 1);
    if mantissa == 0 {
        return 0;
    }
    // A subnormal value is mantissa * 2^-1074; its highest set bit p gives e = p - 1073.
    (63 - mantissa.leading_zeros() as i32) - 1073
}

/// Return the normal double `2^power` for `power` in `[-1022, 1023]`, built from its bits.
fn normal_power_of_two(power: i32) -> f64 {
    f64::from_bits(((power + 1023) as u64) << 52)
}

/// Return `value * 2^power` for `power` in `[-1024, 1074]` (the C and NumPy `ldexp`).
///
/// A power of two changes only the exponent of a double, so the product is exact while it stays
/// in the normal range. When `2^power` is not a normal double, two multiplications by normal
/// powers of two give the product: up-scaling is exact, and down-scaling rounds at most once more
/// for a result below the normal range, an error under `2^-1074`.
fn scale_by_power_of_two(value: f64, power: i32) -> f64 {
    if power > 1023 {
        value * normal_power_of_two(power - 1023) * normal_power_of_two(1023)
    } else if power < -1022 {
        value * normal_power_of_two(power + 1022) * normal_power_of_two(-1022)
    } else {
        value * normal_power_of_two(power)
    }
}

/// The display columns of a scalarized-objective view: masked values, final-minus-current
/// differences, normalized values, and their final-minus-current differences.
struct ScalarizedColumns {
    /// The raw rows with every `+inf` replaced by NaN.
    masked: Array2<f64>,
    /// `masked[last] - masked` per column; a column whose final value is NaN is all NaN.
    differences: Array2<f64>,
    /// Each column mapped affinely onto `[0, 1]` by its finite range; NaN stays NaN; a constant
    /// column maps to zero; a column without a finite value is all NaN.
    normalized: Array2<f64>,
    /// `normalized[last] - normalized` per column, in `[-1, 1]` or NaN.
    normalized_differences: Array2<f64>,
}

/// Mask unavailable objective values, then derive the differences and the normalized columns.
///
/// Input: raw rows, one per recorded design, with finite or `+inf` entries. Output: the columns of
/// [`ScalarizedColumns`]. The display copy is masked first, so an unavailable final value gives
/// unavailable differences, not infinite ones.
///
/// Normalization is `(y - low) / max(high - low, tiny)` per column over its finite values, where
/// `tiny` is the smallest positive normal double (about `2.2251e-308`). Each column is first scaled
/// by `2^-e`, where `e` is the binary exponent of its largest finite magnitude, so the scaled
/// values lie in `(-1, 1)` and no difference overflows. This technique is called scaled
/// normalization. A power-of-two factor changes only the exponent, so the scaling is exact and the
/// quotient keeps its value. Without it, `high - low` overflows for a finite range above about
/// `1.8e308`, and a range below `tiny` would be divided by the floor and not reach 1. After the
/// scaling, a nonzero range is at least `2^-53`, so the floor acts only on a constant column. The
/// differences use the unscaled values, `final - value`, which stay finite for magnitudes up to
/// half the largest double.
fn scalarized_columns(rows: ArrayView2<'_, f64>) -> ScalarizedColumns {
    let masked = rows.mapv(|v| if v == f64::INFINITY { f64::NAN } else { v });
    let mut normalized = Array2::from_elem(masked.dim(), f64::NAN);
    for (c, column) in masked.columns().into_iter().enumerate() {
        let largest = column
            .iter()
            .filter(|v| v.is_finite())
            .fold(None, |largest: Option<f64>, v| {
                Some(largest.map_or(v.abs(), |m| m.max(v.abs())))
            });
        let Some(largest) = largest else {
            continue;
        };
        // Exact power-of-two scaling into (-1, 1), so no difference below overflows.
        let power = -binary_exponent(largest);
        let scaled: Vec<f64> = column
            .iter()
            .map(|&v| scale_by_power_of_two(v, power))
            .collect();
        let (low, high) = crate::frame::data_range(scaled.iter().copied())
            .expect("a column with a finite value has a finite scaled value");
        let range = (high - low).max(f64::MIN_POSITIVE);
        for (row, value) in scaled.iter().enumerate() {
            normalized[[row, c]] = (value - low) / range;
        }
    }
    ScalarizedColumns {
        differences: final_minus_current(masked.view()),
        normalized_differences: final_minus_current(normalized.view()),
        masked,
        normalized,
    }
}

/// Draw the raw objective columns of a scalarized run along its recorded path.
///
/// A scalarized run optimizes one scalar built from several objective columns, for example a
/// weighted sum, so a decrease of the scalar can hide an increase of one column. The figure shows
/// each raw column over the recorded designs (the initial design, then each retained record), so
/// it shows which objective the scalar traded. These views describe the recorded path. They do not
/// establish a Pareto front (see [`pareto_archive_svg`]) or a known optimum.
///
/// Inputs: `data` holds the iterations, the raw objective rows, and the recorded scalars; `style`
/// holds the names and the drawing choices; `figure` sets the width, the natural height, and the
/// item limit (`max_points`) of each panel, and its `title`, when not empty, titles the first
/// panel. Output: one figure grid of `max(k, 2)` columns for `k` objectives, in row groups; the
/// empty cells of a group stay empty. The panel height changes so that the whole grid takes the
/// figure shape nearest to its natural size ([`crate::style::nearest_shape_height`]), at least
/// 200 pixels per panel. The panels of one row align their data areas. Every panel has one data
/// width: the grid column of the shared key is wider by the key band, and the figure keeps its
/// width of `max(k, 2)` panels.
///
/// | Row group | Content |
/// | --- | --- |
/// | first row, `k` panels | raw objective `i` against the iteration, in the item color, marker, and dash of column `i`; vertical label its name |
/// | next rows, one panel per pair `i < j` | the recorded designs at `(f_i, f_j)` colored by their recorded scalar on the order ramp (dark navy edge), over a thin grey line in recorded order ("recorded order"), with the start (open circle) and final (open diamond) markers under the colored marker of their design; the note "final + n earlier records here" when n drawn earlier designs lie within one marker diameter of the final design on the page; the first pair panel has the legend; the first free cell of these rows shows the recorded scalar against the iteration in the same colors (a logarithmic axis with a logarithmic key) and carries the shared color key `"recorded {scalar_name}"`; without a free cell, the last pair panel carries the key |
/// | next row, `k` panels | `f_i(final) - f_i` with a dotted zero line, label `"final minus current {name}"`; without a final value, no curve and the centered text "final value unavailable" |
/// | last row, 2 panels | the normalized values of all objectives (range `[-0.05, 1.05]`, the note "each objective scaled to [0, 1] / over its recorded range" above the legend, label "normalized objective"), and `normalized[last] - normalized` with a dotted zero line for the columns with a final value (label "final minus current, normalized" on two lines); a line that covers an earlier line of its panel is dashed with open markers |
///
/// Masking: a display copy replaces each `+inf` (an unavailable value) with NaN, so every panel
/// shows it as a gap and the projections leave it out. A design is drawn in a projection only
/// when its recorded scalar is finite and both of its objective values are available; the start
/// and final markers follow the same rule, and an undrawn end has no marker and no legend entry.
/// Without any finite scalar, the projections draw no markers and no key. Normalization maps each
/// column affinely onto `[0, 1]` with its finite range (scaled normalization, exact for every
/// finite column); a constant column maps to zero.
///
/// Renderers: `line_type` acts on the history panels (the diagonal, the differences, and the two
/// normalized panels) with the rules of [`point_optimization_results_svg`]: stems, logarithmic
/// axes, values without a position omitted and counted, and fixed ranges with a limit at or below
/// zero (`[-0.05, 1.05]`, fitted ranges, the iteration range of a panel without a final value) replaced
/// by the automatic logarithmic range of the drawn positive values. The projections keep linear
/// axes.
///
/// Numerical domain: finite iterations; base objectives finite with a magnitude of at most `1e307`
/// or `+inf`; the differences then stay finite. Recorded scalars may be nonfinite. The shared key
/// is the finite range of the recorded scalars; a constant scalar widens it by 0.5 on each side,
/// or by 10 % of its magnitude where 0.5 rounds away (from about `4.5e15`), so the key always has
/// a span. Positive scalars that span more than two decades take a key of their base-10
/// logarithm ("log10 of the recorded ..."). A start far outside the range of the later records
/// (the full range more than four times the later range) takes the color of the nearer key end,
/// and the key covers the later records ("...; start (v) beyond the scale", with a pointed key
/// end on the side of the start), so their colors differ.
///
/// Result signals: the counts sum the panel counts. History panels count drawn values and skip
/// unavailable ones; a projection counts its colored markers and skips the other designs. The one
/// count note below the figure counts each record once: as omitted when at least one panel omits
/// it. A difference panel without a final value shows a message instead and adds no omission.
///
/// Limits: at most 7 objectives (the 64-panel limit of [`svg_grid`]).
///
/// # Errors
///
/// `InvalidInput` for:
/// - `figure` that fails [`FigureOptions::validate`];
/// - row counts of `iterations`, `base_objectives`, and `scalar_objectives` that disagree; no row;
///   nonfinite or nonincreasing iterations;
/// - fewer than two or more than 7 objective columns;
/// - a NaN or `-inf` base objective, or a finite base objective above `1e307` in magnitude;
/// - more base objective values than `figure.max_points`;
/// - a name count other than the objective count;
/// - label texts with invalid XML characters or above 4096 bytes.
pub fn scalarized_objectives_svg(
    data: &ScalarizedObjectiveData<'_>,
    style: &ScalarizedObjectivePlotOptions,
    figure: &FigureOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    let k = data.base_objectives.ncols();
    let grid_columns = k.max(2);
    // Rows: the raw histories, the pair projections, the differences, and the normalized panels.
    let pair_rows = (k.saturating_mul(k.saturating_sub(1)) / 2).div_ceil(grid_columns);
    let figure = &FigureOptions {
        height: snapped_panel_height(figure, pair_rows.saturating_add(3), grid_columns),
        ..figure.clone()
    };
    let (iterations, base, scalars) = (
        data.iterations,
        data.base_objectives,
        data.scalar_objectives,
    );
    let rows = iterations.len();
    if base.nrows() != rows || scalars.len() != rows {
        return Err(invalid(
            "scalarized objective data needs one base objective row and one recorded scalar per iteration",
        ));
    }
    if rows == 0 {
        return Err(invalid("scalarized objective data needs at least one row"));
    }
    if iterations.iter().any(|v| !v.is_finite()) || iterations.windows(2).any(|w| w[1] <= w[0]) {
        return Err(invalid("iterations must be finite and strictly increasing"));
    }
    if k < 2 {
        return Err(invalid(
            "scalarized objective views require at least two objective columns",
        ));
    }
    if k > MAX_SCALARIZED_OBJECTIVES {
        return Err(invalid(
            "scalarized objective views support at most 7 objectives",
        ));
    }
    if base.iter().any(|v| v.is_nan() || *v == f64::NEG_INFINITY) {
        return Err(invalid(
            "base objectives must not contain NaN or negative infinity",
        ));
    }
    if base
        .iter()
        .any(|v| v.is_finite() && v.abs() > SCALARIZED_MAGNITUDE_LIMIT)
    {
        return Err(invalid(
            "finite base objectives must not exceed 1e307 in magnitude",
        ));
    }
    if rows
        .checked_mul(k)
        .is_none_or(|values| values > figure.max_points)
    {
        return Err(invalid("base objective values exceed figure.max_points"));
    }
    let names = variable_names(&style.objective_value_names, k, "f")
        .ok_or_else(|| invalid("objective_value_names must match the objective count"))?;
    for name in names.iter().chain([&style.scalar_name]) {
        label_check(name)?;
    }

    let columns = scalarized_columns(base);
    let scales = HistoryScales::of(style.line_type);
    let dense = rows > DENSE_POINTS;
    let fitted: Vec<(f64, f64)> = columns
        .masked
        .columns()
        .into_iter()
        .map(|column| {
            crate::frame::data_range(column.iter().copied())
                .map_or((0.0, 1.0), |(low, high)| finite_limits(low, high))
        })
        .collect();
    // One color key for every projection, so a color means the same scalar in each panel.
    let key = ScalarKey::of(scalars);
    let finite_scalars: Vec<bool> = scalars.iter().map(|v| v.is_finite()).collect();
    let curve = |column: usize, values: Vec<f64>| Curve {
        label: names[column].clone(),
        values,
        color: item_color(column),
        shape: Shape::of_series(column),
        dash: series_dash(column, dense),
        open: false,
    };
    // Each pair once: the swapped panel would show the same designs mirrored.
    let pairs: Vec<[usize; 2]> = (0..k)
        .flat_map(|i| (i + 1..k).map(move |j| [i, j]))
        .collect();
    let key_label = format!("recorded {}", style.scalar_name);
    // The first free cell of the pair rows shows the recorded scalar against the iteration, in
    // the colors of the projections, and carries the shared key: the key then reads with a panel
    // that uses it, the row has no empty cell, and the projections keep the whole cell width.
    let scalar_history = key.is_some() && pairs.len() < pair_rows * grid_columns;
    // The key of the scalar history stands in a band right of its panel. Only that grid column is
    // wider, by the band, and every cell keeps one data width, so the columns compare at one
    // iteration scale. The figure keeps its width: the band comes out of all the cells.
    let key_column = pairs.len() % grid_columns;
    let key_band = match key.filter(|_| scalar_history) {
        Some(key) => scalar_key_band(key, &key_label, figure)?,
        None => 0,
    };
    let cell_width = figure
        .width
        .saturating_sub(key_band.div_ceil(grid_columns as u32));
    let mut column_widths = vec![cell_width; grid_columns];
    column_widths[key_column] =
        (figure.width * grid_columns as u32).saturating_sub(cell_width * (grid_columns as u32 - 1));
    let cell_figure = FigureOptions {
        width: cell_width,
        ..figure.clone()
    };
    let history_figure = |index: usize| FigureOptions {
        title: if index == 0 {
            figure.title.clone()
        } else {
            String::new()
        },
        ..cell_figure.clone()
    };
    // An empty cell ends a row group, so every group starts a new grid row.
    let blank = SvgPlot {
        svg: format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{0}\" height=\"{1}\" viewBox=\"0 0 {0} {1}\"></svg>",
            cell_width, figure.height
        ),
        plotted: 0,
        skipped: 0,
        hidden_back_faces: 0,
    };
    let end_row = |plots: &mut Vec<SvgPlot>| {
        while !plots.len().is_multiple_of(grid_columns) {
            plots.push(blank.clone());
        }
    };
    // The panels are built first, so each grid column gets one left margin: the widest
    // vertical tick-label band of its panels. The axis lines of one column then align.
    let raw: Vec<HistoryPanel<'_>> = (0..k)
        .map(|i| HistoryPanel {
            y_limits: style.fit_objective_axis_limits.then(|| fitted[i]),
            tick_count: Some(SCALARIZED_TICKS),
            ..HistoryPanel::new(
                iterations,
                vec![curve(i, columns.masked.column(i).to_vec())],
                names[i].clone(),
                scales,
            )
        })
        .collect();
    let mut projections = Vec::with_capacity(pairs.len() + 1);
    for (index, &[i, j]) in pairs.iter().enumerate() {
        let points: Vec<[f64; 2]> = columns
            .masked
            .rows()
            .into_iter()
            .map(|row| [row[i], row[j]])
            .collect();
        // A design is drawn only with a finite scalar and two available values.
        let shown: Vec<bool> = points
            .iter()
            .zip(&finite_scalars)
            .map(|(p, &finite)| finite && p[0].is_finite() && p[1].is_finite())
            .collect();
        projections.push(ProjectionPanel {
            ends: [shown[0], shown[rows - 1]],
            points,
            scalars,
            shown,
            key,
            // Without the scalar history, the last pair panel carries the key of all of them.
            show_key: !scalar_history && index + 1 == pairs.len(),
            reserve_key: !scalar_history,
            scalar_history: false,
            key_label: key_label.clone(),
            line: (PHASE_COLOR, 0.8, "recorded order"),
            // The first projection explains its symbols; the others take its band above the
            // data, so the data areas of the row align.
            legend: index == 0,
            stack_note: true,
            labels: [names[i].clone(), names[j].clone()],
            axes: DesignAxes {
                x: style.fit_objective_axis_limits.then(|| fitted[i]),
                y: style.fit_objective_axis_limits.then(|| fitted[j]),
                equal: style.equal_aspect == Some(true),
                outline: None,
            },
            top_band: None,
            tick_count: Some(SCALARIZED_TICKS),
            left_margin: None,
        });
    }
    let log = key.is_some_and(|key| key.scale == ScalarKeyScale::Log);
    if scalar_history {
        projections.push(ProjectionPanel {
            // A logarithmic key has positive finite scalars; the axis then takes their logarithms.
            points: iterations
                .iter()
                .zip(scalars)
                .map(|(&iteration, &scalar)| [iteration, if log { scalar.log10() } else { scalar }])
                .collect(),
            scalars,
            shown: finite_scalars.clone(),
            key,
            show_key: true,
            reserve_key: false,
            scalar_history: true,
            key_label: key_label.clone(),
            line: (PHASE_COLOR, 0.8, "recorded order"),
            ends: [false, false],
            legend: false,
            stack_note: false,
            labels: ["iteration".into(), key_label.clone()],
            axes: DesignAxes {
                x: None,
                y: None,
                equal: false,
                outline: None,
            },
            top_band: None,
            tick_count: Some(SCALARIZED_TICKS),
            left_margin: None,
        });
    }
    let differences: Vec<HistoryPanel<'_>> = names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let available = columns.masked[[rows - 1, i]].is_finite();
            // Without a final value, final minus current is unavailable, not zero.
            HistoryPanel {
                references: if available {
                    vec![(0.0, String::new())]
                } else {
                    Vec::new()
                },
                x_limits: (!available).then(|| finite_limits(iterations[0], iterations[rows - 1])),
                message: (!available).then_some("final value unavailable"),
                tick_count: Some(SCALARIZED_TICKS),
                ..HistoryPanel::new(
                    iterations,
                    vec![curve(i, columns.differences.column(i).to_vec())],
                    format!("final minus current {name}"),
                    scales,
                )
            }
        })
        .collect();
    let mut normalized_curves: Vec<Curve> = (0..k)
        .map(|c| curve(c, columns.normalized.column(c).to_vec()))
        .collect();
    reveal_coincident(&mut normalized_curves, scales.y);
    let mut normalized = HistoryPanel {
        legend: true,
        // The note names the reference range of both normalized panels.
        note: NORMALIZED_OBJECTIVES_NOTE.into(),
        y_limits: Some((-0.05, 1.05)),
        tick_count: Some(SCALARIZED_TICKS),
        ..HistoryPanel::new(
            iterations,
            normalized_curves,
            "normalized objective".into(),
            scales,
        )
    };
    let mut difference_curves: Vec<Curve> = (0..k)
        .filter(|&c| columns.masked[[rows - 1, c]].is_finite())
        .map(|c| curve(c, columns.normalized_differences.column(c).to_vec()))
        .collect();
    reveal_coincident(&mut difference_curves, scales.y);
    let mut normalized_differences = HistoryPanel {
        references: vec![(0.0, String::new())],
        tick_count: Some(SCALARIZED_TICKS),
        ..HistoryPanel::new(
            iterations,
            difference_curves,
            "final minus current,\nnormalized".into(),
            scales,
        )
    };
    // One left margin for every panel, the widest that a panel needs, so every data area has one
    // width; a two-line axis label widens it. A projection with one screen scale sets its own
    // widths.
    let text = figure.text();
    let history_margin = |panel: &HistoryPanel<'_>| {
        let axes = panel.axes();
        crate::frame::vertical_axis_margin(
            axes.y,
            axes.y_limits.is_some(),
            panel.scales.y,
            panel.y_label.lines().count(),
            text,
        )
    };
    let mut widest = 0.0f64;
    let mut widen = |margin: f64| widest = widest.max(margin);
    for panel in raw.iter().chain(&differences) {
        widen(history_margin(panel));
    }
    let equal = style.equal_aspect == Some(true);
    for panel in &projections {
        if !equal || panel.scalar_history {
            let scale = if panel.scalar_history && log {
                AxisScale::Log
            } else {
                AxisScale::Linear
            };
            widen(crate::frame::vertical_axis_margin(
                projection_ranges(panel).1,
                true,
                scale,
                1,
                text,
            ));
        }
    }
    widen(history_margin(&normalized));
    widen(history_margin(&normalized_differences));
    let mut plots = Vec::with_capacity(4 * grid_columns + pair_rows * grid_columns);
    // One omission reason per record, over all panels.
    let mut records = vec![None; rows];
    for mut panel in raw {
        panel.left_margin = Some(widest);
        plots.push(draw_history_panel(
            &panel,
            &history_figure(plots.len()),
            "iteration",
            &mut records,
        )?);
    }
    end_row(&mut plots);
    // The first panel is the history of f1, so a projection has no title.
    let projection_figure = FigureOptions {
        title: String::new(),
        ..cell_figure.clone()
    };
    let key_figure = FigureOptions {
        width: column_widths[key_column],
        ..projection_figure.clone()
    };
    let mut pair_top = None;
    for mut panel in projections {
        if !equal || panel.scalar_history {
            panel.left_margin = Some(widest);
        }
        panel.top_band = pair_top;
        // A record without a finite scalar is already counted by the projections, so the scalar
        // history adds no omission of its own.
        let panel_figure = if panel.scalar_history {
            &key_figure
        } else {
            &projection_figure
        };
        let (plot, top) = draw_projection_panel(&panel, panel_figure, &mut records)?;
        pair_top = pair_top.or(Some(top));
        plots.push(plot);
    }
    end_row(&mut plots);
    for mut panel in differences {
        panel.left_margin = Some(widest);
        plots.push(draw_history_panel(
            &panel,
            &history_figure(plots.len()),
            "iteration",
            &mut records,
        )?);
    }
    end_row(&mut plots);
    normalized.left_margin = Some(widest);
    let (plot, legend_top) = draw_history_panel_with_top(
        &normalized,
        &history_figure(plots.len()),
        "iteration",
        &mut records,
    )?;
    plots.push(plot);
    // The legend of the normalized panel names the curves of both panels; the neighbor takes
    // its band above the data, so the two data areas align.
    normalized_differences.top_band = Some(legend_top);
    normalized_differences.left_margin = Some(widest);
    plots.push(draw_history_panel(
        &normalized_differences,
        &history_figure(plots.len()),
        "iteration",
        &mut records,
    )?);
    end_row(&mut plots);
    with_count_note(
        crate::panels::svg_grid_with_widths(&plots, &column_widths)?,
        &[ItemCount::of("records", &records, true)],
        figure,
    )
}

/// Return the width in whole pixels that the color key `key` of the scalarized view adds to the
/// right margin of its panel: the key margin of [`Canvas::new`] less the margin of a panel without
/// a key.
fn scalar_key_band(key: ScalarKey, key_label: &str, figure: &FigureOptions) -> Result<u32> {
    let decor = Decor {
        colorbar_room: vec![Colorbar {
            axis: key.axis,
            label: figure.text().markup(&key.label(key_label)),
            map: ColorMap::Order,
            integer: false,
            data: None,
            bands: None,
        }],
        count_note: crate::frame::CountNote::InFigure,
        ..Decor::default()
    };
    let probe = FigureOptions {
        title: String::new(),
        ..figure.clone()
    };
    let unit = Axis {
        low: 0.0,
        high: 1.0,
    };
    let canvas = Canvas::new(&probe, &AxesOptions::default(), unit, unit, &decor)?;
    let right = probe.width as f64 - canvas.left - canvas.width;
    Ok((right - crate::frame::RIGHT_MARGIN).max(0.0).ceil() as u32)
}

/// Return a composed figure with its one count note of the distinct source items `counts` below
/// it, written only when an item is omitted ([`crate::frame::figure_count_note`] and
/// [`crate::panels::with_footer_note`]). The panels write no note of their own.
fn with_count_note(grid: SvgPlot, counts: &[ItemCount], figure: &FigureOptions) -> Result<SvgPlot> {
    let note = crate::escape(&crate::frame::figure_count_note(counts));
    crate::panels::with_footer_note(grid, &note, figure.text().legend)
}

/// Return the panel height that gives a grid of `rows` by `columns` panels the figure shape nearest
/// to its natural size ([`crate::style::nearest_shape_height`]).
///
/// The natural size is `columns` panels of `figure.width` by `rows` panels of `figure.height`. The
/// width stays, so the text keeps its size relative to the figure. The height is at least 200
/// pixels, the minimum of [`FigureOptions::validate`], so a panel keeps room for its axes.
fn snapped_panel_height(figure: &FigureOptions, rows: usize, columns: usize) -> u32 {
    let width = figure.width.saturating_mul(columns as u32);
    let natural = f64::from(figure.height) * rows as f64;
    let target = f64::from(crate::style::nearest_shape_height(width, natural));
    (target / rows as f64).round().max(200.0) as u32
}

/// Recorded designs of one point-optimization run, borrowed from the caller: the input of
/// [`design_variable_summaries_svg`].
///
/// The four fields follow the rules of the same fields of [`PointHistoryData`]. The record holds no
/// recorded scalars or feasibility verdicts, because the per-variable figures draw neither. A
/// caller with a `PointHistoryData` passes its `iterations`, `designs`, and bounds.
#[derive(Clone, Debug)]
pub struct DesignHistoryData<'a> {
    /// Iteration number of each row: finite and strictly increasing; row 0 is usually 0.
    /// Retained numbers keep their gaps, for example `[0, 1, 2, 4]`.
    pub iterations: &'a [f64],
    /// Finite designs, one row per iteration and `n >= 1` columns.
    pub designs: ArrayView2<'a, f64>,
    /// Lower bound of each design column; `-inf` allowed, NaN and `+inf` rejected.
    pub lower_bounds: &'a [f64],
    /// Upper bound of each design column; `+inf` allowed, NaN and `-inf` rejected; `lower <= upper`.
    pub upper_bounds: &'a [f64],
}

/// Draw every ordered pair of selected design variables and a timeline on the diagonal.
///
/// Each row shares a vertical variable and scale. The full history fixes the axes
/// during playback. Arrows mark up to four large early moves.
///
/// Input: a finite design history, distinct zero-based variable indices in display order
/// (one to eight, or None for all), and a zero-based retained row (None for the last).
/// The figure size applies to one cell. The output counts each visible design once per cell.
///
/// # Errors
///
/// Invalid history, selection, frame, figure options or panel layout.
pub fn design_matrix_svg(
    history: &DesignHistoryData<'_>,
    selected: Option<&[usize]>,
    frame: Option<usize>,
    figure: &FigureOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    let points = history.designs;
    let times = history.iterations;
    check_design_rows(times, points, history.lower_bounds, history.upper_bounds)?;
    if times.len() != points.nrows() {
        return Err(invalid("one iteration number per design required"));
    }
    let n = selected.map_or(points.ncols(), <[usize]>::len);
    if !(1..=8).contains(&n) || times.len() > figure.max_points / n {
        return Err(invalid(
            "select one to eight variables within figure.max_points",
        ));
    }
    let all: Vec<_> = (0..n).collect();
    let indices = selected.unwrap_or(&all);
    for (i, &j) in indices.iter().enumerate() {
        if j >= points.ncols() || indices[..i].contains(&j) {
            return Err(invalid("matrix columns must be distinct design indices"));
        }
    }
    let last = crate::progress::shown_frame(frame, times.len())?;
    let axes: Vec<_> = indices
        .iter()
        .map(|&i| Axis::from_values(points.column(i).iter().copied(), None).padded(0.10))
        .collect();
    let time = Axis::from_values(times.iter().copied(), None).padded(0.10);
    // Select the same moves in every projection, independent of the physical units.
    let moves: Vec<_> = (1..times.len())
        .filter(|&k| {
            let length = indices.iter().zip(&axes).fold(0.0_f64, |norm, (&j, axis)| {
                norm.hypot(axis.fraction(points[[k, j]]) - axis.fraction(points[[k - 1, j]]))
            });
            length > 0.10
        })
        .take(4)
        .collect();
    let mut panels = Vec::new();
    let mut has_arrow = false;
    let cell = FigureOptions {
        title: String::new(),
        ..figure.clone()
    };
    for (row, &i) in indices.iter().enumerate() {
        for (column, &j) in indices.iter().enumerate() {
            let diagonal = i == j;
            let labels = AxesOptions {
                x_label: if diagonal {
                    "iteration".into()
                } else {
                    crate::default_name("x", j + 1)
                },
                y_label: crate::default_name("x", i + 1),
                ..Default::default()
            };
            let decor = Decor {
                integer_x: diagonal && times.iter().all(|t| t.fract() == 0.0),
                tick_count: Some(5),
                left_margin: Some(80.),
                pad: false,
                count_note: crate::frame::CountNote::InFigure,
                ..Default::default()
            };
            let horizontal = if diagonal { time } else { axes[column] };
            let mut canvas = Canvas::new(&cell, &labels, horizontal, axes[row], &decor)?;
            if diagonal {
                write!(canvas.svg,r##"<rect x="{}" y="{}" width="{}" height="{}" fill="#438ACA" opacity=".09"/>"##,canvas.left,canvas.top,canvas.width,canvas.height).unwrap();
            }
            let trace: Vec<_> = (0..=last)
                .map(|k| {
                    canvas.point(
                        if diagonal { times[k] } else { points[[k, j]] },
                        points[[k, i]],
                    )
                })
                .collect();
            let blue = "#2069A6";
            write!(
                canvas.svg,
                r#"<polyline fill="none" stroke="{blue}" stroke-width="2" points=""#
            )
            .unwrap();
            for &(x, y) in &trace {
                write!(canvas.svg, "{x:.2},{y:.2} ").unwrap();
            }
            canvas.svg.push_str("\"/>");
            for &(x, y) in &trace {
                write!(
                    canvas.svg,
                    r#"<circle cx="{x:.2}" cy="{y:.2}" r="2.9" fill="{blue}"/>"#
                )
                .unwrap();
            }
            if !diagonal {
                for &k in moves.iter().take_while(|&&k| k <= last) {
                    let (x, y) = trace[k - 1];
                    let (dx, dy) = (trace[k].0 - x, trace[k].1 - y);
                    if dx.hypot(dy) > 28. {
                        has_arrow = true;
                        let at = |t: f64| (x + t * dx, y + t * dy);
                        crate::frame::arrow_svg(
                            &mut canvas.svg,
                            at(0.26),
                            at(0.59),
                            [9, 29, 48],
                            2.6,
                        );
                    }
                }
            }
            let (x, y) = trace[0];
            write!(canvas.svg,r#"<circle cx="{x:.2}" cy="{y:.2}" r="8" stroke="{blue}" stroke-width="2" fill="white"/>"#).unwrap();
            let (x, y) = trace[last];
            write!(canvas.svg,r##"<path d="M{x:.2},{y:.2}m0,-5 5,5 -5,5 -5,-5Z" fill="#903700" stroke="white" stroke-width=".75"/>"##).unwrap();
            panels.push(canvas.finish(trace.len(), 0));
        }
    }
    let title = if figure.title.is_empty() {
        "Design path"
    } else {
        &figure.title
    };
    let label = format!("{title} through iteration {}", times[last]);
    let grid = crate::svg_grid_with_title(&panels, n, &label, figure.title_font_size)?;
    let mut keys = vec![
        LegendEntry {text:"start".into(),handle:Handle::OpenMarker{color:[32,105,166],shape:Shape::Circle,width:2.,radius:Some(8.)}},
        LegendEntry {text:"recorded path".into(),handle:Handle::Line{color:[32,105,166],width:2.,dash:None,marker:Some(Shape::Circle),open:false}},
        LegendEntry {text:"path endpoint".into(),handle:Handle::Mark {markup:r##"<path d="M0,-5 5,0 0,5 -5,0Z" fill="#903700" stroke="white" stroke-width=".75"/>"##.into(),half_height:5.4}},
    ];
    let size = figure.legend_font_size;
    let [width, _] = grid.size()?;
    // Reserve room for the direction key even on frames before the first move.
    if n > 1 {
        keys.push(LegendEntry {
            text: "large step direction".into(),
            handle: Handle::Arrow { color: [9, 29, 48] },
        });
    }
    let layout =
        |items: &[LegendEntry]| crate::frame::legend_rows(items, f64::from(width) - 20., size);
    let extra = crate::frame::legend_height(&keys, &layout(&keys).rows, size) + 30.;
    let rows = layout(&keys);
    if !has_arrow && n > 1 {
        // Keep the other keys fixed before the first large move.
        keys[3] = LegendEntry {
            text: String::new(),
            handle: Handle::Mark {
                markup: String::new(),
                half_height: 0.,
            },
        };
    }
    crate::panels::with_footer(grid, extra, |svg, w, h| {
        crate::frame::draw_legend(svg, &keys, &rows, w, h - extra + 14., Some((2.9, 1.)), size)
    })
}

/// Drawing choices of [`design_variable_summaries_svg`].
#[derive(Clone, Debug)]
pub struct DesignVariableSummaryPlotOptions {
    /// Name of each design column; empty gives `$x_{1}$`, `$x_{2}$`, and so on.
    pub design_variable_names: Vec<String>,
    /// Include the display limits of the variable in the shared vertical range of its value and
    /// difference panels (default true): its two finite bounds, or the padded history extreme for
    /// an infinite bound. False uses the automatic value range instead.
    pub use_design_space_as_axis_limits: bool,
    /// Renderer of the three histories (default `Line`), with the rules of
    /// [`PointResultPlotOptions::line_type`] for the history panels.
    pub line_type: HistoryRenderer,
    /// Largest number of iteration ticks of each panel. `None` (default) keeps the automatic
    /// ticks; `Some(m)` with `m >= 2` places them at retained iteration numbers, as
    /// `PointResultPlotOptions::maximum_history_ticks` does.
    pub maximum_history_ticks: Option<usize>,
}

impl Default for DesignVariableSummaryPlotOptions {
    /// Return generated names, the display limits in the shared range, the `line` renderer, and
    /// automatic iteration ticks.
    fn default() -> Self {
        Self {
            design_variable_names: Vec::new(),
            use_design_space_as_axis_limits: true,
            line_type: HistoryRenderer::Line,
            maximum_history_ticks: None,
        }
    }
}

/// Draw one three-panel summary figure per design variable.
///
/// Inputs: `history` holds the iterations (row 0 the initial design), the designs, and the bounds;
/// `style` holds the names and the drawing choices; `figure` sets the width, the natural height,
/// and the item limit (`max_points`) of each panel, and its `title`, when not empty, titles the
/// first panel of each figure; the two lower panels then keep an empty band of the same height, so
/// every data area of the stack keeps one height. The panel height changes so that each figure
/// takes the figure shape nearest to three natural panel heights
/// ([`crate::style::nearest_shape_height`]), at least 200 pixels per panel. Output: one composed figure per design variable, in
/// variable order. Each figure stacks three panels in one column that share the iteration axis;
/// only the bottom panel shows the iteration label and tick labels, and the three data areas are
/// aligned.
///
/// | Panel | Content |
/// | --- | --- |
/// | value | the history of the variable, vertical label its name |
/// | difference | `x[last] - x` with a dotted zero line, label `"final minus current {name}"` |
/// | normalized | the history normalized by the two finite bounds, otherwise by the history range (label `"normalized {name} (history range)"`); a fixed interval or a constant history maps to zero; vertical range `[0, 1.05]` |
///
/// The value and the difference panels share one vertical range, so the reader compares the
/// change still to come with the range of the variable: the union of the value range (the display
/// limits with `use_design_space_as_axis_limits`, otherwise the automatic range of the values) and
/// the automatic range of the differences with zero. Equal ranges and data heights, also with a
/// title, give both panels one screen scale and one tick set. Each panel draws the variable in its
/// item color, marker, and dash, as the dashboard does, without a legend.
///
/// Renderers and scales follow the history panels of [`point_optimization_results_svg`]: stems,
/// logarithmic iteration and value axes, values without a position omitted and counted, and fixed
/// ranges that a logarithmic value axis cannot place (`[0, 1.05]`, or a shared range with a limit
/// at or below zero) replaced by the automatic logarithmic range of the drawn positive values; the
/// value and difference panels then share the automatic logarithmic range of all their drawn
/// positive values. `maximum_history_ticks` places the iteration ticks as in the dashboard.
///
/// The difference `x[last] - x` describes the change still to come relative to the final recorded
/// design, not the error relative to a known optimum. Limiting tick labels changes axis decoration
/// only; every retained record stays drawn, and a sparse history gets no label for an omitted
/// iteration.
///
/// Numerical domain: finite iterations and designs; bounds may be infinite outward.
///
/// Result signals: each figure sums the counts of its three panels (`plotted` values with a
/// position, `skipped` values without one), so a record counts once per panel. The one count note
/// below each figure counts each record once: as omitted when at least one panel omits it.
///
/// # Errors
///
/// `InvalidInput` for:
/// - `figure` that fails [`FigureOptions::validate`];
/// - a design row count other than the iteration count; no row or no design column; nonfinite or
///   nonincreasing iterations; nonfinite designs;
/// - bounds of another length, with NaN, with `lower > upper`, or with an inward infinity;
/// - a name count other than the column count; more rows than `figure.max_points`;
/// - `maximum_history_ticks` below two;
/// - a history outside a finite bound of its coordinate (display limits);
/// - label texts with invalid XML characters or above 4096 bytes.
pub fn design_variable_summaries_svg(
    history: &DesignHistoryData<'_>,
    style: &DesignVariableSummaryPlotOptions,
    figure: &FigureOptions,
) -> Result<Vec<SvgPlot>> {
    figure.validate()?;
    let figure = &FigureOptions {
        height: snapped_panel_height(figure, 3, 1),
        ..figure.clone()
    };
    let iterations = history.iterations;
    let designs = history.designs;
    if designs.nrows() != iterations.len() {
        return Err(invalid("design history needs one design row per iteration"));
    }
    check_design_rows(
        iterations,
        designs,
        history.lower_bounds,
        history.upper_bounds,
    )?;
    if iterations.len() > figure.max_points {
        return Err(invalid("design history values exceed figure.max_points"));
    }
    let n = designs.ncols();
    let names = variable_names(&style.design_variable_names, n, "x").ok_or_else(|| {
        invalid("design_variable_names must be empty or have one name per design column")
    })?;
    for name in &names {
        label_check(name)?;
    }
    let ticks = history_tick_cap(style.maximum_history_ticks)?
        .map(|maximum| history_ticks(iterations, maximum));
    let scales = HistoryScales::of(style.line_type);
    let (normalized, history_range) =
        normalized_histories(designs, history.lower_bounds, history.upper_bounds);
    let differences = final_minus_current(designs);
    let dense = iterations.len() > DENSE_POINTS;
    let records = |values: &[f64]| -> Vec<(f64, f64)> {
        iterations
            .iter()
            .copied()
            .zip(values.iter().copied())
            .collect()
    };
    let mut figures = Vec::with_capacity(n);
    for c in 0..n {
        let name = &names[c];
        let values = designs.column(c).to_vec();
        let changes = differences.column(c).to_vec();
        // One range for the value and the difference panel, so lengths compare directly.
        let value_range = if style.use_design_space_as_axis_limits {
            design_limits(
                history.lower_bounds[c],
                history.upper_bounds[c],
                &values,
                true,
            )?
        } else {
            shared_range(scales, records(&values).into_iter(), false)
        };
        let change_range = shared_range(scales, records(&changes).into_iter(), true);
        let union = (
            value_range.0.min(change_range.0),
            value_range.1.max(change_range.1),
        );
        let shared = placeable(Some(union), scales.y).unwrap_or_else(|| {
            shared_range(
                scales,
                records(&values).into_iter().chain(records(&changes)),
                true,
            )
        });
        let curve = |values: Vec<f64>| Curve {
            label: String::new(),
            values,
            color: item_color(c),
            shape: Shape::of_series(c),
            dash: series_dash(c, dense),
            open: false,
        };
        let suffix = if history_range[c] {
            " (history range)"
        } else {
            ""
        };
        let panel = |values: Vec<f64>, y_label: String| HistoryPanel {
            ticks: ticks.as_deref(),
            ..HistoryPanel::new(iterations, vec![curve(values)], y_label, scales)
        };
        let mut panels = [
            HistoryPanel {
                y_limits: Some(shared),
                x_tick_labels: false,
                ..panel(values, name.clone())
            },
            HistoryPanel {
                references: vec![(0.0, String::new())],
                y_limits: Some(shared),
                x_tick_labels: false,
                ..panel(changes, format!("final minus current {name}"))
            },
            HistoryPanel {
                y_limits: Some((0.0, 1.05)),
                ..panel(
                    normalized.column(c).to_vec(),
                    format!("normalized {name}{suffix}"),
                )
            },
        ];
        // The title band of the first panel is reserved in the two lower panels, so the value and
        // the difference panels keep one data height and thus one screen scale and tick set.
        for panel in &mut panels[1..] {
            panel.reserve_title = !figure.title.is_empty();
        }
        // The widest tick-label band of the stack aligns the three data areas.
        let margin = panels
            .iter()
            .map(|panel| {
                let axes = panel.axes();
                crate::frame::vertical_axis_margin(
                    axes.y,
                    axes.y_limits.is_some(),
                    scales.y,
                    panel.y_label.lines().count(),
                    figure.text(),
                )
            })
            .fold(0.0, f64::max);
        let mut plots = Vec::with_capacity(panels.len());
        // One omission reason per record, over the three panels.
        let mut records = vec![None; iterations.len()];
        for (index, panel) in panels.iter_mut().enumerate() {
            panel.left_margin = Some(margin);
            let panel_figure = FigureOptions {
                title: if index == 0 {
                    figure.title.clone()
                } else {
                    String::new()
                },
                ..figure.clone()
            };
            // The panels share the iteration axis; only the lowest one names it.
            let x_label = if index == 2 { "iteration" } else { "" };
            plots.push(draw_history_panel(
                panel,
                &panel_figure,
                x_label,
                &mut records,
            )?);
        }
        figures.push(with_count_note(
            svg_grid(&plots, 1)?,
            &[ItemCount::of("records", &records, true)],
            figure,
        )?);
    }
    Ok(figures)
}

#[cfg(test)]
#[path = "../tests/private/point_result_vectors.rs"]
mod reference_vectors;

#[cfg(test)]
#[path = "../tests/private/projection_stack_note.rs"]
mod projection_stack_note;

#[cfg(test)]
#[path = "../tests/private/equal_value_markers.rs"]
mod equal_value_markers;
