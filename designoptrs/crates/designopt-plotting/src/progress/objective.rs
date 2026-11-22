//! Objective progress view: design path and populations in coordinate-pair panels beside the
//! objective history.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    DENSE_POINTS, Placed, arrow_svg, at_end, check_contour, check_records, compose,
    draw_bounds_outline, draw_contour_background, draw_unavailable_pattern, end_result, entry,
    group, pair_panel_limits, panel_options, ring_svg, shown_frame, unavailable_entry,
    variable_names,
};
use crate::diagnostic::label_check;
use crate::field::ContourData;
use crate::frame::{
    ColorMap, Handle, LegendEntry, OpenShape, Shape, marker_with_edge, number, open_shape_svg,
};
use crate::style::{BLUE, NEUTRAL_COLOR, darker_color, hex, item_color};
use crate::{
    Axis, AxisScale, Canvas, Decor, HistoryLine, HistoryRenderer, PlotOptions, Result, SvgPlot,
    invalid,
};
use ndarray::{ArrayView1, ArrayView2};
use std::fmt::Write;

/// Largest number of variables whose coordinate pairs form a triangular panel matrix
/// (DesignOptPy `MAX_TRIANGLE_VARIABLES`).
const MAX_TRIANGLE_VARIABLES: usize = 6;

/// Contour slice of one coordinate pair (other coordinates at the initial design).
#[derive(Clone, Copy, Debug)]
pub struct PairContour<'a> {
    /// Zero-based `[across, up]` coordinates of the shown pair panel.
    pub pair: [usize; 2],
    /// Contours of the slice in the coordinates of `pair`.
    pub contour: &'a ContourData,
}

/// Recorded path, objective history, and optional populations of one run.
#[derive(Clone, Debug)]
pub struct ObjectiveProgressData<'a> {
    /// Start then recorded designs, at least two columns; coordinates are finite.
    pub path: ArrayView2<'a, f64>,
    /// One solver iteration identifier per path row (0 for the start).
    pub iterations: &'a [usize],
    /// One objective per path row; nonfinite values are omitted and counted.
    pub objective: &'a [f64],
    /// Lower bounds, one per path column; `-inf` allowed.
    pub lower: ArrayView1<'a, f64>,
    /// Upper bounds, one per path column; `+inf` allowed.
    pub upper: ArrayView1<'a, f64>,
    /// Population of each path row (row 0 = initial population, row `j` = the population of
    /// record `j - 1`), for population results; nonfinite members are omitted and counted.
    pub populations: Option<&'a [ArrayView2<'a, f64>]>,
    /// Backgrounds of shown pairs; may be empty. Each names a shown pair once.
    pub contours: &'a [PairContour<'a>],
}

impl ObjectiveProgressData<'_> {
    /// Return the number of animation frames: one per path row.
    pub fn frame_count(&self) -> usize {
        self.path.nrows()
    }
}

/// Pair selection, legend, arrow, and history-line options of [`objective_progress_svg`].
#[derive(Clone, Debug)]
pub struct ObjectiveProgressOptions {
    /// Algorithm name of the title, or `None`. It labels the figure and runs no solver.
    pub algorithm: Option<String>,
    /// Shown pairs `[across, up]` in this order and orientation (a pair may repeat), or `None` for
    /// all unordered pairs in lexicographic order.
    pub selected_pairs: Option<Vec<[usize; 2]>>,
    /// Positive panel count: the first `panel_budget - 1` pairs and the objective history, or
    /// `None` for no limit.
    pub panel_budget: Option<usize>,
    /// Draw the legends and their titles. Default true.
    pub include_legend: bool,
    /// Draw an arrow on the last shown step in every pair panel. Default true.
    pub include_arrow: bool,
    /// Head width of the step arrow as a fraction of the larger display span, finite and
    /// nonnegative. Default 0.01.
    pub arrow_scale: f64,
    /// History renderer of the objective panel, the DesignOptPy keyword `line_type` with its six
    /// values: `Line` (`"line"`, default) and `Stairs` (`"stairs"`) draw straight segments or steps
    /// and choose a logarithmic objective axis for a wide positive history; `Stem` (`"stem"`) draws
    /// a stem from zero to each value on linear axes; `SemilogX`, `SemilogY`, and `LogLog` draw
    /// straight segments on a fixed logarithmic iteration axis, objective axis, or both.
    pub line_type: HistoryRenderer,
    /// One name per variable, or `None` for "x1", "x2", ....
    pub variable_names: Option<Vec<String>>,
    /// Use the design limits (true, default) or automatic limits for the pair panels.
    pub use_design_space_as_axis_limits: bool,
    /// Name of the background quantity in the legend title. Default "objective".
    pub background_label: String,
}

impl Default for ObjectiveProgressOptions {
    /// Return the DesignOptPy defaults: no algorithm, all pairs, no budget, legends and arrows,
    /// arrow scale 0.01, the line renderer, default names, design-space axes, and "objective".
    fn default() -> Self {
        Self {
            algorithm: None,
            selected_pairs: None,
            panel_budget: None,
            include_legend: true,
            include_arrow: true,
            arrow_scale: 0.01,
            line_type: HistoryRenderer::Line,
            variable_names: None,
            use_design_space_as_axis_limits: true,
            background_label: "objective".into(),
        }
    }
}

impl ObjectiveProgressOptions {
    /// Validate the texts (bounded valid XML text), a positive `panel_budget`, and a finite,
    /// nonnegative `arrow_scale`. The pair indices need the dimension; [`objective_progress_pairs`]
    /// checks them.
    pub fn validate(&self) -> Result<()> {
        for text in self
            .algorithm
            .iter()
            .chain(self.variable_names.iter().flatten())
            .chain([&self.background_label])
        {
            label_check(text)?;
        }
        if self.panel_budget == Some(0) {
            return Err(invalid("panel_budget must be a positive integer"));
        }
        if !self.arrow_scale.is_finite() || self.arrow_scale < 0.0 {
            return Err(invalid("arrow_scale must be finite and nonnegative"));
        }
        Ok(())
    }
}

/// Return the shown coordinate pairs and the number of available pairs, by the DesignOptPy rules.
///
/// Inputs: the design `dimension`, the optional `selected_pairs` (`[across, up]`, zero-based), and
/// the optional `panel_budget`. Output: all unordered pairs `[i, j]` with `i < j` in lexicographic
/// order (`dimension (dimension - 1) / 2` available), or the selected pairs in their order and
/// orientation (their count available; a pair may repeat); a `panel_budget` keeps the first
/// `panel_budget - 1` of them, because the objective history takes one panel. Call it before
/// computing contour slices, so only shown pairs are evaluated. The function stores the shown
/// pairs only: with a `panel_budget`, its memory grows with the budget, not with the square of
/// `dimension`; without a budget or a selection, it stores all `dimension (dimension - 1) / 2`
/// pairs. This function has no panel bound; [`objective_progress_svg`] checks its bound of 63
/// pairs before it stores a pair.
///
/// Errors: "panel_budget must be a positive integer" for a zero budget, "selected_pairs must
/// contain distinct valid zero-based coordinate pairs" for a pair with equal coordinates or a
/// coordinate not below `dimension`, and an input error when `dimension (dimension - 1) / 2`
/// exceeds `usize`.
pub fn objective_progress_pairs(
    dimension: usize,
    selected_pairs: Option<&[[usize; 2]]>,
    panel_budget: Option<usize>,
) -> Result<(Vec<[usize; 2]>, usize)> {
    let (shown, available) = pair_counts(dimension, selected_pairs, panel_budget)?;
    let pairs = match selected_pairs {
        Some(pairs) => pairs[..shown].to_vec(),
        None => (0..dimension)
            .flat_map(|a| (a + 1..dimension).map(move |b| [a, b]))
            .take(shown)
            .collect(),
    };
    Ok((pairs, available))
}

/// Return the shown and the available pair counts of [`objective_progress_pairs`] without
/// storing a pair, after the same input checks and with the same errors.
///
/// The counts come from the dimension and the options alone, so they cost no time or memory that
/// grows with the number of pairs. Applying the budget to the count before any pair is stored lets
/// a small figure of a large design store its shown pairs only, and lets the view reject a figure
/// with too many pairs before it stores them.
fn pair_counts(
    dimension: usize,
    selected_pairs: Option<&[[usize; 2]]>,
    panel_budget: Option<usize>,
) -> Result<(usize, usize)> {
    if panel_budget == Some(0) {
        return Err(invalid("panel_budget must be a positive integer"));
    }
    if selected_pairs.is_some_and(|pairs| {
        pairs
            .iter()
            .any(|&[a, b]| a == b || a >= dimension || b >= dimension)
    }) {
        return Err(invalid(
            "selected_pairs must contain distinct valid zero-based coordinate pairs",
        ));
    }
    let available = match selected_pairs {
        Some(pairs) => pairs.len(),
        None => unordered_pair_count(dimension)?,
    };
    let shown = panel_budget.map_or(available, |budget| available.min(budget - 1));
    Ok((shown, available))
}

/// Return `dimension (dimension - 1) / 2`, the number of unordered coordinate pairs, or an input
/// error when the count exceeds `usize`. Halving the even factor first keeps every intermediate
/// product within the count itself.
fn unordered_pair_count(dimension: usize) -> Result<usize> {
    let below = dimension.saturating_sub(1);
    let count = if dimension.is_multiple_of(2) {
        (dimension / 2).checked_mul(below)
    } else {
        dimension.checked_mul(below / 2)
    };
    count.ok_or_else(|| {
        invalid(&format!(
            "dimension {dimension} has more coordinate pairs than this platform can count"
        ))
    })
}

/// Return whether the pairs form the lower triangle of a scatterplot matrix: all pairs of three to
/// six variables, none selected or truncated.
fn triangle_layout(dimension: usize, selected: bool, shown: usize, available: usize) -> bool {
    !selected && shown == available && (3..=MAX_TRIANGLE_VARIABLES).contains(&dimension)
}

/// Position and size of one panel in the cell grid.
#[derive(Clone, Copy, Debug)]
struct Cell {
    /// Zero-based cell row.
    row: usize,
    /// Zero-based cell column.
    column: usize,
    /// Spanned rows.
    rows: usize,
    /// Spanned columns.
    columns: usize,
}

/// Return the grid size and the cell of every pair panel and of the objective panel.
///
/// Triangle layout: pair `[a, b]` in row `b - 1` and column `a`; the objective history fills rows
/// `0..c` and columns `c..n - 1` with `c = max(1, (n - 1) / 2)`. Otherwise a grid of up to three
/// columns, pairs first, the objective history taking the rest of the last row.
fn layout(
    dimension: usize,
    pairs: &[[usize; 2]],
    triangle: bool,
) -> ((usize, usize), Vec<Cell>, Cell) {
    if triangle {
        let cells = dimension - 1;
        let corner = (cells / 2).max(1);
        let pair_cells = pairs
            .iter()
            .map(|&[a, b]| Cell {
                row: b - 1,
                column: a,
                rows: 1,
                columns: 1,
            })
            .collect();
        return (
            (cells, cells),
            pair_cells,
            Cell {
                row: 0,
                column: corner,
                rows: corner,
                columns: cells - corner,
            },
        );
    }
    let panels = pairs.len() + 1;
    let columns = panels.min(3);
    let rows = panels.div_ceil(columns);
    let pair_cells = (0..pairs.len())
        .map(|i| Cell {
            row: i / columns,
            column: i % columns,
            rows: 1,
            columns: 1,
        })
        .collect();
    let start = if rows > 1 {
        pairs.len() % columns
    } else {
        pairs.len()
    };
    (
        (rows, columns),
        pair_cells,
        Cell {
            row: rows - 1,
            column: start,
            rows: 1,
            columns: columns - start,
        },
    )
}

/// Return the path rows that get a recorded-design marker: every `stride`-th row from 0, and the
/// last row (DesignOptPy `marked_rows`).
fn marked_rows(rows: usize) -> Vec<usize> {
    let stride = super::gradient::landmark_stride(rows);
    let mut marked: Vec<usize> = (0..rows).step_by(stride).collect();
    if marked.last() != Some(&(rows - 1)) {
        marked.push(rows - 1);
    }
    marked
}

/// Return the iteration color of path row `row` of `rows`: light early, dark late.
fn order_color(row: usize, rows: usize) -> [u8; 3] {
    let fraction = if rows > 1 {
        row as f64 / (rows - 1) as f64
    } else {
        1.0
    };
    ColorMap::Order.color(fraction)
}

/// Outline of the iteration-colored markers, the same for all, so it keeps their lightness order.
const ORDER_EDGE: [u8; 3] = [0x33, 0x33, 0x33];

/// Return the horizontal (iteration) and vertical (objective) scales of the objective panel for a
/// renderer, by the DesignOptPy rules (`_plot_objective_history`): `Line` and `Stairs` take a
/// logarithmic objective axis when the objective spans more than two decades
/// ([`AxisScale::log_if_wide`]); `Stem` keeps linear axes, because a stem starts at zero;
/// `SemilogX`, `SemilogY`, and `LogLog` take their fixed logarithmic axes.
pub(crate) fn objective_scales(
    renderer: HistoryRenderer,
    objective: &[f64],
) -> (AxisScale, AxisScale) {
    match renderer {
        HistoryRenderer::Line | HistoryRenderer::Stairs => (
            AxisScale::Linear,
            AxisScale::log_if_wide(objective.iter().copied()),
        ),
        _ => (renderer.x_scale(), renderer.y_scale()),
    }
}

/// Draw the design path and, for population results, the populations in coordinate-pair panels
/// beside the objective history.
///
/// Inputs: `data.path` holds the start and the recorded designs (finite, at least two columns), one
/// iteration identifier and one objective per path row, the bounds, optional populations (one per
/// path row), and optional contour slices of shown pairs. `frame: None` draws the static view;
/// `frame: Some(k)` draws animation frame `k <` path rows. `plot.width` and `plot.height` are the
/// size of one panel cell, `plot.max_points` bounds the records, and a nonempty `plot.title`
/// replaces the generated title. `plot.x_label`, `plot.y_label`, `plot.x_limits`, `plot.y_limits`,
/// `plot.color_label`, and `plot.equal_aspect` are not used, because each panel names, limits, and
/// scales itself; for the same reason `plot.x_scale` and `plot.y_scale` must stay linear.
///
/// Output: the pairs of [`objective_progress_pairs`]. All pairs of three to six variables form the
/// lower triangle of a scatterplot matrix (pair `[a, b]` in row `b - 1` and column `a`), with the
/// objective history in the upper-right block; otherwise a grid of up to three columns holds the
/// pairs, and the objective history takes the rest of the last row. Each pair panel draws its
/// contour slice, the "final population" (open grey circles), the blue "design path" (or
/// "best-so-far design sequence" for population results), the recorded designs colored by
/// iteration from light to dark ("recorded design", or "1 of every {stride}" above 40 designs), the
/// open circle "start", the open diamond "final", and an arrow on the last step whose head width is
/// `arrow_scale` times the screen length of the axis with the larger display span. A background
/// with unavailable values (omitted cells) adds the legend entry "objective unavailable" for its
/// grey hatch. The objective panel draws the objective against the iteration with the renderer
/// `line_type`, the same iteration colors, and the dotted line "final value, {v}". The static title
/// is the algorithm and, when pairs are left out, "first {k} of {m} coordinate pairs".
///
/// Frame `k` reveals path rows `0..=k`, moves the arrow to step `k` (no arrow for `k = 0`), shows the
/// population of row `k` and the final diamond on the last frame only, rings the current design in
/// every panel ("current design"), and titles "{algorithm or 'Optimization'}, iteration {i}".
///
/// Renderers of the objective panel (the six DesignOptPy `line_type` values, chosen once from the
/// whole record, so the static view and every frame keep one scale and one size):
/// - `Line` and `Stairs`: straight segments, or steps that hold each value until the next record;
///   the objective axis is base-10 logarithmic when the finite objectives are at least two, all
///   positive, and the largest is more than 100 times the smallest ([`AxisScale::log_if_wide`]),
///   else linear.
/// - `Stem`: a vertical stem from 0 to the objective of each revealed row and a grey baseline at 0
///   across the iteration range of the record; no line joins two values, and the markers show them.
///   Both axes are linear, and the objective axis includes 0.
/// - `SemilogX`, `SemilogY`, `LogLog`: straight segments on a fixed logarithmic iteration axis,
///   objective axis, or both; the wide-history rule does not apply.
///
/// On a logarithmic iteration axis the start row (iteration 0) has no place, and on a logarithmic
/// objective axis a row whose objective is not positive has none. The objective panel omits the
/// line vertex, the marker, and the ring of such a row, breaks the line there, and counts the row in
/// `skipped` ("omitted as nonpositive on a log axis" in the count note). The final-value line and
/// its legend entry are omitted when the final value has no place. The pair panels draw every row.
///
/// Counts: each pair panel counts its revealed path rows, its drawn population members, and its
/// drawn arrow; the objective panel counts its drawn rows. Nonfinite objectives and population
/// members, and rows that a logarithmic axis cannot place, are omitted and counted in `skipped`.
///
/// Errors (`InvalidInput`): fewer than two variables; iterations, objectives, bounds, or
/// populations that do not match the path; a nonfinite design coordinate; the errors of
/// [`objective_progress_pairs`]; more than 63 shown pairs ("objective progress shows {p} pairs; at
/// most 63 fit one figure: set panel_budget or selected_pairs"); a contour of a pair that is not
/// shown, or two contours of one pair; a names list of the wrong length; an `arrow_scale` that is
/// not finite and nonnegative; a frame outside the path rows; more records than
/// `plot.max_points`; the errors of `plot.validate()`; and "this plot draws linear axes only: set
/// x_scale and y_scale to linear" for a caller scale that is not linear. The pair errors and the bound of 63
/// pairs depend only on the dimension and the options. They are checked before the bounds, the
/// coordinates, and the populations are read and before any pair is stored, so they take
/// precedence over those data errors, and the rejection of a figure with too many pairs costs no
/// time or memory that grows with the dimension, with or without `panel_budget` and
/// `selected_pairs`.
///
/// Theory: a pair panel is a projection: designs that coincide in a pair can differ in other
/// coordinates, and a contour slice holds the other coordinates at the initial design, so it is not
/// the landscape that later designs see. A population result records the best design of each
/// generation, not the movement of one member.
pub fn objective_progress_svg(
    data: &ObjectiveProgressData<'_>,
    frame: Option<usize>,
    options: &ObjectiveProgressOptions,
    plot: &PlotOptions,
) -> Result<SvgPlot> {
    plot.validate()?;
    // Each panel chooses its own scales, so a caller scale would be an input without effect.
    crate::frame::require_linear_scales(plot)?;
    options.validate()?;
    let (rows, n) = data.path.dim();
    if n < 2 {
        return Err(invalid(
            "objective progress needs at least two design variables",
        ));
    }
    if rows == 0 || data.iterations.len() != rows || data.objective.len() != rows {
        return Err(invalid(
            "objective progress needs one iteration and one objective per path row",
        ));
    }
    // The panel bound needs only the pair counts. Check it before the data scans and before any
    // pair is stored, so a figure with too many pairs costs no work that grows with the dimension.
    let (shown, available) =
        pair_counts(n, options.selected_pairs.as_deref(), options.panel_budget)?;
    if shown > 63 {
        return Err(invalid(&format!(
            "objective progress shows {shown} pairs; at most 63 fit one figure: set panel_budget or selected_pairs"
        )));
    }
    if data.lower.len() != n
        || data.upper.len() != n
        || data
            .lower
            .iter()
            .zip(data.upper.iter())
            .any(|(l, u)| l.is_nan() || u.is_nan() || l > u)
    {
        return Err(invalid(
            "lower and upper bounds must match the path columns and satisfy lower <= upper",
        ));
    }
    if data.path.iter().any(|v| !v.is_finite()) {
        return Err(invalid("design coordinates must be finite"));
    }
    if let Some(populations) = data.populations
        && (populations.len() != rows || populations.iter().any(|p| p.ncols() != n))
    {
        return Err(invalid(
            "populations need one population of the path width per path row",
        ));
    }
    // At most 63 pairs are stored here; the call repeats the cheap checks of `pair_counts`.
    let (pairs, _) =
        objective_progress_pairs(n, options.selected_pairs.as_deref(), options.panel_budget)?;
    for (index, contour) in data.contours.iter().enumerate() {
        if !pairs.contains(&contour.pair) {
            return Err(invalid(
                "a contour background names a pair that the view does not show",
            ));
        }
        if data.contours[..index]
            .iter()
            .any(|c| c.pair == contour.pair)
        {
            return Err(invalid("two contour backgrounds name the same pair"));
        }
        check_contour(contour.contour)?;
    }
    let names = variable_names(n, options.variable_names.as_deref(), "variable_names")?;
    let population_size = data
        .populations
        .map_or(0, |p| p.iter().map(|m| m.nrows()).max().unwrap_or(0));
    check_records(
        pairs.len() * (rows + population_size + 1) + rows,
        plot.max_points,
    )?;
    let k = shown_frame(frame, data.frame_count())?;
    let animated = frame.is_some();
    let triangle = triangle_layout(n, options.selected_pairs.is_some(), pairs.len(), available);
    let ((grid_rows, grid_columns), pair_cells, objective_cell) = layout(n, &pairs, triangle);
    let title = if !plot.title.is_empty() {
        plot.title.clone()
    } else if animated {
        format!(
            "{}, iteration {}",
            options.algorithm.as_deref().unwrap_or("Optimization"),
            data.iterations[k]
        )
    } else {
        let mut title = options.algorithm.clone().unwrap_or_default();
        if pairs.len() < available {
            let note = format!("first {} of {available} coordinate pairs", pairs.len());
            title = if title.is_empty() {
                note
            } else {
                format!("{title}, {note}")
            };
        }
        title
    };
    let background = if !data.contours.is_empty() {
        Some(format!(
            "background: {}{}\npoint color: iteration (light early, dark late)",
            crate::escape(&options.background_label),
            if n > 2 {
                ", slice through the initial design"
            } else {
                ""
            }
        ))
    } else if triangle {
        Some("point color: iteration (light early, dark late)".to_string())
    } else {
        None
    };
    // The objective panel chooses its scales once, from the whole record, so every frame keeps them.
    let scales = objective_scales(options.line_type, data.objective);
    let context = Context {
        data,
        options,
        names: &names,
        k,
        animated,
        plot,
        marked: marked_rows(rows),
        scales,
        unavailable: data
            .contours
            .iter()
            .any(|c| !c.contour.omitted_cells.is_empty()),
        triangle,
    };
    let mut panels = Vec::with_capacity(pairs.len() + 1);
    // One left margin for every pair panel of the triangle aligns their axes: it holds the widest
    // vertical tick labels and the axis label, as in `scatter_matrix_svg`.
    let gutter = if triangle {
        let mut widest = 0.0f64;
        for &pair in &pairs {
            let (_, y, _, _) = pair_axes(&context, pair)?;
            widest =
                widest.max(crate::frame::Ticks::new(y, 6, false).max_width(plot.axes_font_size));
        }
        widest + 14.0 + (plot.label_font_size + 10.0) + 10.0
    } else {
        0.0
    };
    for (index, (&pair, cell)) in pairs.iter().zip(&pair_cells).enumerate() {
        let legend = if options.include_legend && index == 0 && !triangle {
            Some((pair_entries(&context), background.clone()))
        } else {
            None
        };
        let outer = triangle.then_some((pair[1] == n - 1, pair[0] == 0, gutter));
        panels.push(Placed {
            plot: pair_panel(&context, pair, legend, outer)?,
            row: cell.row,
            column: cell.column,
        });
    }
    let objective_legend = if !options.include_legend {
        None
    } else if triangle {
        let mut entries = pair_entries(&context);
        entries[0] = entry(
            "design path (pair panels), objective (history)",
            Handle::Line {
                color: BLUE,
                width: 1.5,
                dash: None,
                marker: None,
            },
        );
        entries.extend(objective_extras(&context));
        Some((entries, background))
    } else {
        let mut entries = vec![
            entry(
                "objective",
                Handle::Line {
                    color: BLUE,
                    width: 1.5,
                    dash: None,
                    marker: None,
                },
            ),
            recorded_entry(rows),
        ];
        entries.extend(objective_extras(&context));
        Some((entries, None))
    };
    let size = (
        plot.width * objective_cell.columns as u32,
        plot.height * objective_cell.rows as u32,
    );
    panels.push(Placed {
        plot: objective_panel(&context, size, objective_legend)?,
        row: objective_cell.row,
        column: objective_cell.column,
    });
    compose(
        &title,
        plot.text(),
        (plot.width, plot.height),
        grid_rows,
        grid_columns,
        panels,
    )
}

/// Shared inputs of the panels of one figure.
struct Context<'d, 'a> {
    /// Data of the view.
    data: &'d ObjectiveProgressData<'a>,
    /// Options of the view.
    options: &'d ObjectiveProgressOptions,
    /// One name per variable.
    names: &'d [String],
    /// Shown frame (the last frame for the static view).
    k: usize,
    /// An animation frame is drawn.
    animated: bool,
    /// Plot options of the figure.
    plot: &'d PlotOptions,
    /// Path rows with a recorded-design marker.
    marked: Vec<usize>,
    /// Horizontal and vertical scales of the objective panel ([`objective_scales`]).
    scales: (AxisScale, AxisScale),
    /// Some shown background has cells with an unavailable value; the legend names their hatch.
    unavailable: bool,
    /// The pairs form a triangular matrix, whose one legend sits above the objective panel.
    triangle: bool,
}

impl Context<'_, '_> {
    /// Return the population drawn in the frame: row `k` in a frame, the last row in the static
    /// view.
    fn population(&self) -> Option<ArrayView2<'_, f64>> {
        self.data.populations.map(|p| p[self.k])
    }

    /// Return the value of the final-value line: the last objective when it is finite and the
    /// objective axis can show it (positive on a logarithmic axis), else `None`.
    fn final_value(&self) -> Option<f64> {
        let last = self.data.objective[self.data.objective.len() - 1];
        (last.is_finite() && self.scales.1.scaled(last).is_some()).then_some(last)
    }
}

/// Return the legend entry of the recorded designs.
fn recorded_entry(rows: usize) -> LegendEntry {
    let stride = super::gradient::landmark_stride(rows);
    entry(
        &if stride > 1 {
            format!("recorded design, 1 of every {stride}")
        } else {
            "recorded design".into()
        },
        Handle::OutlinedMarker {
            color: ColorMap::Order.color(0.6),
            shape: Shape::Circle,
        },
    )
}

/// Return the legend entries of the pair panels: path, recorded design, start, final, and the final
/// population.
fn pair_entries(context: &Context<'_, '_>) -> Vec<LegendEntry> {
    let population = context.data.populations.is_some();
    let mut entries = vec![
        entry(
            if population {
                "best-so-far design sequence"
            } else {
                "design path"
            },
            Handle::Line {
                color: BLUE,
                width: 1.5,
                dash: None,
                marker: None,
            },
        ),
        recorded_entry(context.data.path.nrows()),
        entry(
            "start",
            Handle::OpenShapeMarker {
                edge: NEUTRAL_COLOR,
                shape: OpenShape::Circle,
            },
        ),
        entry(
            &if context.animated {
                at_end("final")
            } else {
                "final".into()
            },
            Handle::OpenShapeMarker {
                edge: NEUTRAL_COLOR,
                shape: OpenShape::Diamond,
            },
        ),
    ];
    if population {
        entries.push(entry(
            "final population",
            Handle::OpenShapeMarker {
                edge: NEUTRAL_COLOR,
                shape: OpenShape::Circle,
            },
        ));
    }
    // One entry names the unavailable values of every shown background.
    if context.unavailable {
        entries.push(unavailable_entry());
    }
    entries
}

/// Return the entries that the objective panel adds: the final-value line and, in a frame, the
/// current-design ring.
fn objective_extras(context: &Context<'_, '_>) -> Vec<LegendEntry> {
    let mut entries = Vec::new();
    if let Some(last) = context.final_value() {
        let text = format!("final value, {}", number(last));
        entries.push(LegendEntry {
            text: if context.animated {
                end_result(&text)
            } else {
                text
            },
            handle: Handle::Line {
                color: NEUTRAL_COLOR,
                width: 1.0,
                dash: Some("1.5 3"),
                marker: None,
            },
        });
    }
    if context.animated {
        entries.push(entry("current design", Handle::Ring));
    }
    entries
}

/// Axes of one pair panel: horizontal and vertical limits, the bounds outline, and equal scaling.
type PairAxes = (Axis, Axis, Option<[[f64; 2]; 2]>, bool);

/// Return the axes of pair panel `pair`: the pair-panel limits of the design space, or automatic
/// limits from the path and all populations, so every frame keeps one layout.
fn pair_axes(context: &Context<'_, '_>, pair: [usize; 2]) -> Result<PairAxes> {
    let data = context.data;
    let [a, b] = pair;
    let columns = [data.path.column(a).to_vec(), data.path.column(b).to_vec()];
    Ok(if context.options.use_design_space_as_axis_limits {
        let limits = pair_panel_limits(
            pair,
            [data.lower[a], data.lower[b]],
            [data.upper[a], data.upper[b]],
            [&columns[0], &columns[1]],
        )?;
        (
            Axis {
                low: limits.x.0,
                high: limits.x.1,
            },
            Axis {
                low: limits.y.0,
                high: limits.y.1,
            },
            limits.outline,
            limits.equal,
        )
    } else {
        // Automatic limits from the whole record, so every frame keeps one layout.
        let values = |c: usize, column: &[f64]| {
            column
                .iter()
                .copied()
                .chain(
                    data.populations
                        .into_iter()
                        .flatten()
                        .flat_map(move |p| p.column(c).to_vec()),
                )
                .collect::<Vec<f64>>()
        };
        (
            Axis::from_values(values(a, &columns[0]).into_iter(), None).padded(0.04),
            Axis::from_values(values(b, &columns[1]).into_iter(), None).padded(0.04),
            None,
            false,
        )
    })
}

/// Draw one pair panel. `legend` holds the entries and title of a panel with a legend; `outer`
/// gives, in the triangle layout, whether the panel is in the bottom row and in the first column,
/// and the common left margin that aligns the axes of the matrix.
fn pair_panel(
    context: &Context<'_, '_>,
    pair: [usize; 2],
    legend: Option<(Vec<LegendEntry>, Option<String>)>,
    outer: Option<(bool, bool, f64)>,
) -> Result<SvgPlot> {
    let data = context.data;
    let rows = data.path.nrows();
    let [a, b] = pair;
    let columns = [data.path.column(a).to_vec(), data.path.column(b).to_vec()];
    let (x, y, outline, equal) = pair_axes(context, pair)?;
    let (bottom, left) = outer.map_or((true, true), |(bottom, left, _)| (bottom, left));
    let labels = (
        if bottom {
            context.names[a].as_str()
        } else {
            ""
        },
        if left { context.names[b].as_str() } else { "" },
    );
    let panel = panel_options(
        context.plot,
        (context.plot.width, context.plot.height),
        labels,
        (Some((x.low, x.high)), Some((y.low, y.high))),
    );
    let names_unavailable = legend.is_some() && context.unavailable;
    let (entries, note) = legend.unwrap_or_default();
    let decor = Decor {
        legend: entries,
        equal_aspect: equal,
        note: note.unwrap_or_default(),
        items: "records",
        reserve_x_label: outer.is_some(),
        left_margin: outer.map(|(_, _, margin)| margin),
        ..Decor::default()
    };
    let mut canvas = Canvas::new(&panel, x, y, &decor)?;
    let own = data
        .contours
        .iter()
        .find(|c| c.pair == pair)
        .map(|c| c.contour);
    if names_unavailable {
        draw_unavailable_pattern(&mut canvas, own);
    }
    if let Some(contour) = own {
        draw_contour_background(&mut canvas, contour);
    }
    if let Some(outline) = outline {
        draw_bounds_outline(&mut canvas, outline);
    }
    let (mut plotted, mut skipped) = (0usize, 0usize);
    if let Some(population) = context.population() {
        let mut marks = String::new();
        for member in population.rows() {
            let (u, v) = (member[a], member[b]);
            if u.is_finite() && v.is_finite() {
                let (px, py) = canvas.point(u, v);
                open_shape_svg(
                    &mut marks,
                    OpenShape::Circle,
                    px,
                    py,
                    3.0,
                    NEUTRAL_COLOR,
                    0.9,
                );
                plotted += 1;
            } else {
                skipped += 1;
            }
        }
        group(&mut canvas.svg, "final-population", &marks);
    }
    let k = context.k;
    let points: Vec<(f64, f64)> = (0..rows)
        .map(|row| canvas.point(columns[0][row], columns[1][row]))
        .collect();
    let dense = rows > DENSE_POINTS;
    let mut path = String::new();
    for (index, (px, py)) in points[..=k].iter().enumerate() {
        write!(
            path,
            "{}{px:.2},{py:.2}",
            if index == 0 { "M" } else { "L" }
        )
        .unwrap();
    }
    let mut line = String::new();
    write!(
        line,
        "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"{}\" stroke-opacity=\"{}\" fill=\"none\" stroke-linejoin=\"round\"/>",
        hex(BLUE),
        if dense { 1.0 } else { 1.5 },
        if dense { 0.85 } else { 1.0 }
    )
    .unwrap();
    group(&mut canvas.svg, "design-path", &line);
    plotted += k + 1;
    let mut marks = String::new();
    for &row in context.marked.iter().filter(|&&row| row <= k) {
        let (px, py) = points[row];
        marker_with_edge(
            &mut marks,
            Shape::Circle,
            px,
            py,
            3.6,
            order_color(row, rows),
            1.0,
            Some(ORDER_EDGE),
        );
    }
    group(&mut canvas.svg, "recorded-design", &marks);
    let mut marks = String::new();
    open_shape_svg(
        &mut marks,
        OpenShape::Circle,
        points[0].0,
        points[0].1,
        5.5,
        NEUTRAL_COLOR,
        1.5,
    );
    group(&mut canvas.svg, "start", &marks);
    if k + 1 == rows {
        let mut marks = String::new();
        open_shape_svg(
            &mut marks,
            OpenShape::Diamond,
            points[k].0,
            points[k].1,
            6.5,
            NEUTRAL_COLOR,
            1.6,
        );
        group(&mut canvas.svg, "final-design", &marks);
    }
    if context.options.include_arrow && k >= 1 {
        // The head width is `arrow_scale` of the screen length of the axis with the larger span.
        let span_x = x.high - x.low;
        let span_y = y.high - y.low;
        let length = if span_x >= span_y {
            canvas.width
        } else {
            canvas.height
        };
        let width = context.options.arrow_scale * length;
        let mut arrow = String::new();
        if arrow_svg(
            &mut arrow,
            points[k - 1],
            points[k],
            darker_color(item_color(0), 0.6),
            1.0,
            (1.5 * width, width),
        ) {
            plotted += 1;
        }
        group(&mut canvas.svg, "step-arrow", &arrow);
    }
    if context.animated {
        let mut ring = String::new();
        ring_svg(&mut ring, points[k].0, points[k].1);
        group(&mut canvas.svg, "current-design", &ring);
    }
    Ok(canvas.finish(plotted, skipped))
}

/// Where a path row lies in the objective panel.
#[derive(Clone, Copy, Debug, PartialEq)]
enum RowPlace {
    /// Screen position of a drawn row.
    Drawn(f64, f64),
    /// The objective is not finite.
    Nonfinite,
    /// A logarithmic axis cannot place the row: iteration 0 on a logarithmic iteration axis, or an
    /// objective at or below zero on a logarithmic objective axis.
    Nonpositive,
}

/// Draw the objective panel of `size` pixels with its legend entries and title.
///
/// The panel draws the objective of the path rows `0..=k` against their iterations with the
/// renderer `line_type` on the scales of [`objective_scales`], which the whole record decides. A
/// row that a logarithmic axis cannot place is omitted from the line, the markers, and the ring,
/// breaks the line, and counts in `skipped`; the count note names these rows separately.
fn objective_panel(
    context: &Context<'_, '_>,
    size: (u32, u32),
    legend: Option<(Vec<LegendEntry>, Option<String>)>,
) -> Result<SvgPlot> {
    let data = context.data;
    let rows = data.path.nrows();
    let k = context.k;
    let renderer = context.options.line_type;
    let line = renderer.line();
    let (x_scale, y_scale) = context.scales;
    let iterations: Vec<f64> = data.iterations.iter().map(|&i| i as f64).collect();
    let x = Axis::from_scaled_values(iterations.iter().copied(), None, x_scale).padded(0.04);
    // Vertical limits use the rows that the iteration axis can place; a stem starts at zero.
    let placed = iterations
        .iter()
        .zip(data.objective)
        .filter(|(i, _)| x_scale.scaled(**i).is_some())
        .map(|(_, &v)| v);
    let zero = (line == HistoryLine::Stem).then_some(0.0);
    let y = Axis::from_scaled_values(placed.chain(zero), None, y_scale).padded(0.04);
    let mut panel = panel_options(context.plot, size, ("iteration", "objective"), (None, None));
    panel.x_scale = x_scale;
    panel.y_scale = y_scale;
    panel.x_limits = Some((x_scale.unscaled(x.low), x_scale.unscaled(x.high)));
    panel.y_limits = Some((y_scale.unscaled(y.low), y_scale.unscaled(y.high)));
    // The triangle layout lists the pair entries, with the unavailable-value hatch, here.
    let names_unavailable = legend.is_some() && context.triangle && context.unavailable;
    let (entries, title) = legend.unwrap_or_default();
    let mut note: Vec<String> = title.into_iter().collect();
    if line == HistoryLine::Step {
        note.push("step line: each value holds until the next record".into());
    }
    let decor = Decor {
        legend: entries,
        integer_x: true,
        note: note.join("\n"),
        items: "records",
        axis_scales: true,
        ..Decor::default()
    };
    let mut canvas = Canvas::new(&panel, x, y, &decor)?;
    if names_unavailable {
        draw_unavailable_pattern(&mut canvas, None);
    }
    if let Some(last) = context.final_value() {
        let (_, py) = canvas.screen(x.low, y_scale.scaled(last).expect("checked position"));
        let mut line = String::new();
        write!(
            line,
            "<path d=\"M{:.2},{py:.2}h{:.2}\" stroke=\"{}\" stroke-width=\"1\" stroke-dasharray=\"1.5 3\" fill=\"none\"/>",
            canvas.left,
            canvas.width,
            hex(NEUTRAL_COLOR)
        )
        .unwrap();
        group(&mut canvas.svg, "final-value-line", &line);
    }
    let place = |row: usize| -> RowPlace {
        let value = data.objective[row];
        if !value.is_finite() {
            RowPlace::Nonfinite
        } else {
            canvas
                .try_point(iterations[row], value)
                .map_or(RowPlace::Nonpositive, |(px, py)| RowPlace::Drawn(px, py))
        }
    };
    let places: Vec<RowPlace> = (0..=k).map(place).collect();
    let nonfinite = places.iter().filter(|p| **p == RowPlace::Nonfinite).count();
    let nonpositive = places
        .iter()
        .filter(|p| **p == RowPlace::Nonpositive)
        .count();
    let plotted = places.len() - nonfinite - nonpositive;
    let width = if rows > DENSE_POINTS { 1.1 } else { 1.5 };
    let mut history = String::new();
    if line == HistoryLine::Stem {
        // A stem from zero to each drawn value; no line joins two values. The baseline at zero
        // spans the iteration range of the whole record in every frame.
        let (_, zero_y) = canvas.point(x.low, 0.0);
        let (first, last) = iterations
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
                (a.min(v), b.max(v))
            });
        let (left, _) = canvas.point(first, 0.0);
        let (right, _) = canvas.point(last, 0.0);
        write!(
            canvas.svg,
            "<path d=\"M{left:.2},{zero_y:.2}H{right:.2}\" stroke=\"{}\" stroke-width=\"1\" fill=\"none\"/>",
            hex(NEUTRAL_COLOR)
        )
        .unwrap();
        for place in &places {
            if let RowPlace::Drawn(px, py) = *place {
                write!(
                    history,
                    "<path d=\"M{px:.2},{zero_y:.2}V{py:.2}\" stroke=\"{}\" stroke-width=\"{width}\" fill=\"none\"/>",
                    hex(BLUE)
                )
                .unwrap();
            }
        }
    } else {
        let mut path = String::new();
        let mut active = false;
        for place in &places {
            let RowPlace::Drawn(px, py) = *place else {
                active = false;
                continue;
            };
            if active && line == HistoryLine::Step {
                write!(path, "H{px:.2}V{py:.2}").unwrap();
            } else {
                write!(path, "{}{px:.2},{py:.2}", if active { "L" } else { "M" }).unwrap();
            }
            active = true;
        }
        write!(
            history,
            "<path d=\"{path}\" stroke=\"{}\" stroke-width=\"{width}\" fill=\"none\" stroke-linejoin=\"round\"/>",
            hex(BLUE)
        )
        .unwrap();
    }
    group(&mut canvas.svg, "objective-history", &history);
    let mut marks = String::new();
    for &row in context.marked.iter().filter(|&&row| row <= k) {
        if let RowPlace::Drawn(px, py) = places[row] {
            marker_with_edge(
                &mut marks,
                Shape::Circle,
                px,
                py,
                3.6,
                order_color(row, rows),
                1.0,
                Some(ORDER_EDGE),
            );
        }
    }
    group(&mut canvas.svg, "recorded-design", &marks);
    if context.animated
        && let RowPlace::Drawn(px, py) = places[k]
    {
        let mut ring = String::new();
        ring_svg(&mut ring, px, py);
        group(&mut canvas.svg, "current-design", &ring);
    }
    Ok(canvas.finish_scaled(plotted, nonfinite, nonpositive))
}
