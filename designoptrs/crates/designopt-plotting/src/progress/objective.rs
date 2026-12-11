//! Objective progress view.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    BOUNDS_OUTLINE_COLOR, Captions, DENSE_POINTS, FigureKey, Placed, arrow_svg, at_end,
    bottom_aligned, check_records, compose, draw_bounds_outline, draw_unavailable_pattern,
    end_result, entry, fitted_canvas, group, pair_panel_limits, panel_options, ring_svg,
    shaped_cell, shown_frame, snapped_cell, unavailable_entry, variable_names,
};
use crate::diagnostic::label_check;
use crate::frame::{
    ColorMap, Handle, ItemCount, LegendEntry, MIN_DATA_ROOM, Omission, OpenShape, Shape,
    marker_with_edge, number, open_shape_svg,
};
use crate::landscape::ObjectiveBackground;
use crate::style::{
    BLUE, FigureShape, NEUTRAL_COLOR, PHASE_COLOR, darker_color, fitted_columns, hex, item_color,
};
use crate::{
    AxesOptions, Axis, AxisScale, Canvas, Decor, FigureOptions, HistoryLine, HistoryRenderer,
    Result, SvgPlot, invalid,
};
use ndarray::{ArrayView1, ArrayView2};
use std::fmt::Write;

/// Largest number of variables whose coordinate pairs form a triangular panel matrix.
const MAX_TRIANGLE_VARIABLES: usize = 6;

/// Recorded path, objective history, and optional populations of one run.
#[derive(Clone, Debug)]
pub struct ObjectiveProgressData<'a> {
    /// Start design, then the recorded designs, one per row; at least two columns. Coordinates
    /// are finite.
    pub path: ArrayView2<'a, f64>,
    /// One solver iteration identifier per path row (0 for the start).
    pub iterations: &'a [usize],
    /// One objective per path row; nonfinite values are omitted and counted as skipped.
    pub objective: &'a [f64],
    /// Lower bounds, one per path column; `-inf` allowed.
    pub lower: ArrayView1<'a, f64>,
    /// Upper bounds, one per path column; `+inf` allowed.
    pub upper: ArrayView1<'a, f64>,
    /// Population of each path row, for population results: row 0 holds the initial population,
    /// row `j` the population of record `j - 1`. Nonfinite members are omitted and counted as
    /// skipped.
    pub populations: Option<&'a [ArrayView2<'a, f64>]>,
    /// Objective backgrounds of shown pairs, at most one per pair; may be empty. Each one names
    /// its pair ([`ObjectiveBackground::pair`]); with more than two variables it is a slice
    /// through the initial design.
    pub contours: &'a [ObjectiveBackground],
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
    /// Algorithm name in the title. Default: `None`.
    pub algorithm: Option<String>,
    /// Shown pairs `[across, up]`, zero-based, in this order and orientation; a pair may repeat.
    /// Default: `None`, which shows all unordered pairs in lexicographic order.
    pub selected_pairs: Option<Vec<[usize; 2]>>,
    /// Positive panel count: the first `panel_budget - 1` pairs and the objective history.
    /// Default: `None`, which sets no limit.
    pub panel_budget: Option<usize>,
    /// Draw the legends and their titles. Default: `true`.
    pub include_legend: bool,
    /// Draw an arrow on the last shown step in every pair panel. Default: `true`.
    pub include_arrow: bool,
    /// Head width of the step arrow as a fraction of the screen length of the axis with the larger
    /// display span, finite and nonnegative. Default: `0.01`.
    pub arrow_scale: f64,
    /// Renderer of the objective history. Default: [`HistoryRenderer::Line`]. In this view, `Line`
    /// and `Stairs` take a logarithmic objective axis for a wide positive history; see
    /// [`objective_progress_svg`].
    pub line_type: HistoryRenderer,
    /// One name per variable. Default: `None`, which writes "x1", "x2", and so on.
    pub variable_names: Option<Vec<String>>,
    /// Limit the pair panels to the design limits of [`design_limits`](crate::design_limits)
    /// (`true`) or to the path and all populations (`false`). Default: `true`.
    pub use_design_space_as_axis_limits: bool,
    /// Name of the background quantity in the legend title. Default: `"objective"`.
    pub background_label: String,
}

impl Default for ObjectiveProgressOptions {
    /// Return the defaults that the field docs state.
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
    /// Check the options that do not depend on the dimension. [`objective_progress_pairs`] checks
    /// the pair indices.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput) when a text is too
    /// long or holds characters that XML forbids, when `panel_budget` is zero, or when
    /// `arrow_scale` is not finite and nonnegative.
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

/// Return the shown coordinate pairs and the number of available pairs.
///
/// Without `selected_pairs`, the available pairs are all unordered pairs `[i, j]` with `i < j`, in
/// lexicographic order. With it, they are the selected pairs `[across, up]` (zero-based) in their
/// order and orientation; a pair may repeat. A `panel_budget` keeps the first `panel_budget - 1`
/// available pairs, because the objective history takes one panel. Call this function before you
/// compute contour slices, so that only shown pairs are evaluated. It stores the shown pairs only,
/// so with a `panel_budget` its memory grows with the budget, not with the square of `dimension`.
/// It has no panel bound; [`objective_progress_svg`] rejects more than 63 shown pairs.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput) when `panel_budget` is
/// zero, when a selected pair has equal coordinates or a coordinate not below `dimension`, or when
/// `dimension (dimension - 1) / 2` exceeds `usize`.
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
/// `0..c` and columns `c..n - 1` with `c = max(1, (n - 1) / 2)`. Otherwise a grid of up to
/// `most_columns` columns (at most three), pairs first, the objective history taking the rest of
/// the last row.
fn layout(
    dimension: usize,
    pairs: &[[usize; 2]],
    triangle: bool,
    most_columns: usize,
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
    let columns = panels.min(most_columns.clamp(1, 3));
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
/// last row.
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
/// renderer: `Line` and `Stairs` take a logarithmic objective axis when the objective spans more
/// than two decades ([`AxisScale::log_if_wide`]); `Stem` keeps linear axes, because a stem starts
/// at zero; `SemilogX`, `SemilogY`, and `LogLog` take their fixed logarithmic axes.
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

/// Draw the design path, and the populations of a population result, in coordinate-pair panels
/// beside the objective history.
///
/// A pair panel is a projection: designs that coincide in a pair can differ in other coordinates.
/// A contour slice holds the other coordinates at the initial design, so it is not the landscape
/// that later designs see. A population result records the best design of each generation, not
/// the movement of one member.
///
/// `frame: None` draws the static view; `frame: Some(k)` draws path row `k`. `figure.width` is the
/// width of the whole view, and the panel columns share it. When a column would be narrower than
/// 300 pixels, the panels take fewer columns in the same order, so a narrow figure stacks them;
/// a triangle that does not fit becomes the grid. A grid cell starts `figure.height / columns`
/// high, and the cells then take the nearest figure shape. With two variables, the figure is ISO
/// landscape (sqrt 2), or double portrait when the two panels stack, which sets the cell height. A
/// grid cell is never lower than the legends of the first pair panel and of the objective panel
/// need in the static view and in every frame, with 60 pixels of data room; the figure is then
/// taller than its shape. The triangle has one key below the title, over all cells, in up to three
/// aligned columns, as in DesignOptPy; its square figure gives the key height to the cells.
/// `figure.max_points` bounds the drawn
/// records, and a nonempty `figure.title` replaces the generated title. Each panel names, limits, and scales
/// its own axes. The [crate docs](crate) state the rules that all progress views share.
///
/// # Panels
///
/// The pairs come from [`objective_progress_pairs`]. All pairs of three to six variables form the
/// lower triangle of a scatterplot matrix (pair `[a, b]` in row `b - 1` and column `a`), with the
/// objective history in the upper-right block, when each of the `n - 1` triangle columns is at
/// least 300 pixels wide. Otherwise a grid of up to three columns holds the pairs, and the
/// objective history takes the rest of the last row.
/// - Pair panel, from bottom to top: the contour slice; the thin grey outline of the "design
///   bounds" (finite bounds with `use_design_space_as_axis_limits`); in the static view of a
///   population result, the "earlier populations" (small light grey dots, every population
///   before the last), so the panels show the population converge; the blue "design path"
///   ("best-design path" for population results) with a white casing; the "final population"
///   (open grey circles with transparent interiors, so the casing does not cut them); the open
///   "start" circle; the recorded designs,
///   colored from light to dark by iteration ("recorded design", "best design of an iteration"
///   for population results, with ", 1 of every {stride}" above 40 designs); the open "final design" diamond; and an arrow on the last step. A background
///   with unavailable values adds the legend entry "objective unavailable" for its grey hatch.
/// - Objective panel: the objective against the iteration with the renderer `line_type`, in the
///   same iteration colors, and the dotted line "final value, {v}". `Stem` draws a stem from 0 to
///   each value above a grey baseline at 0, with the objective axis including 0.
///
/// The static title is the algorithm and, when pairs are left out, "first {k} of {m} coordinate
/// pairs". Frame `k` reveals path rows `0..=k`, moves the arrow to step `k` (none for `k = 0`),
/// shows the population of row `k`, rings the "current design" in every panel, and has the title
/// "{algorithm or 'Optimization'}, iteration {i}". The final diamond appears on the last frame
/// only.
///
/// # Axis scales
///
/// The objective scales come from the whole record, so the static view and every frame have one
/// scale and one size. With `Line` and `Stairs`, the objective axis is base-10 logarithmic when
/// [`AxisScale::log_if_wide`] selects it, else linear. `Stem` keeps linear axes. `SemilogX`,
/// `SemilogY`, and `LogLog` keep their fixed logarithmic axes. A logarithmic iteration axis has no
/// place for the start row (iteration 0), and a logarithmic objective axis has none for an
/// objective at or below zero. The objective panel omits such a row, breaks the line there, and
/// the count note names it as "nonpositive on a log axis". It also omits the final-value line and its
/// legend entry when the final value has no place. The pair panels draw every row.
///
/// # Counts
///
/// Each pair panel counts its revealed path rows, its drawn population members (in the static
/// view, of every population), and its drawn arrow; the objective panel counts its drawn rows. Nonfinite objectives and population members,
/// and rows that a logarithmic axis cannot place, are counted as skipped. The one count note of
/// the figure counts each record and population member once, also when several panels draw it.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput) when:
/// - the path has fewer than two columns, or the iterations, objectives, bounds, or populations do
///   not match the path;
/// - `options` fail [`ObjectiveProgressOptions::validate`], or the pairs fail
///   [`objective_progress_pairs`];
/// - more than 63 pairs would be shown (set `panel_budget` or `selected_pairs`);
/// - a design coordinate is not finite, or the bounds break `lower <= upper`;
/// - a background names a pair that is not shown, or two backgrounds name one pair;
/// - the names list has the wrong length;
/// - `frame` is not below the path rows;
/// - the drawn records exceed `figure.max_points`;
/// - `figure` fails [`FigureOptions::validate`].
///
/// The pair errors and the bound of 63 pairs depend only on the dimension and the options. They
/// come before the checks of the bounds, the coordinates, and the populations, so a figure with
/// too many pairs is rejected at a cost that does not grow with the dimension.
pub fn objective_progress_svg(
    data: &ObjectiveProgressData<'_>,
    frame: Option<usize>,
    options: &ObjectiveProgressOptions,
    figure: &FigureOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    // Each panel chooses its own scales, so a caller scale would be an input without effect.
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
        if !pairs.contains(&contour.pair()) {
            return Err(invalid(
                "a contour background names a pair that the view does not show",
            ));
        }
        if data.contours[..index]
            .iter()
            .any(|c| c.pair() == contour.pair())
        {
            return Err(invalid("two contour backgrounds name the same pair"));
        }
    }
    let names = variable_names(n, options.variable_names.as_deref(), "variable_names")?;
    // The static view draws every population in each pair panel; a frame draws one population.
    // Saturating sums keep a huge record count above any budget instead of wrapping.
    let population_records = data.populations.map_or(0, |p| {
        let mut sizes = p.iter().map(|m| m.nrows());
        if frame.is_none() {
            sizes.fold(0, usize::saturating_add)
        } else {
            sizes.max().unwrap_or(0)
        }
    });
    check_records(
        pairs
            .len()
            .saturating_mul(rows.saturating_add(population_records).saturating_add(1))
            .saturating_add(rows),
        figure.max_points,
    )?;
    let k = shown_frame(frame, data.frame_count())?;
    let animated = frame.is_some();
    // The columns share the view width (see `fitted_columns`); a triangle whose columns would be
    // too narrow becomes the grid.
    let triangle = triangle_layout(n, options.selected_pairs.is_some(), pairs.len(), available)
        && fitted_columns(figure.width, n - 1) == n - 1;
    let ((grid_rows, grid_columns), pair_cells, objective_cell) =
        layout(n, &pairs, triangle, fitted_columns(figure.width, 3));
    // The cells take the nearest figure shape, so a figure of several pair panels is not a free
    // height. The triangle starts from square cells, so its square pair panels fill them; the key
    // of the triangle then takes its height from the cells (below).
    let width = figure.width / grid_columns as u32;
    let cell = FigureOptions {
        width,
        height: if triangle {
            width
        } else {
            figure.height / grid_columns as u32
        },
        ..figure.clone()
    };
    // Two variables put one square design plot below its legend beside the history, so the
    // figure is ISO landscape (sqrt 2), as in DesignOptPy. Stacked panels keep about the cell
    // shape of the side-by-side panels; the tallest figure shape, double portrait, is the nearest.
    let height = if n == 2 {
        let shape = if grid_columns == 2 {
            FigureShape::IsoLandscape
        } else {
            FigureShape::DoublePortrait
        };
        shaped_cell(&cell, 0, grid_rows, grid_columns, shape).1
    } else {
        snapped_cell(&cell, 0, grid_rows, grid_columns).1
    };
    let snapped = FigureOptions { height, ..cell };
    let title = if !snapped.title.is_empty() {
        snapped.title.clone()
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
    // With populations, only the best designs carry the iteration color; the population points
    // are gray (earlier) or white (final).
    // The population key is shorter, so it stays on one line.
    let color_key = if data.populations.is_some() {
        "best-design color: light early, dark late"
    } else {
        "point color: iteration (light early, dark late)"
    };
    let background = if !data.contours.is_empty() {
        Some(format!(
            "background: {}{} (lighter = lower)\n{color_key}",
            crate::escape(&options.background_label),
            if n > 2 {
                ", slice through the initial design"
            } else {
                ""
            }
        ))
    } else if triangle {
        Some(color_key.to_string())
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
        figure: &snapped,
        marked: marked_rows(rows),
        scales,
        unavailable: data
            .contours
            .iter()
            .any(|c| !c.lines().omitted_cells.is_empty()),
        triangle,
        bounds_outline: false,
    };
    // One legend entry names the bounds outline when a shown pair panel draws one.
    let mut bounds_outline = false;
    for &pair in &pairs {
        bounds_outline |= pair_axes(&context, pair)?.2.is_some();
    }
    let context = Context {
        bounds_outline,
        ..context
    };
    // The triangle has one key over all cells, as in DesignOptPy: its columns stay aligned where
    // the objective cell is too narrow for them. The cells give up its height, so the figure
    // keeps its shape.
    let (key_title, key_entries) = match objective_legend(&context, background.clone()) {
        Some((entries, title)) if triangle => (
            title
                .map(|t| t.split('\n').map(String::from).collect())
                .unwrap_or_default(),
            entries,
        ),
        _ => (Vec::new(), Vec::new()),
    };
    let key = (!key_entries.is_empty()).then(|| FigureKey {
        title: &key_title,
        entries: &key_entries,
        columns: 3,
    });
    // A grid cell can be too low for the legend of the first pair panel or of the objective
    // panel. The cells then grow, so the content height exceeds the chosen shape.
    let figure = if triangle {
        let room = key.map_or(0.0, |key| {
            key.layout(
                f64::from(snapped.width) * grid_columns as f64,
                snapped.text(),
            )
            .1
        });
        FigureOptions {
            height: ((f64::from(snapped.height) - room / grid_rows as f64).round() as u32).max(200),
            ..snapped.clone()
        }
    } else {
        let lowest = legend_cell_height(&context, pairs[0], &background, objective_cell.columns)?;
        FigureOptions {
            height: snapped.height.max(lowest),
            ..snapped.clone()
        }
    };
    let figure = &figure;
    let context = Context { figure, ..context };
    let mut panels = Vec::with_capacity(pairs.len() + 1);
    // One left margin for every pair panel of the triangle aligns their axes: it holds the widest
    // vertical tick labels and the axis label, as in `scatter_matrix_svg`.
    let gutter = if triangle {
        let mut widest = 0.0f64;
        for &pair in &pairs {
            let (_, y, _, _) = pair_axes(&context, pair)?;
            widest =
                widest.max(crate::frame::Ticks::new(y, 6, false).max_width(figure.axes_font_size));
        }
        widest + 14.0 + (figure.label_font_size + 10.0) + 10.0
    } else {
        0.0
    };
    // The bottom row holds the tick labels, so its square data area is the smallest; every pair
    // panel of the triangle takes that height, so the cells of one column align.
    let data_height = if triangle {
        let probe = TriangleCell {
            bottom: true,
            left: true,
            gutter,
            data_height: None,
        };
        let (canvas, ..) = pair_canvas(&context, [0, n - 1], Vec::new(), None, Some(probe))?;
        Some(canvas.height)
    } else {
        None
    };
    for (index, (&pair, cell)) in pairs.iter().zip(&pair_cells).enumerate() {
        let legend = if options.include_legend && index == 0 && !triangle {
            Some((pair_entries(&context), background.clone()))
        } else {
            None
        };
        let outer = triangle.then_some(TriangleCell {
            bottom: pair[1] == n - 1,
            left: pair[0] == 0,
            gutter,
            data_height,
        });
        // A grid pair panel sits at the bottom of its cell, so its x axis lies on the line of the
        // x axis of the objective history. The triangle sets its own panel heights.
        let plot = pair_panel(&context, pair, legend, outer)?;
        panels.push(Placed {
            plot: if triangle {
                plot
            } else {
                bottom_aligned(plot, figure.height)?
            },
            row: cell.row,
            column: cell.column,
        });
    }
    let objective_legend = if triangle {
        None
    } else {
        objective_legend(&context, background)
    };
    let size = (
        figure.width * objective_cell.columns as u32,
        figure.height * objective_cell.rows as u32,
    );
    panels.push(Placed {
        plot: objective_panel(&context, size, objective_legend)?,
        row: objective_cell.row,
        column: objective_cell.column,
    });
    // The records only grow with the frame, so the last frame has the most; population sizes
    // can change from frame to frame.
    let mut counts = vec![record_count(data, scales, k)];
    let mut bound = vec![record_count(data, scales, rows - 1)];
    if data.populations.is_some() {
        counts.push(member_count(data, &pairs, k, !animated));
        bound.push(
            (0..rows)
                .map(|frame| member_count(data, &pairs, frame, false))
                .chain(std::iter::once(member_count(data, &pairs, rows - 1, true)))
                .reduce(ItemCount::max)
                .expect("a run has at least one row"),
        );
    }
    compose(
        std::slice::from_ref(&title),
        Captions {
            counts: &counts,
            bound: &bound,
            key,
            ..Captions::default()
        },
        figure.text(),
        (figure.width, figure.height),
        grid_rows,
        grid_columns,
        panels,
    )
}

/// Return the count of the records of frame `k`, the path rows `0..=k`, for the count note of
/// the figure. The objective panel omits a record whose objective is not finite, or that a
/// logarithmic axis of `scales` cannot place; the pair panels draw every record.
fn record_count(
    data: &ObjectiveProgressData<'_>,
    scales: (AxisScale, AxisScale),
    k: usize,
) -> ItemCount {
    let placed = |scale: AxisScale, value: f64| scale.scaled(value).is_some_and(f64::is_finite);
    let records: Vec<Option<Omission>> = (0..=k)
        .map(|row| {
            let value = data.objective[row];
            if !value.is_finite() {
                Some(Omission::Nonfinite)
            } else if placed(scales.0, data.iterations[row] as f64) && placed(scales.1, value) {
                None
            } else {
                Some(Omission::Nonpositive)
            }
        })
        .collect();
    ItemCount::of("records", &records, true)
}

/// Return the count of the members of population `k`, and with `earlier` of every population
/// before it, for the count note of the figure. A pair panel omits a member with a nonfinite
/// coordinate of its pair. Needs `data.populations`.
fn member_count(
    data: &ObjectiveProgressData<'_>,
    pairs: &[[usize; 2]],
    k: usize,
    earlier: bool,
) -> ItemCount {
    let populations = data.populations.expect("called with populations");
    let first = if earlier { 0 } else { k };
    let members: Vec<Option<Omission>> = populations[first..=k]
        .iter()
        .flat_map(|population| population.rows())
        .map(|member| {
            let finite = pairs.iter().flatten().all(|&c| member[c].is_finite());
            (!finite).then_some(Omission::Nonfinite)
        })
        .collect();
    ItemCount::of("population members", &members, pairs.len() > 1)
}

/// Return a legend and its title: in the triangle, the key of the whole figure, with the pair
/// entries and the objective entries below the `background` title; in the grid, the objective
/// entries of the objective panel only.
fn objective_legend(
    context: &Context<'_, '_>,
    background: Option<String>,
) -> Option<(Vec<LegendEntry>, Option<String>)> {
    if !context.options.include_legend {
        None
    } else if context.triangle {
        // The path of the pair panels and the objective history have the same line style; each
        // keeps its own entry, so one entry does not name two quantities.
        let mut entries = pair_entries(context);
        entries.insert(
            1,
            entry(
                "objective",
                Handle::Line {
                    color: BLUE,
                    width: 1.5,
                    dash: None,
                    marker: None,
                    open: false,
                },
            ),
        );
        entries.extend(objective_extras(context));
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
                    open: false,
                },
            ),
            recorded_entry(context),
        ];
        entries.extend(objective_extras(context));
        Some((entries, None))
    }
}

/// Shared inputs of the panels of one figure.
#[derive(Clone)]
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
    /// Options of the figure.
    figure: &'d FigureOptions,
    /// Path rows with a recorded-design marker.
    marked: Vec<usize>,
    /// Horizontal and vertical scales of the objective panel ([`objective_scales`]).
    scales: (AxisScale, AxisScale),
    /// Some shown background has cells with an unavailable value; the legend names their hatch.
    unavailable: bool,
    /// The pairs form a triangular matrix, whose one key sits below the title, over all cells.
    triangle: bool,
    /// Some shown pair panel draws the outline of the design bounds; the legend names it.
    bounds_outline: bool,
}

impl Context<'_, '_> {
    /// Return the population drawn in the frame: row `k` in a frame, the last row in the static
    /// view.
    fn population(&self) -> Option<ArrayView2<'_, f64>> {
        self.data.populations.map(|p| p[self.k])
    }

    /// Return the populations drawn as earlier populations: every population before the last in
    /// the static view of a population result; none in a frame, which shows one population.
    fn earlier_populations(&self) -> &[ArrayView2<'_, f64>] {
        match self.data.populations {
            Some(populations) if !self.animated => &populations[..self.k],
            _ => &[],
        }
    }

    /// Return the value of the final-value line: the last objective when it is finite and the
    /// objective axis can show it (positive on a logarithmic axis), else `None`.
    fn final_value(&self) -> Option<f64> {
        let last = self.data.objective[self.data.objective.len() - 1];
        (last.is_finite() && self.scales.1.scaled(last).is_some()).then_some(last)
    }
}

/// Return the legend entry of the recorded designs: "best design of an iteration" for a
/// population result, which records the best design of each generation.
fn recorded_entry(context: &Context<'_, '_>) -> LegendEntry {
    let stride = super::gradient::landmark_stride(context.data.path.nrows());
    let name = if context.data.populations.is_some() {
        "best design of an iteration"
    } else {
        "recorded design"
    };
    entry(
        &if stride > 1 {
            format!("{name}, 1 of every {stride}")
        } else {
            name.into()
        },
        mark(RECORDED_RADIUS + 0.5, |svg| {
            recorded_mark(svg, 0.0, 0.0, ColorMap::Order.color(0.6))
        }),
    )
}

/// Return the [`Handle::Mark`] key of a mark that `draw` draws around (0, 0), with its extent
/// `half_height` above and below (0, 0) in pixels, stroke included.
fn mark(half_height: f64, draw: impl FnOnce(&mut String)) -> Handle {
    let mut markup = String::new();
    draw(&mut markup);
    Handle::Mark {
        markup,
        half_height,
    }
}

/// Radius of a recorded design, in pixels.
const RECORDED_RADIUS: f64 = 3.6;
/// Radius of the start ring and its stroke width, in pixels.
const START_RING: (f64, f64) = (5.5, 1.5);
/// Radius-equivalent of the final diamond and its stroke width, in pixels; the diamond reaches
/// 1.253 radii from its center.
const FINAL_DIAMOND: (f64, f64) = (6.5, 1.6);

/// Draw a recorded design at `(x, y)` in `color`, with the dark edge of the order scale.
fn recorded_mark(svg: &mut String, x: f64, y: f64, color: [u8; 3]) {
    marker_with_edge(
        svg,
        Shape::Circle,
        x,
        y,
        RECORDED_RADIUS,
        color,
        1.0,
        Some(ORDER_EDGE),
    );
}

/// Draw the start ring at `(x, y)`: a heavy open circle, so it stays apart from the thin circles
/// of the final population.
fn start_mark(svg: &mut String, x: f64, y: f64) {
    let (radius, width) = START_RING;
    open_shape_svg(svg, OpenShape::Circle, x, y, radius, NEUTRAL_COLOR, width);
}

/// Draw the open diamond of the final design at `(x, y)`.
fn final_mark(svg: &mut String, x: f64, y: f64) {
    let (radius, width) = FINAL_DIAMOND;
    open_shape_svg(svg, OpenShape::Diamond, x, y, radius, NEUTRAL_COLOR, width);
}

/// Draw one member of the final population at `(x, y)`: a thin open circle, whose transparent
/// interior keeps the path visible.
fn population_mark(svg: &mut String, x: f64, y: f64) {
    write!(
        svg,
        "<circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"3.00\" fill=\"none\" stroke=\"{}\" stroke-width=\"0.90\"/>",
        hex(NEUTRAL_COLOR)
    )
    .unwrap();
}

/// Draw one member of an earlier population at `(x, y)`: a small light grey dot.
fn earlier_mark(svg: &mut String, x: f64, y: f64) {
    write!(
        svg,
        "<circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"1.60\" fill=\"{}\"/>",
        hex(PHASE_COLOR)
    )
    .unwrap();
}

/// Return the legend entries of the pair panels: path, recorded design, start, final, and the final
/// population.
fn pair_entries(context: &Context<'_, '_>) -> Vec<LegendEntry> {
    let population = context.data.populations.is_some();
    let mut entries = vec![
        entry(
            if population {
                "best-design path"
            } else {
                "design path"
            },
            Handle::Line {
                color: BLUE,
                width: 1.5,
                dash: None,
                marker: None,
                open: false,
            },
        ),
        recorded_entry(context),
        // Each key is the mark as the panels draw it.
        entry(
            "start",
            mark(START_RING.0 + START_RING.1 / 2.0, |svg| {
                start_mark(svg, 0.0, 0.0)
            }),
        ),
        entry(
            &if context.animated {
                at_end("final design")
            } else {
                "final design".into()
            },
            mark(FINAL_DIAMOND.0 * 1.253 + FINAL_DIAMOND.1 / 2.0, |svg| {
                final_mark(svg, 0.0, 0.0)
            }),
        ),
    ];
    if population {
        entries.push(entry(
            "final population",
            mark(3.45, |svg| population_mark(svg, 0.0, 0.0)),
        ));
    }
    if !context.earlier_populations().is_empty() {
        entries.push(entry(
            "earlier populations",
            mark(1.6, |svg| earlier_mark(svg, 0.0, 0.0)),
        ));
    }
    if context.bounds_outline {
        entries.push(entry(
            "design bounds",
            Handle::Outline {
                color: BOUNDS_OUTLINE_COLOR,
                width: 0.8,
                dashed: false,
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
                open: false,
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

/// Place of a pair panel in the triangle layout.
#[derive(Clone, Copy)]
struct TriangleCell {
    /// The panel is in the bottom row, which shows the horizontal tick labels and axis label.
    bottom: bool,
    /// The panel is in the first column, which shows the vertical tick labels and axis label.
    left: bool,
    /// Common left margin in pixels that aligns the axes of the matrix.
    gutter: f64,
    /// Common data-area height in pixels (that of the bottom row), or `None` to measure it.
    data_height: Option<f64>,
}

/// Canvas of a pair panel, its horizontal and vertical axes, and the bounds outline of the pair.
type PairCanvas = (Canvas, Axis, Axis, Option<[[f64; 2]; 2]>);

/// Frame inputs of a panel: the panel and axes options, the horizontal and vertical axes, and
/// the decor.
type PanelFrame = (FigureOptions, AxesOptions, Axis, Axis, Decor);

/// Return the frame inputs of one pair panel and the bounds outline of the pair. `entries` and
/// `note` are the legend of a panel with a legend; `outer` places the panel in the triangle
/// layout.
fn pair_frame(
    context: &Context<'_, '_>,
    pair: [usize; 2],
    entries: Vec<LegendEntry>,
    note: Option<String>,
    outer: Option<TriangleCell>,
) -> Result<(PanelFrame, Option<[[f64; 2]; 2]>)> {
    let [a, b] = pair;
    let (x, y, outline, equal) = pair_axes(context, pair)?;
    let (bottom, left) = outer.map_or((true, true), |cell| (cell.bottom, cell.left));
    let labels = (
        if bottom {
            context.names[a].as_str()
        } else {
            ""
        },
        if left { context.names[b].as_str() } else { "" },
    );
    let (panel, panel_axes) = panel_options(
        context.figure,
        (context.figure.width, context.figure.height),
        labels,
        (Some((x.low, x.high)), Some((y.low, y.high))),
    );
    let decor = Decor {
        legend: entries,
        equal_aspect: equal,
        note: note.unwrap_or_default(),
        items: "records",
        // The figure writes one count note for all panels.
        count_note: crate::frame::CountNote::InFigure,
        // Inner panels of the triangle share the tick labels of the bottom row and the left
        // column, as they share the axis labels.
        x_tick_labels: bottom,
        y_tick_labels: left,
        reserve_x_label: outer.is_some(),
        left_margin: outer.map(|cell| cell.gutter),
        max_data_height: outer.and_then(|cell| cell.data_height),
        ..Decor::default()
    };
    Ok(((panel, panel_axes, x, y, decor), outline))
}

/// Lay out the frame of one pair panel and return its canvas with the axes and the bounds
/// outline of the pair. The inputs are those of [`pair_frame`].
fn pair_canvas(
    context: &Context<'_, '_>,
    pair: [usize; 2],
    entries: Vec<LegendEntry>,
    note: Option<String>,
    outer: Option<TriangleCell>,
) -> Result<PairCanvas> {
    let ((panel, panel_axes, x, y, decor), outline) =
        pair_frame(context, pair, entries, note, outer)?;
    // Outside the triangle, the legend sits directly above the square plot, and the caller aligns
    // the panel at the bottom of its cell.
    let canvas = if outer.is_some() {
        Canvas::new(&panel, &panel_axes, x, y, &decor)?
    } else {
        fitted_canvas(&panel, &panel_axes, x, y, decor)?
    };
    Ok((canvas, x, y, outline))
}

/// Draw one pair panel. `legend` holds the entries and title of a panel with a legend; `outer`
/// places the panel in the triangle layout.
fn pair_panel(
    context: &Context<'_, '_>,
    pair: [usize; 2],
    legend: Option<(Vec<LegendEntry>, Option<String>)>,
    outer: Option<TriangleCell>,
) -> Result<SvgPlot> {
    let data = context.data;
    let rows = data.path.nrows();
    let [a, b] = pair;
    let columns = [data.path.column(a).to_vec(), data.path.column(b).to_vec()];
    let names_unavailable = legend.is_some() && context.unavailable;
    let (entries, note) = legend.unwrap_or_default();
    let (mut canvas, x, y, outline) = pair_canvas(context, pair, entries, note, outer)?;
    let own = data.contours.iter().find(|c| c.pair() == pair);
    if names_unavailable {
        draw_unavailable_pattern(&mut canvas, own);
    }
    if let Some(contour) = own {
        contour.draw(&mut canvas, 1.0);
    }
    if let Some(outline) = outline {
        draw_bounds_outline(&mut canvas, outline);
    }
    let (mut plotted, mut skipped) = (0usize, 0usize);
    // The earlier populations lie under the path in the light grey of de-emphasized data, so the
    // spread of the first populations and its contraction show without hiding the path.
    let earlier = context.earlier_populations();
    if !earlier.is_empty() {
        let mut marks = String::new();
        for member in earlier.iter().flat_map(|population| population.rows()) {
            let (u, v) = (member[a], member[b]);
            if u.is_finite() && v.is_finite() {
                let (px, py) = canvas.point(u, v);
                earlier_mark(&mut marks, px, py);
                plotted += 1;
            } else {
                skipped += 1;
            }
        }
        group(&mut canvas.svg, "earlier-populations", &marks);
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
    // A white casing under the path keeps it apart from the contour bands and lines, also where the
    // small pair panels of the triangle draw it over dense levels.
    let width = if dense {
        canvas.text.dense_line_width()
    } else {
        canvas.text.line_width()
    };
    let mut line = String::new();
    write!(
        line,
        "<path d=\"{path}\" stroke=\"#ffffff\" stroke-width=\"{}\" stroke-opacity=\"0.9\" fill=\"none\" stroke-linejoin=\"round\"/><path d=\"{path}\" stroke=\"{}\" stroke-width=\"{width}\" fill=\"none\" stroke-linejoin=\"round\"/>",
        width + 2.5,
        hex(BLUE),
    )
    .unwrap();
    group(&mut canvas.svg, "design-path", &line);
    plotted += k + 1;
    // The open population circles lie above the path and its casing, so the casing does not cut
    // them; the recorded designs and the end markers lie above both.
    if let Some(population) = context.population() {
        let mut marks = String::new();
        for member in population.rows() {
            let (u, v) = (member[a], member[b]);
            if u.is_finite() && v.is_finite() {
                let (px, py) = canvas.point(u, v);
                population_mark(&mut marks, px, py);
                plotted += 1;
            } else {
                skipped += 1;
            }
        }
        group(&mut canvas.svg, "final-population", &marks);
    }
    // The start lies below the recorded designs, so the first (lightest) one shows inside it.
    let mut marks = String::new();
    start_mark(&mut marks, points[0].0, points[0].1);
    group(&mut canvas.svg, "start", &marks);
    let mut marks = String::new();
    for &row in context.marked.iter().filter(|&&row| row <= k) {
        let (px, py) = points[row];
        recorded_mark(&mut marks, px, py, order_color(row, rows));
    }
    group(&mut canvas.svg, "recorded-design", &marks);
    if k + 1 == rows {
        let mut marks = String::new();
        final_mark(&mut marks, points[k].0, points[k].1);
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
            None,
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

/// Return the frame inputs of the objective panel of `size` pixels with its legend entries and
/// title.
fn objective_frame(
    context: &Context<'_, '_>,
    size: (u32, u32),
    legend: Option<(Vec<LegendEntry>, Option<String>)>,
) -> PanelFrame {
    let line = context.options.line_type.line();
    let (x_scale, y_scale) = context.scales;
    let iterations: Vec<f64> = context.data.iterations.iter().map(|&i| i as f64).collect();
    let x = Axis::from_scaled_values(iterations.iter().copied(), None, x_scale).padded(0.04);
    // Vertical limits use the rows that the iteration axis can place; a stem starts at zero.
    let placed = iterations
        .iter()
        .zip(context.data.objective)
        .filter(|(i, _)| x_scale.scaled(**i).is_some())
        .map(|(_, &v)| v);
    let zero = (line == HistoryLine::Stem).then_some(0.0);
    let y = Axis::from_scaled_values(placed.chain(zero), None, y_scale).padded(0.04);
    let (panel, mut panel_axes) = panel_options(
        context.figure,
        size,
        ("iteration", "objective"),
        (None, None),
    );
    panel_axes.x_scale = x_scale;
    panel_axes.y_scale = y_scale;
    panel_axes.x_limits = Some((x_scale.unscaled(x.low), x_scale.unscaled(x.high)));
    panel_axes.y_limits = Some((y_scale.unscaled(y.low), y_scale.unscaled(y.high)));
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
        // The figure writes one count note for all panels.
        count_note: crate::frame::CountNote::InFigure,
        axis_scales: true,
        ..Decor::default()
    };
    (panel, panel_axes, x, y, decor)
}

/// Height in pixels of the probe panel that measures the bands of a panel; no band reaches it.
const PROBE_HEIGHT: u32 = 8192;

/// Return the height in pixels of the bands of a panel (note, legend, and axes): the panel height
/// without the room for its data area.
///
/// The bands depend on the panel width, not on its height, so one tall probe panel measures
/// them.
fn band_height((panel, axes, x, y, decor): &PanelFrame) -> Result<f64> {
    let probe = FigureOptions {
        height: PROBE_HEIGHT,
        ..panel.clone()
    };
    let canvas = Canvas::new(&probe, axes, *x, *y, decor)?;
    Ok(f64::from(PROBE_HEIGHT) - canvas.room_height)
}

/// Return the lowest grid cell height in pixels at which the panels with a legend keep the
/// smallest data room ([`MIN_DATA_ROOM`]) in the static view and in every frame.
///
/// The first pair panel holds `pair` with the pair legend below the `background` title; the
/// objective panel spans `objective_columns` cells. A frame adds entries ("current design") and
/// longer texts ("final design (at end)"), so its legend can need more rows than the static one.
fn legend_cell_height(
    context: &Context<'_, '_>,
    pair: [usize; 2],
    background: &Option<String>,
    objective_columns: usize,
) -> Result<u32> {
    let mut bands = 0.0f64;
    for animated in [false, true] {
        let context = Context {
            animated,
            ..context.clone()
        };
        let legend = context.options.include_legend;
        let entries = if legend {
            pair_entries(&context)
        } else {
            Vec::new()
        };
        let note = if legend { background.clone() } else { None };
        let (pair_panel, _) = pair_frame(&context, pair, entries, note, None)?;
        let size = (
            context.figure.width * objective_columns as u32,
            context.figure.height,
        );
        let objective = objective_frame(&context, size, objective_legend(&context, None));
        bands = bands
            .max(band_height(&pair_panel)?)
            .max(band_height(&objective)?);
    }
    Ok((bands + MIN_DATA_ROOM).ceil() as u32)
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
    let line = context.options.line_type.line();
    let y_scale = context.scales.1;
    let iterations: Vec<f64> = data.iterations.iter().map(|&i| i as f64).collect();
    let (panel, panel_axes, x, y, decor) = objective_frame(context, size, legend);
    let mut canvas = Canvas::new(&panel, &panel_axes, x, y, &decor)?;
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
    let width = if rows > DENSE_POINTS {
        canvas.text.dense_line_width()
    } else {
        canvas.text.line_width()
    };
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
            recorded_mark(&mut marks, px, py, order_color(row, rows));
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
