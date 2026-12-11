//! Population progress view.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    Captions, PairLimits, Placed, check_records, compose, draw_bounds_outline,
    draw_unavailable_pattern, entry, footer_band, group, pair_panel_limits, panel_options,
    shown_frame, title_band, title_note_size, unavailable_entry, variable_names, write_title_band,
};
use crate::diagnostic::label_check;
use crate::fonts::text_width;
use crate::frame::{
    Handle, ItemCount, LegendEntry, Omission, Shape, draw_legend, legend_columns, marker_with_edge,
    open_marker_svg,
};
use crate::landscape::ObjectiveBackground;
use crate::population_stages::{Fill, ZoomPanel, edge_glyphs_svg, marker_area, zoom_panels};
use crate::style::{BACKGROUND, BLUE, FONT_FAMILY, MEMBER_EDGE_COLOR, TEXT};
use crate::{Axis, Canvas, Decor, FigureOptions, Result, SvgPlot, escape, invalid};
use ndarray::{ArrayView1, ArrayView2};
use std::fmt::Write;

/// Number of variables of the population matrix without a selection: the view shows the first
/// `POPULATION_MATRIX_VARIABLES` design variables.
pub const POPULATION_MATRIX_VARIABLES: usize = 6;

/// Largest number of selected variables of one figure: 11 variables give 55 pair panels, and a
/// figure holds at most 64 drawn panels.
const MAX_SELECTED_VARIABLES: usize = 11;

/// Return the zero-based `[across, up]` variable pairs of the lower-triangle population matrix, in
/// panel order.
///
/// `dimension` is at least 2. `selected_variables` lists zero-based variables in display order: at
/// least two distinct entries below `dimension`. `None` selects the first
/// `min(dimension, POPULATION_MATRIX_VARIABLES)` variables. With `k` shown variables
/// `s_0, ..., s_{k-1}`, the panel in matrix cell `[i - 1, j]` (`1 <= i < k`, `0 <= j < i`,
/// row-major order) plots `s_j` across and `s_i` up. So each matrix column shares one variable
/// across and each row one variable up. Each unordered pair shows once, because the swapped panel
/// would repeat the same designs.
///
/// This function has no panel bound: it returns all `k (k - 1) / 2` pairs.
/// [`population_progress_svg`] rejects more than 11 variables before it stores a pair.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput) when `dimension` is
/// below 2, or when the selection does not hold at least two distinct entries below `dimension`.
pub fn population_matrix_pairs(
    dimension: usize,
    selected_variables: Option<&[usize]>,
) -> Result<Vec<[usize; 2]>> {
    let variables = matrix_variables(dimension, selected_variables)?;
    Ok(matrix_pairs(&variables))
}

/// Return the shown variables of the population matrix after the checks of
/// [`population_matrix_pairs`], with the same errors.
fn matrix_variables(dimension: usize, selected_variables: Option<&[usize]>) -> Result<Vec<usize>> {
    if dimension < 2 {
        return Err(invalid(
            "population matrix needs at least two design variables",
        ));
    }
    let Some(selection) = selected_variables else {
        return Ok((0..dimension.min(POPULATION_MATRIX_VARIABLES)).collect());
    };
    let mut sorted = selection.to_vec();
    sorted.sort_unstable();
    if sorted.len() < 2
        || sorted.windows(2).any(|pair| pair[0] == pair[1])
        || sorted.last().is_some_and(|&largest| largest >= dimension)
    {
        return Err(invalid(
            "selected_variables must contain at least two distinct zero-based variable indices below the problem dimension",
        ));
    }
    Ok(selection.to_vec())
}

/// Return the pairs of the lower-triangle matrix of the shown variables, in panel order.
fn matrix_pairs(variables: &[usize]) -> Vec<[usize; 2]> {
    matrix_cells(variables.len())
        .map(|[row, column]| [variables[column], variables[row + 1]])
        .collect()
}

/// Return the zero-based matrix cells `[i - 1, j]`, `1 <= i < k`, `0 <= j < i`, of `k` shown
/// variables in row-major order, the panel order of [`matrix_pairs`].
fn matrix_cells(k: usize) -> impl Iterator<Item = [usize; 2]> {
    (1..k).flat_map(|i| (0..i).map(move |j| [i - 1, j]))
}

/// Return the title note of a matrix of `shown` of `dimension` variables: empty when every variable
/// is shown (in any order), ", first {k} of {n} variables" for the default selection above the
/// matrix cap, and ", {k} of {n} variables" for a selection.
fn title_note(dimension: usize, shown: usize, selected: bool) -> String {
    if shown == dimension {
        String::new()
    } else if selected {
        format!(", {shown} of {dimension} variables")
    } else {
        format!(", first {shown} of {dimension} variables")
    }
}

/// One retained generation of a population method: the population it started from and the
/// population it produced, one design per row.
#[derive(Clone, Debug)]
pub struct PopulationFrame<'a> {
    /// One-based generation number, used in the title.
    pub iteration: usize,
    /// Population that the generation started from: the starting population of the record, else
    /// the initial population for iteration 1, else the population of the preceding record when
    /// its iteration is one less.
    pub current: ArrayView2<'a, f64>,
    /// Population that the generation produced.
    pub next: ArrayView2<'a, f64>,
}

/// Retained generations, initial population, and bounds of one population run.
#[derive(Clone, Debug)]
pub struct PopulationProgressData<'a> {
    /// Generations in history order; at least one. Each population has one column per design
    /// variable. A member with a nonfinite coordinate in a pair is omitted from that panel and
    /// counted as skipped.
    pub frames: &'a [PopulationFrame<'a>],
    /// Initial population: at least one finite design row, one column per design variable. Its row
    /// count sets the marker area, and it takes part in the observed limits.
    pub initial_population: ArrayView2<'a, f64>,
    /// Lower bounds, one per design variable (at least two); `-inf` allowed.
    pub lower: ArrayView1<'a, f64>,
    /// Upper bounds, one per design variable; `+inf` allowed.
    pub upper: ArrayView1<'a, f64>,
    /// Method name in the title, for example "Differential evolution", "Genetic algorithm",
    /// "Particle swarm", or "Population".
    pub method: &'a str,
    /// Objective background of a two-variable problem, in the orientation of the shown panel:
    /// a grid of coordinates (0, 1), or (1, 0) for `selected_variables = [1, 0]`.
    pub contour: Option<&'a ObjectiveBackground>,
}

impl PopulationProgressData<'_> {
    /// Return the number of animation frames: one per retained generation.
    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }
}

/// Variable selection, names, legend, and axis options of [`population_progress_svg`].
#[derive(Clone, Debug)]
pub struct PopulationProgressOptions {
    /// Zero-based variables of the matrix in display order: at least two distinct entries below
    /// the dimension, and at most 11 (55 panels). Default: `None`, which shows the first
    /// [`POPULATION_MATRIX_VARIABLES`] variables.
    pub selected_variables: Option<Vec<usize>>,
    /// One name per design variable. Default: `None`, which writes "x1", "x2", and so on.
    pub variable_names: Option<Vec<String>>,
    /// Draw the legend above the first panel. Default: `true`.
    pub include_legend: bool,
    /// Limit the axes to the design limits with a 3 % margin (`true`) or to the observed
    /// populations with a 5 % margin (`false`). Default: `true`.
    pub use_design_space_as_axis_limits: bool,
}

impl Default for PopulationProgressOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            selected_variables: None,
            variable_names: None,
            include_legend: true,
            use_design_space_as_axis_limits: true,
        }
    }
}

impl PopulationProgressOptions {
    /// Check the names. [`population_matrix_pairs`] checks the selection.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput) when a name is too
    /// long or holds characters that XML forbids.
    pub fn validate(&self) -> Result<()> {
        for name in self.variable_names.iter().flatten() {
            label_check(name)?;
        }
        Ok(())
    }
}

/// One pair panel before drawing: its pair, cell, axes, and the zoom result.
struct PanelPlan {
    /// Zero-based `[across, up]` variables.
    pair: [usize; 2],
    /// Zero-based matrix cell `[row, column]`.
    cell: [usize; 2],
    /// Horizontal limits in data units.
    x: (f64, f64),
    /// Vertical limits in data units.
    y: (f64, f64),
    /// One screen scale on both axes.
    equal: bool,
    /// Finite outline of the bounds, when all four are finite and the design space sets the axes.
    outline: Option<[[f64; 2]; 2]>,
    /// Members outside a zoom window of the static view; each gets an edge glyph.
    outside: Vec<[f64; 2]>,
}

/// Draw the current and next population of one retained generation in every shown coordinate pair.
///
/// A generation of a population method replaces the current population by the next one, so the
/// panels show where the method placed its new designs relative to the old ones. A pair panel is a
/// projection: members that coincide in one pair can differ in other variables. The contour of a
/// two-variable problem is the whole landscape; build it with [`crate::objective_landscape`],
/// [`crate::LandscapeGrid::quantile_levels`], and [`crate::LandscapeGrid::background`], in the
/// orientation of the shown panel.
///
/// `frame: None` draws the static view of the last generation; `frame: Some(k)` draws generation
/// `k`. `figure.height` sets the height of one panel cell; a matrix of `m > 2` rows scales
/// `figure.width` and `figure.height` by `2.5 / m` (to at least 200 pixels), so it stays about 2.5
/// cells tall and its text stays legible when the figure is fit to a screen. The cell width follows the panels: a
/// panel with one screen scale needs its margins and its data area only. The figure then takes the
/// nearest figure shape whose cells hold that width, and the free width is split on both sides of
/// each data area. `figure.width` is the cell width when a panel has no one screen scale.
/// `figure.max_points` bounds the drawn members, and a nonempty `figure.title` replaces the
/// generated title. Each panel names and limits its own axes. The [crate docs](crate) state the
/// rules that all progress views share.
///
/// # Panels
///
/// The pairs come from [`population_matrix_pairs`]. Two shown variables give one panel; `k > 2`
/// give the lower triangle of a `(k - 1)` by `(k - 1)` matrix, with axis labels and tick labels on
/// the bottom row and the left column only. All data areas of a matrix have one size, so its rows
/// and columns share one grid. Each panel draws the objective background (grey bands at half
/// opacity under thin lines, explained by the note "shaded bands: objective contours, lighter =
/// lower objective" below the title), the "current population" (open grey circles
/// of area `a`), and the "next population" (filled blue circles of area `0.8 a`). The area `a` is
/// 30 square points for up to 40 initial members, else `max(8, 30 sqrt(40 / count))`. One legend
/// lists both populations, and "objective unavailable" when the contour hatches omitted cells: above
/// the panel of two variables, or in the cell right of the top panel of a matrix. The title reads "{method},
/// iteration {i}, population size {m}", followed by ", first {k} of {n} variables" for the default
/// selection of a larger problem or ", {k} of {n} variables" for a partial selection. It wraps at
/// spaces to the figure width. Every frame of an animation reserves the most title lines of any
/// frame, so the frames keep one size.
///
/// # Axes
///
/// With design-space limits, each variable has its design limits widened by 3 %, a thin outline at
/// four finite bounds, and one screen scale for spans within a factor of four. An infinite bound
/// takes the range of the observed populations, which are the initial and every next population.
/// Every frame keeps these limits. The static view zooms each variable whose central designs (the
/// shown members without the `floor(0.01 n)` smallest and largest of `n` values) span at most one
/// third and at least `1e-5` of its display range, to 1.2 times that span, with the equal-scale
/// rule of the stage views. It marks
/// each member outside a zoom window with an edge triangle in the drawing of its marker and adds
/// the title line "axes zoomed to the designs in {names} (not the bounds)", with the line "{m}
/// markers outside the views: triangles at the edges, in the marker color" when `m > 0`. Such a static
/// view is taller than the frames by its caption lines.
///
/// # Counts
///
/// Each panel counts its drawn members; a member with a nonfinite coordinate of the pair is counted
/// as skipped. Contours and edge triangles add no count. When a panel skips a member, the figure
/// writes one note below the panels. It counts each member of the current and next populations
/// once, as omitted when it has a nonfinite coordinate of a shown variable.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`](crate::DesignOptError::InvalidInput), in this order, when:
/// - `figure` fails [`FigureOptions::validate`];
/// - `options` fail [`PopulationProgressOptions::validate`];
/// - the selection has more than 11 variables (checked before any data is read);
/// - the selection fails [`population_matrix_pairs`];
/// - there is no generation, or the bounds have another length, a NaN, or `lower > upper`;
/// - the initial population has no row, another width, or a nonfinite value, or another
///   population has another width;
/// - a background is given without two variables, or its grid coordinates are not those of the
///   shown panel;
/// - the names list has the wrong length;
/// - the drawn members exceed `figure.max_points`;
/// - `frame` is not below the generation count.
pub fn population_progress_svg(
    data: &PopulationProgressData<'_>,
    frame: Option<usize>,
    options: &PopulationProgressOptions,
    figure: &FigureOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    options.validate()?;
    // The panel bound needs only the selection length, so a large selection costs no work.
    if let Some(selection) = &options.selected_variables
        && selection.len() > MAX_SELECTED_VARIABLES
    {
        let k = selection.len() as u128;
        return Err(invalid(&format!(
            "population matrix of {k} variables needs {} panels; select at most {MAX_SELECTED_VARIABLES} variables",
            k * (k - 1) / 2
        )));
    }
    let dimension = data.lower.len();
    let variables = matrix_variables(dimension, options.selected_variables.as_deref())?;
    validate(
        data,
        dimension,
        (variables.len() == 2).then(|| [variables[0], variables[1]]),
    )?;
    // Default names carry subscript digits (`x₁`), as in the stage views.
    let names = match options.variable_names.as_deref() {
        None => (1..=dimension)
            .map(|k| crate::default_name("x", k))
            .collect(),
        given => variable_names(dimension, given, "variable_names")?,
    };
    let panel_count = variables.len() * (variables.len() - 1) / 2;
    let members = data
        .frames
        .iter()
        .map(|f| f.current.nrows() + f.next.nrows())
        .max()
        .unwrap_or(0);
    check_records(panel_count.saturating_mul(members), figure.max_points)?;
    let k = shown_frame(frame, data.frame_count())?;
    let shown = &data.frames[k];
    let note = title_note(
        dimension,
        variables.len(),
        options.selected_variables.is_some(),
    );
    let frame_title = |frame: &PopulationFrame<'_>| {
        if figure.title.is_empty() {
            format!(
                "{}, iteration {}, population size {}{note}",
                data.method,
                frame.iteration,
                frame.next.nrows()
            )
        } else {
            figure.title.clone()
        }
    };
    let matrix = variables.len() - 1;
    // A large matrix keeps about the height of 2.5 cells, so its tick labels stay legible when the
    // figure is fit to a screen.
    let shrunk;
    let figure = if matrix > 2 {
        let scale = |size: u32| ((f64::from(size) * 2.5 / matrix as f64).round() as u32).max(200);
        shrunk = FigureOptions {
            width: scale(figure.width),
            height: scale(figure.height),
            ..figure.clone()
        };
        &shrunk
    } else {
        figure
    };
    let mut plans = panel_plans(data, &variables, dimension, options)?;
    let zoom_caption = frame
        .is_none()
        .then(|| zoom(&mut plans, shown, dimension, &names))
        .flatten();
    // The zoom caption breaks into lines that fit `width` pixels, less 24 pixels of margin.
    let caption_lines = |width: f64| {
        // Each sentence of the caption starts its own line.
        zoom_caption.as_deref().map_or_else(Vec::new, |caption| {
            caption
                .split('\n')
                .flat_map(|line| {
                    wrap_line(
                        line,
                        width - 24.0,
                        title_note_size(figure.text()),
                        figure.text(),
                    )
                })
                .collect()
        })
    };
    let area = marker_area(data.initial_population.nrows());
    let radii = (
        0.5 * area.sqrt() * 4.0 / 3.0,
        0.5 * (0.8 * area).sqrt() * 4.0 / 3.0,
    );
    let contour = data.contour.filter(|_| dimension == 2);
    // The reader learns what the bands are from a footnote, without a legend entry for each level.
    let footnotes: Vec<String> = contour
        .map(|_| CONTOUR_NOTE.to_string())
        .into_iter()
        .collect();
    let counts = [member_count(shown, &variables, panel_count > 1)];
    let bound = [data
        .frames
        .iter()
        .map(|frame| member_count(frame, &variables, panel_count > 1))
        .reduce(ItemCount::max)
        .expect("validated: at least one generation")];
    let unavailable = contour.is_some_and(|c| !c.lines().omitted_cells.is_empty());
    let text = figure.text();
    // The title breaks into lines that fit `width` pixels, less 24 pixels of margin, at the title
    // size. An animation frame holds room for the most title lines of any frame, so every frame
    // keeps one size.
    let title_lines = |width: f64| {
        let wrap = |frame: &PopulationFrame<'_>| {
            wrap_line(&frame_title(frame), width - 24.0, text.title, text)
        };
        let mut lines = wrap(shown);
        if frame.is_some() {
            let reserved = data.frames.iter().map(|f| wrap(f).len()).max().unwrap_or(0);
            lines.resize(lines.len().max(reserved), String::new());
        }
        lines
    };
    let mut legend = Vec::new();
    if options.include_legend {
        legend.push(entry(
            "current population",
            Handle::OpenMarker {
                color: MEMBER_EDGE_COLOR,
                shape: Shape::Circle,
                width: 1.33,
                radius: None,
            },
        ));
        legend.push(entry(
            "next population",
            Handle::Marker {
                color: BLUE,
                shape: Shape::Circle,
            },
        ));
        if unavailable {
            legend.push(unavailable_entry());
        }
    }
    // One left margin for every panel of a matrix aligns its vertical axes: the margin of
    // `Canvas::new` with the widest tick labels (at the tick-label size) and the band of the
    // vertical label (the label size plus 10 pixels).
    let gutter = (matrix > 1).then(|| {
        plans
            .iter()
            .map(|plan| {
                crate::frame::Ticks::new(
                    Axis {
                        low: plan.y.0,
                        high: plan.y.1,
                    },
                    6,
                    false,
                )
                .max_width(text.axes)
            })
            .fold(0.0, f64::max)
            + 14.0
            + (text.label + 10.0)
            + 10.0
    });
    // A matrix shows its legend in the empty upper triangle, so every panel has the same band
    // above its data area. Panels above the bottom row have no horizontal tick labels and no
    // axis label, so they are lower by that band: every data area then has one height, and with
    // one screen scale also one width, so the rows and columns of the matrix share one grid.
    let lower_by = if matrix > 1 {
        text.axes + 6.0 + text.label + 10.0
    } else {
        0.0
    };
    let draw = |plan: &PanelPlan, index: usize, cell: (u32, u32)| -> Result<(SvgPlot, f64, f64)> {
        let bottom = plan.cell[0] + 1 == matrix;
        let height = if bottom || matrix == 1 {
            cell.1
        } else {
            (f64::from(cell.1) - lower_by).round() as u32
        };
        let legend_panel = matrix == 1 && index == 0;
        PanelDraw {
            plan,
            legend: if legend_panel {
                legend.clone()
            } else {
                Vec::new()
            },
            names_unavailable: unavailable && legend_panel,
            names: &names,
            shown,
            contour,
            radii,
            outer: gutter.map(|margin| (bottom, plan.cell[1] == 0, margin)),
        }
        .draw(figure, (cell.0, height))
    };
    if matrix > 1 {
        let caption = caption_lines(figure.width as f64 * matrix as f64);
        return compose_matrix(
            &title_lines,
            Captions {
                notes: &caption,
                footnotes: &footnotes,
                counts: &counts,
                bound: &bound,
                key: None,
            },
            text,
            (figure.height, lower_by),
            gutter.unwrap_or(0.0),
            &plans,
            &|plan: &PanelPlan, index: usize, cell: (u32, u32)| draw(plan, index, cell),
            (!legend.is_empty()).then_some((legend.as_slice(), radii.0)),
        );
    }
    // The cell width follows the panel: a panel with one screen scale needs only its margins and
    // its data area. The figure then takes the nearest figure shape by its width; the cell height
    // stays, so one data height holds in every figure of the same cell height.
    let probe = plans
        .iter()
        .enumerate()
        .find(|(_, plan)| plan.cell[0] + 1 == matrix)
        .map_or(Ok(None), |(index, plan)| {
            draw(plan, index, (figure.width, figure.height)).map(Some)
        })?;
    let needed = match (probe, plans.iter().all(|plan| plan.equal)) {
        (Some((_, left, width)), true) => {
            (2.0 * left + 2.0 * width + 48.0 - f64::from(figure.width)).ceil()
        }
        _ => f64::from(figure.width),
    };
    // The nearest shape below gives the cell at least the needed width, so a caption and a title
    // that fit the smaller of the requested and the needed width fit the figure.
    let caption = caption_lines(needed.min(f64::from(figure.width)));
    let title = title_lines(needed.min(f64::from(figure.width)));
    // The nearest shape whose cells hold the needed width wins, so the data areas keep their
    // size; the free width is split on both sides of each data area.
    // The footnotes wrap at the figure width, which is known only from the shape: the band is
    // estimated at the cell width of the request.
    let footnote_lines: usize = footnotes
        .iter()
        .map(|f| {
            crate::panels::count_lines(f, f64::from(figure.width), title_note_size(text)).len()
        })
        .sum();
    let figure_height = title_band(text, title.len(), caption.len())
        + footer_band(footnote_lines, 1, text)
        + f64::from(figure.height) * matrix as f64;
    let natural = (needed * matrix as f64 / figure_height).ln();
    let nearest = |wide_enough: bool| {
        crate::style::FigureShape::ALL
            .into_iter()
            .map(crate::style::FigureShape::ratio)
            .filter(|ratio| !wide_enough || figure_height * ratio / matrix as f64 >= needed)
            .min_by(|a, b| {
                (a.ln() - natural)
                    .abs()
                    .total_cmp(&(b.ln() - natural).abs())
            })
    };
    let ratio = nearest(true).or_else(|| nearest(false)).unwrap_or(1.0);
    let cell = (
        ((figure_height * ratio / matrix as f64).floor() as u32).max(200),
        figure.height,
    );
    let mut panels = Vec::with_capacity(plans.len() + 1);
    for (index, plan) in plans.iter().enumerate() {
        let (drawn, _, _) = draw(plan, index, cell)?;
        panels.push(Placed {
            plot: drawn,
            row: plan.cell[0],
            column: plan.cell[1],
        });
    }
    let captions = Captions {
        notes: &caption,
        footnotes: &footnotes,
        counts: &counts,
        bound: &bound,
        key: None,
    };
    compose(&title, captions, text, cell, matrix, matrix, panels)
}

/// Return the count of the members of the current and next populations of `frame`, for the
/// count note of the figure. A panel omits a member with a nonfinite coordinate of its pair, so a
/// member counts as omitted when a coordinate of the shown `variables` is not finite. `shared`:
/// the figure has several panels.
fn member_count(frame: &PopulationFrame<'_>, variables: &[usize], shared: bool) -> ItemCount {
    let reasons: Vec<Option<Omission>> = frame
        .current
        .rows()
        .into_iter()
        .chain(frame.next.rows())
        .map(|member| {
            let finite = variables.iter().all(|&v| member[v].is_finite());
            (!finite).then_some(Omission::Nonfinite)
        })
        .collect();
    ItemCount::of("current and next members", &reasons, shared)
}

/// Note below the title of a view with an objective landscape: what the bands mean.
const CONTOUR_NOTE: &str = "shaded bands: objective contours, lighter = lower objective";

/// Left margin in pixels of a matrix panel right of the left column, which has no tick labels and
/// no axis label: room for the tick marks and a gap to the panel on its left.
const MATRIX_INNER_MARGIN: f64 = 22.0;

/// Draws one matrix panel in a cell; returns it with the left edge and width of its data area.
type CellDraw<'a> = dyn Fn(&PanelPlan, usize, (u32, u32)) -> Result<(SvgPlot, f64, f64)> + 'a;

/// Compose a population matrix of `plans` (`matrix > 1` rows) below its title and notes.
///
/// `title` returns the title lines that fit a given figure width (an empty line reserves room, as
/// in [`compose`]); the matrix asks for the lines at its grid width, which the figure never
/// undercuts.
///
/// Each column is as wide as its panels need: the left column holds the tick labels and the
/// vertical axis labels, the other columns only [`MATRIX_INNER_MARGIN`], the data area, and the
/// 24-pixel right margin. Rows above the bottom row are lower by `lower_by` (no horizontal tick
/// labels and no axis label), so the panels stand one tick band apart. The bottom-row panel of
/// each column, drawn `cell_height` high, gives the data width of the column; the left column
/// keeps the common left margin `gutter`. `draw` draws one panel in a cell of a given size (a
/// panel above the bottom row is `lower_by` lower than its cell) and returns it with the left
/// edge and the width of its data area. The legend, when given with its marker radius, fills the
/// cell right of the top panel. The figure then takes the nearest figure shape: the grid is
/// centered in the added width or height.
#[allow(clippy::too_many_arguments)]
fn compose_matrix(
    title: &dyn Fn(f64) -> Vec<String>,
    captions: Captions<'_>,
    text: crate::FigureText,
    (cell_height, lower_by): (u32, f64),
    gutter: f64,
    plans: &[PanelPlan],
    draw: &CellDraw<'_>,
    legend: Option<(&[LegendEntry], f64)>,
) -> Result<SvgPlot> {
    let notes = captions.notes;
    let matrix = plans.iter().map(|plan| plan.cell[0]).max().unwrap_or(0) + 1;
    let probe_width = 32768u32.min(cell_height.saturating_mul(4).max(400));
    let mut widths = vec![0u32; matrix];
    for (index, plan) in plans.iter().enumerate() {
        if plan.cell[0] + 1 == matrix {
            let (_, _, data) = draw(plan, index, (probe_width, cell_height))?;
            let margin = if plan.cell[1] == 0 {
                gutter
            } else {
                MATRIX_INNER_MARGIN
            };
            // A panel narrower than 174 pixels (the 70-pixel first-pass left margin of the frame,
            // an 80-pixel data area, and the 24-pixel right margin) is refused, so small cells
            // keep that width and a wider gap.
            widths[plan.cell[1]] = (margin + data + 24.0).max(174.0).ceil() as u32;
        }
    }
    let upper = (f64::from(cell_height) - lower_by).round().max(1.0) as u32;
    let grid_width: f64 = widths.iter().map(|&w| f64::from(w)).sum();
    let footnote_lines: Vec<String> = captions
        .footnotes
        .iter()
        .flat_map(|f| crate::panels::count_lines(&escape(f), grid_width, title_note_size(text)))
        .collect();
    // The count note wraps at the grid width; the figure is at least as wide.
    let (count_text, count_lines) = captions.count_note(grid_width, title_note_size(text));
    let footer = footer_band(footnote_lines.len(), count_lines, text);
    let title = title(grid_width);
    let band = title_band(text, title.len(), notes.len());
    let grid_height = f64::from(upper) * (matrix - 1) as f64 + f64::from(cell_height) + footer;
    let natural = grid_width / (band + grid_height);
    let ratio = crate::style::FigureShape::ALL
        .into_iter()
        .map(crate::style::FigureShape::ratio)
        .min_by(|a, b| {
            (a.ln() - natural.ln())
                .abs()
                .total_cmp(&(b.ln() - natural.ln()).abs())
        })
        .unwrap_or(1.0);
    let width = grid_width.max(ratio * (band + grid_height)).round();
    let height = (band + grid_height).max(width / ratio).round();
    if width > 32768.0 || height > 32768.0 {
        return Err(invalid("progress figure exceeds 32768 pixels per side"));
    }
    let (dx, dy) = (
        ((width - grid_width) / 2.0).round(),
        ((height - band - grid_height) / 2.0).round(),
    );
    let column_x: Vec<f64> = widths
        .iter()
        .scan(dx, |x, &w| {
            let left = *x;
            *x += f64::from(w);
            Some(left)
        })
        .collect();
    let row_y = |row: usize| band + dy + f64::from(upper) * row as f64;
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/>",
        crate::figure_name(&super::accessible_title(&title, notes), || {
            "Population progress".into()
        })
    );
    write_title_band(&mut svg, &title, notes, width, text);
    let (mut plotted, mut skipped) = (0usize, 0usize);
    let mut nest = |svg: &mut String, plot: &SvgPlot, index: usize, x: f64, y: f64| -> Result<()> {
        let document = &plot.svg;
        let end = document
            .find('>')
            .ok_or_else(|| invalid("panel has no SVG root"))?;
        let root = &document[..end];
        let size = (
            crate::panels::dimension(root, "width")?,
            crate::panels::dimension(root, "height")?,
        );
        crate::panels::nest(
            svg,
            &document[end + 1..document.len() - 6],
            index,
            x,
            y,
            size,
            size,
        );
        plotted += plot.plotted;
        skipped += plot.skipped;
        Ok(())
    };
    let mut count = 0;
    for (index, plan) in plans.iter().enumerate() {
        let [row, column] = plan.cell;
        let (drawn, _, _) = draw(plan, index, (widths[column], cell_height))?;
        nest(&mut svg, &drawn, count, column_x[column], row_y(row))?;
        count += 1;
        if index == 0
            && let Some((entries, radius)) = legend
        {
            // The legend fills the cell right of the top panel, next to the first use of its
            // symbols and aligned with the data areas of the first row.
            let plot = legend_cell(
                entries,
                (widths[1], upper),
                MATRIX_INNER_MARGIN,
                radius,
                text.legend,
            );
            nest(&mut svg, &plot, count, column_x[1], row_y(0))?;
            count += 1;
        }
    }
    // The footnotes and the one count note of the figure, as `compose` writes them.
    let note_size = title_note_size(text);
    let mut footer_text = String::new();
    crate::panels::write_count_lines(
        &mut footer_text,
        &footnote_lines,
        width,
        height - count_lines as f64 * (note_size + crate::panels::COUNT_LINE_GAP),
        note_size,
    );
    crate::panels::write_count_lines(&mut footer_text, &count_text, width, height, note_size);
    if !footer_text.is_empty() {
        write!(svg, "<g font-family=\"{FONT_FAMILY}\">{footer_text}</g>").unwrap();
    }
    svg.push_str("</svg>");
    Ok(SvgPlot {
        svg: crate::coordinate_band::bound_coordinates(svg),
        plotted,
        skipped,
        hidden_back_faces: 0,
    })
}

/// Return a cell document of `cell` pixels that lists the legend `entries` in one column, from
/// `left` pixels and from the top of the data areas (26 pixels), with markers of radius `radius`.
fn legend_cell(
    entries: &[LegendEntry],
    cell: (u32, u32),
    left: f64,
    radius: f64,
    size: f64,
) -> SvgPlot {
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\"><g class=\"figure-legend\" font-family=\"{FONT_FAMILY}\" fill=\"{TEXT}\" transform=\"translate({left:.1},0)\">",
        cell.0, cell.1
    );
    // `draw_legend` centers the grid in its width; a width equal to the grid starts it at 0.
    let grid = legend_columns(entries, 1, size);
    draw_legend(
        &mut svg,
        entries,
        &grid,
        grid.width,
        26.0,
        Some((radius, 1.0)),
        size,
    );
    svg.push_str("</g></svg>");
    SvgPlot {
        svg,
        plotted: 0,
        skipped: 0,
        hidden_back_faces: 0,
    }
}

/// Check the data of the population view against `dimension`, the number of bounds.
fn validate(
    data: &PopulationProgressData<'_>,
    dimension: usize,
    options_pair: Option<[usize; 2]>,
) -> Result<()> {
    if data.frames.is_empty() {
        return Err(invalid("population progress needs at least one frame"));
    }
    if data.upper.len() != dimension
        || data
            .lower
            .iter()
            .zip(data.upper.iter())
            .any(|(l, u)| l.is_nan() || u.is_nan() || l > u)
    {
        return Err(invalid(
            "lower and upper bounds must have one value per design variable and satisfy lower <= upper",
        ));
    }
    let initial = data.initial_population;
    if initial.nrows() == 0
        || initial.ncols() != dimension
        || initial.iter().any(|v| !v.is_finite())
    {
        return Err(invalid(
            "initial_population needs at least one finite design row with one column per design variable",
        ));
    }
    if data
        .frames
        .iter()
        .any(|f| f.current.ncols() != dimension || f.next.ncols() != dimension)
    {
        return Err(invalid(
            "population frames need one column per design variable in current and next",
        ));
    }
    label_check(data.method)?;
    if let Some(contour) = data.contour {
        if dimension != 2 {
            return Err(invalid("a contour background needs a two-variable problem"));
        }
        // The background follows the orientation of the shown panel.
        let shown = options_pair.unwrap_or([0, 1]);
        if contour.pair() != shown {
            return Err(invalid(
                "the objective background needs the grid coordinates of the shown panel: (0, 1), or (1, 0) for selected_variables [1, 0]",
            ));
        }
    }
    Ok(())
}

/// Return the finite values of column `v` of the observed populations: the initial population and
/// every next population.
fn observed(data: &PopulationProgressData<'_>, v: usize) -> Vec<f64> {
    std::iter::once(data.initial_population)
        .chain(data.frames.iter().map(|f| f.next))
        .flat_map(|population| population.column(v).to_vec())
        .filter(|x| x.is_finite())
        .collect()
}

/// Return the plan of every pair panel of the `variables` matrix: its cell and its axes from the
/// whole record, so every frame keeps them.
///
/// With design-space limits, an infinite bound takes the range of the observed populations.
fn panel_plans(
    data: &PopulationProgressData<'_>,
    variables: &[usize],
    dimension: usize,
    options: &PopulationProgressOptions,
) -> Result<Vec<PanelPlan>> {
    let pairs = matrix_pairs(variables);
    let mut histories: Vec<Option<Vec<f64>>> = vec![None; dimension];
    let mut plans = Vec::with_capacity(pairs.len());
    for (pair, cell) in pairs.into_iter().zip(matrix_cells(variables.len())) {
        let [a, b] = pair;
        for v in [a, b] {
            if histories[v].is_none() {
                histories[v] = Some(observed(data, v));
            }
        }
        let history = |v: usize| histories[v].as_deref().unwrap_or_default();
        let plan = if options.use_design_space_as_axis_limits {
            let PairLimits {
                x,
                y,
                outline,
                equal,
            } = pair_panel_limits(
                pair,
                [data.lower[a], data.lower[b]],
                [data.upper[a], data.upper[b]],
                [history(a), history(b)],
            )?;
            PanelPlan {
                pair,
                cell,
                x,
                y,
                equal,
                outline,
                outside: Vec::new(),
            }
        } else {
            let range = |v: usize| {
                let axis = Axis::from_values(history(v).iter().copied(), None).padded(0.05);
                (axis.low, axis.high)
            };
            PanelPlan {
                pair,
                cell,
                x: range(a),
                y: range(b),
                equal: false,
                outline: None,
                outside: Vec::new(),
            }
        };
        plans.push(plan);
    }
    Ok(plans)
}

/// Apply the static zoom of the stage views ([`zoom_panels`]) to the plans, with the current and
/// next members of the shown generation and no highlighted designs. Return the title line, or
/// `None` when no variable zooms.
fn zoom(
    plans: &mut [PanelPlan],
    shown: &PopulationFrame<'_>,
    dimension: usize,
    names: &[String],
) -> Option<String> {
    // The display range of a variable is the same in every panel that shows it.
    let mut limits = vec![(0.0, 1.0); dimension];
    for plan in plans.iter() {
        limits[plan.pair[0]] = plan.x;
        limits[plan.pair[1]] = plan.y;
    }
    let mut panels: Vec<ZoomPanel> = plans
        .iter()
        .map(|plan| {
            let [a, b] = plan.pair;
            ZoomPanel {
                pair: plan.pair,
                points: shown
                    .current
                    .rows()
                    .into_iter()
                    .chain(shown.next.rows())
                    .map(|member| [member[a], member[b]])
                    .collect(),
                traced: Vec::new(),
                x_limits: plan.x,
                y_limits: plan.y,
                equal_aspect: plan.equal,
                outside: Vec::new(),
            }
        })
        .collect();
    let (_, _, line) = zoom_panels(&mut panels, &limits, names)?;
    for (plan, panel) in plans.iter_mut().zip(panels) {
        plan.x = panel.x_limits;
        plan.y = panel.y_limits;
        plan.equal = panel.equal_aspect;
        plan.outside = panel.outside;
    }
    Some(line)
}

/// Break a title or a zoom caption into lines of at most `width` pixels at the font size `size`.
///
/// A line breaks at a space outside the math of a TeX name (between `$` signs), so each name stays
/// whole. The width is measured on the markup of the interpreter of `text`, as the line is drawn.
/// A word wider than `width` keeps its own line.
fn wrap_line(line: &str, width: f64, size: f64, text: crate::FigureText) -> Vec<String> {
    let mut words: Vec<String> = vec![String::new()];
    let mut math = false;
    for character in line.chars() {
        if character == ' ' && !math {
            words.push(String::new());
        } else {
            math ^= character == '$';
            words.last_mut().expect("one word at least").push(character);
        }
    }
    let mut lines: Vec<String> = Vec::new();
    let mut line = String::new();
    for word in words {
        let joined = if line.is_empty() {
            word.clone()
        } else {
            format!("{line} {word}")
        };
        if !line.is_empty() && text_width(&text.markup(&joined), size) > width {
            lines.push(line);
            line = word;
        } else {
            line = joined;
        }
    }
    lines.push(line);
    lines
}

/// Inputs of one drawn pair panel.
struct PanelDraw<'p, 'a> {
    /// Pair, cell, axes, and edge glyphs of the panel.
    plan: &'p PanelPlan,
    /// Legend entries; empty except above the first panel.
    legend: Vec<LegendEntry>,
    /// The legend names the hatch of unavailable objective values, so the panel defines it.
    names_unavailable: bool,
    /// One name per design variable.
    names: &'p [String],
    /// Generation of the frame.
    shown: &'p PopulationFrame<'a>,
    /// Drawn objective contour (two-variable problems).
    contour: Option<&'p ObjectiveBackground>,
    /// Marker radii in pixels of the current and the next population.
    radii: (f64, f64),
    /// In a matrix: whether the panel is in the bottom row and in the left column, and the common
    /// left margin.
    outer: Option<(bool, bool, f64)>,
}

impl PanelDraw<'_, '_> {
    /// Draw the panel of `size` pixels with the text sizes and resource limit of `figure`.
    /// Output: the panel, and the left edge and the width of its data area in pixels.
    fn draw(self, figure: &FigureOptions, size: (u32, u32)) -> Result<(SvgPlot, f64, f64)> {
        let plan = self.plan;
        let [a, b] = plan.pair;
        let (bottom, left) = self.outer.map_or((true, true), |(b, l, _)| (b, l));
        let labels = (
            if bottom { self.names[a].as_str() } else { "" },
            if left { self.names[b].as_str() } else { "" },
        );
        let (panel, panel_axes) = panel_options(figure, size, labels, (Some(plan.x), Some(plan.y)));
        let decor = Decor {
            legend: self.legend,
            equal_aspect: plan.equal,
            items: "members",
            // The figure writes one count note for all panels.
            count_note: crate::frame::CountNote::InFigure,
            x_tick_labels: bottom,
            y_tick_labels: left,
            left_margin: self
                .outer
                .map(|(_, left, margin)| if left { margin } else { MATRIX_INNER_MARGIN }),
            ..Decor::default()
        };
        let axis = |(low, high): (f64, f64)| Axis { low, high };
        let mut canvas = Canvas::new(&panel, &panel_axes, axis(plan.x), axis(plan.y), &decor)?;
        if self.names_unavailable {
            draw_unavailable_pattern(&mut canvas, self.contour);
        }
        if let Some(contour) = self.contour {
            // Population panels hold many small markers, so the bands are lighter.
            contour.draw(&mut canvas, 0.5);
        }
        if let Some(outline) = plan.outline {
            draw_bounds_outline(&mut canvas, outline);
        }
        let (mut plotted, mut skipped) = (0usize, 0usize);
        let mut current = String::new();
        for member in self.shown.current.rows() {
            match canvas.try_point(member[a], member[b]) {
                Some((px, py)) => {
                    open_marker_svg(
                        &mut current,
                        Shape::Circle,
                        px,
                        py,
                        self.radii.0,
                        MEMBER_EDGE_COLOR,
                        1.33,
                        None,
                        1.0,
                    );
                    plotted += 1;
                }
                None => skipped += 1,
            }
        }
        group(&mut canvas.svg, "current-population", &current);
        let mut next = String::new();
        for member in self.shown.next.rows() {
            match canvas.try_point(member[a], member[b]) {
                Some((px, py)) => {
                    marker_with_edge(
                        &mut next,
                        Shape::Circle,
                        px,
                        py,
                        self.radii.1,
                        BLUE,
                        1.0,
                        Some([0xFF, 0xFF, 0xFF]),
                    );
                    plotted += 1;
                }
                None => skipped += 1,
            }
        }
        group(&mut canvas.svg, "next-population", &next);
        // Edge glyphs sit on the window edge and point outward, so they lie outside the clipped
        // data group, as in the stage views.
        let mut glyphs = String::new();
        // A glyph takes the drawing of its member: open grey for the current population, filled
        // blue for the next one.
        let next: Vec<[f64; 2]> = self
            .shown
            .next
            .rows()
            .into_iter()
            .map(|member| [member[a], member[b]])
            .collect();
        let ink = |p: &[f64; 2]| {
            Some(if next.contains(p) {
                Fill::Filled {
                    color: BLUE,
                    edge: None,
                }
            } else {
                Fill::Open {
                    color: MEMBER_EDGE_COLOR,
                    width: 1.33,
                }
            })
        };
        edge_glyphs_svg(&mut glyphs, &canvas, &plan.outside, (plan.x, plan.y), &ink);
        if !glyphs.is_empty() {
            canvas.svg.push_str("</g>");
            canvas.svg.push_str(&glyphs);
            canvas.svg.push_str("<g>");
        }
        let data_area = (canvas.left, canvas.width);
        // The figure writes one count note for all panels.
        Ok((canvas.finish(plotted, skipped), data_area.0, data_area.1))
    }
}

#[cfg(test)]
#[path = "../../tests/private/population_marker_area.rs"]
mod population_marker_area_tests;

#[cfg(test)]
#[path = "../../tests/private/population_zoom_caption.rs"]
mod population_zoom_caption_tests;

#[cfg(test)]
#[path = "../../tests/private/population_title.rs"]
mod population_title_tests;
