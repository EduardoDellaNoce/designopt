//! Population progress view: the current and next population of each retained generation in the
//! coordinate pairs of a lower-triangle scatterplot matrix.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    PairLimits, Placed, check_contour, check_records, compose_with_notes, draw_bounds_outline,
    draw_contour_background, draw_unavailable_pattern, entry, group, pair_panel_limits,
    panel_options, shown_frame, title_note_size, unavailable_entry, variable_names,
};
use crate::diagnostic::label_check;
use crate::field::ContourData;
use crate::frame::{Handle, LegendEntry, Shape, marker_with_edge, open_marker_svg, text_width};
use crate::population_stages::{ZoomPanel, edge_glyphs_svg, marker_area, zoom_panels};
use crate::style::{BLUE, MEMBER_EDGE_COLOR};
use crate::{Axis, Canvas, Decor, PlotOptions, Result, SvgPlot, invalid};
use ndarray::{ArrayView1, ArrayView2};

/// Default number of variables of the population matrix: the first `POPULATION_MATRIX_VARIABLES`
/// design variables are shown unless a selection chooses others. It equals DesignOptPy
/// `MAX_MATRIX_VARIABLES` (the matrix cap).
pub const POPULATION_MATRIX_VARIABLES: usize = 6;

/// Largest number of selected variables of one figure: 11 variables give 55 pair panels, and a
/// figure holds at most 64 drawn panels.
const MAX_SELECTED_VARIABLES: usize = 11;

/// Return the zero-based `[across, up]` variable pairs of the lower-triangle population matrix, in
/// panel order (DesignOptPy `_population_matrix`).
///
/// Inputs: the problem `dimension`, at least 2, and an optional selection of zero-based variables
/// in display order: at least two distinct entries below `dimension`, with no upper limit on the
/// count. `None` selects the first `min(dimension, POPULATION_MATRIX_VARIABLES)` variables.
///
/// Output: with `k` shown variables `s_0, ..., s_{k-1}`, the panel in matrix cell `[i - 1, j]`
/// (`1 <= i < k`, `0 <= j < i`, row-major order) plots `s_j` across and `s_i` up, so each matrix
/// column shares one variable across and each row one variable up. Two variables give the one
/// pair `[s_0, s_1]`. Each unordered pair shows once: the swapped panel would repeat the same
/// designs.
///
/// The function has no panel bound: it returns exactly the requested `k (k - 1) / 2` pairs, so its
/// memory grows with the square of the selection length. [`population_progress_svg`] checks its
/// bound of 11 variables before it stores a pair. The duplicate check sorts a copy of the
/// selection, so it needs no memory that grows with `dimension`.
///
/// Errors (`InvalidInput`): "population matrix needs at least two design variables" for a
/// dimension below 2, and "selected_variables must contain at least two distinct zero-based
/// variable indices below the problem dimension".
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
    /// Population that the generation started from (DesignOptPy start rule: the record's starting
    /// population, else the initial population for iteration 1, else the population of the
    /// preceding record when its iteration is one less).
    pub current: ArrayView2<'a, f64>,
    /// Population that the generation produced.
    pub next: ArrayView2<'a, f64>,
}

/// Retained generations, initial population, and bounds of one population run.
#[derive(Clone, Debug)]
pub struct PopulationProgressData<'a> {
    /// Generations in history order; at least one. Each population has one column per design
    /// variable; a member with a nonfinite coordinate in a pair is omitted from that panel and
    /// counted.
    pub frames: &'a [PopulationFrame<'a>],
    /// Initial population, at least one finite design row with one column per design variable. Its
    /// row count sets the marker area, and without design-space axis limits it enters the observed
    /// limits together with every `next` population, as in DesignOptPy.
    pub initial_population: ArrayView2<'a, f64>,
    /// Lower bounds, one per design variable (at least two); `-inf` allowed.
    pub lower: ArrayView1<'a, f64>,
    /// Upper bounds, one per design variable; `+inf` allowed.
    pub upper: ArrayView1<'a, f64>,
    /// Method of the title: "Differential evolution", "Genetic algorithm", "Particle swarm", or
    /// "Population" (DesignOptPy names the method from the record type).
    pub method: &'a str,
    /// Background contours of the objective of a two-variable problem, in the orientation of the
    /// shown panel: coordinate 0 across, or coordinate 1 across for `selected_variables = [1, 0]`.
    pub contour: Option<&'a ContourData>,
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
    /// Zero-based variables of the matrix in display order, at least two distinct entries below
    /// the dimension and at most 11 (55 panels); `None` shows the first
    /// [`POPULATION_MATRIX_VARIABLES`] variables. DesignOptPy has the same option with no upper
    /// limit.
    pub selected_variables: Option<Vec<usize>>,
    /// One name per design variable, or `None` for "x1", "x2", ....
    pub variable_names: Option<Vec<String>>,
    /// Draw the legend above the first panel. Default true.
    pub include_legend: bool,
    /// Use the design limits with a 3 % margin (true, default) or the limits of all observed
    /// populations with a 5 % margin for the axes.
    pub use_design_space_as_axis_limits: bool,
}

impl Default for PopulationProgressOptions {
    /// Return the DesignOptPy defaults: the first [`POPULATION_MATRIX_VARIABLES`] variables,
    /// default names, a legend, and design-space axes.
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
    /// Validate the names (bounded valid XML text). The selection needs the dimension;
    /// [`population_matrix_pairs`] and [`population_progress_svg`] check it.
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

/// Draw the current and next population of one retained generation in every shown coordinate pair
/// (DesignOptPy `plot_population_progress` with `stage="none"`).
///
/// Inputs: `data` holds at least one generation (`frames`), the initial population, the bounds of
/// at least two design variables, the method name of the title, and, for a two-variable problem,
/// an optional objective contour in the orientation of the shown panel. `frame: None` draws the
/// static view of the last generation; `frame: Some(k)` draws generation `k <` `frames.len()`.
/// `plot.width` and `plot.height` are the size of one panel cell, `plot.max_points` bounds the
/// drawn members, and a nonempty `plot.title` replaces the generated title. `plot.x_label`,
/// `plot.y_label`, `plot.x_limits`, `plot.y_limits`, `plot.color_label`, and `plot.equal_aspect` are
/// not used, because each panel names and limits itself; `plot.x_scale` and `plot.y_scale` must
/// stay linear.
///
/// Output: the pairs of [`population_matrix_pairs`]. Two shown variables give one panel; `k > 2`
/// give the lower triangle of a `(k - 1)` by `(k - 1)` matrix that the view places itself, with the
/// axis labels and tick labels on the bottom row and the left column only. Each panel draws the
/// contour, the "current population" (open grey circles of area `a`) and the "next population"
/// (filled blue circles of area `0.8 a`), with `a` = 30 square points for up to 40 members of the
/// initial population, else `max(8, 30 sqrt(40 / count))`. One legend above the first panel lists
/// both populations, and "objective unavailable" when the contour hatches omitted cells. The title
/// reads "{method}, iteration {i}, population size {m}{note}", with the note ", first {k} of {n}
/// variables" for the default selection above the matrix cap and ", {k} of {n} variables" for a
/// selection of fewer than all variables.
///
/// Axes: with `use_design_space_as_axis_limits`, the design limits of each variable widened by 3 %,
/// a thin outline at four finite bounds, and one screen scale for spans within a factor of four
/// (an infinite bound takes the range of the observed populations); otherwise the range of the
/// initial and every `next` population with a 5 % margin. Every frame keeps these limits, so the
/// frames and the unzoomed static view have one size. The static view zooms each variable whose
/// central designs (the 1 % and 99 % quantiles of the shown current and next members) span at most
/// 15 % and at least `1e-5` of its display range to 1.2 times that span, with the equal-scale rule
/// of the stage views. It marks each member outside a window with a grey edge triangle (group
/// `edge-glyph`) and adds the title lines "axes zoomed to the designs in {names} (not the bounds)",
/// ", {m} markers outside the views in total (grey triangles at the edges)", and ", some panels not
/// to scale" as they apply; such a static view is taller than the frames by its caption lines.
///
/// Counts: each panel counts its drawn members; a member with a nonfinite coordinate of the pair
/// is omitted and counted in `skipped`. Contours and edge glyphs add no count.
///
/// Errors (`InvalidInput`), in this order: the errors of `plot.validate()` and a caller scale that
/// is not linear; label texts that are too long or invalid; a selection of more than 11 variables
/// ("population matrix of {k} variables needs {p} panels; select at most 11 variables"), checked
/// before any data is read or any pair is stored; the errors of [`population_matrix_pairs`]; no
/// generation; bounds of another length, with NaN, or with `lower > upper`; an initial population
/// without a row, of another width, or with a nonfinite value; a population of another width; a
/// contour of a problem with other than two variables, or a contour that is not drawable; a names
/// list of the wrong length; more drawn members than `plot.max_points`; and a frame outside the
/// generations.
///
/// Theory: a generation of a population method replaces the current population by the next one;
/// the panels show where the method placed its new designs relative to the old ones. A pair panel
/// is a projection: members that coincide in one pair can differ in other variables. The contour of
/// a two-variable problem is the whole landscape; build it with [`crate::objective_landscape`],
/// [`crate::LandscapeGrid::quantile_levels`] (DesignOptPy draws 6 levels), and
/// [`crate::LandscapeGrid::contours`].
pub fn population_progress_svg(
    data: &PopulationProgressData<'_>,
    frame: Option<usize>,
    options: &PopulationProgressOptions,
    plot: &PlotOptions,
) -> Result<SvgPlot> {
    plot.validate()?;
    crate::frame::require_linear_scales(plot)?;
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
    validate(data, dimension)?;
    let names = variable_names(
        dimension,
        options.variable_names.as_deref(),
        "variable_names",
    )?;
    let panel_count = variables.len() * (variables.len() - 1) / 2;
    let members = data
        .frames
        .iter()
        .map(|f| f.current.nrows() + f.next.nrows())
        .max()
        .unwrap_or(0);
    check_records(panel_count.saturating_mul(members), plot.max_points)?;
    let k = shown_frame(frame, data.frame_count())?;
    let shown = &data.frames[k];
    let note = title_note(
        dimension,
        variables.len(),
        options.selected_variables.is_some(),
    );
    let title = if plot.title.is_empty() {
        format!(
            "{}, iteration {}, population size {}{note}",
            data.method,
            shown.iteration,
            shown.next.nrows()
        )
    } else {
        plot.title.clone()
    };
    let matrix = variables.len() - 1;
    let mut plans = panel_plans(data, &variables, dimension, options)?;
    let mut caption = Vec::new();
    if frame.is_none()
        && let Some(line) = zoom(&mut plans, shown, dimension, &names)
    {
        caption = wrap_caption(
            &line,
            plot.width as f64 * matrix as f64 - 24.0,
            title_note_size(plot.text()),
        );
    }
    let area = marker_area(data.initial_population.nrows());
    let radii = (
        0.5 * area.sqrt() * 4.0 / 3.0,
        0.5 * (0.8 * area).sqrt() * 4.0 / 3.0,
    );
    let contour = data.contour.filter(|_| dimension == 2);
    let unavailable = contour.is_some_and(|c| !c.omitted_cells.is_empty());
    // One left margin for every panel of a matrix aligns its vertical axes: the margin of
    // `Canvas::new` with the widest tick labels (at the tick-label size) and the band of the
    // vertical label (the label size plus 10 pixels).
    let text = plot.text();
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
    let mut panels = Vec::with_capacity(plans.len());
    for (index, plan) in plans.iter().enumerate() {
        let mut legend = Vec::new();
        let legend_panel = options.include_legend && index == 0;
        if legend_panel {
            legend.push(entry(
                "current population",
                Handle::OpenMarker {
                    color: MEMBER_EDGE_COLOR,
                    shape: Shape::Circle,
                    width: 1.33,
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
        let drawn = PanelDraw {
            plan,
            legend,
            names_unavailable: legend_panel && unavailable,
            names: &names,
            shown,
            contour,
            radii,
            outer: gutter.map(|margin| (plan.cell[0] + 1 == matrix, plan.cell[1] == 0, margin)),
        }
        .draw(plot)?;
        panels.push(Placed {
            plot: drawn,
            row: plan.cell[0],
            column: plan.cell[1],
        });
    }
    compose_with_notes(
        &title,
        &caption,
        plot.text(),
        (plot.width, plot.height),
        matrix,
        matrix,
        panels,
    )
}

/// Check the data of the population view against `dimension`, the number of bounds.
fn validate(data: &PopulationProgressData<'_>, dimension: usize) -> Result<()> {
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
        check_contour(contour)?;
    }
    Ok(())
}

/// Return the finite values of column `v` of the observed populations: the initial population and
/// every next population (DesignOptPy stacks `initial_population` and the record populations).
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
/// With design-space limits, an infinite bound takes the range of the observed populations
/// (DesignOptPy takes the recorded best designs, which a population view does not receive).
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

/// Break a zoom caption of text `size` pixels high into lines of at most `width` pixels at its
/// ", " separators; each broken line keeps its comma.
fn wrap_caption(text: &str, width: f64, size: f64) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    let mut line = String::new();
    for part in text.split(", ") {
        let joined = if line.is_empty() {
            part.to_string()
        } else {
            format!("{line}, {part}")
        };
        if !line.is_empty() && text_width(&joined, size) > width {
            lines.push(format!("{line},"));
            line = part.to_string();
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
    contour: Option<&'p ContourData>,
    /// Marker radii in pixels of the current and the next population.
    radii: (f64, f64),
    /// In a matrix: whether the panel is in the bottom row and in the left column, and the common
    /// left margin.
    outer: Option<(bool, bool, f64)>,
}

impl PanelDraw<'_, '_> {
    /// Draw the panel with the size and resource limit of `plot`.
    fn draw(self, plot: &PlotOptions) -> Result<SvgPlot> {
        let plan = self.plan;
        let [a, b] = plan.pair;
        let (bottom, left) = self.outer.map_or((true, true), |(b, l, _)| (b, l));
        let labels = (
            if bottom { self.names[a].as_str() } else { "" },
            if left { self.names[b].as_str() } else { "" },
        );
        let panel = panel_options(
            plot,
            (plot.width, plot.height),
            labels,
            (Some(plan.x), Some(plan.y)),
        );
        let decor = Decor {
            legend: self.legend,
            equal_aspect: plan.equal,
            items: "members",
            x_tick_labels: bottom,
            y_tick_labels: left,
            left_margin: self.outer.map(|(_, _, margin)| margin),
            ..Decor::default()
        };
        let axis = |(low, high): (f64, f64)| Axis { low, high };
        let mut canvas = Canvas::new(&panel, axis(plan.x), axis(plan.y), &decor)?;
        if self.names_unavailable {
            draw_unavailable_pattern(&mut canvas, self.contour);
        }
        if let Some(contour) = self.contour {
            draw_contour_background(&mut canvas, contour);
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
        edge_glyphs_svg(&mut glyphs, &canvas, &plan.outside, plan.x, plan.y);
        if !glyphs.is_empty() {
            canvas.svg.push_str("</g>");
            canvas.svg.push_str(&glyphs);
            canvas.svg.push_str("<g>");
        }
        Ok(canvas.finish(plotted, skipped))
    }
}

#[cfg(test)]
#[path = "../../tests/private/population_marker_area.rs"]
mod population_marker_area_tests;
