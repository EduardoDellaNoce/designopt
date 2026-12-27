// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! SVG drawing of the population stage views.

use super::{
    Fill, LayerStyle, LegendSymbol, ObjectiveGrid, PopulationStage, PopulationStageHistory,
    PopulationStageOptions, RingRole, StageLegendEntry, StageView, build, check_history,
    join_names, record_notes, record_title, resolve_pairs,
};
use crate::field::FieldLimits;
use crate::fonts::text_width;
use crate::frame::{
    Canvas, Decor, Shape, handle_center, handle_width, marker_with_edge, open_marker_svg,
};
use crate::landscape::{LandscapeGrid, ObjectiveBackground};
use crate::style::{
    BACKGROUND, BACKGROUND_COLOR, FONT_FAMILY, FigureColumn, HIGHLIGHT_COLOR, LEGEND_COLUMN_GAP,
    LEGEND_HANDLE_GAP, MEMBER_EDGE_COLOR, MUTED_TEXT, NEUTRAL_COLOR, PHASE_COLOR, TEXT, hex,
};
use crate::{
    AxesOptions, Axis, AxisScale, FigureOptions, FigureText, Result, SvgPlot, TextInterpreter,
    invalid,
};
use std::fmt::Write;

/// Text sizes of a population stage view, in pixels, from the categories of [`FigureOptions`]:
/// title lines the title size, stage headings the label size (panel titles), and legend entries,
/// ring names, stack notes, footnotes, and the count note the legend size. It also keeps the
/// markup rule of the figure.
#[derive(Clone, Copy, Debug)]
struct StageText {
    /// Title lines.
    title: f64,
    /// Height of one title line: the title size plus 7 pixels.
    title_line: f64,
    /// Legend entries.
    entry: f64,
    /// Height of one legend row (see [`FigureText::legend_row`]).
    legend_row: f64,
    /// Stage headings.
    heading: f64,
    /// Ring names, stack notes, footnotes, and the count note.
    note: f64,
    /// Height of one footnote line: the note size plus 4 pixels.
    foot_line: f64,
    /// Size of the root group, the tick-label size.
    axes: f64,
    /// Markup rule of the texts.
    interpreter: TextInterpreter,
}

impl StageText {
    /// Return the sizes of the view for the text categories of `text`.
    fn of(text: FigureText) -> Self {
        Self {
            title: text.title,
            title_line: text.title + 7.0,
            entry: text.legend,
            legend_row: text.legend_row(),
            heading: text.label,
            note: text.legend,
            foot_line: text.legend + 4.0,
            axes: text.axes,
            interpreter: text.interpreter,
        }
    }

    /// Escape a text and apply the markup of the figure (see [`TextInterpreter::Tex`]).
    fn markup(self, text: &str) -> String {
        crate::label_markup(text, self.interpreter)
    }
}
/// Ring area as a multiple of the base marker area.
const RING_AREA: f64 = 3.2;
/// Distance between the baselines of a two-line ring name, in font sizes.
const NOTE_LINE_STEP: f64 = 1.15;
/// Opacity of a legend entry that has no marker in the shown frame.
const ABSENT_ENTRY_ALPHA: f64 = 0.3;
/// Footnote of a view with an objective landscape: what the bands mean.
const CONTOUR_NOTE: &str = "shaded bands: objective contours, lighter = lower objective";

/// Contour note when no level line crosses a panel, so every panel shows one uniform band.
const ONE_BAND_NOTE: &str =
    "no contour line in the zoomed views: each lies inside one objective band";
/// Note of an animation frame with faded legend entries.
const FADED_NOTE: &str = "faded legend entries: not drawn in this frame";
/// Height in pixels by which a legend band overlaps the empty top margin of the panels below it,
/// so the gap between a legend and its axes is about one legend row.
const LEGEND_OVERLAP: f64 = 14.0;
/// Dash array of dashed rings (member, next), in pixels.
const RING_DASHED: &str = "4.3 2.6";
/// Dash array of dotted rings (donor, child), in pixels.
const RING_DOTTED: &str = "1.7 2.3";
/// Stroke width in pixels of the leaders from names and counts to their marks, in the dark grey of
/// the notes: a light grey leader vanishes on the contour fill. Thinner than the 0.8-pixel grey
/// connector lines, so a leader does not read as a data line.
const LEADER_WIDTH: f64 = 0.7;
/// Smallest grid cell height in pixels.
const MIN_CELL_HEIGHT: f64 = 200.0;
/// Smallest grid cell height in pixels at `FigureColumn::Single`, whose panels take compact
/// margins ([`Decor::compact`]).
const MIN_COMPACT_CELL_HEIGHT: f64 = 150.0;
/// Smallest grid column in pixels at `FigureColumn::Single`: two columns fit one column of a
/// page, as in the 2 x 2 grid of DesignOptPy.
const MIN_COMPACT_COLUMN_WIDTH: u32 = 150;

/// Draw a population stage view as one SVG figure.
///
/// [`population_stage_data`](super::population_stage_data) gives the drawn geometry and explains
/// the stages, the traced decision, the projections, and the static zoom.
///
/// Inputs: `history`, `frame`, `contour`, and `options` as for
/// [`population_stage_data`](super::population_stage_data), and `figure`:
/// - `figure.width` is the width of the whole view in pixels; the grid columns share it, and the
///   view is this wide when its legends fit their columns. The height follows the standard
///   heights of [`FigureShape`](crate::style::FigureShape): a view whose content is higher than
///   `√2 * figure.width` takes `φ * figure.width`. `figure.height` is the start height of the layout: each
///   grid cell is first `figure.height / columns` high (at least 200 pixels). When a column would
///   be narrower than 300 pixels, the panels take fewer columns in the same order. At
///   `FigureColumn::Single`, the panels take compact margins, a column may be 150 pixels wide (so
///   the four stages form a 2 x 2 grid in 340 pixels), and a cell is at least 150 pixels high. A
///   grid that `options.number_of_rows` or `options.number_of_columns` sets keeps its columns. A
///   grid of `m > 2` rows scales the cell height by `2.5 / m`, so a large grid keeps legible text.
/// - A panel with one screen scale on both axes drops the empty side bands of its data area, so
///   each grid column is as wide as its panels and its stage legend need, and two panels are
///   apart by the label margin only. When some column has such panels, the data areas grow or
///   shrink until the columns fill `figure.width`, and the height follows the content: title
///   lines, legend bands, panel rows, and footnotes. Above `φ * figure.width`, the data areas
///   lose height; the columns of one screen scale narrow with them, so their data areas keep their
///   shape, and two equal outer margins take the freed width. Between `√2 * figure.width` and
///   `φ * figure.width`, each cell grows by an equal share of the missing height. A
///   particle-swarm legend wider than the columns widens the two outer margins equally, not the
///   columns.
/// - Without such a column, the panel height changes so that the whole view takes the nearest
///   figure shape up to `√2 * figure.width`, or `φ * figure.width` above it.
/// - A cell is not lower than its smallest height, and a column of one screen scale does not
///   narrow below the width that its axes need. A view that needs more height than
///   `φ * figure.width` keeps the height of these floors. At `FigureColumn::Single`, the four
///   stages of a two-variable view stack their legends in two columns of 150 pixels, so such a
///   view is about 2.1 to 2.4 times as high as wide.
/// - `figure.max_points` bounds the total design markers of the figure.
/// - `figure.title`, when not empty, replaces the first title line (method, pair note, iteration,
///   and population size). The highlight line and the footnotes stay, because they explain marks
///   in the panels.
/// - The view names, limits, and scales its own panels.
/// - The text sizes of `figure` apply: title lines are 15/18 of `title_font_size`, stage headings
///   15/16 of `label_font_size`, legend entries `legend_font_size`, and ring names, stack notes,
///   and footnotes `text_font_size`; the panels take every size of `figure`.
///
/// Output: the figure, its `plotted` design markers (finite positions of the marker layers, also
/// those clipped by a zoom window), and its `skipped` markers with a nonfinite coordinate. When a
/// marker is skipped, the count note `design markers shown: {n}; omitted as nonfinite: {m}`
/// appears below the footnotes.
///
/// Drawing: the title lines on top; the legends (one column above each stage panel of the first
/// pair, centered over its data area, or one legend above all particle-swarm panels, in up to
/// two columns filled top to bottom, from the left edge of the first axes); the panel grid; then
/// the footnotes (the lines of [`PopulationStageData::notes`](super::PopulationStageData::notes),
/// then `shaded bands: objective contours, lighter = lower objective` with a contour, or `no
/// contour line in the zoomed views: each lies inside one objective band` when no level line
/// crosses a panel, and the stack-count definition) and the count note. Each panel draws, from back to front: the objective background
/// of `contour` (grey bands at half opacity under thin level lines, as
/// [`ObjectiveBackground`](crate::ObjectiveBackground) describes; six levels at the quantiles of
/// the grid values, three significant digits; without two distinct inner levels, six evenly
/// spaced levels; none for a constant field), the thin
/// outline of the bounds (bound limits only), the connector lines, the velocity arrows, the
/// marker layers (kept designs and the global best on top), the dark links and the step arrow of
/// the highlighted decision (its head ends at the edge of the ring at its end), the white ring
/// halos, the markers under the halos again, the ring outlines with their names, the global best
/// again (so a ring does not hide it), the stack note, and the grey edge triangles of a zoom. The
/// halo of one ring therefore hides neither a marker nor another outline. Rings closer than two
/// thirds of their diameter shrink to the marker size, so two outlines do not merge into one
/// glyph, and rings that overlap share one name. A stack note at a named ring is the last line of
/// that name. A donor ring on its base member hides the
/// step, so its name gives the step in the two panel coordinates (`r1, donor: step (+0.05,
/// −0.04)`). A static view omits the legend entry of a step or of dashed links shorter than a
/// ring diameter, because the rings hide them. Trial vectors and candidates are upward triangles, and stars are as large
/// as the Matplotlib stars of DesignOptPy. Green filled markers are kept designs and red open markers discarded
/// designs. Unlike the red crosses of the other figures, the stage views keep the role shape
/// (circle for a member, triangle for a candidate) as the second cue, because the shape tells
/// which design of a decision it is. Ring names and the stack note are placed together, each at
/// the nearest free position (see `place_labels`): its text covers no marker, ring, highlighted
/// link, arrow, other label, or the axes, and its leader crosses no marker, ring, label, or other
/// leader. Rings of one role that
/// coincide on the screen are drawn once. Each data group
/// carries a `class` attribute: its role in lowercase with hyphens (`population-member`,
/// `donor-members-joined`, `velocity-displacement`), and `highlight-link`, `highlight-step`,
/// `highlight-ring`, `ring-name`, `stack-note`, `edge-glyph`, `contour`, and `design-bounds`.
///
/// Frames: every frame of one history has the same width, height, and panel geometry, because
/// the layout depends on the history and the options only: the bound limits, the legend slots
/// (a survivor count is measured with as many digits as the population size),
/// the title and footnote heights of the longest title and notes of all records, and a reserved line
/// for the note
/// `faded legend entries: not drawn in this frame`, which a frame with faded entries shows. Pass
/// `|k| population_stage_svg(&history, Some(k), contour, &options, &figure)` to
/// [`write_frame_sequence`](crate::animation::write_frame_sequence) to write an animation.
///
/// Limits: markers outside the axis limits are not drawn; a marker on a limit is drawn whole.
///
/// # Errors
///
/// `InvalidInput` for the errors of [`population_stage_data`](super::population_stage_data),
/// invalid `figure` options, more design markers than `figure.max_points`, and a figure wider or
/// taller than 32768 pixels.
pub fn population_stage_svg(
    history: &PopulationStageHistory<'_>,
    frame: Option<usize>,
    contour: Option<&ObjectiveGrid>,
    options: &PopulationStageOptions,
    figure: &FigureOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    // The drawn grid columns share the figure width, and each cell takes the shape of the
    // figure. A grid of more than two rows keeps about the height of 2.5 cells, as a population
    // matrix does, so its text stays legible when the figure is fit to a screen.
    let (stage, d) = check_history(history)?;
    let (_, grid, _) = resolve_pairs(stage, d, options)?;
    let grid = drawn_grid(grid, figure, options);
    let min_cell = if figure.column == FigureColumn::Single {
        MIN_COMPACT_CELL_HEIGHT
    } else {
        MIN_CELL_HEIGHT
    };
    let rows = if grid[0] > 2 {
        grid[0] as f64 / 2.5
    } else {
        1.0
    };
    let height =
        ((f64::from(figure.height) / grid[1] as f64 / rows).round() as u32).max(min_cell as u32);
    // The view is `figure.width` wide. A view higher than the ISO portrait shape (height / width
    // √2) takes the golden portrait shape (height / width φ) unless its floors need more.
    let view_width = f64::from(figure.width);
    let iso = view_width * crate::style::ISO_RATIO;
    let golden = view_width * crate::style::GOLDEN_RATIO;
    let cell = FigureOptions {
        width: figure.width / grid[1] as u32,
        height,
        ..figure.clone()
    };
    let figure = &cell;
    // The view first draws its cells `figure.height` high, each column as wide as its panels and
    // legends need. Then it takes the nearest figure shape (`FigureShape`): the cell
    // height changes by the height difference over the rows, and the view is drawn again with the
    // same column widths. Every frame of one history has the same natural size, so every frame
    // gets the same shape.
    let first = stage_svg_at(history, frame, contour, options, figure, grid, None)?;
    let height = first.size[1];
    let d0 = first.data_height;
    let rows = first.rows as f64;
    // For each figure shape, find the data height `d` at which the view has that shape: the
    // width grows with `d` in the columns of one screen scale, and the height grows by `d - d0`
    // per row. The largest `d` up to the drawn data height `d0` wins, so the panels stay within
    // `figure` and no cell gets empty side bands.
    let width_at = |d: f64| first.width_at(d);
    let height_at = |d: f64| height + rows * (d - d0);
    let draw = |cell: f64, columns: &[f64], margin: f64| {
        let snapped = FigureOptions {
            height: cell.max(min_cell) as u32,
            ..figure.clone()
        };
        stage_svg_at(
            history,
            frame,
            contour,
            options,
            &snapped,
            grid,
            Some((columns, margin)),
        )
    };
    // A view with columns of one screen scale keeps its width: the data areas grow or shrink
    // until the columns fill `view_width`, and the height follows. No figure shape applies.
    let scaled = first.scalable.iter().filter(|&&s| s).count();
    if scaled > 0 {
        // The width is piecewise linear in `d`; a few secant steps reach the target, and the
        // last steps down keep the view inside it. A cell is at least `min_cell` pixels high.
        let lowest = d0 + min_cell - f64::from(figure.height);
        let mut d = d0;
        for _ in 0..4 {
            d = (d + (view_width - width_at(d)) / scaled as f64).max(lowest);
        }
        d = d.floor();
        while width_at(d) > view_width && d > lowest {
            d -= 1.0;
        }
        let fill = d;
        let layout = |d: f64, grow: f64| {
            let margin = ((view_width - width_at(d)) / 2.0).max(0.0).floor();
            draw(
                f64::from(figure.height) + d - d0 + grow,
                &first.widths_at(d),
                margin,
            )
        };
        if height_at(fill) <= iso + 0.5 {
            return Ok(layout(fill, 0.0)?.plot);
        }
        // Above the ISO portrait shape, the view takes the golden portrait height. A higher view
        // loses data height: columns of one screen scale narrow with their data areas, so these
        // keep their shape, down to the width that their axes need (`StageLayout::axes_floor`);
        // the freed width goes to two equal outer margins, and other columns keep their width. A
        // lower view grows each cell by an equal share of the missing height, because a data area
        // of one screen scale cannot grow without widening its column. `h` is the change of the
        // cell height: the data areas follow it up to `fill`.
        let settled = reach_height(
            golden,
            rows,
            ((golden - height) / rows).floor(),
            |h| d0 + h < lowest,
            |h| layout((d0 + h).min(fill).max(lowest), (d0 + h - fill).max(0.0)),
        )?;
        return Ok(settled.plot);
    }
    // A view higher than the ISO portrait shape takes the golden portrait height: the width does
    // not change with `d` here, so the cell height changes by the height difference over the rows.
    if height > first.size[0] * crate::style::ISO_RATIO + 0.5 {
        let target = first.size[0] * crate::style::GOLDEN_RATIO;
        let start = f64::from(figure.height);
        let settled = reach_height(
            target,
            rows,
            ((target - height) / rows).round(),
            |h| start + h < min_cell,
            |h| draw(start + h, &first.widths_at(d0), 0.0),
        )?;
        return Ok(settled.plot);
    }
    // The width has a floor (the legend) in some columns, so `d` is scanned down from `d0` in
    // one-pixel steps; the first sign change of the shape gap gives the largest `d`. The cell
    // height has a floor of 200 pixels, so `d` does not go below the data height of that cell.
    let d_floor = (d0 - (f64::from(figure.height) - min_cell)).max(0.5 * d0);
    let solve = |ratio: f64| {
        let gap = |d: f64| width_at(d) - ratio * height_at(d);
        let mut upper = d0;
        let mut upper_gap = gap(upper);
        while upper > d_floor {
            let lower = (upper - 1.0).max(d_floor);
            let lower_gap = gap(lower);
            if upper_gap == 0.0 || upper_gap.signum() != lower_gap.signum() {
                // Linear interpolation between the two samples.
                let t = upper_gap / (upper_gap - lower_gap);
                return Some(upper - t);
            }
            (upper, upper_gap) = (lower, lower_gap);
        }
        None
    };
    // The shapes up to the ISO portrait shape: width / height at least 1 / √2.
    let shapes = || {
        crate::style::FigureShape::ALL
            .into_iter()
            .filter(|shape| shape.ratio() >= std::f64::consts::FRAC_1_SQRT_2 - 1e-12)
    };
    let best = shapes()
        .filter_map(|shape| solve(shape.ratio()))
        .max_by(f64::total_cmp);
    let (cell, columns) = match best {
        Some(d) => (
            (f64::from(figure.height) + d - d0).round(),
            first.widths_at(d.round()),
        ),
        None => (f64::from(figure.height), first.widths_at(d0)),
    };
    let second = draw(cell, &columns, 0.0)?;
    // Without a solution, or when a legend wraps into another number of rows, the cell height
    // takes the rest of the way to a shape. A taller figure leaves empty bands above and below
    // each data area (the height added). A lower figure shrinks the data areas: the columns of
    // one screen scale shrink with them, and the width they free goes to two equal outer
    // margins, so no gap opens between the columns (the width removed, once per such column).
    // The shape with the smaller empty area wins. A lower shape that needs a cell lower than 200
    // pixels is out of reach; without a shape in reach, the view keeps its natural shape.
    let [width, height] = second.size;
    if shapes().any(|shape| ((width / height) / shape.ratio() - 1.0).abs() < 0.005) {
        return Ok(second.plot);
    }
    let scaled = first.scalable.iter().filter(|&&s| s).count().max(1) as f64;
    let cost = |t: f64| {
        if t >= height {
            Some(t - height)
        } else if (height - t) / rows <= cell - min_cell {
            Some(scaled * (height - t) / rows)
        } else {
            None
        }
    };
    let Some(target) = shapes()
        .map(|shape| width / shape.ratio())
        .filter_map(|t| cost(t).map(|c| (t, c)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(t, _)| t)
    else {
        // No shape is in reach: the view keeps its natural shape.
        return Ok(second.plot);
    };
    let snapped = (cell + (target - height) / rows).round();
    let (columns, margin) = if target < height {
        let tight = first.widths_at(second.data_height + snapped - cell);
        let margin = ((width - tight.iter().sum::<f64>()) / 2.0).max(0.0);
        (tight, margin)
    } else {
        (columns, 0.0)
    };
    Ok(draw(snapped, &columns, margin)?.plot)
}

/// Return the view that `layout(h)` draws when its height is nearest to `target` pixels, where `h`
/// is the change of the cell height in pixels, `rows` the number of grid rows, and `h` the first
/// guess.
///
/// The drawn height can differ from the linear model of `rows * h`: a stage legend or a heading
/// can wrap in a narrower column. Up to three corrections move `h` by the missing height over the
/// rows. A correction stops when it is below half a pixel per row or when `below_floor(h)` holds:
/// the cells are at their smallest height, so the view keeps the height that its floors need.
fn reach_height(
    target: f64,
    rows: f64,
    mut h: f64,
    below_floor: impl Fn(f64) -> bool,
    layout: impl Fn(f64) -> Result<StageLayout>,
) -> Result<StageLayout> {
    let mut drawn = layout(h)?;
    for _ in 0..3 {
        let step = ((target - drawn.size[1]) / rows).round();
        if step == 0.0 || below_floor(h.min(h + step)) {
            break;
        }
        h += step;
        drawn = layout(h)?;
    }
    Ok(drawn)
}

/// One drawn stage view and the widths that decide its shape.
struct StageLayout {
    /// The drawn view.
    plot: SvgPlot,
    /// Width and height in pixels.
    size: [f64; 2],
    /// Number of grid rows.
    rows: usize,
    /// Width of the widest panel of each grid column in pixels.
    panel_part: Vec<f64>,
    /// Width that the stage legend of each grid column needs in pixels (0 without one).
    legend_part: Vec<f64>,
    /// Whether the panels of each column have one screen scale and drop their side bands, so
    /// their width grows with the data height.
    scalable: Vec<bool>,
    /// Smallest width of each grid column in pixels: the margins of its panels beside the
    /// smallest data width of a canvas.
    axes_floor: Vec<f64>,
    /// Height of the data areas in pixels.
    data_height: f64,
    /// Smallest figure width in pixels: the particle-swarm legend in its columns (0 otherwise).
    legend_floor: f64,
}

impl StageLayout {
    /// Return the column widths when every data area is `d` pixels high (`d0` in this layout).
    fn widths_at(&self, d: f64) -> Vec<f64> {
        self.panel_part
            .iter()
            .zip(&self.legend_part)
            .zip(&self.scalable)
            .zip(&self.axes_floor)
            .map(|(((&p, &l), &scales), &floor)| {
                // A column narrows with its data areas down to its axes floor; below it, the
                // data areas keep that width and lose height only.
                let p = if scales {
                    (p + d - self.data_height).max(floor)
                } else {
                    p
                };
                p.max(l).ceil()
            })
            .collect()
    }

    /// Return the view width when every data area is `d` pixels high: the columns, or the
    /// particle-swarm legend when it is wider.
    fn width_at(&self, d: f64) -> f64 {
        let columns: f64 = self.widths_at(d).iter().sum();
        columns + 2.0 * legend_margin(columns, self.legend_floor)
    }
}

/// Return the width in pixels of each of the two outer margins that widen columns `columns`
/// pixels wide in total to the figure width `floor` (0 when the columns are wide enough).
///
/// The margins, not the columns, take the extra width, so no empty strip opens between columns.
fn legend_margin(columns: f64, floor: f64) -> f64 {
    ((floor - columns) / 2.0).max(0.0).ceil()
}

/// Return the drawn panel grid `[rows, columns]` of the data grid `grid` in the figure `figure`.
///
/// The panels keep their row-major order. The grid takes the columns of
/// [`fitted_columns`](crate::style::fitted_columns), so a narrow figure stacks the stages; at
/// `FigureColumn::Single`, columns of [`MIN_COMPACT_COLUMN_WIDTH`] pixels. A grid that `options`
/// sets keeps its columns.
fn drawn_grid(
    grid: [usize; 2],
    figure: &FigureOptions,
    options: &PopulationStageOptions,
) -> [usize; 2] {
    if options.number_of_rows.is_some() || options.number_of_columns.is_some() {
        return grid;
    }
    let columns = if figure.column == FigureColumn::Single {
        ((figure.width / MIN_COMPACT_COLUMN_WIDTH) as usize).clamp(1, grid[1].max(1))
    } else {
        crate::style::fitted_columns(figure.width, grid[1])
    };
    [(grid[0] * grid[1]).div_ceil(columns), columns]
}

/// Draw the stage view in the drawn grid `grid` with cells `figure.height` high.
///
/// Without `fixed`, each grid column is as wide as its widest panel and legend need: a panel with
/// one screen scale drops the empty side bands of a cell `figure.width` wide, so the gap between
/// two panels is the label margin only. With `fixed = (widths, margin)`, the columns take these
/// widths, and an empty outer margin of `margin` pixels lies left and right of them. A
/// particle-swarm legend wider than the columns widens both outer margins equally
/// ([`legend_margin`]).
fn stage_svg_at(
    history: &PopulationStageHistory<'_>,
    frame: Option<usize>,
    contour: Option<&ObjectiveGrid>,
    options: &PopulationStageOptions,
    figure: &FigureOptions,
    grid: [usize; 2],
    fixed: Option<(&[f64], f64)>,
) -> Result<StageLayout> {
    let sizes = StageText::of(figure.text());
    let view = build(history, frame, contour, options)?;
    let data = &view.data;
    let markers: usize = data
        .panels
        .iter()
        .flat_map(|p| &p.layers)
        .map(|l| l.points.len())
        .sum();
    if markers > figure.max_points {
        return Err(invalid(&format!(
            "the population stage view has {markers} design markers, more than figure.max_points"
        )));
    }
    let [rows, columns] = grid;
    if figure.width as f64 * columns as f64 > 32768.0 {
        return Err(invalid(
            "the population stage view exceeds 32768 pixels per side",
        ));
    }
    let backgrounds = match contour {
        Some(grid) => contour_backgrounds(grid)?,
        None => None,
    };

    // Panels first: their widths decide the column widths and their heights the row heights.
    let mut drawn = Vec::with_capacity(data.panels.len());
    let (mut plotted, mut skipped) = (0usize, 0usize);
    for (index, panel) in data.panels.iter().enumerate() {
        let width = fixed.map_or(figure.width as f64, |(w, _)| w[panel.cell % columns]);
        let body = draw_panel(
            &view,
            index,
            backgrounds.as_ref(),
            options,
            figure,
            sizes,
            (width, fixed.is_none()),
        )?;
        plotted += body.plotted;
        skipped += body.skipped;
        drawn.push(body);
    }
    // The legend texts of each panel, `None` for an entry that the view omits. A ring name that
    // found no free position in its panel joins the entry of its ring role. A static view omits
    // the entry of a step or of dashed links that the rings hide.
    let texts: Vec<Vec<Option<String>>> = data
        .panels
        .iter()
        .zip(&drawn)
        .enumerate()
        .map(|(index, (panel, body))| {
            panel
                .legend
                .iter()
                .enumerate()
                .map(|(i, entry)| {
                    let hidden = match view.legend_symbols[index][i] {
                        LegendSymbol::Step => body.hidden_step,
                        LegendSymbol::Links { dashed: true } => body.hidden_links,
                        _ => false,
                    };
                    if hidden {
                        return None;
                    }
                    let names: Vec<&str> = body
                        .moved_names
                        .iter()
                        .filter(|(role, _)| {
                            matches!(view.legend_symbols[index][i], LegendSymbol::Ring(r) if r == *role)
                        })
                        .map(|(_, name)| name.as_str())
                        .collect();
                    Some(
                        if names.is_empty() {
                            entry.text.clone()
                        } else {
                            named_entry(&entry.text, &join_names(&names))
                        },
                    )
                })
                .collect()
        })
        .collect();
    // A survivor count is measured with as many digits as the population size, so every frame
    // of an animation gets the same column widths.
    let digits = data.population_size.max(1).to_string().len();
    // At `FigureColumn::Single`, a stage legend keeps to its grid column: a wider entry breaks
    // into lines at spaces (`wrap_entry`), as in DesignOptPy.
    let entry_room = (figure.column == FigureColumn::Single)
        .then(|| f64::from(figure.width) - 24.0 - text_offset(sizes.entry));
    let entry_lines = |text: &str| -> Vec<String> {
        entry_room.map_or_else(
            || vec![text.to_string()],
            |room| wrap_entry(text, room, digits, sizes),
        )
    };
    // Widest legend text of a panel, measured with the survivor counts at their widest.
    let entries_width = |index: usize| {
        texts[index]
            .iter()
            .flatten()
            .flat_map(|text| entry_lines(&counted_width_text(text, digits)))
            .map(|line| text_offset(sizes.entry) + text_width(&sizes.markup(&line), sizes.entry))
            .fold(0.0, f64::max)
    };
    // The lines of the stage heading of a panel. At `FigureColumn::Single`, a heading wider than
    // its grid column breaks after its colon, such as "2. donor vectors:" above the formula.
    let heading_lines = |index: usize| -> Vec<String> {
        let heading = data.panels[index].heading.as_deref().unwrap_or_default();
        let room = (figure.column == FigureColumn::Single).then(|| f64::from(figure.width) - 24.0);
        match (room, heading.split_once(": ")) {
            (Some(room), Some((head, rest)))
                if text_width(&sizes.markup(heading), sizes.heading) > room =>
            {
                vec![format!("{head}:"), rest.to_string()]
            }
            _ => vec![heading.to_string()],
        }
    };
    let heading_width = |index: usize| {
        heading_lines(index)
            .iter()
            .map(|line| text_width(&sizes.markup(line), sizes.heading))
            .fold(0.0, f64::max)
    };
    // Height of the heading lines after the first one.
    let heading_extra =
        |index: usize| (heading_lines(index).len() - 1) as f64 * NOTE_LINE_STEP * sizes.heading;
    // Width of the heading and stage legend of a panel.
    let legend_width = |index: usize| entries_width(index).max(heading_width(index));
    // Height of a legend entry of `lines` lines: one legend row and a note line per extra line.
    let entry_height =
        |lines: usize| sizes.legend_row + (lines.max(1) - 1) as f64 * NOTE_LINE_STEP * sizes.entry;
    // Each column needs the width of its widest panel and of its stage legend. The legend starts
    // at the left edge of the axes and moves left in a narrow column.
    let mut panel_part = vec![0.0f64; columns];
    let mut legend_part = vec![0.0f64; columns];
    let mut scalable = vec![true; columns];
    let mut axes_floor = vec![0.0f64; columns];
    let mut data_height = 0.0f64;
    for (index, (panel, body)) in data.panels.iter().zip(&drawn).enumerate() {
        let c = panel.cell % columns;
        panel_part[c] = panel_part[c].max(body.width);
        axes_floor[c] =
            axes_floor[c].max(body.width - body.data_width + crate::frame::MIN_DATA_WIDTH);
        scalable[c] &= body.fitted;
        data_height = data_height.max(body.data_height);
        if panel.heading.is_some() {
            legend_part[c] = legend_part[c].max(legend_width(index) + 24.0);
        }
    }
    // The particle-swarm legend needs room for two columns when the cells give it, else for one.
    let legend_floor = match data.panels.first() {
        Some(first) if data.stage == PopulationStage::ParticleSwarm && !first.legend.is_empty() => {
            let floor = |n: usize| {
                swarm_legend_columns(&first.legend, n, sizes)
                    .1
                    .iter()
                    .sum::<f64>()
                    - LEGEND_COLUMN_GAP * sizes.entry
                    + 24.0
            };
            let two = floor(2.min(first.legend.len()));
            if two <= f64::from(figure.width) * columns as f64 {
                two
            } else {
                floor(1)
            }
        }
        _ => 0.0,
    };
    let column_width: Vec<f64> = match fixed {
        Some((widths, _)) => widths.to_vec(),
        None => panel_part
            .iter()
            .zip(&legend_part)
            .map(|(p, l)| p.max(*l).ceil())
            .collect(),
    };
    let margin = fixed
        .map_or(0.0, |(_, margin)| margin)
        .max(legend_margin(column_width.iter().sum(), legend_floor));
    let column_x: Vec<f64> = column_width
        .iter()
        .scan(margin, |x, w| {
            let left = *x;
            *x += w;
            Some(left)
        })
        .collect();
    let figure_width: f64 = (column_width.iter().sum::<f64>() + 2.0 * margin).max(200.0);
    let text_room = figure_width - 24.0;
    // Title lines, broken at spaces to fit the figure width.
    let head = |lines: &mut Vec<String>| {
        if !figure.title.is_empty() {
            lines[0] = figure.title.clone();
        }
    };
    let mut lines = data.title.clone();
    head(&mut lines);
    let title: Vec<String> = lines
        .iter()
        .flat_map(|line| wrap(line, text_room, sizes.title, sizes.interpreter))
        .collect();
    let reserved = if view.animated {
        // Every frame reserves the height of the longest title of all records.
        let (_, _, note) = resolve_pairs(data.stage, view.names.len(), options)?;
        history
            .records
            .iter()
            .map(|record| {
                let mut lines = record_title(record, &note);
                head(&mut lines);
                lines
                    .iter()
                    .map(|line| wrap(line, text_room, sizes.title, sizes.interpreter).len())
                    .sum::<usize>()
            })
            .max()
            .unwrap_or(0)
            .max(title.len())
    } else {
        title.len()
    };
    let mut row_height = vec![0.0f64; rows];
    for (panel, body) in data.panels.iter().zip(&drawn) {
        let r = panel.cell / columns;
        row_height[r] = row_height[r].max(body.height);
    }

    let mut svg = String::new();
    let mut y = 8.0;
    for (i, line) in title.iter().enumerate() {
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"{}\">{}</text>",
            figure_width / 2.0,
            y + sizes.title_line * (i + 1) as f64 - 5.0,
            sizes.title,
            sizes.markup(line)
        )
        .unwrap();
    }
    y += sizes.title_line * reserved as f64 + 6.0;
    // The legends are drawn after the panels, because each band overlaps the empty top margin
    // of the panels below it (`LEGEND_OVERLAP`) and a panel paints its own background.
    let mut legends = String::new();
    // Legend of the whole particle-swarm figure: entries in two columns, filled top to bottom, so
    // the five base marks form one column and the four marks of the highlighted particle the
    // other. It starts at the left edge of the first axes, as the stage legends do.
    let swarm = data.stage == PopulationStage::ParticleSwarm;
    if swarm && let Some(first) = data.panels.first() {
        let count = first.legend.len();
        let layout = |n: usize| swarm_legend_columns(&first.legend, n, sizes);
        let (rows, widths) = (1..=2.min(count.max(1)))
            .rev()
            .map(layout)
            .find(|(_, w)| {
                w.iter().sum::<f64>() - LEGEND_COLUMN_GAP * sizes.entry <= figure_width - 24.0 + 0.5
            })
            .unwrap_or_else(|| layout(1));
        let total = widths.iter().sum::<f64>() - LEGEND_COLUMN_GAP * sizes.entry;
        let start = column_x[first.cell % columns] + drawn.first().map_or(12.0, |d| d.axes_left);
        let mut x = start.min(figure_width - 12.0 - total).max(12.0);
        for (c, column_width) in widths.iter().enumerate() {
            for (r, i) in (c * rows..((c + 1) * rows).min(count)).enumerate() {
                let middle = y + r as f64 * sizes.legend_row + sizes.legend_row / 2.0;
                draw_entry(
                    &mut legends,
                    &view,
                    (0, i),
                    (x, middle),
                    (&[first.legend[i].text.clone()], !first.legend[i].present),
                    sizes,
                );
            }
            x += column_width;
        }
        if count > 0 {
            y += rows as f64 * sizes.legend_row + 8.0 - LEGEND_OVERLAP;
        }
    }
    // Stage legends: one column above each stage panel of the first pair. The legends of one
    // panel row have one height, the height of the tallest.
    let legend_height = |index: usize| {
        sizes.legend_row
            + heading_extra(index)
            + texts[index]
                .iter()
                .flatten()
                .map(|text| entry_height(entry_lines(text).len()))
                .sum::<f64>()
    };
    let band = |r: usize| {
        if swarm {
            return 0.0;
        }
        (0..data.panels.len())
            .filter(|&k| data.panels[k].heading.is_some() && data.panels[k].cell / columns == r)
            .map(legend_height)
            .fold(None, |top: Option<f64>, h| {
                Some(top.map_or(h, |t| t.max(h)))
            })
            .map_or(0.0, |h| h + 6.0)
    };
    let mut band_top = Vec::with_capacity(rows);
    let mut row_top = Vec::with_capacity(rows);
    for (r, height) in row_height.iter().enumerate() {
        let overlap = if band(r) > 0.0 { LEGEND_OVERLAP } else { 0.0 };
        // One heading line of space under the axis label of the row above, so a stage heading
        // does not read as part of the panel above it.
        if r > 0 && band(r) > 0.0 {
            y += sizes.heading;
        }
        // Move the first headings into the space above the plots, away from the title.
        let title_gap = if r == 0 && band(r) > 0.0 { 12.0 } else { 0.0 };
        if figure.column == FigureColumn::Single {
            // Compact panels have no spare top margin.
            y += title_gap;
            band_top.push(y);
        } else {
            band_top.push(y + title_gap);
        }
        row_top.push(y + band(r) - overlap);
        y += band(r) - overlap + height;
    }
    for (index, (panel, body)) in data.panels.iter().zip(&drawn).enumerate() {
        let r = panel.cell / columns;
        let x = column_x[panel.cell % columns];
        crate::panels::nest(
            &mut svg,
            &body.content,
            index,
            x,
            row_top[r],
            (body.width as u32, body.height as u32),
            (body.width as u32, body.height as u32),
        );
        // The heading and the legend block are centered over the data area, as in DesignOptPy,
        // and move inward until they fit their column with 12 pixels to spare.
        let entries = entries_width(index);
        let (column_left, column_right) = (x, x + column_width[panel.cell % columns]);
        let fit = |center: f64, width: f64| {
            (center - width / 2.0)
                .min(column_right - 12.0 - width)
                .max(column_left + 12.0)
                + width / 2.0
        };
        let center = x + body.axes_left + body.data_width / 2.0;
        let axes_left = fit(center, entries) - entries / 2.0;
        if panel.heading.is_some() {
            let top = band_top[r];
            let x = fit(center, heading_width(index));
            for (k, line) in heading_lines(index).iter().enumerate() {
                write!(
                    legends,
                    "<text x=\"{x:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"{}\">{}</text>",
                    top + sizes.legend_row / 2.0
                        + sizes.heading * 0.35
                        + k as f64 * NOTE_LINE_STEP * sizes.heading,
                    sizes.heading,
                    sizes.markup(line)
                )
                .unwrap();
            }
            let mut entry_top = top + sizes.legend_row + heading_extra(index);
            for (i, (entry, text)) in panel.legend.iter().zip(&texts[index]).enumerate() {
                let Some(text) = text else { continue };
                let lines = entry_lines(text);
                draw_entry(
                    &mut legends,
                    &view,
                    (index, i),
                    (axes_left, entry_top + sizes.legend_row / 2.0),
                    (&lines, !entry.present),
                    sizes,
                );
                entry_top += entry_height(lines.len());
            }
        }
    }
    svg.push_str(&legends);
    y += 6.0;
    let faded = view.animated
        && data
            .panels
            .iter()
            .any(|p| p.legend.iter().any(|e| !e.present));
    // Footnotes: the notes of the record, the contour note, the stack-count definition, and in
    // frames a reserved line for the faded-entry note, drawn only when this frame fades an entry.
    // Frames also reserve the lines of the longest notes of all records.
    let mut lines: Vec<(String, bool)> = Vec::new();
    let record_lines = |notes: &[String]| -> Vec<String> {
        notes
            .iter()
            .flat_map(|note| note.split('\n'))
            .flat_map(|line| wrap(line, text_room, sizes.note, sizes.interpreter))
            .collect()
    };
    let shown_notes = record_lines(&data.notes);
    let blank = if view.animated {
        history
            .records
            .iter()
            .map(|record| record_lines(&record_notes(record)).len())
            .max()
            .unwrap_or(0)
            .saturating_sub(shown_notes.len())
    } else {
        0
    };
    lines.extend(shown_notes.into_iter().map(|l| (l, true)));
    // A static view moves a donor step name or a stack count without a free position into a
    // footnote line.
    for line in drawn.iter().flat_map(|body| &body.moved_notes) {
        lines.extend(
            wrap(line, text_room, sizes.note, sizes.interpreter)
                .into_iter()
                .map(|l| (l, true)),
        );
    }
    lines.extend((0..blank).map(|_| (String::new(), false)));
    // The contour line explains the background, so it follows the notes about the marks.
    if let Some(backgrounds) = &backgrounds {
        // Without a level line in any panel, the light-to-dark rule describes nothing visible.
        let crossed = data.panels.iter().any(|panel| {
            backgrounds[usize::from(panel.pair[0] != 0)]
                .level_inside(panel.x_limits, panel.y_limits)
        });
        let note = if crossed { CONTOUR_NOTE } else { ONE_BAND_NOTE };
        lines.extend(
            wrap(note, text_room, sizes.note, sizes.interpreter)
                .into_iter()
                .map(|l| (l, true)),
        );
    }
    if let Some(footnote) = &data.footnote {
        lines.extend(
            wrap(footnote, text_room, sizes.note, sizes.interpreter)
                .into_iter()
                .map(|l| {
                    (
                        l,
                        !view.adaptive
                            || data
                                .panels
                                .iter()
                                .any(|panel| !panel.stack_notes.is_empty()),
                    )
                }),
        );
    }
    if view.animated {
        lines.extend(
            wrap(FADED_NOTE, text_room, sizes.note, sizes.interpreter)
                .into_iter()
                .map(|l| (l, faded)),
        );
    }
    if view.adaptive {
        // Keep the frame height constant, with unused note space below the visible lines.
        lines.sort_by_key(|(_, shown)| !shown);
    }
    let mut foot = String::new();
    for (line, shown) in lines {
        y += sizes.foot_line;
        if shown {
            write!(
                foot,
                "<text x=\"{:.1}\" y=\"{y:.1}\" text-anchor=\"middle\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{}</text>",
                figure_width / 2.0,
                sizes.note,
                sizes.markup(&line)
            )
            .unwrap();
        }
    }
    // The count note appears only when a marker has a nonfinite coordinate; its line is always
    // reserved, so every frame of a history keeps one height.
    y += sizes.foot_line;
    let height = (y + 8.0).round();
    if height > 32768.0 {
        return Err(invalid(
            "the population stage view exceeds 32768 pixels per side",
        ));
    }
    if skipped > 0 {
        write!(
            foot,
            "<text x=\"{:.1}\" y=\"{y:.1}\" text-anchor=\"middle\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{}</text>",
            figure_width / 2.0,
            sizes.note,
            crate::frame::count_note("design markers", plotted, skipped)
        )
        .unwrap();
    }
    let document = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{height}\" viewBox=\"0 0 {w} {height}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/><g font-family=\"{FONT_FAMILY}\" font-size=\"{}\" fill=\"{TEXT}\">{svg}{foot}</g></svg>",
        crate::figure_name(title.first().map_or("", String::as_str), || {
            "Population stages".into()
        }),
        sizes.axes,
        w = figure_width,
    );
    Ok(StageLayout {
        plot: SvgPlot {
            svg: document,
            plotted,
            skipped,
            hidden_back_faces: 0,
        },
        size: [figure_width, height],
        rows,
        panel_part,
        legend_part,
        scalable,
        axes_floor,
        data_height,
        legend_floor,
    })
}

/// One drawn panel: nested SVG content, size, axes position, and marker counts.
struct DrawnPanel {
    /// Panel document without its root element.
    content: String,
    /// Panel width in pixels.
    width: f64,
    /// Panel height in pixels.
    height: f64,
    /// Left edge of the data area in panel pixels.
    axes_left: f64,
    /// Height of the data area in pixels.
    data_height: f64,
    /// Width of the data area in pixels.
    data_width: f64,
    /// True when the panel has one screen scale or a square zoomed data area, so its width
    /// follows its data height.
    fitted: bool,
    /// Finite drawn markers.
    plotted: usize,
    /// Markers with a nonfinite coordinate.
    skipped: usize,
    /// Ring names without a free position in a static view, with the ring role: the legend entry
    /// of the role carries them instead of the panel.
    moved_names: Vec<(RingRole, String)>,
    /// Footnote lines of a static view: a donor step name without a free position in a
    /// single-column view, `"r1, donor: step ({dx}, {dy}) in ({x}, {y})"`, and a stack count
    /// without a free position, `"stack at ({x}, {y}) = ({a}, {b}): {counts}"`, with the axis
    /// names and the counts of the note.
    moved_notes: Vec<String>,
    /// True in a static view when the step arrow is shorter than a ring diameter, so the rings
    /// hide it.
    hidden_step: bool,
    /// True in a static view when every dashed link is shorter than a ring diameter.
    hidden_links: bool,
}

/// Break a line into lines of at most `width` pixels in a serif font of `size`. A line breaks
/// after its semicolons, so each clause stays whole, when that takes at most one line more than
/// breaks at spaces; otherwise it breaks at spaces. A word wider than `width` keeps its own line.
fn wrap(text: &str, width: f64, size: f64, interpreter: TextInterpreter) -> Vec<String> {
    let fits = |line: &str| text_width(&crate::label_markup(line, interpreter), size) <= width;
    let mut lines: Vec<String> = Vec::new();
    for clause in text.split_inclusive("; ") {
        let clause = clause.trim_end();
        match lines.last_mut() {
            Some(last) if fits(&format!("{last} {clause}")) => {
                last.push(' ');
                last.push_str(clause);
            }
            _ => lines.extend(wrap_words(clause, width, size, interpreter)),
        }
    }
    let plain = wrap_words(text, width, size, interpreter);
    if lines.is_empty() || lines.len() > plain.len() + 1 {
        plain
    } else {
        lines
    }
}

/// Break a line at spaces into lines of at most `width` pixels (see [`wrap`]). A mathematics span
/// and a parenthesis of at most 40 characters stay on one line.
fn wrap_words(text: &str, width: f64, size: f64, interpreter: TextInterpreter) -> Vec<String> {
    let mut words: Vec<String> = Vec::new();
    let mut open: Option<usize> = None;
    let mut in_math = false;
    let mut offset = 0;
    for word in text.split(' ') {
        let rest = &text[offset..];
        offset += word.len() + 1;
        match open {
            Some(start) => {
                let joined = format!("{} {word}", words[start]);
                words[start] = joined;
            }
            None => words.push(word.to_string()),
        }
        let last = words.len() - 1;
        if crate::math_delimiters(&words[last]) % 2 == 1 {
            // A mathematics span opens: the next words join this one until it closes.
            open = Some(last);
            in_math = true;
        } else if word.contains('(') && !word.contains(')') && !in_math {
            // A parenthesis opens: the next words join this one until it closes.
            let short = rest.find(')').is_some_and(|end| end <= 40);
            open = short.then_some(last);
        } else if word.contains(')') || in_math {
            open = None;
            in_math = false;
        }
    }
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in &words {
        let candidate = if line.is_empty() {
            word.to_string()
        } else {
            format!("{line} {word}")
        };
        if !line.is_empty()
            && text_width(&crate::label_markup(&candidate, interpreter), size) > width
        {
            lines.push(std::mem::replace(&mut line, word.to_string()));
        } else {
            line = candidate;
        }
    }
    lines.push(line);
    lines
}

/// Return the rows and the column widths in pixels of a particle-swarm legend of `entries` in
/// `n` columns, filled top to bottom, with the entry text of `sizes`.
fn swarm_legend_columns(
    entries: &[StageLegendEntry],
    n: usize,
    sizes: StageText,
) -> (usize, Vec<f64>) {
    let count = entries.len();
    let rows = count.div_ceil(n.max(1));
    let widths = (0..n)
        .map(|c| {
            (c * rows..((c + 1) * rows).min(count))
                .map(|i| entry_width(&sizes.markup(&entries[i].text), sizes.entry))
                .fold(0.0, f64::max)
        })
        .collect();
    (rows, widths)
}

/// Return the text that measures the width of a legend entry: a survivor count after `": "`
/// becomes `digits` zeros, so the width does not change with the count.
fn counted_width_text(text: &str, digits: usize) -> String {
    match text.rsplit_once(": ") {
        Some((role, count)) if count.chars().all(|c| c.is_ascii_digit()) => {
            format!("{role}: {}", "0".repeat(digits))
        }
        _ => text.to_string(),
    }
}

/// Break legend entry `text` into lines of at most `width` pixels at spaces, for entry text of
/// `sizes`. The breaks are those of the text whose survivor count has `digits` digits
/// ([`counted_width_text`]), so every frame of an animation breaks an entry at the same words.
fn wrap_entry(text: &str, width: f64, digits: usize, sizes: StageText) -> Vec<String> {
    let measured = wrap_words(
        &counted_width_text(text, digits),
        width,
        sizes.entry,
        sizes.interpreter,
    );
    let mut words = text.split(' ');
    let mut lines: Vec<String> = measured
        .iter()
        .map(|line| {
            line.split(' ')
                .filter_map(|_| words.next())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect();
    if let Some(last) = lines.last_mut() {
        for word in words {
            last.push(' ');
            last.push_str(word);
        }
    }
    lines
}

/// Return the legend width of one entry with the text markup `text` of `size` pixels: symbol, gap,
/// text, and the column gap before the next entry.
fn entry_width(text: &str, size: f64) -> f64 {
    text_offset(size) + text_width(text, size) + LEGEND_COLUMN_GAP * size
}

/// Return the offset in pixels from the symbol start of a legend entry to its text, for entry text
/// of `size` pixels: the legend handle length of the crate ([`handle_width`]) and the handle gap.
fn text_offset(size: f64) -> f64 {
    handle_width(size) + LEGEND_HANDLE_GAP * size
}

/// Return the class attribute of a role text: lowercase, spaces as hyphens, other punctuation
/// removed (`velocity (displacement)` gives `velocity-displacement`).
fn class_name(role: &str) -> String {
    let mut class = String::new();
    for c in role.chars() {
        if c.is_alphanumeric() {
            class.extend(c.to_lowercase());
        } else if c == ' ' && !class.ends_with('-') {
            class.push('-');
        }
    }
    class.trim_matches('-').to_string()
}

/// Return the objective backgrounds of a grid: design variable 0 across (first) and design
/// variable 1 across (second, for reversed panels), at up to six quantile levels, or six evenly
/// spaced levels; `None` for a constant field.
fn contour_backgrounds(grid: &ObjectiveGrid) -> Result<Option<[ObjectiveBackground; 2]>> {
    let mut values: Vec<f64> = grid.values.iter().copied().collect();
    values.sort_by(f64::total_cmp);
    // The grid values are finite (checked with the history), so a constant field has
    // `high == low` and draws no contour.
    let (low, high) = (values[0], values[values.len() - 1]);
    if high <= low {
        return Ok(None);
    }
    // Six levels at evenly spaced quantiles (k / 7, k = 1..=6), rounded to three significant
    // digits, distinct, and strictly inside the sampled range: each band between two levels
    // covers about the same area of the panel.
    let mut levels: Vec<f64> = (1..=6)
        .map(|k| {
            let q = super::quantile(&values, k as f64 / 7.0);
            format!("{q:.2e}").parse::<f64>().unwrap_or(q)
        })
        .filter(|&v| v > low && v < high)
        .collect();
    levels.sort_by(f64::total_cmp);
    levels.dedup();
    if levels.len() < 2 {
        levels = (1..=6)
            .map(|k| low + k as f64 * (high - low) / 7.0)
            .collect();
        levels.dedup();
    }
    // The caller already holds the whole grid, so the work bounds follow its size: every cell
    // holds two triangles, and each triangle gives at most one segment per level.
    let cell_levels = (grid.x.len() - 1) * (grid.y.len() - 1) * levels.len();
    let defaults = FieldLimits::default();
    let limits = FieldLimits {
        max_nodes: defaults.max_nodes.max(grid.values.len()),
        max_cell_levels: defaults.max_cell_levels.max(cell_levels),
        max_primitives: defaults.max_primitives.max(2 * cell_levels),
    };
    let across =
        LandscapeGrid::from_values(0, 1, grid.x.clone(), grid.y.clone(), grid.values.clone())?;
    let reversed = LandscapeGrid::from_values(
        1,
        0,
        grid.y.clone(),
        grid.x.clone(),
        grid.values.t().to_owned(),
    )?;
    Ok(Some([
        across.background(&levels, &limits)?,
        reversed.background(&levels, &limits)?,
    ]))
}

/// Draw the marker of a layer style at `(x, y)` with radius `radius`.
///
/// A triangle (trial vector, mutated candidate) points up, as in DesignOptPy; the crate-wide
/// triangle points down. The view draws no gap marks, so an open upward triangle here is always a
/// discarded candidate.
fn draw_mark(svg: &mut String, style: &LayerStyle, x: f64, y: f64, radius: f64) {
    if style.shape == Shape::Triangle {
        // The area equals that of a circle of `radius`, as for every marker of the crate.
        let side = radius * 2.694;
        let h = side * 0.866;
        let points = format!(
            "M{x:.2},{:.2}L{:.2},{:.2}L{:.2},{:.2}Z",
            y - h * 2.0 / 3.0,
            x + side / 2.0,
            y + h / 3.0,
            x - side / 2.0,
            y + h / 3.0
        );
        let alpha = if style.opacity < 1.0 {
            format!(" opacity=\"{:.2}\"", style.opacity)
        } else {
            String::new()
        };
        match style.fill {
            Fill::Filled { color, edge } => write!(
                svg,
                "<path d=\"{points}\" fill=\"{}\"{}{alpha}/>",
                hex(color),
                edge.map(|e| format!(" stroke=\"{}\" stroke-width=\"0.8\"", hex(e)))
                    .unwrap_or_default()
            ),
            Fill::Open { color, width } => write!(
                svg,
                "<path d=\"{points}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{width:.2}\"{alpha}/>",
                hex(color)
            ),
        }
        .unwrap();
        return;
    }
    match style.fill {
        // A faded marker keeps its edge at full opacity, so it stays visible on a dark band.
        Fill::Filled {
            color,
            edge: Some(edge),
        } if style.opacity < 1.0 => {
            marker_with_edge(svg, style.shape, x, y, radius, color, style.opacity, None);
            open_marker_svg(svg, style.shape, x, y, radius, edge, 0.8, None, 1.0);
        }
        Fill::Filled { color, edge } => {
            marker_with_edge(svg, style.shape, x, y, radius, color, style.opacity, edge);
        }
        Fill::Open { color, width } => open_marker_svg(
            svg,
            style.shape,
            x,
            y,
            radius,
            color,
            width,
            None,
            style.opacity,
        ),
    }
}

/// Return the dash array of a ring role, or `None` for a solid ring.
fn ring_dash(role: RingRole) -> Option<&'static str> {
    match role {
        RingRole::Member | RingRole::Next => Some(RING_DASHED),
        RingRole::Donor | RingRole::Child => Some(RING_DOTTED),
        _ => None,
    }
}

/// Draw one highlight ring of `role` at `(x, y)`: a white halo under a near-black open circle or
/// square. A square is inscribed in a circle of `radius`.
fn draw_ring(svg: &mut String, role: RingRole, x: f64, y: f64, radius: f64) {
    draw_ring_part(svg, role, x, y, radius, true);
    draw_ring_part(svg, role, x, y, radius, false);
}

/// Draw the white halo (`halo`) or the near-black outline of one highlight ring (see
/// [`draw_ring`]). A panel draws every halo before any outline, so the halo of one ring does not
/// erase the outline of another.
fn draw_ring_part(svg: &mut String, role: RingRole, x: f64, y: f64, radius: f64, halo: bool) {
    let (shape, r) = if role.is_square() {
        (Shape::Square, radius / (2f64.sqrt() * 0.886))
    } else {
        (Shape::Circle, radius)
    };
    if halo {
        open_marker_svg(svg, shape, x, y, r, BACKGROUND_COLOR, 4.7, None, 1.0);
    } else {
        open_marker_svg(
            svg,
            shape,
            x,
            y,
            r,
            HIGHLIGHT_COLOR,
            1.73,
            ring_dash(role),
            1.0,
        );
    }
}

/// Return a value with its sign and two significant digits, such as `+0.012` or `−0.3`: fixed
/// point down to 1e-6 in magnitude, scientific below; zero or a nonfinite value gives `0`.
fn signed(value: f64) -> String {
    if value == 0.0 || !value.is_finite() {
        return "0".into();
    }
    let digits = 1 - value.abs().log10().floor() as i32;
    let text = if digits <= 6 {
        format!("{value:+.*}", digits.max(0) as usize)
    } else {
        format!("{value:+.1e}")
    };
    text.replace('-', "−")
}

/// Draw an arrow from `start` to `end` in screen coordinates with a filled head of `head` pixels.
/// An arrow shorter than half a pixel draws nothing.
fn draw_arrow(
    svg: &mut String,
    start: (f64, f64),
    end: (f64, f64),
    color: [u8; 3],
    width: f64,
    head: f64,
    opacity: f64,
) {
    let (dx, dy) = (end.0 - start.0, end.1 - start.1);
    let length = dx.hypot(dy);
    if length.is_nan() || length <= 0.5 {
        return;
    }
    let (ux, uy) = (dx / length, dy / length);
    let head = head.min(0.6 * length);
    let base = (end.0 - ux * head, end.1 - uy * head);
    let half = 0.45 * head;
    let alpha = if opacity < 1.0 {
        format!(" opacity=\"{opacity:.2}\"")
    } else {
        String::new()
    };
    write!(
        svg,
        "<path d=\"M{:.2},{:.2}L{:.2},{:.2}\" stroke=\"{c}\" stroke-width=\"{width:.2}\" fill=\"none\"{alpha}/><path d=\"M{:.2},{:.2}L{:.2},{:.2}L{:.2},{:.2}Z\" fill=\"{c}\"{alpha}/>",
        start.0,
        start.1,
        base.0 + ux * 0.5,
        base.1 + uy * 0.5,
        end.0,
        end.1,
        base.0 - uy * half,
        base.1 + ux * half,
        base.0 + uy * half,
        base.1 - ux * half,
        c = hex(color),
    )
    .unwrap();
}

/// Contributor panels can fit up to seven roles. Keep the same compact ring for
/// every source and its legend key, including frames where two sources coincide.
fn panel_ring_radius(view: &StageView, index: usize) -> f64 {
    let radius = view.base_radius * RING_AREA.sqrt();
    if view.data.panels[index]
        .highlight
        .rings
        .iter()
        .any(|r| r.role == RingRole::Child)
    {
        // Leave a clear band around the points of the child star.
        1.6f64.sqrt() * radius
    } else if view.adaptive
        && view.data.panels[index]
            .highlight
            .rings
            .iter()
            .any(|r| r.role == RingRole::Member)
    {
        0.8 * radius
    } else {
        radius
    }
}

/// Draw legend entry `entry` of panel `panel` (`(panel, entry)`) with its symbol at `x` and its
/// text `lines` of `size` pixels after it, the first line centered on `middle` (`(x, middle)`);
/// the symbol is centered on all lines. A faded entry takes the opacity of an absent entry. The
/// symbol is [`handle_width`] long; a marker or ring symbol has the radius of its plotted marks,
/// one glyph at the handle center ([`handle_center`]).
fn draw_entry(
    svg: &mut String,
    view: &StageView,
    (panel, entry): (usize, usize),
    (x, first): (f64, f64),
    (lines, faded): (&[String], bool),
    sizes: StageText,
) {
    let size = sizes.entry;
    let step = NOTE_LINE_STEP * size;
    let middle = first + (lines.len().max(1) - 1) as f64 * step / 2.0;
    let length = handle_width(size);
    if faded {
        write!(svg, "<g opacity=\"{ABSENT_ENTRY_ALPHA:.2}\">").unwrap();
    }
    let styles = &view.layer_styles[panel];
    match view.legend_symbols[panel][entry] {
        LegendSymbol::Layer(i) => {
            let style = &styles[i];
            let radius = view.base_radius * style.area.sqrt();
            draw_mark(svg, style, handle_center(x, size), middle, radius);
        }
        LegendSymbol::Connector { dashed } => write!(
            svg,
            "<path d=\"M{x:.2},{middle:.2}h{length:.2}\" stroke=\"{}\" stroke-width=\"1.33\" fill=\"none\"{}/>",
            hex(PHASE_COLOR),
            if dashed {
                " stroke-dasharray=\"4 2\""
            } else {
                ""
            }
        )
        .unwrap(),
        LegendSymbol::Ring(role) => draw_ring(
            svg,
            role,
            x + length / 2.0,
            middle,
            panel_ring_radius(view, panel) * if view.adaptive && role == RingRole::Trial { 2f64.sqrt() } else { 1.0 },
        ),
        LegendSymbol::Links { dashed } => write!(
            svg,
            "<path d=\"M{x:.2},{middle:.2}h{length:.2}\" stroke=\"{}\" stroke-width=\"{}\" fill=\"none\"{}/>",
            hex(HIGHLIGHT_COLOR),
            if dashed { "1.2" } else { "1.87" },
            if dashed {
                " stroke-dasharray=\"3 1.8\""
            } else {
                ""
            }
        )
        .unwrap(),
        LegendSymbol::Arrow => draw_arrow(
            svg,
            (x + 2.0, middle),
            (x + length - 2.0, middle),
            NEUTRAL_COLOR,
            1.2,
            8.0,
            0.85,
        ),
        LegendSymbol::Step => draw_arrow(
            svg,
            (x + 2.0, middle),
            (x + length - 2.0, middle),
            HIGHLIGHT_COLOR,
            2.4,
            9.0,
            1.0,
        ),
    }
    for (k, line) in lines.iter().enumerate() {
        write!(
            svg,
            "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"{size}\">{}</text>",
            x + text_offset(size),
            first + k as f64 * step + size * 0.35,
            sizes.markup(line)
        )
        .unwrap();
    }
    if faded {
        svg.push_str("</g>");
    }
}

/// Append a polyline path in screen coordinates, broken at nonfinite points.
fn polyline_path(path: &mut String, canvas: &Canvas, points: &[[f64; 2]]) {
    let mut open = false;
    for p in points {
        if !(p[0].is_finite() && p[1].is_finite()) {
            open = false;
            continue;
        }
        let (x, y) = canvas.point(p[0], p[1]);
        write!(path, "{}{x:.2},{y:.2}", if open { "L" } else { "M" }).unwrap();
        open = true;
    }
}

/// A box in SVG pixels: `[left, top, right, bottom]`.
type Rect = [f64; 4];

/// A leader in page pixels: from its mark to the nearest point of its text box.
type Leader = [(f64, f64); 2];

/// Distances in pixels from a ring or stack to its label, nearest first. A grid over the panel
/// follows them (see [`place_labels`]).
const LABEL_DISTANCES: [f64; 7] = [8.0, 14.0, 21.0, 30.0, 42.0, 56.0, 72.0];

/// Distance in pixels that a name or count keeps from the axes edges and the edge triangles.
const LABEL_INSET: f64 = 4.0;

/// Clear space between two labels, in font sizes, so two names never read as one phrase.
const LABEL_GAP: f64 = 0.6;

/// Distance in pixels between the points sampled along a line obstacle.
const SAMPLE_SPACING: f64 = 3.0;

/// Page-space obstacles of the labels of one panel, in pixels.
#[derive(Default)]
struct Obstacles {
    /// Center and outer radius of each drawn marker and edge triangle.
    marks: Vec<[f64; 3]>,
    /// Center and radius of each highlight ring or square.
    rings: Vec<[f64; 3]>,
    /// Points along the lines that a label must not cover: highlight links, the step and
    /// velocity arrows, the bounds outline, and the leaders placed before.
    lines: Vec<(f64, f64)>,
    /// Points along the grey connector lines. A label covers them only when no position is free
    /// of them.
    soft: Vec<(f64, f64)>,
}

/// Append points every [`SAMPLE_SPACING`] pixels along the segment from `a` to `b`.
fn sample_line(out: &mut Vec<(f64, f64)>, a: (f64, f64), b: (f64, f64)) {
    let length = (b.0 - a.0).hypot(b.1 - a.1);
    if !length.is_finite() {
        return;
    }
    let steps = ((length / SAMPLE_SPACING).ceil() as usize).clamp(1, 2000);
    out.extend((0..=steps).map(|k| {
        let t = k as f64 / steps as f64;
        (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
    }));
}

/// One label of a panel: the point it names, and its text forms, fewest lines first, with the
/// width of each.
struct Label {
    /// Index of the stack count, including a count joined to a ring name.
    stack: Option<usize>,
    joined: bool,
    point: (f64, f64),
    forms: Vec<Vec<String>>,
    widths: Vec<f64>,
}

/// The chosen position of a label: its text form and text box, and whether it is free (no
/// conflict, see [`place_labels`]).
#[derive(Clone, Copy)]
struct Spot {
    form: usize,
    rect: Rect,
    free: bool,
}

/// Split `text` at the space nearest its middle into two lines; a text without a space stays one line.
fn two_lines(text: &str) -> Vec<&str> {
    let middle = text.len() / 2;
    text.match_indices(' ')
        .map(|(at, _)| at)
        .min_by_key(|at| at.abs_diff(middle))
        .map_or_else(|| vec![text], |at| vec![&text[..at], &text[at + 1..]])
}

/// Return the text forms of a label, fewest lines first: the text on one line, then a list of
/// names one name per line (a numbered group such as "members 1, 2" stays whole), or another
/// text of three or more words at the space nearest its middle.
fn text_forms(text: &str) -> Vec<Vec<String>> {
    let mut forms = vec![vec![text.to_string()]];
    let breaks: Vec<usize> = text
        .match_indices(", ")
        .map(|(at, _)| at)
        .filter(|&at| text[at + 2..].starts_with(|c: char| c.is_alphabetic()))
        .collect();
    if !breaks.is_empty() {
        let mut lines = Vec::new();
        let mut start = 0;
        for at in breaks {
            lines.push(text[start..=at].to_string());
            start = at + 2;
        }
        lines.push(text[start..].to_string());
        forms.push(lines);
    } else if let Some(count) = text.strip_prefix("trial + ") {
        forms.push(vec!["trial".into(), format!("+ {count}")]);
    } else if text.matches(' ').count() >= 2 {
        forms.push(two_lines(text).into_iter().map(String::from).collect());
    }
    forms
}

/// Return the point of `rect` nearest to `point`.
fn nearest_on(rect: Rect, point: (f64, f64)) -> (f64, f64) {
    (
        point.0.clamp(rect[0], rect[2]),
        point.1.clamp(rect[1], rect[3]),
    )
}

/// Return the distance from `p` to the segment from `a` to `b`.
fn segment_distance(a: (f64, f64), b: (f64, f64), p: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let length2 = (dx * dx + dy * dy).max(1e-12);
    let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / length2).clamp(0.0, 1.0);
    (p.0 - a.0 - t * dx).hypot(p.1 - a.1 - t * dy)
}

/// Return whether the segment from `a` to `b` passes through `rect` (Liang-Barsky clipping).
fn segment_enters(a: (f64, f64), b: (f64, f64), rect: &Rect) -> bool {
    let (mut low, mut high) = (0.0f64, 1.0f64);
    for (start, step, lower, upper) in [
        (a.0, b.0 - a.0, rect[0], rect[2]),
        (a.1, b.1 - a.1, rect[1], rect[3]),
    ] {
        if step.abs() < 1e-12 {
            if start < lower || start > upper {
                return false;
            }
        } else {
            let (t0, t1) = ((lower - start) / step, (upper - start) / step);
            low = low.max(t0.min(t1));
            high = high.min(t0.max(t1));
        }
    }
    low < high
}

/// Return whether the segment `a`-`b` properly crosses the segment `c`-`d`; segments that only
/// touch at an end point (two leaders from one ring) do not cross.
fn segments_cross(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    let side = |p: (f64, f64), q: (f64, f64), r: (f64, f64)| {
        (q.0 - p.0) * (r.1 - p.1) - (q.1 - p.1) * (r.0 - p.0)
    };
    side(a, b, c) * side(a, b, d) < 0.0 && side(c, d, a) * side(c, d, b) < 0.0
}

/// Return the candidate text boxes of `label` in font `size`, with their text form and whether
/// they come from the grid: around the point, at each of [`LABEL_DISTANCES`], right, left, above,
/// below, the four diagonals, and four places above or below beside the vertical through the
/// point; then a grid over `area`, one text height apart.
fn label_candidates(label: &Label, size: f64, area: Rect) -> Vec<(Rect, usize, bool)> {
    let (px, py) = label.point;
    let mut out = Vec::new();
    for (form, (lines, &width)) in label.forms.iter().zip(&label.widths).enumerate() {
        let height = (lines.len() as f64 - 1.0) * NOTE_LINE_STEP * size + 1.05 * size;
        let mut corner = |x: f64, y: f64, grid: bool| {
            out.push(([x, y, x + width, y + height], form, grid));
        };
        for distance in LABEL_DISTANCES {
            let diagonal = distance * std::f64::consts::FRAC_1_SQRT_2;
            // Screen y grows downward: a box above the point ends `distance` above it.
            for (x, y) in [
                (px + distance, py - 0.5 * height),
                (px - distance - width, py - 0.5 * height),
                (px - 0.5 * width, py - distance - height),
                (px - 0.5 * width, py + distance),
                (px + diagonal, py - diagonal - height),
                (px - diagonal - width, py - diagonal - height),
                (px + diagonal, py + diagonal),
                (px - diagonal - width, py + diagonal),
                (px + 2.0, py - distance - height),
                (px - 2.0 - width, py - distance - height),
                (px + 2.0, py + distance),
                (px - 2.0 - width, py + distance),
            ] {
                corner(x, y, false);
            }
        }
        let (free_x, free_y) = (area[2] - area[0] - width, area[3] - area[1] - height);
        if free_x > 0.0 && free_y > 0.0 {
            let columns = ((free_x / height) as usize + 1).max(2);
            let rows = ((free_y / height) as usize + 1).max(2);
            for i in 0..columns {
                for j in 0..rows {
                    corner(
                        area[0] + free_x * i as f64 / (columns - 1) as f64,
                        area[1] + free_y * j as f64 / (rows - 1) as f64,
                        true,
                    );
                }
            }
        }
    }
    out
}

/// Return the conflicts and the ranking score of text box `rect` (text form `form`) of a label
/// at `point` in font `size`. The conflicts weigh what the label must not touch (see
/// [`place_labels`]); zero means a free position. The score adds two text heights to the leader
/// length for a nearby unrelated marker and half a height per covered grey point or extra line.
fn label_cost(
    (rect, form): (Rect, usize),
    point: (f64, f64),
    size: f64,
    obstacles: &Obstacles,
    area: Rect,
    (placed, leaders): (&[Rect], &[Leader]),
) -> (f64, f64) {
    let pad = 0.15 * size;
    let outside = (area[0] - rect[0]).max(0.0)
        + (rect[2] - area[2]).max(0.0)
        + (area[1] - rect[1]).max(0.0)
        + (rect[3] - area[3]).max(0.0);
    let gap = LABEL_GAP * size;
    let labels = placed
        .iter()
        .filter(|o| {
            (rect[2] + gap).min(o[2]) > (rect[0] - gap).max(o[0])
                && (rect[3] + gap).min(o[3]) > (rect[1] - gap).max(o[1])
        })
        .count() as f64;
    let circles_under = |circles: &[[f64; 3]]| {
        circles
            .iter()
            .filter(|c| {
                let dx = (rect[0] - c[0]).max(0.0).max(c[0] - rect[2]);
                let dy = (rect[1] - c[1]).max(0.0).max(c[1] - rect[3]);
                dx * dx + dy * dy < (c[2] + pad).powi(2)
            })
            .count() as f64
    };
    let points_under = |points: &[(f64, f64)]| {
        points
            .iter()
            .filter(|(x, y)| {
                *x >= rect[0] - pad
                    && *x <= rect[2] + pad
                    && *y >= rect[1] - pad
                    && *y <= rect[3] + pad
            })
            .count() as f64
    };
    // Conflict weights rank the positions of a label without a free position: text on text
    // first, then text on a ring, a leader through a label or ring, crossing leaders, text on a
    // marker, text on a line, a leader across a marker, and last a thin leader across a line.
    let mut conflicts = 1000.0 * (outside + labels)
        + 300.0 * circles_under(&obstacles.rings)
        + 50.0 * circles_under(&obstacles.marks)
        + 20.0 * points_under(&obstacles.lines);
    let end = nearest_on(rect, point);
    let length = (end.0 - point.0).hypot(end.1 - point.1);
    let mut score = length + 0.5 * size * (points_under(&obstacles.soft) + form as f64);
    // The marks and rings that cover the point belong to it: the leader starts beyond them.
    let skip = obstacles
        .marks
        .iter()
        .chain(&obstacles.rings)
        .map(|c| ((c[0] - point.0).hypot(c[1] - point.1), c[2]))
        .filter(|(d, r)| d < r)
        .map(|(d, r)| d + r)
        .fold(2.0 * pad, f64::max);
    // A name next to another marker can look like its label even without overlap.
    if conflicts == 0.0
        && obstacles.marks.iter().any(|&[x, y, radius]| {
            let (u, v) = nearest_on(rect, (x, y));
            (x - u).hypot(y - v) < radius + gap && (x - point.0).hypot(y - point.1) >= skip
        })
    {
        score += 2.0 * size;
    }
    if length > skip + 1.0 {
        let start = (
            point.0 + (end.0 - point.0) * skip / length,
            point.1 + (end.1 - point.1) * skip / length,
        );
        for (circles, weight) in [(&obstacles.marks, 30.0), (&obstacles.rings, 200.0)] {
            conflicts += weight
                * circles
                    .iter()
                    .filter(|c| {
                        (c[0] - point.0).hypot(c[1] - point.1) >= skip
                            && segment_distance(start, end, (c[0], c[1])) < c[2] + 0.5
                    })
                    .count() as f64;
        }
        // Line points lie one sample spacing apart, so a crossing leader passes within half a
        // spacing of one of them.
        conflicts += 10.0
            * obstacles
                .lines
                .iter()
                .filter(|&&p| segment_distance(start, end, p) < 0.5 * SAMPLE_SPACING + 0.5)
                .count() as f64;
        conflicts += 200.0
            * placed
                .iter()
                .filter(|r| segment_enters(start, end, r))
                .count() as f64;
        conflicts += 150.0
            * leaders
                .iter()
                .filter(|[a, b]| segments_cross(start, end, *a, *b))
                .count() as f64;
    }
    (conflicts, score)
}

/// Place the labels of one panel together, each at a free position near its point, in font
/// `size` inside the data area `area` (inset by [`LABEL_INSET`] here). Return the chosen spot of
/// each label, in label order, and the number of labels without a free position; each of these
/// takes its position of fewest conflicts.
///
/// A position is free when the text box, widened by its white halo, lies inside the area, keeps
/// [`LABEL_GAP`] from every other label, and covers no marker, ring, highlight link, arrow, or
/// bounds outline; and when its leader, beyond the marks of its own point, crosses no marker,
/// ring, highlight link, label, or leader. Free positions rank by leader length; covered grey
/// connectors and extra text lines add to it. The positions near the point come first, and the
/// grid over the panel only when none of them is free. The labels are placed one by one. When a
/// label finds no free position, it moves to the front and the placement starts again, so the
/// most constrained label chooses first.
fn place_labels(
    labels: &[Label],
    size: f64,
    area: Rect,
    obstacles: &Obstacles,
) -> (Vec<Spot>, usize) {
    let area = [
        area[0] + LABEL_INSET,
        area[1] + LABEL_INSET,
        area[2] - LABEL_INSET,
        area[3] - LABEL_INSET,
    ];
    let candidates: Vec<Vec<(Rect, usize, bool)>> = labels
        .iter()
        .map(|label| label_candidates(label, size, area))
        .collect();
    // One pass in `order`: the failures, the total cost, the spots, and the first failed label.
    let attempt = |order: &[usize]| {
        let mut spots = vec![
            Spot {
                form: 0,
                rect: [0.0; 4],
                free: false,
            };
            labels.len()
        ];
        let (mut placed, mut leaders): (Vec<Rect>, Vec<Leader>) = (Vec::new(), Vec::new());
        let mut lines = Obstacles {
            marks: obstacles.marks.clone(),
            rings: obstacles.rings.clone(),
            lines: obstacles.lines.clone(),
            soft: obstacles.soft.clone(),
        };
        let (mut failed, mut total, mut first_failed) = (0usize, 0.0f64, None);
        for &index in order {
            let point = labels[index].point;
            let best = |grid: bool| {
                candidates[index]
                    .iter()
                    .filter(|(_, _, g)| grid || !g)
                    .map(|&(rect, form, _)| {
                        let (conflicts, score) = label_cost(
                            (rect, form),
                            point,
                            size,
                            &lines,
                            area,
                            (&placed, &leaders),
                        );
                        (
                            conflicts,
                            conflicts * 1.0e6 + score,
                            Spot {
                                form,
                                rect,
                                free: conflicts == 0.0,
                            },
                        )
                    })
                    .min_by(|a, b| a.1.total_cmp(&b.1))
            };
            let mut choice = best(false);
            if choice.as_ref().is_none_or(|c| c.0 > 0.0) {
                choice = best(true);
            }
            let Some((conflicts, cost, spot)) = choice else {
                continue;
            };
            if conflicts > 0.0 {
                failed += 1;
                first_failed.get_or_insert(index);
            }
            total += cost;
            spots[index] = spot;
            let end = nearest_on(spot.rect, point);
            placed.push(spot.rect);
            leaders.push([point, end]);
            // Later labels do not cover this leader.
            sample_line(&mut lines.lines, point, end);
        }
        (failed, total, spots, first_failed)
    };
    let mut order: Vec<usize> = (0..labels.len()).collect();
    let mut current = attempt(&order);
    let mut best = (current.0, current.1, current.2.clone());
    for _ in 1..labels.len() {
        let Some(failed) = current.3 else { break };
        if order[0] == failed {
            break;
        }
        order.retain(|&k| k != failed);
        order.insert(0, failed);
        current = attempt(&order);
        if (current.0, current.1) < (best.0, best.1) {
            best = (current.0, current.1, current.2.clone());
        }
    }
    (best.2, best.0)
}

/// Draw one panel of a view as its own SVG document and return its content and counts. `sizes`
/// gives the size of the ring names and stack notes.
fn draw_panel(
    view: &StageView,
    index: usize,
    contour: Option<&[ObjectiveBackground; 2]>,
    options: &PopulationStageOptions,
    figure: &FigureOptions,
    sizes: StageText,
    (cell_width, fit): (f64, bool),
) -> Result<DrawnPanel> {
    let panel = &view.data.panels[index];
    let styles = &view.layer_styles[index];
    let [a, b] = panel.pair;
    // The panels show the size, the text sizes, and the markup rule of the figure.
    let mut panel_options = FigureOptions {
        title: String::new(),
        width: cell_width.round() as u32,
        ..figure.clone()
    };
    let panel_axes = AxesOptions {
        x_label: view.names[a].clone(),
        y_label: view.names[b].clone(),
        x_limits: Some(panel.x_limits),
        y_limits: Some(panel.y_limits),
        x_scale: AxisScale::Linear,
        y_scale: AxisScale::Linear,
        equal_aspect: Some(panel.equal_aspect),
        legend_columns: None,
    };
    let decor = Decor {
        equal_aspect: panel.equal_aspect,
        pad: false,
        grid: options.show_grid,
        items: "design markers",
        // The view writes one count note below all panels.
        count_note: crate::frame::CountNote::InFigure,
        // About three ticks on zoomed axes, whose long numbers need room, and five on the bounds,
        // so no axis gets minor-looking steps of half a unit.
        tick_count: Some(if panel.zoomed { 3 } else { 5 }),
        compact: figure.column == FigureColumn::Single,
        ..Decor::default()
    };
    let x_axis = Axis {
        low: panel.x_limits.0,
        high: panel.x_limits.1,
    };
    let y_axis = Axis {
        low: panel.y_limits.0,
        high: panel.y_limits.1,
    };
    let mut canvas = Canvas::new(&panel_options, &panel_axes, x_axis, y_axis, &decor)?;
    // A zoomed panel without one screen scale has no natural shape, so it takes a square data
    // area, as a panel with one screen scale on a square window does.
    let square = !panel.equal_aspect && panel.zoomed;
    if fit && (panel.equal_aspect || square) {
        // One screen scale centers a narrow data area between empty side bands. The panel then
        // drops these bands: its width is the left margin, the data area, and the right
        // margin. Centering adds half the free width to the left margin, so the left margin
        // without it is `2 left + width + right - cell width`.
        let right = if decor.compact {
            crate::frame::COMPACT_RIGHT_MARGIN
        } else {
            crate::frame::RIGHT_MARGIN
        };
        let (left, data) = if square {
            (canvas.left, canvas.height)
        } else {
            (
                2.0 * canvas.left + canvas.width + right - f64::from(panel_options.width),
                canvas.width,
            )
        };
        // A low cell gives a narrow data area; the panel keeps at least the smallest data width
        // of a canvas, and the data area then keeps its shape inside it.
        let needed = (left + data.max(crate::frame::MIN_DATA_WIDTH) + right).ceil();
        if needed + 1.0 < f64::from(panel_options.width) {
            panel_options.width = needed as u32;
            canvas = Canvas::new(&panel_options, &panel_axes, x_axis, y_axis, &decor)?;
        }
    }
    let mut svg = String::new();
    if let Some(backgrounds) = contour {
        // The grid holds variables 0 (across) and 1 (up); a reversed pair takes the transposed
        // background. Panels of many small markers take bands at half opacity.
        backgrounds[usize::from(a != 0)].draw_into(&mut svg, &canvas, 0.5);
    }
    if view.design_limits {
        let (la, ua) = view.bounds[a];
        let (lb, ub) = view.bounds[b];
        let mut path = String::new();
        polyline_path(
            &mut path,
            &canvas,
            &[[la, lb], [ua, lb], [ua, ub], [la, ub], [la, lb]],
        );
        write!(
            svg,
            "<path class=\"design-bounds\" d=\"{path}Z\" stroke=\"{}\" stroke-width=\"0.8\" fill=\"none\"/>",
            hex(MEMBER_EDGE_COLOR)
        )
        .unwrap();
    }
    // Cut links at the marker edges. A square uses the larger coordinate change
    // to find the side reached along the segment.
    let link = |path: &mut String, a: [f64; 2], b: [f64; 2], radius: f64, square: bool| {
        let (x, y) = canvas.point(a[0], a[1]);
        let (u, v) = canvas.point(b[0], b[1]);
        let (dx, dy) = (u - x, v - y);
        let length = dx.hypot(dy);
        if length.is_finite() && length > 2.0 * radius {
            let from = radius / length;
            let to = 1.0
                - if square {
                    radius / dx.abs().max(dy.abs())
                } else {
                    from
                };
            if to > from {
                write!(
                    path,
                    "M{:.2},{:.2}L{:.2},{:.2}",
                    x + from * dx,
                    y + from * dy,
                    x + to * dx,
                    y + to * dy
                )
                .unwrap();
            }
        }
    };
    for set in &panel.connectors {
        let guide = set.role == super::DONOR_GUIDE;
        let mut path = String::new();
        for line in &set.polylines {
            if guide && let [donor, trial] = line.as_slice() {
                link(
                    &mut path,
                    *donor,
                    *trial,
                    panel_ring_radius(view, index),
                    true,
                );
            } else if view.adaptive
                && set.role == "crossover trials"
                && let [a, b] = line.as_slice()
            {
                link(&mut path, *a, *b, view.base_radius, false);
            } else {
                polyline_path(&mut path, &canvas, line);
            }
        }
        write!(
            svg,
            "<path class=\"{}\" d=\"{path}\" stroke=\"{}\" stroke-width=\"{}\" fill=\"none\"{}/>",
            class_name(&set.role),
            hex(if guide { HIGHLIGHT_COLOR } else { PHASE_COLOR }),
            if guide { "1.2" } else { "0.8" },
            if guide {
                " stroke-dasharray=\"3 1.8\""
            } else if set.dashed {
                " stroke-dasharray=\"4 2\""
            } else {
                ""
            }
        )
        .unwrap();
    }
    for set in &panel.arrows {
        write!(svg, "<g class=\"{}\">", class_name(&set.role)).unwrap();
        for [start, end] in &set.arrows {
            if start.iter().chain(end).all(|v| v.is_finite()) {
                draw_arrow(
                    &mut svg,
                    canvas.point(start[0], start[1]),
                    canvas.point(end[0], end[1]),
                    NEUTRAL_COLOR,
                    1.2,
                    8.0,
                    0.85,
                );
            }
        }
        svg.push_str("</g>");
    }
    let (mut plotted, mut skipped) = (0usize, 0usize);
    // The markers lie outside the clip path, so a design on a bound draws a whole marker, not a
    // half marker cut by the panel edge, as in DesignOptPy. A marker outside the limits (a zoom
    // window) is not drawn.
    let inside = |p: &[f64; 2]| {
        let within = |v: f64, (low, high): (f64, f64)| {
            let tolerance = 1e-9 * (high - low).abs();
            v >= low - tolerance && v <= high + tolerance
        };
        within(p[0], panel.x_limits) && within(p[1], panel.y_limits)
    };
    svg.push_str("</g><g class=\"markers\">");
    // Kept designs and the global best lie on top, so discarded neighbors do not hide them.
    for top in [false, true] {
        for (layer, style) in panel
            .layers
            .iter()
            .zip(styles)
            .filter(|(_, s)| s.top == top)
        {
            write!(svg, "<g class=\"{}\">", class_name(&layer.role)).unwrap();
            let radius = view.base_radius * style.area.sqrt();
            for p in &layer.points {
                if p[0].is_finite() && p[1].is_finite() {
                    if inside(p) {
                        let (x, y) = canvas.point(p[0], p[1]);
                        draw_mark(&mut svg, style, x, y, radius);
                    }
                    plotted += 1;
                } else {
                    skipped += 1;
                }
            }
            svg.push_str("</g>");
        }
    }
    svg.push_str("</g><g clip-path=\"url(#data)\">");
    let highlight = &panel.highlight;
    let ring_radius = panel_ring_radius(view, index);
    let mut path = String::new();
    for line in &highlight.links {
        if view.adaptive
            && let [a, b] = line.as_slice()
        {
            // Trace each difference through unrelated halos. Stop at its own two rings.
            let square = highlight.rings.iter().any(|r| r.role == RingRole::Trial);
            link(&mut path, *a, *b, ring_radius, square);
        } else {
            polyline_path(&mut path, &canvas, line);
        }
    }
    let mut link_svg = String::new();
    write!(
        if view.adaptive { &mut link_svg } else { &mut svg },
        "<path class=\"highlight-link\" d=\"{path}\" stroke=\"{}\" stroke-width=\"{}\" fill=\"none\"{}/>",
        hex(HIGHLIGHT_COLOR),
        if highlight.dashed_links { "1.2" } else { "1.87" },
        if highlight.dashed_links {
            " stroke-dasharray=\"3 1.8\""
        } else {
            ""
        }
    )
    .unwrap();
    // Rings of one role that coincide on the screen (within 2 pixels) are drawn once, so two
    // outlines do not read as one mark with bars inside.
    let spans = [
        panel.x_limits.1 - panel.x_limits.0,
        panel.y_limits.1 - panel.y_limits.0,
    ];
    let finite = |p: &[f64; 2]| p[0].is_finite() && p[1].is_finite();
    // A step or a dashed link shorter than a ring diameter lies under the rings at its ends.
    let short = |a: &[f64; 2], b: &[f64; 2]| {
        let (p, q) = (canvas.point(a[0], a[1]), canvas.point(b[0], b[1]));
        (p.0 - q.0).hypot(p.1 - q.1) < 2.0 * ring_radius
    };
    let hidden_step = !view.animated && highlight.step.is_some_and(|[a, b]| short(&a, &b));
    let hidden_links = !view.animated
        && highlight.dashed_links
        && !highlight.links.is_empty()
        && highlight
            .links
            .iter()
            .all(|line| line.windows(2).all(|w| short(&w[0], &w[1])));
    let mut drawn_rings: Vec<(RingRole, (f64, f64), f64)> = Vec::new();
    for ring in highlight.rings.iter().filter(|r| finite(&r.point)) {
        let at = canvas.point(ring.point[0], ring.point[1]);
        if drawn_rings
            .iter()
            .any(|(role, p, _)| *role == ring.role && (p.0 - at.0).hypot(p.1 - at.1) <= 2.0)
        {
            continue;
        }
        // A ring on a square (a trial on its target) is drawn larger, so both stay visible.
        let on_square = !ring.role.is_square()
            && highlight.rings.iter().any(|other| {
                other.role.is_square()
                    && (other.point[0] - ring.point[0]).abs() <= 0.01 * spans[0]
                    && (other.point[1] - ring.point[1]).abs() <= 0.01 * spans[1]
            });
        let radius = if on_square {
            ring_radius * 2f64.sqrt()
        } else {
            ring_radius
        };
        drawn_rings.push((ring.role, at, radius));
    }
    // Two rings that overlap by more than a third of their diameter (centers closer than two
    // thirds of it, but not coincident) merge into one glyph that hides the marks inside, so both
    // shrink to about the marker size.
    let centers: Vec<(f64, f64)> = drawn_rings.iter().map(|(_, p, _)| *p).collect();
    for (k, (role, at, radius)) in drawn_rings.iter_mut().enumerate() {
        // The square must enclose all three corners of the traced trial triangle.
        if view.adaptive {
            if *role == RingRole::Trial {
                *radius = ring_radius * 2f64.sqrt();
            }
            continue;
        }
        let crowded = centers.iter().enumerate().any(|(j, p)| {
            let d = (p.0 - at.0).hypot(p.1 - at.1);
            j != k && d > 0.25 * ring_radius && d < 4.0 / 3.0 * ring_radius
        });
        if crowded {
            *radius = 0.75 * ring_radius;
        }
    }
    let mut step_svg = String::new();
    if let Some([start, end]) = highlight.step
        && start.iter().chain(&end).all(|v| v.is_finite())
    {
        // The head ends at the edge of the ring at the end of the step (with its white halo),
        // so the ring does not hide the direction.
        let from = canvas.point(start[0], start[1]);
        let mut to = canvas.point(end[0], end[1]);
        let length = (to.0 - from.0).hypot(to.1 - from.1);
        if let Some((_, _, radius)) = drawn_rings
            .iter()
            .find(|(_, p, _)| (p.0 - to.0).hypot(p.1 - to.1) <= 2.0)
        {
            let cut = radius + 2.4;
            if length > cut + 10.0 {
                to = (
                    to.0 - (to.0 - from.0) * cut / length,
                    to.1 - (to.1 - from.1) * cut / length,
                );
            }
        }
        let short_step = view.adaptive && length < 3.0 * ring_radius + 10.0;
        let layer = if short_step { &mut step_svg } else { &mut svg };
        layer.push_str("<g class=\"highlight-step\">");
        draw_arrow(layer, from, to, HIGHLIGHT_COLOR, 2.4, 9.0, 1.0);
        layer.push_str("</g>");
    }
    // Rings, names, notes, and edge marks are not clipped, so a design on a bound keeps them.
    svg.push_str("</g><g>");
    svg.push_str("<g class=\"highlight-ring\">");
    for &(role, (x, y), radius) in &drawn_rings {
        if !view.adaptive || !matches!(role, RingRole::Trial | RingRole::Donor) {
            draw_ring_part(&mut svg, role, x, y, radius, true);
        }
    }
    svg.push_str("</g>");
    // The markers under a halo are drawn again, so a halo hides no design; the outlines follow.
    svg.push_str("<g class=\"under-ring\">");
    for top in [false, true] {
        for (layer, style) in panel
            .layers
            .iter()
            .zip(styles)
            .filter(|(_, s)| s.top == top)
        {
            let radius = view.base_radius * style.area.sqrt();
            for p in layer.points.iter().filter(|p| finite(p)) {
                let (x, y) = canvas.point(p[0], p[1]);
                if drawn_rings
                    .iter()
                    .any(|(_, c, r)| (c.0 - x).hypot(c.1 - y) <= r + 2.4 + radius)
                {
                    draw_mark(&mut svg, style, x, y, radius);
                }
            }
        }
    }
    if view.adaptive {
        // The traced trial must remain visible even if a neighboring trial covers its marker.
        if let Some(trial) = highlight
            .rings
            .iter()
            .find(|r| r.role == RingRole::Trial && finite(&r.point))
        {
            for (layer, style) in panel.layers.iter().zip(styles) {
                if layer.role.starts_with("trial ") && layer.points.contains(&trial.point) {
                    let (x, y) = canvas.point(trial.point[0], trial.point[1]);
                    draw_mark(&mut svg, style, x, y, view.base_radius * style.area.sqrt());
                }
            }
        }
    }
    svg.push_str("</g><g class=\"highlight-ring\">");
    for &(role, (x, y), radius) in &drawn_rings {
        draw_ring_part(&mut svg, role, x, y, radius, false);
    }
    svg.push_str("</g>");
    if view.adaptive {
        write!(svg, "<g clip-path=\"url(#data)\">{link_svg}</g>").unwrap();
    }
    // A short adaptive step would disappear under the two marker halos.
    svg.push_str(&step_svg);
    // The global best lies above the rings, so the ring of a particle on it does not hide it.
    for (layer, style) in panel.layers.iter().zip(styles) {
        if layer.role == "global best position" {
            let radius = view.base_radius * style.area.sqrt();
            for p in layer.points.iter().filter(|p| finite(p)) {
                let (x, y) = canvas.point(p[0], p[1]);
                draw_mark(&mut svg, style, x, y, radius);
            }
        }
    }
    // Names and the stack count are placed together (see `place_labels`). The markers, edge
    // triangles, rings, highlighted links, arrows, and the bounds outline are obstacles; the grey
    // connectors are covered only when no position is free of them.
    let area = [
        canvas.left,
        canvas.top,
        canvas.left + canvas.width,
        canvas.top + canvas.height,
    ];
    let mut obstacles = Obstacles::default();
    for (layer, style) in panel.layers.iter().zip(styles) {
        // The outer radius of the drawn shape: a triangle reaches farther than a circle of the
        // same area.
        let reach = match style.shape {
            Shape::Circle => 1.0,
            Shape::Triangle => 1.55,
            _ => 1.3,
        };
        let radius = reach * view.base_radius * style.area.sqrt();
        for p in layer.points.iter().filter(|p| finite(p) && inside(p)) {
            let (x, y) = canvas.point(p[0], p[1]);
            obstacles.marks.push([x, y, radius]);
        }
    }
    for p in panel.outside.iter().filter(|p| finite(p)) {
        let (x, y) = canvas.point(
            p[0].clamp(panel.x_limits.0, panel.x_limits.1),
            p[1].clamp(panel.y_limits.0, panel.y_limits.1),
        );
        obstacles.marks.push([x, y, 5.0]);
    }
    obstacles.rings = drawn_rings
        .iter()
        .map(|&(_, (x, y), radius)| {
            // Extra clearance gives isolated marks a visible leader. At overlapping
            // rings it would hide the neighbor from the leader collision check.
            let isolated = centers.iter().all(|&(u, v)| {
                let distance = (x - u).hypot(y - v);
                distance == 0.0 || distance >= 2.0 * radius
            });
            let clearance = if view.adaptive && isolated {
                radius.max(view.base_radius * RING_AREA.sqrt())
            } else {
                radius
            };
            [x, y, clearance]
        })
        .collect();
    let polyline = |out: &mut Vec<(f64, f64)>, line: &[[f64; 2]]| {
        for pair in line.windows(2) {
            if finite(&pair[0]) && finite(&pair[1]) {
                sample_line(
                    out,
                    canvas.point(pair[0][0], pair[0][1]),
                    canvas.point(pair[1][0], pair[1][1]),
                );
            }
        }
    };
    for line in &highlight.links {
        polyline(&mut obstacles.lines, line);
    }
    if let Some(step) = highlight.step {
        polyline(&mut obstacles.lines, &step);
    }
    for set in &panel.arrows {
        for arrow in &set.arrows {
            polyline(&mut obstacles.lines, arrow);
        }
    }
    if view.design_limits {
        let (la, ua) = view.bounds[a];
        let (lb, ub) = view.bounds[b];
        polyline(
            &mut obstacles.lines,
            &[[la, lb], [ua, lb], [ua, ub], [la, ub], [la, lb]],
        );
    }
    for set in &panel.connectors {
        for line in &set.polylines {
            let points = if set.role == super::DONOR_GUIDE {
                &mut obstacles.lines
            } else {
                &mut obstacles.soft
            };
            polyline(points, line);
        }
    }
    let font = sizes.note;
    // Rings that overlap on the screen (centers closer than one ring diameter) share one name, so
    // two leaders do not end at one spot.
    let at = |p: &[f64; 2]| canvas.point(p[0], p[1]);
    let overlap = |p: &[f64; 2], q: &[f64; 2]| {
        let (a, b) = (at(p), at(q));
        (a.0 - b.0).hypot(a.1 - b.1) < 2.0 * ring_radius
    };
    // Each name keeps the role of its own ring, so a moved shared name joins the right entry.
    type RingNames = Vec<(String, RingRole)>;
    let mut named: Vec<([f64; 2], RingNames)> = Vec::new();
    for ring in highlight.rings.iter().filter(|r| finite(&r.point)) {
        let Some(name) = &ring.name else { continue };
        match named.iter_mut().find(|(p, _)| {
            if view.adaptive {
                *p == ring.point
            } else {
                overlap(p, &ring.point)
            }
        }) {
            Some((_, names)) => names.push((name.clone(), ring.role)),
            None => named.push((ring.point, vec![(name.clone(), ring.role)])),
        }
    }
    // Separate leaders cannot distinguish a donor and a trial less than a few pixels apart.
    if view.adaptive
        && let Some(donor) = named
            .iter()
            .position(|(_, roles)| matches!(roles.as_slice(), [(_, RingRole::Donor)]))
        && let Some(trial) = named
            .iter()
            .position(|(_, roles)| matches!(roles.as_slice(), [(_, RingRole::Trial)]))
    {
        let (a, b) = (at(&named[donor].0), at(&named[trial].0));
        if (a.0 - b.0).hypot(a.1 - b.1) <= 2.0 {
            named[trial].1[0].0 = "donor ≠ trial".into();
            named.remove(donor);
        }
    }
    // A stack count at a named ring is the last line of that name, so the two labels of one
    // point do not compete for space. A count breaks after its comma when it is wide.
    let mut joined = vec![None; named.len()];
    let mut separate = Vec::new();
    for (k, note) in panel.stack_notes.iter().enumerate() {
        if !finite(&note.at) {
            continue;
        }
        if let Some(i) = named.iter().position(|(p, _)| overlap(p, &note.at))
            && joined[i].is_none()
        {
            joined[i] = Some(k);
        } else {
            separate.push(k);
        }
    }
    let count_forms = |k: usize| {
        let note = &panel.stack_notes[k];
        let text = note.text.as_str();
        let mut forms = vec![vec![text.to_string()]];
        if let Some(at) = text.find(", ") {
            forms.push(vec![text[..=at].to_string(), text[at + 2..].to_string()]);
        }
        forms
    };
    let width_of = |lines: &[String]| {
        lines
            .iter()
            .map(|line| text_width(&sizes.markup(line), font))
            .fold(0.0, f64::max)
    };
    let mut labels: Vec<Label> = Vec::new();
    // The ring names of each label with their roles; empty for a stack count.
    let mut label_names: Vec<Vec<(RingRole, String)>> = Vec::new();
    // The forms and names of the label that carries the stack count, without the count.
    let mut joined_alone = Vec::new();
    // The index and text of the donor step name.
    let mut step_label = None;
    for (index, (point_data, names)) in named.iter().enumerate() {
        let parts: Vec<&str> = names.iter().map(|(name, _)| name.as_str()).collect();
        let mut own: Vec<(RingRole, String)> = names
            .iter()
            .map(|(name, role)| (*role, name.clone()))
            .collect();
        let mut name = if view.adaptive {
            parts.join(if view.names.len() == 2 { " = " } else { " / " })
        } else {
            join_names(&parts)
        };
        // Preserve the actual locations of close trials. A second triangle inside
        // the square can otherwise look like a single accepted trial.
        if name == "trial" {
            let (x, y) = at(point_data);
            let nearby = panel
                .layers
                .iter()
                .filter(|layer| layer.role.starts_with("trial "))
                .flat_map(|layer| &layer.points)
                .filter(|p| finite(p) && **p != *point_data)
                .filter(|p| {
                    let (u, v) = at(p);
                    (x - u).hypot(y - v) < ring_radius
                })
                .count();
            if nearby > 0 {
                name = format!("trial + {nearby} nearby");
            }
        }
        let mut forms = text_forms(&name);
        if view.data.stage == PopulationStage::DifferentialEvolution
            && let Some([base, donor]) = highlight.step
            && finite(&base)
            && finite(&donor)
            && overlap(&base, &donor)
            && if view.adaptive {
                *point_data == donor
            } else {
                overlap(point_data, &donor)
            }
        {
            // A short step can start at the target or r1. Keep all coincident names.
            let step = format!(
                "step ({}, {})",
                signed(donor[0] - base[0]),
                signed(donor[1] - base[1])
            );
            let prefix = format!("{name}:");
            name = format!("{prefix} {step}");
            own = vec![(names[0].1, name.clone())];
            step_label = Some((index, name.clone()));
            forms = vec![vec![name.clone()], vec![prefix, step]];
        }
        if let Some(k) = joined[index] {
            let count_forms = count_forms(k);
            joined_alone.push((index, k, forms.clone(), own.clone()));
            forms = forms
                .iter()
                .flat_map(|form| {
                    count_forms
                        .iter()
                        .map(move |count| [form.clone(), count.clone()].concat())
                })
                .collect();
        }
        let widths = forms.iter().map(|form| width_of(form)).collect();
        labels.push(Label {
            stack: joined[index],
            joined: joined[index].is_some(),
            point: at(point_data),
            forms,
            widths,
        });
        // A name that carries a stack count stays in the panel, so the count stays too.
        label_names.push(if joined[index].is_some() {
            Vec::new()
        } else {
            own
        });
    }
    for k in separate {
        let forms = count_forms(k);
        labels.push(Label {
            stack: Some(k),
            joined: false,
            point: at(&panel.stack_notes[k].at),
            widths: forms.iter().map(|form| width_of(form)).collect(),
            forms,
        });
        label_names.push(Vec::new());
    }
    let (mut spots, _) = place_labels(&labels, font, area, &obstacles);
    // If a combined label covers a mark, move just its count to the footnote.
    let mut detached = Vec::new();
    if !view.animated {
        for (j, k, forms, own) in joined_alone {
            if !spots[j].free {
                labels[j].widths = forms.iter().map(|form| width_of(form)).collect();
                labels[j].forms = forms;
                labels[j].stack = None;
                labels[j].joined = false;
                label_names[j] = own;
                detached.push(k);
            }
        }
        if !detached.is_empty() {
            spots = place_labels(&labels, font, area, &obstacles).0;
        }
    }
    // In a static single-column view, the donor step name is wider than the small data area, so
    // without a free position it would cover the axes. A footnote line carries it instead, and
    // the other labels are placed again without it.
    let mut moved_notes = Vec::new();
    if !view.animated
        && figure.column == FigureColumn::Single
        && let Some((j, name)) = step_label.filter(|(j, _)| labels[*j].stack.is_none())
        && !spots[j].free
    {
        labels.remove(j);
        label_names.remove(j);
        spots = place_labels(&labels, font, area, &obstacles).0;
        moved_notes.push(format!(
            "{name} in ({}, {})",
            view.names[panel.pair[0]], view.names[panel.pair[1]]
        ));
    }
    // In a static view, a ring name without a free position would cover a mark or a link. The
    // stage legend entry of its ring role carries it instead, and the other labels are placed
    // again without it. The shared legend of particle swarm takes no names.
    let mut moved_names = Vec::new();
    if !view.animated && view.data.stage != PopulationStage::ParticleSwarm {
        let has_entry = |role: RingRole| {
            view.legend_symbols[index]
                .iter()
                .any(|symbol| matches!(symbol, LegendSymbol::Ring(r) if *r == role))
        };
        // When one name of a role has no free position, every name of that role moves, so the
        // entry names all of them ("candidates 1, 2 of ...") and not one of two equal symbols.
        // A label moves only when every one of its names has an entry.
        let movable = |k: usize| {
            !label_names[k].is_empty() && label_names[k].iter().all(|(role, _)| has_entry(*role))
        };
        let crowded: Vec<RingRole> = (0..labels.len())
            .filter(|&k| !spots[k].free && movable(k))
            .flat_map(|k| label_names[k].iter().map(|(role, _)| *role))
            .collect();
        let moved: Vec<usize> = (0..labels.len())
            .filter(|&k| {
                movable(k)
                    && label_names[k]
                        .iter()
                        .any(|(role, _)| crowded.contains(role))
            })
            .collect();
        if !moved.is_empty() {
            let mut kept_labels = Vec::new();
            for (k, label) in labels.into_iter().enumerate() {
                if moved.contains(&k) {
                    moved_names.extend(label_names[k].iter().cloned());
                } else {
                    kept_labels.push(label);
                }
            }
            labels = kept_labels;
            spots = place_labels(&labels, font, area, &obstacles).0;
        }
    }
    // In a static view, a stack count without a free position would cover a mark or a link, and
    // no legend entry can take it. A footnote line carries it instead, and the other labels are
    // placed again without it.
    if !view.animated {
        for j in (0..labels.len()).rev() {
            if let Some(k) = labels[j].stack
                && !labels[j].joined
                && !spots[j].free
            {
                detached.push(k);
                labels.remove(j);
            }
        }
        if spots.len() != labels.len() {
            spots = place_labels(&labels, font, area, &obstacles).0;
        }
    }
    for k in detached {
        let note = &panel.stack_notes[k];
        let plain = |value: f64| signed(value).trim_start_matches('+').to_string();
        moved_notes.push(format!(
            "stack at ({}, {}) = ({}, {}): {}",
            view.names[panel.pair[0]],
            view.names[panel.pair[1]],
            plain(note.at[0]),
            plain(note.at[1]),
            note.text.strip_suffix(" here").unwrap_or(&note.text),
        ));
    }
    let mut stack_svg = String::new();
    svg.push_str("<g class=\"ring-name\">");
    for (label, spot) in labels.iter().zip(&spots) {
        let point = label.point;
        let end = nearest_on(spot.rect, point);
        let length = (end.0 - point.0).hypot(end.1 - point.1);
        let lines = &label.forms[spot.form];
        // Text left of the point aligns at its end, text across the point at its middle, so the
        // lines of a multi-line label justify toward the point.
        let (x, anchor) = if spot.rect[2] <= point.0 + 1.0 {
            (spot.rect[2], "end")
        } else if spot.rect[0] >= point.0 - 1.0 {
            (spot.rect[0], "start")
        } else {
            (0.5 * (spot.rect[0] + spot.rect[2]), "middle")
        };
        let text = format!(
            "<text x=\"{x:.2}\" y=\"{:.2}\" text-anchor=\"{anchor}\" font-size=\"{font}\" fill=\"{h}\" stroke=\"{BACKGROUND}\" stroke-width=\"2.5\" stroke-linejoin=\"round\" paint-order=\"stroke\">{}</text>",
            spot.rect[1] + 0.8 * font,
            if lines.len() == 1 {
                sizes.markup(&lines[0])
            } else {
                lines
                    .iter()
                    .enumerate()
                    .map(|(k, line)| {
                        format!(
                            "<tspan x=\"{x:.2}\" dy=\"{:.2}\">{}</tspan>",
                            if k == 0 { 0.0 } else { NOTE_LINE_STEP * font },
                            sizes.markup(line)
                        )
                    })
                    .collect::<String>()
            },
            h = hex(HIGHLIGHT_COLOR),
        );
        if label.stack.is_some() && !label.joined {
            // Stop the leader at the marker edge so the parent plus stays visible.
            let shrink = (view.base_radius / length).min(1.0);
            write!(
                stack_svg,
                "<g class=\"stack-note\"><path d=\"M{:.2},{:.2}L{:.2},{:.2}\" stroke=\"{l}\" stroke-width=\"{LEADER_WIDTH}\"/>{text}</g>",
                point.0 + shrink * (end.0 - point.0),
                point.1 + shrink * (end.1 - point.1),
                end.0,
                end.1,
                l = hex(NEUTRAL_COLOR),
            )
            .unwrap();
            continue;
        }
        // The leader runs from the ring edge to the nearest point of the text box.
        let radius = drawn_rings
            .iter()
            .find(|(_, p, _)| {
                *p == point || (!view.adaptive && (p.0 - point.0).hypot(p.1 - point.1) <= 2.0)
            })
            .map_or(ring_radius, |(_, _, r)| *r);
        if length > radius + 2.0 {
            write!(
                svg,
                "<path d=\"M{:.2},{:.2}L{:.2},{:.2}\" stroke=\"{}\" stroke-width=\"{LEADER_WIDTH}\"/>",
                point.0 + (end.0 - point.0) * radius / length,
                point.1 + (end.1 - point.1) * radius / length,
                end.0,
                end.1,
                hex(NEUTRAL_COLOR),
            )
            .unwrap();
        }
        svg.push_str(&text);
    }
    svg.push_str("</g>");
    svg.push_str(&stack_svg);
    // An edge glyph takes the drawing of the marker that it stands for (the first layer that
    // holds the position), so a counted legend entry keeps a visible mark.
    let ink = |p: &[f64; 2]| {
        panel
            .layers
            .iter()
            .zip(styles)
            .find(|(layer, _)| layer.points.contains(p))
            .map(|(_, style)| style.fill)
    };
    edge_glyphs_svg(
        &mut svg,
        &canvas,
        &panel.outside,
        (panel.x_limits, panel.y_limits),
        &ink,
    );
    canvas.svg.push_str(&svg);
    let height = canvas.figure_height;
    let axes_left = canvas.left;
    let data_height = canvas.height;
    let data_width = canvas.width;
    let finished = canvas.finish_with_note("", plotted, skipped);
    let start = finished
        .svg
        .find('>')
        .ok_or_else(|| invalid("panel has no SVG root"))?;
    Ok(DrawnPanel {
        content: finished.svg[start + 1..finished.svg.len() - 6].to_string(),
        width: f64::from(panel_options.width),
        height,
        axes_left,
        data_height,
        data_width,
        fitted: panel.equal_aspect || square,
        plotted,
        skipped,
        moved_names,
        moved_notes,
        hidden_step,
        hidden_links,
    })
}

/// Draw one group of class `edge-glyph`: for each finite design of `outside`, a small triangle on
/// the nearest edge of the zoom window `x_limits` by `y_limits`, pointing outward (left or right
/// when x is outside, otherwise down or up). `ink` gives the drawing of the marker at a position:
/// a filled marker gives a triangle filled in its color, an open marker an open triangle in its
/// outline color, and `None` a grey triangle. Nothing is drawn without such a design. Glyphs are
/// not records and add no count; the stage views and the generic population view share this
/// drawing.
pub(crate) fn edge_glyphs_svg(
    svg: &mut String,
    canvas: &Canvas,
    outside: &[[f64; 2]],
    (x_limits, y_limits): ((f64, f64), (f64, f64)),
    ink: &dyn Fn(&[f64; 2]) -> Option<Fill>,
) {
    if outside.is_empty() {
        return;
    }
    let (x0, x1) = x_limits;
    let (y0, y1) = y_limits;
    svg.push_str("<g class=\"edge-glyph\">");
    for p in outside
        .iter()
        .filter(|p| p[0].is_finite() && p[1].is_finite())
    {
        let (x, y) = canvas.point(p[0].clamp(x0, x1), p[1].clamp(y0, y1));
        let (dx, dy) = if p[0] < x0 {
            (-1.0, 0.0)
        } else if p[0] > x1 {
            (1.0, 0.0)
        } else if p[1] < y0 {
            (0.0, 1.0)
        } else {
            (0.0, -1.0)
        };
        let (h, w) = (5.0, 3.5);
        let paint = match ink(p) {
            Some(Fill::Filled { color, .. }) => format!("fill=\"{}\"", hex(color)),
            Some(Fill::Open { color, .. }) => format!(
                "fill=\"{}\" stroke=\"{}\" stroke-width=\"1.2\" stroke-linejoin=\"round\"",
                hex(BACKGROUND_COLOR),
                hex(color)
            ),
            None => format!("fill=\"{}\"", hex(NEUTRAL_COLOR)),
        };
        write!(
            svg,
            "<path d=\"M{:.2},{:.2}L{:.2},{:.2}L{:.2},{:.2}Z\" {paint}/>",
            x + dx * h,
            y + dy * h,
            x - dy * w,
            y + dx * w,
            x + dy * w,
            y - dx * w,
        )
        .unwrap();
    }
    svg.push_str("</g>");
}

#[cfg(test)]
#[path = "../../tests/private/stage_label_placement.rs"]
mod stage_label_placement;

/// Return the legend entry `entry` with the ring names `name` that the panel could not place.
///
/// The numbers follow the word of the entry that names the role of the ring, in the number of
/// the names: "competing members" and "members 1, 2" give "competing members 1, 2", and
/// "candidates of the highlighted couple" and "candidate 2" give "candidate 2 of the highlighted
/// couple". An entry without such a word takes the names in parentheses.
fn named_entry(entry: &str, name: &str) -> String {
    /// Return the singular of a ring role word, such as "child" for "children".
    fn singular(word: &str) -> &str {
        if word == "children" {
            "child"
        } else {
            word.strip_suffix('s').unwrap_or(word)
        }
    }
    if let Some((word, numbers)) = name.split_once(' ') {
        let words: Vec<&str> = entry.split(' ').collect();
        if let Some(index) = words.iter().position(|w| singular(w) == singular(word)) {
            let mut named: Vec<String> = words.iter().map(|w| (*w).to_string()).collect();
            named[index] = format!("{word} {numbers}");
            return named.join(" ");
        }
    }
    format!("{entry} ({name})")
}
