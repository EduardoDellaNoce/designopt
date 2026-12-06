// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! SVG drawing of the population stage views.

use super::{
    Fill, LayerStyle, LegendSymbol, ObjectiveGrid, PopulationStage, PopulationStageHistory,
    PopulationStageOptions, RingRole, StagePanel, StageView, build, record_title, resolve_pairs,
};
use crate::field::{FieldLimits, contours_2d};
use crate::frame::{
    Canvas, Decor, Handle, LegendEntry, Shape, legend_rows, marker_with_edge, open_marker_svg,
    text_width,
};
use crate::style::{
    BACKGROUND, BACKGROUND_COLOR, FIELD_LINE_COLOR, FONT_FAMILY, HIGHLIGHT_COLOR,
    MEMBER_EDGE_COLOR, MUTED_TEXT, NEUTRAL_COLOR, PHASE_COLOR, TEXT, hex,
};
use crate::{
    AxesOptions, Axis, AxisScale, FigureOptions, FigureText, Result, SvgPlot, escape, invalid,
};
use std::fmt::Write;

/// Text sizes of a population stage view, in pixels, from the categories of [`FigureOptions`]:
/// title lines 15/18 of the title size, stage headings 15/16 of the label size (panel captions),
/// legend entries the legend size, and ring names, stack notes, and footnotes the general text
/// size. At the default sizes these are 15, 15, 14, and 12 pixels.
#[derive(Clone, Copy, Debug)]
struct StageText {
    /// Title lines.
    title: f64,
    /// Height of one title line: the title size plus 5 pixels (20 at the default).
    title_line: f64,
    /// Legend entries.
    entry: f64,
    /// Height of one legend row: 1.5 legend sizes (21 at the default).
    legend_row: f64,
    /// Stage headings.
    heading: f64,
    /// Ring names, stack notes, footnotes, and the count note.
    note: f64,
    /// Height of one footnote line: the note size plus 4 pixels (16 at the default).
    foot_line: f64,
    /// Size of the root group, the tick-label size.
    axes: f64,
}

impl StageText {
    /// Return the sizes of the view for the text categories of `text`.
    fn of(text: FigureText) -> Self {
        let title = text.title * 15.0 / 18.0;
        Self {
            title,
            title_line: title + 5.0,
            entry: text.legend,
            legend_row: text.legend_row(),
            heading: text.label * 15.0 / 16.0,
            note: text.text,
            foot_line: text.text + 4.0,
            axes: text.axes,
        }
    }
}
/// Ring area as a multiple of the base marker area.
const RING_AREA: f64 = 3.2;
/// Opacity of a legend entry that has no marker in the shown frame.
const ABSENT_ENTRY_ALPHA: f64 = 0.3;
/// Note of an animation frame with faded legend entries.
const FADED_NOTE: &str = "faded legend entries: not drawn in this frame";
/// Dash array of dashed rings (member, next), in pixels.
const RING_DASHED: &str = "4.3 2.6";
/// Dash array of dotted rings (donor, child), in pixels.
const RING_DOTTED: &str = "1.7 2.3";

/// Draw a population stage view as one SVG figure.
///
/// [`population_stage_data`](super::population_stage_data) gives the drawn geometry and explains
/// the stages, the traced decision, the projections, and the static zoom.
///
/// Inputs: `history`, `frame`, `contour`, and `options` as for
/// [`population_stage_data`](super::population_stage_data), and `figure`:
/// - `figure.width` and `figure.height` are the size of each panel in pixels; about 330 by 300
///   gives balanced panels. A panel with one screen scale on both axes keeps this size; its data
///   area is centered in the panel. The panel height then changes so that the whole view takes
///   the nearest figure shape ([`crate::style::nearest_shape_height`]).
/// - `figure.max_points` bounds the total design markers of the figure.
/// - `figure.title`, when not empty, replaces the first title line (method, pair note, iteration,
///   and population size). The connector, highlight, and zoom lines stay, because they explain
///   marks in the panels.
/// - The view names, limits, and scales its own panels.
/// - The text sizes of `figure` apply: title lines are 15/18 of `title_font_size`, stage headings
///   15/16 of `label_font_size`, legend entries `legend_font_size`, and ring names, stack notes,
///   and footnotes `text_font_size`; the panels take every size of `figure`.
///
/// Output: the figure, its `plotted` design markers (finite positions of the marker layers, also
/// those clipped by a zoom window), and its `skipped` markers with a nonfinite coordinate. The
/// count note names them `design markers`.
///
/// Drawing: the title lines on top; the legends (one column above each stage panel of the first
/// pair, or one legend above all particle-swarm panels); the panel grid; then the stack-count
/// footnote and the count note. Each panel draws, from back to front: the contour lines of
/// `contour` (six levels at the quantiles of the grid values, three significant digits; without
/// two distinct inner levels, six evenly spaced levels; none for a constant field), the thin
/// outline of the bounds (bound limits only), the connector lines, the velocity arrows, the
/// marker layers (kept designs and the global best on top), the dark links and the step arrow of
/// the highlighted decision, the rings with their names, the stack note, and the grey edge
/// triangles of a zoom. Green filled markers are kept designs and red open markers discarded
/// designs. Unlike the red crosses of the other figures, the stage views keep the role shape
/// (circle for a member, triangle for a candidate) as the second cue, because the shape tells
/// which design of a decision it is. Ring names sit 9 pixels from the ring toward the panel
/// center; stack notes point toward the panel corner with the fewest markers. Each data group
/// carries a `class` attribute: its role in lowercase with hyphens (`population-member`,
/// `donor-members-joined`, `velocity-displacement`), and `highlight-link`, `highlight-step`,
/// `highlight-ring`, `ring-name`, `stack-note`, `edge-glyph`, `contour`, and `design-bounds`.
///
/// Frames: every frame of one history has the same width, height, and panel geometry, because
/// the layout depends on the history and the options only: the bound limits, the legend slots,
/// the title height of the longest title of all records, and a reserved line for the note
/// `faded legend entries: not drawn in this frame`, which a frame with faded entries shows. Pass
/// `|k| population_stage_svg(&history, Some(k), contour, &options, &figure)` to
/// [`write_frame_sequence`](crate::animation::write_frame_sequence) to write an animation.
///
/// Limits: texts are plain text, not math text (`x1`, `×`). The contour background has lines
/// only, no filled field. Ring names and stack notes follow the fixed placement rules above; they
/// do not search for free space. Markers outside the axis limits are clipped.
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
    // The view first draws its cells `figure.height` high. Then it takes the nearest figure shape
    // (`nearest_shape_height`): the cell height changes by the height difference over the rows,
    // and the view is drawn again. Every frame of one history has the same natural height, so
    // every frame gets the same shape.
    let (plot, [width, height], rows) = stage_svg_at(history, frame, contour, options, figure)?;
    let target = f64::from(crate::style::nearest_shape_height(width as u32, height));
    if (target - height).abs() < 1.0 {
        return Ok(plot);
    }
    let cell = (f64::from(figure.height) + (target - height) / rows as f64)
        .round()
        .max(200.0);
    let snapped = FigureOptions {
        height: cell as u32,
        ..figure.clone()
    };
    Ok(stage_svg_at(history, frame, contour, options, &snapped)?.0)
}

/// Draw the stage view with cells `figure.height` high. Output: the plot, its width and height in
/// pixels, and the number of grid rows.
fn stage_svg_at(
    history: &PopulationStageHistory<'_>,
    frame: Option<usize>,
    contour: Option<&ObjectiveGrid>,
    options: &PopulationStageOptions,
    figure: &FigureOptions,
) -> Result<(SvgPlot, [f64; 2], usize)> {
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
    let columns = data.grid[1];
    let figure_width = figure.width as f64 * columns as f64;
    if figure_width > 32768.0 {
        return Err(invalid(
            "the population stage view exceeds 32768 pixels per side",
        ));
    }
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
        .flat_map(|line| wrap(line, text_room, sizes.title))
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
                    .map(|line| wrap(line, text_room, sizes.title).len())
                    .sum::<usize>()
            })
            .max()
            .unwrap_or(0)
            .max(title.len())
    } else {
        title.len()
    };
    let contour_lines = contour.map(contour_polylines).transpose()?;

    // Panels first: their heights decide the row heights.
    let mut drawn = Vec::with_capacity(data.panels.len());
    let (mut plotted, mut skipped) = (0usize, 0usize);
    for index in 0..data.panels.len() {
        let panel = draw_panel(
            &view,
            index,
            contour_lines.as_deref(),
            options,
            figure,
            sizes,
        )?;
        plotted += panel.plotted;
        skipped += panel.skipped;
        drawn.push(panel);
    }
    let rows = data.grid[0];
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
            escape(line)
        )
        .unwrap();
    }
    y += sizes.title_line * reserved as f64 + 6.0;
    // Legend of the whole particle-swarm figure.
    let swarm = data.stage == PopulationStage::ParticleSwarm;
    if swarm && let Some(first) = data.panels.first() {
        let entries: Vec<LegendEntry> = first
            .legend
            .iter()
            .map(|entry| LegendEntry {
                text: escape(&entry.text),
                handle: Handle::Line {
                    color: NEUTRAL_COLOR,
                    width: 1.0,
                    dash: None,
                    marker: None,
                },
            })
            .collect();
        let legend_lines = legend_rows(&entries, figure_width - 40.0, sizes.entry);
        for (row_index, members) in legend_lines.iter().enumerate() {
            let total: f64 = members
                .iter()
                .map(|&i| entry_width(&entries[i].text, sizes.entry))
                .sum::<f64>()
                - 22.0;
            let mut x = (figure_width - total) / 2.0;
            let middle = y + row_index as f64 * sizes.legend_row + sizes.legend_row / 2.0;
            for &i in members {
                draw_entry(
                    &mut svg,
                    &view,
                    (0, i),
                    (x, middle),
                    !first.legend[i].present,
                    sizes.entry,
                );
                x += entry_width(&entries[i].text, sizes.entry);
            }
        }
        if !legend_lines.is_empty() {
            y += legend_lines.len() as f64 * sizes.legend_row + 8.0;
        }
    }
    // Stage legends: one column above each stage panel of the first pair, all of one height.
    let band_rows = if swarm {
        0
    } else {
        data.panels
            .iter()
            .filter(|p| p.heading.is_some())
            .map(|p| p.legend.len() + 1)
            .max()
            .unwrap_or(0)
    };
    let band = |r: usize| {
        let has = data
            .panels
            .iter()
            .any(|p| p.heading.is_some() && p.cell / columns == r);
        if has {
            band_rows as f64 * sizes.legend_row + 6.0
        } else {
            0.0
        }
    };
    let mut row_top = Vec::with_capacity(rows);
    for (r, height) in row_height.iter().enumerate() {
        row_top.push(y + band(r));
        y += band(r) + height;
    }
    for (index, (panel, body)) in data.panels.iter().zip(&drawn).enumerate() {
        let r = panel.cell / columns;
        let x = (panel.cell % columns) as f64 * figure.width as f64;
        if let Some(heading) = &panel.heading {
            let top = row_top[r] - band(r);
            write!(
                svg,
                "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"{}\">{}</text>",
                x + 16.0,
                top + sizes.legend_row / 2.0 + sizes.heading * 0.35,
                sizes.heading,
                escape(heading)
            )
            .unwrap();
            for (i, entry) in panel.legend.iter().enumerate() {
                let middle = top + (i + 1) as f64 * sizes.legend_row + sizes.legend_row / 2.0;
                draw_entry(
                    &mut svg,
                    &view,
                    (index, i),
                    (x + 16.0, middle),
                    !entry.present,
                    sizes.entry,
                );
            }
        }
        crate::panels::nest(
            &mut svg,
            &body.content,
            index,
            x,
            row_top[r],
            (figure.width, body.height as u32),
            (figure.width, body.height as u32),
        );
    }
    y += 6.0;
    let faded = view.animated
        && data
            .panels
            .iter()
            .any(|p| p.legend.iter().any(|e| !e.present));
    // Footnotes: the stack-count definition, and in frames a reserved line for the faded-entry
    // note, drawn only when this frame fades an entry.
    let mut notes: Vec<(&str, bool)> = Vec::new();
    if let Some(footnote) = &data.footnote {
        notes.push((footnote, true));
    }
    if view.animated {
        notes.push((FADED_NOTE, faded));
    }
    let mut foot = String::new();
    for &(note, shown) in &notes {
        for line in wrap(note, text_room, sizes.note) {
            y += sizes.foot_line;
            if shown {
                write!(
                    foot,
                    "<text x=\"{:.1}\" y=\"{y:.1}\" text-anchor=\"middle\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{}</text>",
                    figure_width / 2.0,
                    sizes.note,
                    escape(&line)
                )
                .unwrap();
            }
        }
    }
    y += sizes.foot_line;
    let height = (y + 8.0).round();
    if height > 32768.0 {
        return Err(invalid(
            "the population stage view exceeds 32768 pixels per side",
        ));
    }
    write!(
        foot,
        "<text x=\"8\" y=\"{y:.1}\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{}</text>",
        sizes.note,
        crate::frame::count_note("design markers", plotted, skipped)
    )
    .unwrap();
    let document = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{height}\" viewBox=\"0 0 {w} {height}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/><g font-family=\"{FONT_FAMILY}\" font-size=\"{}\" fill=\"{TEXT}\">{svg}{foot}</g></svg>",
        escape(title.first().map_or("", String::as_str)),
        sizes.axes,
        w = figure_width,
    );
    Ok((
        SvgPlot {
            svg: document,
            plotted,
            skipped,
            hidden_back_faces: 0,
        },
        [figure_width, height],
        rows,
    ))
}

/// One drawn panel: nested SVG content, height, and marker counts.
struct DrawnPanel {
    /// Panel document without its root element.
    content: String,
    /// Panel height in pixels.
    height: f64,
    /// Finite drawn markers.
    plotted: usize,
    /// Markers with a nonfinite coordinate.
    skipped: usize,
}

/// Break a line at spaces into lines of at most `width` pixels in a serif font of `size`. A word
/// wider than `width` keeps its own line.
fn wrap(text: &str, width: f64, size: f64) -> Vec<String> {
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in text.split(' ') {
        let candidate = if line.is_empty() {
            word.to_string()
        } else {
            format!("{line} {word}")
        };
        if !line.is_empty() && text_width(&escape(&candidate), size) > width {
            lines.push(std::mem::replace(&mut line, word.to_string()));
        } else {
            line = candidate;
        }
    }
    lines.push(line);
    lines
}

/// Return the legend width of one entry with text of `size` pixels: symbol, gap, text, and the
/// space before the next entry.
fn entry_width(text: &str, size: f64) -> f64 {
    30.0 + 6.0 + text_width(text, size) + 22.0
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

/// Return the contour polylines of an objective grid in the coordinates of design variables 0
/// and 1: up to six quantile levels, or six evenly spaced levels, or none.
fn contour_polylines(grid: &ObjectiveGrid) -> Result<Vec<[[f64; 2]; 2]>> {
    let mut values: Vec<f64> = grid.values.iter().copied().collect();
    values.sort_by(f64::total_cmp);
    // The grid values are finite (checked with the history), so a constant field has
    // `high == low` and draws no contour.
    let (low, high) = (values[0], values[values.len() - 1]);
    if high <= low {
        return Ok(Vec::new());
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
    let data = contours_2d(&grid.x, &grid.y, grid.values.view(), &levels, &limits)?;
    Ok(data.segments.into_iter().map(|s| s.points).collect())
}

/// Draw the marker of a layer style at `(x, y)` with radius `radius`.
fn draw_mark(svg: &mut String, style: &LayerStyle, x: f64, y: f64, radius: f64) {
    match style.fill {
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
    let (shape, r) = if role.is_square() {
        (Shape::Square, radius / (2f64.sqrt() * 0.886))
    } else {
        (Shape::Circle, radius)
    };
    open_marker_svg(svg, shape, x, y, r, BACKGROUND_COLOR, 4.7, None, 1.0);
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

/// Draw legend entry `entry` of panel `panel` (`(panel, entry)`) with its symbol at `x` and its
/// text of `size` pixels after it, centered on `middle` (`(x, middle)`); a faded entry takes the
/// opacity of an absent entry.
fn draw_entry(
    svg: &mut String,
    view: &StageView,
    (panel, entry): (usize, usize),
    (x, middle): (f64, f64),
    faded: bool,
    size: f64,
) {
    if faded {
        write!(svg, "<g opacity=\"{ABSENT_ENTRY_ALPHA:.2}\">").unwrap();
    }
    let styles = &view.layer_styles[panel];
    match view.legend_symbols[panel][entry] {
        LegendSymbol::Layer(i) => {
            let style = &styles[i];
            let radius = (view.base_radius * style.area.sqrt()).clamp(3.3, 5.6);
            draw_mark(svg, style, x + 15.0, middle, radius);
        }
        LegendSymbol::Connector { dashed } => write!(
            svg,
            "<path d=\"M{x:.2},{middle:.2}h30\" stroke=\"{}\" stroke-width=\"1.33\" fill=\"none\"{}/>",
            hex(PHASE_COLOR),
            if dashed {
                " stroke-dasharray=\"4 2\""
            } else {
                ""
            }
        )
        .unwrap(),
        LegendSymbol::Ring(role) => draw_ring(svg, role, x + 15.0, middle, 6.0),
        LegendSymbol::Links { dashed } => write!(
            svg,
            "<path d=\"M{x:.2},{middle:.2}h30\" stroke=\"{}\" stroke-width=\"{}\" fill=\"none\"{}/>",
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
            (x + 28.0, middle),
            NEUTRAL_COLOR,
            1.2,
            7.0,
            0.85,
        ),
        LegendSymbol::Step => draw_arrow(
            svg,
            (x + 2.0, middle),
            (x + 28.0, middle),
            HIGHLIGHT_COLOR,
            2.4,
            9.0,
            1.0,
        ),
    }
    write!(
        svg,
        "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"{size}\">{}</text>",
        x + 36.0,
        middle + size * 0.35,
        escape(&view.data.panels[panel].legend[entry].text)
    )
    .unwrap();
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

/// Candidate distances in pixels from a ring to its name, nearest first.
const NAME_DISTANCES: [f64; 5] = [9.0, 16.0, 24.0, 34.0, 48.0];

/// Candidate distances in pixels from a stack to its count note, nearest first.
const STACK_DISTANCES: [f64; 6] = [14.0, 20.0, 28.0, 40.0, 55.0, 75.0];

/// Position of a placed note: anchor x, baseline y, `text-anchor` value, and text box.
struct NoteSpot {
    x: f64,
    baseline: f64,
    anchor: &'static str,
    rect: Rect,
}

/// Return the point of `rect` nearest to `point`.
fn nearest_on(rect: Rect, point: (f64, f64)) -> (f64, f64) {
    (
        point.0.clamp(rect[0], rect[2]),
        point.1.clamp(rect[1], rect[3]),
    )
}

/// Place a one-line note of `width` pixels and font `size` beside `point` at the candidate
/// position of lowest cost.
///
/// At each distance of `distances`, the candidates are the two diagonal positions, the centered
/// position, and two positions beside the vertical through the point, below and above the point.
/// `inward` (`right`, `top`) names the side tried first: a note toward the right or top of
/// `point` when true. The cost adds, in square pixels: a very large cost per pixel outside
/// `area`; a hundred times the area shared with `placed`, each box widened by one character width,
/// so two notes never touch and read as one phrase; a marker footprint for each of `marks`
/// under the text; and half the squared distance, so a near position wins when the other costs
/// are equal.
#[allow(clippy::too_many_arguments)]
fn place_note(
    point: (f64, f64),
    width: f64,
    size: f64,
    inward: (bool, bool),
    distances: &[f64],
    area: Rect,
    placed: &[Rect],
    marks: &[(f64, f64)],
) -> NoteSpot {
    let (ascent, descent) = (0.8 * size, 0.25 * size);
    let gap = 0.6 * size;
    let footprint = 5.0 * size * size;
    let mut best: Option<(f64, NoteSpot)> = None;
    for &distance in distances {
        for up in [inward.1, !inward.1] {
            // Screen y grows downward: a note above the point ends `distance` above it.
            let baseline = if up {
                point.1 - distance - descent
            } else {
                point.1 + distance + ascent
            };
            for (dx, right) in [
                (distance, inward.0),
                (distance, !inward.0),
                (0.0, true),
                (3.0, inward.0),
                (3.0, !inward.0),
            ] {
                let (x, anchor, left) = if dx == 0.0 {
                    (point.0, "middle", point.0 - 0.5 * width)
                } else if right {
                    (point.0 + dx, "start", point.0 + dx)
                } else {
                    (point.0 - dx, "end", point.0 - dx - width)
                };
                let rect = [left, baseline - ascent, left + width, baseline + descent];
                let outside = (area[0] - rect[0]).max(0.0)
                    + (rect[2] - area[2]).max(0.0)
                    + (area[1] - rect[1]).max(0.0)
                    + (rect[3] - area[3]).max(0.0);
                let shared: f64 = placed
                    .iter()
                    .map(|other| {
                        let w = (rect[2] + gap).min(other[2]) - (rect[0] - gap).max(other[0]);
                        let h = (rect[3] + gap).min(other[3]) - (rect[1] - gap).max(other[1]);
                        w.max(0.0) * h.max(0.0)
                    })
                    .sum();
                let covered = marks
                    .iter()
                    .filter(|(mx, my)| {
                        *mx >= rect[0] && *mx <= rect[2] && *my >= rect[1] && *my <= rect[3]
                    })
                    .count() as f64;
                let cost = 1.0e6 * outside
                    + 100.0 * shared
                    + footprint * covered
                    + 0.5 * (dx * dx + distance * distance);
                if best.as_ref().is_none_or(|(c, _)| cost < *c) {
                    best = Some((
                        cost,
                        NoteSpot {
                            x,
                            baseline,
                            anchor,
                            rect,
                        },
                    ));
                }
            }
        }
    }
    best.map(|(_, spot)| spot)
        .expect("at least one candidate distance")
}

/// Return the panel corner `(right, top)` with the fewest markers, where a stack note points:
/// corner zones of 65 % of the width and 20 % of the height; rings weigh 100 markers; ties keep
/// the order upper left, lower left, upper right, lower right.
fn emptiest_corner(panel: &StagePanel) -> (bool, bool) {
    let (x0, x1) = panel.x_limits;
    let (y0, y1) = panel.y_limits;
    let marks = panel
        .layers
        .iter()
        .flat_map(|l| l.points.iter().map(|p| (*p, 1.0)))
        .chain(panel.highlight.rings.iter().map(|r| (r.point, 100.0)));
    let mut weights = [0.0f64; 4];
    let corners = [(false, true), (false, false), (true, true), (true, false)];
    for (p, weight) in marks {
        let (rx, ry) = ((p[0] - x0) / (x1 - x0), (p[1] - y0) / (y1 - y0));
        for (k, &(right, top)) in corners.iter().enumerate() {
            let in_x = if right { rx >= 0.35 } else { rx <= 0.65 };
            let in_y = if top { ry >= 0.80 } else { ry <= 0.20 };
            if in_x && in_y {
                weights[k] += weight;
            }
        }
    }
    let mut best = 0;
    for k in 1..4 {
        if weights[k] < weights[best] {
            best = k;
        }
    }
    corners[best]
}

/// Draw one panel of a view as its own SVG document and return its content and counts. `sizes`
/// gives the size of the ring names and stack notes.
fn draw_panel(
    view: &StageView,
    index: usize,
    contour: Option<&[[[f64; 2]; 2]]>,
    options: &PopulationStageOptions,
    figure: &FigureOptions,
    sizes: StageText,
) -> Result<DrawnPanel> {
    let panel = &view.data.panels[index];
    let styles = &view.layer_styles[index];
    let [a, b] = panel.pair;
    let zoomed = view.data.zoomed_variables.contains(&a) || view.data.zoomed_variables.contains(&b);
    // The panels show the size, the text sizes, and the markup rule of the figure.
    let panel_options = FigureOptions {
        title: String::new(),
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
    };
    let decor = Decor {
        equal_aspect: panel.equal_aspect,
        pad: false,
        grid: options.show_grid,
        items: "design markers",
        tick_count: zoomed.then_some(3),
        ..Decor::default()
    };
    let mut canvas = Canvas::new(
        &panel_options,
        &panel_axes,
        Axis {
            low: panel.x_limits.0,
            high: panel.x_limits.1,
        },
        Axis {
            low: panel.y_limits.0,
            high: panel.y_limits.1,
        },
        &decor,
    )?;
    let mut svg = String::new();
    if let Some(segments) = contour {
        let mut path = String::new();
        for [p, q] in segments {
            // The grid holds variables 0 (across) and 1 (up); a reversed pair swaps them.
            let (p, q) = if a == 0 {
                (*p, *q)
            } else {
                ([p[1], p[0]], [q[1], q[0]])
            };
            polyline_path(&mut path, &canvas, &[p, q]);
        }
        write!(
            svg,
            "<path class=\"contour\" d=\"{path}\" stroke=\"{}\" stroke-width=\"0.6\" stroke-opacity=\"0.6\" fill=\"none\"/>",
            hex(FIELD_LINE_COLOR)
        )
        .unwrap();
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
    for set in &panel.connectors {
        let mut path = String::new();
        for line in &set.polylines {
            polyline_path(&mut path, &canvas, line);
        }
        write!(
            svg,
            "<path class=\"{}\" d=\"{path}\" stroke=\"{}\" stroke-width=\"0.8\" fill=\"none\"{}/>",
            class_name(&set.role),
            hex(PHASE_COLOR),
            if set.dashed {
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
                    1.0,
                    6.0,
                    0.85,
                );
            }
        }
        svg.push_str("</g>");
    }
    let (mut plotted, mut skipped) = (0usize, 0usize);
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
                    let (x, y) = canvas.point(p[0], p[1]);
                    draw_mark(&mut svg, style, x, y, radius);
                    plotted += 1;
                } else {
                    skipped += 1;
                }
            }
            svg.push_str("</g>");
        }
    }
    let highlight = &panel.highlight;
    let mut path = String::new();
    for line in &highlight.links {
        polyline_path(&mut path, &canvas, line);
    }
    write!(
        svg,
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
    if let Some([start, end]) = highlight.step
        && start.iter().chain(&end).all(|v| v.is_finite())
    {
        svg.push_str("<g class=\"highlight-step\">");
        draw_arrow(
            &mut svg,
            canvas.point(start[0], start[1]),
            canvas.point(end[0], end[1]),
            HIGHLIGHT_COLOR,
            2.4,
            9.0,
            1.0,
        );
        svg.push_str("</g>");
    }
    // Rings, names, notes, and edge marks are not clipped, so a design on a bound keeps them.
    svg.push_str("</g><g>");
    let spans = [
        panel.x_limits.1 - panel.x_limits.0,
        panel.y_limits.1 - panel.y_limits.0,
    ];
    let ring_radius = view.base_radius * RING_AREA.sqrt();
    let finite = |p: &[f64; 2]| p[0].is_finite() && p[1].is_finite();
    svg.push_str("<g class=\"highlight-ring\">");
    for ring in highlight.rings.iter().filter(|r| finite(&r.point)) {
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
        let (x, y) = canvas.point(ring.point[0], ring.point[1]);
        draw_ring(&mut svg, ring.role, x, y, radius);
    }
    svg.push_str("</g><g class=\"ring-name\">");
    // Names and the stack note are placed one by one (rings first, then the stack note) at the
    // candidate position of lowest cost (see `place_note`). The rings and the marks are
    // obstacles, and so is each text placed before.
    let area = [
        canvas.left,
        canvas.top,
        canvas.left + canvas.width,
        canvas.top + canvas.height,
    ];
    let marks: Vec<(f64, f64)> = panel
        .layers
        .iter()
        .flat_map(|layer| layer.points.iter())
        .filter(|p| finite(p))
        .map(|p| canvas.point(p[0], p[1]))
        .collect();
    let mut placed: Vec<Rect> = highlight
        .rings
        .iter()
        .filter(|r| finite(&r.point))
        .map(|ring| {
            let (x, y) = canvas.point(ring.point[0], ring.point[1]);
            [
                x - ring_radius,
                y - ring_radius,
                x + ring_radius,
                y + ring_radius,
            ]
        })
        .collect();
    let font = sizes.note;
    for ring in highlight.rings.iter().filter(|r| finite(&r.point)) {
        let Some(name) = &ring.name else { continue };
        // The name tries the side toward the panel center first, with a thin leader to its ring.
        let inward = (
            ring.point[0] - panel.x_limits.0 <= 0.5 * spans[0],
            ring.point[1] - panel.y_limits.0 <= 0.5 * spans[1],
        );
        let point = canvas.point(ring.point[0], ring.point[1]);
        let width = text_width(&escape(name), font);
        let spot = place_note(
            point,
            width,
            font,
            inward,
            &NAME_DISTANCES,
            area,
            &placed,
            &marks,
        );
        placed.push(spot.rect);
        // The leader runs from the ring edge to the nearest point of the text box.
        let end = nearest_on(spot.rect, point);
        let length = (end.0 - point.0).hypot(end.1 - point.1);
        if length > ring_radius + 2.0 {
            let start = (
                point.0 + (end.0 - point.0) * ring_radius / length,
                point.1 + (end.1 - point.1) * ring_radius / length,
            );
            write!(
                svg,
                "<path d=\"M{:.2},{:.2}L{:.2},{:.2}\" stroke=\"{}\" stroke-width=\"0.8\"/>",
                start.0,
                start.1,
                end.0,
                end.1,
                hex(NEUTRAL_COLOR),
            )
            .unwrap();
        }
        write!(
            svg,
            "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"{}\" font-size=\"{}\" fill=\"{h}\" stroke=\"{BACKGROUND}\" stroke-width=\"2.5\" stroke-linejoin=\"round\" paint-order=\"stroke\">{}</text>",
            spot.x,
            spot.baseline,
            spot.anchor,
            font,
            escape(name),
            h = hex(HIGHLIGHT_COLOR),
        )
        .unwrap();
    }
    svg.push_str("</g>");
    if let Some(note) = &panel.stack_note
        && finite(&note.at)
    {
        // The count first tries the side toward the panel corner with the fewest markers.
        let (right, top) = emptiest_corner(panel);
        let point = canvas.point(note.at[0], note.at[1]);
        let width = text_width(&escape(&note.text), font);
        let spot = place_note(
            point,
            width,
            font,
            (right, top),
            &STACK_DISTANCES,
            area,
            &placed,
            &marks,
        );
        let end = nearest_on(spot.rect, point);
        write!(
            svg,
            "<g class=\"stack-note\"><path d=\"M{:.2},{:.2}L{:.2},{:.2}\" stroke=\"{}\" stroke-width=\"0.8\" stroke-dasharray=\"1.3 2\"/><text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"{}\" font-size=\"{}\" fill=\"{h}\" stroke=\"{BACKGROUND}\" stroke-width=\"2.5\" stroke-linejoin=\"round\" paint-order=\"stroke\">{}</text></g>",
            point.0,
            point.1,
            end.0,
            end.1,
            hex(MEMBER_EDGE_COLOR),
            spot.x,
            spot.baseline,
            spot.anchor,
            font,
            escape(&note.text),
            h = hex(HIGHLIGHT_COLOR),
        )
        .unwrap();
    }
    edge_glyphs_svg(
        &mut svg,
        &canvas,
        &panel.outside,
        panel.x_limits,
        panel.y_limits,
    );
    canvas.svg.push_str(&svg);
    let height = canvas.figure_height;
    let finished = canvas.finish_with_note("", plotted, skipped);
    let start = finished
        .svg
        .find('>')
        .ok_or_else(|| invalid("panel has no SVG root"))?;
    Ok(DrawnPanel {
        content: finished.svg[start + 1..finished.svg.len() - 6].to_string(),
        height,
        plotted,
        skipped,
    })
}

/// Draw one group of class `edge-glyph`: for each finite design of `outside`, a small grey
/// triangle on the nearest edge of the zoom window `x_limits` by `y_limits`, pointing outward (left
/// or right when x is outside, otherwise down or up). Nothing is drawn without such a design.
/// Glyphs are not records and add no count; the stage views and the generic population view share
/// this drawing.
pub(crate) fn edge_glyphs_svg(
    svg: &mut String,
    canvas: &Canvas,
    outside: &[[f64; 2]],
    x_limits: (f64, f64),
    y_limits: (f64, f64),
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
        write!(
            svg,
            "<path d=\"M{:.2},{:.2}L{:.2},{:.2}L{:.2},{:.2}Z\" fill=\"{}\"/>",
            x + dx * h,
            y + dy * h,
            x - dy * w,
            y + dx * w,
            x + dy * w,
            y - dx * w,
            hex(NEUTRAL_COLOR)
        )
        .unwrap();
    }
    svg.push_str("</g>");
}
