// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Figure grids, scatter matrices, box histories, and per-component figures.

use crate::diagnostic::label_check;
use crate::fonts::text_width;
use crate::style::{BACKGROUND, FONT_FAMILY, MUTED_TEXT, TEXT};
use crate::{AxesOptions, Camera3d, FigureOptions, FigureText, Result, Series2d, SvgPlot, invalid};
use ndarray::ArrayView2;
use std::fmt::Write;

/// Compose generated SVG plots into a figure grid, without a title.
///
/// Each child keeps its size, view box, axes, legend, and omission note; clip identifiers stay
/// unique. A child is centered horizontally in its cell and aligned to the top, so the titles of
/// one row line up. Every cell has the size of the largest child. [`svg_grid_with_title`] composes
/// the same grid below a figure title.
///
/// Inputs: one to 64 plots of this crate, with at most 64 MiB of SVG text in total, and `columns`
/// in `1..=plots.len()`. Each child size comes from its numeric root `width` and `height`: width
/// 240 to 8192 pixels, height 100 to 8192 pixels. A figure that caps the height of its data area,
/// such as [`crate::intervals_svg`] with few rows, can be lower than `FigureOptions::height`.
/// Output: the grid; its counts sum the child counts, so a sample shown in several panels counts
/// once per panel.
///
/// # Errors
///
/// `InvalidInput` for a plot count or column count outside these ranges, more than 64 MiB of SVG
/// text, a child that is not a generated SVG document or has a size outside these ranges, and a
/// figure larger than 32768 pixels per side.
pub fn svg_grid(plots: &[SvgPlot], columns: usize) -> Result<SvgPlot> {
    svg_grid_with_title(plots, columns, "", FigureText::STANDARD.title)
}

/// Compose generated SVG plots into a figure grid, as [`svg_grid`] does, with `title` centered
/// above the grid.
///
/// Inputs: the panels and the column count of [`svg_grid`]; the figure title, plain text that is
/// escaped and processed with the default markup ([`crate::TextInterpreter::Tex`]: "^3" becomes a
/// superscript); and `title_font_size`, the title size in pixels, finite and positive. Pass 18, the
/// default [`FigureOptions::title_font_size`], for panels with the default text sizes. Pass the
/// title size of the panels when they scale their text, so that the title keeps its ratio to the
/// panel text.
///
/// Output: the grid of [`svg_grid`] below a title band of `ceil(title_font_size + 16)` pixels (34
/// pixels at 18): 8 pixels, the title line, and 8 pixels below its baseline. An empty title draws
/// no band, so the result equals [`svg_grid`]. [`svg_grid_size`] gives the figure size without
/// drawing it.
///
/// # Errors
///
/// `InvalidInput` for the errors of [`svg_grid`], also when the band makes the figure taller than
/// 32768 pixels; a title longer than 4096 bytes or with invalid XML characters; and a title size
/// that is not finite and positive.
pub fn svg_grid_with_title(
    plots: &[SvgPlot],
    columns: usize,
    title: &str,
    title_font_size: f64,
) -> Result<SvgPlot> {
    compose_grid(plots, columns, title, title_font_size, None)
}

/// Compose generated SVG plots into a grid without a title, as [`svg_grid`] does, with one width
/// per grid column: column `c` is `widths[c]` pixels wide, and each child stands at the left edge
/// of its cell. A view that draws a color key beside one panel widens only the column of that
/// panel, so the other panels of the column keep the data width of their row neighbors.
///
/// Inputs: the panels of [`svg_grid`] and `widths`, one width per column (`columns =
/// widths.len()`), each at least the width of every child in that column. Errors: those of
/// [`svg_grid`], and a child wider than its column.
pub(crate) fn svg_grid_with_widths(plots: &[SvgPlot], widths: &[u32]) -> Result<SvgPlot> {
    compose_grid(
        plots,
        widths.len(),
        "",
        FigureText::STANDARD.title,
        Some(widths),
    )
}

/// Compose the grid of [`svg_grid_with_title`]; with `widths`, the grid of
/// [`svg_grid_with_widths`].
fn compose_grid(
    plots: &[SvgPlot],
    columns: usize,
    title: &str,
    title_font_size: f64,
    widths: Option<&[u32]>,
) -> Result<SvgPlot> {
    if !(title_font_size.is_finite() && title_font_size > 0.0) {
        return Err(invalid("font sizes must be finite and positive"));
    }
    label_check(title)?;
    if plots.is_empty() || plots.len() > 64 || columns == 0 || columns > plots.len() {
        return Err(invalid(
            "SVG grid requires one to 64 panels and valid column count",
        ));
    }
    let mut bytes = 0usize;
    let mut dimensions = Vec::new();
    let mut plotted = 0usize;
    let mut skipped = 0usize;
    let mut hidden_back_faces = 0usize;
    for p in plots {
        bytes = bytes
            .checked_add(p.svg.len())
            .ok_or_else(|| invalid("panel byte count overflow"))?;
        if bytes > 64 * 1024 * 1024 {
            return Err(invalid("SVG panels exceed 64 MiB"));
        }
        let end = p
            .svg
            .find('>')
            .ok_or_else(|| invalid("panel has no SVG root"))?;
        if !p.svg.starts_with("<svg ") || !p.svg.ends_with("</svg>") {
            return Err(invalid("panel must be a generated SVG document"));
        }
        let root = &p.svg[..end];
        let width = dimension(root, "width")?;
        let height = dimension(root, "height")?;
        // Figures that cap their data height can be lower than the 200-pixel option minimum.
        if !(240..=8192).contains(&width) || !(100..=8192).contains(&height) {
            return Err(invalid("panel dimensions exceed plot bounds"));
        }
        dimensions.push((end, width, height));
        plotted = plotted
            .checked_add(p.plotted)
            .ok_or_else(|| invalid("panel counts overflow"))?;
        skipped = skipped
            .checked_add(p.skipped)
            .ok_or_else(|| invalid("panel counts overflow"))?;
        hidden_back_faces = hidden_back_faces
            .checked_add(p.hidden_back_faces)
            .ok_or_else(|| invalid("panel counts overflow"))?;
    }
    let panel_width = dimensions.iter().map(|d| d.1).max().unwrap_or(240);
    let panel_height = dimensions.iter().map(|d| d.2).max().unwrap_or(200);
    let text = FigureText {
        title: title_font_size,
        ..FigureText::STANDARD
    };
    let title_size = (!title.is_empty()).then_some(title_font_size);
    let [mut width, height] = svg_grid_size(
        [panel_width, panel_height],
        plots.len(),
        columns,
        title_size,
    )?;
    // Left edge of each column: equal cells, or the given column widths.
    let column_x: Vec<f64> = match widths {
        Some(widths) => {
            if dimensions
                .iter()
                .enumerate()
                .any(|(i, d)| d.1 > widths[i % columns])
            {
                return Err(invalid("a grid panel is wider than its column"));
            }
            width = widths.iter().sum();
            if width > 32768 {
                return Err(invalid("figure grid exceeds 32768 pixels per side"));
            }
            widths
                .iter()
                .scan(0.0, |x, &w| {
                    let left = *x;
                    *x += f64::from(w);
                    Some(left)
                })
                .collect()
        }
        None => (0..columns)
            .map(|c| (c * panel_width as usize) as f64)
            .collect(),
    };
    let band = title_band(title_size) as usize;
    // Without a title, the grid takes the names of its panels.
    let name = crate::figure_name(title, || {
        let parts: Vec<&str> = plots
            .iter()
            .filter_map(|p| crate::root_title(&p.svg))
            .filter(|t| !t.is_empty())
            .collect();
        if parts.is_empty() {
            "Numerical figure grid".into()
        } else {
            crate::unescape(&parts.join("; "))
        }
    });
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>{name}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/>"
    );
    if !title.is_empty() {
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"{FONT_FAMILY}\" font-size=\"{}\" fill=\"{TEXT}\">{}</text>",
            width as f64 / 2.0,
            8.0 + text.title,
            text.title,
            text.markup(title)
        )
        .unwrap();
    }
    // Each panel keeps its own size: it is centered horizontally in its cell (at the left edge
    // with column widths) and aligned to the top, so the titles of one row line up even when the
    // panels have different heights.
    for (i, (p, &(end, w, h))) in plots.iter().zip(&dimensions).enumerate() {
        let inset = if widths.is_some() {
            0.0
        } else {
            f64::from(panel_width - w) / 2.0
        };
        nest(
            &mut svg,
            &p.svg[end + 1..p.svg.len() - 6],
            i,
            column_x[i % columns] + inset,
            (band + i / columns * panel_height as usize) as f64,
            (w, h),
            (w, h),
        );
    }
    svg.push_str("</svg>");
    Ok(SvgPlot {
        svg: crate::coordinate_band::bound_coordinates(svg),
        plotted,
        skipped,
        hidden_back_faces,
    })
}

/// Return the size of the figure that [`svg_grid_with_title`] composes, without drawing it.
///
/// Use it to check a figure size before a long computation draws the figure, for example against
/// the raster limits of [`crate::png_raster_size`]. [`svg_grid_with_title`] computes its own size
/// here, so the two cannot disagree.
///
/// Inputs: `panel`, the largest panel `[width, height]` in pixels (each cell of the grid has this
/// size; width 240 to 8192, height 100 to 8192); `panels`, the number of panels, one to 64;
/// `columns`, one to `panels`; and `title_font_size`, the title size in pixels (finite and
/// positive), or `None` for a grid without a title. Output:
/// `[panel[0] * columns, panel[1] * rows + band]` in pixels, with `rows = ceil(panels / columns)`
/// and the title band `ceil(title_font_size + 16)` (0 without a title).
///
/// # Errors
///
/// `InvalidInput` for a panel count, column count, panel size, or title size outside these ranges,
/// and for a figure larger than 32768 pixels per side.
pub fn svg_grid_size(
    panel: [u32; 2],
    panels: usize,
    columns: usize,
    title_font_size: Option<f64>,
) -> Result<[u32; 2]> {
    if title_font_size.is_some_and(|size| !(size.is_finite() && size > 0.0)) {
        return Err(invalid("font sizes must be finite and positive"));
    }
    if panels == 0 || panels > 64 || columns == 0 || columns > panels {
        return Err(invalid(
            "SVG grid requires one to 64 panels and valid column count",
        ));
    }
    if !(240..=8192).contains(&panel[0]) || !(100..=8192).contains(&panel[1]) {
        return Err(invalid("panel dimensions exceed plot bounds"));
    }
    let width = u64::from(panel[0]) * columns as u64;
    let height =
        u64::from(panel[1]) * panels.div_ceil(columns) as u64 + title_band(title_font_size);
    if width > 32768 || height > 32768 {
        return Err(invalid("figure grid exceeds 32768 pixels per side"));
    }
    // Both sides are at most 32768, so they fit u32.
    Ok([width as u32, height as u32])
}

/// Return the height in pixels of the title band of a figure grid: 8 pixels, the title line, and 8 pixels below its
/// baseline, `ceil(title_font_size + 16)`, or 0 without a title.
///
/// The cap keeps a huge title size from overflowing; a capped band is above the 32768-pixel limit of
/// [`svg_grid_size`], which rejects it.
fn title_band(title_font_size: Option<f64>) -> u64 {
    title_font_size.map_or(0, |size| (size + 16.0).min(65536.0).ceil() as u64)
}

/// Smallest left margin in pixels of the inner matrix columns, which hold tick marks but no
/// vertical tick labels.
const INNER_MARGIN: f64 = 12.0;

/// Right margin in pixels of a matrix panel: the right margin of a frame without a color key.
const RIGHT_MARGIN: f64 = 24.0;

/// Smallest data-area width of a matrix panel in pixels: three matrix columns then fit the
/// 640-pixel full column width with the tick-label gutter of the first column.
const MIN_DATA_WIDTH: f64 = 120.0;

/// Width of the empty track between the design-variable block and the measure block of a square
/// matrix, as a share of a data-area width (the share of the DesignOptPy matrix).
const BLOCK_GAP: f64 = 0.12;

/// Distance in pixels from the right edge of a histogram to its count labels.
const COUNT_SCALE_OFFSET: f64 = 7.0;

/// Which pairs of sample columns a scatter matrix draws (see [`scatter_matrix_svg`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MatrixPairs {
    /// Every pair in both orders, with a histogram of each column on the diagonal. This is the
    /// default.
    #[default]
    Full,
    /// Each pair once, below the diagonal, with a histogram of each column on the diagonal. The
    /// upper triangle stays empty.
    LowerTriangle,
    /// Each measure against each design variable: one row per measure, one column per design
    /// variable, and no histograms. These are the pairs that a surrogate model learns. The figure
    /// is smaller than the full matrix, so it suits a report page. Needs
    /// `0 < MatrixLayout::measure_count < column count`.
    MeasureVariable,
}

/// Arrangement of a scatter matrix: the drawn pairs and the split of the columns into design
/// variables and measures.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MatrixLayout {
    /// Drawn pairs. Default: [`MatrixPairs::Full`].
    pub pairs: MatrixPairs,
    /// Number of trailing sample columns that are measures; the columns before them are design
    /// variables. 0 means no measures. With [`MatrixPairs::Full`] and
    /// [`MatrixPairs::LowerTriangle`], a light blue-grey tint marks the panels that pair a
    /// measure with a design variable. Default: 0.
    pub measure_count: usize,
}

/// Draw pairs of sample columns as a matrix of scatter panels.
///
/// The figure displays paired observations. It does not estimate correlations or fill in missing
/// values. A panel plots the variable of its matrix row against the variable of its matrix
/// column. All panels of one matrix column share their horizontal variable and range; all panels
/// of one matrix row share their vertical variable. Axis labels appear on the outer panels only.
/// In the square layouts, the diagonal shows a histogram of each variable on the horizontal range
/// of its matrix column. All histograms share one count range, because every column has the same
/// samples, so one count scale marks that range on one histogram and a note above the matrix
/// names it. Variables whose names end with the same unit in parentheses, such as "(mm)", share
/// one range, and the data areas are square, so pairs in one unit have one screen scale. With
/// measures, an empty track splits the design-variable block from the measure block.
///
/// A full matrix of many variables is a screen figure: at five variables it is about 1300 pixels
/// wide, so its text is too small at the width of a report page. For a report, draw two pictures:
/// a [`MatrixPairs::LowerTriangle`] matrix of the design variables only, and a
/// [`MatrixPairs::MeasureVariable`] matrix of all columns.
///
/// Inputs:
/// - `samples`: one sample per row, one variable per column, two or more columns.
/// - `names`: one name per column.
/// - `good`: optional labels, one per row: good samples are green circles, bad samples red
///   crosses, as in [`crate::scatter_svg`].
/// - `box_bounds`: optional finite, ordered lower and upper bounds per column. Every pair panel
///   draws the projection of the box, such as a solution box, as a blue outline above the samples,
///   and automatic ranges include the box. A box projection also holds samples that lie outside
///   the box in another variable, so samples inside the box in all variables get a dark ring, and
///   a note says so.
/// - `layout`: the drawn pairs and the number of trailing measure columns ([`MatrixLayout`]).
/// - `figure`: `width` and `height` set the minimum size of the whole matrix, and `title` its
///   title. Only the first column holds vertical tick labels; the inner columns keep a narrow
///   margin. Each data area is at least 120 pixels wide. The text bands follow the text sizes of
///   `figure`.
/// - `axes`: `x_limits` and `y_limits` replace the automatic range of every horizontal and every
///   vertical variable. `equal_aspect == Some(false)` keeps separate ranges for one unit. The
///   names label the axes, so `x_label` and `y_label` are not drawn.
///
/// Output: one figure with a legend above the matrix that names the classes, the box, and the
/// ring. When a sample has a nonfinite value, a footer counts samples: all, those that some
/// scatter panel shows, those with a nonfinite value, and those in no panel. `SvgPlot::plotted` and `SvgPlot::skipped` count marks
/// over all panels, so a sample counts once per panel.
///
/// # Errors
///
/// `InvalidInput` for the errors of [`FigureOptions::validate`] or [`AxesOptions::validate`]; fewer
/// than two or more than 64 columns, or a name count other than the column count; a label count
/// other than the row count; box bounds that are not one finite, ordered pair per column; a
/// measure count not below the column count, or zero with [`MatrixPairs::MeasureVariable`];
/// invalid name text; more than 64 panels; more records over all panels (rows times panels) than
/// `figure.max_points`; a matrix larger than 32768 pixels per side, also through large text sizes;
/// and a margin that leaves a panel too narrow.
pub fn scatter_matrix_svg(
    samples: ArrayView2<'_, f64>,
    names: &[String],
    good: Option<&[bool]>,
    box_bounds: Option<(&[f64], &[f64])>,
    layout: &MatrixLayout,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    if names.len() != samples.ncols() || names.len() < 2 || names.len() > 64 {
        return Err(invalid(
            "scatter matrix needs two to 64 named sample columns",
        ));
    }
    let measures = layout.measure_count;
    if measures >= names.len() || (measures == 0 && layout.pairs == MatrixPairs::MeasureVariable) {
        return Err(invalid(
            "scatter matrix measure count must be below the column count, and positive for measure-variable pairs",
        ));
    }
    if good.is_some_and(|g| g.len() != samples.nrows()) {
        return Err(invalid("scatter matrix labels need one value per sample"));
    }
    if box_bounds.is_some_and(|(low, high)| {
        low.len() != names.len()
            || high.len() != names.len()
            || low
                .iter()
                .zip(high)
                .any(|(l, h)| !l.is_finite() || !h.is_finite() || l > h)
    }) {
        return Err(invalid(
            "scatter matrix box bounds need one finite ordered pair per column",
        ));
    }
    for name in names {
        label_check(name)?;
    }
    let n = names.len();
    // The first measure column. Design variables are the columns before it.
    let first_measure = n - measures;
    // Each drawn pair as (horizontal column, vertical column), in row order.
    let pairs: Vec<(usize, usize)> = match layout.pairs {
        MatrixPairs::Full => (0..n)
            .flat_map(|y| (0..n).filter(move |&x| x != y).map(move |x| (x, y)))
            .collect(),
        MatrixPairs::LowerTriangle => (0..n).flat_map(|y| (0..y).map(move |x| (x, y))).collect(),
        MatrixPairs::MeasureVariable => (first_measure..n)
            .flat_map(|y| (0..first_measure).map(move |x| (x, y)))
            .collect(),
    };
    let histograms = layout.pairs != MatrixPairs::MeasureVariable;
    if pairs.len() > 64
        || samples
            .nrows()
            .checked_mul(pairs.len())
            .is_none_or(|n| n > figure.max_points)
    {
        return Err(invalid(
            "scatter matrix exceeds panel or total record limits",
        ));
    }
    // Matrix rows and columns. A square layout has one row and one column per variable; the
    // measure-variable layout has one row per measure and one column per design variable.
    let (matrix_columns, matrix_rows, first_row) = if histograms {
        (n, n, 0)
    } else {
        (first_measure, measures, first_measure)
    };
    // One automatic range per variable, from all its finite values, so every panel of a matrix
    // column (or row) maps a value to the same position. Explicit limits in `axes` win.
    let mut ranges: Vec<(f64, f64)> = (0..n)
        .map(|column| {
            let box_ends =
                box_bounds.map_or(Vec::new(), |(low, high)| vec![low[column], high[column]]);
            let axis = crate::Axis::from_values(
                samples.column(column).iter().copied().chain(box_ends),
                None,
            )
            .padded(0.04);
            (axis.low, axis.high)
        })
        .collect();
    // Variables whose names end with the same unit in parentheses, such as "(mm)", share the
    // union of their ranges. With square data areas (below), a pair of such variables then has one
    // screen scale, so distances in that unit look equal in both directions.
    // `axes.equal_aspect == Some(false)` turns this off.
    let units: Vec<Option<String>> = names
        .iter()
        .map(|name| crate::frame::label_unit(name))
        .collect();
    let shared = axes.equal_aspect != Some(false)
        && (0..n).any(|i| units[i].is_some() && (0..i).any(|j| units[j] == units[i]));
    if shared {
        for i in 0..n {
            let group: Vec<usize> = (0..n)
                .filter(|&j| units[i].is_some() && units[j] == units[i])
                .collect();
            if group.len() > 1 {
                let low = group
                    .iter()
                    .map(|&j| ranges[j].0)
                    .fold(f64::INFINITY, f64::min);
                let high = group
                    .iter()
                    .map(|&j| ranges[j].1)
                    .fold(f64::NEG_INFINITY, f64::max);
                ranges[i] = (low, high);
            }
        }
    }
    let horizontal = |variable: usize| axes.x_limits.unwrap_or(ranges[variable]);
    let vertical = |variable: usize| axes.y_limits.unwrap_or(ranges[variable]);
    let text = figure.text();
    // The first matrix column holds the vertical tick labels and the axis label of every row (the
    // gutter); the inner columns share these labels, so they keep only a narrow margin for their
    // tick marks. Whole pixels keep the data areas of all columns equally wide.
    let gutter = ((first_row..n)
        // The first row of the lower triangle holds only a histogram, without vertical ticks.
        .filter(|&variable| layout.pairs != MatrixPairs::LowerTriangle || variable > 0)
        .map(|variable| {
            let (low, high) = vertical(variable);
            crate::frame::Ticks::new(crate::Axis { low, high }, 6, false).max_width(text.axes)
        })
        .fold(0.0, f64::max)
        + 14.0
        + (text.label + 10.0)
        + 10.0)
        .ceil();
    // The bottom panel of a column centers its horizontal tick labels on the ticks, so the first
    // and the last label can reach half their width past the data area. Each panel nests in its
    // own viewport, which would clip that part, so every column keeps it on both sides. The
    // panels choose their ticks from `MATRIX_TICKS` bins or fewer (fewer when labels crowd).
    let half_label: Vec<f64> = (0..matrix_columns)
        .map(|variable| {
            let (low, high) = horizontal(variable);
            let widest = (1..=crate::chart::MATRIX_TICKS)
                .map(|count| {
                    crate::frame::Ticks::new(crate::Axis { low, high }, count, false)
                        .max_width(text.axes)
                })
                .fold(0.0, f64::max);
            (widest / 2.0 + 2.0).ceil()
        })
        .collect();
    let margin = |column: usize| {
        let base = if column == 0 { gutter } else { INNER_MARGIN };
        base.max(half_label[column])
    };
    // Width right of a panel that only the overhang of its last tick label uses.
    let label_overhang = |column: usize| (half_label[column] - RIGHT_MARGIN).max(0.0);
    // Bands of a panel frame that hold text, in whole pixels (26, 20, 20, and 25 at the default
    // sizes): the band above the data area, the count note line (legend size), the horizontal
    // tick labels, and the horizontal axis label. A matrix is at most 32768 pixels tall, so bands
    // that cannot fit one panel are an input error before they become whole pixels.
    let bands = [26.0, text.legend + 6.0, text.axes + 6.0, text.label + 10.0].map(f64::round);
    if 8.0 + bands.iter().sum::<f64>() > 32768.0 {
        return Err(invalid("scatter matrix exceeds 32768 pixels per side"));
    }
    let [top_band, note_band, tick_band, label_band] = bands.map(|band| band as u32);
    let bottom_band = 8 + note_band + tick_band + label_band;
    // A square layout with design variables and measures leaves an empty track between the two
    // blocks, a share of a data area wide, so the blocks read apart (the DesignOptPy matrix does
    // the same).
    let split = histograms && measures > 0;
    let block_share = if split { BLOCK_GAP } else { 0.0 };
    // The data areas share the figure width that the margins leave, and keep a minimum width.
    let margins: f64 = (0..matrix_columns)
        .map(|c| margin(c) + RIGHT_MARGIN + label_overhang(c))
        .sum::<f64>();
    let data_width = ((f64::from(figure.width) - margins) / (matrix_columns as f64 + block_share))
        .floor()
        .max(MIN_DATA_WIDTH);
    let block_gap = (block_share * data_width).round();
    let panel_width = |column: usize| (margin(column) + data_width + RIGHT_MARGIN) as u32;
    // The nested viewport of a panel: the panel and the overhang of its last tick label.
    let cell_width = |column: usize| panel_width(column) + label_overhang(column) as u32;
    let gap_before = |index: usize, first_block: usize| {
        if split && index >= first_block {
            block_gap
        } else {
            0.0
        }
    };
    let column_x = |column: usize| {
        (0..column).map(|c| f64::from(cell_width(c))).sum::<f64>()
            + gap_before(column, first_measure)
    };
    // Data-area height: square data areas for a shared unit, else a share of the figure height.
    // A drawn panel is at least 200 pixels tall (the smallest figure), so an upper-row panel
    // keeps a data area of at least 148 pixels.
    let data_height = if shared {
        data_width as u32
    } else {
        (figure.height / matrix_rows as u32)
            .max(240)
            .saturating_sub(top_band + bottom_band)
    }
    .max(148);
    // A panel has 26 pixels above its data area and, below it, an 8-pixel tick band and a note
    // line (20 pixels). Only the bottom row adds tick labels (20 pixels) and the band of the
    // horizontal axis label (25 pixels): every column shares one horizontal range. The matrix
    // crops the note line of every panel: one footer replaces the notes. The text bands follow
    // the text sizes; the pixel counts hold for the default sizes.
    let render_height = |row: usize| {
        data_height
            + top_band
            + if row + 1 == matrix_rows {
                bottom_band
            } else {
                8 + note_band
            }
    };
    // Every column has the same samples, so all histograms share one count range: 0 to the
    // largest bin of any column. One histogram marks it at its right, where no panel stands: the
    // first one in the lower triangle, the last one in the full matrix.
    let scale_histogram = if layout.pairs == MatrixPairs::Full {
        n - 1
    } else {
        0
    };
    // The count label 0 is centered on the lower edge of the data area, so it reaches half a
    // tick-label height below it. An upper row keeps only an 8-pixel tick band there, so the row
    // of the count scale shows that much more of its panels, which stay blank there.
    let count_room = |row: usize| {
        if histograms && row == scale_histogram && row + 1 != matrix_rows {
            ((0.5 * text.axes).ceil() as u32).saturating_sub(8)
        } else {
            0
        }
    };
    let shown_height = |row: usize| render_height(row) - note_band + count_room(row);
    let row_top = |row: usize| {
        (0..row).map(|r| shown_height(r) as f64).sum::<f64>()
            + gap_before(row + first_row, first_measure)
    };
    let column_values: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            samples
                .column(i)
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect()
        })
        .collect();
    let peak = column_values
        .iter()
        .map(|values| histogram_bins(values).3.into_iter().max().unwrap_or(0))
        .max()
        .unwrap_or(0);
    // The count labels lie in the right margin of their histogram; a wide peak count widens the
    // viewport of that histogram, and with it the figure when the histogram is in the last column.
    let scale_width = (f64::from(panel_width(scale_histogram)) + COUNT_SCALE_OFFSET - RIGHT_MARGIN
        + text_width(&peak.to_string(), text.axes)
        + 4.0)
        .ceil() as u32;
    let histogram_width = |column: usize| {
        if histograms && column == scale_histogram {
            cell_width(column).max(scale_width)
        } else {
            cell_width(column)
        }
    };
    // A legend above the matrix names the sample classes and the box.
    // The legend and the footer count samples, not marks: one sample is a mark in every panel
    // that draws it. A sample is shown when some scatter panel draws it: both coordinates of the
    // panel are finite.
    let shown: Vec<bool> = (0..samples.nrows())
        .map(|r| {
            pairs
                .iter()
                .any(|&(x, y)| samples[[r, x]].is_finite() && samples[[r, y]].is_finite())
        })
        .collect();
    let mut legend = Vec::new();
    if let Some(values) = good {
        let accepted = (0..samples.nrows())
            .filter(|&r| shown[r] && values[r])
            .count();
        let rejected = (0..samples.nrows())
            .filter(|&r| shown[r] && !values[r])
            .count();
        legend.push(crate::frame::LegendEntry {
            text: format!("good design ({accepted})"),
            handle: crate::frame::Handle::Marker {
                color: crate::style::GOOD_COLOR,
                shape: crate::frame::Shape::Circle,
            },
        });
        legend.push(crate::frame::LegendEntry {
            text: format!("bad design ({rejected})"),
            handle: crate::frame::Handle::Marker {
                color: crate::style::BAD_COLOR,
                shape: crate::frame::Shape::Cross,
            },
        });
    }
    // A sample inside a box projection can lie outside the box in another variable. A ring marks
    // the samples inside the box in all variables, so the reader can tell the two apart.
    let inside: Option<Vec<bool>> = box_bounds.map(|(low, high)| {
        samples
            .rows()
            .into_iter()
            .map(|row| {
                row.iter()
                    .zip(low.iter().zip(high))
                    .all(|(v, (l, h))| v.is_finite() && l <= v && v <= h)
            })
            .collect()
    });
    if histograms && measures > 0 {
        legend.push(crate::frame::LegendEntry {
            text: "tinted: measure against design variable".into(),
            handle: crate::frame::Handle::Patch {
                fill: "#EEF2F7".into(),
                opacity: 1.0,
                stroke: Some([0xBB, 0xBB, 0xBB]),
            },
        });
    }
    let mut notes: Vec<String> = Vec::new();
    if histograms {
        notes.push(format!(
            "diagonal: histogram of each column on one count scale, 0 to {peak} {}, marked on the {} histogram",
            if peak == 1 { "sample" } else { "samples" },
            if layout.pairs == MatrixPairs::Full {
                "last"
            } else {
                "first"
            }
        ));
    }
    if box_bounds.is_some() {
        legend.push(crate::frame::LegendEntry {
            text: "box (projection on each pair)".into(),
            handle: crate::frame::Handle::Outline {
                color: crate::style::BLUE,
                width: 2.0,
                dashed: false,
            },
        });
        let count = inside
            .as_ref()
            .map_or(0, |rows| rows.iter().filter(|&&v| v).count());
        legend.push(crate::frame::LegendEntry {
            text: format!("inside the box in all variables ({count})"),
            handle: crate::frame::Handle::Ring,
        });
        notes.push(
            "a box projection also contains samples that lie outside the box in another variable"
                .into(),
        );
    }
    let title_band = if figure.title.is_empty() {
        0.0
    } else {
        text.title + 16.0
    };
    let last = matrix_columns - 1;
    let width = (column_x(last) + f64::from(histogram_width(last))) as usize;
    let rows = crate::frame::legend_rows(&legend, width as f64 - 40.0, text.legend);
    // The notes wrap to the figure width at the legend size, one line step per line.
    let note_lines: Vec<String> = notes
        .iter()
        .flat_map(|note| crate::surrogate_views::wrap_note(note, width as f64 - 24.0, text.legend))
        .collect();
    let note_step = text.legend + 4.0;
    let header = title_band
        + crate::frame::legend_height(&legend, &rows.rows, text.legend)
        + if rows.rows.is_empty() { 0.0 } else { 8.0 }
        + if note_lines.is_empty() {
            0.0
        } else {
            note_lines.len() as f64 * note_step + 2.0
        };
    // A sample with a nonfinite value is incomplete; it is in no panel when it is not shown.
    let count_text = |shown: usize, incomplete: usize, absent: usize| {
        format!(
            "{} samples, {} scatter panels{}; samples shown: {shown}; with a nonfinite value: \
             {incomplete}{}",
            samples.nrows(),
            pairs.len(),
            if histograms {
                format!(" and {n} histograms")
            } else {
                String::new()
            },
            if absent > 0 {
                format!(" ({absent} in no panel)")
            } else {
                String::new()
            }
        )
    };
    // The footer holds the count note at the legend size, wrapped to the figure width: one line
    // step per line and 6 pixels. The note appears only when a sample has a nonfinite value (see
    // `CountNote`). The shown counts are known only after the panels are drawn, so the line count
    // comes from the note with the largest counts, which is at least as wide. The height stays a
    // number until it passes the size check, so a huge title or legend size gives the size error.
    let incomplete = samples
        .rows()
        .into_iter()
        .filter(|row| row.iter().any(|v| !v.is_finite()))
        .count();
    let most = samples.nrows();
    let footer_lines = if incomplete > 0 {
        count_lines(&count_text(most, most, most), width as f64, text.legend).len()
    } else {
        0
    };
    let height = row_top(matrix_rows)
        + header.trunc()
        + (footer_lines as f64 * (text.legend + COUNT_LINE_GAP) + 6.0).round();
    if width > 32768 || height > 32768.0 {
        return Err(invalid("scatter matrix exceeds 32768 pixels per side"));
    }
    let height = height as usize;
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/><g font-family=\"{FONT_FAMILY}\" fill=\"{TEXT}\">",
        crate::figure_name(&figure.title, || "Scatter matrix of the samples".into())
    );
    if !figure.title.is_empty() {
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{}\" text-anchor=\"middle\" font-size=\"{}\">{}</text>",
            width as f64 / 2.0,
            text.title + 6.0,
            text.title,
            text.markup(&figure.title)
        )
        .unwrap();
    }
    write!(svg, "<g font-size=\"{}\">", text.axes).unwrap();
    // Legend markers copy the plotted matrix markers.
    crate::frame::draw_legend(
        &mut svg,
        &legend,
        &rows,
        width as f64,
        title_band,
        Some(crate::chart::matrix_marker(samples.nrows(), text)),
        text.legend,
    );
    svg.push_str("</g>");
    for (index, line) in note_lines.iter().enumerate() {
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{line}</text>",
            width as f64 / 2.0,
            header - 8.0 - (note_lines.len() - 1 - index) as f64 * note_step,
            text.legend
        )
        .unwrap();
    }
    let (mut plotted, mut skipped) = (0usize, 0usize);
    for (index, &(x, y)) in pairs.iter().enumerate() {
        let row = y - first_row;
        let points = ndarray::Array2::from_shape_fn((samples.nrows(), 2), |(r, c)| {
            samples[[r, if c == 0 { x } else { y }]]
        });
        // Outer panels name their variables: the bottom row the horizontal variable, the first
        // column the vertical variable. In the full matrix, the diagonal histogram of the first
        // row names the variable of that row at its left.
        let bottom = y == n - 1;
        let left = x == 0;
        // In the square layouts, a light tint marks a measure against a design variable.
        let tinted = histograms && measures > 0 && ((x < first_measure) != (y < first_measure));
        let panel = FigureOptions {
            title: String::new(),
            width: panel_width(x),
            height: render_height(row),
            ..figure.clone()
        };
        let panel_axes = AxesOptions {
            x_label: if bottom {
                names[x].clone()
            } else {
                String::new()
            },
            y_label: if left {
                names[y].clone()
            } else {
                String::new()
            },
            x_limits: Some(horizontal(x)),
            y_limits: Some(vertical(y)),
            ..axes.clone()
        };
        let rect = box_bounds.map(|(low, high)| [[low[x], low[y]], [high[x], high[y]]]);
        let plot = crate::chart::scatter_panel(
            points.view(),
            good,
            inside.as_deref(),
            rect,
            &panel,
            &panel_axes,
            [margin(x), f64::from(top_band)],
            // The bottom panel of a column labels its horizontal values, and the first column its
            // vertical values. The first row of the full matrix starts with a histogram, so no
            // panel labels its vertical values; the bottom row labels the same variable.
            [bottom, left],
            tinted,
        )?;
        plotted += plot.plotted;
        skipped += plot.skipped;
        // One note for the whole matrix replaces the note of every panel.
        let body = plot.svg.replace(
            &crate::frame::count_note("samples", plot.plotted, plot.skipped),
            "",
        );
        let end = body
            .find('>')
            .ok_or_else(|| invalid("panel has no SVG root"))?;
        nest(
            &mut svg,
            &body[end + 1..body.len() - 6],
            index,
            column_x(x),
            header + row_top(row),
            (cell_width(x), shown_height(row)),
            (cell_width(x), shown_height(row)),
        );
    }
    // The diagonal shows the distribution of each variable as a histogram, on the horizontal
    // range of its matrix column and the shared count range.
    if histograms {
        for (i, (name, values)) in names.iter().zip(&column_values).enumerate() {
            let panel = FigureOptions {
                title: String::new(),
                width: panel_width(i),
                height: render_height(i),
                ..figure.clone()
            };
            let panel_axes = AxesOptions {
                x_label: if i == n - 1 {
                    name.clone()
                } else {
                    String::new()
                },
                // In the full matrix, the first histogram names the variable of the first row at
                // its left. The first row of the lower triangle holds no other panel.
                y_label: if i == 0 && layout.pairs == MatrixPairs::Full {
                    name.clone()
                } else {
                    String::new()
                },
                x_limits: Some(horizontal(i)),
                y_limits: None,
                ..axes.clone()
            };
            let body = histogram_panel(
                values,
                peak,
                i == scale_histogram,
                &panel,
                &panel_axes,
                [margin(i), f64::from(top_band)],
            )?;
            let end = body
                .find('>')
                .ok_or_else(|| invalid("panel has no SVG root"))?;
            let cell = (histogram_width(i), shown_height(i));
            nest(
                &mut svg,
                &body[end + 1..body.len() - 6],
                pairs.len() + i,
                column_x(i),
                header + row_top(i),
                cell,
                cell,
            );
        }
    }
    // A sample in no panel has a nonfinite value, so the note covers every omission.
    let absent = shown.iter().filter(|&&v| !v).count();
    if incomplete > 0 {
        let note = count_text(samples.nrows() - absent, incomplete, absent);
        let lines = count_lines(&note, width as f64, text.legend);
        debug_assert!(lines.len() <= footer_lines);
        write_count_lines(&mut svg, &lines, width as f64, height as f64, text.legend);
    }
    svg.push_str("</g></svg>");
    Ok(SvgPlot {
        svg: crate::coordinate_band::bound_coordinates(svg),
        plotted,
        skipped,
        hidden_back_faces: 0,
    })
}

/// Draw the lower and upper bound of each variable of a sequence of boxes, one panel per variable,
/// against a shared horizontal coordinate such as the iteration.
///
/// Each panel shades the interval between the bounds and draws both bounds as lines, so shrinking,
/// shifting, and converging intervals read directly, also late in a long run where projected boxes
/// overlap. This view reports supplied bounds only.
///
/// Inputs: `lower` and `upper` have one row per box and one column per variable, with matching
/// shapes, at least one row and one column, and at most 24 columns. `names` has one name per
/// column (for example "x1 (mm)"). `coordinates` gives one finite, strictly increasing value per
/// row, such as the iteration or the number of model evaluations; `None` uses the one-based row
/// numbers. `coordinate_label` names the coordinate; `None` gives "box number".
/// `coordinate_limits` are finite, strictly increasing limits of the shared horizontal axis, which
/// clip; `None` gives the range of the coordinates with 2 % margins. `figure.title` titles the
/// figure, and `figure.width` and `figure.height` set its size. The data areas of the panels share
/// the height that the title, legend, axes, and count note leave. Each data area keeps at least
/// 60 pixels; with many variables, the figure is then taller than `figure.height`.
/// `figure.max_points` bounds the total number of bounds.
///
/// Output: one stacked panel per variable, sharing the horizontal range, aligned at one left
/// margin. Up to ten boxes, lower bounds are circles and upper bounds squares, and a pair of equal
/// bounds is a diamond. A bound pair with a nonfinite bound leaves a gap, marked by an open
/// triangle below the axis, and is counted as skipped. A legend above the panels names the
/// interval, the markers, and the unavailable pairs. When a pair is unavailable, a footer counts
/// the boxes, the variables, and the shown and omitted bound pairs.
///
/// # Errors
///
/// `InvalidInput` for the errors of [`FigureOptions::validate`]; shapes, name counts, or coordinate
/// counts that do not match the rules above; more bounds than `figure.max_points`; invalid name or
/// `coordinate_label` text; `coordinate_limits` that are not finite and strictly increasing; a
/// reversed finite bound pair; and coordinates that are not finite or not strictly increasing.
pub fn box_history_svg(
    lower: ArrayView2<'_, f64>,
    upper: ArrayView2<'_, f64>,
    names: &[String],
    coordinates: Option<&[f64]>,
    coordinate_label: Option<&str>,
    coordinate_limits: Option<(f64, f64)>,
    figure: &FigureOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    if let Some(label) = coordinate_label {
        crate::validate_label(label)?;
    }
    if coordinate_limits
        .is_some_and(|(low, high)| !(low.is_finite() && high.is_finite() && low < high))
    {
        return Err(invalid(
            "axis limits must be finite and strictly increasing",
        ));
    }
    let (rows, variables) = lower.dim();
    if upper.dim() != lower.dim()
        || rows == 0
        || variables == 0
        || variables > 24
        || names.len() != variables
        || rows
            .checked_mul(variables)
            .and_then(|n| n.checked_mul(2))
            .is_none_or(|n| n > figure.max_points)
        || coordinates.is_some_and(|c| c.len() != rows)
    {
        return Err(invalid(
            "box history needs matching bounded lower and upper matrices, one name per column, and one coordinate per row",
        ));
    }
    for name in names {
        label_check(name)?;
    }
    if lower
        .iter()
        .zip(upper.iter())
        .any(|(low, high)| low.is_finite() && high.is_finite() && low > high)
    {
        return Err(invalid("box history lower bound exceeds upper bound"));
    }
    let x: Vec<f64> = match coordinates {
        Some(values) => {
            if values.iter().any(|v| !v.is_finite()) {
                return Err(invalid("box history coordinates must be finite"));
            }
            crate::diagnostic::check_order(
                values.iter().copied(),
                crate::CoordinateOrder::StrictlyIncreasing,
            )?;
            values.to_vec()
        }
        None => (1..=rows).map(|row| row as f64).collect(),
    };
    let x_label = coordinate_label.unwrap_or("box number").to_string();
    let text = figure.text();
    // One left margin for every panel aligns the vertical axes. It holds the widest vertical tick
    // labels and the axis label of any panel.
    let gutter = (0..variables)
        .map(|j| {
            let axis = crate::Axis::from_values(
                lower
                    .column(j)
                    .iter()
                    .chain(upper.column(j).iter())
                    .copied(),
                None,
            )
            .padded(0.04);
            crate::frame::Ticks::new(axis, 4, false).max_width(text.axes)
        })
        .fold(0.0, f64::max)
        + 14.0
        + (text.label + 10.0)
        + 10.0;
    let title_band = if figure.title.is_empty() {
        0.0
    } else {
        text.title + 16.0
    };
    let width = figure.width;
    // Automatic limits get a 2 % margin; explicit limits stay as given (they clip).
    let x_axis = match coordinate_limits {
        Some(_) => crate::Axis::from_values(x.iter().copied(), coordinate_limits),
        None => crate::Axis::from_values(x.iter().copied(), None).padded(0.02),
    };
    // Each panel draws the bounds of one variable: (coordinate, lower, upper) per box, with a
    // nonfinite pair as a gap.
    let records: Vec<Vec<[f64; 3]>> = (0..variables)
        .map(|j| {
            (0..rows)
                .map(|row| {
                    let (low, high) = (lower[[row, j]], upper[[row, j]]);
                    if low.is_finite() && high.is_finite() {
                        [x[row], low, high]
                    } else {
                        [x[row], f64::NAN, f64::NAN]
                    }
                })
                .collect()
        })
        .collect();
    // With markers, a bound pair of zero width would show its square over its circle; a diamond
    // marks it instead, as `intervals_svg` marks a fixed value.
    let zeros: Vec<Vec<[f64; 2]>> = records
        .iter()
        .map(|column| {
            column
                .iter()
                .filter(|r| rows <= 10 && r[1].is_finite() && r[1] == r[2])
                .map(|r| [r[0], r[1]])
                .collect()
        })
        .collect();
    let shown: usize = records
        .iter()
        .map(|column| column.iter().filter(|r| r[1].is_finite()).count())
        .sum();
    let omitted = rows * variables - shown;
    let fixed: usize = zeros.iter().map(Vec::len).sum();
    // Draw panel `j` with a data area `data_height` pixels high. Return its SVG content and its
    // height: the data area plus the bands of its axes.
    let draw_panel = |j: usize, data_height: u32| -> Result<(String, u32)> {
        let last = j + 1 == variables;
        let line = |column: usize| Series2d {
            label: String::new(),
            points: records[j].iter().map(|r| [r[0], r[column]]).collect(),
            color: crate::style::BLUE,
            // Up to ten boxes get a marker at each box, so the lines do not suggest values
            // between boxes.
            style: if rows <= 10 {
                crate::SeriesStyle::LineAndMarkers(crate::CoordinateOrder::StrictlyIncreasing)
            } else {
                crate::SeriesStyle::Line(crate::CoordinateOrder::StrictlyIncreasing)
            },
            dashed: false,
        };
        let panel = FigureOptions {
            title: String::new(),
            width,
            // Room above the data-area cap, so the cap alone sets the data height.
            height: 400.max(data_height.saturating_add(300)),
            max_points: figure.max_points.max(3 * rows + zeros[j].len()),
            ..figure.clone()
        };
        let panel_axes = AxesOptions {
            x_label: if last { x_label.clone() } else { String::new() },
            y_label: names[j].clone(),
            x_limits: Some((x_axis.low, x_axis.high)),
            y_limits: None,
            ..AxesOptions::default()
        };
        let mut series = vec![line(1), line(2)];
        if !zeros[j].is_empty() {
            // The third series takes the diamond marker.
            series.push(Series2d {
                label: String::new(),
                points: zeros[j].clone(),
                color: crate::style::BLUE,
                style: crate::SeriesStyle::Scatter,
                dashed: false,
            });
        }
        let plot = crate::diagnostic::diagnostic_layout(
            &series,
            &[crate::Band2d {
                label: String::new(),
                values: records[j].clone(),
                color: crate::style::BLUE,
                order: crate::CoordinateOrder::StrictlyIncreasing,
            }],
            &[],
            &panel,
            &panel_axes,
            &crate::diagnostic::DiagnosticExtras {
                items: "records",
                // The figure writes one count note for all panels.
                count_note: crate::frame::CountNote::InFigure,
                // A fixed width also keeps the two bounds free of sparse series markers.
                line_width: Some(1.6),
                // A variable whose bound pair is unavailable gets one open triangle below the axis.
                gap_marks: true,
                // The subtitle of the figure names the mark, so a panel needs no legend row.
                gap_legend: false,
                left_margin: Some(gutter),
                max_data_height: Some(f64::from(data_height)),
                // Box numbers are integers; supplied coordinates can be any numbers.
                integer_x: coordinates.is_none(),
                // The panels share the horizontal axis: only the bottom panel labels its ticks.
                x_tick_labels: last,
                ..crate::diagnostic::DiagnosticExtras::default()
            },
        )?;
        let body = plot.svg;
        let end = body
            .find('>')
            .ok_or_else(|| invalid("panel has no SVG root"))?;
        let panel_height = dimension(&body[..end], "height")?;
        Ok((body[end + 1..body.len() - 6].to_string(), panel_height))
    };
    // One legend above the panels names the interval, the bound markers, and the mark of an
    // unavailable bound pair, with its count, as the other figures do.
    let blue = crate::style::BLUE;
    let mut legend = Vec::new();
    if rows <= 10 {
        // Upper before lower, as the panels show them from top to bottom.
        for (text, shape) in [
            ("upper bound", crate::frame::Shape::Square),
            ("lower bound", crate::frame::Shape::Circle),
        ] {
            legend.push(crate::frame::LegendEntry {
                text: text.into(),
                handle: crate::frame::Handle::Marker { color: blue, shape },
            });
        }
    }
    if fixed > 0 {
        legend.push(crate::frame::LegendEntry {
            text: format!("lower bound = upper bound ({fixed})"),
            handle: crate::frame::Handle::Marker {
                color: blue,
                shape: crate::frame::Shape::Diamond,
            },
        });
    }
    if omitted > 0 {
        legend.push(crate::frame::LegendEntry {
            text: format!("bound pair unavailable ({omitted})"),
            handle: crate::frame::Handle::Marker {
                color: crate::style::NEUTRAL_COLOR,
                shape: crate::frame::Shape::Gap,
            },
        });
    }
    // The bounds and their marks come first, the interval between them last.
    legend.push(crate::frame::LegendEntry {
        text: "interval between the bounds".into(),
        handle: crate::frame::Handle::Patch {
            fill: crate::diagnostic::rgb(blue),
            opacity: 0.2,
            stroke: Some(blue),
        },
    });
    let legend_rows = crate::frame::legend_rows(&legend, width as f64 - 40.0, text.legend);
    let header =
        title_band + crate::frame::legend_height(&legend, &legend_rows.rows, text.legend) + 8.0;
    // The footer holds the count note at the legend size, wrapped to the figure width: one line
    // step per line and 10 pixels. The note appears only when a bound pair is unavailable.
    let count = if omitted > 0 {
        count_lines(
            &format!(
                "{rows} boxes of {variables} variables; {}",
                crate::frame::count_note("bound pairs", shown, omitted)
            ),
            width as f64,
            text.legend,
        )
    } else {
        Vec::new()
    };
    let footer = (count.len() as f64 * (text.legend + COUNT_LINE_GAP) + 10.0).round();
    // The panels fill `figure.height`. The axes bands of a panel do not change with its data
    // height, so one trial drawing measures them. The data areas then share the remaining room;
    // the first panels take the few pixels left by the equal division. A data area keeps at
    // least 60 pixels; then the figure is taller than `figure.height`.
    let trial = 100;
    let mut bands = 0.0;
    for j in 0..variables {
        bands += f64::from(draw_panel(j, trial)?.1 - trial);
    }
    let room = f64::from(figure.height) - header.trunc() - footer - bands;
    let share = (room / variables as f64).floor();
    let (data_height, extra) = if share >= 60.0 {
        (share, (room - share * variables as f64) as usize)
    } else {
        (60.0, 0)
    };
    // The height stays a number until it passes the size check, so a huge title or legend size
    // gives the size error.
    let height = header.trunc() + footer + bands + data_height * variables as f64 + extra as f64;
    if height > 32768.0 {
        return Err(invalid("box history exceeds 32768 pixels in height"));
    }
    let panels = (0..variables)
        .map(|j| draw_panel(j, data_height as u32 + u32::from(j < extra)))
        .collect::<Result<Vec<_>>>()?;
    debug_assert_eq!(
        height,
        header.trunc() + footer + panels.iter().map(|p| f64::from(p.1)).sum::<f64>()
    );
    let height = height as usize;
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/><g font-family=\"{FONT_FAMILY}\" fill=\"{TEXT}\">",
        crate::figure_name(&figure.title, || {
            "Box bounds of each variable over the rows".into()
        })
    );
    if !figure.title.is_empty() {
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{}\" text-anchor=\"middle\" font-size=\"{}\">{}</text>",
            width as f64 / 2.0,
            text.title + 6.0,
            text.title,
            text.markup(&figure.title)
        )
        .unwrap();
    }
    write!(svg, "<g font-size=\"{}\">", text.axes).unwrap();
    crate::frame::draw_legend(
        &mut svg,
        &legend,
        &legend_rows,
        width as f64,
        title_band,
        None,
        text.legend,
    );
    svg.push_str("</g>");
    let mut top = header;
    for (j, (content, panel_height)) in panels.iter().enumerate() {
        nest(
            &mut svg,
            content,
            j,
            0.0,
            top,
            (width, *panel_height),
            (width, *panel_height),
        );
        top += *panel_height as f64;
    }
    write_count_lines(&mut svg, &count, width as f64, height as f64, text.legend);
    svg.push_str("</g></svg>");
    Ok(SvgPlot {
        svg: crate::coordinate_band::bound_coordinates(svg),
        plotted: shown,
        skipped: omitted,
        hidden_back_faces: 0,
    })
}

/// Return `figure` with `note` (escaped markup) in a footer band below it: centered at the legend
/// size `size` and wrapped to the figure width ([`count_lines`]). An empty note returns the
/// figure unchanged.
///
/// A static figure composed of panels that write no count note
/// ([`crate::frame::CountNote::InFigure`]) uses it for its one count note, which it writes only
/// when a panel omits an item. The figure is then taller by the note lines, so it leaves its
/// figure shape only when it reports an omission. Errors: an input error when `figure` is not a
/// generated SVG document or the result exceeds 32768 pixels in height.
pub(crate) fn with_footer_note(figure: SvgPlot, note: &str, size: f64) -> Result<SvgPlot> {
    if note.is_empty() {
        return Ok(figure);
    }
    let [width, _] = figure.size()?;
    let lines = count_lines(note, f64::from(width), size);
    let extra = crate::frame::count_band(lines.len(), size).ceil() + 4.;
    with_footer(figure, extra, |svg, w, h| {
        write_count_lines(svg, &lines, w, h, size)
    })
}

pub(crate) fn with_footer(
    figure: SvgPlot,
    extra: f64,
    draw: impl FnOnce(&mut String, f64, f64),
) -> Result<SvgPlot> {
    let text = &figure.svg;
    let end = text
        .find('>')
        .ok_or_else(|| invalid("panel has no SVG root"))?;
    if !text.starts_with("<svg ") || !text.ends_with("</svg>") {
        return Err(invalid("panel must be a generated SVG document"));
    }
    let root = &text[..end];
    let (width, own) = (dimension(root, "width")?, dimension(root, "height")?);
    let height = f64::from(own) + extra.ceil();
    if height > 32768.0 {
        return Err(invalid("figure exceeds 32768 pixels in height"));
    }
    let height = height as u32;
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/>",
        crate::root_title(text).unwrap_or_default()
    );
    nest(
        &mut svg,
        &text[end + 1..text.len() - 6],
        0,
        0.0,
        0.0,
        (width, own),
        (width, own),
    );
    write!(svg, "<g font-family=\"{FONT_FAMILY}\">").unwrap();
    draw(&mut svg, f64::from(width), f64::from(height));
    svg.push_str("</g></svg>");
    Ok(SvgPlot { svg, ..figure })
}

/// Gap between two lines of a count note, in pixels; a line step is the legend size and this gap.
pub(crate) const COUNT_LINE_GAP: f64 = 4.0;

/// Return the lines of the count note `note` (escaped markup) that fit a figure `width` pixels
/// wide at the legend size `size`. A line breaks only after a "; " or ", " separator (see
/// [`crate::surrogate_views::wrap_note`]).
pub(crate) fn count_lines(note: &str, width: f64, size: f64) -> Vec<String> {
    crate::surrogate_views::wrap_note(note, width - 16.0, size)
}

/// Write the lines of a count note centered at the bottom of a figure `width` by `height` pixels:
/// the last line 7 pixels above the bottom edge, each earlier line one line step higher.
pub(crate) fn write_count_lines(
    svg: &mut String,
    lines: &[String],
    width: f64,
    height: f64,
    size: f64,
) {
    for (index, line) in lines.iter().enumerate() {
        let baseline = height - 7.0 - (lines.len() - 1 - index) as f64 * (size + COUNT_LINE_GAP);
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{baseline:.1}\" text-anchor=\"middle\" font-size=\"{size}\" fill=\"{MUTED_TEXT}\">{line}</text>",
            width / 2.0
        )
        .unwrap();
    }
}

/// Draw the histogram of the finite `values` of one variable as a matrix diagonal panel and
/// return its SVG text without a count note.
///
/// The bins split the range from the smallest to the largest value into `ceil(sqrt(n))` equal
/// widths, at least 5 and at most 30, for `n` values. The histogram is a filled step outline,
/// so bins of zero count leave no bar. `axes.x_limits` must hold the range of the matrix
/// column; bar heights run from zero to `peak`, the largest bin of any matrix column (at least
/// 5), without a left axis, so all histograms of a matrix share one count range. With `scale`,
/// the panel marks that range at its right edge in a group of class `count-scale`: a line with
/// outward ticks at 0 and `peak`, labeled at the tick-label size. A nonempty `axes.y_label` is
/// drawn at the left, where the first row names its variable. `margins` holds the fixed left
/// margin and the band above the data area in pixels.
fn histogram_panel(
    values: &[f64],
    peak: usize,
    scale: bool,
    figure: &FigureOptions,
    axes: &AxesOptions,
    margins: [f64; 2],
) -> Result<String> {
    let (low, high, width, counts) = histogram_bins(values);
    let bins = counts.len();
    let largest = peak.max(1) as f64;
    let panel = AxesOptions {
        // At least 0 to 5, so that a few counts do not get fractional ticks.
        y_limits: Some((0.0, (largest * 1.05).max(5.0))),
        ..axes.clone()
    };
    let x = crate::Axis::from_values(std::iter::empty(), panel.x_limits);
    let y = crate::Axis::from_values(std::iter::empty(), panel.y_limits);
    // No left axis: the counts are not a value of the row variable. A count axis on the right
    // edge names them, and the first row keeps the row variable name at its left. As in the
    // scatter panels, only the bottom row labels the horizontal ticks.
    let decor = crate::Decor {
        left_margin: Some(margins[0]),
        top_band: Some(margins[1]),
        items: "values",
        x_tick_labels: !panel.x_label.is_empty(),
        tick_count: Some(crate::chart::MATRIX_TICKS),
        vertical_axis: false,
        ..crate::Decor::default()
    };
    let mut canvas = crate::Canvas::new(figure, &panel, x, y, &decor)?;
    let text = canvas.text;
    if !values.is_empty() {
        // A constant column is one bar of width 1 centered on its value.
        let drawn = if high > low { bins } else { 1 };
        let start = if high > low { low } else { low - 0.5 };
        let mut path = String::new();
        let (x0, y0) = canvas.point(start, 0.0);
        write!(path, "M{x0:.2},{y0:.2}").unwrap();
        for (index, &count) in counts.iter().take(drawn).enumerate() {
            let left = if high > low {
                low + index as f64 * width
            } else {
                low - 0.5
            };
            let right = if high > low { left + width } else { low + 0.5 };
            let (a, top) = canvas.point(left, count as f64);
            let (b, _) = canvas.point(right, count as f64);
            write!(path, "L{a:.2},{top:.2}L{b:.2},{top:.2}").unwrap();
        }
        let end = if high > low { high } else { low + 0.5 };
        let (x1, y1) = canvas.point(end, 0.0);
        write!(path, "L{x1:.2},{y1:.2}Z").unwrap();
        let blue = crate::style::hex(crate::style::BLUE);
        write!(
            canvas.svg,
            "<path d=\"{path}\" fill=\"{blue}\" fill-opacity=\"0.3\" stroke=\"{blue}\" stroke-width=\"1.2\" stroke-linejoin=\"miter\"/>"
        )
        .unwrap();
    }
    if scale {
        // The count range at the right edge, outside the bars and the clipped data group.
        let right = canvas.left + canvas.width;
        let mut marks = format!(
            "M{right:.2},{:.2}V{:.2}",
            canvas.top,
            canvas.top + canvas.height
        );
        let mut labels = String::new();
        for value in [0, peak] {
            let (_, py) = canvas.point(0.0, value as f64);
            write!(marks, "M{right:.2},{py:.2}h4").unwrap();
            write!(
                labels,
                "<text x=\"{:.2}\" y=\"{:.2}\">{value}</text>",
                right + COUNT_SCALE_OFFSET,
                py + 0.35 * text.axes,
            )
            .unwrap();
        }
        write!(
            canvas.svg,
            "</g><g class=\"count-scale\"><path d=\"{marks}\" stroke=\"{}\" stroke-width=\"{:.2}\" fill=\"none\"/>{labels}</g><g>",
            crate::style::AXIS,
            crate::style::SPINE_PIXELS
        )
        .unwrap();
    }
    if !axes.y_label.is_empty() {
        write!(
            canvas.svg,
            "</g><text transform=\"translate({:.2},{:.2}) rotate(-90)\" text-anchor=\"middle\" font-size=\"{}\">{}</text><g>",
            14.0 + text.label * 0.875,
            canvas.top + canvas.height / 2.0,
            text.label,
            text.markup(&axes.y_label)
        )
        .unwrap();
    }
    // The values are finite, so the panel writes no count note.
    Ok(canvas.finish(values.len(), 0).svg)
}

/// Return the bins of a matrix histogram of finite `values`: the lowest and highest value, the bin
/// width, and the count of each bin. The bin count is `ceil(sqrt(values))`, clamped to 5..=30; a
/// constant column has bin width 1.
fn histogram_bins(values: &[f64]) -> (f64, f64, f64, Vec<usize>) {
    let (low, high) = values
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| {
            (a.min(v), b.max(v))
        });
    let bins = ((values.len() as f64).sqrt().ceil() as usize).clamp(5, 30);
    let width = if high > low {
        (high - low) / bins as f64
    } else {
        1.0
    };
    let mut counts = vec![0usize; bins];
    for &v in values {
        let index = (((v - low) / width).floor() as usize).min(bins - 1);
        counts[index] += 1;
    }
    (low, high, width, counts)
}

/// Nest the content of one panel document at `(x, y)` with unique identifiers.
/// `size` is the drawn size and `view` the panel's own width and height.
pub(crate) fn nest(
    svg: &mut String,
    content: &str,
    index: usize,
    x: f64,
    y: f64,
    size: (u32, u32),
    view: (u32, u32),
) {
    let content = content
        .replace(" id=\"", &format!(" id=\"panel-{index}-"))
        .replace("url(#", &format!("url(#panel-{index}-"))
        .replace(" href=\"#", &format!(" href=\"#panel-{index}-"));
    write!(
        svg,
        "<svg x=\"{x}\" y=\"{y}\" width=\"{}\" height=\"{}\" viewBox=\"0 0 {} {}\">{content}</svg>",
        size.0, size.1, view.0, view.1
    )
    .unwrap();
}

/// Read one integer root attribute, such as `width` or `height`, from the opening tag `root` of an
/// SVG document. Generated plots use explicit pixel dimensions. The figure grid and the frame
/// writers of [`crate::animation`] use this one rule. A missing or invalid value is an input error.
pub(crate) fn dimension(root: &str, name: &str) -> Result<u32> {
    root.split_once(&format!(" {name}=\""))
        .and_then(|(_, tail)| tail.split_once('"'))
        .and_then(|(value, _)| value.parse().ok())
        .ok_or_else(|| invalid("SVG panel has invalid dimensions"))
}

/// Arrangement and names of the per-component figures [`component_boxes_svg`] and
/// [`component_regions_svg`].
///
/// A component is a group of design variables, such as the thickness and the modulus of one truss
/// element, or the coordinates of one movable node. A component figure shows each component in its
/// own variables: one panel per component (tiles, the default), or all components on one pair of
/// axes or in one scene (overlay).
///
/// A component solution space is a Cartesian product of component regions: each component may
/// take any value in its own region, whatever the other components take. So each component can be
/// shown in its own variables without a slice through the others.
#[derive(Clone, Debug, Default)]
pub struct ComponentPlotOptions {
    /// Draw every component on one pair of axes or in one scene (true), or one panel per component
    /// (false). An overlay needs components of one coordinate count, two or three: boxes or regions
    /// of one coordinate would all lie on one line. Default: `false`.
    pub overlay: bool,
    /// Panels per row of the tile grid, within `1..=n` for `n` components. `None` selects
    /// `ceil(sqrt(n))`. Tile panels only: `Some` with an overlay is an input error.
    /// Default: `None`.
    pub columns: Option<usize>,
    /// One panel title per component, or empty for "component 1", "component 2", ... Tile panels
    /// only: titles with an overlay are an input error; the overlay takes `FigureOptions::title`.
    /// Default: empty.
    pub titles: Vec<String>,
    /// Camera of three-coordinate panels and overlays. `None` uses `Camera3d::default()`. A tile
    /// panel names its axes after the variables of its component; an overlay names them after the
    /// first component when names are given, else keeps the camera axis labels. With
    /// `normalize_axes`, a tile grid writes the note "each axis normalized separately" once below
    /// the panels. A camera without a three-coordinate component is an input error. Default:
    /// `None`.
    pub camera: Option<Camera3d>,
}

/// Check the layout rules shared by [`component_boxes_svg`] and [`component_regions_svg`].
///
/// Inputs: the coordinate count of each component, the arrangement, and the figure options.
/// Output: the number of grid columns of the tiles (1 for an overlay), or the first input error:
/// no component; a component without one to three coordinates; for an overlay, mixed counts or
/// counts of one, `columns`, or `titles`; for tiles, more than 64 components (the limit of
/// [`svg_grid`]), a nonempty `figure.title`, a title count other than the component count, or
/// `columns` outside `1..=n`; an invalid title text; a camera without a three-coordinate
/// component.
fn component_columns(
    counts: &[usize],
    style: &ComponentPlotOptions,
    figure: &FigureOptions,
) -> Result<usize> {
    if counts.is_empty() {
        return Err(invalid("component figures need at least one component"));
    }
    if counts.iter().any(|count| !(1..=3).contains(count)) {
        return Err(invalid("each component must have one to three coordinates"));
    }
    let columns = if style.overlay {
        if counts.iter().any(|&count| count != counts[0]) || counts[0] == 1 {
            return Err(invalid(
                "overlay needs components of two or three coordinates of one count",
            ));
        }
        if style.columns.is_some() {
            return Err(invalid(
                "columns applies only to tile panels; set it to None for an overlay",
            ));
        }
        if !style.titles.is_empty() {
            return Err(invalid(
                "titles apply only to tile panels; leave them empty for an overlay",
            ));
        }
        1
    } else {
        let n = counts.len();
        if n > 64 {
            return Err(invalid("tile panels support at most 64 components"));
        }
        if !figure.title.is_empty() {
            return Err(invalid(
                "tile panels take their titles from ComponentPlotOptions::titles",
            ));
        }
        if !style.titles.is_empty() && style.titles.len() != n {
            return Err(invalid(
                "titles must be empty or hold one title per component",
            ));
        }
        // The smallest square grid that holds every panel.
        let columns = style
            .columns
            .unwrap_or_else(|| (1..=n).find(|c| c * c >= n).unwrap_or(n));
        if !(1..=n).contains(&columns) {
            return Err(invalid(
                "columns must lie within one and the component count",
            ));
        }
        columns
    };
    for title in &style.titles {
        label_check(title)?;
    }
    if style.camera.is_some() && !counts.contains(&3) {
        return Err(invalid("camera needs a component of three coordinates"));
    }
    Ok(columns)
}

/// Return the panel title of component `index`: its entry of `style.titles`, or
/// "component {index + 1}".
fn component_title(style: &ComponentPlotOptions, index: usize) -> String {
    style
        .titles
        .get(index)
        .cloned()
        .unwrap_or_else(|| format!("component {}", index + 1))
}

/// Draw one 3-D panel of a component grid without the axis-scaling note of a normalized camera.
/// Every 3-D panel of the grid has the same camera, so [`with_camera_note`] writes that note once.
fn grid_scene(
    scene: &crate::Scene3d,
    camera: &Camera3d,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    crate::scene::render_scene(
        scene,
        camera,
        figure,
        axes,
        crate::scene::SceneRenderExtras {
            camera_note: false,
            ..crate::scene::SceneRenderExtras::default()
        },
    )
}

/// Return the component `grid` with the note "each axis normalized separately" once below it,
/// when it has a 3-D panel (`scenes`) and the camera of `style` normalizes the axes.
fn with_camera_note(
    grid: SvgPlot,
    style: &ComponentPlotOptions,
    scenes: bool,
    figure: &FigureOptions,
) -> Result<SvgPlot> {
    let normalized = style
        .camera
        .as_ref()
        .is_some_and(|camera| camera.normalize_axes);
    let note = if scenes && normalized {
        "each axis normalized separately"
    } else {
        ""
    };
    with_footer_note(grid, note, figure.text().legend)
}

/// Return `style.camera`, or the default camera, with the three axis labels `names`.
fn named_camera(style: &ComponentPlotOptions, names: &[String]) -> Camera3d {
    let mut camera = style.camera.clone().unwrap_or_default();
    camera.axis_labels = std::array::from_fn(|j| names[j].clone());
    camera
}

/// Draw the box of each component in that component's own coordinates.
///
/// The box of a component solution space is the product of the component boxes (see
/// [`ComponentPlotOptions`]). For example, the columns of a truss bar-property design hold one
/// block per element, and the columns of a movable-node design one block per node.
///
/// Inputs: `lower` and `upper`, the finite ordered bounds of the full design (one length `d >= 1`);
/// `component_indices`, the zero-based design-variable indices of each component, one to three
/// distinct indices below `d` per component (`designopt_sso::ComponentLayout::indices()`; the
/// components need not cover every variable); `variable_names`, empty or one name per design
/// variable; `style`, the arrangement; `figure` and `axes`, the options of each panel (tiles) or
/// of the overlay figure.
///
/// Tiles (default): one panel per component, titled by `style.titles` or "component i", composed
/// with [`svg_grid`]. One coordinate: an interval row ([`crate::intervals_svg`]). Two coordinates:
/// one blue outline box ([`crate::style::BLUE`], 2 pixels, no fill), with one screen scale when
/// both labels end with the same unit or as `axes.equal_aspect` sets it. Three coordinates: a
/// scene of the twelve box edges ([`crate::box_scene`] with the [`crate::BoxSceneStyle`]
/// defaults). Axis labels: the names of the variables of the component, or `$x_{j+1}$` for the
/// zero-based variable j. Overlay: every component box on one pair of axes (two coordinates) or in
/// one scene (three); the axis labels are the names of the first component when names are given,
/// else `axes.x_label` and `axes.y_label` (the camera labels in 3D).
///
/// Counts: tiles sum the panel counts, as `svg_grid` does (one interval, one box, or twelve box
/// edges per panel); an overlay counts boxes. Every box is finite, so `skipped` is 0.
///
/// # Errors
///
/// `InvalidInput`, before the first panel, for invalid `figure` or `axes`; a scale that is not
/// linear; bounds that are empty, of unequal length, not finite, or reversed; the layout rules of
/// [`ComponentPlotOptions`] (one to three coordinates per component, one coordinate count of two
/// or three for an overlay, at most 64 tile components, no `figure.title` for tiles); an index
/// outside the box or repeated in one component; `variable_names` that is neither empty nor one
/// name per variable, or invalid text; an overlay of more boxes than `figure.max_points`. A panel
/// can still return its own error, for example when `figure.width` leaves it too small.
pub fn component_boxes_svg(
    lower: &[f64],
    upper: &[f64],
    component_indices: &[Vec<usize>],
    variable_names: &[String],
    style: &ComponentPlotOptions,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    crate::frame::require_linear_scales(axes)?;
    let dimension = lower.len();
    if dimension == 0
        || upper.len() != dimension
        || lower
            .iter()
            .zip(upper)
            .any(|(low, high)| !low.is_finite() || !high.is_finite() || low > high)
    {
        return Err(invalid(
            "component boxes need finite ordered lower and upper bounds of one length",
        ));
    }
    let counts: Vec<usize> = component_indices.iter().map(Vec::len).collect();
    let columns = component_columns(&counts, style, figure)?;
    if component_indices.iter().any(|indices| {
        indices.iter().any(|&j| j >= dimension)
            || indices
                .iter()
                .enumerate()
                .any(|(k, j)| indices[..k].contains(j))
    }) {
        return Err(invalid(
            "each component must hold distinct coordinate indices below the box dimension",
        ));
    }
    if !variable_names.is_empty() && variable_names.len() != dimension {
        return Err(invalid(
            "variable_names must be empty or name every box coordinate",
        ));
    }
    for name in variable_names {
        label_check(name)?;
    }
    let names = |indices: &[usize]| -> Vec<String> {
        indices
            .iter()
            .map(|&j| {
                variable_names
                    .get(j)
                    .cloned()
                    .unwrap_or_else(|| crate::default_name("x", j + 1))
            })
            .collect()
    };
    let corners = |indices: &[usize]| -> ([f64; 2], [f64; 2]) {
        (
            [lower[indices[0]], lower[indices[1]]],
            [upper[indices[0]], upper[indices[1]]],
        )
    };
    let box_edges = |indices: &[usize]| {
        crate::box_scene(
            lower,
            upper,
            Some([indices[0], indices[1], indices[2]]),
            &crate::BoxSceneStyle::default(),
        )
    };
    if style.overlay {
        let first = &component_indices[0];
        let count = component_indices.len();
        if counts[0] == 2 {
            if count > figure.max_points {
                return Err(invalid("component boxes exceed max_points"));
            }
            let labeled = if variable_names.is_empty() {
                axes.clone()
            } else {
                let names = names(first);
                AxesOptions {
                    x_label: names[0].clone(),
                    y_label: names[1].clone(),
                    ..axes.clone()
                }
            };
            let boxes: Vec<([f64; 2], [f64; 2])> = component_indices
                .iter()
                .map(|indices| corners(indices))
                .collect();
            return box_outlines_svg(&boxes, figure, &labeled);
        }
        let mut scene = crate::Scene3d::default();
        for indices in component_indices {
            scene.lines.extend(box_edges(indices)?.lines);
        }
        let camera = if variable_names.is_empty() {
            style.camera.clone().unwrap_or_default()
        } else {
            named_camera(style, &names(first))
        };
        let mut plot = crate::scene::render_scene(
            &scene,
            &camera,
            figure,
            axes,
            crate::scene::SceneRenderExtras {
                // The overlay omits nothing, so it writes no count note.
                count_note: Some(String::new()),
                ..crate::scene::SceneRenderExtras::default()
            },
        )?;
        plot.plotted = count;
        plot.skipped = 0;
        return Ok(plot);
    }
    let panels = component_indices
        .iter()
        .enumerate()
        .map(|(index, indices)| {
            let names = names(indices);
            let panel = FigureOptions {
                title: component_title(style, index),
                ..figure.clone()
            };
            let panel_axes = AxesOptions {
                x_label: names[0].clone(),
                y_label: names.get(1).cloned().unwrap_or_default(),
                ..axes.clone()
            };
            match indices.len() {
                1 => crate::intervals_svg(
                    &[lower[indices[0]]],
                    &[upper[indices[0]]],
                    &panel,
                    &panel_axes,
                ),
                2 => box_outlines_svg(&[corners(indices)], &panel, &panel_axes),
                _ => grid_scene(
                    &box_edges(indices)?,
                    &named_camera(style, &names),
                    &panel,
                    &panel_axes,
                ),
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let scenes = component_indices.iter().any(|indices| indices.len() == 3);
    with_camera_note(svg_grid(&panels, columns)?, style, scenes, figure)
}

/// Draw two-coordinate boxes as blue outlines (`BLUE`, 2 pixels, no fill) on one pair of axes.
///
/// Inputs: the finite ordered `(lower, upper)` corners of each box, and the figure and axes
/// options.
/// Output: the figure; `plotted` counts the boxes. The ranges cover every box plus 4 % on each
/// side, or follow explicit limits; one screen scale applies by the rule of the spatial views. A
/// box with a zero-width side is drawn as a line, and a box without width and height as a dot
/// (round line caps), so no supplied box disappears.
fn box_outlines_svg(
    boxes: &[([f64; 2], [f64; 2])],
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    let x = crate::Axis::from_values(
        boxes.iter().flat_map(|(low, high)| [low[0], high[0]]),
        axes.x_limits,
    );
    let y = crate::Axis::from_values(
        boxes.iter().flat_map(|(low, high)| [low[1], high[1]]),
        axes.y_limits,
    );
    let decor = crate::Decor {
        items: "boxes",
        equal_aspect: crate::frame::spatial_equal_aspect(axes),
        ..crate::Decor::default()
    };
    let mut canvas = crate::Canvas::new(figure, axes, x, y, &decor)?;
    let stroke = crate::style::hex(crate::style::BLUE);
    for (low, high) in boxes {
        let (left, bottom) = canvas.point(low[0], low[1]);
        let (right, top) = canvas.point(high[0], high[1]);
        write!(
            canvas.svg,
            "<path d=\"M{left:.3},{bottom:.3}H{right:.3}V{top:.3}H{left:.3}Z\" fill=\"none\" stroke=\"{stroke}\" stroke-width=\"2\" stroke-linejoin=\"round\" stroke-linecap=\"round\"/>"
        )
        .unwrap();
    }
    Ok(canvas.finish(boxes.len(), 0))
}

/// Draw the candidate region of each component in that component's own coordinates.
///
/// Component optimization returns one candidate region per component, in the coordinates of that
/// component (see [`ComponentPlotOptions`]). This function draws precomputed slices: run
/// [`crate::candidate_slice`] once per component with its classifier and grid options (all
/// displayed coordinates of that component). No model query happens here.
///
/// Inputs: `slices`, one slice per component with one to three displayed coordinates; for a slice
/// of a component region in its own coordinates, `fixed_variables` has one entry per component
/// coordinate. `variable_names`, empty or one list per slice, each empty or one name per entry of
/// the `fixed_variables` of that slice (the rule of [`crate::candidate_slice_svg`]); `style`, the
/// arrangement; `figure` and `axes`, the options of each panel (tiles) or of the overlay figure.
///
/// Tiles (default): one panel per component, titled by `style.titles` or "component i", composed
/// with [`svg_grid`]: [`crate::candidate_slice_svg`] for one or two displayed coordinates, and
/// [`crate::scene3d_svg`] of [`crate::candidate_slice_scene`] at opacity 0.25 for three. Axis
/// labels: the names of the displayed coordinates of the slice, or `$x_{j+1}$` for the zero-based slice
/// coordinate j. Overlay: the filled regions and the dashed envelope frames of every slice on one
/// pair of axes (two coordinates), with the rendering rules of `candidate_slice_svg`, or the
/// merged scenes of `candidate_slice_scene` (three); the axis labels are the names of the first
/// slice when names are given, else `axes.x_label` and `axes.y_label` (the camera labels in
/// 3D). The overlay note states the classified grid points of all slices.
///
/// Counts: tiles sum the panel counts, as `svg_grid` does; an overlay counts region triangles.
///
/// # Errors
///
/// `InvalidInput`, before the first panel, for invalid `figure` or `axes`; a scale that is not
/// linear; the layout errors of [`ComponentPlotOptions`]; `variable_names` that is neither empty
/// nor one list per slice, a list that is neither empty nor one name per design coordinate of its
/// slice, or invalid text; for an overlay, nonfinite region geometry or invalid face indices. A
/// tile panel returns the errors of its renderer.
pub fn component_regions_svg(
    slices: &[crate::CandidateSliceData],
    variable_names: &[Vec<String>],
    style: &ComponentPlotOptions,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    crate::frame::require_linear_scales(axes)?;
    let counts: Vec<usize> = slices.iter().map(|slice| slice.dimensions.len()).collect();
    let columns = component_columns(&counts, style, figure)?;
    if !variable_names.is_empty() && variable_names.len() != slices.len() {
        return Err(invalid(
            "variable_names must be empty or hold one name list per slice",
        ));
    }
    for (slice, names) in slices.iter().zip(variable_names) {
        if !names.is_empty() && names.len() != slice.fixed_variables.len() {
            return Err(invalid(
                "each name list must be empty or name every design coordinate of its slice",
            ));
        }
        for name in names {
            label_check(name)?;
        }
    }
    // Names of the displayed coordinates of slice `index`.
    let names = |index: usize| -> Vec<String> {
        slices[index]
            .dimensions
            .iter()
            .map(|&j| {
                variable_names
                    .get(index)
                    .and_then(|names| names.get(j))
                    .cloned()
                    .unwrap_or_else(|| crate::default_name("x", j + 1))
            })
            .collect()
    };
    if style.overlay {
        let first = names(0);
        if counts[0] == 2 {
            let labeled = if variable_names.is_empty() {
                axes.clone()
            } else {
                AxesOptions {
                    x_label: first[0].clone(),
                    y_label: first[1].clone(),
                    ..axes.clone()
                }
            };
            return region_overlay_svg(slices, figure, &labeled);
        }
        let mut scene = crate::Scene3d::default();
        for slice in slices {
            let part = crate::candidate_slice_scene(slice, 0.25)?;
            scene.triangles.extend(part.triangles);
            scene.lines.extend(part.lines);
            for entry in part.legend {
                if !scene.legend.iter().any(|known| known.label == entry.label) {
                    scene.legend.push(entry);
                }
            }
        }
        let camera = if variable_names.is_empty() {
            style.camera.clone().unwrap_or_default()
        } else {
            named_camera(style, &first)
        };
        let triangles = scene.triangles.len();
        let mut plot = crate::scene::render_scene(
            &scene,
            &camera,
            figure,
            axes,
            crate::scene::SceneRenderExtras {
                // The overlay omits nothing, so it writes no count note.
                count_note: Some(String::new()),
                ..crate::scene::SceneRenderExtras::default()
            },
        )?;
        plot.plotted = triangles;
        plot.skipped = 0;
        return Ok(plot);
    }
    let panels = slices
        .iter()
        .enumerate()
        .map(|(index, slice)| {
            let names = names(index);
            let panel = FigureOptions {
                title: component_title(style, index),
                ..figure.clone()
            };
            let panel_axes = AxesOptions {
                x_label: names[0].clone(),
                y_label: names.get(1).cloned().unwrap_or_default(),
                ..axes.clone()
            };
            let slice_names = variable_names.get(index).map_or(&[][..], Vec::as_slice);
            if slice.dimensions.len() < 3 {
                crate::candidate_slice_svg(slice, slice_names, &panel, &panel_axes)
            } else {
                let scene = crate::candidate_slice_scene(slice, 0.25)?;
                grid_scene(&scene, &named_camera(style, &names), &panel, &panel_axes)
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let scenes = slices.iter().any(|slice| slice.dimensions.len() >= 3);
    with_camera_note(svg_grid(&panels, columns)?, style, scenes, figure)
}

/// Draw the two-coordinate regions of several slices on one pair of axes.
///
/// Inputs: slices with two displayed coordinates each, and the figure and axes options. Output: the
/// figure, with the rendering rules of [`crate::candidate_slice_svg`]: each region filled in the
/// light green of accepted designs with a dark-green boundary, and each valid queried envelope as
/// a dashed grey frame. The automatic ranges cover every envelope and region; one screen scale
/// applies by the rule of the spatial views. `plotted` counts the region triangles; the note
/// states the classified grid points of all slices. Nonfinite region geometry is an input error.
fn region_overlay_svg(
    slices: &[crate::CandidateSliceData],
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    use crate::frame::{Handle, LegendEntry};
    use crate::style::{GOOD_COLOR, NEUTRAL_COLOR, hex};
    if slices
        .iter()
        .flat_map(|slice| slice.filled_triangles.iter().flatten().flatten())
        .any(|value| !value.is_finite())
    {
        return Err(invalid("candidate slice geometry must be finite"));
    }
    let envelopes: Vec<[[f64; 2]; 2]> = slices
        .iter()
        .filter(|slice| {
            slice.envelope.len() == 2
                && slice
                    .envelope
                    .iter()
                    .all(|[low, high]| low.is_finite() && high.is_finite() && low <= high)
        })
        .map(|slice| [slice.envelope[0], slice.envelope[1]])
        .collect();
    let values = |axis: usize| {
        envelopes
            .iter()
            .flat_map(move |envelope| envelope[axis])
            .chain(
                slices
                    .iter()
                    .flat_map(|slice| slice.filled_triangles.iter().flatten())
                    .map(move |point| point[axis]),
            )
    };
    let x = crate::Axis::from_values(values(0), axes.x_limits);
    let y = crate::Axis::from_values(values(1), axes.y_limits);
    let fill = hex(crate::candidate::region_fill());
    let mut legend = vec![LegendEntry {
        text: "classifier-accepted region (interpolated boundary)".into(),
        handle: Handle::Patch {
            fill: fill.clone(),
            opacity: 1.0,
            stroke: Some(GOOD_COLOR),
        },
    }];
    if !envelopes.is_empty() {
        legend.push(LegendEntry {
            text: "queried envelope".into(),
            handle: Handle::Line {
                color: NEUTRAL_COLOR,
                width: 1.2,
                dash: Some("6 4"),
                marker: None,
                open: false,
            },
        });
    }
    let classified: usize = slices.iter().map(|slice| slice.query_count).sum();
    let decor = crate::Decor {
        legend,
        note: format!("{classified} grid points classified"),
        equal_aspect: crate::frame::spatial_equal_aspect(axes),
        items: "triangles",
        ..crate::Decor::default()
    };
    let mut canvas = crate::Canvas::new(figure, axes, x, y, &decor)?;
    for [horizontal, vertical] in &envelopes {
        let (left, bottom) = canvas.point(horizontal[0], vertical[0]);
        let (right, top) = canvas.point(horizontal[1], vertical[1]);
        write!(
            canvas.svg,
            "<path d=\"M{left:.3},{bottom:.3}H{right:.3}V{top:.3}H{left:.3}Z\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.2\" stroke-dasharray=\"6 4\"/>",
            hex(NEUTRAL_COLOR)
        )
        .unwrap();
    }
    let mut triangles = 0;
    for slice in slices {
        // One path per region avoids the seams of separately anti-aliased triangles; the wide
        // dark-green stroke under the opaque fill leaves only the region boundary visible.
        let mut path = String::new();
        for triangle in &slice.filled_triangles {
            let [a, b, c] = triangle.map(|point| canvas.point(point[0], point[1]));
            write!(
                path,
                "M{:.3},{:.3}L{:.3},{:.3}L{:.3},{:.3}Z",
                a.0, a.1, b.0, b.1, c.0, c.1
            )
            .unwrap();
        }
        triangles += slice.filled_triangles.len();
        if path.is_empty() {
            continue;
        }
        write!(
            canvas.svg,
            "<path d=\"{path}\" fill=\"none\" stroke=\"{}\" stroke-width=\"3\" stroke-linejoin=\"round\"/><path d=\"{path}\" fill=\"{fill}\" fill-rule=\"nonzero\" stroke=\"{fill}\" stroke-width=\"0.3\"/>",
            hex(GOOD_COLOR)
        )
        .unwrap();
    }
    Ok(canvas.finish(triangles, 0))
}

#[cfg(test)]
#[path = "../tests/private/matrix_text_room.rs"]
mod matrix_text_room;
