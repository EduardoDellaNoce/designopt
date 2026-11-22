// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Small scientific figure grids and paired-data scatter matrices.

use crate::diagnostic::label_check;
use crate::style::{BACKGROUND, FONT_FAMILY, MUTED_TEXT, TEXT};
use crate::{FigureText, PlotOptions, Result, Series2d, SvgPlot, escape, invalid};
use ndarray::ArrayView2;
use std::fmt::Write;

/// Compose generated SVG plots into a bounded figure grid without opening figures.
/// Accept at most 64 plots and 64 MiB of source SVG. Columns range from one to the panel count.
/// Child dimensions come from their numeric root width/height attributes: width 240 to 8192 pixels,
/// height 100 to 8192 pixels (fitted figures can be shorter than `PlotOptions::height`).
/// Each child retains its size, view box, axes, legend, and omission note. Clip identifiers remain
/// unique. A child is centered horizontally in its cell and aligned to the top, so titles of one
/// row line up.
/// Returned counts sum child counts; a sample shown in several panels counts once per panel.
pub fn svg_grid(plots: &[SvgPlot], columns: usize) -> Result<SvgPlot> {
    if plots.is_empty() || plots.len() > 64 || columns == 0 || columns > plots.len() {
        return Err(invalid(
            "SVG grid requires one to 64 panels and valid column count",
        ));
    }
    let mut bytes = 0usize;
    let mut dimensions = Vec::new();
    let mut plotted = 0usize;
    let mut skipped = 0usize;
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
        // Figures that fit their content can be shorter than the 200-pixel option minimum.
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
    }
    let panel_width = dimensions.iter().map(|d| d.1).max().unwrap_or(240);
    let panel_height = dimensions.iter().map(|d| d.2).max().unwrap_or(200);
    let width = panel_width as usize * columns;
    let height = panel_height as usize * plots.len().div_ceil(columns);
    if width > 32768 || height > 32768 {
        return Err(invalid("figure grid exceeds 32768 pixels per side"));
    }
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>Numerical figure grid</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/>"
    );
    // Each panel keeps its own size: it is centered horizontally in its cell and aligned to the
    // top, so the titles of one row line up even when the panels have different heights.
    for (i, (p, &(end, w, h))) in plots.iter().zip(&dimensions).enumerate() {
        nest(
            &mut svg,
            &p.svg[end + 1..p.svg.len() - 6],
            i,
            (i % columns * panel_width as usize) as f64 + f64::from(panel_width - w) / 2.0,
            (i / columns * panel_height as usize) as f64,
            (w, h),
            (w, h),
        );
    }
    svg.push_str("</svg>");
    Ok(SvgPlot {
        svg,
        plotted,
        skipped,
    })
}

/// Draw every distinct pair of sample columns, optionally retaining only the lower triangle.
/// `names` matches the sample column count. At least two columns are required.
/// Optional `good` labels the samples (one Boolean per row: good green circles, bad red
/// crosses, as in `scatter_svg`), and optional `box_bounds` (lower and upper bound per column)
/// draws the projection of a box, such as a solution box, as a blue outline above the samples in
/// every pair panel; automatic ranges include the box. Samples inside the box in all variables
/// get a dark ring, since a box projection also contains samples outside the box in another
/// variable; a note says so. A legend above the matrix names classes, box, and ring.
/// `max_points` bounds the total records repeated over panels, with at most 64 panels.
/// Panels are aligned as a matrix: the panel in the row of column `i` and the column of column
/// `j` plots `i` against `j`. All panels of one matrix column share their horizontal variable and
/// range; all panels of one matrix row share their vertical variable. Axis labels appear on the
/// outer panels only. The diagonal of the full matrix shows a histogram of each variable, with its
/// name, on the horizontal range of its matrix column; its vertical axis counts values.
/// Each panel is at least 280 by 240 pixels; `options.width` and `options.height` set the minimum
/// size of the whole matrix, and `options.title` its title. One note counts all panels.
/// The text bands of the panels follow the text sizes of `options`; in the full matrix, the band
/// above each data area holds the histogram captions. A matrix wider or taller than 32768 pixels,
/// also through large text sizes, is the input error "scatter matrix exceeds 32768 pixels per
/// side"; a margin that leaves a panel too narrow is the panel error "figure is too narrow ...".
/// Variables whose names end with the same unit in parentheses, such as "(mm)", share one range,
/// and the data areas are square, so pairs in one unit have one screen scale; set
/// `options.equal_aspect` to `Some(false)` to keep separate ranges.
/// This displays paired observations without estimating correlations or fabricating missing values.
pub fn scatter_matrix_svg(
    samples: ArrayView2<'_, f64>,
    names: &[String],
    good: Option<&[bool]>,
    box_bounds: Option<(&[f64], &[f64])>,
    lower_triangle_only: bool,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    if names.len() != samples.ncols() || names.len() < 2 || names.len() > 64 {
        return Err(invalid(
            "scatter matrix needs two to 64 named sample columns",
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
    let pairs: Vec<_> = (0..names.len())
        .flat_map(|y| {
            (0..names.len())
                .filter(move |&x| x != y && (!lower_triangle_only || x < y))
                .map(move |x| (x, y))
        })
        .collect();
    if pairs.len() > 64
        || samples
            .nrows()
            .checked_mul(pairs.len())
            .is_none_or(|n| n > options.max_points)
    {
        return Err(invalid(
            "scatter matrix exceeds panel or total record limits",
        ));
    }
    let n = names.len();
    // The lower triangle drops the empty first row and last column of the full matrix.
    let (cells, first_row) = if lower_triangle_only {
        (n - 1, 1)
    } else {
        (n, 0)
    };
    // One automatic range per variable, from all its finite values, so every panel of a matrix
    // column (or row) maps a value to the same position. Explicit limits in `options` win.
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
    // `options.equal_aspect == Some(false)` turns this off.
    let units: Vec<Option<String>> = names
        .iter()
        .map(|name| crate::frame::label_unit(name))
        .collect();
    let shared = options.equal_aspect != Some(false)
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
    let horizontal = |variable: usize| options.x_limits.unwrap_or(ranges[variable]);
    let vertical = |variable: usize| options.y_limits.unwrap_or(ranges[variable]);
    let text = options.text();
    // One left margin for every panel aligns the vertical axes of each matrix column. It holds
    // the widest vertical tick labels and the axis label.
    let gutter = (first_row..n)
        .map(|variable| {
            let (low, high) = vertical(variable);
            crate::frame::Ticks::new(crate::Axis { low, high }, 6, false).max_width(text.axes)
        })
        .fold(0.0, f64::max)
        + 14.0
        + (text.label + 10.0)
        + 10.0;
    // Bands of a panel frame that hold text, in whole pixels (26, 18, 20, and 26 at the default
    // sizes): the band above the data area, the count note line, the horizontal tick labels, and
    // the horizontal axis label. In the full matrix, the band above the data area holds the
    // histogram captions (see `histogram_band`); every panel takes it, so the data areas of a row
    // align. A matrix is at most 32768 pixels tall, so bands that cannot fit one panel are an
    // input error before they become whole pixels.
    let top_band = if lower_triangle_only {
        26.0
    } else {
        histogram_band(text)
    };
    let bands = [
        top_band,
        text.text + 6.0,
        text.axes + 6.0,
        text.label + 10.0,
    ]
    .map(f64::round);
    if 8.0 + bands.iter().sum::<f64>() > 32768.0 {
        return Err(invalid("scatter matrix exceeds 32768 pixels per side"));
    }
    let [top_band, note_band, tick_band, label_band] = bands.map(|band| band as u32);
    let bottom_band = 8 + note_band + tick_band + label_band;
    let panel_width = (options.width / cells as u32).max(280);
    // A panel has a top band of 26 pixels and a bottom band of 72 pixels at the default text
    // sizes (tick labels, axis label, and count note), and the data area spans the width without
    // the gutter and a 24-pixel right margin. With same-unit variables, the panel height makes
    // the data area square.
    // Data-area height: square data areas for a shared unit, else a share of the figure height.
    // A drawn panel is at least 200 pixels tall (the smallest figure), so an upper-row panel
    // keeps a data area of at least 148 pixels.
    let data_height = if shared {
        (panel_width as f64 - gutter - 24.0).ceil() as u32
    } else {
        (options.height / cells as u32)
            .max(240)
            .saturating_sub(top_band + bottom_band)
    }
    .max(148);
    // A panel has 26 pixels above its data area and, below it, an 8-pixel tick band and a note
    // line (18 pixels). Only the bottom row adds tick labels (20 pixels) and the band of the
    // horizontal axis label (26 pixels): every column shares one horizontal range. The matrix
    // crops the note line of every panel: one footer replaces the notes. The text bands follow
    // the text sizes; the pixel counts hold for the default sizes.
    let render_height = |row: usize| {
        data_height
            + top_band
            + if row + 1 == cells {
                bottom_band
            } else {
                8 + note_band
            }
    };
    let shown_height = |row: usize| render_height(row) - note_band;
    let row_top = |row: usize| (0..row).map(|r| shown_height(r) as f64).sum::<f64>();
    // A legend above the matrix names the sample classes and the box.
    let mut legend = Vec::new();
    if let Some(values) = good {
        // A sample counts when some scatter panel draws it: two finite coordinates.
        let finite = |r: usize| samples.row(r).iter().filter(|v| v.is_finite()).count() >= 2;
        let accepted = (0..samples.nrows())
            .filter(|&r| finite(r) && values[r])
            .count();
        let rejected = (0..samples.nrows())
            .filter(|&r| finite(r) && !values[r])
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
    let mut note = String::new();
    if box_bounds.is_some() {
        legend.push(crate::frame::LegendEntry {
            text: "box (projection on each pair)".into(),
            handle: crate::frame::Handle::Outline {
                color: crate::style::BLUE,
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
        note =
            "a box projection also contains samples that lie outside the box in another variable"
                .into();
    }
    let title_band = if options.title.is_empty() {
        0.0
    } else {
        text.title + 16.0
    };
    let width = panel_width as usize * cells;
    let rows = crate::frame::legend_rows(&legend, width as f64 - 40.0, text.legend);
    let header = title_band
        + crate::frame::legend_height(&legend, &rows, text.legend)
        + if rows.is_empty() { 0.0 } else { 8.0 }
        + if note.is_empty() {
            0.0
        } else {
            text.text + 6.0
        };
    // The footer holds the count note: 22 pixels for 12-pixel text. The height stays a number
    // until it passes the size check, so a huge title or legend size gives the size error.
    let height = row_top(cells) + header.trunc() + (text.text + 10.0).round();
    if width > 32768 || height > 32768.0 {
        return Err(invalid("scatter matrix exceeds 32768 pixels per side"));
    }
    let height = height as usize;
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/><g font-family=\"{FONT_FAMILY}\" fill=\"{TEXT}\">",
        escape(&options.title)
    );
    if !options.title.is_empty() {
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{}\" text-anchor=\"middle\" font-size=\"{}\">{}</text>",
            width as f64 / 2.0,
            text.title + 6.0,
            text.title,
            text.markup(&options.title)
        )
        .unwrap();
    }
    write!(svg, "<g font-size=\"{}\">", text.axes).unwrap();
    // Legend markers copy the plotted matrix markers (a fifth smaller than in a full scatter).
    let (radius, opacity) = crate::frame::scatter_marker(samples.nrows());
    crate::frame::draw_legend(
        &mut svg,
        &legend,
        &rows,
        width as f64,
        title_band,
        Some((radius * 0.8, opacity)),
        text.legend,
    );
    svg.push_str("</g>");
    if !note.is_empty() {
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{note}</text>",
            width as f64 / 2.0,
            header - 8.0,
            text.text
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
        // column the vertical variable. In the full matrix, the diagonal histograms of the
        // first row and the last column name their variable above the bars and count on their
        // vertical axis.
        let bottom = y == n - 1;
        let left = x == 0;
        let panel = PlotOptions {
            title: String::new(),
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
            width: panel_width,
            height: render_height(row),
            x_limits: Some(horizontal(x)),
            y_limits: Some(vertical(y)),
            ..options.clone()
        };
        let rect = box_bounds.map(|(low, high)| [[low[x], low[y]], [high[x], high[y]]]);
        let plot = crate::chart::scatter_panel(
            points.view(),
            good,
            inside.as_deref(),
            rect,
            &panel,
            [gutter, f64::from(top_band)],
            // The bottom panel of a column labels its horizontal values; the leftmost scatter
            // panel of a row (the second one in the first row of the full matrix, whose first
            // cell is a histogram) labels its vertical values.
            [bottom, left || (x == 1 && y == 0)],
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
            (x * panel_width as usize) as f64,
            header + row_top(row),
            (panel_width, shown_height(row)),
            (panel_width, shown_height(row)),
        );
    }
    // The diagonal of the full matrix shows the distribution of each variable as a histogram,
    // on the horizontal range of its matrix column, with the variable name in the panel.
    if !lower_triangle_only {
        for (i, name) in names.iter().enumerate() {
            let values: Vec<f64> = samples
                .column(i)
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect();
            let panel = PlotOptions {
                title: String::new(),
                x_label: if i == n - 1 {
                    name.clone()
                } else {
                    String::new()
                },
                // The first histogram names the variable of the first row at its left.
                y_label: if i == 0 { name.clone() } else { String::new() },
                width: panel_width,
                height: render_height(i),
                x_limits: Some(horizontal(i)),
                y_limits: None,
                ..options.clone()
            };
            let body = histogram_panel(&values, name, &panel, [gutter, f64::from(top_band)])?;
            let end = body
                .find('>')
                .ok_or_else(|| invalid("panel has no SVG root"))?;
            nest(
                &mut svg,
                &body[end + 1..body.len() - 6],
                pairs.len() + i,
                (i * panel_width as usize) as f64,
                header + row_top(i),
                (panel_width, shown_height(i)),
                (panel_width, shown_height(i)),
            );
        }
    }
    write!(
        svg,
        "<text x=\"8\" y=\"{}\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{} samples in {} scatter panels{}; {}</text></g></svg>",
        height - 7,
        text.text,
        samples.nrows(),
        pairs.len(),
        if lower_triangle_only {
            String::new()
        } else {
            format!(" and {n} histograms")
        },
        crate::frame::count_note("marks", plotted, skipped)
    )
    .unwrap();
    Ok(SvgPlot {
        svg,
        plotted,
        skipped,
    })
}

/// Draw the lower and upper bound of each variable of a sequence of boxes, one panel per variable,
/// against a shared horizontal coordinate such as the iteration.
///
/// Inputs: `lower` and `upper` have one row per box and one column per variable, with matching
/// shapes, at least one row and one column, and at most 24 columns. `names` has one name per
/// column (for example "x1 (mm)"). `coordinates` gives one finite, strictly increasing value per
/// row, such as the iteration or the number of model evaluations; `None` uses the one-based row
/// numbers. `options.x_label` names the coordinate ("box number" when it is the default "x"),
/// `options.title` the figure, and `options.width` the figure width. `options.height` is not
/// used: each data area is at most 100 pixels tall, and the figure is as tall as its panels.
/// `options.max_points` bounds the total number of bounds.
///
/// Output: one stacked panel per variable, sharing the horizontal range, aligned at one left
/// margin. Each panel shades the interval between the bounds and draws both bounds as lines, so
/// shrinking, shifting, and converging intervals read directly, also late in a long run where
/// projected boxes overlap. Up to ten boxes, lower bounds are circles and upper bounds squares,
/// and a pair of equal bounds is a diamond. A
/// bound pair with a nonfinite bound leaves a gap, marked by an open triangle below the axis, and
/// is counted; a reversed finite pair is an input error. A legend above the panels names the
/// interval, the markers, and the unavailable pairs. This view reports supplied bounds only.
pub fn box_history_svg(
    lower: ArrayView2<'_, f64>,
    upper: ArrayView2<'_, f64>,
    names: &[String],
    coordinates: Option<&[f64]>,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    let (rows, variables) = lower.dim();
    if upper.dim() != lower.dim()
        || rows == 0
        || variables == 0
        || variables > 24
        || names.len() != variables
        || rows
            .checked_mul(variables)
            .and_then(|n| n.checked_mul(2))
            .is_none_or(|n| n > options.max_points)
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
    let x_label = if options.x_label == "x" {
        "box number".to_string()
    } else {
        options.x_label.clone()
    };
    let text = options.text();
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
    let title_band = if options.title.is_empty() {
        0.0
    } else {
        text.title + 16.0
    };
    let width = options.width;
    // Automatic limits get a 2 % margin; explicit limits stay as given (they clip).
    let x_axis = match options.x_limits {
        Some(_) => crate::Axis::from_values(x.iter().copied(), options.x_limits),
        None => crate::Axis::from_values(x.iter().copied(), None).padded(0.02),
    };
    // Draw the panels first: each is as tall as its capped data area and its axes need.
    let (mut shown, mut omitted, mut fixed) = (0usize, 0usize, 0usize);
    let mut panels = Vec::with_capacity(variables);
    for j in 0..variables {
        let last = j + 1 == variables;
        let records: Vec<[f64; 3]> = (0..rows)
            .map(|row| {
                let (low, high) = (lower[[row, j]], upper[[row, j]]);
                if low.is_finite() && high.is_finite() {
                    [x[row], low, high]
                } else {
                    [x[row], f64::NAN, f64::NAN]
                }
            })
            .collect();
        let finite = records.iter().filter(|r| r[1].is_finite()).count();
        shown += finite;
        omitted += rows - finite;
        // With markers, a bound pair of zero width would show its square over its circle; a
        // diamond marks it instead, as `intervals_svg` marks a fixed value.
        let zero: Vec<[f64; 2]> = records
            .iter()
            .filter(|r| rows <= 10 && r[1].is_finite() && r[1] == r[2])
            .map(|r| [r[0], r[1]])
            .collect();
        fixed += zero.len();
        let line = |column: usize| Series2d {
            label: String::new(),
            points: records.iter().map(|r| [r[0], r[column]]).collect(),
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
        let panel = PlotOptions {
            title: String::new(),
            x_label: if last { x_label.clone() } else { String::new() },
            y_label: names[j].clone(),
            width,
            height: 400,
            x_limits: Some((x_axis.low, x_axis.high)),
            y_limits: None,
            max_points: options.max_points.max(3 * rows + zero.len()),
            ..options.clone()
        };
        let mut series = vec![line(1), line(2)];
        if !zero.is_empty() {
            // The third series takes the diamond marker.
            series.push(Series2d {
                label: String::new(),
                points: zero,
                color: crate::style::BLUE,
                style: crate::SeriesStyle::Scatter,
                dashed: false,
            });
        }
        let plot = crate::diagnostic::diagnostic_layout(
            &series,
            &[crate::Band2d {
                label: String::new(),
                values: records.clone(),
                color: crate::style::BLUE,
                order: crate::CoordinateOrder::StrictlyIncreasing,
            }],
            &[],
            &panel,
            &crate::diagnostic::DiagnosticExtras {
                items: "records",
                // A fixed width also keeps the two bounds free of sparse series markers.
                line_width: Some(1.6),
                // A variable whose bound pair is unavailable gets one open triangle below the axis.
                gap_marks: true,
                // The subtitle of the figure names the mark, so a panel needs no legend row.
                gap_legend: false,
                left_margin: Some(gutter),
                max_data_height: Some(100.0),
                // Box numbers are integers; supplied coordinates can be any numbers.
                integer_x: coordinates.is_none(),
                // The panels share the horizontal axis: only the bottom panel labels its ticks.
                x_tick_labels: last,
                ..crate::diagnostic::DiagnosticExtras::default()
            },
        )?;
        let body = plot.svg.replace(
            &crate::frame::count_note("records", plot.plotted, plot.skipped),
            "",
        );
        let end = body
            .find('>')
            .ok_or_else(|| invalid("panel has no SVG root"))?;
        // The panel keeps the note line of a figure (18 pixels for 12-pixel text); the stacked
        // panels drop it.
        let panel_height =
            dimension(&body[..end], "height")?.saturating_sub((text.text + 6.0).round() as u32);
        panels.push((body[end + 1..body.len() - 6].to_string(), panel_height));
    }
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
    let header = title_band + crate::frame::legend_height(&legend, &legend_rows, text.legend) + 8.0;
    let stacked: usize = panels.iter().map(|p| p.1 as usize).sum();
    // The footer holds the count note: 26 pixels for 12-pixel text. The height stays a number
    // until it passes the size check, so a huge title or legend size gives the size error.
    let height = stacked as f64 + header.trunc() + (text.text + 14.0).round();
    if height > 32768.0 {
        return Err(invalid("box history exceeds 32768 pixels in height"));
    }
    let height = height as usize;
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/><g font-family=\"{FONT_FAMILY}\" fill=\"{TEXT}\">",
        escape(&options.title)
    );
    if !options.title.is_empty() {
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{}\" text-anchor=\"middle\" font-size=\"{}\">{}</text>",
            width as f64 / 2.0,
            text.title + 6.0,
            text.title,
            text.markup(&options.title)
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
        // The view box keeps the panel scale and cuts off the unused note line at its bottom.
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
    write!(
        svg,
        "<text x=\"8\" y=\"{}\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{} boxes of {variables} variables; {}</text></g></svg>",
        height - 7,
        text.text,
        rows,
        crate::frame::count_note("bound pairs", shown, omitted)
    )
    .unwrap();
    Ok(SvgPlot {
        svg,
        plotted: shown,
        skipped: omitted,
    })
}

/// Draw the histogram of the finite `values` of one variable as a matrix diagonal panel and
/// return its SVG text without a count note.
///
/// The bins split the range from the smallest to the largest value into `ceil(sqrt(n))` equal
/// widths, at least 5 and at most 30, for `n` values. The histogram is a filled step outline,
/// so bins of zero count leave no bar. `options.x_limits` must hold the range of the matrix
/// column; bar heights run from zero to the largest count (at least 5), without a left axis.
/// The title above the data area reads "histogram of x1 (mm)", and a count axis on the right
/// edge, outside the bars, names its counts. A nonempty `options.y_label` is drawn at the left,
/// where the first row names its variable. `margins` holds the fixed left margin and the band
/// above the data area in pixels; [`histogram_band`] gives a band that holds the caption.
///
/// Text sizes follow the categories of `options`: the caption is a panel caption (13/16 of the
/// axis-label size), the count numbers are tick labels (12/14 of the tick-label size), and the
/// name "count" is the axis label of the count axis (12/16 of the axis-label size), so 13, 12,
/// and 12 pixels at the default sizes. The baselines above the data area keep their ratio to the
/// text size (7 pixels below the 13-pixel caption and 6 pixels below the 12-pixel name).
fn histogram_panel(
    values: &[f64],
    name: &str,
    options: &PlotOptions,
    margins: [f64; 2],
) -> Result<String> {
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
    let largest = counts.iter().copied().max().unwrap_or(0).max(1) as f64;
    let panel = PlotOptions {
        // At least 0 to 5, so that a few counts do not get fractional ticks.
        y_limits: Some((0.0, (largest * 1.05).max(5.0))),
        ..options.clone()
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
        vertical_axis: false,
        ..crate::Decor::default()
    };
    let mut canvas = crate::Canvas::new(&panel, x, y, &decor)?;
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
    // The name sits centered in the band above the data area, outside the clipped data group.
    // It is a panel caption: 13 pixels beside 16-pixel axis labels.
    let caption = histogram_caption(text);
    write!(
        canvas.svg,
        "</g><text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"{}\">histogram of {}</text><g>",
        canvas.left + canvas.width / 2.0,
        canvas.top - caption * 7.0 / 13.0,
        caption,
        escape(name)
    )
    .unwrap();
    // A count axis on the right edge, outside the bars: a line, two or three nice counts with
    // outward ticks, and the name "count" above it, in a muted color (12-pixel texts at the
    // default sizes). It does not compete with the row variable, which the left side names.
    let (number_size, name_size) = (text.axes * 12.0 / 14.0, text.label * 12.0 / 16.0);
    let counts = crate::frame::Ticks::new(y, 3, true);
    let right = canvas.left + canvas.width;
    let mut marks = format!(
        "M{right:.2},{:.2}V{:.2}",
        canvas.top,
        canvas.top + canvas.height
    );
    let mut labels = String::new();
    for (value, label) in counts.values.iter().zip(&counts.labels) {
        if *value < 0.0 || *value > largest * 1.05 {
            continue;
        }
        let (_, py) = canvas.point(0.0, *value);
        write!(marks, "M{right:.2},{py:.2}h4").unwrap();
        write!(
            labels,
            "<text x=\"{:.2}\" y=\"{:.2}\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{label}</text>",
            right + 6.0,
            py + 3.8 * (number_size / 12.0),
            number_size
        )
        .unwrap();
    }
    write!(
        canvas.svg,
        "</g><path d=\"{marks}\" stroke=\"{MUTED_TEXT}\" stroke-width=\"0.8\" fill=\"none\"/>{labels}<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"end\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">count</text><g>",
        right + 14.0,
        canvas.top - name_size / 2.0,
        name_size
    )
    .unwrap();
    if !options.y_label.is_empty() {
        write!(
            canvas.svg,
            "</g><text transform=\"translate({:.2},{:.2}) rotate(-90)\" text-anchor=\"middle\" font-size=\"{}\">{}</text><g>",
            14.0 + text.label * 0.875,
            canvas.top + canvas.height / 2.0,
            text.label,
            text.markup(&options.y_label)
        )
        .unwrap();
    }
    let plot = canvas.finish(values.len(), 0);
    Ok(plot
        .svg
        .replace(&crate::frame::count_note("values", values.len(), 0), ""))
}

/// Return the size of the histogram caption of a matrix diagonal panel in pixels. It is a panel
/// caption: 13/16 of the axis-label size of `text` (13 pixels at the default 16).
fn histogram_caption(text: FigureText) -> f64 {
    text.label * 13.0 / 16.0
}

/// Return the band above the data areas of a full scatter matrix in whole pixels: twice the
/// histogram caption size of `text`, and at least the 26 pixels of a panel without a title (26
/// pixels at the default sizes). The caption baseline lies 7/13 of the caption size above the data
/// area, so the band holds the caption with its descenders. The name "count" (12/16 of the
/// axis-label size) is smaller than the caption and fits as well.
fn histogram_band(text: FigureText) -> f64 {
    (2.0 * histogram_caption(text)).ceil().max(26.0)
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
