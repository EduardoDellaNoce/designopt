// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Small scientific figure grids and paired-data scatter matrices.

use crate::diagnostic::label_check;
use crate::style::{BACKGROUND, FONT_FAMILY, MUTED_TEXT, TEXT};
use crate::{PlotOptions, Result, SvgPlot, escape, invalid};
use ndarray::ArrayView2;
use std::fmt::Write;

/// Compose generated SVG plots into a bounded figure grid without opening figures.
/// Accept at most 64 plots and 64 MiB of source SVG. Columns range from one to the panel count.
/// Child dimensions come from their numeric root width/height attributes: width 240 to 8192 pixels,
/// height 100 to 8192 pixels (fitted figures can be shorter than `PlotOptions::height`).
/// Each child retains its view box, axes, legend, and omission note. Clip identifiers remain unique.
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
    for (i, (p, &(end, w, h))) in plots.iter().zip(&dimensions).enumerate() {
        nest(
            &mut svg,
            &p.svg[end + 1..p.svg.len() - 6],
            i,
            (i % columns * panel_width as usize) as f64,
            (i / columns * panel_height as usize) as f64,
            (panel_width, panel_height),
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
/// `max_points` bounds the total records repeated over panels, with at most 64 panels.
/// Panels are aligned as a matrix: the panel in the row of column `i` and the column of column
/// `j` plots `i` against `j`. All panels of one matrix column share their horizontal variable and
/// range; all panels of one matrix row share their vertical variable. Axis labels appear on the
/// outer panels only. The full matrix shows the variable names on its diagonal.
/// Each panel is at least 280 by 240 pixels; `options.width` and `options.height` set the minimum
/// size of the whole matrix, and `options.title` its title. One note counts all panels.
/// This displays paired observations without estimating correlations or fabricating missing values.
pub fn scatter_matrix_svg(
    samples: ArrayView2<'_, f64>,
    names: &[String],
    lower_triangle_only: bool,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    if names.len() != samples.ncols() || names.len() < 2 || names.len() > 64 {
        return Err(invalid(
            "scatter matrix needs two to 64 named sample columns",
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
    let panel_width = (options.width / cells as u32).max(280);
    let panel_height = (options.height / cells as u32).max(240);
    let header = if options.title.is_empty() { 0.0 } else { 34.0 };
    let width = panel_width as usize * cells;
    let height = panel_height as usize * cells + header as usize + 22;
    if width > 32768 || height > 32768 {
        return Err(invalid("scatter matrix exceeds 32768 pixels per side"));
    }
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/><g font-family=\"{FONT_FAMILY}\" fill=\"{TEXT}\">",
        escape(&options.title)
    );
    if !options.title.is_empty() {
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"24\" text-anchor=\"middle\" font-size=\"18\">{}</text>",
            width as f64 / 2.0,
            escape(&options.title)
        )
        .unwrap();
    }
    // One automatic range per variable, from all its finite values, so every panel of a matrix
    // column (or row) maps a value to the same position. Explicit limits in `options` win.
    let ranges: Vec<(f64, f64)> = (0..n)
        .map(|column| {
            let axis =
                crate::Axis::from_values(samples.column(column).iter().copied(), None).padded(0.04);
            (axis.low, axis.high)
        })
        .collect();
    let horizontal = |variable: usize| options.x_limits.unwrap_or(ranges[variable]);
    let vertical = |variable: usize| options.y_limits.unwrap_or(ranges[variable]);
    // One left margin for every panel aligns the vertical axes of each matrix column. It holds
    // the widest vertical tick labels and the axis label.
    let gutter = (first_row..n)
        .map(|variable| {
            let (low, high) = vertical(variable);
            crate::frame::Ticks::new(crate::Axis { low, high }, 6, false).max_width()
        })
        .fold(0.0, f64::max)
        + 14.0
        + 26.0
        + 10.0;
    let (mut plotted, mut skipped) = (0usize, 0usize);
    for (index, &(x, y)) in pairs.iter().enumerate() {
        let row = y - first_row;
        let points = ndarray::Array2::from_shape_fn((samples.nrows(), 2), |(r, c)| {
            samples[[r, if c == 0 { x } else { y }]]
        });
        // Outer panels name their variables. In the full matrix, the bottom-right and top-left
        // cells are the diagonal, so their neighbors carry the labels.
        let bottom = y == n - 1 || (!lower_triangle_only && y == n - 2 && x == n - 1);
        let left = x == 0 || (!lower_triangle_only && y == 0 && x == 1);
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
            height: panel_height,
            x_limits: Some(horizontal(x)),
            y_limits: Some(vertical(y)),
            ..options.clone()
        };
        let plot = crate::chart::scatter_panel(points.view(), &panel, gutter)?;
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
            header + (row * panel_height as usize) as f64,
            (panel_width, panel_height),
            (panel_width, panel_height),
        );
    }
    if !lower_triangle_only {
        for (i, name) in names.iter().enumerate() {
            write!(
                svg,
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"17\">{}</text>",
                (i as f64 + 0.5) * panel_width as f64,
                header + (i as f64 + 0.5) * panel_height as f64,
                escape(name)
            )
            .unwrap();
        }
    }
    write!(
        svg,
        "<text x=\"8\" y=\"{}\" font-size=\"12\" fill=\"{MUTED_TEXT}\">{} samples in {} panels; {}</text></g></svg>",
        height - 7,
        samples.nrows(),
        pairs.len(),
        crate::frame::count_note("marks", plotted, skipped)
    )
    .unwrap();
    Ok(SvgPlot {
        svg,
        plotted,
        skipped,
    })
}

/// Nest the content of one panel document at `(x, y)` with unique identifiers.
/// `size` is the drawn size and `view` the panel's own width and height.
fn nest(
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

/// Read one integer root attribute. Generated plots use explicit pixel dimensions.
fn dimension(root: &str, name: &str) -> Result<u32> {
    root.split_once(&format!(" {name}=\""))
        .and_then(|(_, tail)| tail.split_once('"'))
        .and_then(|(value, _)| value.parse().ok())
        .ok_or_else(|| invalid("SVG panel has invalid dimensions"))
}
