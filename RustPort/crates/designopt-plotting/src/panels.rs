// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Small scientific figure grids and paired-data scatter matrices.

use crate::diagnostic::label_check;
use crate::{PlotOptions, Result, SvgPlot, invalid, scatter_svg};
use ndarray::ArrayView2;
use std::fmt::Write;

/// Compose generated SVG plots into a bounded figure grid without opening figures.
/// Accept at most 64 plots and 64 MiB of source SVG. Columns range from one to the panel count.
/// Child dimensions come from their numeric root width/height attributes, bounded by `PlotOptions`.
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
        if !(240..=8192).contains(&width) || !(200..=8192).contains(&height) {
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
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>Numerical figure grid</title>"
    );
    for (i, (p, &(end, w, h))) in plots.iter().zip(&dimensions).enumerate() {
        let content = p.svg[end + 1..p.svg.len() - 6]
            .replace(" id=\"", &format!(" id=\"panel-{i}-"))
            .replace("url(#", &format!("url(#panel-{i}-"))
            .replace(" href=\"#", &format!(" href=\"#panel-{i}-"));
        write!(svg,"<svg x=\"{}\" y=\"{}\" width=\"{panel_width}\" height=\"{panel_height}\" viewBox=\"0 0 {w} {h}\">{content}</svg>",i%columns*panel_width as usize,i/columns*panel_height as usize).unwrap();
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
    let mut panels = Vec::new();
    for (x, y) in pairs {
        let points = ndarray::Array2::from_shape_fn((samples.nrows(), 2), |(r, c)| {
            samples[[r, if c == 0 { x } else { y }]]
        });
        let mut panel = options.clone();
        panel.x_label = names[x].clone();
        panel.y_label = names[y].clone();
        panels.push(scatter_svg(points.view(), None, &panel)?);
    }
    let columns = (panels.len() as f64).sqrt().ceil() as usize;
    svg_grid(&panels, columns)
}

/// Read one integer root attribute. Generated plots use explicit pixel dimensions.
fn dimension(root: &str, name: &str) -> Result<u32> {
    root.split_once(&format!(" {name}=\""))
        .and_then(|(_, tail)| tail.split_once('"'))
        .and_then(|(value, _)| value.parse().ok())
        .ok_or_else(|| invalid("SVG panel has invalid dimensions"))
}
