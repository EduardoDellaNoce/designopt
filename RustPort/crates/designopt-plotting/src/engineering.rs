//! Population, surrogate, and truss plots from generic numerical data.

use crate::{Axis, Canvas, PlotOptions, Result, SvgPlot, color, invalid};
use ndarray::ArrayView2;
use std::fmt::Write;

/// Project population objective rows onto two distinct objective columns.
/// Optional zero-based ranks color the points. No dominance calculation or ranking is inferred.
/// Nonfinite projected pairs are omitted and counted. Other objective columns do not affect visibility.
pub fn population_svg(
    objectives: ArrayView2<'_, f64>,
    x_objective: usize,
    y_objective: usize,
    ranks: Option<&[usize]>,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    if x_objective >= objectives.ncols()
        || y_objective >= objectives.ncols()
        || x_objective == y_objective
        || objectives.nrows() > options.max_points
        || ranks.is_some_and(|r| r.len() != objectives.nrows())
    {
        return Err(invalid(
            "population requires distinct valid objective columns, matching ranks, and bounded rows",
        ));
    }
    let points: Vec<_> = objectives
        .rows()
        .into_iter()
        .enumerate()
        .filter_map(|(i, row)| {
            let (x, y) = (row[x_objective], row[y_objective]);
            (x.is_finite() && y.is_finite()).then_some((i, x, y))
        })
        .collect();
    let x = Axis::from_values(points.iter().map(|p| p.1), options.x_limits);
    let y = Axis::from_values(points.iter().map(|p| p.2), options.y_limits);
    let maximum_rank = ranks
        .and_then(|r| r.iter().max().copied())
        .unwrap_or(1)
        .max(1) as f64;
    let mut canvas = Canvas::new(options, x, y);
    for &(index, x, y) in &points {
        let (px, py) = canvas.point(x, y);
        let fill = color(ranks.map_or(0.0, |r| r[index] as f64 / maximum_rank));
        write!(
            canvas.svg,
            "<circle cx=\"{px:.3}\" cy=\"{py:.3}\" r=\"3\" fill=\"{fill}\"/>"
        )
        .unwrap();
    }
    Ok(canvas.finish(points.len(), objectives.nrows() - points.len()))
}

/// Compare matching observed and surrogate-predicted responses, with an identity reference line.
/// Optional standard deviations draw one-standard-deviation vertical intervals.
/// Negative finite deviations are invalid. Nonfinite required values are omitted and counted.
/// Deviations describe model output; this plot does not assert calibrated prediction probabilities.
pub fn surrogate_svg(
    observed: &[f64],
    predicted: &[f64],
    standard_deviation: Option<&[f64]>,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    if observed.len() != predicted.len()
        || observed.len() > options.max_points
        || standard_deviation.is_some_and(|s| s.len() != observed.len())
    {
        return Err(invalid("surrogate arrays require matching bounded lengths"));
    }
    if standard_deviation.is_some_and(|s| s.iter().any(|v| v.is_finite() && *v < 0.0)) {
        return Err(invalid("surrogate standard deviations must be nonnegative"));
    }
    let points: Vec<_> = observed
        .iter()
        .zip(predicted)
        .enumerate()
        .filter_map(|(i, (&x, &y))| {
            let sigma = standard_deviation.map_or(0.0, |s| s[i]);
            (x.is_finite()
                && y.is_finite()
                && sigma.is_finite()
                && (y - sigma).is_finite()
                && (y + sigma).is_finite())
            .then_some((x, y, sigma))
        })
        .collect();
    let x = Axis::from_values(points.iter().map(|p| p.0), options.x_limits);
    let y = Axis::from_values(
        points.iter().flat_map(|p| [p.1 - p.2, p.1 + p.2]),
        options.y_limits,
    );
    let mut canvas = Canvas::new(options, x, y);
    let low = x.low.max(y.low);
    let high = x.high.min(y.high);
    if low <= high {
        let (x1, y1) = canvas.point(low, low);
        let (x2, y2) = canvas.point(high, high);
        write!(canvas.svg,"<path d=\"M{x1:.3},{y1:.3}L{x2:.3},{y2:.3}\" stroke=\"#9ca3af\" stroke-dasharray=\"5 4\"/>").unwrap();
    }
    for &(x, y, sigma) in &points {
        let (px, py) = canvas.point(x, y);
        let (_, low) = canvas.point(x, y - sigma);
        let (_, high) = canvas.point(x, y + sigma);
        write!(canvas.svg,"<path d=\"M{px:.3},{low:.3}V{high:.3}\" stroke=\"#60a5fa\"/><circle cx=\"{px:.3}\" cy=\"{py:.3}\" r=\"3\" fill=\"#60a5fa\"/>").unwrap();
    }
    Ok(canvas.finish(points.len(), observed.len() - points.len()))
}

/// Project a truss onto two coordinate columns and draw indexed members.
/// Nodes must be finite. Each member contains two valid zero-based node indices.
/// Optional member scalars control color; nonfinite scalars omit their members and increase `skipped`.
/// Optional displacement rows match the nodes. A finite scale multiplies displacement before projection.
/// This display uses supplied geometry. It does not perform structural analysis.
pub fn truss_svg(
    nodes: ArrayView2<'_, f64>,
    members: &[[usize; 2]],
    axes: [usize; 2],
    member_values: Option<&[f64]>,
    displacement: Option<ArrayView2<'_, f64>>,
    deformation_scale: f64,
    options: &PlotOptions,
) -> Result<SvgPlot> {
    options.validate()?;
    if nodes.nrows() > options.max_points
        || members.len() > options.max_points
        || axes[0] >= nodes.ncols()
        || axes[1] >= nodes.ncols()
        || axes[0] == axes[1]
        || nodes.iter().any(|v| !v.is_finite())
        || !deformation_scale.is_finite()
        || member_values.is_some_and(|v| v.len() != members.len())
        || displacement.is_some_and(|d| d.dim() != nodes.dim() || d.iter().any(|v| !v.is_finite()))
    {
        return Err(invalid(
            "truss requires finite matching geometry, valid projection axes, bounded members, and matching scalar values",
        ));
    }
    if members
        .iter()
        .any(|pair| pair[0] >= nodes.nrows() || pair[1] >= nodes.nrows() || pair[0] == pair[1])
    {
        return Err(invalid(
            "truss member indices must identify two distinct existing nodes",
        ));
    }
    let mut projected = Vec::with_capacity(nodes.nrows());
    for row in 0..nodes.nrows() {
        let x = nodes[[row, axes[0]]]
            + displacement.map_or(0.0, |d| deformation_scale * d[[row, axes[0]]]);
        let y = nodes[[row, axes[1]]]
            + displacement.map_or(0.0, |d| deformation_scale * d[[row, axes[1]]]);
        if !x.is_finite() || !y.is_finite() {
            return Err(invalid("deformed truss coordinates overflowed"));
        }
        projected.push((x, y));
    }
    let x = Axis::from_values(projected.iter().map(|p| p.0), options.x_limits);
    let y = Axis::from_values(projected.iter().map(|p| p.1), options.y_limits);
    let z = Axis::from_values(
        member_values.into_iter().flat_map(|v| v.iter().copied()),
        None,
    );
    let mut canvas = Canvas::new(options, x, y);
    let mut plotted = 0;
    for (index, pair) in members.iter().enumerate() {
        let value = member_values.map_or(0.0, |v| v[index]);
        if !value.is_finite() {
            continue;
        }
        let (x1, y1) = canvas.point(projected[pair[0]].0, projected[pair[0]].1);
        let (x2, y2) = canvas.point(projected[pair[1]].0, projected[pair[1]].1);
        write!(canvas.svg,"<path d=\"M{x1:.3},{y1:.3}L{x2:.3},{y2:.3}\" stroke=\"{}\" stroke-width=\"2\"><title>member {index}: {value}</title></path>",color(z.fraction(value))).unwrap();
        plotted += 1;
    }
    for &(x, y) in &projected {
        let (px, py) = canvas.point(x, y);
        write!(
            canvas.svg,
            "<circle cx=\"{px:.3}\" cy=\"{py:.3}\" r=\"3\" fill=\"#e5e7eb\"/>"
        )
        .unwrap();
    }
    Ok(canvas.finish(plotted, members.len() - plotted))
}
