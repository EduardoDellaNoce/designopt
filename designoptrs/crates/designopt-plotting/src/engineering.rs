//! Population, surrogate, and truss plots from generic numerical data.

use crate::frame::{
    ColorMap, Colorbar, Handle, LegendEntry, Shape, marker_svg, number, scalar_key, scatter_marker,
};
use crate::style::{BLUE, NEUTRAL_COLOR, PHASE_COLOR, hex};
use crate::{Axis, Canvas, Decor, PlotOptions, Result, SvgPlot, invalid};
use ndarray::ArrayView2;
use std::fmt::Write;

/// Project population objective rows onto two distinct objective columns.
/// Optional zero-based ranks color the points. No dominance calculation or ranking is inferred.
/// Rank 0 (the first front) is the darkest color and is drawn last, so it stays on top. Up to
/// eight ranks get one marker shape each and a legend with counts; more ranks share circles and a
/// color key on the right. Without ranks, all points are blue circles.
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
    let mut points: Vec<_> = objectives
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
    let mut decor = Decor {
        items: "designs",
        ..Decor::default()
    };
    // Up to eight ranks get a legend with one marker shape per rank, a second cue beside the
    // lightness; more ranks share circles and a stepped or continuous color key.
    let shaped = ranks.is_some() && maximum_rank <= 7.0;
    if let Some(values) = ranks {
        if shaped {
            for rank in 0..=maximum_rank as usize {
                let count = points.iter().filter(|p| values[p.0] == rank).count();
                decor.legend.push(LegendEntry {
                    text: if rank == 0 {
                        format!("rank 0, first front ({count})")
                    } else {
                        format!("rank {rank} ({count})")
                    },
                    handle: Handle::Marker {
                        color: ColorMap::Ranks.color(rank as f64 / maximum_rank),
                        shape: Shape::of_series(rank),
                    },
                });
            }
        } else {
            decor.colorbar = Some(Colorbar {
                axis: Axis {
                    low: 0.0,
                    high: maximum_rank,
                },
                label: "supplied rank (0 = first front)".into(),
                map: ColorMap::Ranks,
                integer: true,
            });
        }
        // Draw higher ranks first, so the first front stays visible on top.
        points.sort_by_key(|p| std::cmp::Reverse(ranks.map_or(0, |r| r[p.0])));
    }
    let mut canvas = Canvas::new(options, x, y, &decor)?;
    let (radius, opacity) = scatter_marker(points.len());
    for &(index, x, y) in &points {
        let (px, py) = canvas.point(x, y);
        let color = match ranks {
            Some(r) => ColorMap::Ranks.color(r[index] as f64 / maximum_rank),
            None => BLUE,
        };
        let shape = match ranks {
            Some(r) if shaped => Shape::of_series(r[index]),
            _ => Shape::Circle,
        };
        marker_svg(&mut canvas.svg, shape, px, py, radius, color, opacity);
    }
    Ok(canvas.finish(points.len(), objectives.nrows() - points.len()))
}

/// Compare matching observed and surrogate-predicted responses, with an identity reference line.
/// Optional standard deviations draw one-standard-deviation vertical intervals.
/// Negative finite deviations are invalid. Nonfinite required values are omitted and counted.
/// Automatic axes share one range and one screen scale, so the identity line runs at 45 degrees.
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
    // One shared automatic range for both axes keeps the identity line on the diagonal.
    let shared = Axis::from_values(
        points.iter().flat_map(|p| [p.0, p.1 - p.2, p.1 + p.2]),
        None,
    );
    let x = options
        .x_limits
        .map_or(shared, |(low, high)| Axis { low, high });
    let y = options
        .y_limits
        .map_or(shared, |(low, high)| Axis { low, high });
    let mut legend = vec![if standard_deviation.is_some() {
        LegendEntry {
            text: "prediction ± 1 standard deviation".into(),
            handle: Handle::ErrorBar { color: BLUE },
        }
    } else {
        LegendEntry {
            text: "prediction".into(),
            handle: Handle::Marker {
                color: BLUE,
                shape: Shape::Circle,
            },
        }
    }];
    legend.push(LegendEntry {
        text: "identity (prediction = observation)".into(),
        handle: Handle::Line {
            color: NEUTRAL_COLOR,
            width: 1.4,
            dash: Some("1.5 3.5"),
            marker: None,
        },
    });
    // One screen scale on both axes draws the identity line at 45 degrees.
    let decor = Decor {
        legend,
        equal_aspect: true,
        items: "samples",
        ..Decor::default()
    };
    let mut canvas = Canvas::new(options, x, y, &decor)?;
    let (x, y) = (canvas.x, canvas.y);
    let low = x.low.max(y.low);
    let high = x.high.min(y.high);
    if low <= high {
        let (x1, y1) = canvas.point(low, low);
        let (x2, y2) = canvas.point(high, high);
        write!(
            canvas.svg,
            "<path d=\"M{x1:.3},{y1:.3}L{x2:.3},{y2:.3}\" stroke=\"{}\" stroke-width=\"1.4\" stroke-dasharray=\"1.5 3.5\" stroke-linecap=\"round\"/>",
            hex(NEUTRAL_COLOR)
        )
        .unwrap();
    }
    let (radius, opacity) = scatter_marker(points.len());
    let bar_opacity = if points.len() > 40 { 0.45 } else { 0.8 };
    let mut bars = String::new();
    for &(x, y, sigma) in &points {
        if sigma > 0.0 {
            let (px, _) = canvas.point(x, y);
            let (_, low) = canvas.point(x, y - sigma);
            let (_, high) = canvas.point(x, y + sigma);
            write!(bars, "M{px:.3},{low:.3}V{high:.3}").unwrap();
        }
    }
    if !bars.is_empty() {
        write!(
            canvas.svg,
            "<path d=\"{bars}\" stroke=\"{}\" stroke-width=\"1.1\" stroke-opacity=\"{bar_opacity}\"/>",
            hex(BLUE)
        )
        .unwrap();
    }
    for &(x, y, _) in &points {
        let (px, py) = canvas.point(x, y);
        marker_svg(
            &mut canvas.svg,
            Shape::Circle,
            px,
            py,
            radius,
            BLUE,
            opacity,
        );
    }
    Ok(canvas.finish(points.len(), observed.len() - points.len()))
}

/// Project a truss onto two coordinate columns and draw indexed members.
/// Nodes must be finite. Each member contains two valid zero-based node indices.
/// Optional member scalars control color; nonfinite scalars omit their members and increase `skipped`.
/// Scalars with both signs use a diverging map centered at zero (blue negative, ochre positive);
/// one-signed scalars use a light-to-dark blue ramp. A color key "member value" gives the scale.
/// Optional displacement rows match the nodes. A finite scale multiplies displacement before projection.
/// With a displacement, the undeformed members stay visible as dashed light grey lines.
/// Both screen axes use one scale, so the drawn geometry keeps its shape; a wide structure gives
/// a shorter figure than `options.height`.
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
    let original: Vec<(f64, f64)> = (0..nodes.nrows())
        .map(|row| (nodes[[row, axes[0]]], nodes[[row, axes[1]]]))
        .collect();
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
    // With a displacement, the undeformed geometry stays visible as a dashed grey reference.
    let deformed = displacement.is_some();
    let shown = || {
        projected
            .iter()
            .chain(if deformed { original.iter() } else { [].iter() })
    };
    let x = Axis::from_values(shown().map(|p| p.0), options.x_limits);
    let y = Axis::from_values(shown().map(|p| p.1), options.y_limits);
    let values = member_values.unwrap_or(&[]);
    let (z, map) = scalar_key(values.iter().copied(), None);
    let mut decor = Decor {
        equal_aspect: true,
        items: "members",
        ..Decor::default()
    };
    if deformed {
        decor.legend = vec![
            LegendEntry {
                text: "undeformed".into(),
                handle: Handle::Line {
                    color: PHASE_COLOR,
                    width: 1.6,
                    dash: Some("6 4"),
                    marker: None,
                },
            },
            LegendEntry {
                text: format!("deformed, displacement × {}", number(deformation_scale)),
                handle: Handle::Line {
                    color: NEUTRAL_COLOR,
                    width: 3.0,
                    dash: None,
                    marker: None,
                },
            },
        ];
    }
    if values.iter().any(|v| v.is_finite()) {
        decor.colorbar = Some(Colorbar {
            axis: z,
            label: "member value".into(),
            map,
            integer: false,
        });
    }
    let mut canvas = Canvas::new(options, x, y, &decor)?;
    if deformed {
        let mut reference = String::new();
        for pair in members {
            let (x1, y1) = canvas.point(original[pair[0]].0, original[pair[0]].1);
            let (x2, y2) = canvas.point(original[pair[1]].0, original[pair[1]].1);
            write!(reference, "M{x1:.3},{y1:.3}L{x2:.3},{y2:.3}").unwrap();
        }
        write!(
            canvas.svg,
            "<path d=\"{reference}\" stroke=\"{}\" stroke-width=\"1.2\" stroke-dasharray=\"6 4\" fill=\"none\"/>",
            hex(PHASE_COLOR)
        )
        .unwrap();
    }
    let mut plotted = 0;
    for (index, pair) in members.iter().enumerate() {
        let value = member_values.map_or(0.0, |v| v[index]);
        if !value.is_finite() {
            continue;
        }
        let color = if member_values.is_some() {
            crate::frame::key_color(map, z, value)
        } else {
            BLUE
        };
        let (x1, y1) = canvas.point(projected[pair[0]].0, projected[pair[0]].1);
        let (x2, y2) = canvas.point(projected[pair[1]].0, projected[pair[1]].1);
        write!(
            canvas.svg,
            "<path d=\"M{x1:.3},{y1:.3}L{x2:.3},{y2:.3}\" stroke=\"{}\" stroke-width=\"3\" stroke-linecap=\"round\"><title>member {index}: {value}</title></path>",
            hex(color)
        )
        .unwrap();
        plotted += 1;
    }
    for &(x, y) in &projected {
        let (px, py) = canvas.point(x, y);
        write!(
            canvas.svg,
            "<circle cx=\"{px:.3}\" cy=\"{py:.3}\" r=\"3\" fill=\"{}\" stroke=\"#ffffff\" stroke-width=\"1\"/>",
            hex(NEUTRAL_COLOR)
        )
        .unwrap();
    }
    Ok(canvas.finish(plotted, members.len() - plotted))
}
