//! Population, surrogate, and truss plots from generic numerical data.

use crate::frame::{
    ColorMap, Colorbar, HOLLOW_CORE_FACTOR, HOLLOW_WIDTH_FACTOR, Handle, LegendEntry, Shape,
    marker_svg, number, open_marker_svg, scalar_key, scatter_marker,
};
use crate::style::{BLUE, NEUTRAL_COLOR, PHASE_COLOR, hex};
use crate::{
    AxesOptions, Axis, Canvas, Decor, FigureOptions, FigureText, LinePattern, Result, SvgPlot,
    escape, invalid,
};
use ndarray::ArrayView2;
use std::fmt::Write;

/// Width, in pixels, of the members in [`truss_svg`].
const MEMBER_WIDTH: f64 = 3.0;

/// Project population objective rows onto two distinct objective columns.
///
/// Optional zero-based `ranks` color the points; the figure computes no dominance or ranking.
/// Rank 0 (the first front) is the darkest color and is drawn last, so it stays on top. Up to
/// eight ranks get one marker shape each and a legend with counts. With more ranks, rank 0 keeps
/// diamonds and a legend entry, the other ranks share circles, and a color key on the right gives
/// the rank (stepped, one block per rank, up to 24 ranks). Without ranks, all points are blue
/// circles. Nonfinite projected pairs are omitted and counted; other objective columns do not
/// affect visibility.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for invalid `figure` or `axes`, objective columns that
/// are equal or out of range, `ranks` without one rank per row, or more rows than
/// `figure.max_points`.
pub fn population_svg(
    objectives: ArrayView2<'_, f64>,
    x_objective: usize,
    y_objective: usize,
    ranks: Option<&[usize]>,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    if x_objective >= objectives.ncols()
        || y_objective >= objectives.ncols()
        || x_objective == y_objective
        || objectives.nrows() > figure.max_points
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
    let x = Axis::from_values(points.iter().map(|p| p.1), axes.x_limits);
    let y = Axis::from_values(points.iter().map(|p| p.2), axes.y_limits);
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
                    handle: Handle::OutlinedMarker {
                        color: ColorMap::Ranks.color(rank as f64 / maximum_rank),
                        shape: rank_shape(rank),
                    },
                });
            }
        } else {
            // The first front keeps a second cue, a diamond, and its own legend entry.
            let count = points.iter().filter(|p| values[p.0] == 0).count();
            decor.legend.push(LegendEntry {
                text: format!("rank 0, first front ({count})"),
                handle: Handle::OutlinedMarker {
                    color: ColorMap::Ranks.color(0.0),
                    shape: Shape::Diamond,
                },
            });
            decor.colorbar = Some(Colorbar {
                axis: Axis {
                    low: 0.0,
                    high: maximum_rank,
                },
                label: "supplied rank (0 = first front)".into(),
                map: ColorMap::Ranks,
                integer: true,
                data: None,
                bands: None,
            });
        }
        // Draw higher ranks first, so the first front stays visible on top.
        points.sort_by_key(|p| std::cmp::Reverse(ranks.map_or(0, |r| r[p.0])));
    }
    // The legend markers copy the size and opacity of the plotted markers.
    let decor = Decor {
        legend_marker: Some(scatter_marker(points.len(), figure.text())),
        ..decor
    };
    let mut canvas = Canvas::new(figure, axes, x, y, &decor)?;
    let (radius, opacity) = scatter_marker(points.len(), figure.text());
    for &(index, x, y) in &points {
        let (px, py) = canvas.point(x, y);
        let color = match ranks {
            Some(r) => ColorMap::Ranks.color(r[index] as f64 / maximum_rank),
            None => BLUE,
        };
        let shape = match ranks {
            Some(r) if shaped => rank_shape(r[index]),
            Some(r) if r[index] == 0 => Shape::Diamond,
            _ => Shape::Circle,
        };
        // Every rank has a darker outline of its own color, so outlines keep the lightness order.
        let edge = ranks.map(|_| crate::style::darker_color(color, 0.6));
        let edge = edge.or_else(|| {
            crate::style::is_light_color(color).then(|| crate::style::darker_color(color, 0.6))
        });
        crate::frame::marker_with_edge(
            &mut canvas.svg,
            shape,
            px,
            py,
            radius,
            color,
            opacity,
            edge,
        );
    }
    Ok(canvas.finish(points.len(), objectives.nrows() - points.len()))
}

/// Return the marker shape of a supplied rank: a diamond for rank 0 (the first front) in every
/// population figure, then circle, square, and triangle in turn.
fn rank_shape(rank: usize) -> Shape {
    if rank == 0 {
        Shape::Diamond
    } else {
        [Shape::Circle, Shape::Square, Shape::Triangle][(rank - 1) % 3]
    }
}

/// Compare matching observed and surrogate-predicted responses, with an identity reference line.
///
/// Optional standard deviations draw one-standard-deviation vertical intervals over open circles,
/// so an interval shorter than the marker stays visible and a zero one leaves the ring empty. Nonfinite
/// required values are omitted and counted. Automatic axes share one range and one screen scale,
/// so the identity line runs at 45 degrees. A note gives the root-mean-square error, the mean
/// residual (prediction minus observation, the bias), and, with deviations, the share of
/// observations within one standard deviation of the prediction (about 68 % for a calibrated
/// Gaussian prediction). Deviations describe model output; this plot does not assert calibrated
/// prediction probabilities ([`surrogate_calibration_svg`] checks all interval widths).
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for invalid `figure` or `axes`, arrays of different
/// lengths or longer than `figure.max_points`, or a negative finite standard deviation.
pub fn surrogate_svg(
    observed: &[f64],
    predicted: &[f64],
    standard_deviation: Option<&[f64]>,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    identity_view(
        observed,
        predicted,
        standard_deviation,
        figure,
        axes,
        PanelText::Own,
    )
}

/// Text choices of one surrogate validation panel: its own note and legend layout, or those of a
/// panel in [`surrogate_validation_svg`].
#[derive(Clone, Copy, PartialEq, Eq)]
enum PanelText {
    /// The panel writes the statistics note above its legend.
    Own,
    /// The figure writes the statistics once; the panel writes no note and one legend entry per
    /// row, so the two panels have equal legend heights.
    Shared,
}

/// Draw the identity view of [`surrogate_svg`] with the text choices `text`.
fn identity_view(
    observed: &[f64],
    predicted: &[f64],
    standard_deviation: Option<&[f64]>,
    figure: &FigureOptions,
    axes: &AxesOptions,
    text: PanelText,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    if observed.len() != predicted.len()
        || observed.len() > figure.max_points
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
    let x = axes
        .x_limits
        .map_or(shared, |(low, high)| Axis { low, high });
    let y = axes
        .y_limits
        .map_or(shared, |(low, high)| Axis { low, high });
    let mut legend = vec![if standard_deviation.is_some() {
        LegendEntry {
            text: "prediction ±1 standard deviation".into(),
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
            open: false,
        },
    });
    // One screen scale on both axes draws the identity line at 45 degrees.
    let decor = Decor {
        note: match text {
            PanelText::Own => escape(&surrogate_note(
                &points,
                standard_deviation.is_some(),
                crate::frame::label_unit(&axes.y_label),
            )),
            PanelText::Shared => String::new(),
        },
        legend_columns: (text == PanelText::Shared).then_some(1),
        legend,
        equal_aspect: axes.equal_aspect.unwrap_or(true),
        items: "samples",
        ..Decor::default()
    };
    // The legend markers copy the size and opacity of the plotted markers.
    let decor = Decor {
        legend_marker: Some(scatter_marker(points.len(), figure.text())),
        ..decor
    };
    let mut canvas = Canvas::new(figure, axes, x, y, &decor)?;
    let (x, y) = (canvas.x, canvas.y);
    let low = x.low.max(y.low);
    let high = x.high.min(y.high);
    if low <= high {
        let (x1, y1) = canvas.point(low, low);
        let (x2, y2) = canvas.point(high, high);
        write!(
            canvas.svg,
            "<path d=\"M{x1:.3},{y1:.3}L{x2:.3},{y2:.3}\" stroke=\"{}\" stroke-width=\"1.4\" stroke-dasharray=\"1.5 3.5\"/>",
            hex(NEUTRAL_COLOR)
        )
        .unwrap();
    }
    let samples: Vec<_> = points
        .iter()
        .map(|&(x, y, sigma)| (canvas.point(x, y), canvas.point(x, y + sigma).1))
        .collect();
    interval_markers(
        &mut canvas.svg,
        &samples,
        standard_deviation.is_some(),
        figure.text(),
    );
    Ok(canvas.finish(points.len(), observed.len() - points.len()))
}

/// Draw one blue marker per sample, with a vertical interval when `deviations` is true.
///
/// Inputs: per sample, the screen center `(x, y)` and the screen height of its upper interval end
/// (the interval is symmetric about the center). With deviations, each marker is an open circle
/// and the interval is drawn over it, so an interval shorter than the marker stays visible inside
/// the ring, and a zero interval leaves the ring empty. Without deviations, markers are filled.
fn interval_markers(
    svg: &mut String,
    samples: &[((f64, f64), f64)],
    deviations: bool,
    text: FigureText,
) {
    let (radius, opacity) = scatter_marker(samples.len(), text);
    for &((px, py), _) in samples {
        if deviations {
            open_marker_svg(svg, Shape::Circle, px, py, radius, BLUE, 1.2, None, opacity);
        } else {
            marker_svg(svg, Shape::Circle, px, py, radius, BLUE, opacity);
        }
    }
    let mut bars = String::new();
    for &((px, py), high) in samples {
        let reach = py - high;
        if deviations && reach > 0.0 {
            write!(bars, "M{px:.3},{:.3}V{high:.3}", py + reach).unwrap();
        }
    }
    if !bars.is_empty() {
        let bar_opacity = if samples.len() > 40 { 0.45 } else { 0.8 };
        write!(
            svg,
            "<path d=\"{bars}\" stroke=\"{}\" stroke-width=\"1.1\" stroke-opacity=\"{bar_opacity}\"/>",
            hex(BLUE)
        )
        .unwrap();
    }
}

/// Return the method note of a surrogate comparison: the root-mean-square error and the mean
/// residual (bias) of the predictions, with `unit` when the vertical-axis label names one, and,
/// with standard deviations, the share of
/// samples whose observation lies within one standard deviation of the prediction. About 68 % is
/// expected only for calibrated Gaussian predictions, and the note says so. Plain text.
fn surrogate_note(points: &[(f64, f64, f64)], deviations: bool, unit: Option<String>) -> String {
    if points.is_empty() {
        return String::new();
    }
    let n = points.len() as f64;
    // Residuals are formed exactly. Only when a difference overflows are both operands halved
    // first; halving is exact in binary, so no small residual is lost. Each residual is then
    // scaled by the largest one before squaring, so tiny or huge residuals neither underflow
    // nor overflow, and the factor 2 is applied last.
    let overflow = points.iter().any(|p| !(p.1 - p.0).is_finite());
    let factor = if overflow { 2.0 } else { 1.0 };
    let residuals: Vec<f64> = points.iter().map(|p| p.1 / factor - p.0 / factor).collect();
    let largest = residuals.iter().map(|r| r.abs()).fold(0.0, f64::max);
    let rmse = if largest > 0.0 {
        let norm = (residuals.iter().map(|r| (r / largest).powi(2)).sum::<f64>() / n).sqrt();
        largest * norm * factor
    } else {
        0.0
    };
    // The mean residual is the bias: the root-mean-square error alone does not show its sign.
    let bias = residuals.iter().map(|r| r / n).sum::<f64>() * factor;
    let unit = unit.map(|u| format!(" {u}")).unwrap_or_default();
    // Both values share one number of decimals (three significant digits of the larger one), so
    // they compare digit by digit: "3.90 N" and "1.95 N". Values outside 0.001 to 99999 use the
    // three-significant-digit form with a power of ten instead.
    let largest = rmse.max(bias.abs());
    let exponent = if largest > 0.0 {
        largest.log10().floor() as i32
    } else {
        0
    };
    let (rmse_text, bias_text) = if (-3..5).contains(&exponent) {
        let decimals = (2 - exponent).max(0) as usize;
        (
            crate::frame::signed(rmse, decimals),
            crate::frame::signed(bias, decimals),
        )
    } else {
        (
            crate::field::number_text(rmse),
            crate::field::number_text(bias),
        )
    };
    // One statistic per line, so a line break never splits one.
    let mut note = format!(
        "root-mean-square error {rmse_text}{unit}\nmean residual (prediction minus observation) {bias_text}{unit}"
    );
    if deviations {
        let within = points.iter().filter(|p| (p.1 - p.0).abs() <= p.2).count();
        write!(
            note,
            "\n{within} of {} observations ({} %) within ±1 standard deviation\n(68 % if calibrated and Gaussian)",
            points.len(),
            (100.0 * within as f64 / n).round(),
        )
        .unwrap();
    }
    note
}

/// Draw the residual (prediction minus observation) of a surrogate against the observed response.
///
/// The inputs and the note are those of [`surrogate_svg`]. The figure draws one marker per finite
/// sample at (observation, residual), with ±1 standard deviation bars, and a dotted zero line.
/// Bias shows as residuals away from zero, a trend as a slope, and growing scatter as
/// heteroscedasticity. Nonfinite samples are omitted and counted. The vertical axis is symmetric
/// about zero, so the signs compare at one scale.
///
/// # Errors
///
/// The errors of [`surrogate_svg`].
pub fn surrogate_residual_svg(
    observed: &[f64],
    predicted: &[f64],
    standard_deviation: Option<&[f64]>,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    residual_view(
        observed,
        predicted,
        standard_deviation,
        figure,
        axes,
        PanelText::Own,
    )
}

/// Check the inputs of a surrogate validation view and return its finite samples
/// `(observation, prediction, standard deviation)` with a finite residual and interval.
fn residual_points(
    observed: &[f64],
    predicted: &[f64],
    standard_deviation: Option<&[f64]>,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<Vec<(f64, f64, f64)>> {
    figure.validate()?;
    axes.validate()?;
    if observed.len() != predicted.len()
        || observed.len() > figure.max_points
        || standard_deviation.is_some_and(|s| s.len() != observed.len())
    {
        return Err(invalid("surrogate arrays require matching bounded lengths"));
    }
    if standard_deviation.is_some_and(|s| s.iter().any(|v| v.is_finite() && *v < 0.0)) {
        return Err(invalid("surrogate standard deviations must be nonnegative"));
    }
    Ok(observed
        .iter()
        .zip(predicted)
        .enumerate()
        .filter_map(|(i, (&x, &y))| {
            let sigma = standard_deviation.map_or(0.0, |s| s[i]);
            let residual = y - x;
            (x.is_finite()
                && y.is_finite()
                && sigma.is_finite()
                && residual.is_finite()
                && (residual - sigma).is_finite()
                && (residual + sigma).is_finite())
            .then_some((x, y, sigma))
        })
        .collect())
}

/// Draw the residual view of [`surrogate_residual_svg`] with the text choices `text`.
fn residual_view(
    observed: &[f64],
    predicted: &[f64],
    standard_deviation: Option<&[f64]>,
    figure: &FigureOptions,
    axes: &AxesOptions,
    text: PanelText,
) -> Result<SvgPlot> {
    let points = residual_points(observed, predicted, standard_deviation, figure, axes)?;
    let x = Axis::from_values(points.iter().map(|p| p.0), axes.x_limits);
    let reach = points
        .iter()
        .map(|p| (p.1 - p.0).abs() + p.2)
        .fold(0.0, f64::max);
    let y = match axes.y_limits {
        Some((low, high)) => Axis { low, high },
        None if reach > 0.0 => Axis {
            low: -reach,
            high: reach,
        },
        None => Axis {
            low: -1.0,
            high: 1.0,
        },
    };
    let mut legend = vec![if standard_deviation.is_some() {
        LegendEntry {
            text: "residual ±1 standard deviation".into(),
            handle: Handle::ErrorBar { color: BLUE },
        }
    } else {
        LegendEntry {
            text: "residual".into(),
            handle: Handle::Marker {
                color: BLUE,
                shape: Shape::Circle,
            },
        }
    }];
    legend.push(LegendEntry {
        text: "zero residual".into(),
        handle: Handle::Line {
            color: NEUTRAL_COLOR,
            width: 1.4,
            dash: Some("1.5 3.5"),
            marker: None,
            open: false,
        },
    });
    let decor = Decor {
        legend,
        note: match text {
            PanelText::Own => escape(&surrogate_note(
                &points,
                standard_deviation.is_some(),
                crate::frame::label_unit(&axes.y_label),
            )),
            PanelText::Shared => String::new(),
        },
        legend_columns: (text == PanelText::Shared).then_some(1),
        items: "samples",
        ..Decor::default()
    };
    // The legend markers copy the size and opacity of the plotted markers.
    let decor = Decor {
        legend_marker: Some(scatter_marker(points.len(), figure.text())),
        ..decor
    };
    let mut canvas = Canvas::new(figure, axes, x, y, &decor)?;
    let (x0, zero) = canvas.point(canvas.x.low, 0.0);
    let (x1, _) = canvas.point(canvas.x.high, 0.0);
    write!(
        canvas.svg,
        "<path d=\"M{x0:.3},{zero:.3}L{x1:.3},{zero:.3}\" stroke=\"{}\" stroke-width=\"1.4\" stroke-dasharray=\"1.5 3.5\"/>",
        hex(NEUTRAL_COLOR)
    )
    .unwrap();
    let samples: Vec<_> = points
        .iter()
        .map(|&(x, y, sigma)| (canvas.point(x, y - x), canvas.point(x, y - x + sigma).1))
        .collect();
    interval_markers(
        &mut canvas.svg,
        &samples,
        standard_deviation.is_some(),
        figure.text(),
    );
    Ok(canvas.finish(points.len(), observed.len() - points.len()))
}

/// Draw the validation of a surrogate in two panels side by side: the identity view of
/// [`surrogate_svg`] left, the residual view of [`surrogate_residual_svg`] right, under `title`.
///
/// The statistics of the note of [`surrogate_svg`] (root-mean-square error, mean residual, and,
/// with standard deviations, the share within one standard deviation) appear once, centered below
/// both panels, and not above each panel. The standard deviations are drawn in the residual view
/// only: on the identity view, whose axes span the whole response range, an interval is often
/// shorter than its marker. Each legend has one entry per row, so both plots start at one height.
/// `panels` gives the size and text of the left and right panels, with their panel titles;
/// `axes` gives their axes. The unit of the note is that of the left vertical-axis label. The
/// samples of the note are those of the residual view.
///
/// # Errors
///
/// The errors of [`surrogate_svg`] for each panel, and those of [`crate::svg_grid_with_title`].
pub fn surrogate_validation_svg(
    observed: &[f64],
    predicted: &[f64],
    standard_deviation: Option<&[f64]>,
    title: &str,
    panels: [&FigureOptions; 2],
    axes: [&AxesOptions; 2],
) -> Result<SvgPlot> {
    let points = residual_points(observed, predicted, standard_deviation, panels[1], axes[1])?;
    let identity = identity_view(
        observed,
        predicted,
        None,
        panels[0],
        axes[0],
        PanelText::Shared,
    )?;
    let residual = residual_view(
        observed,
        predicted,
        standard_deviation,
        panels[1],
        axes[1],
        PanelText::Shared,
    )?;
    let grid =
        crate::svg_grid_with_title(&[identity, residual], 2, title, panels[0].title_font_size)?;
    // One line per statistic in a panel; separators in the wider footer, which wraps at them.
    let note = surrogate_note(
        &points,
        standard_deviation.is_some(),
        crate::frame::label_unit(&axes[0].y_label),
    )
    .replace("\n(", " (")
    .replace('\n', "; ");
    crate::panels::with_footer_note(grid, &escape(&note), panels[0].text().legend)
}

/// Project a truss onto the two coordinate columns `projection` and draw indexed members.
///
/// Each member holds two distinct zero-based node indices. Optional `member_values` color the
/// members; a nonfinite value omits its member and counts in `skipped`. Values with both signs use
/// a diverging map centered at zero (blue negative, ochre positive); one-signed values use a
/// light-to-dark blue ramp. A member with a negative value (below -1e-6 times the largest finite
/// magnitude) is hollow, a second cue for the sign: a 2.5 times wider outline in its color with a
/// white core. The legend names the signs with `sign_names`, such as "tension" and "compression"
/// for axial forces, with a solid and a hollow line. A color key gives the scale; `color_label` names it with its units, such as "axial
/// force (kN)", and empty text gives "member value". Optional `displacement` rows match the nodes;
/// `deformation_scale` multiplies them before projection, and the undeformed members stay visible
/// as dotted grey lines. Optional `prescribed_displacements` (one row per node, NaN for a free
/// coordinate) draw the support symbols of [`crate::truss_structure_svg`] at the undeformed nodes. Optional
/// `node_forces` draw the nonzero projected loads as dark grey arrows at the undeformed nodes,
/// with the arrow rules of [`truss_structure_svg`](crate::truss_structure_svg): the largest load
/// gets 0.08 times the largest coordinate span, and an arrow along a bar pulls instead of pushing.
/// The legend fills two columns by rows, so each pair (undeformed and deformed, support and load,
/// the two signs) shares a row. Up to 40 nodes get node markers; denser trusses show members
/// only. Both screen axes use one scale, so the drawn geometry keeps its shape; the figure keeps
/// its requested size, and a wide structure gets a lower data area centered in the figure. The figure draws supplied geometry; it
/// does no structural analysis.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for invalid `figure` or `axes`, a `color_label` or a `sign_names` entry over
/// 4096 bytes or with a character that XML 1.0 forbids, more nodes or members than
/// `figure.max_points`, projection columns that are equal or out of range, a nonfinite node or
/// displacement, a nonfinite `deformation_scale`, `member_values` without one value per member,
/// `displacement`, `prescribed_displacements`, or `node_forces` of another shape than `nodes`, an
/// infinite prescribed displacement or a nonfinite load, a member index that is out of range or
/// repeats its node, deformed coordinates that overflow, or a nonzero load on nodes that all
/// coincide.
#[allow(
    clippy::too_many_arguments,
    reason = "The geometry, member values, displacement, supports, loads, color key, figure, and axes are distinct inputs."
)]
pub fn truss_svg(
    nodes: ArrayView2<'_, f64>,
    members: &[[usize; 2]],
    projection: [usize; 2],
    member_values: Option<&[f64]>,
    displacement: Option<ArrayView2<'_, f64>>,
    deformation_scale: f64,
    prescribed_displacements: Option<ArrayView2<'_, f64>>,
    node_forces: Option<ArrayView2<'_, f64>>,
    color_label: &str,
    sign_names: [&str; 2],
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    axes.validate()?;
    crate::validate_label(color_label)?;
    for name in sign_names {
        crate::validate_label(name)?;
    }
    if nodes.nrows() > figure.max_points
        || members.len() > figure.max_points
        || projection[0] >= nodes.ncols()
        || projection[1] >= nodes.ncols()
        || projection[0] == projection[1]
        || nodes.iter().any(|v| !v.is_finite())
        || !deformation_scale.is_finite()
        || member_values.is_some_and(|v| v.len() != members.len())
        || displacement.is_some_and(|d| d.dim() != nodes.dim() || d.iter().any(|v| !v.is_finite()))
        || prescribed_displacements
            .is_some_and(|p| p.dim() != nodes.dim() || p.iter().any(|v| v.is_infinite()))
        || node_forces.is_some_and(|f| f.dim() != nodes.dim() || f.iter().any(|v| !v.is_finite()))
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
        .map(|row| (nodes[[row, projection[0]]], nodes[[row, projection[1]]]))
        .collect();
    let mut projected = Vec::with_capacity(nodes.nrows());
    for row in 0..nodes.nrows() {
        let x = nodes[[row, projection[0]]]
            + displacement.map_or(0.0, |d| deformation_scale * d[[row, projection[0]]]);
        let y = nodes[[row, projection[1]]]
            + displacement.map_or(0.0, |d| deformation_scale * d[[row, projection[1]]]);
        if !x.is_finite() || !y.is_finite() {
            return Err(invalid("deformed truss coordinates overflowed"));
        }
        projected.push((x, y));
    }
    // Supports: any prescribed coordinate; pinned when every coordinate is prescribed.
    let supports: Vec<(usize, bool)> = prescribed_displacements.map_or_else(Vec::new, |p| {
        p.rows()
            .into_iter()
            .enumerate()
            .filter(|(_, row)| row.iter().any(|v| v.is_finite()))
            .map(|(node, row)| (node, row.iter().all(|v| v.is_finite())))
            .collect()
    });
    // Loads: the projected components, with the arrow rules of the structure figure.
    let arrows = match node_forces {
        Some(forces) => {
            let plane = ndarray::Array2::from_shape_fn((nodes.nrows(), 2), |(row, column)| {
                if column == 0 {
                    original[row].0
                } else {
                    original[row].1
                }
            });
            let loads = ndarray::Array2::from_shape_fn((nodes.nrows(), 2), |(row, column)| {
                forces[[row, projection[column]]]
            });
            Some(crate::truss_structure::load_arrows(
                plane.view(),
                loads.view(),
                members,
                None,
                false,
            )?)
        }
        None => None,
    };
    let arrow_points: Vec<(f64, f64)> = arrows.as_ref().map_or_else(Vec::new, |a| {
        a.starts
            .rows()
            .into_iter()
            .chain(a.ends.rows())
            .map(|r| (r[0], r[1]))
            .collect()
    });
    // With a displacement, the undeformed geometry stays visible as a dotted grey reference.
    let deformed = displacement.is_some();
    let shown = || {
        projected
            .iter()
            .chain(if deformed || !supports.is_empty() {
                original.iter()
            } else {
                [].iter()
            })
            .chain(arrow_points.iter())
    };
    let x = Axis::from_values(shown().map(|p| p.0), axes.x_limits);
    let y = Axis::from_values(shown().map(|p| p.1), axes.y_limits);
    let values = member_values.unwrap_or(&[]);
    let (z, map) = scalar_key(values.iter().copied(), None);
    // A value within the tolerance is rounding noise of a zero-force member and stays solid.
    let zero_limit = 1e-6
        * values
            .iter()
            .filter(|v| v.is_finite())
            .fold(0.0_f64, |largest, v| largest.max(v.abs()));
    let hollow = |value: f64| member_values.is_some() && value < -zero_limit;
    // The undeformed reference uses the width rule of the other truss figures.
    let reference_width = crate::truss_structure::REFERENCE_WIDTH_FACTOR * MEMBER_WIDTH;
    // Two legend columns, filled by rows, keep the pairs of the legend (undeformed and deformed,
    // support and load, tension and compression) on one row each, as in the other truss figures.
    let mut decor = Decor {
        equal_aspect: true,
        center_under_title: true,
        items: "bars",
        legend_columns: Some(2),
        ..Decor::default()
    };
    if deformed {
        decor.legend = vec![
            LegendEntry {
                text: "undeformed".into(),
                handle: Handle::PatternLine {
                    color: PHASE_COLOR,
                    width: reference_width,
                    dash: LinePattern::Dotted.dash_array(reference_width),
                },
            },
            LegendEntry {
                text: format!("deformed, displacement × {}", number(deformation_scale)),
                // The key copies the member colors: a ramp for colored members, else blue.
                handle: if member_values.is_some() {
                    Handle::Ramp {
                        map,
                        width: MEMBER_WIDTH,
                        dash: None,
                    }
                } else {
                    Handle::Line {
                        color: BLUE,
                        width: MEMBER_WIDTH,
                        dash: None,
                        marker: None,
                        open: false,
                    }
                },
            },
        ];
    }
    let wall = crate::frame::wall_pins(
        original.iter().map(|p| p.0),
        supports.iter().map(|&(i, pinned)| (original[i].0, pinned)),
    );
    for (filled, text) in [(true, "pinned support"), (false, "roller support")] {
        if supports.iter().any(|&(_, pinned)| pinned == filled) {
            decor.legend.push(LegendEntry {
                text: text.into(),
                handle: Handle::Support {
                    filled,
                    sideways: filled && wall,
                },
            });
        }
    }
    if arrows.as_ref().is_some_and(|a| !a.loaded.is_empty()) {
        decor.legend.push(LegendEntry {
            text: "applied load".into(),
            handle: Handle::Arrow {
                color: NEUTRAL_COLOR,
            },
        });
    }
    // The sign keys come last, so the pairs of the legend (undeformed and deformed, support and
    // load, positive and negative) stay next to each other when the legend wraps.
    if values.iter().any(|&v| hollow(v)) {
        decor.legend.push(LegendEntry {
            text: sign_names[0].into(),
            handle: Handle::PatternLine {
                color: map.color(1.0),
                width: MEMBER_WIDTH,
                dash: None,
            },
        });
        decor.legend.push(LegendEntry {
            text: sign_names[1].into(),
            handle: Handle::HollowLine {
                color: map.color(0.0),
                width: MEMBER_WIDTH,
            },
        });
    }
    if values.iter().any(|v| v.is_finite()) {
        decor.colorbar = Some(Colorbar {
            axis: z,
            label: crate::frame::color_label(figure, color_label, "member value"),
            map,
            integer: false,
            // A symmetric key states its ends; the members show where the data lie.
            data: None,
            bands: None,
        });
    }
    let mut canvas = Canvas::new(figure, axes, x, y, &decor)?;
    if deformed {
        let mut reference = String::new();
        for pair in members {
            let (x1, y1) = canvas.point(original[pair[0]].0, original[pair[0]].1);
            let (x2, y2) = canvas.point(original[pair[1]].0, original[pair[1]].1);
            write!(reference, "M{x1:.3},{y1:.3}L{x2:.3},{y2:.3}").unwrap();
        }
        write!(
            canvas.svg,
            "<path d=\"{reference}\" stroke=\"{}\" stroke-width=\"{reference_width}\"{} fill=\"none\"/>",
            hex(crate::frame::line_color(PHASE_COLOR)),
            LinePattern::Dotted.stroke(reference_width)
        )
        .unwrap();
    }
    // Supports and loads sit at the undeformed nodes, below the members.
    for &(node, filled) in &supports {
        let (px, py) = canvas.point(original[node].0, original[node].1);
        crate::frame::support_svg(&mut canvas.svg, px, py, filled, filled && wall, false);
    }
    if let Some(arrows) = &arrows {
        for (index, &pull) in arrows.pulls.iter().enumerate() {
            let start = arrows.starts.row(index);
            let end = arrows.ends.row(index);
            let start = canvas.point(start[0], start[1]);
            let end = canvas.point(end[0], end[1]);
            crate::truss_structure::load_arrow_svg(&mut canvas.svg, start, end, pull);
        }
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
        let d = format!("M{x1:.3},{y1:.3}L{x2:.3},{y2:.3}");
        if hollow(value) {
            // A hollow member is a wide outline in the member color with a white core. Butt ends
            // keep the outline from closing around the joints.
            write!(
                canvas.svg,
                "<path d=\"{d}\" stroke=\"{}\" stroke-width=\"{}\" stroke-linecap=\"butt\"><title>member {index}: {value}</title></path>\
                 <path d=\"{d}\" stroke=\"#ffffff\" stroke-width=\"{}\" stroke-linecap=\"butt\"/>",
                hex(color),
                HOLLOW_WIDTH_FACTOR * MEMBER_WIDTH,
                HOLLOW_CORE_FACTOR * MEMBER_WIDTH
            )
            .unwrap();
        } else {
            write!(
                canvas.svg,
                "<path d=\"{d}\" stroke=\"{}\" stroke-width=\"{MEMBER_WIDTH}\"{}><title>member {index}: {value}</title></path>",
                hex(color),
                LinePattern::Solid.stroke(MEMBER_WIDTH)
            )
            .unwrap();
        }
        plotted += 1;
    }
    // Node markers help a few nodes; more than 40 would turn the chords into strings of beads.
    for &(x, y) in projected.iter().filter(|_| projected.len() <= 40) {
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

/// Return the error function erf(x) for finite `x`. Abramowitz and Stegun, formula 7.1.26; the
/// absolute error is below 1.5e-7, far below what a coverage plot can show.
fn error_function(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let polynomial =
        ((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t;
    let value = 1.0 - polynomial * (-x * x).exp();
    if x < 0.0 { -value } else { value }
}

/// Return the standard normal quantile: the value `z` with probability `p` below it, for `p` in
/// (0, 1). Peter Acklam's rational approximation; the relative error is below 1.2e-9, far below
/// what a coverage plot can show.
fn standard_normal_quantile(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.38357751867269e2,
        -3.066479806614716e1,
        2.506628277459239,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996,
        3.754408661907416,
    ];
    let tail = |q: f64| {
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    if p < 0.02425 {
        tail((-2.0 * p.ln()).sqrt())
    } else if p > 1.0 - 0.02425 {
        -tail((-2.0 * (1.0 - p).ln()).sqrt())
    } else {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    }
}

/// Draw the coverage calibration curve of a surrogate with Gaussian predictive uncertainty.
///
/// Nonfinite samples are omitted and counted. `figure.title` names the figure; the axis labels
/// are fixed. For a nominal coverage `p`, the central interval of a Gaussian prediction is the
/// mean ± z·σ, with z the standard normal quantile of (1 + p)/2. The blue step curve shows, for
/// every `p` from 0 % to 100 %, the share of observations inside their own interval. It is exact:
/// an observation with standardized residual s = |observed − predicted|/σ enters every interval
/// from p = erf(s/√2) on, so the curve rises by 1/n at each of these values. Diamonds mark the
/// curve at 50 %, 68.3 % (±1 standard deviation, the share that [`surrogate_svg`] states), and
/// 95 %; the legend entry of the diamonds states their observed shares. The dashed grey identity
/// line is a calibrated model; the grey band around it is the approximate pointwise sampling band
/// of a calibrated model with this many independent observations (±2 binomial standard errors,
/// √(p(1 − p)/n), at each level separately). Both axes span 0 % to 100 % at one screen scale, so
/// the identity line runs at 45 degrees.
///
/// A curve below the band shows undercoverage, above it overcoverage. The curve does not name the
/// cause: intervals that are too narrow or too wide, a bias of the mean, and non-Gaussian errors
/// all move it; the mean residual of [`surrogate_residual_svg`] separates out the bias.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for invalid `figure`, arrays of different lengths or
/// longer than `figure.max_points`, or a negative finite standard deviation.
///
/// # Notes
///
/// For independent observations drawn from Gaussian predictions with positive standard deviations,
/// the event "inside the central p interval" has probability p for every sample, so the observed
/// share is a binomial proportion with mean p. The curve generalizes the single "within ±1 standard deviation" share of
/// [`surrogate_svg`] (the point p = 68.3 %) to all interval widths. The view assumes Gaussian
/// predictions; a non-Gaussian predictive distribution needs its own quantiles.
pub fn surrogate_calibration_svg(
    observed: &[f64],
    predicted: &[f64],
    standard_deviation: &[f64],
    figure: &FigureOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    if observed.len() != predicted.len()
        || observed.len() != standard_deviation.len()
        || observed.len() > figure.max_points
    {
        return Err(invalid(
            "calibration requires matching bounded observed, predicted, and deviation lengths",
        ));
    }
    if standard_deviation.iter().any(|v| v.is_finite() && *v < 0.0) {
        return Err(invalid("surrogate standard deviations must be nonnegative"));
    }
    // Standardized absolute residuals |observed − predicted| / σ. A zero deviation keeps only an
    // exact prediction inside every interval.
    let scores: Vec<f64> = (0..observed.len())
        .filter_map(|i| {
            let (x, y, s) = (observed[i], predicted[i], standard_deviation[i]);
            let residual = (y - x).abs();
            (x.is_finite() && y.is_finite() && s.is_finite() && residual.is_finite()).then(|| {
                if s > 0.0 {
                    residual / s
                } else if residual == 0.0 {
                    0.0
                } else {
                    f64::INFINITY
                }
            })
        })
        .collect();
    let n = scores.len();
    // The empirical coverage curve: each observation enters at its own nominal coverage
    // erf(s/√2), so the curve is a step function that rises by 1/n there.
    let mut entries: Vec<f64> = scores
        .iter()
        .filter(|s| s.is_finite())
        .map(|&s| 100.0 * error_function(s / std::f64::consts::SQRT_2))
        .collect();
    entries.sort_by(f64::total_cmp);
    let mut curve: Vec<[f64; 2]> = Vec::with_capacity(2 * entries.len() + 2);
    if n > 0 {
        curve.push([0.0, 0.0]);
        for (k, &p) in entries.iter().enumerate() {
            curve.push([p, 100.0 * k as f64 / n as f64]);
            curve.push([p, 100.0 * (k + 1) as f64 / n as f64]);
        }
        curve.push([100.0, 100.0 * entries.len() as f64 / n as f64]);
    }
    // Named levels: the share of observations with s ≤ z(p), read from the same scores.
    let marked: Vec<[f64; 2]> = if n == 0 {
        Vec::new()
    } else {
        // Each named level carries its own z; ±1 standard deviation uses z = 1 exactly, so the
        // share equals the "within ±1 standard deviation" share of the surrogate notes.
        [
            (0.5, standard_normal_quantile(0.75)),
            (error_function(std::f64::consts::FRAC_1_SQRT_2), 1.0),
            (0.95, standard_normal_quantile(0.975)),
        ]
        .iter()
        .map(|&(p, z)| {
            let inside = scores.iter().filter(|&&score| score <= z).count();
            [100.0 * p, 100.0 * inside as f64 / n as f64]
        })
        .collect()
    };
    let band: Vec<[f64; 3]> = if n == 0 {
        Vec::new()
    } else {
        (0..=100)
            .map(|k| {
                let p = k as f64 / 100.0;
                let spread = 2.0 * (p * (1.0 - p) / n as f64).sqrt();
                [
                    100.0 * p,
                    100.0 * (p - spread).max(0.0),
                    100.0 * (p + spread).min(1.0),
                ]
            })
            .collect()
    };
    let panel = FigureOptions {
        // The caller's limit admitted the samples above; the drawn records (step curve, band,
        // identity line, and marks) get their own limit.
        max_points: figure
            .max_points
            .max(curve.len() + band.len() + marked.len() + 2),
        ..figure.clone()
    };
    let axes = AxesOptions {
        x_label: "nominal coverage of the central interval (%)".into(),
        y_label: "observed coverage (%)".into(),
        x_limits: Some((0.0, 100.0)),
        y_limits: Some((0.0, 100.0)),
        ..AxesOptions::default()
    };
    let series = [
        crate::Series2d {
            label: "calibrated (observed = nominal)".into(),
            points: vec![[0.0, 0.0], [100.0, 100.0]],
            color: NEUTRAL_COLOR,
            style: crate::SeriesStyle::Line(crate::CoordinateOrder::StrictlyIncreasing),
            dashed: true,
        },
        crate::Series2d {
            label: "observed coverage".into(),
            points: curve,
            color: BLUE,
            style: crate::SeriesStyle::Line(crate::CoordinateOrder::Nondecreasing),
            dashed: false,
        },
        crate::Series2d {
            // The legend states the observed shares, so no label sits on the curve.
            label: match marked.as_slice() {
                [a, b, c] => format!(
                    "nominal → observed: 50 → {} %, 68.3 (±1σ) → {} %, 95 → {} %",
                    a[1].round(),
                    b[1].round(),
                    c[1].round()
                ),
                _ => "observed share at nominal 50 %, 68.3 % (±1σ), 95 %".into(),
            },
            points: marked.clone(),
            color: BLUE,
            style: crate::SeriesStyle::Scatter,
            dashed: false,
        },
    ];
    let bands = [crate::Band2d {
        label: "sampling band if calibrated (±2 standard errors)".into(),
        values: band,
        color: NEUTRAL_COLOR,
        order: crate::CoordinateOrder::StrictlyIncreasing,
    }];
    let extras = crate::diagnostic::DiagnosticExtras {
        equal_aspect: true,
        items: "coverage levels",
        gap_marks: false,
        note: escape(&format!(
            "Gaussian central intervals of {n} predictions; band approximate and pointwise; below the band: undercoverage, above: overcoverage; causes include bias, interval width, and non-Gaussian errors"
        )),
        // The footer counts observations, the data of this view, instead of drawn coverage levels.
        count_note: crate::frame::CountNote::Known(if observed.len() > n {
            crate::frame::count_note("observations", n, observed.len() - n)
        } else {
            String::new()
        }),
        ..crate::diagnostic::DiagnosticExtras::default()
    };
    let mut plot =
        crate::diagnostic::diagnostic_layout(&series, &bands, &[], &panel, &axes, &extras)?;
    plot.plotted = n;
    plot.skipped = observed.len() - n;
    Ok(plot)
}
