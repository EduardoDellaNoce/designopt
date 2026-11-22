// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Progress frames of a one-variable Bayesian optimization: the surrogate prediction above, the
//! acquisition of the previous model below.
//!
//! Behavior: [`bayesian_frame_svg`] draws one frame from a [`BayesianFrame`] that the caller
//! fills from a retained run: the design grid, the surrogate mean and standard deviation on it,
//! the objective curve, the earlier and the new designs, and the acquisition values. The upper
//! panel shades the band `mean ± 1.96 standard deviations` and draws the objective (dark dashed),
//! the mean (blue), the earlier designs (dark circles), and the new designs (yellow diamonds). The
//! lower panel, on the same design axis, draws the acquisition (purple), a dotted line at each new
//! design, and notes for the initial frame and for an acquisition that is zero to rounding. The
//! layout is the DesignOptPy `plot_bayesian_progress_1d` frame.
//!
//! Theory: the previous model chose the new design, so the acquisition panel shows the
//! acquisition of the previous model, while the upper panel shows the model updated with the new
//! observation. The band is the central 95 % interval of a Gaussian prediction; it shows the
//! predictive spread of the model, not a calibrated probability. Far below the objective scale,
//! an expected improvement is rounding noise of the tail of the normal distribution; drawn to its
//! own scale it would look like structure. A value at most `1e-12` times the scale of the zero
//! test (the objective range) is therefore shown as numerically zero, with a note, instead of as
//! a curve.

use crate::frame::{Canvas, Decor, Handle, LegendEntry, Shape, marker_svg, marker_with_edge};
use crate::style::{
    BACKGROUND, BACKGROUND_COLOR, FONT_FAMILY, MUTED_TEXT, NEUTRAL_COLOR, TEXT, hex, item_color,
};
use crate::{Axis, PlotOptions, Result, SvgPlot, escape, invalid, invalid_xml_character};
use std::fmt::Write;

/// Number of standard deviations on each side of the mean of the 95 % band.
const BAND_FACTOR: f64 = 1.96;
/// An acquisition at most this fraction of the zero-test scale counts as zero (DesignOptPy
/// `NUMERICALLY_ZERO_EI`).
const NUMERICALLY_ZERO: f64 = 1e-12;
/// Legend text of the band.
const BAND_LABEL: &str = "95 % interval, mean ± 1.96 σ";
/// Legend text of the new designs.
const NEW_LABEL: &str = "new design";
/// Lines reserved for the acquisition panel title in every frame: the two lines of an iteration
/// frame. The initial frame uses one of them.
const TITLE_LINES: usize = 2;

/// Legend switch of the Bayesian progress frames. Size, title, and item budget come from
/// `PlotOptions`.
#[derive(Debug, Clone)]
pub struct BayesianFigureOptions {
    /// True lists the entries of the prediction panel above it: band, objective, mean, earlier
    /// designs, and new designs.
    pub include_legend: bool,
}

impl Default for BayesianFigureOptions {
    /// Return the DesignOptPy default: with legend.
    fn default() -> Self {
        Self {
            include_legend: true,
        }
    }
}

/// One named curve over the design axis.
#[derive(Debug, Clone)]
pub struct BayesianCurve {
    /// Legend text, such as `objective (true)`.
    pub label: String,
    /// Points `[design, value]` in drawing order; a nonfinite point breaks the line and is counted
    /// as omitted.
    pub points: Vec<[f64; 2]>,
}

/// The numerically-zero test of an acquisition: values at most `1e-12 * scale` count as zero.
#[derive(Debug, Clone)]
pub struct AcquisitionZeroTest {
    /// Scale of the test, finite and positive, such as the objective range on the grid.
    pub scale: f64,
    /// Name of the scale in the note, such as `objective range` or `scale`.
    pub scale_label: String,
}

/// The acquisition panel of a frame.
#[derive(Debug, Clone)]
pub struct BayesianAcquisitionPanel {
    /// Name of the acquisition, such as `expected improvement`.
    pub name: String,
    /// Abbreviation in the panel title, such as `EI`; `None` for a supplied acquisition, whose
    /// panel title reads `acquisition: supplied function of the previous model`.
    pub abbreviation: Option<String>,
    /// `None` for the initial frame, which has no acquisition; otherwise one finite, nonnegative
    /// value per design grid point.
    pub values: Option<Vec<f64>>,
    /// The numerically-zero test, or `None` for no test.
    pub zero_test: Option<AcquisitionZeroTest>,
}

impl BayesianAcquisitionPanel {
    /// Return whether the panel shows the numerically-zero note instead of the curve: values and
    /// a zero test are present, and the largest value is at most `1e-12` times the test scale.
    pub fn is_numerically_zero(&self) -> bool {
        match (&self.values, &self.zero_test) {
            (Some(values), Some(test)) => {
                values.iter().copied().fold(0.0, f64::max) <= NUMERICALLY_ZERO * test.scale
            }
            _ => false,
        }
    }

    /// Return the upper limit of the acquisition axis (the lower limit is 0): 1 for the initial
    /// frame and for a numerically zero acquisition, otherwise 1.05 times the largest value, or 1
    /// when that is 0.
    pub fn upper_limit(&self) -> f64 {
        match &self.values {
            Some(values) if !self.is_numerically_zero() => {
                let top = 1.05 * values.iter().copied().fold(0.0, f64::max);
                if top > 0.0 { top } else { 1.0 }
            }
            _ => 1.0,
        }
    }
}

/// One Bayesian progress frame: model prediction above, acquisition below.
#[derive(Debug, Clone)]
pub struct BayesianFrame {
    /// Figure title, such as `Bayesian optimization, iteration 3`.
    pub title: String,
    /// Design grid: at least two finite, strictly increasing values.
    pub design: Vec<f64>,
    /// Surrogate mean at each grid point, finite.
    pub mean: Vec<f64>,
    /// Surrogate standard deviation at each grid point, finite and nonnegative. The band edges
    /// `mean ± 1.96 standard_deviation` must also be finite: `|mean| + 1.96 standard_deviation`
    /// stays below the largest `f64` (about `1.8e308`).
    pub standard_deviation: Vec<f64>,
    /// Legend text of the mean, such as `surrogate mean (updated)`.
    pub mean_label: String,
    /// Objective curve, or `None` for no curve.
    pub objective_curve: Option<BayesianCurve>,
    /// Earlier evaluated designs `[design, objective]`; nonfinite pairs are omitted and counted.
    pub earlier_designs: Vec<[f64; 2]>,
    /// Legend text of the earlier designs, such as `earlier design`.
    pub earlier_label: String,
    /// Designs evaluated in this iteration `[design, objective]`; empty in the initial frame or
    /// when the iteration found no candidate.
    pub new_designs: Vec<[f64; 2]>,
    /// The acquisition panel.
    pub acquisition: BayesianAcquisitionPanel,
}

impl BayesianFrame {
    /// Return the lower and upper edges of the 95 % band: `mean ∓ 1.96 standard_deviation`,
    /// one value per grid point. An edge is infinite where `|mean| + 1.96 standard_deviation`
    /// exceeds the largest `f64` (about `1.8e308`); [`bayesian_frame_svg`] rejects such a frame.
    pub fn interval_95(&self) -> (Vec<f64>, Vec<f64>) {
        self.mean
            .iter()
            .zip(&self.standard_deviation)
            .map(|(m, s)| (m - BAND_FACTOR * s, m + BAND_FACTOR * s))
            .unzip()
    }
}

/// Check that a label is at most 4096 bytes of valid XML text.
fn label_ok(text: &str) -> bool {
    text.len() <= 4096 && !text.chars().any(invalid_xml_character)
}

/// Append a polyline path in screen coordinates, broken at nonfinite points.
fn polyline(path: &mut String, canvas: &Canvas, points: impl Iterator<Item = [f64; 2]>) {
    let mut open = false;
    for [x, y] in points {
        if !(x.is_finite() && y.is_finite()) {
            open = false;
            continue;
        }
        let (px, py) = canvas.point(x, y);
        write!(path, "{}{px:.2},{py:.2}", if open { "L" } else { "M" }).unwrap();
        open = true;
    }
}

/// Draw one Bayesian progress frame as an SVG figure.
///
/// Inputs: the frame, the legend switch, and `plot`. `plot.width` by `plot.height` is the
/// prediction panel; the acquisition panel below it has the same width and `1.6 / 3` of the
/// height (at least 160 pixels), the height ratio of DesignOptPy. Between them, a band of two
/// text lines holds the acquisition panel title in every frame, so the initial frame and the
/// iteration frames of one `plot` have one size. Both panels share one left edge
/// (18 % of the width, at least 90 pixels) and the design limits `[design[0], design[last]]`.
/// The vertical range of the prediction panel covers the band, the mean, and the drawn
/// objective-curve points and designs; an omitted point does not change it.
/// `plot.title`, when not empty, replaces `frame.title`. `plot.max_points` bounds the grid points
/// plus the objective-curve points plus the designs. `plot.x_label`, `plot.y_label`,
/// `plot.x_limits`, `plot.y_limits`, `plot.color_label`, and `plot.equal_aspect` are not used:
/// the frame names and limits its own axes. The text sizes and the interpreter of `plot` apply:
/// the acquisition title lines and notes are 13/12 of `plot.text_font_size` (13 pixels by
/// default), and the vertical labels take `plot.label_font_size`.
///
/// Output: the figure. The legend (with `include_legend`) lists the prediction panel only, in the
/// DesignOptPy order: `95 % interval, mean ± 1.96 σ`, the objective label, `mean_label`,
/// `earlier_label`, and `new design` (left out without new designs). An empty objective label,
/// `mean_label`, or `earlier_label` gives no legend entry; the curve or designs stay drawn. The
/// vertical labels are
/// `objective` and the acquisition name with its last space as a line break (`expected` /
/// `improvement`); the horizontal label is `x1`. The acquisition panel title is `acquisition` in
/// the initial frame, otherwise `acquisition: <name> (<abbreviation>) of the previous model` (or
/// `acquisition: supplied function of the previous model`) and `dotted line: selected design`.
/// The initial frame notes `<name> is not evaluated during initialization` without vertical tick
/// labels. A numerically zero acquisition notes `<name> numerically zero on the whole grid` /
/// `(largest <v>, <scale_label> <s>);` / `the search still returns its candidate with the largest
/// value` on the axis range `[0, 1]` without vertical tick labels (numbers with three significant
/// digits). Otherwise a purple filled curve on `[0, upper_limit()]`. `plotted` counts the finite
/// grid points, objective-curve points, and designs; `skipped` the nonfinite objective-curve
/// points and designs.
///
/// Errors: `InvalidInput` for invalid `plot` options; a grid that is not at least two finite,
/// strictly increasing values; means, deviations, or acquisition values not aligned with the grid,
/// nonfinite, or negative (deviations and acquisition values); a band edge
/// `mean ± 1.96 standard_deviation` that overflows to an infinity; a zero-test scale that is not
/// finite and positive; labels longer than 4096 bytes or with invalid XML characters; more points than
/// `plot.max_points`; and a figure too small for its title, legend, and axes.
pub fn bayesian_frame_svg(
    frame: &BayesianFrame,
    options: &BayesianFigureOptions,
    plot: &PlotOptions,
) -> Result<SvgPlot> {
    plot.validate()?;
    let text = plot.text();
    // The acquisition title lines and notes: 13 pixels beside the 12-pixel general text.
    let note_size = text.text * 13.0 / 12.0;
    let design = &frame.design;
    let n = design.len();
    if n < 2 || design.iter().any(|v| !v.is_finite()) || design.windows(2).any(|w| w[0] >= w[1]) {
        return Err(invalid(
            "Bayesian frames need at least two finite strictly increasing design grid points",
        ));
    }
    if frame.mean.len() != n
        || frame.standard_deviation.len() != n
        || frame.mean.iter().any(|v| !v.is_finite())
        || frame
            .standard_deviation
            .iter()
            .any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(invalid(
            "Bayesian frames need one finite mean and one finite nonnegative standard deviation per design grid point",
        ));
    }
    // Finite inputs can still give an infinite band edge: 1.96 times a deviation near the
    // largest f64 overflows. Such a band has no drawable edge, so the frame is rejected.
    let (band_low, band_high) = frame.interval_95();
    if band_low.iter().chain(&band_high).any(|v| !v.is_finite()) {
        return Err(invalid(
            "Bayesian frames need a finite 95 % band: mean ± 1.96 standard deviations overflows at a design grid point",
        ));
    }
    let acquisition = &frame.acquisition;
    if acquisition
        .values
        .as_ref()
        .is_some_and(|v| v.len() != n || v.iter().any(|x| !x.is_finite() || *x < 0.0))
    {
        return Err(invalid(
            "acquisition values need one finite nonnegative value per design grid point",
        ));
    }
    if acquisition
        .zero_test
        .as_ref()
        .is_some_and(|t| !(t.scale.is_finite() && t.scale > 0.0) || !label_ok(&t.scale_label))
    {
        return Err(invalid(
            "the zero-test scale of an acquisition must be finite and positive",
        ));
    }
    if ![
        &frame.title,
        &frame.mean_label,
        &frame.earlier_label,
        &acquisition.name,
    ]
    .into_iter()
    .chain(acquisition.abbreviation.as_ref())
    .chain(frame.objective_curve.as_ref().map(|c| &c.label))
    .all(|text| label_ok(text))
    {
        return Err(invalid(
            "Bayesian frame labels exceed 4096 bytes or contain invalid XML characters",
        ));
    }
    let curve_points = frame.objective_curve.as_ref().map_or(0, |c| c.points.len());
    let items = n + curve_points + frame.earlier_designs.len() + frame.new_designs.len();
    if items > plot.max_points {
        return Err(invalid(&format!(
            "the Bayesian frame has {items} grid points, curve points, and designs, more than plot.max_points"
        )));
    }
    let x_axis = Axis {
        low: design[0],
        high: design[n - 1],
    };
    let width = plot.width as f64;
    let left = (0.18 * width).max(90.0);

    // Prediction panel: title and legend above, no horizontal tick labels (shared axis).
    let mut legend = Vec::new();
    if options.include_legend {
        legend.push(LegendEntry {
            text: escape(BAND_LABEL),
            handle: Handle::Patch {
                fill: hex(item_color(0)),
                opacity: 0.2,
                stroke: None,
            },
        });
        // The legend rule: an entry without text names nothing, so it gets no key.
        if let Some(curve) = frame
            .objective_curve
            .as_ref()
            .filter(|c| !c.label.is_empty())
        {
            legend.push(LegendEntry {
                text: escape(&curve.label),
                handle: Handle::Line {
                    color: NEUTRAL_COLOR,
                    width: 1.7,
                    dash: Some("5 3"),
                    marker: None,
                },
            });
        }
        if !frame.mean_label.is_empty() {
            legend.push(LegendEntry {
                text: escape(&frame.mean_label),
                handle: Handle::Line {
                    color: item_color(0),
                    width: 2.4,
                    dash: None,
                    marker: None,
                },
            });
        }
        if !frame.earlier_label.is_empty() {
            legend.push(LegendEntry {
                text: escape(&frame.earlier_label),
                handle: Handle::Marker {
                    color: NEUTRAL_COLOR,
                    shape: Shape::Circle,
                },
            });
        }
        if !frame.new_designs.is_empty() {
            legend.push(LegendEntry {
                text: escape(NEW_LABEL),
                handle: Handle::Marker {
                    color: item_color(2),
                    shape: Shape::Diamond,
                },
            });
        }
    }
    // Only drawn points set the vertical range: a curve point or a design with a nonfinite
    // coordinate is omitted from the figure, so its other coordinate must not stretch the axis.
    let drawn = |p: &&[f64; 2]| p[0].is_finite() && p[1].is_finite();
    let y_values = band_low
        .iter()
        .chain(&band_high)
        .chain(&frame.mean)
        .copied()
        .chain(
            frame
                .objective_curve
                .iter()
                .flat_map(|c| c.points.iter().filter(drawn).map(|p| p[1])),
        )
        .chain(
            frame
                .earlier_designs
                .iter()
                .chain(&frame.new_designs)
                .filter(drawn)
                .map(|p| p[1]),
        );
    let upper_options = PlotOptions {
        title: if plot.title.is_empty() {
            frame.title.clone()
        } else {
            plot.title.clone()
        },
        x_label: String::new(),
        y_label: String::new(),
        width: plot.width,
        height: plot.height,
        x_limits: Some((x_axis.low, x_axis.high)),
        y_limits: None,
        max_points: plot.max_points,
        color_label: String::new(),
        equal_aspect: Some(false),
        // The panels draw linear axes; the canvas rejects another scale of `plot`.
        x_scale: plot.x_scale,
        y_scale: plot.y_scale,
        text_font_size: plot.text_font_size,
        axes_font_size: plot.axes_font_size,
        label_font_size: plot.label_font_size,
        title_font_size: plot.title_font_size,
        legend_font_size: plot.legend_font_size,
        interpreter: plot.interpreter,
    };
    let upper_decor = Decor {
        legend,
        x_tick_labels: false,
        left_margin: Some(left),
        items: "points",
        ..Decor::default()
    };
    let mut upper = Canvas::new(
        &upper_options,
        x_axis,
        Axis::from_values(y_values, None),
        &upper_decor,
    )?;
    let (mut plotted, mut skipped) = (n, 0usize);
    let mut band = String::new();
    polyline(
        &mut band,
        &upper,
        design.iter().zip(&band_low).map(|(&x, &y)| [x, y]),
    );
    for (&x, &y) in design.iter().zip(&band_high).rev() {
        let (px, py) = upper.point(x, y);
        write!(band, "L{px:.2},{py:.2}").unwrap();
    }
    write!(
        upper.svg,
        "<path class=\"band\" d=\"{band}Z\" fill=\"{}\" fill-opacity=\"0.2\" stroke=\"none\"/>",
        hex(item_color(0))
    )
    .unwrap();
    if let Some(curve) = &frame.objective_curve {
        let finite = curve
            .points
            .iter()
            .filter(|p| p[0].is_finite() && p[1].is_finite())
            .count();
        plotted += finite;
        skipped += curve.points.len() - finite;
        let mut path = String::new();
        polyline(&mut path, &upper, curve.points.iter().copied());
        write!(
            upper.svg,
            "<path class=\"objective\" d=\"{path}\" stroke=\"{}\" stroke-width=\"1.7\" stroke-dasharray=\"5 3\" fill=\"none\"/>",
            hex(NEUTRAL_COLOR)
        )
        .unwrap();
    }
    let mut path = String::new();
    polyline(
        &mut path,
        &upper,
        design.iter().zip(&frame.mean).map(|(&x, &y)| [x, y]),
    );
    write!(
        upper.svg,
        "<path class=\"mean\" d=\"{path}\" stroke=\"{}\" stroke-width=\"2.4\" fill=\"none\" stroke-linejoin=\"round\"/>",
        hex(item_color(0))
    )
    .unwrap();
    for (designs, class, new) in [
        (&frame.earlier_designs, "earlier-designs", false),
        (&frame.new_designs, "new-designs", true),
    ] {
        write!(upper.svg, "<g class=\"{class}\">").unwrap();
        for p in designs.iter() {
            if !(p[0].is_finite() && p[1].is_finite()) {
                skipped += 1;
                continue;
            }
            plotted += 1;
            let (x, y) = upper.point(p[0], p[1]);
            if new {
                marker_svg(
                    &mut upper.svg,
                    Shape::Diamond,
                    x,
                    y,
                    5.0,
                    item_color(2),
                    1.0,
                );
            } else {
                marker_with_edge(
                    &mut upper.svg,
                    Shape::Circle,
                    x,
                    y,
                    4.0,
                    NEUTRAL_COLOR,
                    1.0,
                    Some(BACKGROUND_COLOR),
                );
            }
        }
        upper.svg.push_str("</g>");
    }
    let upper_box = (upper.top, upper.height);
    let upper_height = upper.figure_height;
    let upper_body = upper.finish_with_note("", 0, 0).svg;

    // Acquisition panel: title lines above it, the curve or a note inside it.
    let zero = acquisition.is_numerically_zero();
    let curve = acquisition.values.as_ref().filter(|_| !zero);
    let lower_options = PlotOptions {
        title: String::new(),
        x_label: "x1".into(),
        y_label: String::new(),
        width: plot.width,
        height: (plot.height as f64 * 1.6 / 3.0).round().max(160.0) as u32,
        x_limits: Some((x_axis.low, x_axis.high)),
        y_limits: Some((0.0, acquisition.upper_limit())),
        max_points: plot.max_points,
        color_label: String::new(),
        equal_aspect: Some(false),
        // The panels draw linear axes; the canvas rejects another scale of `plot`.
        x_scale: plot.x_scale,
        y_scale: plot.y_scale,
        text_font_size: plot.text_font_size,
        axes_font_size: plot.axes_font_size,
        label_font_size: plot.label_font_size,
        title_font_size: plot.title_font_size,
        legend_font_size: plot.legend_font_size,
        interpreter: plot.interpreter,
    };
    let lower_decor = Decor {
        y_tick_labels: curve.is_some(),
        grid: acquisition.values.is_some(),
        left_margin: Some(left),
        items: "points",
        ..Decor::default()
    };
    let mut lower = Canvas::new(
        &lower_options,
        x_axis,
        Axis {
            low: 0.0,
            high: acquisition.upper_limit(),
        },
        &lower_decor,
    )?;
    if let Some(values) = curve {
        let color = hex(item_color(3));
        let mut path = String::new();
        polyline(
            &mut path,
            &lower,
            design.iter().zip(values).map(|(&x, &y)| [x, y]),
        );
        let (x0, y0) = lower.point(design[0], 0.0);
        let (x1, y1) = lower.point(design[n - 1], 0.0);
        write!(
            lower.svg,
            "<path class=\"acquisition-fill\" d=\"M{x0:.2},{y0:.2}{}L{x1:.2},{y1:.2}Z\" fill=\"{color}\" fill-opacity=\"0.18\" stroke=\"none\"/><path class=\"acquisition\" d=\"{path}\" stroke=\"{color}\" stroke-width=\"2\" fill=\"none\" stroke-linejoin=\"round\"/>",
            path.replacen('M', "L", 1)
        )
        .unwrap();
    }
    if acquisition.values.is_some() {
        // A dotted line at each selected design.
        let mut path = String::new();
        for p in frame.new_designs.iter().filter(|p| p[0].is_finite()) {
            let (x, top) = lower.point(p[0], acquisition.upper_limit());
            let (_, bottom) = lower.point(p[0], 0.0);
            write!(path, "M{x:.2},{top:.2}L{x:.2},{bottom:.2}").unwrap();
        }
        write!(
            lower.svg,
            "<path class=\"selected-design\" d=\"{path}\" stroke=\"{}\" stroke-width=\"1.33\" stroke-dasharray=\"1.3 2.2\" fill=\"none\"/>",
            hex(NEUTRAL_COLOR)
        )
        .unwrap();
    }
    let note: Vec<String> = match &acquisition.values {
        None => vec![format!(
            "{} is not evaluated during initialization",
            acquisition.name
        )],
        Some(values) if zero => {
            let test = acquisition
                .zero_test
                .as_ref()
                .expect("a numerically zero panel has a zero test");
            vec![
                format!("{} numerically zero on the whole grid", acquisition.name),
                format!(
                    "(largest {}, {} {});",
                    crate::field::number_text(values.iter().copied().fold(0.0, f64::max)),
                    test.scale_label,
                    crate::field::number_text(test.scale)
                ),
                "the search still returns its candidate with the largest value".into(),
            ]
        }
        Some(_) => Vec::new(),
    };
    if !note.is_empty() {
        let center = lower.left + lower.width / 2.0;
        let middle = lower.top + lower.height / 2.0;
        let line = note_size + 4.0;
        let box_width = note
            .iter()
            .map(|t| crate::frame::text_width(&escape(t), note_size))
            .fold(0.0, f64::max)
            + 8.0;
        let box_height = line * note.len() as f64 + 4.0;
        write!(
            lower.svg,
            "<g class=\"acquisition-note\"><rect x=\"{:.2}\" y=\"{:.2}\" width=\"{box_width:.2}\" height=\"{box_height:.2}\" fill=\"{BACKGROUND}\"/>",
            center - box_width / 2.0,
            middle - box_height / 2.0
        )
        .unwrap();
        for (i, text) in note.iter().enumerate() {
            write!(
                lower.svg,
                "<text x=\"{center:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"{note_size}\" fill=\"{}\">{}</text>",
                middle - box_height / 2.0 + 2.0 + line * (i as f64 + 0.8),
                hex(NEUTRAL_COLOR),
                escape(text)
            )
            .unwrap();
        }
        lower.svg.push_str("</g>");
    }
    let lower_box = (lower.top, lower.height);
    let lower_height = lower.figure_height;
    let lower_body = lower.finish_with_note("", 0, 0).svg;

    // Compose: prediction panel, acquisition title lines, acquisition panel, count note.
    let title_lines: Vec<String> = if acquisition.values.is_none() {
        vec!["acquisition".into()]
    } else {
        vec![
            match &acquisition.abbreviation {
                Some(abbreviation) => format!(
                    "acquisition: {} ({abbreviation}) of the previous model",
                    acquisition.name
                ),
                None => "acquisition: supplied function of the previous model".into(),
            },
            "dotted line: selected design".into(),
        ]
    };
    // Every frame reserves the two lines of an iteration title, so the initial frame and the
    // iteration frames of one run have one size and the acquisition panel keeps its place. A
    // one-line title takes the line next to the acquisition panel.
    let title_band = 6.0 + (note_size + 4.0) * TITLE_LINES as f64;
    let first_title_line = TITLE_LINES - title_lines.len();
    let lower_top = upper_height + title_band;
    let height = (lower_top + lower_height + 4.0).round();
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{height}\" viewBox=\"0 0 {w} {height}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/><g font-family=\"{FONT_FAMILY}\" font-size=\"{}\" fill=\"{TEXT}\">",
        escape(&upper_options.title),
        text.axes,
        w = plot.width,
    );
    let body = |document: &str| -> Result<String> {
        let start = document
            .find('>')
            .ok_or_else(|| invalid("panel has no SVG root"))?;
        Ok(document[start + 1..document.len() - 6].to_string())
    };
    crate::panels::nest(
        &mut svg,
        &body(&upper_body)?,
        0,
        0.0,
        0.0,
        (plot.width, upper_height as u32),
        (plot.width, upper_height as u32),
    );
    for (i, line) in title_lines.iter().enumerate() {
        write!(
            svg,
            "<text x=\"{left:.2}\" y=\"{:.2}\" font-size=\"{note_size}\">{}</text>",
            upper_height + 4.0 + (note_size + 4.0) * ((first_title_line + i) as f64 + 0.8),
            escape(line)
        )
        .unwrap();
    }
    crate::panels::nest(
        &mut svg,
        &body(&lower_body)?,
        1,
        0.0,
        lower_top,
        (plot.width, lower_height as u32),
        (plot.width, lower_height as u32),
    );
    // Vertical labels at one distance from the shared left edge, so they line up and keep clear
    // of the tick labels.
    let label_x = (left - 75.0).max(18.0);
    let acquisition_label = match acquisition.name.rfind(' ') {
        Some(space) => vec![
            acquisition.name[..space].to_string(),
            acquisition.name[space + 1..].to_string(),
        ],
        None => vec![acquisition.name.clone()],
    };
    for (lines, (top, data_height), offset) in [
        (vec!["objective".to_string()], upper_box, 0.0),
        (acquisition_label, lower_box, lower_top),
    ] {
        let count = lines.len() as f64;
        for (i, line) in lines.iter().enumerate() {
            write!(
                svg,
                "<text transform=\"translate({:.2},{:.2}) rotate(-90)\" text-anchor=\"middle\" font-size=\"{}\">{}</text>",
                label_x + (i as f64 - (count - 1.0) / 2.0) * (text.label + 2.0),
                offset + top + data_height / 2.0,
                text.label,
                escape(line)
            )
            .unwrap();
        }
    }
    write!(
        svg,
        "<text x=\"8\" y=\"{:.1}\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{}</text></g></svg>",
        height - 7.0,
        text.text,
        crate::frame::count_note("curve points and designs", plotted, skipped)
    )
    .unwrap();
    Ok(SvgPlot {
        svg,
        plotted,
        skipped,
    })
}
