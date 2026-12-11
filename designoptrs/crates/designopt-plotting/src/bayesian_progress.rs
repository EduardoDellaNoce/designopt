// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Progress frames and the scalar history of a Bayesian optimization run.

use crate::frame::{Canvas, Decor, Handle, LegendEntry, Shape, marker_svg, marker_with_edge};
use crate::style::{
    BACKGROUND, BACKGROUND_COLOR, FONT_FAMILY, MUTED_TEXT, NEUTRAL_COLOR, TEXT, hex, item_color,
};
use crate::{
    AxesOptions, Axis, AxisScale, FigureOptions, FigureText, Result, SvgPlot, escape, invalid,
    invalid_xml_character,
};
use std::fmt::Write;

/// Number of standard deviations on each side of the mean of the 95 % band.
const BAND_FACTOR: f64 = 1.96;
/// An acquisition at most this fraction of the zero-test scale counts as zero.
const NUMERICALLY_ZERO: f64 = 1e-12;
/// Legend text of the band.
const BAND_LABEL: &str = "95 % interval, mean ±1.96 σ";
/// Legend text of the new designs.
const NEW_LABEL: &str = "new design";
/// Face opacity of a new-design diamond and its key, so an earlier design under it shows.
const NEW_OPACITY: f64 = 0.3;
/// Lines reserved for the acquisition panel title in every frame: the two lines of an iteration
/// frame. The initial frame uses one of them.
const TITLE_LINES: usize = 2;

/// Height in pixels of the empty band above the lower panel of a stack that the title band
/// overlaps. A panel without title or legend has a 26-pixel band above its data area; 12 pixels
/// of it stay, about one text line between the title lines and the data area. The lower panel
/// is this much taller, so the figure keeps its size. A lower panel that writes a ×10^k factor
/// above its data area keeps the whole band for the factor and is drawn without the extra
/// height, so the figure keeps its size too.
const LOWER_BAND_OVERLAP: f64 = 14.0;

/// Start of the ×10^k factor text that tick labels share (see [`crate::frame`]).
const AXIS_FACTOR: &str = "×10<tspan";

/// Multiplication sign of the score texts (U+00D7).
const TIMES: &str = "\u{d7}";
/// Second title line of a frame whose score uses the feasibility models.
const MODELED_SECOND_LINE: &str = "of the previous models; dotted line: selected design";

/// Name the score that a frame panel or a history record holds.
///
/// Under modeled feasibility, the stored score of an iteration is not the plain acquisition: it is
/// the acquisition weighted by the modeled probability of feasibility (PF), or PF alone before a
/// feasible observation exists. The views then name the plotted score by its kind. The variants
/// mirror `designopt_point::bayesian::BayesianAcquisitionKind` one to one; this crate does not
/// depend on `designopt-point`, so it keeps its own enum.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum BayesianScoreKind {
    /// The plain acquisition (`"acquisition"`); the views use the plain acquisition texts.
    /// Default.
    #[default]
    Acquisition,
    /// The acquisition times the probability of feasibility (`"feasibility_weighted"`).
    FeasibilityWeighted,
    /// The probability of feasibility alone, before a feasible observation exists (`"feasibility"`).
    Feasibility,
}

impl BayesianScoreKind {
    /// Every kind in the order of the history view: acquisition, feasibility weighted, feasibility.
    pub const ALL: [Self; 3] = [
        Self::Acquisition,
        Self::FeasibilityWeighted,
        Self::Feasibility,
    ];

    /// Return the exact interface name: `acquisition`, `feasibility_weighted`, or `feasibility`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Acquisition => "acquisition",
            Self::FeasibilityWeighted => "feasibility_weighted",
            Self::Feasibility => "feasibility",
        }
    }

    /// Parse a name under the rule of [`designopt_core::choice_names`], or return `None` for
    /// another name.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|kind| designopt_core::choice_names::choice_name_matches(name, kind.as_str()))
    }

    /// Return the history marker of this kind: circle, diamond, or square.
    fn history_shape(self) -> Shape {
        match self {
            Self::Acquisition => Shape::Circle,
            Self::FeasibilityWeighted => Shape::Diamond,
            Self::Feasibility => Shape::Square,
        }
    }

    /// Return the plural marker name of this kind in the history panel title.
    fn mark_name(self) -> &'static str {
        match self {
            Self::Acquisition => "circles",
            Self::FeasibilityWeighted => "diamonds",
            Self::Feasibility => "squares",
        }
    }

    /// Return the score name of this kind in the history panel title.
    fn score_name(self) -> String {
        match self {
            Self::Acquisition => "acquisition".into(),
            Self::FeasibilityWeighted => format!("acquisition {TIMES} PF"),
            Self::Feasibility => "PF alone".into(),
        }
    }

    /// Return the history legend label of this kind.
    fn legend_label(self) -> String {
        match self {
            Self::Acquisition => "largest acquisition value".into(),
            Self::FeasibilityWeighted => format!("largest acquisition {TIMES} PF"),
            Self::Feasibility => "largest PF (none feasible yet)".into(),
        }
    }
}
designopt_core::assert_choice_names!(BayesianScoreKind);

/// Legend switch of the Bayesian progress frames. Size, title, and item budget come from
/// [`FigureOptions`].
#[derive(Debug, Clone)]
pub struct BayesianFigureOptions {
    /// True lists the entries of the upper panel above it (frame), or the line entries above the
    /// upper panel (history). Default: `true`.
    pub include_legend: bool,
}

impl Default for BayesianFigureOptions {
    /// Return the defaults that the field docs state.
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
    /// The numerically-zero test, or `None` for no test. For `FeasibilityWeighted` it is the test of
    /// the acquisition (the objective scale still applies, because `EI * PF <= EI`); for `Feasibility`
    /// the converter sets the scale 1 with the scale label `scale`.
    pub zero_test: Option<AcquisitionZeroTest>,
    /// Score of the panel values. The kinds other than `Acquisition` name the score with the
    /// feasibility texts of [`bayesian_frame_svg`]; `name` and `abbreviation` stay the acquisition
    /// of the run. The initial frame (no values) keeps the plain acquisition texts.
    pub acquisition_kind: BayesianScoreKind,
}

impl BayesianAcquisitionPanel {
    /// Return the vertical label lines, the two title lines, and the score name of the zero note.
    ///
    /// `Acquisition`: the name with its last space as a line break; `acquisition: <name> (<A>) of the
    /// previous model` (or `acquisition: supplied function of the previous model`) and `dotted line:
    /// selected design`; the name. `FeasibilityWeighted` with the abbreviation `A` (or `acquisition`
    /// without one): `A × PF`; `acquisition: <name> (<A>) × probability of feasibility (PF)` (or
    /// `acquisition: supplied function × probability of feasibility (PF)`) and `of the previous
    /// models; dotted line: selected design`; `A × PF`. `Feasibility`: `probability of` /
    /// `feasibility`; `acquisition: probability of feasibility (PF); no feasible observation yet`
    /// and the same second line; `probability of feasibility`.
    fn score_texts(&self) -> (Vec<String>, [String; 2], String) {
        let selected = "dotted line: selected design".to_string();
        match self.acquisition_kind {
            BayesianScoreKind::Acquisition => {
                // "expected improvement" reads "expected" above "improvement".
                let label = match self.name.rfind(' ') {
                    Some(space) => vec![
                        self.name[..space].to_string(),
                        self.name[space + 1..].to_string(),
                    ],
                    None => vec![self.name.clone()],
                };
                let first = match &self.abbreviation {
                    Some(abbreviation) => format!(
                        "acquisition: {} ({abbreviation}) of the previous model",
                        self.name
                    ),
                    None => "acquisition: supplied function of the previous model".into(),
                };
                (label, [first, selected], self.name.clone())
            }
            BayesianScoreKind::FeasibilityWeighted => {
                let short = self.abbreviation.as_deref().unwrap_or("acquisition");
                let source = match &self.abbreviation {
                    Some(abbreviation) => format!("{} ({abbreviation})", self.name),
                    None => "supplied function".into(),
                };
                let score = format!("{short} {TIMES} PF");
                (
                    vec![score.clone()],
                    [
                        format!("acquisition: {source} {TIMES} probability of feasibility (PF)"),
                        MODELED_SECOND_LINE.into(),
                    ],
                    score,
                )
            }
            BayesianScoreKind::Feasibility => (
                vec!["probability of".into(), "feasibility".into()],
                [
                    "acquisition: probability of feasibility (PF); no feasible observation yet"
                        .into(),
                    MODELED_SECOND_LINE.into(),
                ],
                "probability of feasibility".into(),
            ),
        }
    }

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

/// Draw one frame of a one-variable Bayesian optimization: the surrogate prediction above, the
/// acquisition of the previous model below.
///
/// The caller fills the [`BayesianFrame`] from a retained run;
/// `designopt_examples::bayesian_progress` converts `designopt_point::bayesian` results. The upper
/// panel shades the band `mean ± 1.96 standard deviations` and draws the objective (dark dashed),
/// the mean (blue), the earlier designs (dark circles), and the new designs (translucent yellow diamonds). The
/// lower panel, on the same design axis, draws the acquisition as a purple filled curve on
/// `[0, upper_limit()]` and a dotted line at each new design.
///
/// `figure.width` by `figure.height` is the prediction panel; the acquisition panel below it has
/// the same width and `1.6 / 3` of the height (at least 160 pixels). Between them, a band of two
/// text lines holds the acquisition panel title in every frame, so the initial frame and the
/// iteration frames of one `figure` have one size. Both panels share one left edge (18 % of the
/// width, at least 90 pixels) and the design limits `[design[0], design[last]]`. The vertical range
/// of the prediction panel covers the band, the mean, and the drawn objective-curve points and
/// designs; an omitted point does not change it. `figure.title`, when not empty, replaces
/// `frame.title`. `figure.max_points` bounds the grid points plus the objective-curve points plus
/// the designs. The frame names, limits, and scales its own axes. The acquisition title lines and
/// notes are 13/12 of `figure.text_font_size` (13 pixels by default), and the vertical labels take
/// `figure.label_font_size`.
///
/// The legend (with `include_legend`) lists the prediction panel only: `mean_label`,
/// `earlier_label`, `new design` (left out without new designs), `95 % interval, mean ±1.96 σ`,
/// and the objective label. An empty objective label, `mean_label`, or `earlier_label` gives no
/// legend entry; the curve or designs stay drawn. The vertical labels are `objective` and the
/// acquisition name with its last space as a line break (`expected` / `improvement`); the
/// horizontal label is `$x_{1}$`. The acquisition panel title is `acquisition` in the initial frame,
/// otherwise `acquisition: <name> (<abbreviation>) of the previous model` (or `acquisition:
/// supplied function of the previous model`) and `dotted line: selected design`. The initial frame
/// notes `<name> is not evaluated during initialization` without vertical tick labels.
///
/// A panel with another [`BayesianScoreKind`] than `Acquisition` names its score instead.
/// `FeasibilityWeighted` gives the vertical label `A × PF` (`A` the abbreviation, or
/// `acquisition`), the title `acquisition: <name> (<A>) × probability of feasibility (PF)` (or
/// `acquisition: supplied function × probability of feasibility (PF)`) and `of the previous
/// models; dotted line: selected design`, and the zero-note name `A × PF`. `Feasibility` gives
/// `probability of` / `feasibility`, `acquisition: probability of feasibility (PF); no feasible
/// observation yet` with the same second line, and `probability of feasibility`. A numerically
/// zero acquisition ([`BayesianAcquisitionPanel::is_numerically_zero`]) notes `largest <name>` /
/// `on the grid: <v>, numerically zero` / `(<scale_label> <s>);` / `the search still selects` /
/// `a highest-scoring candidate` on the axis range `[0, 1]` without vertical tick labels (numbers with
/// three significant digits). The note stands in the widest gap between
/// the selected-design lines and the panel edges.
///
/// `plotted` counts the finite grid points, objective-curve points, and designs; `skipped` the
/// nonfinite objective-curve points and designs.
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for:
/// - invalid `figure` options;
/// - a grid that is not at least two finite, strictly increasing values;
/// - means, deviations, or acquisition values not aligned with the grid, nonfinite, or negative
///   (deviations and acquisition values);
/// - a band edge `mean ± 1.96 standard_deviation` that overflows to an infinity;
/// - a zero-test scale that is not finite and positive;
/// - labels longer than 4096 bytes or with invalid XML characters;
/// - more points than `figure.max_points`, or a figure too small for its title, legend, and axes.
///
/// # Notes
///
/// The previous model chose the new design, so the lower panel shows the acquisition of the
/// previous model, while the upper panel shows the model updated with the new observation. The
/// band is the central 95 % interval of a Gaussian prediction; it shows the predictive spread of
/// the model, not a calibrated probability. Far below the objective scale, an expected
/// improvement is rounding noise of the tail of the normal distribution; drawn to its own scale it
/// would look like structure. A value at most `1e-12` times the zero-test scale is therefore shown
/// as numerically zero, with a note, instead of as a curve.
pub fn bayesian_frame_svg(
    frame: &BayesianFrame,
    options: &BayesianFigureOptions,
    figure: &FigureOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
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
    if items > figure.max_points {
        return Err(invalid(&format!(
            "the Bayesian frame has {items} grid points, curve points, and designs, more than figure.max_points"
        )));
    }
    let x_axis = Axis {
        low: design[0],
        high: design[n - 1],
    };
    let width = figure.width as f64;
    let left = (0.18 * width).max(90.0);

    // Prediction panel: title and legend above, no horizontal tick labels (shared axis).
    let mut legend = Vec::new();
    if options.include_legend {
        // Order, as in DesignOptPy: the model (mean), the designs, then the band and the
        // objective. The legend rule: an entry without text names nothing, so it gets no key.
        if !frame.mean_label.is_empty() {
            legend.push(LegendEntry {
                text: figure.text().markup(&frame.mean_label),
                handle: Handle::Line {
                    color: item_color(0),
                    width: 2.4,
                    dash: None,
                    marker: None,
                    open: false,
                },
            });
        }
        if !frame.earlier_label.is_empty() {
            legend.push(LegendEntry {
                text: figure.text().markup(&frame.earlier_label),
                handle: Handle::Marker {
                    color: NEUTRAL_COLOR,
                    shape: Shape::Circle,
                },
            });
        }
        if !frame.new_designs.is_empty() {
            legend.push(LegendEntry {
                text: escape(NEW_LABEL),
                // The face opacity and the edge of the drawn diamond.
                handle: Handle::TintedMarker {
                    color: item_color(2),
                    opacity: NEW_OPACITY,
                    edge: NEUTRAL_COLOR,
                    shape: Shape::Diamond,
                },
            });
        }
        legend.push(LegendEntry {
            text: escape(BAND_LABEL),
            handle: Handle::Patch {
                fill: hex(item_color(0)),
                opacity: 0.2,
                stroke: None,
            },
        });
        if let Some(curve) = frame
            .objective_curve
            .as_ref()
            .filter(|c| !c.label.is_empty())
        {
            legend.push(LegendEntry {
                text: figure.text().markup(&curve.label),
                handle: Handle::Line {
                    color: NEUTRAL_COLOR,
                    width: 1.7,
                    dash: Some("5 3"),
                    marker: None,
                    open: false,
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
    let upper_options = FigureOptions {
        title: if figure.title.is_empty() {
            frame.title.clone()
        } else {
            figure.title.clone()
        },
        ..figure.clone()
    };
    let upper_axes = AxesOptions {
        x_label: String::new(),
        y_label: String::new(),
        x_limits: Some((x_axis.low, x_axis.high)),
        y_limits: None,
        x_scale: AxisScale::Linear,
        y_scale: AxisScale::Linear,
        equal_aspect: Some(false),
        legend_columns: None,
    };
    let upper_decor = Decor {
        legend,
        x_tick_labels: false,
        left_margin: Some(left),
        items: "points",
        center_over_data: true,
        ..Decor::default()
    };
    let mut upper = Canvas::new(
        &upper_options,
        &upper_axes,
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
                // A light tint with a dark edge, about twice the diameter of an earlier-design
                // circle: an earlier design at nearly the same place shows inside the diamond with
                // its white edge.
                let half = 8.5;
                write!(
                    upper.svg,
                    "<path d=\"M{x:.2},{:.2}L{:.2},{y:.2}L{x:.2},{:.2}L{:.2},{y:.2}Z\" fill=\"{}\" fill-opacity=\"{NEW_OPACITY}\" stroke=\"{}\" stroke-width=\"1.0\"/>",
                    y - half,
                    x + half,
                    y + half,
                    x - half,
                    hex(item_color(2)),
                    hex(NEUTRAL_COLOR)
                )
                .unwrap();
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
    let upper = Panel::new(upper, vec!["objective".into()]);

    // Acquisition panel: title lines above it, the curve or a note inside it.
    let zero = acquisition.is_numerically_zero();
    let curve = acquisition.values.as_ref().filter(|_| !zero);
    // The stack overlaps part of the empty band above the lower panel (`LOWER_BAND_OVERLAP`),
    // so the panel is that much taller and the figure keeps its size.
    let lower_options = FigureOptions {
        title: String::new(),
        height: (figure.height as f64 * 1.6 / 3.0).round().max(160.0) as u32
            + LOWER_BAND_OVERLAP as u32,
        ..figure.clone()
    };
    let lower_axes = AxesOptions {
        x_label: crate::default_name("x", 1),
        y_label: String::new(),
        x_limits: Some((x_axis.low, x_axis.high)),
        y_limits: Some((0.0, acquisition.upper_limit())),
        x_scale: AxisScale::Linear,
        y_scale: AxisScale::Linear,
        equal_aspect: Some(false),
        legend_columns: None,
    };
    let lower_decor = Decor {
        y_tick_labels: curve.is_some(),
        grid: acquisition.values.is_some(),
        left_margin: Some(left),
        items: "points",
        name: Some(crate::axes_name(&acquisition.name, &lower_axes.x_label)),
        ..Decor::default()
    };
    let acquisition_axis = Axis {
        low: 0.0,
        high: acquisition.upper_limit(),
    };
    let mut lower = Canvas::new(
        &lower_options,
        &lower_axes,
        x_axis,
        acquisition_axis,
        &lower_decor,
    )?;
    if lower.svg.contains(AXIS_FACTOR) {
        // A ×10^k factor fills the band that the stack would overlap, so the stack keeps the
        // band and the panel is drawn without the extra height: every frame keeps one size.
        let shorter = FigureOptions {
            height: lower_options.height - LOWER_BAND_OVERLAP as u32,
            ..lower_options.clone()
        };
        lower = Canvas::new(
            &shorter,
            &lower_axes,
            x_axis,
            acquisition_axis,
            &lower_decor,
        )?;
    }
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
    let selected_line = |lower: &mut Canvas| {
        // A dotted line at each selected design, above the numerically-zero note.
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
    };
    // The initial frame has no record, so it keeps the P23 texts of the acquisition.
    let (score_label, score_title, score_name) = if acquisition.values.is_some() {
        acquisition.score_texts()
    } else {
        BayesianAcquisitionPanel {
            acquisition_kind: BayesianScoreKind::Acquisition,
            ..acquisition.clone()
        }
        .score_texts()
    };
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
                format!("largest {score_name}"),
                format!(
                    "on the grid: {}, numerically zero",
                    crate::field::number_text(values.iter().copied().fold(0.0, f64::max))
                ),
                format!(
                    "({} {});",
                    test.scale_label,
                    crate::field::number_text(test.scale)
                ),
                "the search still selects".into(),
                "a highest-scoring candidate".into(),
            ]
        }
        Some(_) => Vec::new(),
    };
    if !note.is_empty() {
        // The note takes the widest gap between the selected-design lines and the panel edges,
        // so no line crosses it.
        let mut edges: Vec<f64> = frame
            .new_designs
            .iter()
            .filter(|p| p[0].is_finite())
            .map(|p| lower.point(p[0], 0.0).0)
            .filter(|x| (lower.left..=lower.left + lower.width).contains(x))
            .chain([lower.left, lower.left + lower.width])
            .collect();
        edges.sort_by(f64::total_cmp);
        let center = edges
            .windows(2)
            .max_by(|a, b| (a[1] - a[0]).total_cmp(&(b[1] - b[0])))
            .map(|gap| (gap[0] + gap[1]) / 2.0);
        centered_note(&mut lower, &note, figure.text().legend, center);
    }
    if acquisition.values.is_some() {
        selected_line(&mut lower);
    }
    let lower = Panel::new(lower, score_label);

    // Compose: prediction panel, acquisition title lines, acquisition panel, count note.
    let title_lines: Vec<String> = if acquisition.values.is_none() {
        vec!["acquisition".into()]
    } else {
        // One selected design: the title names its coordinate.
        let selected: Vec<f64> = frame
            .new_designs
            .iter()
            .map(|p| p[0])
            .filter(|x| x.is_finite())
            .collect();
        score_title
            .iter()
            .map(|line| match selected[..] {
                [x] => line.replace(
                    "dotted line: selected design",
                    &format!(
                        "dotted line: selected design, $x_{{1}}$ = {}",
                        crate::field::number_text(x)
                    ),
                ),
                _ => line.clone(),
            })
            .collect()
    };
    // Every frame reserves the two lines of an iteration title, so the initial frame and the
    // iteration frames of one run have one size and the acquisition panel keeps its place. A
    // one-line title takes the line next to the acquisition panel.
    let svg = stacked_figure(
        &upper_options.title,
        figure.width,
        figure.text(),
        left,
        upper,
        (&title_lines[..], TITLE_LINES),
        lower,
        &design_count_note(&frame.earlier_designs, &frame.new_designs, skipped),
    )?;
    Ok(SvgPlot {
        svg: crate::coordinate_band::bound_coordinates(svg),
        plotted,
        skipped,
        hidden_back_faces: 0,
    })
}

/// Return the count note of a frame: the drawn designs and the designs omitted as nonfinite,
/// followed by "; curve points omitted as nonfinite: M" when the objective curve lost points.
/// The note is empty when the frame omits nothing (see [`crate::frame::CountNote`]).
/// Inputs: the earlier and the new designs, and the total omitted count of the frame.
fn design_count_note(earlier: &[[f64; 2]], new: &[[f64; 2]], skipped: usize) -> String {
    if skipped == 0 {
        return String::new();
    }
    let designs = earlier.len() + new.len();
    let shown = earlier
        .iter()
        .chain(new)
        .filter(|p| p[0].is_finite() && p[1].is_finite())
        .count();
    let omitted_designs = designs - shown;
    let mut note = crate::frame::count_note("designs", shown, omitted_designs);
    let omitted_curve = skipped - omitted_designs;
    if omitted_curve > 0 {
        write!(note, "; curve points omitted as nonfinite: {omitted_curve}").unwrap();
    }
    note
}

/// One drawn panel of a two-panel figure.
struct Panel {
    /// The panel document, closed without a count note.
    document: String,
    /// Top and height of the data area, in panel coordinates.
    data_box: (f64, f64),
    /// Height of the panel document in pixels.
    height: f64,
    /// Lines of the vertical axis label, drawn side by side, the first line leftmost.
    label: Vec<String>,
}

impl Panel {
    /// Close a drawn panel without its own count note and keep its geometry and label.
    fn new(canvas: Canvas, label: Vec<String>) -> Self {
        let data_box = (canvas.top, canvas.height);
        let height = canvas.figure_height;
        Self {
            document: canvas.finish_with_note("", 0, 0).svg,
            data_box,
            height,
            label,
        }
    }
}

/// Return the content of a panel document without its SVG root element.
fn panel_body(document: &str) -> Result<String> {
    let start = document
        .find('>')
        .ok_or_else(|| invalid("panel has no SVG root"))?;
    Ok(document[start + 1..document.len() - 6].to_string())
}

/// Return the size in pixels of the title lines between the panels: the label size of `text`,
/// as a panel title takes it.
fn panel_title_size(text: FigureText) -> f64 {
    text.label
}

/// Join two panels of one width into one SVG figure and return its text.
///
/// Inputs: the figure title (escaped here), the width in pixels, the text sizes, the shared left
/// edge of the data areas, the upper panel, the title lines of the lower panel with the number of
/// lines that their band reserves (at least the line count; a shorter title takes the lines next
/// to the lower panel), the lower panel, and the count note of the whole figure (escaped markup).
/// Output: the upper panel, the band of title lines (at [`panel_title_size`]), the lower panel, the
/// vertical labels of both panels (at the label size) at one distance from the shared left edge
/// (so they line up and keep clear of the tick labels), and the count note at the bottom (at the
/// general size). The root group carries the tick-label size.
#[allow(
    clippy::too_many_arguments,
    reason = "The title, width, text sizes, left edge, two panels, title band, and count note are the distinct parts of one figure."
)]
fn stacked_figure(
    title: &str,
    width: u32,
    text: FigureText,
    left: f64,
    upper: Panel,
    (title_lines, band_lines): (&[String], usize),
    lower: Panel,
    count_note: &str,
) -> Result<String> {
    let note_size = panel_title_size(text);
    let title_band = 6.0 + (note_size + 4.0) * band_lines as f64;
    let first_title_line = band_lines - title_lines.len();
    // The lower panel has no title or legend, so its band above the data area is empty; the
    // stack overlaps part of it, and about one text line stays between the title lines and the
    // data area. A ×10^k factor of the tick labels fills that line, so the stack keeps it.
    let factor = lower.document.contains(AXIS_FACTOR);
    let overlap = if factor {
        0.0
    } else {
        LOWER_BAND_OVERLAP.min(lower.data_box.0)
    };
    let lower_top = upper.height + title_band - overlap;
    let height = (lower_top + lower.height + 4.0).round();
    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/><g font-family=\"{FONT_FAMILY}\" font-size=\"{}\" fill=\"{TEXT}\">",
        crate::figure_name(title, || "Bayesian optimization frame".into()),
        text.axes,
    );
    crate::panels::nest(
        &mut svg,
        &panel_body(&upper.document)?,
        0,
        0.0,
        0.0,
        (width, upper.height as u32),
        (width, upper.height as u32),
    );
    // The title lines come after the lower panel, whose background covers the overlapped band.
    crate::panels::nest(
        &mut svg,
        &panel_body(&lower.document)?,
        1,
        0.0,
        lower_top,
        (width, lower.height as u32),
        (width, lower.height as u32),
    );
    for (i, line) in title_lines.iter().enumerate() {
        write!(
            svg,
            "<text x=\"{left:.2}\" y=\"{:.2}\" font-size=\"{note_size}\">{}</text>",
            upper.height + 4.0 + (note_size + 4.0) * ((first_title_line + i) as f64 + 0.8),
            crate::label_markup(line, crate::TextInterpreter::Tex)
        )
        .unwrap();
    }
    let label_x = (left - 75.0).max(18.0);
    for (panel, offset) in [(&upper, 0.0), (&lower, lower_top)] {
        let (top, data_height) = panel.data_box;
        let count = panel.label.len() as f64;
        for (i, line) in panel.label.iter().enumerate() {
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
        "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{count_note}</text></g></svg>",
        f64::from(width) / 2.0,
        height - 7.0,
        text.legend,
    )
    .unwrap();
    Ok(svg)
}

/// Draw centered note lines of `size` pixels on a white box at mid height of the data area of a
/// panel, so the note stays readable where a line crosses it. `center` is the horizontal center
/// in pixels; `None` centers the note on the data area.
fn centered_note(canvas: &mut Canvas, lines: &[String], size: f64, center: Option<f64>) {
    let center = center.unwrap_or(canvas.left + canvas.width / 2.0);
    let middle = canvas.top + canvas.height / 2.0;
    let line = size + 4.0;
    let box_width = lines
        .iter()
        .map(|t| crate::fonts::text_width(&escape(t), size))
        .fold(0.0, f64::max)
        + 8.0;
    let box_height = line * lines.len() as f64 + 4.0;
    write!(
        canvas.svg,
        "<g class=\"acquisition-note\"><rect x=\"{:.2}\" y=\"{:.2}\" width=\"{box_width:.2}\" height=\"{box_height:.2}\" fill=\"{BACKGROUND}\"/>",
        center - box_width / 2.0,
        middle - box_height / 2.0
    )
    .unwrap();
    for (i, text) in lines.iter().enumerate() {
        write!(
            canvas.svg,
            "<text x=\"{center:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"{size}\" fill=\"{}\">{}</text>",
            middle - box_height / 2.0 + 2.0 + line * (i as f64 + 0.8),
            hex(NEUTRAL_COLOR),
            escape(text)
        )
        .unwrap();
    }
    canvas.svg.push_str("</g>");
}

/// One retained iteration of a Bayesian run, as the history view reads it.
#[derive(Debug, Clone)]
pub struct BayesianHistoryRecord {
    /// One-based iteration number of the record. Sparse retention keeps the gaps.
    pub iteration: usize,
    /// Incumbent (best) objective after the iteration; a nonfinite value is not drawn.
    pub objective_value: f64,
    /// Acquisition score of each candidate of the iteration, computed with the model before the
    /// iteration; empty when the iteration scored no candidate.
    pub predicted_improvement: Vec<f64>,
    /// Score that `predicted_improvement` holds; `Acquisition` without modeled feasibility.
    pub acquisition_kind: BayesianScoreKind,
}

/// The scalar history of a Bayesian run: the initial incumbent, the retained records in
/// iteration order, and the number of completed iterations.
#[derive(Debug, Clone)]
pub struct BayesianHistory {
    /// Incumbent objective after the initial design, or `None` when the run has no observation.
    pub initial_objective_value: Option<f64>,
    /// Retained records in iteration order; empty when the run retains none.
    pub records: Vec<BayesianHistoryRecord>,
    /// Completed iterations of the run, independent of retention. The title names it.
    pub n_iterations: usize,
}

impl BayesianHistory {
    /// Return the points of the best-objective panel: `[0, initial value]` (NaN for `None`),
    /// then `[iteration, objective_value]` of each record, in record order.
    pub fn objective_points(&self) -> Vec<[f64; 2]> {
        std::iter::once([0.0, self.initial_objective_value.unwrap_or(f64::NAN)])
            .chain(
                self.records
                    .iter()
                    .map(|record| [record.iteration as f64, record.objective_value]),
            )
            .collect()
    }

    /// Return the points of the acquisition panel: `[iteration, largest predicted improvement]`
    /// of each record. The largest value is NaN (not drawn) for an empty record, and NaN when a
    /// score is NaN, as NumPy `max` gives.
    pub fn acquisition_points(&self) -> Vec<[f64; 2]> {
        self.records
            .iter()
            .map(|record| {
                let largest = record
                    .predicted_improvement
                    .iter()
                    .copied()
                    .reduce(|a, b| {
                        if a.is_nan() || b.is_nan() {
                            f64::NAN
                        } else {
                            a.max(b)
                        }
                    })
                    .unwrap_or(f64::NAN);
                [record.iteration as f64, largest]
            })
            .collect()
    }

    /// Return the acquisition points of each score kind present, in the kind order of
    /// [`BayesianScoreKind::ALL`]: `(kind, [iteration, largest score] of each record of that kind)`,
    /// with the largest score of [`BayesianHistory::acquisition_points`]. Kinds without a record are
    /// left out, so a run without modeled feasibility gives one `Acquisition` series (none without
    /// records). The history view draws each series separately, so no line joins the scores of two
    /// kinds, which have different meanings and scales.
    pub fn acquisition_series(&self) -> Vec<(BayesianScoreKind, Vec<[f64; 2]>)> {
        let points = self.acquisition_points();
        BayesianScoreKind::ALL
            .into_iter()
            .filter_map(|kind| {
                let series: Vec<[f64; 2]> = self
                    .records
                    .iter()
                    .zip(&points)
                    .filter(|(record, _)| record.acquisition_kind == kind)
                    .map(|(_, point)| *point)
                    .collect();
                (!series.is_empty()).then_some((kind, series))
            })
            .collect()
    }

    /// Return the line segments of a point list as runs of indices into `points`.
    ///
    /// A segment is a maximal run of finite points in which neighboring iteration numbers
    /// (`point[0]`) differ by exactly one. A point with a nonfinite coordinate belongs to no
    /// segment. A segment of one point is drawn as a marker without a line.
    ///
    /// The solver can retain a sparse history (`history_stride`, `history_limit`). A line across a
    /// gap of the iteration numbers would claim values for iterations that the result does not
    /// hold, so a gap breaks the line.
    pub fn segments(points: &[[f64; 2]]) -> Vec<Vec<usize>> {
        let finite = |point: &[f64; 2]| point.iter().all(|v| v.is_finite());
        let mut segments: Vec<Vec<usize>> = Vec::new();
        for (index, point) in points.iter().enumerate() {
            if !finite(point) {
                continue;
            }
            let joined =
                index > 0 && finite(&points[index - 1]) && point[0] - points[index - 1][0] == 1.0;
            match segments.last_mut() {
                Some(segment) if joined => segment.push(index),
                _ => segments.push(vec![index]),
            }
        }
        segments
    }

    /// Return the indices into [`BayesianHistory::objective_points`] of the incumbents that are not
    /// a feasible observation.
    ///
    /// A record scored by PF alone (`Feasibility`) had no feasible observation before it, so the
    /// incumbent of the iteration just before it is not one. Only an incumbent whose next
    /// iteration is retained has this evidence, so a sparse history can mark fewer incumbents.
    pub fn incumbents_without_feasible_observation(&self) -> Vec<usize> {
        let points = self.objective_points();
        points
            .iter()
            .enumerate()
            .filter(|(_, point)| {
                self.records.iter().any(|record| {
                    record.acquisition_kind == BayesianScoreKind::Feasibility
                        && record.iteration as f64 - 1.0 == point[0]
                })
            })
            .map(|(index, _)| index)
            .collect()
    }

    /// Return whether the best-objective panel uses a logarithmic axis: the rule of
    /// [`AxisScale::log_if_wide`] on the values of [`BayesianHistory::objective_points`].
    pub fn objective_axis_is_logarithmic(&self) -> bool {
        AxisScale::log_if_wide(self.objective_points().iter().map(|point| point[1]))
            == AxisScale::Log
    }
}

/// Line width of the history lines, in pixels.
const HISTORY_LINE_WIDTH: f64 = 2.0;
/// Radius of the history markers, in pixels.
const HISTORY_MARKER_RADIUS: f64 = 3.0;

/// Draw the scalar history of a Bayesian run as an SVG figure: the incumbent objective above,
/// the largest acquisition value of each iteration below, on one iteration axis.
///
/// The history needs no model and no objective call, so it works for any design dimension. Each
/// panel is `figure.width` wide; `figure.height` is the natural panel height. The panel height
/// changes so that the whole figure takes the figure shape nearest to its natural size
/// ([`crate::style::nearest_shape_height`]), at least 200 pixels per panel; the two data areas
/// take one height, and each value axis takes about four ticks. The lower panel title
/// takes one or two text lines between the panels. `figure.title`, when not empty, replaces the
/// title `Bayesian optimization history, <k> of <n_iterations> iterations
/// retained`, where `k` is the record count. `figure.max_points` bounds the points of both panels.
/// The view names, limits, and scales its own axes. The lower panel title and the note are 13/12
/// of `figure.text_font_size` (13 pixels by default), and the vertical labels take
/// `figure.label_font_size`.
///
/// The upper panel draws [`BayesianHistory::objective_points`] as a blue
/// step line (each value holds until the next record) with circle markers, y label `incumbent
/// objective` / `after the iteration`, on a logarithmic axis exactly when
/// [`BayesianHistory::objective_axis_is_logarithmic`] is true, else on a linear axis. The lower
/// panel draws [`BayesianHistory::acquisition_points`] as a purple straight line with circle
/// markers from 0 upward (scores are nonnegative by the solver contract; the axis starts
/// slightly below 0 so markers at 0 stay whole), y label `largest` /
/// `acquisition`, panel title `largest acquisition value of the candidates of each iteration,
/// before evaluation`, and x label `iteration (0: initial designs)` with whole-number ticks. Lines follow
/// [`BayesianHistory::segments`], so retention gaps break both lines, and an unavailable value
/// breaks only its own line: a record without candidate scores breaks the acquisition line, not
/// the incumbent line. Without records, the lower panel notes `no retained acquisition
/// iteration`. The legend (with `include_legend`) lists `incumbent: best design so far` and
/// `largest acquisition value` above the upper panel. `plotted` counts the drawn points of both
/// panels, `skipped` the points with a nonfinite value, such as a missing initial value or a
/// record without candidates. The count note counts the incumbents of the initial designs and the
/// retained iterations.
///
/// When a record has another `acquisition_kind` than `Acquisition` (modeled feasibility), the lower
/// panel draws one series of [`BayesianHistory::acquisition_series`] per kind present, in purple, with
/// circles (`Acquisition`), diamonds (`FeasibilityWeighted`), or squares (`Feasibility`); the gap rule
/// applies inside each series, and no line joins two kinds. The y label is `largest` / `search score`.
/// The panel title is `largest search score of the candidates of each iteration, before
/// evaluation`, with a second
/// line: `score: S; PF: probability of feasibility` for one kind, or the present kinds as
/// `<marks>: S` joined by `; ` and then `; PF: probability of feasibility`, where `S` is
/// `acquisition`, `acquisition × PF`, or `PF alone`. The squares are 1.5 times larger than the
/// other markers, so a PF-alone search is seen first. An open marker on the upper line marks each
/// incumbent from before the first feasible observation
/// ([`BayesianHistory::incumbents_without_feasible_observation`]). The legend lists `incumbent:
/// best design so far`, `incumbent: best design (none feasible yet)` when such a marker is
/// drawn, and one entry per present kind (`largest acquisition value`, `largest acquisition × PF`,
/// `largest PF (none feasible yet)`).
///
/// # Errors
///
/// [`crate::DesignOptError::InvalidInput`] for invalid `figure` options, more points than
/// `figure.max_points`, or a figure too small for its title, legend, and axes.
///
/// # Notes
///
/// The incumbent objective is the incumbent of the run after each iteration: the best feasible
/// observation, or the best observation while none is feasible. The step line holds it until the
/// next retained record. Iteration 0 is the incumbent of the initial designs. The largest
/// acquisition value is the largest score of the round's candidates under the run's acquisition,
/// computed with the model before the round's evaluations; it shows how much the model still
/// expects to gain.
pub fn bayesian_history_svg(
    history: &BayesianHistory,
    options: &BayesianFigureOptions,
    figure: &FigureOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    let objective_points = history.objective_points();
    let acquisition_points = history.acquisition_points();
    let without_feasible = history.incumbents_without_feasible_observation();
    let series = history.acquisition_series();
    // Without a modeled-feasibility record, every P23 text and mark stays.
    let modeled = series
        .iter()
        .any(|(kind, _)| *kind != BayesianScoreKind::Acquisition);
    // The two panels, the band of the lower panel title (two lines with modeled feasibility), and
    // the 4-pixel bottom gap of `stacked_figure` take the figure shape nearest to their natural
    // height.
    let band =
        6.0 + (panel_title_size(figure.text()) + 4.0) * if modeled { 2.0 } else { 1.0 } + 4.0;
    let natural = 2.0 * f64::from(figure.height) + band;
    let target = f64::from(crate::style::nearest_shape_height(figure.width, natural));
    let figure = &FigureOptions {
        height: ((target - band) / 2.0).round().max(200.0) as u32,
        ..figure.clone()
    };
    let items = objective_points.len() + acquisition_points.len();
    if items > figure.max_points {
        return Err(invalid(&format!(
            "the Bayesian history has {items} points, more than figure.max_points"
        )));
    }
    // One iteration axis for both panels, from iteration 0, with 4 % on each side.
    let x_axis = Axis::from_values(objective_points.iter().map(|p| p[0]), None).padded(0.04);
    let left = (0.18 * figure.width as f64).max(90.0);
    let mut legend = Vec::new();
    if options.include_legend {
        let mut entries = vec![(INCUMBENT_LABEL.to_string(), item_color(0), Shape::Circle)];
        if modeled {
            entries.extend(
                series
                    .iter()
                    .map(|(kind, _)| (kind.legend_label(), item_color(3), kind.history_shape())),
            );
        } else {
            entries.push((
                "largest acquisition value".into(),
                item_color(3),
                Shape::Circle,
            ));
        }
        for (index, (text, color, shape)) in entries.into_iter().enumerate() {
            // The squares of PF alone stand alone in the panel, so their key has no line.
            let handle = if text == BayesianScoreKind::Feasibility.legend_label() {
                Handle::Marker { color, shape }
            } else {
                Handle::Line {
                    color,
                    width: HISTORY_LINE_WIDTH,
                    dash: None,
                    marker: Some(shape),
                    open: false,
                }
            };
            legend.push(LegendEntry {
                text: figure.text().markup(&text),
                handle,
            });
            if index == 0 && !without_feasible.is_empty() {
                legend.push(LegendEntry {
                    text: escape(WITHOUT_FEASIBLE_LABEL),
                    handle: Handle::OpenMarker {
                        color: item_color(0),
                        shape: Shape::Circle,
                        width: 1.5,
                        radius: None,
                    },
                });
            }
        }
    }
    let panel_options = |title: String| FigureOptions {
        title,
        ..figure.clone()
    };
    let panel_axes = |x_label: &str, y_limits, y_scale| AxesOptions {
        x_label: x_label.into(),
        y_label: String::new(),
        x_limits: Some((x_axis.low, x_axis.high)),
        y_limits,
        x_scale: AxisScale::Linear,
        y_scale,
        equal_aspect: Some(false),
        legend_columns: None,
    };

    // Best-objective panel: title and legend above, no horizontal tick labels (shared axis).
    let y_scale = if history.objective_axis_is_logarithmic() {
        AxisScale::Log
    } else {
        AxisScale::Linear
    };
    let title = if figure.title.is_empty() {
        format!(
            "Bayesian optimization history, {} of {} iterations retained",
            history.records.len(),
            history.n_iterations
        )
    } else {
        figure.title.clone()
    };
    let upper_options = panel_options(title);
    let upper_axes = panel_axes("", None, y_scale);
    let upper_y = Axis::from_scaled_values(objective_points.iter().map(|p| p[1]), None, y_scale);
    let upper_decor = Decor {
        legend,
        x_tick_labels: false,
        integer_x: true,
        left_margin: Some(left),
        items: "points",
        axis_scales: true,
        tick_count: Some(HISTORY_VALUE_TICKS),
        center_over_data: true,
        ..Decor::default()
    };
    // `ticks` gives the iteration ticks; `None` keeps the automatic ones.
    let upper_canvas = |height: u32, ticks: Option<&Vec<f64>>| {
        Canvas::new(
            &FigureOptions {
                height,
                ..upper_options.clone()
            },
            &upper_axes,
            x_axis,
            upper_y,
            &Decor {
                x_ticks: ticks.cloned(),
                ..upper_decor.clone()
            },
        )
    };

    // Acquisition panel from 0 upward; the top leaves 4 % above the largest drawn value.
    let largest = acquisition_points
        .iter()
        .map(|p| p[1])
        .filter(|v| v.is_finite())
        .fold(0.0, f64::max);
    let top = match 1.04 * largest {
        top if top > 0.0 && top.is_finite() => top,
        _ if largest > 0.0 => largest,
        _ => 1.0,
    };
    let lower_options = panel_options(String::new());
    // The axis starts 5 % below zero, so the marks of zero scores stay whole.
    let bottom = -0.05 * top;
    let lower_axes = panel_axes(
        "iteration (0: initial designs)",
        Some((bottom, top)),
        AxisScale::Linear,
    );
    let lower_decor = Decor {
        integer_x: true,
        left_margin: Some(left),
        items: "points",
        tick_count: Some(HISTORY_VALUE_TICKS),
        ..Decor::default()
    };
    let lower_canvas = |height: u32, ticks: Option<&Vec<f64>>| {
        Canvas::new(
            &FigureOptions {
                height,
                ..lower_options.clone()
            },
            &lower_axes,
            x_axis,
            Axis {
                low: bottom,
                high: top,
            },
            &Decor {
                x_ticks: ticks.cloned(),
                ..lower_decor.clone()
            },
        )
    };
    // Both data areas take one height: the two panels share twice the panel height, and the upper
    // panel gets the extra height of its title and legend from the lower panel.
    let trial = (
        upper_canvas(figure.height, None)?,
        lower_canvas(figure.height, None)?,
    );
    // `tick_count` sets the value ticks of both axes, so the iteration ticks are explicit: the
    // automatic count of about one tick per 70 pixels of the data width.
    let iteration_ticks = crate::frame::Ticks::new(
        x_axis,
        ((trial.1.width / 70.0).floor() as usize).clamp(2, 10),
        true,
    )
    .values;
    let ticks = Some(&iteration_ticks);
    // The stack overlaps part of the empty band above the lower panel (`LOWER_BAND_OVERLAP`);
    // the two panels share that height, so the figure keeps its size.
    let shift = ((trial.1.height - trial.0.height) / 2.0).round();
    let total = 2 * figure.height + LOWER_BAND_OVERLAP as u32;
    let upper_height = (f64::from(figure.height) + shift + LOWER_BAND_OVERLAP / 2.0)
        .clamp(0.0, f64::from(total)) as u32;
    let (mut upper, mut lower) = match (
        upper_canvas(upper_height, ticks),
        lower_canvas(total - upper_height, ticks),
    ) {
        (Ok(upper), Ok(lower)) => (upper, lower),
        // A figure too small for the shift keeps two panels of one figure height.
        _ => (
            upper_canvas(figure.height, ticks)?,
            lower_canvas(figure.height + LOWER_BAND_OVERLAP as u32, ticks)?,
        ),
    };
    let (shown_incumbents, skipped_incumbents) = history_line(
        &mut upper,
        &objective_points,
        item_color(0),
        true,
        "best-objective",
        Shape::Circle,
        HISTORY_MARKER_RADIUS,
    );
    // Open markers: incumbents that are not yet a feasible observation.
    upper.svg.push_str("<g class=\"without-feasible\">");
    for &index in &without_feasible {
        let point = objective_points[index];
        if let Some((x, y)) = upper.try_point(point[0], point[1]) {
            marker_with_edge(
                &mut upper.svg,
                Shape::Circle,
                x,
                y,
                HISTORY_MARKER_RADIUS + 1.0,
                BACKGROUND_COLOR,
                1.0,
                Some(item_color(0)),
            );
        }
    }
    upper.svg.push_str("</g>");
    let (mut plotted, mut skipped) = (shown_incumbents, skipped_incumbents);
    let upper = Panel::new(
        upper,
        vec!["incumbent objective".into(), "after the iteration".into()],
    );

    if modeled {
        // One series per score kind, so no line joins the scores of two kinds.
        for (kind, points) in &series {
            let class = format!("largest-{}", kind.as_str().replace('_', "-"));
            let (shown, omitted) = history_line(
                &mut lower,
                points,
                item_color(3),
                false,
                &class,
                kind.history_shape(),
                // The PF-alone squares are larger, so this result signal is seen first.
                if *kind == BayesianScoreKind::Feasibility {
                    1.5 * HISTORY_MARKER_RADIUS
                } else {
                    HISTORY_MARKER_RADIUS
                },
            );
            plotted += shown;
            skipped += omitted;
        }
    } else {
        let (shown, omitted) = history_line(
            &mut lower,
            &acquisition_points,
            item_color(3),
            false,
            "largest-acquisition",
            Shape::Circle,
            HISTORY_MARKER_RADIUS,
        );
        plotted += shown;
        skipped += omitted;
    }
    if history.records.is_empty() {
        centered_note(
            &mut lower,
            &["no retained acquisition iteration".to_string()],
            figure.text().legend,
            None,
        );
    }
    let (score_label, panel_title) = if modeled {
        let scores_line = if series.len() == 1 {
            format!("score: {}", series[0].0.score_name())
        } else {
            series
                .iter()
                .map(|(kind, _)| format!("{}: {}", kind.mark_name(), kind.score_name()))
                .collect::<Vec<_>>()
                .join("; ")
        };
        (
            "search score",
            vec![
                "largest search score of the candidates of each iteration, before evaluation"
                    .to_string(),
                format!("{scores_line}; PF: probability of feasibility"),
            ],
        )
    } else {
        (
            "acquisition",
            vec![
                "largest acquisition value of the candidates of each iteration, before evaluation"
                    .to_string(),
            ],
        )
    };
    let lower = Panel::new(lower, vec!["largest".into(), score_label.into()]);
    let svg = stacked_figure(
        &upper_options.title,
        figure.width,
        figure.text(),
        left,
        upper,
        (&panel_title[..], panel_title.len()),
        lower,
        &history_count_note(
            shown_incumbents,
            skipped_incumbents,
            skipped - skipped_incumbents,
            history.records.len(),
        ),
    )?;
    Ok(SvgPlot {
        svg: crate::coordinate_band::bound_coordinates(svg),
        plotted,
        skipped,
        hidden_back_faces: 0,
    })
}

/// Legend text of the incumbent line of the history.
const INCUMBENT_LABEL: &str = "incumbent: best design so far";
/// Legend text of the open markers of the history: incumbents without a feasible observation.
const WITHOUT_FEASIBLE_LABEL: &str = "incumbent: best design (none feasible yet)";
/// About how many value ticks each history panel takes.
const HISTORY_VALUE_TICKS: usize = 4;

/// Return the count note of the history: the drawn and the omitted incumbents of the upper panel,
/// which come from the initial designs and the `records` retained iterations, followed by
/// "; scores omitted as nonfinite: M" when the score panel omits values. The note is empty when
/// nothing is omitted.
fn history_count_note(
    shown: usize,
    omitted: usize,
    omitted_scores: usize,
    records: usize,
) -> String {
    if omitted + omitted_scores == 0 {
        return String::new();
    }
    let mut note = format!(
        "incumbents shown: {shown} (of the initial designs and {records} iterations); omitted as nonfinite: {omitted}"
    );
    if omitted_scores > 0 {
        write!(note, "; scores omitted as nonfinite: {omitted_scores}").unwrap();
    }
    note
}

/// Draw one history line and its markers on a panel and return the drawn and the omitted
/// point counts.
///
/// Each segment of [`BayesianHistory::segments`] with at least two points becomes one path:
/// straight segments, or, with `step`, a horizontal segment to the next iteration and a vertical
/// jump there (Matplotlib `steps-post`). Every point with a position gets a `shape` marker in the
/// group `class`, of `radius` pixels; the path has the class `<class>-line`. A point without a
/// position (a nonfinite value) is omitted and counted.
fn history_line(
    canvas: &mut Canvas,
    points: &[[f64; 2]],
    color: [u8; 3],
    step: bool,
    class: &str,
    shape: Shape,
    radius: f64,
) -> (usize, usize) {
    let mut path = String::new();
    for segment in BayesianHistory::segments(points)
        .iter()
        .filter(|segment| segment.len() > 1)
    {
        for (k, &index) in segment.iter().enumerate() {
            let (x, y) = canvas.point(points[index][0], points[index][1]);
            if k == 0 {
                write!(path, "M{x:.2},{y:.2}").unwrap();
            } else if step {
                write!(path, "H{x:.2}V{y:.2}").unwrap();
            } else {
                write!(path, "L{x:.2},{y:.2}").unwrap();
            }
        }
    }
    write!(
        canvas.svg,
        "<path class=\"{class}-line\" d=\"{path}\" stroke=\"{}\" stroke-width=\"{HISTORY_LINE_WIDTH}\" fill=\"none\" stroke-linejoin=\"round\"/><g class=\"{class}\">",
        hex(color)
    )
    .unwrap();
    let mut drawn = 0;
    for point in points {
        if let Some((x, y)) = canvas.try_point(point[0], point[1]) {
            marker_svg(&mut canvas.svg, shape, x, y, radius, color, 1.0);
            drawn += 1;
        }
    }
    canvas.svg.push_str("</g>");
    (drawn, points.len() - drawn)
}
