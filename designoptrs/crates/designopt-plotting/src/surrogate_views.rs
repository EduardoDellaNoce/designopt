//! Surrogate-model figures: model sections, cross-validation panels, and classifier training data.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::diagnostic::{label_check, rgb};
use crate::fonts::text_width;
use crate::frame::{
    Handle, LegendEntry, Shape, Ticks, count_note, draw_legend, legend_rows, marker_svg,
    marker_with_edge, markup_clauses, markup_words, number, scatter_marker,
};
use crate::panels::{COUNT_LINE_GAP, count_lines, nest, write_count_lines};
use crate::style::{
    AXIS, BACKGROUND, BLUE, FONT_FAMILY, FigureShape, GOLDEN_RATIO, ISO_RATIO, MUTED_TEXT,
    NEUTRAL_COLOR, SPINE_PIXELS, TEXT, nearest_shape_height,
};
use crate::{
    AxesOptions, Axis, Canvas, Decor, DesignOptError, FigureOptions, FigureText, Result, SvgPlot,
    invalid,
};
use ndarray::{Array1, Array2, ArrayView2};
use std::collections::BTreeSet;
use std::fmt::Write;

/// Mean prediction and optional standard deviations of the query rows of one section.
#[derive(Clone, Debug)]
pub struct SectionPrediction {
    /// Predicted means: one row per query row and one column per measure, all finite.
    pub mean: Array2<f64>,
    /// Predicted standard deviations with the shape of `mean`, finite and nonnegative, or `None`
    /// when the model reports no uncertainty. `None` is not a zero deviation. The figure reads
    /// this field only when [`SectionPlotOptions::show_uncertainty`] is true.
    pub standard_deviation: Option<Array2<f64>>,
    /// Kind of the deviation: `Some(true)` includes observation noise (response uncertainty),
    /// `Some(false)` excludes it (latent uncertainty), and `None` does not state it. The figure
    /// reads this field only for a section that draws a band.
    pub includes_observation_noise: Option<bool>,
}

/// Point count, names, band, selection, and size of a section figure.
#[derive(Clone, Debug)]
pub struct SectionPlotOptions {
    /// Number of equally spaced coordinates in each section, from the training minimum to the
    /// training maximum of its variable; at least 2. It sets the display resolution and the rows of
    /// each prediction call, not the model. Default: `100`.
    pub interpolation_points: usize,
    /// Display names of the design variables, one per column of the training designs, also for
    /// unselected columns. Default: `None`, which writes "$x_{1}$", "$x_{2}$", and so on.
    pub design_variable_names: Option<Vec<String>>,
    /// Display names of the measures, one per column of the training measures, also for unselected
    /// columns. Default: `None`, which writes "$f_{1}$", "$f_{2}$", and so on.
    pub measure_names: Option<Vec<String>>,
    /// Draw the band of two predicted standard deviations around a section whose prediction has
    /// deviations. `false` draws the means only and ignores returned deviations, so the closure can
    /// return `standard_deviation: None` and skip the variance work. Default: `true`.
    pub show_uncertainty: bool,
    /// Zero-based design-variable columns to vary. The panels follow the column order; the order
    /// and repeats of the selection do not change them. Unselected variables stay at the training
    /// mean. Default: `None`, which selects every column.
    pub variable_indices: Option<Vec<usize>>,
    /// Zero-based measure columns to draw. The panels follow the column order. Default: `None`,
    /// which selects every column.
    pub measure_indices: Option<Vec<usize>>,
    /// Width in pixels of a first-column panel, which holds the vertical tick labels and the axis
    /// label; at least 240. Panels of the other columns leave out that margin, so every data area
    /// has the same width. Default: `360`.
    pub panel_width: u32,
    /// Natural height in pixels of a bottom-row panel, which holds the horizontal tick labels and
    /// the axis label; at least 200. Panels of the other rows leave out that band, so every data
    /// area has the same height. The figure then takes the standard height of its content
    /// ([`crate::style::nearest_shape_height`]): every data area grows or shrinks by the same
    /// amount, but a bottom-row panel stays at least 200 pixels high. Default: `300`.
    pub panel_height: u32,
    /// Maximum number of training points over all panels (the training rows times the panel
    /// count), positive. A larger figure is an input error; nothing is subsampled. Default:
    /// `100_000`.
    pub max_points: usize,
}

impl Default for SectionPlotOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            interpolation_points: 100,
            design_variable_names: None,
            measure_names: None,
            show_uncertainty: true,
            variable_indices: None,
            measure_indices: None,
            panel_width: 360,
            panel_height: 300,
            max_points: 100_000,
        }
    }
}

impl SectionPlotOptions {
    /// Check the options that do not depend on the data. [`surrogate_sections_svg`] checks the
    /// names and selections against the column counts.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for fewer than two interpolation points, a panel narrower
    /// than 240 or lower than 200 pixels, a zero point limit, or a name longer than 4096 bytes or
    /// with a character that XML forbids.
    pub fn validate(&self) -> Result<()> {
        if self.interpolation_points < 2 {
            return Err(invalid(
                "interpolation_points must be an integer of at least two",
            ));
        }
        if self.panel_width < 240 || self.panel_height < 200 {
            return Err(invalid(
                "panel_width must be at least 240 and panel_height at least 200",
            ));
        }
        if self.max_points == 0 {
            return Err(invalid("max_points must be positive"));
        }
        for name in self
            .design_variable_names
            .iter()
            .chain(&self.measure_names)
            .flatten()
        {
            label_check(name)?;
        }
        Ok(())
    }
}

/// Pixels above the data area of a panel without title, note, or legend, as `Canvas::new` lays it out.
const TOP_BAND: u32 = 26;
/// Pixels below the data area of a bottom-row panel: tick labels (28), the reserved axis-label band
/// (26), and the count-note line (18).
const BOTTOM_BAND: u32 = 72;
/// Pixels below the data area of an upper-row panel: the tick marks (8) and the count-note line (18).
const INNER_BAND: u32 = 26;
/// Distance in pixels from the baseline of the last line of a panel title of the
/// cross-validation view to the top of its data area.
const TITLE_GAP: f64 = 8.0;
/// Height of the count-note line at the bottom of every panel. The grid crops it.
const NOTE_LINE: f64 = 18.0;
/// Left margin of a panel that is not in the first column: the tick marks only.
const INNER_LEFT: f64 = 16.0;
/// Right margin of every panel, as `Canvas::new` lays it out without a color key.
const RIGHT_MARGIN: f64 = 24.0;
/// Largest relative excess of a cross-validation figure over the golden portrait height that its
/// data areas give up to reach that height.
const TIGHTENING: f64 = 0.05;
/// Approximate tick count of both axes of every panel.
const TICKS: usize = 5;

/// One predicted section: the varied variable, its coordinates, and the prediction.
struct Section {
    /// Zero-based column of the varied design variable.
    variable: usize,
    /// Equally spaced coordinates of the variable, from its training minimum to its maximum.
    coordinates: Vec<f64>,
    /// Predicted means, one row per coordinate and one column per measure.
    mean: Array2<f64>,
    /// Predicted standard deviations of the band, or `None` when the section draws no band.
    deviation: Option<Array2<f64>>,
    /// Uncertainty kind of the deviations (see [`SectionPrediction`]).
    includes_observation_noise: Option<bool>,
}

/// Width in pixels of the prediction line of a section and of its legend key.
const SECTION_LINE_WIDTH: f64 = 2.6;

/// One drawn panel and its place in the grid, before the grid adds its header offset.
struct PlacedPanel {
    /// Panel document content without its root element and without its count note.
    content: String,
    /// Left edge in the grid, in pixels.
    left: f64,
    /// Top edge in the grid, in pixels.
    top: f64,
    /// Drawn width in pixels.
    width: u32,
    /// Drawn height in pixels, without the cropped count-note line.
    height: u32,
}

/// Draw one-variable sections of a model through the mean of its training designs.
///
/// A section holds every design variable except one at the training mean and varies the remaining
/// variable over its training range. It is a one-dimensional cut through the response surface of
/// the model, so it shows the response along one coordinate direction only, and it can pass
/// through combinations of variables that the training data do not contain. The projected
/// training points leave out the other coordinates, so a point can lie far from a correct section;
/// this distance is not a prediction error. For a Gaussian marginal prediction, the band of two
/// standard deviations holds the response with a probability of about 95 %.
///
/// `training_designs` holds finite designs, one row per sample, and `training_measures` finite
/// measures with the same rows. The function takes a prediction closure instead of a model, so
/// this crate needs no surrogate types. For each selected design variable `j`, in column order,
/// it calls `predict` exactly once with `interpolation_points` rows: the column means repeated,
/// with column `j` replaced by equally spaced values from its training minimum to its maximum,
/// both ends included.
/// An error of `predict` returns unchanged. The figure uses the default text sizes of
/// [`FigureOptions`] and the [`crate::TextInterpreter::Tex`] markup.
///
/// # Figure
///
/// One panel per selected measure (rows) and design variable (columns). Panels of a row share the
/// vertical range, and panels of a column the horizontal range. Each panel draws, from back to
/// front: the band of the mean ±2 standard deviations, when `show_uncertainty` is true and the
/// section has deviations; the training data as small grey points; and the predicted mean as a
/// line. With one design variable, the points are the training data themselves. The legend names
/// `prediction, other variables at the training mean`, `prediction ±2 standard deviations` when
/// the first section draws a band, and `training data (other variables vary)`; with one design
/// variable, the first and last read `prediction` and `training data`. With a band in the first
/// section, a note states the largest band half-width of each measure, such as `maximum band
/// half-width: 0.2 (f1)`, followed by `; band includes observation noise` or `; band excludes
/// observation noise` from the last section that draws a band (no clause for `None`). Bands of
/// later sections are drawn also when the first section has none, but then no band note appears.
/// A band narrower than 2 % of its vertical range loses its edge lines, and a second note line
/// names its measures.
///
/// `plotted` counts the training points over all panels (the training rows times the panel
/// count); the prediction lines and bands do not count. `skipped` is zero, because the training
/// data must be finite, so the figure has no count note. The prediction line is thick and the
/// training points small and light, so the model, not the data, carries the panel.
///
/// # Errors
///
/// - [`DesignOptError::InvalidInput`], before the first call of `predict`, when `options` fail
///   [`SectionPlotOptions::validate`]; when the training arrays are empty, nonfinite, without
///   columns, or of different row counts; when a names list does not match its column count; when
///   a selection is empty or holds an index at or above the column count; when there are more than
///   64 panels; or when the training points over all panels exceed `max_points`. Also when a panel
///   is too narrow for its tick labels.
/// - [`DesignOptError::Evaluation`] when a prediction does not have one finite row per query row
///   and one column per measure, or when a read deviation is negative.
/// - [`DesignOptError::Numerical`] when the mean of a design column, or a band edge, overflows
///   `f64`.
///
/// # Examples
///
/// Conversion from a `designopt_surrogate` model (`designopt-plotting` does not depend on it):
///
/// ```text
/// use designopt_surrogate::{PredictionModel, SurrogateModel, UncertaintyKind};
///
/// let data = model
///     .training_data()
///     .ok_or(DesignOptError::InvalidInput("the surrogate has not been fitted".into()))?;
/// let plot = surrogate_sections_svg(
///     data.samples.view(),
///     data.measures.view(),
///     &mut |query| {
///         let prediction = model.predict(query)?;
///         Ok(SectionPrediction {
///             mean: prediction.mean,
///             standard_deviation: prediction.standard_deviation,
///             includes_observation_noise: prediction
///                 .uncertainty_kind
///                 .map(|kind| kind == UncertaintyKind::Response),
///         })
///     },
///     &SectionPlotOptions::default(),
/// )?;
/// ```
pub fn surrogate_sections_svg<F>(
    training_designs: ArrayView2<'_, f64>,
    training_measures: ArrayView2<'_, f64>,
    predict: &mut F,
    options: &SectionPlotOptions,
) -> Result<SvgPlot>
where
    F: FnMut(ArrayView2<'_, f64>) -> Result<SectionPrediction> + ?Sized,
{
    // 1. Validate every input before the first prediction call.
    options.validate()?;
    let (rows, dimension) = training_designs.dim();
    let measure_count = training_measures.ncols();
    if rows == 0
        || training_measures.nrows() != rows
        || training_designs
            .iter()
            .chain(training_measures.iter())
            .any(|value| !value.is_finite())
    {
        return Err(invalid(
            "training designs and measures must be finite with equal nonzero row counts",
        ));
    }
    if dimension == 0 || measure_count == 0 {
        return Err(invalid(
            "training designs and measures must have at least one column",
        ));
    }
    let x_names = column_names(
        options.design_variable_names.as_deref(),
        dimension,
        "x",
        "design variable",
    )?;
    let y_names = column_names(
        options.measure_names.as_deref(),
        measure_count,
        "f",
        "measure",
    )?;
    let variables = column_selection(
        options.variable_indices.as_deref(),
        dimension,
        "variable_indices",
    )?;
    let measures = column_selection(
        options.measure_indices.as_deref(),
        measure_count,
        "measure_indices",
    )?;
    let panels = variables.len().saturating_mul(measures.len());
    if panels > 64 {
        return Err(invalid(
            "section figures hold at most 64 panels; select fewer variables or measures",
        ));
    }
    if rows
        .checked_mul(panels)
        .is_none_or(|points| points > options.max_points)
    {
        return Err(invalid(
            "training points over all section panels exceed max_points",
        ));
    }
    let points = options.interpolation_points;
    if points
        .checked_mul(dimension)
        .and_then(|elements| elements.checked_mul(std::mem::size_of::<f64>()))
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(invalid("section queries exceed addressable memory"));
    }

    // 2. The center of every section is the mean training design.
    let center = training_designs
        .mean_axis(ndarray::Axis(0))
        .expect("the training designs have rows");
    if center.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::Numerical(
            "the training mean of a design variable overflows f64; scale the design variables"
                .into(),
        ));
    }

    // 3. One prediction call per selected variable, with the center in every other column.
    let mut sections = Vec::with_capacity(variables.len());
    for &variable in &variables {
        let column = training_designs.column(variable);
        let low = column.iter().copied().fold(f64::INFINITY, f64::min);
        let high = column.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        // The convex form keeps every coordinate finite also when `high - low` overflows, and
        // it returns both ends exactly.
        let last = (points - 1) as f64;
        let coordinates: Vec<f64> = (0..points)
            .map(|index| {
                let fraction = index as f64 / last;
                low * (1.0 - fraction) + high * fraction
            })
            .collect();
        let mut query = Array2::from_shape_fn((points, dimension), |(_, j)| center[j]);
        query
            .column_mut(variable)
            .assign(&Array1::from(coordinates.clone()));
        let prediction = predict(query.view())?;
        check_section_prediction(&prediction, points, measure_count, options.show_uncertainty)?;
        sections.push(Section {
            variable,
            coordinates,
            mean: prediction.mean,
            deviation: prediction
                .standard_deviation
                .filter(|_| options.show_uncertainty),
            includes_observation_noise: prediction.includes_observation_noise,
        });
    }

    // 4. Draw the grid of panels with one legend, the band note, and one count note.
    section_grid(
        &sections,
        &measures,
        training_designs,
        training_measures,
        &x_names,
        &y_names,
        options,
    )
}

/// Draw the panels of the predicted sections as one grid figure.
///
/// Inputs: the predicted sections in column order, the selected zero-based measure columns, the
/// validated finite training arrays, the display names of all design and measure columns, and the
/// validated options. Output: the figure described in [`surrogate_sections_svg`], with `plotted`
/// equal to the training rows times the panel count and `skipped` zero.
fn section_grid(
    sections: &[Section],
    measures: &[usize],
    training_designs: ArrayView2<'_, f64>,
    training_measures: ArrayView2<'_, f64>,
    x_names: &[String],
    y_names: &[String],
    options: &SectionPlotOptions,
) -> Result<SvgPlot> {
    let rows = training_designs.nrows();
    // With one design variable, the training points are the data themselves. With more, they are
    // projections of designs whose other coordinates differ from the mean.
    let projected = training_designs.ncols() > 1;

    // Band evidence. The band legend entry and the band note follow the first section. The
    // uncertainty kind follows the last section that draws a band.
    let first_band = sections[0].deviation.is_some();
    let kind = sections
        .iter()
        .rfind(|section| section.deviation.is_some())
        .and_then(|section| section.includes_observation_noise);
    // Largest band half-width (two standard deviations) of each selected measure.
    let widest: Vec<f64> = measures
        .iter()
        .map(|&measure| {
            sections
                .iter()
                .filter_map(|section| section.deviation.as_ref())
                .map(|deviation| {
                    deviation
                        .column(measure)
                        .fold(0.0_f64, |widest, &value| widest.max(2.0 * value))
                })
                .fold(0.0, f64::max)
        })
        .collect();

    // Shared ranges: one vertical range per row (prediction, band, and training measures) and
    // one horizontal range per column (the section coordinates span the training range).
    let row_axes: Vec<Axis> = measures
        .iter()
        .map(|&measure| {
            let mut values: Vec<f64> = training_measures.column(measure).to_vec();
            for section in sections {
                let mean = section.mean.column(measure);
                values.extend(mean.iter());
                if let Some(deviation) = &section.deviation {
                    for (m, s) in mean.iter().zip(deviation.column(measure)) {
                        values.extend([m - 2.0 * s, m + 2.0 * s]);
                    }
                }
            }
            Axis::from_values(values.into_iter(), None).padded(0.04)
        })
        .collect();
    let column_axes: Vec<Axis> = sections
        .iter()
        .map(|section| Axis::from_values(section.coordinates.iter().copied(), None).padded(0.04))
        .collect();
    // A band whose full width is below 2 % of its row's vertical range is very narrow at this
    // scale: its edge lines would look like a doubled prediction line, so the panels draw it
    // without them. The test uses data units, not the rendered line width. It compares halves:
    // the half-width with 2 % of half the span. The ends are halved before the subtraction, so
    // the span of finite ends cannot overflow to infinity and mark a wide band as narrow.
    let narrow: Vec<bool> = widest
        .iter()
        .zip(&row_axes)
        .map(|(half_width, axis)| *half_width < 0.02 * (0.5 * axis.high - 0.5 * axis.low))
        .collect();

    // The view draws the default text sizes of `FigureOptions`; its panels use the same defaults.
    let text = FigureText::STANDARD;
    // Layout: the first column holds the vertical tick labels and axis label, the bottom row the
    // horizontal ones. Other panels leave these bands out, so every data area has one size.
    let gutter = (row_axes
        .iter()
        .map(|&axis| Ticks::new(axis, TICKS, false).max_width(text.axes))
        .fold(0.0, f64::max)
        + 14.0
        + (text.label + 10.0)
        + 10.0)
        .ceil();
    let data_width = f64::from(options.panel_width) - gutter - RIGHT_MARGIN;
    let inner_width = (data_width + INNER_LEFT + RIGHT_MARGIN).max(0.0) as u32;
    let data_height = options.panel_height - TOP_BAND - BOTTOM_BAND;

    // The grid width follows from the panel widths, so the legend, the notes, and the figure width
    // are known before any panel is drawn.
    let grid_width =
        f64::from(options.panel_width) + (sections.len() - 1) as f64 * f64::from(inner_width);

    // Training points take the size and opacity of the held-out predictions, as in DesignOptPy.
    // Projected points are context, not data on the section, so they stay quieter than the line;
    // without other variables they are the data themselves and stay opaque.
    let (radius, opacity) = held_out_marker(rows, text);
    let (radius, opacity) = if projected {
        (radius, opacity * 0.7)
    } else {
        (radius.max(text.marker_radius()), 0.9)
    };

    // Legend above the grid, in the order line, band, training data.
    let line_text = if projected {
        "prediction, other variables at the training mean"
    } else {
        "prediction"
    };
    let mut legend = vec![LegendEntry {
        text: line_text.into(),
        handle: Handle::Line {
            color: BLUE,
            width: SECTION_LINE_WIDTH,
            dash: None,
            marker: None,
            open: false,
        },
    }];
    if first_band {
        legend.push(LegendEntry {
            text: "prediction ±2 standard deviations".into(),
            handle: Handle::Patch {
                fill: rgb(BLUE),
                opacity: 0.2,
                stroke: Some(BLUE),
            },
        });
    }
    legend.push(LegendEntry {
        text: if projected {
            "training data (other variables vary)"
        } else {
            "training data"
        }
        .into(),
        // The key is a training point as the panels draw it: size, color, and opacity.
        handle: Handle::Mark {
            markup: {
                let mut mark = String::new();
                marker_svg(
                    &mut mark,
                    Shape::Circle,
                    0.0,
                    0.0,
                    radius,
                    NEUTRAL_COLOR,
                    opacity,
                );
                mark
            },
            half_height: radius,
        },
    });
    // The training data are finite, so nothing is omitted and the figure has no count note. The
    // figure is wide enough for the longest legend entry, also with one narrow panel.
    let plotted = rows * measures.len() * sections.len();
    let widest_text = legend
        .iter()
        .map(|entry| text_width(&entry.text, text.legend) + 30.0 + 6.0 + 40.0)
        .fold(0.0, f64::max);
    let width = grid_width.max(widest_text).ceil();
    let grid_left = ((width - grid_width) / 2.0).floor();
    let legend_layout = legend_rows(&legend, width - 40.0, text.legend);

    // Band note: the largest half-width per measure, the uncertainty kind, and the narrow bands.
    let mut note_lines = Vec::new();
    if first_band {
        let widths: Vec<String> = measures
            .iter()
            .zip(&widest)
            .map(|(&measure, &half_width)| {
                format!(
                    "{} ({})",
                    number(half_width),
                    text.markup(&y_names[measure])
                )
            })
            .collect();
        let clause = match kind {
            Some(true) => "; band includes observation noise",
            Some(false) => "; band excludes observation noise",
            None => "",
        };
        let note = format!("maximum band half-width: {}{clause}", widths.join(", "));
        note_lines.extend(wrap_note(&note, width - 24.0, text.legend));
        let thin: Vec<String> = measures
            .iter()
            .zip(&narrow)
            .filter(|(_, narrow)| **narrow)
            .map(|(&measure, _)| text.markup(&y_names[measure]))
            .collect();
        if !thin.is_empty() {
            let note = format!(
                "band narrower than 2 % of the axis range, hardly visible: {}",
                thin.join(", ")
            );
            note_lines.extend(wrap_note(&note, width - 24.0, text.legend));
        }
    }
    // One panel shows the note above the panel, as its title; more panels under the grid.
    let note_height = note_lines.len() as f64 * (text.legend + 4.0);
    let single = measures.len() * sections.len() == 1;
    let legend_top = 8.0;
    let header = legend_top
        + legend_layout.rows.len() as f64 * text.legend_row()
        + 6.0
        + if single { note_height } else { 0.0 };
    // A small bottom margin: the figure has no count note.
    let footer = if single { 0.0 } else { note_height } + 8.0;
    // The figure takes the standard height of its natural height (see `nearest_shape_height`):
    // every data area grows or shrinks by the same amount. A data area keeps the height of the
    // smallest panel (200 pixels); if that height is too low for it, the figure takes the lowest
    // shape up to the golden portrait shape that is high enough, else its natural height.
    let row_count = measures.len() as f64;
    let bands = (row_count - 1.0) * f64::from(TOP_BAND + INNER_BAND)
        + f64::from(TOP_BAND + BOTTOM_BAND)
        - row_count * NOTE_LINE;
    let natural = header + footer + bands + row_count * f64::from(data_height);
    let minimum_data = f64::from(200 - TOP_BAND - BOTTOM_BAND);
    let shaped = f64::from(nearest_shape_height(width as u32, natural));
    let shaped = if shaped - natural >= row_count * (minimum_data - f64::from(data_height)) {
        shaped
    } else {
        FigureShape::ALL
            .into_iter()
            .filter(|shape| shape.ratio() >= 1.0 / GOLDEN_RATIO - 1e-12)
            .map(|shape| (width / shape.ratio()).round())
            .filter(|&height| height >= natural)
            .fold(f64::INFINITY, f64::min)
    };
    let data_height = if shaped.is_finite() {
        (f64::from(data_height) + (shaped - natural) / row_count).floor() as u32
    } else {
        data_height
    };

    // Draw each panel as a document of its own, then place it in the grid.
    let mut placed: Vec<PlacedPanel> = Vec::new();
    let mut top = 0.0;
    for (row, &measure) in measures.iter().enumerate() {
        let bottom = row + 1 == measures.len();
        let mut row_height: f64 = 0.0;
        let mut left_edge = 0.0;
        for (column, section) in sections.iter().enumerate() {
            let first_column = column == 0;
            let panel = FigureOptions {
                title: String::new(),
                width: if first_column {
                    options.panel_width
                } else {
                    inner_width
                },
                height: data_height + TOP_BAND + if bottom { BOTTOM_BAND } else { INNER_BAND },
                max_points: options.max_points,
                ..FigureOptions::default()
            };
            let panel_axes = AxesOptions {
                x_label: if bottom {
                    x_names[section.variable].clone()
                } else {
                    String::new()
                },
                y_label: if first_column {
                    y_names[measure].clone()
                } else {
                    String::new()
                },
                x_limits: Some((column_axes[column].low, column_axes[column].high)),
                y_limits: Some((row_axes[row].low, row_axes[row].high)),
                ..AxesOptions::default()
            };
            let decor = Decor {
                left_margin: Some(if first_column { gutter } else { INNER_LEFT }),
                x_tick_labels: bottom,
                y_tick_labels: first_column,
                reserve_x_label: bottom,
                tick_count: Some(TICKS),
                items: "training points",
                name: Some(crate::axes_name(
                    &y_names[measure],
                    &x_names[section.variable],
                )),
                ..Decor::default()
            };
            let mut canvas = Canvas::new(
                &panel,
                &panel_axes,
                column_axes[column],
                row_axes[row],
                &decor,
            )?;
            let blue = rgb(BLUE);
            let mean = section.mean.column(measure);
            // Band: the lower edge forward, then the upper edge backward.
            if let Some(deviation) = &section.deviation {
                let deviation = deviation.column(measure);
                let mut path = String::new();
                for (index, &x) in section.coordinates.iter().enumerate() {
                    let (px, py) = canvas.point(x, mean[index] - 2.0 * deviation[index]);
                    write!(
                        path,
                        "{}{px:.3},{py:.3}",
                        if index == 0 { 'M' } else { 'L' }
                    )
                    .unwrap();
                }
                for (index, &x) in section.coordinates.iter().enumerate().rev() {
                    let (px, py) = canvas.point(x, mean[index] + 2.0 * deviation[index]);
                    write!(path, "L{px:.3},{py:.3}").unwrap();
                }
                let edges = if narrow[row] {
                    String::new()
                } else {
                    format!(" stroke=\"{blue}\" stroke-opacity=\"0.6\" stroke-width=\"0.6\"")
                };
                write!(
                    canvas.svg,
                    "<path d=\"{path}Z\" fill=\"{blue}\" fill-opacity=\"0.2\"{edges}/>"
                )
                .unwrap();
            }
            // Training data projected onto this variable and measure.
            for (x, y) in training_designs
                .column(section.variable)
                .iter()
                .zip(training_measures.column(measure))
            {
                let (px, py) = canvas.point(*x, *y);
                marker_svg(
                    &mut canvas.svg,
                    Shape::Circle,
                    px,
                    py,
                    radius,
                    NEUTRAL_COLOR,
                    opacity,
                );
            }
            // Prediction line on top.
            let mut path = String::new();
            for (index, &x) in section.coordinates.iter().enumerate() {
                let (px, py) = canvas.point(x, mean[index]);
                write!(
                    path,
                    "{}{px:.3},{py:.3}",
                    if index == 0 { 'M' } else { 'L' }
                )
                .unwrap();
            }
            write!(
                canvas.svg,
                "<path d=\"{path}\" fill=\"none\" stroke=\"{blue}\" stroke-width=\"{SECTION_LINE_WIDTH}\" stroke-linejoin=\"round\"/>"
            )
            .unwrap();
            // The grid crops the empty count-note line of each panel: the panels omit nothing.
            let shown = canvas.figure_height - NOTE_LINE;
            let body = canvas.finish(rows, 0).svg;
            let start = body.find('>').expect("a canvas document has a root") + 1;
            placed.push(PlacedPanel {
                content: body[start..body.len() - 6].to_string(),
                left: left_edge,
                top,
                width: panel.width,
                height: shown as u32,
            });
            left_edge += f64::from(panel.width);
            row_height = row_height.max(shown);
        }
        top += row_height;
    }
    let grid_height = top;

    let height = (header + grid_height + footer).ceil();

    let mut svg = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>Model sections through the training mean</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/><g font-family=\"{FONT_FAMILY}\" fill=\"{TEXT}\">"
    );
    write!(svg, "<g font-size=\"{}\">", text.axes).unwrap();
    draw_legend(
        &mut svg,
        &legend,
        &legend_layout,
        width,
        legend_top,
        // The key copies the plotted radius; its opacity is at least 0.6, so the key of faint
        // dense data stays legible.
        Some((radius, opacity.max(0.6))),
        text.legend,
    );
    svg.push_str("</g>");
    let note_top = if single {
        header - note_height
    } else {
        header + grid_height
    };
    for (index, line) in note_lines.iter().enumerate() {
        write!(
            svg,
            "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{line}</text>",
            width / 2.0,
            note_top + (index + 1) as f64 * (text.legend + 4.0) - 4.0,
            text.legend
        )
        .unwrap();
    }
    for (index, panel) in placed.iter().enumerate() {
        let size = (panel.width, panel.height);
        nest(
            &mut svg,
            &panel.content,
            index,
            grid_left + panel.left,
            header + panel.top,
            size,
            size,
        );
    }
    svg.push_str("</g></svg>");
    Ok(SvgPlot {
        svg: crate::coordinate_band::bound_coordinates(svg),
        plotted,
        skipped: 0,
        hidden_back_faces: 0,
    })
}

/// Return the display names of `count` columns: the supplied names, or `symbol` followed by the
/// one-based column number ("$x_{1}$", "$x_{2}$", ...).
///
/// Errors: an input error when the supplied names do not number `count`.
pub(crate) fn column_names(
    names: Option<&[String]>,
    count: usize,
    symbol: &str,
    kind: &str,
) -> Result<Vec<String>> {
    match names {
        None => Ok((1..=count)
            .map(|number| crate::default_name(symbol, number))
            .collect()),
        Some(names) if names.len() == count => Ok(names.to_vec()),
        Some(_) => Err(DesignOptError::InvalidInput(format!(
            "{kind} names must match the number of columns"
        ))),
    }
}

/// Return the distinct selected zero-based columns in increasing order. `None` selects every one
/// of the `count` columns.
///
/// Errors: an input error for an empty selection or an index at or above `count`.
pub(crate) fn column_selection(
    indices: Option<&[usize]>,
    count: usize,
    name: &str,
) -> Result<Vec<usize>> {
    let Some(indices) = indices else {
        return Ok((0..count).collect());
    };
    let chosen: BTreeSet<usize> = indices.iter().copied().collect();
    match chosen.last() {
        None => Err(DesignOptError::InvalidInput(format!(
            "{name} must select at least one column"
        ))),
        Some(&last) if last >= count => Err(DesignOptError::InvalidInput(format!(
            "{name} must lie below the column count {count}"
        ))),
        Some(_) => Ok(chosen.into_iter().collect()),
    }
}

/// Check one section prediction: finite means with `rows` rows and `measures` columns and, when
/// `with_deviation` is true, supplied deviations of the same shape that are finite and nonnegative.
///
/// Errors: `Evaluation` for a wrong shape, a nonfinite value, or a negative deviation;
/// `Numerical` when a band edge, the mean ±2 standard deviations, overflows `f64`. Unread
/// deviations are not checked.
fn check_section_prediction(
    prediction: &SectionPrediction,
    rows: usize,
    measures: usize,
    with_deviation: bool,
) -> Result<()> {
    let malformed = || {
        DesignOptError::Evaluation(
            "section predictions must be finite, with one row per query design and one column per measure"
                .into(),
        )
    };
    if prediction.mean.dim() != (rows, measures)
        || prediction.mean.iter().any(|value| !value.is_finite())
    {
        return Err(malformed());
    }
    if let Some(deviation) = prediction
        .standard_deviation
        .as_ref()
        .filter(|_| with_deviation)
    {
        if deviation.dim() != (rows, measures) || deviation.iter().any(|value| !value.is_finite()) {
            return Err(malformed());
        }
        if deviation.iter().any(|&value| value < 0.0) {
            return Err(DesignOptError::Evaluation(
                "section standard deviations must be nonnegative".into(),
            ));
        }
        if prediction
            .mean
            .iter()
            .zip(deviation)
            .any(|(mean, deviation)| {
                !(mean - 2.0 * deviation).is_finite() || !(mean + 2.0 * deviation).is_finite()
            })
        {
            return Err(DesignOptError::Numerical(
                "the section band, mean ±2 standard deviations, overflows f64".into(),
            ));
        }
    }
    Ok(())
}

/// Split a note into lines that fit `available` pixels at the note size `size` (the legend size).
/// A line breaks after a ", " or "; " separator; a part wider than the line also breaks at its
/// spaces, so only a single word wider than the line can pass the edge. `note` is escaped markup;
/// a break never falls inside a markup element or an entity, and the separators stay at the line
/// ends without their trailing space.
pub(crate) fn wrap_note(note: &str, available: f64, size: f64) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    for part in markup_clauses(note, &[',', ';']) {
        if text_width(part.trim_end(), size) > available {
            parts.extend(
                markup_words(part)
                    .into_iter()
                    .map(|word| format!("{word} ")),
            );
        } else {
            parts.push(part.to_string());
        }
    }
    let mut lines = Vec::new();
    let mut line = String::new();
    for part in parts {
        let joined = format!("{line}{part}");
        if !line.is_empty() && text_width(joined.trim_end(), size) > available {
            lines.push(line.trim_end().to_string());
            line = part;
        } else {
            line = joined;
        }
    }
    lines.push(line.trim_end().to_string());
    lines
}

// Figures of supplied surrogate results. These items use the imports at the top of the module and
// the names below.

use crate::frame::{
    data_range, legend_height, open_marker_svg, require_linear_scales, spatial_equal_aspect,
};
use crate::style::{
    BAD_COLOR, DENSE_SUPPORT_RING_COLOR, GOOD_COLOR, PHASE_COLOR, PHASE_EDGE_COLOR, darker_color,
    item_color,
};
use crate::{
    CandidateSliceData, Point3d, PointRole, Scene3d, SceneLegendEntry, SceneMarker, SceneSymbol,
    escape,
};
use ndarray::ArrayView1;

/// Training labels of a classifier and the class that the training figures draw as the accepted
/// group.
///
/// A binary classifier, such as a support-vector machine, predicts one class against all others.
/// The rows whose label equals the positive class form the accepted group; all other rows form the
/// rejected group. A positive decision score predicts the accepted group; for sorted classes this
/// is the larger class, as the default selects. Equality is `==`, so the numeric labels `-0.0` and
/// `0.0` are one class. Numeric or text labels without rows select no class. Both Boolean values
/// are valid classes, also when the labels hold only one of them; a numeric or text class must
/// equal one of the labels.
#[derive(Clone, Copy, Debug)]
pub enum ClassLabels<'a> {
    /// Boolean labels. `None` selects `true`.
    Boolean {
        /// One label per training row.
        labels: &'a [bool],
        /// Class of the accepted group; `None` selects `true`.
        positive_class: Option<bool>,
    },
    /// Numeric labels, such as `-1` and `1`. `None` selects the largest label. A NaN label is an
    /// input error; infinite labels are classes.
    Numeric {
        /// One label per training row, without NaN.
        labels: &'a [f64],
        /// Class of the accepted group, equal to one of the labels; `None` selects the largest.
        positive_class: Option<f64>,
    },
    /// Text labels, such as `"bad"` and `"good"`. `None` selects the last distinct label in
    /// code-point order.
    Text {
        /// One label per training row.
        labels: &'a [&'a str],
        /// Class of the accepted group, equal to one of the labels; `None` selects the last
        /// distinct label in code-point order.
        positive_class: Option<&'a str>,
    },
}

/// The accepted group of classifier training rows and the legend texts of both groups.
struct TrainingGroups {
    /// True for a row whose label equals the positive class, one entry per training row.
    accepted: Vec<bool>,
    /// Plain legend text of the accepted group.
    accepted_text: String,
    /// Plain legend text of the rejected group.
    rejected_text: String,
}

/// Split classifier training rows into the accepted and the rejected group.
///
/// Inputs: the labels and the number of training rows. Output: the accepted mask and the plain
/// legend texts. The accepted text is `accepted (label: <p>)` for the positive class `p`. The
/// rejected text is `rejected (label: <o>)` with exactly one other distinct label `o` (Boolean
/// labels always name the complementary value), `rejected (other labels)` with two or more, and
/// `rejected (no other label)` with none. Numeric or text labels without rows select no class and
/// give `accepted (no label)` and `rejected (no other label)`. A label reads `true` or `false`, a
/// number as [`number_label`] writes it, and text as itself. Distinct labels are counted with `==`.
///
/// Errors: an input error for a label count other than `rows`, a NaN numeric label, or a numeric
/// or text positive class that equals no label.
fn training_groups(labels: ClassLabels<'_>, rows: usize) -> Result<TrainingGroups> {
    let count = match labels {
        ClassLabels::Boolean { labels, .. } => labels.len(),
        ClassLabels::Numeric { labels, .. } => labels.len(),
        ClassLabels::Text { labels, .. } => labels.len(),
    };
    if count != rows {
        return Err(invalid("labels must contain one entry per training sample"));
    }
    let unknown = || invalid("positive_class must equal one of the training labels");
    // Without rows, numeric and text labels have no class to select.
    let no_class = || TrainingGroups {
        accepted: Vec::new(),
        accepted_text: "accepted (no label)".into(),
        rejected_text: "rejected (no other label)".into(),
    };
    // The rejected group is named by its distinct labels: the one other label, or how many exist.
    let rejected = |others: &[String]| match others {
        [] => "rejected (no other label)".to_string(),
        [other] => format!("rejected (label: {other})"),
        _ => "rejected (other labels)".to_string(),
    };
    let (accepted, positive, rejected_text) = match labels {
        ClassLabels::Boolean {
            labels,
            positive_class,
        } => {
            let chosen = positive_class.unwrap_or(true);
            (
                labels.iter().map(|&label| label == chosen).collect(),
                chosen.to_string(),
                format!("rejected (label: {})", !chosen),
            )
        }
        ClassLabels::Numeric {
            labels,
            positive_class,
        } => {
            if labels.iter().any(|label| label.is_nan()) {
                return Err(invalid("labels must not contain NaN"));
            }
            let chosen = match positive_class {
                Some(class) if labels.contains(&class) => class,
                Some(_) => return Err(unknown()),
                None => match labels.iter().copied().reduce(f64::max) {
                    Some(largest) => largest,
                    None => return Ok(no_class()),
                },
            };
            // Distinct other labels under `==`: sorted with `total_cmp`, then equal neighbors are
            // merged, so `-0.0` and `0.0` count once.
            let mut others: Vec<f64> = labels
                .iter()
                .copied()
                .filter(|&label| label != chosen)
                .collect();
            others.sort_by(f64::total_cmp);
            others.dedup_by(|a, b| a == b);
            let texts: Vec<String> = others.into_iter().map(number_label).collect();
            (
                labels.iter().map(|&label| label == chosen).collect(),
                number_label(chosen),
                rejected(&texts),
            )
        }
        ClassLabels::Text {
            labels,
            positive_class,
        } => {
            let chosen = match positive_class {
                Some(class) if labels.contains(&class) => class,
                Some(_) => return Err(unknown()),
                // The byte order of UTF-8 text is its code-point order.
                None => match labels.iter().copied().max() {
                    Some(last) => last,
                    None => return Ok(no_class()),
                },
            };
            let others: BTreeSet<&str> = labels
                .iter()
                .copied()
                .filter(|&label| label != chosen)
                .collect();
            let texts: Vec<String> = others.into_iter().map(str::to_string).collect();
            (
                labels.iter().map(|&label| label == chosen).collect(),
                chosen.to_string(),
                rejected(&texts),
            )
        }
    };
    Ok(TrainingGroups {
        accepted,
        accepted_text: format!("accepted (label: {positive})"),
        rejected_text,
    })
}

/// Return the legend text of a numeric class label.
///
/// Input: any non-NaN value. Output: an integral value of magnitude below `1e15` as an integer
/// (`-1`, `2`, and `0` for `-0.0`); any other value as its shortest text that reads back to the same
/// `f64` (`0.5`, `inf`, `1e-7`).
fn number_label(value: f64) -> String {
    if value.fract() == 0.0 && value.abs() < 1e15 {
        // The magnitude is below 1e15, so the conversion is exact.
        format!("{}", value as i64)
    } else {
        format!("{value:?}")
    }
}

/// Check classifier training samples: finite values in exactly `columns` columns.
///
/// Errors: an input error otherwise. A matrix without rows is valid.
fn check_training_samples(samples: ArrayView2<'_, f64>, columns: usize) -> Result<()> {
    if samples.ncols() != columns || samples.iter().any(|value| !value.is_finite()) {
        return Err(DesignOptError::InvalidInput(format!(
            "training samples must be finite with {columns} columns"
        )));
    }
    Ok(())
}

/// Return the support vectors to draw: `None` for none or for a matrix without rows, otherwise the
/// checked rows.
///
/// Errors: an input error for another column count than `columns` or a nonfinite value.
fn support_rows(
    vectors: Option<ArrayView2<'_, f64>>,
    columns: usize,
) -> Result<Option<ArrayView2<'_, f64>>> {
    let Some(vectors) = vectors.filter(|vectors| vectors.nrows() > 0) else {
        return Ok(None);
    };
    if vectors.ncols() != columns {
        return Err(DesignOptError::InvalidInput(format!(
            "support vectors must have {columns} columns"
        )));
    }
    if vectors.iter().any(|value| !value.is_finite()) {
        return Err(invalid("support vectors must be finite"));
    }
    Ok(Some(vectors))
}

/// Opacity of the grey region outside the prediction range, as in the learning-progress maps.
const OUTSIDE_RANGE_OPACITY: f64 = 0.55;

/// Opaque light tint of the good color for the predicted accepted region: 12 % green on white,
/// the look of the translucent fill of the Python view.
fn accepted_tint() -> [u8; 3] {
    GOOD_COLOR.map(|channel| (f64::from(channel) * 0.12 + 255.0 * 0.88).round() as u8)
}

/// Draw the predicted sides of a two-dimensional decision region under the training markers.
///
/// The plot area outside the queried envelope is grey: the classifier was not queried there. In
/// the envelope, the rejected side has a light red fill with a red hatch, and the accepted region
/// an opaque green tint. A wide blue stroke under the opaque fill leaves only its outer half
/// visible: the decision boundary, without the inner triangle edges. A thin grey outline marks the
/// envelope, the prediction range, and a closed frame marks the plot area. With `dense` (more than
/// 40 training designs), the hatch is fainter, so the red crosses on it stay readable.
fn draw_decision_region(canvas: &mut Canvas, region: &CandidateSliceData, dense: bool) {
    let (left, top) = canvas.point(canvas.x.low, canvas.y.high);
    let (right, bottom) = canvas.point(canvas.x.high, canvas.y.low);
    let red = rgb(BAD_COLOR);
    // The hatch of the Python view: diagonal lines whose horizontal distance is 2.5 % of the
    // plot width, but at least MIN_HATCH_DISTANCE (the pattern period is that distance over the
    // square root of two), about 1 point wide, and strong enough that the rejected side is
    // recognizable without color.
    let hatch_opacity = if dense { 0.45 } else { 0.6 };
    let period =
        (HATCH_SPACING * (right - left)).max(MIN_HATCH_DISTANCE) / std::f64::consts::SQRT_2;
    write!(
        canvas.svg,
        "<defs><pattern id=\"classifier-rejected\" width=\"{period:.3}\" height=\"{period:.3}\" patternUnits=\"userSpaceOnUse\" patternTransform=\"rotate(45)\"><rect width=\"{period:.3}\" height=\"{period:.3}\" fill=\"{red}\" fill-opacity=\"0.12\"/><path d=\"M0,0v{period:.3}\" stroke=\"{red}\" stroke-opacity=\"{hatch_opacity}\" stroke-width=\"1.4\"/></pattern></defs><rect x=\"{left:.3}\" y=\"{top:.3}\" width=\"{:.3}\" height=\"{:.3}\" fill=\"{}\" fill-opacity=\"{OUTSIDE_RANGE_OPACITY}\"/>",
        right - left,
        bottom - top,
        rgb(PHASE_COLOR)
    )
    .unwrap();
    let [x_low, x_high] = region.envelope[0];
    let [y_low, y_high] = region.envelope[1];
    let (a, b) = canvas.point(x_low, y_high);
    let (c, d) = canvas.point(x_high, y_low);
    let envelope = format!(
        "x=\"{a:.3}\" y=\"{b:.3}\" width=\"{:.3}\" height=\"{:.3}\"",
        c - a,
        d - b
    );
    write!(
        canvas.svg,
        "<rect {envelope} fill=\"{BACKGROUND}\"/><rect {envelope} fill=\"url(#classifier-rejected)\"/>"
    )
    .unwrap();
    // One path with all triangles avoids the seams of separately anti-aliased shapes.
    let mut path = String::new();
    for triangle in &region.filled_triangles {
        let [p, q, r] = triangle.map(|point| canvas.point(point[0], point[1]));
        write!(
            path,
            "M{:.3},{:.3}L{:.3},{:.3}L{:.3},{:.3}Z",
            p.0, p.1, q.0, q.1, r.0, r.1
        )
        .unwrap();
    }
    let tint = rgb(accepted_tint());
    write!(
        canvas.svg,
        "<path d=\"{path}\" fill=\"none\" stroke=\"{}\" stroke-width=\"{}\" stroke-linejoin=\"round\"/><path d=\"{path}\" fill=\"{tint}\" stroke=\"{tint}\" stroke-width=\"0.3\"/><rect {envelope} fill=\"none\" stroke=\"{}\" stroke-width=\"1\"/><rect x=\"{left:.3}\" y=\"{top:.3}\" width=\"{:.3}\" height=\"{:.3}\" fill=\"none\" stroke=\"{AXIS}\" stroke-width=\"{SPINE_PIXELS:.2}\"/>",
        rgb(BLUE),
        2.0 * BOUNDARY_WIDTH,
        rgb(PHASE_EDGE_COLOR),
        right - left,
        bottom - top
    )
    .unwrap();
}

/// Draw the white outline under a red cross of [`marker_svg`] at `(x, y)` with `radius`: the same
/// two strokes, 0.8 point (about 1.07 pixels) wider on each side, as in the Python views.
fn cross_outline_svg(svg: &mut String, x: f64, y: f64, radius: f64) {
    // The arm and stroke width of the cross of `marker_svg`.
    let arm = radius * 0.95;
    let width = (radius * 0.55).max(1.2) + 2.0 * 0.8 * 96.0 / 72.0;
    write!(
        svg,
        "<path d=\"M{:.2},{:.2}l{:.2},{:.2}M{:.2},{:.2}l{:.2},{:.2}\" stroke=\"{BACKGROUND}\" stroke-width=\"{width:.2}\" stroke-linecap=\"round\" fill=\"none\"/>",
        x - arm,
        y - arm,
        2.0 * arm,
        2.0 * arm,
        x - arm,
        y + arm,
        2.0 * arm,
        -2.0 * arm,
    )
    .unwrap();
}

/// Horizontal distance between the lines of the rejected-side hatch, as a fraction of the plot
/// width, as in the Python views.
const HATCH_SPACING: f64 = 0.025;

/// Smallest horizontal distance between the lines of the rejected-side hatch, in pixels: about
/// 0.1 inch at 100 pixels per inch, as in the Python views. In a narrow plot, closer lines would cover the
/// red crosses on the hatch.
const MIN_HATCH_DISTANCE: f64 = 9.6;

/// Visible width in pixels of the decision boundary of a two-dimensional classifier view and of
/// its legend key: the outer half of a stroke twice as wide. About the line width of the Python
/// view relative to the figure.
const BOUNDARY_WIDTH: f64 = 2.5;

/// Radius of the ring around a support vector, in class-marker radii; its legend key has the
/// same size.
const SUPPORT_RING_SCALE: f64 = 1.8;

/// Return legend entries in the row order of a two-column grid: `left` in the first column and
/// `right` in the second. An invisible entry fills a missing place, so each entry keeps its
/// column.
fn two_column_legend(left: Vec<LegendEntry>, right: Vec<LegendEntry>) -> Vec<LegendEntry> {
    let pad = || LegendEntry {
        text: String::new(),
        handle: Handle::Patch {
            fill: "none".into(),
            opacity: 0.0,
            stroke: None,
        },
    };
    let rows = left.len().max(right.len());
    let mut columns = [left, right];
    for column in &mut columns {
        column.resize_with(rows, pad);
    }
    let [left, right] = columns;
    left.into_iter()
        .zip(right)
        .flat_map(|(first, second)| [first, second])
        .collect()
}

/// Draw two-column classifier training designs as the accepted group, the rejected group, and
/// optional support-vector rings, optionally on the predicted sides of a decision region.
///
/// The figure shows the data that a classifier learned from; it does not evaluate the accuracy of
/// the classifier. Support vectors are the training rows that define the boundary of a fitted
/// support-vector machine.
///
/// `samples` holds finite training designs with two columns. `support_vectors` holds optional
/// finite support vectors in the coordinates of `samples`; a matrix without rows counts as none.
/// `decision_region` is an optional two-dimensional slice of [`crate::candidate_slice`] on the same
/// two coordinates. It is drawn under the markers, so the reader can check whether the boundary
/// separates the two groups: an opaque light green tint where the classifier accepts, a light red
/// fill with a red hatch where it rejects, a blue decision boundary between them, and grey outside
/// the queried envelope, the prediction range, which a thin grey outline marks. The plot area then
/// has a closed frame and no grid. Above 40 samples, the hatch is fainter.
/// `figure` sets the title, size, and `max_points`; `axes` sets the axis labels, axis limits, and
/// `equal_aspect`, as for [`crate::scatter_svg`]. The accepted group is drawn as green filled
/// circles, the rejected group as red crosses with a thin white outline (it cuts the hatch and the
/// decision boundary around each cross), and each support vector as a dark grey open ring
/// about 1.8 times the class-marker radius, drawn last. Above 40 samples, the markers and rings are
/// smaller and the rings lighter, so dense regions stay readable. The legend names
/// `accepted (label: <p>)`, the rejected text (`rejected (label: <o>)`, `rejected (other labels)`,
/// or `rejected (no other label)`), and `support vector` when one is supplied; each group text ends
/// with its count in parentheses, as in the scene legends. With a region, the legend has two
/// aligned columns: the region keys (`decision boundary (score 0)`,
/// `predicted accepted (score above 0)`, `predicted rejected (score below 0)`, and
/// `outside the prediction range (training extrema)`) on the left and the group texts on the
/// right.
/// Automatic axes include the support vectors and the envelope of the region. With
/// `axes.equal_aspect` set to `None`, the axes share one screen scale when both axis labels end
/// with the same unit in parentheses. `plotted` counts the training rows; `skipped` is zero,
/// because the samples must be finite, so the figure has no count note.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] when `figure` fails [`FigureOptions::validate`], `axes` fails
/// [`AxesOptions::validate`], or an axis scale is not linear; when the samples are not finite with
/// two columns; when `labels` break the rules of [`ClassLabels`] or do not have one entry per row;
/// when the support vectors have another column count or a nonfinite value; when the decision
/// region does not have two displayed coordinates with finite ordered envelope intervals; when the
/// training rows
/// plus support vectors exceed `max_points`; or when a label text is too long or holds characters
/// that XML forbids.
///
/// # Examples
///
/// Conversion from a `designopt_surrogate` support-vector classifier (`designopt-plotting` does not
/// depend on it):
///
/// ```text
/// let support = classifier.support_vectors();
/// let plot = classifier_training_svg(
///     samples.view(),
///     ClassLabels::Boolean { labels: &labels, positive_class: None },
///     support.map(|vectors| vectors.view()),
///     None,
///     &FigureOptions::default(),
///     &AxesOptions::default(),
/// )?;
/// ```
pub fn classifier_training_svg(
    samples: ArrayView2<'_, f64>,
    labels: ClassLabels<'_>,
    support_vectors: Option<ArrayView2<'_, f64>>,
    decision_region: Option<&CandidateSliceData>,
    figure: &FigureOptions,
    axes: &AxesOptions,
) -> Result<SvgPlot> {
    figure.validate()?;
    if let Some(region) = decision_region
        && (region.envelope.len() != 2
            || region
                .envelope
                .iter()
                .any(|&[low, high]| !(low.is_finite() && high.is_finite() && low < high)))
    {
        return Err(invalid(
            "decision region must be a two-dimensional slice with finite ordered envelope intervals",
        ));
    }
    axes.validate()?;
    require_linear_scales(axes)?;
    check_training_samples(samples, 2)?;
    let rows = samples.nrows();
    let groups = training_groups(labels, rows)?;
    let support = support_rows(support_vectors, 2)?;
    let support_count = support.map_or(0, |vectors| vectors.nrows());
    if rows
        .checked_add(support_count)
        .is_none_or(|count| count > figure.max_points)
    {
        return Err(invalid(
            "training samples and support vectors exceed max_points",
        ));
    }
    label_check(&groups.accepted_text)?;
    label_check(&groups.rejected_text)?;
    // Automatic axes cover the samples, the support vectors, and the region envelope.
    let values = |column: usize| {
        let mut values = samples.column(column).to_vec();
        if let Some(vectors) = support {
            values.extend(vectors.column(column));
        }
        if let Some(region) = decision_region {
            values.extend(region.envelope[column]);
        }
        values
    };
    let x = Axis::from_values(values(0).into_iter(), axes.x_limits);
    let y = Axis::from_values(values(1).into_iter(), axes.y_limits);
    let (radius, opacity) = scatter_marker(rows, figure.text());
    // Dense data get lighter, thinner rings, which scale with the smaller class markers.
    let (ring_color, ring_width) = if rows > 40 {
        (DENSE_SUPPORT_RING_COLOR, 1.0)
    } else {
        (NEUTRAL_COLOR, 1.25)
    };
    let mut regions = Vec::new();
    if decision_region.is_some() {
        for (text, handle) in [
            (
                "decision boundary (score 0)",
                Handle::Line {
                    color: BLUE,
                    width: BOUNDARY_WIDTH,
                    dash: None,
                    marker: None,
                    open: false,
                },
            ),
            (
                "predicted accepted (score above 0)",
                // The pale tint has a thin grey edge, so its key stays visible in a grey print;
                // the hatch marks the rejected key.
                Handle::Patch {
                    fill: rgb(accepted_tint()),
                    opacity: 1.0,
                    stroke: Some(PHASE_EDGE_COLOR),
                },
            ),
            (
                "predicted rejected (score below 0)",
                Handle::Patch {
                    fill: "url(#classifier-rejected)".into(),
                    opacity: 1.0,
                    stroke: None,
                },
            ),
            (
                "outside the prediction range (training extrema)",
                Handle::Patch {
                    fill: rgb(PHASE_COLOR),
                    opacity: OUTSIDE_RANGE_OPACITY,
                    stroke: Some(PHASE_EDGE_COLOR),
                },
            ),
        ] {
            regions.push(LegendEntry {
                text: text.into(),
                handle,
            });
        }
    }
    let mut legend = Vec::new();
    let accepted_count = groups.accepted.iter().filter(|&&accepted| accepted).count();
    legend.push(LegendEntry {
        text: escape(&format!("{} ({accepted_count})", groups.accepted_text)),
        handle: Handle::Marker {
            color: GOOD_COLOR,
            shape: Shape::Circle,
        },
    });
    legend.push(LegendEntry {
        text: escape(&format!(
            "{} ({})",
            groups.rejected_text,
            rows - accepted_count
        )),
        handle: Handle::Marker {
            color: BAD_COLOR,
            shape: Shape::Cross,
        },
    });
    if support.is_some() {
        legend.push(LegendEntry {
            text: format!("support vector ({support_count})"),
            handle: Handle::RingAround {
                color: ring_color,
                width: ring_width,
                scale: SUPPORT_RING_SCALE,
            },
        });
    }
    // With a region, the region keys take the first legend column and the design marks the
    // second, as in the Python view. A single-column figure stacks them in one column.
    let (legend, legend_columns) = if regions.is_empty() {
        (legend, None)
    } else if figure.column == crate::style::FigureColumn::Single {
        (regions.into_iter().chain(legend).collect(), Some(1))
    } else {
        (two_column_legend(regions, legend), Some(2))
    };
    let decor = Decor {
        legend,
        legend_columns,
        legend_column_groups: true,
        // The keys copy the plotted class radius; they stay opaque, so the key of a faint dense
        // class stays legible.
        legend_marker: Some((radius, 1.0)),
        equal_aspect: spatial_equal_aspect(axes),
        // A filled plot area has a closed frame and no grid, as in the Python view.
        grid: decision_region.is_none(),
        items: "training samples",
        ..Decor::default()
    };
    let mut canvas = Canvas::new(figure, axes, x, y, &decor)?;
    if let Some(region) = decision_region {
        draw_decision_region(&mut canvas, region, rows > 40);
    }
    // The accepted group first, then the rejected group, then the rings above both.
    for group in [true, false] {
        let (color, shape) = if group {
            (GOOD_COLOR, Shape::Circle)
        } else {
            (BAD_COLOR, Shape::Cross)
        };
        for (row, _) in samples
            .rows()
            .into_iter()
            .zip(&groups.accepted)
            .filter(|(_, accepted)| **accepted == group)
        {
            let (px, py) = canvas.point(row[0], row[1]);
            if !group {
                cross_outline_svg(&mut canvas.svg, px, py, radius);
            }
            marker_svg(&mut canvas.svg, shape, px, py, radius, color, opacity);
        }
    }
    if let Some(vectors) = support {
        for row in vectors.rows() {
            let (px, py) = canvas.point(row[0], row[1]);
            open_marker_svg(
                &mut canvas.svg,
                Shape::Circle,
                px,
                py,
                SUPPORT_RING_SCALE * radius,
                ring_color,
                ring_width,
                None,
                1.0,
            );
        }
    }
    // The samples are finite, so nothing is omitted and the figure needs no count note.
    Ok(canvas.finish_with_note("", rows, 0))
}

/// Return three-column classifier training designs as scene points: the accepted group, the
/// rejected group, and optional support-vector markers, for composition with a decision-boundary
/// scene.
///
/// The groups and their legend texts are those of [`classifier_training_svg`]. `samples` holds
/// finite training designs with three columns; `support_vectors` holds optional finite support
/// vectors with three columns, and a matrix without rows counts as none.
///
/// The result has no title, axis limits, lines, or triangles. Its points are, in this order: the
/// accepted rows as green ([`GOOD_COLOR`]) discs, the rejected rows as red ([`BAD_COLOR`])
/// crosses, both with [`PointRole::Design`], and one open ring per support vector (1.8 times the
/// class-marker radius) with [`PointRole::Mark`], so the count note counts each design once. The
/// ring is dark grey, and a lighter grey above 40 samples, as in [`classifier_training_svg`]; it
/// hides nothing behind it, and a ring at a training row sorts at the same depth after the class
/// marker, so it circles it. `Scene3d::legend` holds one counted [`SceneSymbol::Point`] entry per
/// group, with `support vector` only when one is supplied.
///
/// To compose a figure, extend the vectors of one scene, for example the triangles of
/// [`crate::candidate_slice_scene`] or [`crate::isosurface_scene`], with these points and legend
/// entries, and render the result with [`crate::scene3d_svg`].
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] when the samples are not finite with three columns, and for
/// the label, support-vector, and text errors of [`classifier_training_svg`].
pub fn classifier_training_scene(
    samples: ArrayView2<'_, f64>,
    labels: ClassLabels<'_>,
    support_vectors: Option<ArrayView2<'_, f64>>,
) -> Result<Scene3d> {
    check_training_samples(samples, 3)?;
    let groups = training_groups(labels, samples.nrows())?;
    let support = support_rows(support_vectors, 3)?;
    label_check(&groups.accepted_text)?;
    label_check(&groups.rejected_text)?;
    let (radius, _) = scatter_marker(samples.nrows(), FigureText::STANDARD);
    let position = |row: ArrayView1<'_, f64>| [row[0], row[1], row[2]];
    let mut scene = Scene3d::default();
    for (group, color, marker) in [
        (true, GOOD_COLOR, SceneMarker::Disc),
        (false, BAD_COLOR, SceneMarker::Cross),
    ] {
        scene.points.extend(
            samples
                .rows()
                .into_iter()
                .zip(&groups.accepted)
                .filter(|(_, accepted)| **accepted == group)
                .map(|(row, _)| Point3d {
                    position: position(row),
                    color,
                    radius,
                    opacity: 1.0,
                    marker,
                    role: PointRole::Design,
                }),
        );
    }
    // Support rings come after the class points, so a ring of equal depth circles its marker.
    let ring_color = if samples.nrows() > 40 {
        DENSE_SUPPORT_RING_COLOR
    } else {
        NEUTRAL_COLOR
    };
    if let Some(vectors) = support {
        scene
            .points
            .extend(vectors.rows().into_iter().map(|row| Point3d {
                position: position(row),
                color: ring_color,
                radius: SUPPORT_RING_SCALE * radius,
                opacity: 1.0,
                marker: SceneMarker::Ring,
                role: PointRole::Mark,
            }));
    }
    scene.legend.push(SceneLegendEntry {
        label: groups.accepted_text,
        color: GOOD_COLOR,
        symbol: SceneSymbol::Point,
        count: true,
    });
    scene.legend.push(SceneLegendEntry {
        label: groups.rejected_text,
        color: BAD_COLOR,
        symbol: SceneSymbol::Point,
        count: true,
    });
    if support.is_some() {
        scene.legend.push(SceneLegendEntry {
            label: "support vector".into(),
            color: ring_color,
            symbol: SceneSymbol::Point,
            count: true,
        });
    }
    Ok(scene)
}

// One value per measure of the two regression metrics that a cross-validation figure displays.
#[derive(Clone, Copy, Debug)]
pub struct RegressionMetricsView<'a> {
    /// Coefficient of determination of each measure; any value. A nonfinite value reads
    /// `unavailable`.
    pub r_squared: ArrayView1<'a, f64>,
    /// Root mean squared error of each measure; any value. A nonfinite value reads `unavailable`.
    pub rmse: ArrayView1<'a, f64>,
}

/// A cross-validation result as plain views: the held-out predictions, their folds, and the
/// metrics that the figure displays.
#[derive(Clone, Copy, Debug)]
pub struct CrossValidationData<'a> {
    /// Observed measures, one row per held-out design and one column per measure. A row whose
    /// observation or prediction is not finite is omitted from its panel and counted.
    pub true_measures: ArrayView2<'a, f64>,
    /// Held-out predictions with the shape of `true_measures`: each row predicted by a model fitted
    /// without the fold of that row.
    pub predictions: ArrayView2<'a, f64>,
    /// Zero-based fold of each row.
    pub fold_index: &'a [usize],
    /// Pooled out-of-fold metrics of every measure.
    pub metrics: RegressionMetricsView<'a>,
    /// Metrics of each fold, indexed by the zero-based fold; `None` reads `unavailable`.
    pub fold_metrics: &'a [Option<RegressionMetricsView<'a>>],
}

/// Panel layout of a cross-validation figure.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CrossValidationPanels {
    /// One panel per measure with the held-out rows of all folds. This is the default.
    #[default]
    Pooled,
    /// One panel per measure and fold with the held-out rows of that fold.
    PerFold,
}

impl CrossValidationPanels {
    /// Return the shared name: `"pooled"` or `"per-fold"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Pooled => "pooled",
            Self::PerFold => "per-fold",
        }
    }

    /// Return the layout that `name` selects under the choice-name rule of
    /// [`designopt_core::choice_names`], or `None` for another name. No alias applies.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["pooled", "per-fold"]) {
            Some("pooled") => Some(Self::Pooled),
            Some("per-fold") => Some(Self::PerFold),
            _ => None,
        }
    }
}

/// Layout, names, metrics, residual panels, and size of a cross-validation figure.
#[derive(Clone, Debug)]
pub struct CrossValidationPlotOptions {
    /// Panel layout. Default: [`CrossValidationPanels::Pooled`].
    pub panels: CrossValidationPanels,
    /// Display names of the measures, one per column. Default: `None`, which writes "$f_{1}$", "$f_{2}$",
    /// and so on.
    pub measure_names: Option<Vec<String>>,
    /// Draw the dotted identity line (exact prediction) across each panel and the zero line of
    /// each residual panel. Default: `true`.
    pub show_reference_line: bool,
    /// Write the coefficient of determination and the root mean squared error above each panel:
    /// the pooled metrics, or with `PerFold` the metrics of the fold of the panel. Default: `true`.
    pub show_metrics: bool,
    /// Add a residual panel below each comparison panel: the held-out prediction minus the
    /// observation against the observation. Default: `false`.
    pub show_residuals: bool,
    /// Largest number of panels per row, at least 1: measures with `Pooled`, folds with `PerFold`,
    /// where each measure starts a new row. Default: `5`, so five folds take one row per measure.
    pub max_columns: usize,
    /// Width in pixels of one panel, at least 180. The data area is the largest square that fits
    /// the panel, beside the tick labels (about 80 pixels) and the right margin (24 pixels).
    /// Default: `360`.
    pub panel_width: u32,
    /// Height in pixels of one comparison panel, at least 200; a residual panel adds about half of
    /// the data height below it. Default: `360`.
    pub panel_height: u32,
    /// Maximum number of drawn markers over all panels, positive: one per finite pair of
    /// observation and prediction, and with residual panels one more per finite residual. A larger
    /// figure is an input error. Default: `100_000`.
    pub max_points: usize,
}

impl Default for CrossValidationPlotOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            panels: CrossValidationPanels::Pooled,
            measure_names: None,
            show_reference_line: true,
            show_metrics: true,
            show_residuals: false,
            max_columns: 5,
            panel_width: 360,
            panel_height: 360,
            max_points: 100_000,
        }
    }
}

impl CrossValidationPlotOptions {
    /// Check the options that do not depend on the data. [`cross_validation_svg`] checks the rest.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for a zero column limit, a panel narrower than 180 or
    /// lower than 200 pixels, a zero marker limit, or a name longer than 4096 bytes or with a
    /// character that XML forbids.
    pub fn validate(&self) -> Result<()> {
        if self.max_columns == 0 {
            return Err(invalid("max_columns must be positive"));
        }
        if self.panel_width < 180 || self.panel_height < 200 {
            return Err(invalid(
                "panel_width must be at least 180 and panel_height at least 200",
            ));
        }
        if self.max_points == 0 {
            return Err(invalid("max_points must be positive"));
        }
        for name in self.measure_names.iter().flatten() {
            label_check(name)?;
        }
        Ok(())
    }
}

/// One comparison panel of a cross-validation figure: its measure, its fold, and its grid place.
struct FoldCell {
    /// Zero-based measure column.
    measure: usize,
    /// Zero-based fold of the shown rows, or `None` for all rows (pooled layout).
    fold: Option<usize>,
    /// Zero-based grid row.
    row: usize,
    /// Zero-based grid column.
    column: usize,
    /// The panel labels the vertical axis (left edge of its block).
    left: bool,
    /// The panel labels the horizontal axis (no panel of its measure below it).
    bottom: bool,
}

/// Return the marker radius in pixels and the opacity of the held-out predictions of a
/// cross-validation figure with `count` rows.
///
/// Up to 40 rows, a marker has the table radius of `text` at opacity 0.9. Up to 200 rows, it has
/// half that area at 0.6; above, a quarter at 0.5. Each marker has a darker outline of its own
/// color, so overlapping predictions stay countable.
fn held_out_marker(count: usize, text: FigureText) -> (f64, f64) {
    let radius = text.marker_radius();
    if count <= 40 {
        (radius, 0.9)
    } else if count <= 200 {
        (radius * 0.5_f64.sqrt(), 0.6)
    } else {
        (0.5 * radius, 0.5)
    }
}

/// Compare held-out predictions with observations: one panel per measure, or one panel per
/// measure and fold.
///
/// A held-out prediction comes from a model fitted without the fold of its row, so the distance of
/// a point from the identity line is an out-of-fold prediction error in the units of the measure.
/// Fold metrics show how much this error varies between folds: a fold whose rows lie in a region
/// that the other folds do not cover can have a much larger error. A pooled metric averages over
/// all folds and hides that spread. The residual panel enlarges the vertical scale of the errors,
/// so it shows a trend with the observed value or a spread that grows with the response.
///
/// The figure uses the default text sizes of [`FigureOptions`] and the
/// [`crate::TextInterpreter::Tex`] markup. The metrics are displayed as supplied, never
/// recomputed.
///
/// # Figure
///
/// - `Pooled`: one panel per measure with all rows, at most `max_columns` per row.
/// - `PerFold`: one block of panels per measure, in column order. The folds are the sorted distinct
///   values of `fold_index`; the panel of fold `k` shows the rows with `fold_index == k`. Folds run
///   left to right, at most `max_columns` per row, and each measure starts a new row.
///
/// Each panel plots the predicted against the observed values with one screen scale on both
/// axes. All panels of one measure share one base range: the finite observed and predicted
/// values, padded by 5 % of their span (5 % of `max(|value|, 1)` for a constant value). The data
/// area is square, and both axes show the base range. A figure higher than `√2` times its width
/// takes the standard height of [`FigureShape`], `φ` times its width: the comparison data areas
/// of every grid row grow by an equal whole-pixel share of the missing height, or shrink when
/// the figure is up to 5 % higher. The longer side of such a data area shows a wider range around
/// the center of the base range. A figure more than 5 % higher than `φ` times its width keeps its
/// height. So does a figure whose base range cannot be widened exactly within `f64`, such as
/// a range near `f64::MAX` or among subnormal values: truthful axes come first, so such a figure
/// can lie between `√2` and `φ` times its width. With
/// `show_metrics`, the panel title holds `R² = <value>, RMSE = <value>` with three significant
/// digits, after `<name>: ` (`Pooled`) or `fold <k + 1>: ` (`PerFold`). In a grid of four or more
/// columns, the RMSE takes a second title line. A title wider than its panel also breaks, and
/// the panel grows by that line, so its data area keeps its size. `R² = 1 − <gap>` is written for
/// `0.995 <= R² < 1`, so the digits of a near-perfect fit stay visible. A nonfinite value or a
/// `None` fold record reads `unavailable`. Without `show_metrics`, a `PerFold` panel title is
/// `fold <k + 1>`, and a `Pooled` panel has none. With `PerFold` and `show_metrics`, a note line
/// under the panels gives the pooled metrics of each measure:
/// `all folds pooled: <name>: R² = ..., RMSE = ...; ...`. With `show_metrics`, the note line
/// `RMSE: root-mean-square error` follows. The count note below the panels appears only when a marker was omitted. The axes read
/// `predicted <name>` and
/// `observed <name>`. The legend reads `held-out prediction (<n> samples, <K> folds)` and, with
/// the identity line, `predicted = observed`.
///
/// With `show_residuals`, each comparison panel has a residual panel below it on the same
/// horizontal axis: the held-out prediction minus the observation, against the observation. The
/// residual panels of one measure share the symmetric range `±1.1` times the largest finite error
/// (`±1` when that is zero). Their vertical axis reads `error in <name>`, and a note reads
/// `error = held-out prediction − observation`.
///
/// `plotted` counts every drawn marker over all panels, so with `show_residuals` a row counts in
/// its comparison panel and in its residual panel. `skipped` counts the omitted markers in the same
/// way: a row whose observation or prediction is not finite, and a residual that is not finite
/// (also when the difference overflows `f64`).
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] when:
/// - `options` fail [`CrossValidationPlotOptions::validate`];
/// - the arrays differ in shape or have no columns, or `fold_index` has another length;
/// - the names or a metric view do not have one entry per measure;
/// - with `PerFold`, the data have no rows, or, with `show_metrics`, `fold_metrics` does not have
///   one record per fold up to the largest fold;
/// - there are more than 64 comparison panels, or the drawn markers exceed `max_points`;
/// - a panel is too small for its tick labels.
///
/// # Examples
///
/// Conversion from a `designopt_surrogate` cross-validation result (`designopt-plotting` does not
/// depend on it):
///
/// ```text
/// let view = |m: &RegressionMetrics| RegressionMetricsView {
///     r_squared: m.r_squared.view(),
///     rmse: m.rmse.view(),
/// };
/// let folds: Vec<Option<RegressionMetricsView>> =
///     result.fold_metrics.iter().map(|m| m.as_ref().map(view)).collect();
/// let data = CrossValidationData {
///     true_measures: result.true_measures.view(),
///     predictions: result.predictions.view(),
///     fold_index: &result.fold_index,
///     metrics: view(&result.metrics),
///     fold_metrics: &folds,
/// };
/// let plot = cross_validation_svg(&data, &CrossValidationPlotOptions::default())?;
/// ```
pub fn cross_validation_svg(
    data: &CrossValidationData<'_>,
    options: &CrossValidationPlotOptions,
) -> Result<SvgPlot> {
    // 1. Validate the options and the data.
    options.validate()?;
    let (rows, measures) = data.true_measures.dim();
    if measures == 0 || data.predictions.dim() != (rows, measures) {
        return Err(invalid(
            "true measures and predictions must have equal shapes with at least one measure column",
        ));
    }
    if data.fold_index.len() != rows {
        return Err(invalid("fold_index must hold one fold per row"));
    }
    let names = column_names(options.measure_names.as_deref(), measures, "f", "measure")?;
    let complete = |metrics: &RegressionMetricsView<'_>| {
        metrics.r_squared.len() == measures && metrics.rmse.len() == measures
    };
    if !complete(&data.metrics) || data.fold_metrics.iter().flatten().any(|m| !complete(m)) {
        return Err(invalid(
            "regression metrics must hold one value per measure",
        ));
    }
    let folds: Vec<usize> = data
        .fold_index
        .iter()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let per_fold = options.panels == CrossValidationPanels::PerFold;
    if per_fold {
        if rows == 0 {
            return Err(invalid("per-fold panels need at least one held-out row"));
        }
        // The fold metrics are indexed by the zero-based fold.
        let needed = folds.last().and_then(|last| last.checked_add(1));
        if options.show_metrics && needed != Some(data.fold_metrics.len()) {
            return Err(invalid("fold_metrics must hold one record per fold"));
        }
    }

    // 2. Grid cells: one block of rows per measure (per fold) or one panel per measure (pooled).
    let mut cells = Vec::new();
    if per_fold {
        let columns = folds.len().min(options.max_columns);
        let block_rows = folds.len().div_ceil(columns);
        for measure in 0..measures {
            for (position, &fold) in folds.iter().enumerate() {
                cells.push(FoldCell {
                    measure,
                    fold: Some(fold),
                    row: measure * block_rows + position / columns,
                    column: position % columns,
                    left: position % columns == 0,
                    bottom: position + columns >= folds.len(),
                });
                if cells.len() > 64 {
                    return Err(invalid("cross-validation figures hold at most 64 panels"));
                }
            }
        }
    } else {
        if measures > 64 {
            return Err(invalid("cross-validation figures hold at most 64 panels"));
        }
        let columns = measures.min(options.max_columns);
        cells.extend((0..measures).map(|measure| FoldCell {
            measure,
            fold: None,
            row: measure / columns,
            column: measure % columns,
            left: true,
            bottom: true,
        }));
    }
    // The budget counts the markers that step 5 draws, with its admission rule. Each row lies in
    // one panel of each measure.
    let residuals = options.show_residuals;
    let markers: usize = data
        .true_measures
        .iter()
        .zip(data.predictions.iter())
        .map(|(&observed, &prediction)| {
            let (comparison, residual) = drawn_markers(observed, prediction);
            usize::from(comparison) + usize::from(residuals && residual)
        })
        .sum();
    if markers > options.max_points {
        return Err(invalid(
            "cross-validation markers over all panels exceed max_points",
        ));
    }

    // 3. One shared range per measure, and one symmetric residual range per measure.
    let truth = data.true_measures;
    let predicted = data.predictions;
    let ranges: Vec<Option<Axis>> = (0..measures)
        .map(|measure| {
            shared_range(
                truth
                    .column(measure)
                    .iter()
                    .chain(predicted.column(measure))
                    .copied(),
            )
        })
        .collect();
    let reaches: Vec<f64> = (0..measures)
        .map(|measure| {
            residual_reach(
                truth
                    .column(measure)
                    .iter()
                    .zip(predicted.column(measure))
                    .map(|(t, p)| p - t),
            )
        })
        .collect();

    // 4. Layout: every panel has the vertical tick labels and the label band, and a square data area.
    let unit = Axis {
        low: 0.0,
        high: 1.0,
    };
    let residual_axes: Vec<Axis> = reaches
        .iter()
        .map(|&reach| Axis {
            low: -reach,
            high: reach,
        })
        .collect();
    // The view draws the default text sizes of `FigureOptions`; its panels use the same defaults.
    let text = FigureText::STANDARD;
    let gutter = (ranges
        .iter()
        .map(|range| range.unwrap_or(unit))
        .chain(residual_axes.iter().copied().filter(|_| residuals))
        .map(|axis| Ticks::new(axis, TICKS, false).max_width(text.axes))
        .fold(0.0, f64::max)
        + 14.0
        + (text.label + 10.0)
        + 10.0)
        .ceil();
    let titled = per_fold || options.show_metrics;
    // The fit title is a panel caption, at the axis-label size, as in DesignOptPy. Its last line
    // stands `TITLE_GAP` pixels above the data area, so the title groups with its own plot and not
    // with the axis label of the plot above it.
    let top_band = |title_lines: f64| {
        if titled {
            TITLE_GAP + title_lines * (text.label + 4.0) + 4.0
        } else {
            f64::from(TOP_BAND)
        }
    };
    let bottom_band = f64::from(if residuals { INNER_BAND } else { BOTTOM_BAND });
    let data_side = |top_band: f64| {
        (f64::from(options.panel_width) - gutter - RIGHT_MARGIN)
            .min(f64::from(options.panel_height) - top_band - bottom_band)
            .floor()
    };
    // Rows of four or more panels break each metrics title after R², as in the Python view, so a
    // row of five folds keeps the panel width of a smaller grid. A title wider than its data area
    // and the two right margins also breaks there, because the title is centered on the data area.
    let grid_columns = cells.iter().map(|cell| cell.column + 1).max().unwrap_or(1);
    let widest_title = || {
        cells
            .iter()
            .map(|cell| {
                let measure = cell.measure;
                let title = match cell.fold {
                    None => format!(
                        "{}: {}",
                        names[measure],
                        fit_text(Some((
                            data.metrics.r_squared[measure],
                            data.metrics.rmse[measure]
                        )))
                    ),
                    Some(fold) => format!(
                        "fold {}: {}",
                        fold + 1,
                        fit_text(
                            data.fold_metrics[fold]
                                .as_ref()
                                .map(|m| (m.r_squared[measure], m.rmse[measure]))
                        )
                    ),
                };
                text_width(&text.markup(&title), text.label)
            })
            .fold(0.0, f64::max)
    };
    let one_line_side = data_side(top_band(1.0));
    let too_wide = options.show_metrics && widest_title() > one_line_side + 2.0 * RIGHT_MARGIN;
    let two_line = options.show_metrics && (grid_columns >= 4 || too_wide);
    let top_band = top_band(if two_line { 2.0 } else { 1.0 });
    // A title that breaks because it is too wide keeps the data area of one title line, and the
    // panel grows by the second line: in a low panel, a smaller square could fall below the
    // smallest data area.
    let side = if two_line && too_wide {
        one_line_side
    } else {
        data_side(top_band)
    };
    let residual_height = (side / 2.0).max(60.0).floor();
    let cell_width = (gutter + side + RIGHT_MARGIN).max(0.0) as u32;
    let (radius, opacity) = held_out_marker(rows, text);
    let blue = item_color(0);
    let edge = Some(darker_color(blue, 0.6));
    let neutral = rgb(NEUTRAL_COLOR);
    let reference = |canvas: &mut Canvas, from: (f64, f64), to: (f64, f64)| {
        let (x0, y0) = canvas.point(from.0, from.1);
        let (x1, y1) = canvas.point(to.0, to.1);
        write!(
            canvas.svg,
            "<path d=\"M{x0:.3},{y0:.3}L{x1:.3},{y1:.3}\" fill=\"none\" stroke=\"{neutral}\" stroke-width=\"1.4\" stroke-dasharray=\"1.5 3\"/>"
        )
        .unwrap();
    };

    // 5. Draw each comparison panel and its residual panel as documents of their own. The
    // comparison data areas of grid row `r` are `extra[r]` pixels higher than the square (lower
    // when negative). The longer side of such a data area then shows a wider range around the
    // center of the shared range, so both axes keep one screen scale. The output: the grid row,
    // grid column, and panels of each stack (tops relative to the stack), the drawn and the
    // omitted markers, and whether the first panel draws the reference line.
    let items = "held-out predictions";
    type Stacks = Vec<(usize, usize, Vec<GridCell>)>;
    let draw_stacks = |extra: &[f64]| -> Result<(Stacks, usize, usize, bool)> {
        let mut stacks: Stacks = Vec::new();
        let (mut plotted, mut skipped) = (0_usize, 0_usize);
        let mut first_line = false;
        for (index, cell) in cells.iter().enumerate() {
            let measure = cell.measure;
            let name = &names[measure];
            let shown: Vec<usize> = (0..rows)
                .filter(|&row| cell.fold.is_none_or(|fold| data.fold_index[row] == fold))
                .collect();
            let axis = ranges[measure].unwrap_or(unit);
            let high = side + extra[cell.row];
            // Step 7 draws a changed height only when `widened` accepts every range.
            let (x_axis, y_axis) = if high > side {
                (axis, widened(axis, high / side).unwrap_or(axis))
            } else if high < side {
                (widened(axis, side / high).unwrap_or(axis), axis)
            } else {
                (axis, axis)
            };
            let fit = |metrics: Option<&RegressionMetricsView<'_>>| {
                let fit = fit_text(metrics.map(|m| (m.r_squared[measure], m.rmse[measure])));
                if two_line {
                    fit.replacen(", ", "\n", 1)
                } else {
                    fit
                }
            };
            let note = match (cell.fold, options.show_metrics) {
                (None, true) => format!("{name}: {}", fit(Some(&data.metrics))),
                (None, false) => String::new(),
                (Some(fold), true) => format!(
                    "fold {}: {}",
                    fold + 1,
                    fit(data.fold_metrics[fold].as_ref())
                ),
                (Some(fold), false) => format!("fold {}", fold + 1),
            };
            let fold_name = cell
                .fold
                .map_or_else(String::new, |fold| format!("fold {}: ", fold + 1));
            let panel = FigureOptions {
                title: String::new(),
                width: cell_width,
                height: (top_band + high + bottom_band) as u32,
                text_font_size: text.axes,
                ..FigureOptions::default()
            };
            let panel_axes = AxesOptions {
                x_label: if cell.bottom && !residuals {
                    format!("observed {name}")
                } else {
                    String::new()
                },
                y_label: if cell.left {
                    format!("predicted {name}")
                } else {
                    String::new()
                },
                x_limits: Some((x_axis.low, x_axis.high)),
                y_limits: Some((y_axis.low, y_axis.high)),
                ..AxesOptions::default()
            };
            // The panel title is drawn here, centered on the data area as the axis label; the
            // method note of the frame is centered on the whole panel. The band above the data
            // area is the one that the note would take.
            let decor = Decor {
                left_margin: Some(gutter),
                x_tick_labels: !residuals,
                reserve_x_label: !residuals,
                tick_count: Some(TICKS),
                top_band: Some(top_band),
                // Observed and predicted share one range and one screen scale, so the reference
                // line has slope 45 degrees and a vertical error has its true length.
                equal_aspect: true,
                items,
                name: Some(format!(
                    "{fold_name}predicted {name} against observed {name}"
                )),
                // The figure writes one count note under all panels.
                count_note: crate::frame::CountNote::InFigure,
                ..Decor::default()
            };
            let mut canvas = Canvas::new(&panel, &panel_axes, x_axis, y_axis, &decor)?;
            let mut title = String::new();
            let title_lines: Vec<&str> = note.split('\n').filter(|_| !note.is_empty()).collect();
            let lines = title_lines.len();
            for (line, text_line) in title_lines.into_iter().enumerate() {
                write!(
                title,
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"{FONT_FAMILY}\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{}</text>",
                canvas.left + canvas.width / 2.0,
                canvas.top - TITLE_GAP - (lines - 1 - line) as f64 * (canvas.text.label + 4.0),
                canvas.text.label,
                text.markup(text_line)
            )
            .unwrap();
            }
            let line = options.show_reference_line && ranges[measure].is_some();
            if index == 0 {
                first_line = line;
            }
            if line {
                reference(&mut canvas, (axis.low, axis.low), (axis.high, axis.high));
            }
            let (mut drawn, mut omitted) = (0, 0);
            for &row in &shown {
                let (observed, prediction) = (truth[[row, measure]], predicted[[row, measure]]);
                if drawn_markers(observed, prediction).0 {
                    let (px, py) = canvas.point(observed, prediction);
                    marker_with_edge(
                        &mut canvas.svg,
                        Shape::Circle,
                        px,
                        py,
                        radius,
                        blue,
                        opacity,
                        edge,
                    );
                    drawn += 1;
                } else {
                    omitted += 1;
                }
            }
            let height = canvas.figure_height;
            let plot = canvas.finish(drawn, omitted);
            let mut stack = vec![GridCell {
                content: panel_content(&plot, "") + &title,
                left: 0.0,
                top: 0.0,
                width: panel.width,
                height: height as u32,
            }];
            plotted += drawn;
            skipped += omitted;
            if residuals {
                let errors = residual_axes[measure];
                let panel = FigureOptions {
                    title: String::new(),
                    width: cell_width,
                    height: TOP_BAND + residual_height as u32 + BOTTOM_BAND,
                    ..FigureOptions::default()
                };
                let panel_axes = AxesOptions {
                    x_label: if cell.bottom {
                        format!("observed {name}")
                    } else {
                        String::new()
                    },
                    y_label: if cell.left {
                        format!("error in {name}")
                    } else {
                        String::new()
                    },
                    x_limits: Some((x_axis.low, x_axis.high)),
                    y_limits: Some((errors.low, errors.high)),
                    ..AxesOptions::default()
                };
                let decor = Decor {
                    left_margin: Some(gutter),
                    reserve_x_label: true,
                    tick_count: Some(TICKS),
                    items,
                    name: Some(format!(
                        "{fold_name}error in {name} against observed {name}"
                    )),
                    count_note: crate::frame::CountNote::InFigure,
                    ..Decor::default()
                };
                let mut canvas = Canvas::new(&panel, &panel_axes, x_axis, errors, &decor)?;
                if options.show_reference_line {
                    reference(&mut canvas, (axis.low, 0.0), (axis.high, 0.0));
                }
                let (mut drawn, mut omitted) = (0, 0);
                for &row in &shown {
                    let (observed, prediction) = (truth[[row, measure]], predicted[[row, measure]]);
                    if drawn_markers(observed, prediction).1 {
                        let (px, py) = canvas.point(observed, prediction - observed);
                        marker_with_edge(
                            &mut canvas.svg,
                            Shape::Circle,
                            px,
                            py,
                            radius,
                            blue,
                            opacity,
                            edge,
                        );
                        drawn += 1;
                    } else {
                        omitted += 1;
                    }
                }
                let height = canvas.figure_height;
                let plot = canvas.finish(drawn, omitted);
                stack.push(GridCell {
                    content: panel_content(&plot, ""),
                    left: 0.0,
                    top: f64::from(stack[0].height),
                    width: panel.width,
                    height: height as u32,
                });
                plotted += drawn;
                skipped += omitted;
            }
            stacks.push((cell.row, cell.column, stack));
        }
        Ok((stacks, plotted, skipped, first_line))
    };
    let grid_rows = cells.iter().map(|cell| cell.row + 1).max().unwrap_or(0);
    let (mut stacks, plotted, skipped, first_line) = draw_stacks(&vec![0.0; grid_rows])?;

    // 6. The legend above the panels, the residual note and the count note under them.
    let mut legend = vec![LegendEntry {
        text: format!(
            "held-out prediction ({}, {})",
            counted(rows, "sample"),
            counted(folds.len(), "fold")
        ),
        handle: Handle::OutlinedMarker {
            color: blue,
            shape: Shape::Circle,
        },
    }];
    if first_line {
        legend.push(LegendEntry {
            text: "predicted = observed".into(),
            handle: Handle::Line {
                color: NEUTRAL_COLOR,
                width: 1.4,
                dash: Some("1.5 3"),
                marker: None,
                open: false,
            },
        });
    }
    // Per-fold panels show the metrics of one fold; the footer line under the panels gives the
    // pooled metrics of every measure, as in the Python view, so the reader can compare each
    // fold with the whole. The measure names carry markup, such as the default `$f_{1}$`.
    let mut footer = Vec::new();
    if per_fold && options.show_metrics {
        footer.push(text.markup(&format!(
            "all folds pooled: {}",
            (0..measures)
                .map(|measure| format!(
                    "{}: {}",
                    names[measure],
                    fit_text(Some((
                        data.metrics.r_squared[measure],
                        data.metrics.rmse[measure]
                    )))
                ))
                .collect::<Vec<_>>()
                .join("; ")
        )));
    }
    if options.show_metrics {
        // The panel titles use the abbreviation; it is defined once, under the panels.
        footer.push("RMSE: root-mean-square error".into());
    }
    if residuals {
        footer.push("error = held-out prediction − observation".into());
    }
    // 7. Place the stacks: one row height for each grid row, one width for every column.
    let place = |stacks: &Stacks| -> Vec<GridCell> {
        let mut row_heights = vec![0.0_f64; grid_rows];
        for (row, _, stack) in stacks {
            let height = stack
                .iter()
                .map(|cell| cell.top + f64::from(cell.height))
                .fold(0.0, f64::max);
            row_heights[*row] = row_heights[*row].max(height);
        }
        let mut grid = Vec::new();
        for (row, column, stack) in stacks {
            let top: f64 = row_heights[..*row].iter().sum();
            for cell in stack {
                grid.push(GridCell {
                    content: cell.content.clone(),
                    left: *column as f64 * f64::from(cell_width),
                    top: top + cell.top,
                    width: cell.width,
                    height: cell.height,
                });
            }
        }
        grid
    };
    let count = if skipped > 0 {
        count_note(items, plotted, skipped)
    } else {
        String::new()
    };
    let compose = |cells: Vec<GridCell>| {
        compose_figure(ComposedFigure {
            name: "Cross-validation predictions",
            text,
            title: String::new(),
            header_notes: Vec::new(),
            legend: legend.clone(),
            legend_marker: Some((radius, opacity)),
            definitions: String::new(),
            cells,
            footer_notes: footer.clone(),
            // The count note appears only when a row was omitted, so a complete figure carries
            // no implementation counts.
            count_note: count.clone(),
        })
    };
    let mut svg = compose(place(&stacks));
    // A figure higher than the ISO portrait shape takes the standard height of `FigureShape`:
    // the comparison data areas of every grid row grow by an equal share of the missing height,
    // or shrink when the figure is at most `TIGHTENING` higher than that height. The width stays.
    let root = &svg[..svg.find('>').expect("a composed figure has a root")];
    let size = |name: &str| crate::panels::dimension(root, name);
    let [width, height] = [f64::from(size("width")?), f64::from(size("height")?)];
    if height > ISO_RATIO * width + 0.5 {
        let target = f64::from(nearest_shape_height(width as u32, height));
        if height <= (1.0 + TIGHTENING) * target {
            // Whole pixels per row; the first rows take the remainder.
            let change = (target - height).round();
            let share = (change / grid_rows as f64).floor();
            let rest = change - share * grid_rows as f64;
            let extra: Vec<f64> = (0..grid_rows)
                .map(|row| share + f64::from(u8::from((row as f64) < rest)))
                .collect();
            // A range that `widened` rejects cannot fill a changed data area at one screen
            // scale; the figure then keeps its natural height.
            let exact = extra.iter().filter(|&&e| e != 0.0).all(|&e| {
                let factor = ((side + e) / side).max(side / (side + e));
                ranges
                    .iter()
                    .all(|range| widened(range.unwrap_or(unit), factor).is_some())
            });
            if exact {
                stacks = draw_stacks(&extra)?.0;
                svg = compose(place(&stacks));
            }
        }
    }
    Ok(SvgPlot {
        svg: crate::coordinate_band::bound_coordinates(svg),
        plotted,
        skipped,
        hidden_back_faces: 0,
    })
}

/// Return `axis` widened by `factor` (greater than 1) around its midpoint, or `None` when the
/// widened range is not finite, does not contain `axis`, or is not `factor` times as wide within
/// a relative `1e-9`.
///
/// The check is the guarantee: rounding near `f64::MAX` or among subnormal values can move or
/// narrow the computed ends, and the caller then keeps the natural height.
fn widened(axis: Axis, factor: f64) -> Option<Axis> {
    let center = 0.5 * axis.low + 0.5 * axis.high;
    let half = (0.5 * axis.high - 0.5 * axis.low) * factor;
    let (low, high) = (center - half, center + half);
    let ratio = (0.5 * high - 0.5 * low) / (0.5 * axis.high - 0.5 * axis.low);
    let exact = low.is_finite()
        && high.is_finite()
        && low <= axis.low
        && high >= axis.high
        && (ratio - factor).abs() <= 1e-9 * factor;
    exact.then_some(Axis { low, high })
}

/// Return the fit text of a cross-validation panel title: `R² = <value>, RMSE = <value>` with
/// three significant digits, or `R² = 1 − <gap>, RMSE = <value>` for `0.995 <= R² < 1`.
///
/// Input: the coefficient of determination and the root mean squared error, any values, or `None`
/// for a missing record. A nonfinite value and a missing record read `unavailable`.
fn fit_text(metrics: Option<(f64, f64)>) -> String {
    let (r_squared, rmse) = metrics.unwrap_or((f64::NAN, f64::NAN));
    // Near a perfect fit, R² rounds to 1; one minus the gap keeps the digits of the gap.
    let fit = if (0.995..1.0).contains(&r_squared) {
        format!("$R^{{2}}$ = 1 − {}", significant(1.0 - r_squared))
    } else {
        format!("$R^{{2}}$ = {}", significant(r_squared))
    };
    format!("{fit}, RMSE = {}", significant(rmse))
}

/// Return a value with three significant digits and its trailing zeros, such as `0.900`, `3.40`,
/// or `1.50×10^−5`.
///
/// The value is rounded first, and the rounded value decides the form, as in [`number`]: from
/// 0.001 to below 100000 it is written in fixed notation, otherwise as a power. Zero reads `0`
/// and a nonfinite value `unavailable`. The text is plain, because the captions convert it as
/// label text, which writes the power with a superscript. Every number keeps its zeros, so the
/// metrics of all panels have the same precision, as in the Python view.
fn significant(value: f64) -> String {
    if !value.is_finite() || value == 0.0 {
        return crate::field::number_text(value);
    }
    let scientific = format!("{value:.2e}");
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("Rust exponent formatting always writes an exponent");
    let exponent: i32 = exponent
        .parse()
        .expect("Rust exponent formatting writes a decimal integer exponent");
    if (-3..5).contains(&exponent) {
        let decimals = (2 - exponent).max(0) as usize;
        return format!("{value:.decimals$}").replace('-', "−");
    }
    format!(
        "{}×10^{}",
        mantissa.replace('-', "−"),
        crate::frame::signed(f64::from(exponent), 0)
    )
}

/// Return whether one row and measure of a cross-validation figure draws its comparison marker and
/// its residual marker.
///
/// Inputs: the observation and the held-out prediction, any values. Output:
/// `(comparison, residual)`. The comparison marker needs a finite observation and a finite
/// prediction. The residual marker also needs a finite error, the prediction minus the
/// observation, which overflows `f64` for finite values of opposite sign near the limit. The
/// drawing loops and the `max_points` budget use this one rule.
fn drawn_markers(observed: f64, prediction: f64) -> (bool, bool) {
    let comparison = observed.is_finite() && prediction.is_finite();
    (
        comparison,
        comparison && (prediction - observed).is_finite(),
    )
}

/// Return the shared axis range of one measure of a cross-validation figure, or `None` when no
/// value is finite.
///
/// Input: the observed and predicted values of the measure; nonfinite values are ignored.
/// Output: the finite extrema padded by 5 % of their span on both ends, or by 5 % of
/// `max(|value|, 1)` for a constant value. Numeric domain: every finite value. The span comes from
/// halved ends, so finite extrema near the `f64` limit never give an infinite span; a padded end
/// that leaves the `f64` range keeps the unpadded end.
fn shared_range(values: impl Iterator<Item = f64>) -> Option<Axis> {
    let (low, high) = data_range(values)?;
    let half_span = 0.5 * high - 0.5 * low;
    let pad = if half_span > 0.0 {
        0.1 * half_span
    } else {
        0.05 * low.abs().max(1.0)
    };
    let (lower, upper) = (low - pad, high + pad);
    Some(Axis {
        low: if lower.is_finite() { lower } else { low },
        high: if upper.is_finite() { upper } else { high },
    })
}

/// Return the half range of the symmetric residual axis of one measure.
///
/// Input: the errors (prediction minus observation) of the measure; nonfinite errors, also those
/// that overflow, are ignored. Output: 1.1 times the largest finite magnitude, 1 when that
/// magnitude is zero or no error is finite, and the largest magnitude itself when 1.1 times it
/// overflows `f64`.
fn residual_reach(errors: impl Iterator<Item = f64>) -> f64 {
    let largest = errors
        .filter(|error| error.is_finite())
        .fold(0.0_f64, |largest, error| largest.max(error.abs()));
    let reach = 1.1 * largest;
    if largest == 0.0 {
        1.0
    } else if reach.is_finite() {
        reach
    } else {
        largest
    }
}

/// Return a count with its noun in the singular or the plural form, such as `1 sample` or
/// `400 samples`. The noun takes a plain `s` plural.
pub(crate) fn counted(number: usize, noun: &str) -> String {
    if number == 1 {
        format!("1 {noun}")
    } else {
        format!("{number} {noun}s")
    }
}

/// Return the content of a finished panel document without its root element and without its
/// count note `note` (empty for a panel without one), for a [`GridCell`].
pub(crate) fn panel_content(plot: &SvgPlot, note: &str) -> String {
    let body = if note.is_empty() {
        plot.svg.clone()
    } else {
        plot.svg.replace(note, "")
    };
    let start = body.find('>').expect("a canvas document has a root") + 1;
    body[start..body.len() - 6].to_string()
}

/// One panel document of a composed figure and its place in the panel grid.
pub(crate) struct GridCell {
    /// Panel document content without its root element and without its count note.
    pub(crate) content: String,
    /// Left edge in the grid, in pixels.
    pub(crate) left: f64,
    /// Top edge in the grid, in pixels.
    pub(crate) top: f64,
    /// Drawn width in pixels.
    pub(crate) width: u32,
    /// Drawn height in pixels; the panel below this height (its count-note line) is cropped.
    pub(crate) height: u32,
}

/// The parts of a figure composed from panel documents, from top to bottom.
pub(crate) struct ComposedFigure {
    /// Plain name of the document, written into its `<title>` element.
    pub(crate) name: &'static str,
    /// Text sizes of the figure: the title at the title size, and the legend entries, the notes,
    /// and the count note at the legend size. The views without text-size options pass
    /// [`FigureText::STANDARD`].
    pub(crate) text: FigureText,
    /// Escaped title markup at the title size; empty draws none.
    pub(crate) title: String,
    /// Escaped note lines between the title and the legend; each wraps to the figure width (see
    /// [`wrap_note`]).
    pub(crate) header_notes: Vec<String>,
    /// Legend entries above the panels.
    pub(crate) legend: Vec<LegendEntry>,
    /// Radius and opacity of the plotted markers, which marker keys copy (see `Decor`).
    pub(crate) legend_marker: Option<(f64, f64)>,
    /// SVG definitions of the whole document, such as a hatch pattern that a legend key uses.
    pub(crate) definitions: String,
    /// The placed panels.
    pub(crate) cells: Vec<GridCell>,
    /// Escaped note lines under the panels, wrapped as the header notes.
    pub(crate) footer_notes: Vec<String>,
    /// Escaped count note of all panels, on the last lines, wrapped as the matrix count note.
    pub(crate) count_note: String,
}

/// Write a composed figure: the title, the header notes, and the legend above the panel grid, and
/// the footer notes and the count note under it.
///
/// Input: the parts of the figure. Output: the SVG document. The figure is as wide as the grid, or
/// wider when the longest legend entry or the title needs more room; the grid is then centered.
/// The notes and the count note wrap to this width. Text sizes come from `figure.text`.
pub(crate) fn compose_figure(figure: ComposedFigure) -> String {
    let text = figure.text;
    let grid_width = figure
        .cells
        .iter()
        .map(|cell| cell.left + f64::from(cell.width))
        .fold(0.0, f64::max);
    let grid_height = figure
        .cells
        .iter()
        .map(|cell| cell.top + f64::from(cell.height))
        .fold(0.0, f64::max);
    let width = figure
        .legend
        .iter()
        .map(|entry| text_width(&entry.text, text.legend) + 76.0)
        .fold(0.0, f64::max)
        .max(text_width(&figure.title, text.title) + 24.0)
        .max(grid_width)
        .ceil();
    let grid_left = ((width - grid_width) / 2.0).floor();
    let legend_layout = legend_rows(&figure.legend, width - 40.0, text.legend);
    let wrap = |notes: &[String]| -> Vec<String> {
        notes
            .iter()
            .flat_map(|note| wrap_note(note, width - 24.0, text.legend))
            .collect()
    };
    let line_step = text.legend + 4.0;
    let mut body = String::new();
    let mut top = 8.0;
    if !figure.title.is_empty() {
        top += text.title + 4.0;
        write!(
            body,
            "<text x=\"{:.1}\" y=\"{top:.1}\" text-anchor=\"middle\" font-size=\"{}\">{}</text>",
            width / 2.0,
            text.title,
            figure.title
        )
        .unwrap();
        top += 4.0;
    }
    let note_line = |body: &mut String, baseline: f64, line: &str| {
        write!(
            body,
            "<text x=\"{:.1}\" y=\"{baseline:.1}\" text-anchor=\"middle\" font-size=\"{}\" fill=\"{MUTED_TEXT}\">{line}</text>",
            width / 2.0,
            text.legend
        )
        .unwrap();
    };
    for line in wrap(&figure.header_notes) {
        top += line_step;
        note_line(&mut body, top, &line);
    }
    let legend_top = top + 6.0;
    write!(body, "<g font-size=\"{}\">", text.legend).unwrap();
    draw_legend(
        &mut body,
        &figure.legend,
        &legend_layout,
        width,
        legend_top,
        figure.legend_marker,
        text.legend,
    );
    body.push_str("</g>");
    let grid_top =
        legend_top + legend_height(&figure.legend, &legend_layout.rows, text.legend) + 6.0;
    for (index, cell) in figure.cells.iter().enumerate() {
        let size = (cell.width, cell.height);
        nest(
            &mut body,
            &cell.content,
            index,
            grid_left + cell.left,
            grid_top + cell.top,
            size,
            size,
        );
    }
    top = grid_top + grid_height;
    for line in wrap(&figure.footer_notes) {
        top += line_step;
        note_line(&mut body, top, &line);
    }
    // The count note takes the last lines, as in the scatter matrix; without one, a small margin
    // stays.
    let count = if figure.count_note.is_empty() {
        Vec::new()
    } else {
        count_lines(&figure.count_note, width, text.legend)
    };
    let height = (top
        + if count.is_empty() {
            10.0
        } else {
            count.len() as f64 * (text.legend + COUNT_LINE_GAP) + 6.0
        })
    .ceil();
    write_count_lines(&mut body, &count, width, height, text.legend);
    format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\" role=\"img\"><title>{}</title><rect width=\"100%\" height=\"100%\" fill=\"{BACKGROUND}\"/>{}<g font-family=\"{FONT_FAMILY}\" fill=\"{TEXT}\">{body}</g></svg>",
        escape(figure.name),
        figure.definitions,
    )
}
