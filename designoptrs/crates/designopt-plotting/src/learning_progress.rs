//! Learning-progress figures of top-down active learning.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::candidate::filled_negative_region;
use crate::diagnostic::{label_check, rgb};
use crate::field::{
    ContourSegment, FieldLimits, contours_2d, isosurfaces_3d, number_text, polylines,
};
use crate::frame::{Handle, LegendEntry, Shape, Ticks, marker_svg, number, open_marker_svg};
use crate::scene::{SceneRenderExtras, render_scene};
use crate::style::{
    AXIS, BACKGROUND, BAD_COLOR, FigureColumn, FigureShape, GUIDE_COLOR, NEUTRAL_COLOR,
    PHASE_COLOR, PHASE_EDGE_COLOR, SPINE_PIXELS, TRAINING_EDGE_COLOR, darker_color, figure_size,
    hex, item_color,
};
use crate::surrogate_views::{
    ComposedFigure, GridCell, column_names, column_selection, compose_figure, counted,
    panel_content,
};
use crate::{
    AxesOptions, Axis, Camera3d, Canvas, Decor, DesignOptError, FigureOptions, FigureText, Line3d,
    LineLayer, LinePattern, Point3d, PointRole, Result, Scene3d, SceneLegendEntry, SceneMarker,
    SceneSymbol, SvgPlot, Triangle3d, invalid,
};
use designopt_core::DesignBox;
use ndarray::{Array2, ArrayView1, ArrayView2, ArrayView3, Axis as ArrayAxis, Slice};
use std::collections::{BTreeSet, HashMap};
use std::fmt::Write;

/// Approximate tick count of both axes of a two-dimensional map.
const MAP_TICKS: usize = 5;
/// Approximate tick count of both axes of a slice panel.
const SLICE_TICKS: usize = 4;
/// Pixels above the data area of a slice panel, as `Canvas::new` lays it out: the top margin (8),
/// the two title lines (16 each), the legend gap (6), and the axes gap (12).
const SLICE_TOP_BAND: f64 = 58.0;
/// Pixels below the data area of a slice panel with horizontal tick labels: the tick labels (28),
/// the axis-label band (26), and the count-note line (18).
const SLICE_BOTTOM_BAND: f64 = 72.0;
/// Pixels below the data area of a slice panel without horizontal tick labels: the tick marks (8)
/// and the count-note line (18).
const SLICE_INNER_BAND: f64 = 26.0;
/// Height of the count-note line of a panel, which the composed figure crops.
const NOTE_LINE: f64 = 18.0;
/// Left margin of a slice panel outside the first column: the tick marks only.
const INNER_LEFT: f64 = 16.0;
/// Right margin of every slice panel, as `Canvas::new` lays it out without a color key.
const RIGHT_MARGIN: f64 = 24.0;
/// Largest number of nodes of one prediction grid: the node limit of [`FieldLimits`].
const MAX_GRID_NODES: usize = 1_000_000;
/// Opacity of the grey region where nothing is predicted.
const UNPREDICTED_OPACITY: f64 = 0.55;
/// Dash pattern of the lower-limit contour and its legend key.
const LOWER_DASH: &str = "6 4";
/// Dash pattern of the dotted training-range outline and its legend key.
const DOTTED: &str = "1.5 3";
/// Note of a figure whose query box has zero width in a plotted design variable.
const NO_PREDICTION: &str =
    "no prediction: the training designs have zero width in a plotted design variable";
/// Camera of the three-dimensional view: elevation and azimuth in degrees.
const CAMERA_ANGLES: (f64, f64) = (24.0, -55.0);

/// Region in which the progress figures query the model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlotDomain {
    /// The extrema of the training designs of each snapshot. The rest of the design-space box is
    /// grey in the two-dimensional maps and the slices: nothing is predicted there. This is the
    /// default.
    #[default]
    Training,
    /// The whole design-space box. The two-dimensional map draws the training extrema as a dotted
    /// outline, so extrapolation beyond them stays visible.
    DesignSpace,
}

impl PlotDomain {
    /// Return the canonical name: `"training"` or `"design_space"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Training => "training",
            Self::DesignSpace => "design_space",
        }
    }

    /// Return the domain that a name selects, or `None` for any other text.
    ///
    /// The name matches under the choice-name rule of [`designopt_core::choice_names`]. No alias
    /// applies.
    pub fn from_name(name: &str) -> Option<Self> {
        match designopt_core::choice!(name, ["training", "design_space"]) {
            Some("training") => Some(Self::Training),
            Some("design_space") => Some(Self::DesignSpace),
            _ => None,
        }
    }
}

/// Model state of one round before its update: the training data and a prediction closure.
pub struct ProgressSnapshot<'a> {
    /// Finite training designs of the pre-update model, one row per design and one column per
    /// design variable; at least one row.
    pub training_designs: ArrayView2<'a, f64>,
    /// Observed measures of these designs, aligned by row, one column per measure; any values (NaN
    /// is never a violation). `None` draws no observed-violation crosses.
    pub training_measures: Option<ArrayView2<'a, f64>>,
    /// Mean prediction of every measure: one row per query row and one column per measure, all
    /// finite. The figures call it with consecutive grid rows, at most `prediction_batch_size` per
    /// call.
    pub predict: &'a mut dyn FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
}

/// One retained round of top-down learning.
pub struct ProgressRound<'a> {
    /// One-based iteration number, as the learning record stores it; distinct in a history.
    pub iteration: usize,
    /// Finite designs evaluated in this round, one row per design; zero rows for a round without a
    /// novel design.
    pub selected_designs: ArrayView2<'a, f64>,
    /// Pre-update model state, or `None` when the record keeps no model snapshot.
    pub snapshot: Option<ProgressSnapshot<'a>>,
}

/// A top-down learning history as plain views.
pub struct ProgressHistory<'a> {
    /// Design-space box of two or three design variables, each with a positive width.
    pub design_space: &'a DesignBox,
    /// One lower limit per measure; `-inf` marks an absent limit. NaN is an input error.
    pub lower_limits: &'a [f64],
    /// One upper limit per measure, as many as `lower_limits`; `+inf` marks an absent limit.
    pub upper_limits: &'a [f64],
    /// Finite initial training designs, for the observed designs of a round without a snapshot.
    /// `None` makes those figures show only the designs of earlier rounds.
    pub initial_designs: Option<ArrayView2<'a, f64>>,
    /// Every retained round, in record order; at least one.
    pub rounds: Vec<ProgressRound<'a>>,
}

/// Selection, resolution, budget, and size of the progress figures.
#[derive(Clone, Debug)]
pub struct ProgressPlotOptions {
    /// Grid nodes per design variable of a two-dimensional map and of each slice; at least 2. Each
    /// predicted map or slice costs `interpolation_points²` predicted rows. Default 80.
    pub interpolation_points: usize,
    /// Grid nodes per design variable of the three-dimensional view; at least 2. It costs
    /// `isosurface_points³` predicted rows. Default 21.
    pub isosurface_points: usize,
    /// Region in which the model is queried. Default [`PlotDomain::Training`].
    pub plot_domain: PlotDomain,
    /// Zero-based measure columns to draw; repeats and order do not matter. `None` selects every
    /// measure. Default `None`.
    pub measure_indices: Option<Vec<usize>>,
    /// One-based iteration numbers of the rounds to draw; each must match a round, and repeats and
    /// order do not matter. `None` selects the rounds that evaluated at least one design or keep a
    /// snapshot. Default `None`.
    pub iterations: Option<Vec<usize>>,
    /// Display names of the design variables, one per variable. `None` gives "$x_{1}$", "$x_{2}$", "$x_{3}$".
    /// Default `None`.
    pub design_variable_names: Option<Vec<String>>,
    /// Display names of the measures, one per measure. `None` gives "$f_{1}$", "$f_{2}$", and so on.
    /// Default `None`.
    pub measure_names: Option<Vec<String>>,
    /// One screen scale on the two map axes. `None` selects it when the longer side of the box in
    /// the first two design variables is at most three times the shorter side. Maps and slices
    /// only. Default `None`.
    pub equal_aspect: Option<bool>,
    /// Three design variables only: `Some(k)` draws `k` maps at the centers of `k` equal slabs of
    /// the third design variable instead of the isosurface view; 1 to 64. With two design
    /// variables the value has no effect. Default `None`.
    pub slices: Option<usize>,
    /// Slice figures only: the largest number of slice panels per row; at least 1. Default 3.
    pub max_columns: usize,
    /// Largest number of figures of one call; at least 1. The call returns an input error before
    /// any prediction when the selected measures times the selected rounds exceed it. Default 512.
    pub maximum_figures: usize,
    /// Largest number of grid rows per prediction call; `None` predicts each grid (one map, one
    /// slice, or one volume) in one call. `Some(0)` is invalid. Default `Some(10_000)`.
    pub prediction_batch_size: Option<usize>,
    /// Width in pixels of a map or volume figure; at least 240. Default 480, the square size of
    /// [`crate::style::figure_size`] at full width.
    pub width: u32,
    /// Height in pixels of a map or volume figure; at least 200. Default 480. A square figure
    /// suits a map of two design variables and a 3D view, which fill a square region.
    pub height: u32,
    /// Width in pixels of a slice figure, a grid of slice panels; at least 240. The figure takes
    /// the height that its panels need. Default 640, the full column width.
    pub slice_width: u32,
    /// Largest number of drawn designs (training or observed designs plus selected designs) of one
    /// figure, the count that `plotted` reports; positive. A slice figure counts only the designs
    /// that its slabs hold. Default 100000.
    pub max_points: usize,
}

impl Default for ProgressPlotOptions {
    /// Return 80 map and 21 volume grid nodes per variable, the training domain, every measure, the
    /// default round selection, the isosurface view, three slice columns, at most 512 figures, and
    /// batches of 10000 rows; with 480 by 480 pixel map and volume figures, 640-pixel slice
    /// figures, and a 100000-design limit.
    fn default() -> Self {
        let [map_width, map_height] = figure_size(FigureShape::Square, FigureColumn::Full);
        Self {
            interpolation_points: 80,
            isosurface_points: 21,
            plot_domain: PlotDomain::Training,
            measure_indices: None,
            iterations: None,
            design_variable_names: None,
            measure_names: None,
            equal_aspect: None,
            slices: None,
            max_columns: 3,
            maximum_figures: 512,
            prediction_batch_size: Some(10_000),
            width: map_width,
            height: map_height,
            slice_width: FigureColumn::Full.width(),
            max_points: 100_000,
        }
    }
}

impl ProgressPlotOptions {
    /// Validate the grid resolutions, the slice count, the column limit, the figure budget, the
    /// batch size, the figure size, the design limit, and the name texts.
    ///
    /// The checks that need the history run in [`top_down_iteration_progress_svg`].
    ///
    /// # Errors
    ///
    /// `InvalidInput`, naming the field, for fewer than two grid nodes per variable, a slice count
    /// outside 1 to 64, a zero column limit, a zero figure budget, a zero batch size, a figure
    /// narrower than 240 or lower than 200 pixels (`width`, `height`, and `slice_width`), a zero
    /// design limit, or a name longer than 4096 bytes or with a character that XML forbids.
    pub fn validate(&self) -> Result<()> {
        for (name, points) in [
            ("interpolation_points", self.interpolation_points),
            ("isosurface_points", self.isosurface_points),
        ] {
            if points < 2 {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must be an integer of at least two"
                )));
            }
        }
        if self.slices.is_some_and(|count| !(1..=64).contains(&count)) {
            return Err(invalid("slices must lie between 1 and 64"));
        }
        if self.max_columns == 0 {
            return Err(invalid("max_columns must be positive"));
        }
        if self.maximum_figures == 0 {
            return Err(invalid("maximum_figures must be positive"));
        }
        if self.prediction_batch_size == Some(0) {
            return Err(invalid("prediction_batch_size must be positive or None"));
        }
        if self.width < 240 || self.height < 200 {
            return Err(invalid(
                "width must be at least 240 and height at least 200",
            ));
        }
        if self.slice_width < 240 {
            return Err(invalid("slice_width must be at least 240"));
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

/// One drawn progress figure.
#[derive(Clone, Debug)]
pub struct ProgressFigure {
    /// One-based iteration number of the round.
    pub iteration: usize,
    /// Zero-based measure column.
    pub measure_index: usize,
    /// False when the round kept no model snapshot: the figure shows observed designs without
    /// predicted boundaries.
    pub model_available: bool,
    /// The figure. `plotted` counts the drawn designs; `skipped` is zero.
    pub plot: SvgPlot,
}

/// How the figures of a history show the design variables.
#[derive(Clone, Copy, Debug)]
enum Route {
    /// Two design variables: one map.
    Map,
    /// Three design variables: maps at the centers of `count` equal slabs of the design-space range
    /// `[low, high]` of the third variable.
    Slices {
        /// Number of slices, 1 to 64.
        count: usize,
        /// Lower bound of the third design variable.
        low: f64,
        /// Upper bound of the third design variable.
        high: f64,
    },
    /// Three design variables: limit isosurfaces in a scene.
    Volume,
}

/// Node coordinates and predictions of one prediction grid.
struct Grid {
    /// Strictly increasing node coordinates of each grid axis: two for a map or slice, three for a
    /// volume.
    nodes: Vec<Vec<f64>>,
    /// Predictions: one row per node, in `[y, x]` (map, slice) or `[z, y, x]` (volume) order, the
    /// first axis fastest, and one column per measure.
    values: Array2<f64>,
}

/// Grid predictions of one round for every measure, kept for all figures of the round. `None`
/// marks a grid that is not predicted: a query box of zero width in a grid axis, or a slice
/// outside the query range of the third design variable.
enum RoundPrediction {
    /// One map.
    Map(Option<Grid>),
    /// One grid per slice, in slab order.
    Slices(Vec<Option<Grid>>),
    /// One volume.
    Volume(Option<Grid>),
}

/// The data and texts of one progress figure: one measure and one round.
struct FigureSpec<'v> {
    /// Display name of the measure, plain text.
    measure_name: &'v str,
    /// Lower and upper limit of the measure; an infinite limit is absent.
    limits: (f64, f64),
    /// Display names of the design variables, plain text.
    names: &'v [String],
    /// Lower corner of the design-space box.
    lower: &'v [f64],
    /// Upper corner of the design-space box.
    upper: &'v [f64],
    /// Training designs of the snapshot, or the observed designs of a round without one.
    designs: Array2<f64>,
    /// Observed violation of each design of `designs`; all false without observed measures.
    violates: Vec<bool>,
    /// The legend names the observed violations: a limit is finite and the snapshot has measures.
    crosses: bool,
    /// Designs selected in the round.
    selected: ArrayView2<'v, f64>,
    /// The round keeps no model snapshot.
    observation_only: bool,
    /// The model is queried inside the training extrema ([`PlotDomain::Training`]).
    training_domain: bool,
    /// Lower and upper coordinate of the queried box in each design variable: the training extrema
    /// or the design-space box. Empty without a snapshot.
    query: Vec<(f64, f64)>,
    /// The query box has zero width in a plotted design variable, so nothing is predicted.
    unpredictable: bool,
    /// Title lines, plain text: the title and the lines under it.
    title: Vec<String>,
    /// More than 40 designs in the history: smaller design markers.
    dense: bool,
    /// One screen scale on both map axes.
    square: bool,
}

/// Draw the progress figures of top-down learning: one figure per selected measure and round.
///
/// Top-down learning refines a surrogate model near the limits of the measures. Each round uses the
/// current model to select designs near the predicted limit boundaries, evaluates them, and updates
/// the model with them. A predicted boundary is a level set of the model prediction: the designs
/// where the predicted measure equals a limit. A figure shows the model before the update of its
/// round (the model snapshot) and the designs that this model selected, so a sequence of figures
/// shows how the predicted boundaries move as data arrive. Observations locate the measured
/// designs, but a predicted boundary needs the snapshot; a round without one shows the measured
/// designs only. The history is a set of plain views and prediction closures, so this crate needs
/// no surrogate types; the conversion below builds it from a learning result.
///
/// Inputs: `history` holds the design-space box, one lower and one upper limit per measure, the
/// optional initial designs, and the retained rounds, each with its selected designs and an
/// optional [`ProgressSnapshot`]. The closures of the snapshots are called through the mutable
/// borrow. `options` selects the measures and rounds and sets the resolution, the plot domain, the
/// view, the budget, the batch size, and the size; see [`ProgressPlotOptions`].
///
/// Selection: `measure_indices` selects measures and `iterations` selects rounds by their iteration
/// numbers. The default selection holds the rounds that evaluated at least one design or keep a
/// snapshot: a round without a novel design made no update and holds no new state. An explicit
/// selection draws every selected round, also one without designs or snapshot. An explicit empty
/// selection, or a default selection without such a round, returns no figure and calls no model.
///
/// Budget: when the selected measures times the selected rounds exceed `maximum_figures`, the call
/// returns an input error before any prediction. Every figure keeps its SVG text in memory, and a
/// long run keeps one record per round, so the default selection asks for one figure per round
/// and measure.
///
/// Output: the figures in measure-major order (each measure, then each round in record order), each
/// with its iteration number, measure index, and `model_available`.
///
/// - A round with a snapshot predicts its grid once, in consecutive batches of at most
///   `prediction_batch_size` rows, and reuses the predictions for every measure. Two design
///   variables give one map of `interpolation_points²` nodes; slices give one such map per slice
///   whose center lies in the query range of the third variable; the volume view gives one grid of
///   `isosurface_points³` nodes. Each batch must hold one finite row per query row and one column
///   per measure.
/// - Map: the view is the design-space box. With [`PlotDomain::Training`], the query box is the
///   training extrema of the snapshot and the rest of the box is grey
///   (`not predicted (outside training)`); with [`PlotDomain::DesignSpace`], the query box is the
///   design-space box, and a dotted outline marks the training extrema (`training range`). The
///   region predicted below the lower or above the upper limit is light red with a red hatch
///   (`predicted <f> violation (bad)`), the predicted lower-limit boundary is a dashed line in the
///   first item color and the upper-limit boundary a solid line in the fourth
///   (`predicted <f> = <limit> (lower limit)` and `(upper limit)`, a key for every finite limit,
///   also when the prediction does not reach it). Training designs are grey open circles
///   (`training design`); a red cross replaces the circle of a design with an observed violation
///   of a limit (`observed <f> violation (bad)`, with observed measures only); the selected designs are open yellow diamonds drawn last
///   (`selected (for any measure)`).
///   The title is `Iteration <n>: <f>, model before the update`, with the training-design count, the
///   count of observed violations, and, for `DesignSpace`, `predicted over the whole design-space
///   box` below it.
/// - Slices: one map per slab of the third design variable, at the slab center, at most
///   `max_columns` per row. A slab holds the designs with `edge_i <= x3 < edge_i+1`; the last slab
///   has no upper bound. Each panel title states the center, the training-design count of the slab,
///   and the slab range. A note under the panels states that the designs are drawn at their own
///   third coordinate.
/// - Volume: a scene of the design-space cube (camera elevation 24°, azimuth −55°, each axis
///   normalized), with the lower-limit isosurface (first item color, opacity 0.35), the upper-limit
///   isosurface (fourth item color, opacity 0.15), the query box as dotted lines when it is smaller
///   than the design-space box, training designs as grey points, observed violations as red
///   crosses, and selected designs as larger yellow points. The legend reads
///   `predicted <f> = <limit>; violated where <f> < <limit>` (or `>` for the upper limit). A finite
///   limit without an isosurface triangle adds `; lower limit not reached`, `; upper limit not
///   reached`, or `; lower limit and upper limit not reached` to the last title line. Scene depth
///   sorting and translucency show markers behind a surface.
/// - A round without a snapshot gives an observation-only figure, which calls no model. Its observed
///   designs are the rows of `initial_designs` followed by the selected designs of every earlier
///   round of `history.rounds` (selected or not), drawn as grey circles (`observed design`) without
///   crosses, because they carry no aligned measures. They include rejected designs (a signed
///   infinite response), which the training designs of a model leave out. The map and every slice
///   are grey (`not predicted (no model snapshot)`); the volume view shows the empty cube and the note
///   `no model snapshot: no predicted boundary`. The title is `Iteration <n>: <f>, model snapshot
///   unavailable` with `<k> observed designs from the initial data and earlier rounds; no predicted
///   boundary`. `plot_domain` has no effect there.
/// - A [`PlotDomain::Training`] query box of zero width in a plotted design variable (a constant
///   training coordinate) predicts nothing: no prediction call, the map grey, no contour or surface,
///   and a note that names the cause.
///
/// A slice map shows the prediction at one value of the third variable, while each design keeps
/// its own third coordinate, so a design can lie on the other predicted side.
///
/// Result signals: `plot.plotted` counts the drawn designs (training or observed designs plus
/// selected designs; in a slice figure, those in the panels); `plot.skipped` is zero, because
/// nonfinite designs are input errors, and the figures have no count note. `model_available` is false exactly for the
/// observation-only figures; the function prints no warning.
///
/// Text: the figures draw the default text sizes of [`FigureOptions`] with the
/// [`crate::TextInterpreter::Tex`] markup; [`ProgressPlotOptions`] has no text-size fields.
///
/// # Errors
///
/// `InvalidInput`, all before the first prediction, for:
/// - invalid options (see [`ProgressPlotOptions::validate`]);
/// - a design space without two or three design variables, or with a zero width;
/// - limit lists of different or zero length, or a NaN limit (use an infinite value for an absent
///   limit);
/// - a name count other than the column count, for design variables and for measures;
/// - no round; a design array that is not finite with one column per design variable; a snapshot
///   without training designs; misaligned training measures; repeated iteration numbers;
/// - a grid of more than one million nodes;
/// - an empty measure selection or a measure index not below the column count;
/// - iteration numbers without a round (the message lists the sorted missing numbers);
/// - more figures than `maximum_figures`;
/// - more drawn designs in one figure than `max_points`;
/// - a figure too small for its title and legend (from the layout).
///
/// `Evaluation` for a prediction batch that is not finite with one row per query design and one
/// column per measure. An error of a closure returns unchanged.
///
/// # Examples
///
/// Convert a `designopt_surrogate` learning result of `train_learning_workflow` with
/// `ScheduledTopDownStrategy` (`designopt-plotting` does not depend on it). The snapshot of a
/// round is a `LearningWorkflowSnapshot::Model(model)` whose `training_data()` is `Some`;
/// `Parameters(_)` holds no model and gives `snapshot: None`. A round whose record holds no snapshot takes the
/// snapshot of `final_checkpoint` when the iterations agree. `history == None` (history retention
/// off) gives no rounds. `initial_designs` is the initialization array of the caller.
///
/// ```text
/// let lower = strategy.limits.lower.to_vec();
/// let upper = strategy.limits.upper.to_vec();
/// let records = result.history.as_deref().unwrap_or(&[]);
/// let checkpoint = result.final_checkpoint.as_deref();
/// // The snapshot model of each record: its own, or that of the final checkpoint of the same
/// // iteration; only a model with training data counts.
/// let models: Vec<Option<&M>> = records
///     .iter()
///     .map(|record| {
///         let snapshot = record.snapshot.as_ref().or_else(|| {
///             checkpoint
///                 .filter(|c| c.iteration == record.iteration)
///                 .and_then(|c| c.snapshot.as_ref())
///         });
///         match snapshot {
///             Some(LearningWorkflowSnapshot::Model(model)) if model.training_data().is_some() => {
///                 Some(&**model)
///             }
///             _ => None,
///         }
///     })
///     .collect();
/// // One prediction closure per snapshot; `predict_mean` takes `&self`.
/// let mut predictors: Vec<Option<_>> = models
///     .iter()
///     .map(|model| model.map(|model| move |x: ArrayView2<'_, f64>| model.predict_mean(x)))
///     .collect();
/// let rounds = records
///     .iter()
///     .zip(&models)
///     .zip(&mut predictors)
///     .map(|((record, model), predict)| ProgressRound {
///         iteration: record.iteration,
///         selected_designs: record.designs.view(),
///         snapshot: model.zip(predict.as_mut()).map(|(model, predict)| {
///             let data = model.training_data().expect("checked above");
///             ProgressSnapshot {
///                 training_designs: data.samples.view(),
///                 training_measures: Some(data.measures.view()),
///                 predict,
///             }
///         }),
///     })
///     .collect();
/// let mut history = ProgressHistory {
///     design_space: &bounds,
///     lower_limits: &lower,
///     upper_limits: &upper,
///     initial_designs: Some(initial_designs.view()),
///     rounds,
/// };
/// let figures = top_down_iteration_progress_svg(&mut history, &ProgressPlotOptions::default())?;
/// ```
///
/// After a `Sample` initialization, `initial_designs` is the `training_data().samples` of the
/// snapshot of the first round, or `None` when that round keeps none.
pub fn top_down_iteration_progress_svg(
    history: &mut ProgressHistory<'_>,
    options: &ProgressPlotOptions,
) -> Result<Vec<ProgressFigure>> {
    // 1. Validate the options and the history before any prediction.
    options.validate()?;
    let space = history.design_space;
    let dimension = space.dimension();
    if !(2..=3).contains(&dimension) {
        return Err(invalid(
            "top-down progress plots require two or three design variables",
        ));
    }
    let lower = space.lower().to_vec();
    let upper = space.upper().to_vec();
    if lower.iter().zip(&upper).any(|(low, high)| low >= high) {
        return Err(invalid(
            "the design-space box must have a positive width in every design variable",
        ));
    }
    let measure_count = history.lower_limits.len();
    if measure_count == 0 || history.upper_limits.len() != measure_count {
        return Err(invalid(
            "progress limits must hold one lower and one upper limit per measure, at least one",
        ));
    }
    if history
        .lower_limits
        .iter()
        .chain(history.upper_limits)
        .any(|limit| limit.is_nan())
    {
        return Err(invalid(
            "limits must not be NaN; use an infinite value for an absent limit",
        ));
    }
    let names = column_names(
        options.design_variable_names.as_deref(),
        dimension,
        "x",
        "design variable",
    )?;
    let measure_names = column_names(
        options.measure_names.as_deref(),
        measure_count,
        "f",
        "measure",
    )?;
    if history.rounds.is_empty() {
        return Err(invalid("progress history holds no rounds"));
    }
    let valid_designs = |designs: &ArrayView2<'_, f64>| {
        designs.ncols() == dimension && designs.iter().all(|value| value.is_finite())
    };
    let mut iterations = BTreeSet::new();
    if history
        .initial_designs
        .is_some_and(|designs| !valid_designs(&designs))
    {
        return Err(invalid(
            "progress designs must be finite with one column per design variable",
        ));
    }
    for round in &history.rounds {
        if !valid_designs(&round.selected_designs) {
            return Err(invalid(
                "progress designs must be finite with one column per design variable",
            ));
        }
        if let Some(snapshot) = &round.snapshot {
            let training = &snapshot.training_designs;
            if !valid_designs(training) {
                return Err(invalid(
                    "progress designs must be finite with one column per design variable",
                ));
            }
            if training.nrows() == 0 {
                return Err(invalid(
                    "progress snapshots must hold at least one training design",
                ));
            }
            if snapshot
                .training_measures
                .is_some_and(|measures| measures.dim() != (training.nrows(), measure_count))
            {
                return Err(invalid(
                    "training measures must have one row per training design and one column per measure",
                ));
            }
        }
        if !iterations.insert(round.iteration) {
            return Err(invalid(
                "progress rounds must have distinct iteration numbers",
            ));
        }
    }
    let route = match (dimension, options.slices) {
        (2, _) => Route::Map,
        (_, Some(count)) => Route::Slices {
            count,
            low: lower[2],
            high: upper[2],
        },
        _ => Route::Volume,
    };
    let (points, power) = match route {
        Route::Volume => (options.isosurface_points, 3),
        _ => (options.interpolation_points, 2),
    };
    if points
        .checked_pow(power)
        .is_none_or(|nodes| nodes > MAX_GRID_NODES)
    {
        return Err(invalid(
            "progress grids hold at most one million nodes: lower interpolation_points or isosurface_points",
        ));
    }

    // 2. Select the measures and the rounds, then check the figure budget.
    let measures = column_selection(
        options.measure_indices.as_deref(),
        measure_count,
        "measure_indices",
    )?;
    let positions: Vec<usize> = match &options.iterations {
        None => (0..history.rounds.len())
            .filter(|&position| {
                let round = &history.rounds[position];
                round.selected_designs.nrows() > 0 || round.snapshot.is_some()
            })
            .collect(),
        Some(numbers) => {
            let wanted: BTreeSet<usize> = numbers.iter().copied().collect();
            let missing: Vec<usize> = wanted.difference(&iterations).copied().collect();
            if !missing.is_empty() {
                return Err(DesignOptError::InvalidInput(format!(
                    "iterations {missing:?} match no iteration record"
                )));
            }
            (0..history.rounds.len())
                .filter(|&position| wanted.contains(&history.rounds[position].iteration))
                .collect()
        }
    };
    let requested = measures.len().saturating_mul(positions.len());
    if requested > options.maximum_figures {
        return Err(DesignOptError::InvalidInput(format!(
            "the selection requests {requested} figures, more than maximum_figures ({}); select fewer iterations or measure_indices, or raise maximum_figures",
            options.maximum_figures
        )));
    }
    if requested == 0 {
        return Ok(Vec::new());
    }
    // Observed designs before round p: the initial designs and the selected designs of rounds 0 to
    // p - 1. Every selected figure must fit the design limit.
    let initial_rows = history.initial_designs.map_or(0, |designs| designs.nrows());
    let observed_rows = |position: usize| {
        initial_rows
            + history.rounds[..position]
                .iter()
                .map(|round| round.selected_designs.nrows())
                .sum::<usize>()
    };
    // The designs that a figure draws: every row, except that a slice figure draws only the rows
    // that a slab holds, with the rule of `slice_figure`.
    let edges = match route {
        Route::Slices { count, low, high } => Some(slab_edges(low, high, count).0),
        _ => None,
    };
    let drawn = |designs: ArrayView2<'_, f64>| match &edges {
        Some(edges) => (0..designs.nrows())
            .filter(|&row| {
                (0..edges.len() - 1).any(|slab| slab_holds(edges, slab, designs[[row, 2]]))
            })
            .count(),
        None => designs.nrows(),
    };
    let observed_drawn = |position: usize| {
        history
            .initial_designs
            .into_iter()
            .chain(
                history.rounds[..position]
                    .iter()
                    .map(|round| round.selected_designs),
            )
            .map(drawn)
            .sum::<usize>()
    };
    for &position in &positions {
        let round = &history.rounds[position];
        let shown = round.snapshot.as_ref().map_or_else(
            || observed_drawn(position),
            |snapshot| drawn(snapshot.training_designs),
        ) + drawn(round.selected_designs);
        if shown > options.max_points {
            return Err(invalid(
                "a progress figure draws more designs than max_points",
            ));
        }
    }
    // One marker size per call: dense when the history holds more than 40 designs.
    let largest_training = history
        .rounds
        .iter()
        .filter_map(|round| round.snapshot.as_ref())
        .map(|snapshot| snapshot.training_designs.nrows())
        .max()
        .unwrap_or(0);
    let dense = observed_rows(history.rounds.len()).max(largest_training) > 40;
    let square = options.equal_aspect.unwrap_or_else(|| {
        // Halved ends keep the spans finite for every finite box.
        let spans = [
            0.5 * upper[0] - 0.5 * lower[0],
            0.5 * upper[1] - 0.5 * lower[1],
        ];
        spans[0].max(spans[1]) <= 3.0 * spans[0].min(spans[1])
    });

    // 3. Draw in measure-major order; each round predicts its grid once.
    let training_domain = options.plot_domain == PlotDomain::Training;
    let mut cache: HashMap<usize, RoundPrediction> = HashMap::new();
    let mut figures = Vec::with_capacity(requested);
    for &measure in &measures {
        let limits = (history.lower_limits[measure], history.upper_limits[measure]);
        for &position in &positions {
            // The query box of a snapshot: the training extrema or the design-space box.
            let query: Vec<(f64, f64)> = match &history.rounds[position].snapshot {
                None => Vec::new(),
                Some(_) if !training_domain => {
                    lower.iter().copied().zip(upper.iter().copied()).collect()
                }
                Some(snapshot) => snapshot
                    .training_designs
                    .columns()
                    .into_iter()
                    .map(|column| {
                        column
                            .iter()
                            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &v| {
                                (low.min(v), high.max(v))
                            })
                    })
                    .collect(),
            };
            if !query.is_empty() && !cache.contains_key(&position) {
                let snapshot = history.rounds[position]
                    .snapshot
                    .as_mut()
                    .expect("a query box belongs to a snapshot");
                let prediction = predict_round(snapshot, route, &query, options, measure_count)?;
                cache.insert(position, prediction);
            }
            let round = &history.rounds[position];
            let observation_only = round.snapshot.is_none();
            let measure_name = &measure_names[measure];
            let (designs, violates, crosses, title) = match &round.snapshot {
                None => {
                    let observed = observed_designs(history, position, dimension);
                    let text = format!(
                        "{} from the initial data and earlier rounds",
                        counted(observed.nrows(), "observed design")
                    );
                    let mut title = vec![format!(
                        "Iteration {}: {measure_name}, model snapshot unavailable",
                        round.iteration
                    )];
                    // A slice figure is narrower per panel, so its long line breaks there.
                    if matches!(route, Route::Slices { .. }) {
                        title.extend([format!("{text};"), "no predicted boundary".into()]);
                    } else {
                        title.push(format!("{text}; no predicted boundary"));
                    }
                    let violates = vec![false; observed.nrows()];
                    (observed, violates, false, title)
                }
                Some(snapshot) => {
                    let training = snapshot.training_designs.to_owned();
                    let violates: Vec<bool> = match snapshot.training_measures {
                        Some(measures) => measures
                            .column(measure)
                            .iter()
                            .map(|&value| value < limits.0 || value > limits.1)
                            .collect(),
                        None => vec![false; training.nrows()],
                    };
                    let mut counts = counted(training.nrows(), "training design");
                    if snapshot.training_measures.is_some() {
                        let count = violates.iter().filter(|&&violated| violated).count();
                        write!(counts, ", {count} with an observed violation").unwrap();
                    }
                    let mut title = vec![
                        format!(
                            "Iteration {}: {measure_name}, model before the update",
                            round.iteration
                        ),
                        counts,
                    ];
                    if !training_domain {
                        title.push("predicted over the whole design-space box".into());
                    }
                    let crosses = (limits.0.is_finite() || limits.1.is_finite())
                        && snapshot.training_measures.is_some();
                    (training, violates, crosses, title)
                }
            };
            // A grid axis of zero width has no strictly increasing nodes: nothing is predicted.
            let plotted_axes = if matches!(route, Route::Volume) { 3 } else { 2 };
            let unpredictable = query
                .iter()
                .take(plotted_axes)
                .any(|&(low, high)| grid_nodes(low, high, points).is_none());
            let spec = FigureSpec {
                measure_name,
                limits,
                names: &names,
                lower: &lower,
                upper: &upper,
                designs,
                violates,
                crosses,
                selected: round.selected_designs,
                observation_only,
                training_domain,
                query,
                unpredictable,
                title,
                dense,
                square,
            };
            let prediction = cache.get(&position);
            let plot = match route {
                Route::Map => {
                    let grid = match prediction {
                        Some(RoundPrediction::Map(grid)) => grid.as_ref(),
                        _ => None,
                    };
                    map_figure(&spec, grid, measure, options)?
                }
                Route::Slices { count, .. } => {
                    let grids = match prediction {
                        Some(RoundPrediction::Slices(grids)) => Some(grids.as_slice()),
                        _ => None,
                    };
                    slice_figure(&spec, grids, count, measure, options)?
                }
                Route::Volume => {
                    let grid = match prediction {
                        Some(RoundPrediction::Volume(grid)) => grid.as_ref(),
                        _ => None,
                    };
                    volume_figure(&spec, grid, measure, options)?
                }
            };
            figures.push(ProgressFigure {
                iteration: round.iteration,
                measure_index: measure,
                model_available: !observation_only,
                plot,
            });
        }
    }
    Ok(figures)
}

/// Return the observed designs of the round at `position`: the initial designs followed by the
/// selected designs of every earlier round, in record order. Output: a matrix with `dimension`
/// columns, possibly without rows.
fn observed_designs(
    history: &ProgressHistory<'_>,
    position: usize,
    dimension: usize,
) -> Array2<f64> {
    let blocks: Vec<ArrayView2<'_, f64>> = history
        .initial_designs
        .into_iter()
        .chain(
            history.rounds[..position]
                .iter()
                .map(|round| round.selected_designs),
        )
        .collect();
    if blocks.is_empty() {
        return Array2::zeros((0, dimension));
    }
    ndarray::concatenate(ArrayAxis(0), &blocks).expect("validated designs share their column count")
}

/// Return `count` equally spaced coordinates from `low` to `high`, both ends included, or `None`
/// when they are not strictly increasing (a zero or tiny width). The convex form keeps every
/// coordinate finite for finite ends and returns both ends exactly.
fn grid_nodes(low: f64, high: f64, count: usize) -> Option<Vec<f64>> {
    let last = (count - 1) as f64;
    let nodes: Vec<f64> = (0..count)
        .map(|index| {
            let fraction = index as f64 / last;
            low * (1.0 - fraction) + high * fraction
        })
        .collect();
    nodes
        .windows(2)
        .all(|pair| pair[0] < pair[1])
        .then_some(nodes)
}

/// Return the `count + 1` edges of `count` equal slabs of `[low, high]` and the slab centers.
///
/// An inner edge within 0.1 % of the range from zero becomes zero, and a center within `1e-9` of
/// the range from zero becomes zero, so a panel title reads `0` instead of a rounding residue.
/// Numeric domain: finite `low < high`; the range is used through halved ends, so
/// it never overflows.
fn slab_edges(low: f64, high: f64, count: usize) -> (Vec<f64>, Vec<f64>) {
    let half_range = 0.5 * high - 0.5 * low;
    let mut edges: Vec<f64> = (0..=count)
        .map(|index| {
            let fraction = index as f64 / count as f64;
            low * (1.0 - fraction) + high * fraction
        })
        .collect();
    for edge in &mut edges[1..count] {
        if edge.abs() <= 2e-3 * half_range {
            *edge = 0.0;
        }
    }
    let centers = edges
        .windows(2)
        .map(|pair| {
            let center = 0.5 * pair[0] + 0.5 * pair[1];
            if center.abs() <= 2e-9 * half_range {
                0.0
            } else {
                center
            }
        })
        .collect();
    (edges, centers)
}

/// Return whether slab `index` holds a design whose third coordinate is `x3`.
///
/// Inputs: the `count + 1` nondecreasing slab edges of [`slab_edges`], a slab index below `count`,
/// and a finite third coordinate. Output: `edges[index] <= x3 < edges[index + 1]`; the last slab
/// has no upper bound, so it also holds designs above the box. No slab holds a design below the
/// box. The slice figures draw and the design budget counts the designs with this rule.
fn slab_holds(edges: &[f64], index: usize, x3: f64) -> bool {
    let upper = if index + 2 < edges.len() {
        edges[index + 1]
    } else {
        f64::INFINITY
    };
    edges[index] <= x3 && x3 < upper
}

/// Predict the grid or grids of one round for every measure.
///
/// Inputs: the snapshot, the route, the query box (one coordinate range per design variable), the
/// options (grid resolution and batch size), and the measure count. A slice route holds the
/// design-space range of the third variable, which gives the slice centers. Output: the grid
/// predictions; a grid whose query box has zero width in one of its axes, and a slice whose center
/// lies outside the query range of the third variable, is `None` and costs no call.
///
/// Errors: those of [`predict_rows`].
fn predict_round(
    snapshot: &mut ProgressSnapshot<'_>,
    route: Route,
    query: &[(f64, f64)],
    options: &ProgressPlotOptions,
    measures: usize,
) -> Result<RoundPrediction> {
    let batch = options.prediction_batch_size;
    let points = match route {
        Route::Volume => options.isosurface_points,
        _ => options.interpolation_points,
    };
    let axes: Vec<Option<Vec<f64>>> = query
        .iter()
        .map(|&(low, high)| grid_nodes(low, high, points))
        .collect();
    // The nodes of the first two axes, in [y, x] order with x fastest.
    let plane = |x: &[f64], y: &[f64]| -> Vec<[f64; 2]> {
        y.iter()
            .flat_map(|&b| x.iter().map(move |&a| [a, b]))
            .collect()
    };
    Ok(match route {
        Route::Map => RoundPrediction::Map(match (&axes[0], &axes[1]) {
            (Some(x), Some(y)) => {
                let rows = plane(x, y);
                let rows =
                    Array2::from_shape_fn((rows.len(), 2), |(row, column)| rows[row][column]);
                let values = predict_rows(&mut *snapshot.predict, rows.view(), batch, measures)?;
                Some(Grid {
                    nodes: vec![x.clone(), y.clone()],
                    values,
                })
            }
            _ => None,
        }),
        Route::Slices { count, low, high } => {
            let (_, centers) = slab_edges(low, high, count);
            let mut grids = Vec::with_capacity(count);
            for height in centers {
                let inside = query[2].0 <= height && height <= query[2].1;
                grids.push(match (&axes[0], &axes[1]) {
                    (Some(x), Some(y)) if inside => {
                        let rows = plane(x, y);
                        let rows = Array2::from_shape_fn((rows.len(), 3), |(row, column)| {
                            if column < 2 {
                                rows[row][column]
                            } else {
                                height
                            }
                        });
                        let values =
                            predict_rows(&mut *snapshot.predict, rows.view(), batch, measures)?;
                        Some(Grid {
                            nodes: vec![x.clone(), y.clone()],
                            values,
                        })
                    }
                    _ => None,
                });
            }
            RoundPrediction::Slices(grids)
        }
        Route::Volume => RoundPrediction::Volume(match (&axes[0], &axes[1], &axes[2]) {
            (Some(x), Some(y), Some(z)) => {
                let n = x.len();
                let rows = Array2::from_shape_fn((n * n * n, 3), |(row, column)| {
                    let (i, j, k) = (row % n, row / n % n, row / (n * n));
                    [x[i], y[j], z[k]][column]
                });
                let values = predict_rows(&mut *snapshot.predict, rows.view(), batch, measures)?;
                Some(Grid {
                    nodes: vec![x.clone(), y.clone(), z.clone()],
                    values,
                })
            }
            _ => None,
        }),
    })
}

/// Predict grid rows in consecutive batches and check each batch before the next call.
///
/// Inputs: the prediction closure, the query rows in grid order, the largest batch size (`None`:
/// one call with all rows), and the measure count. Output: the predictions, row `i` for query row
/// `i`, one column per measure.
///
/// Errors: `Evaluation` (`progress predictions must be finite, with one row per query design and one
/// column per measure`) when a batch has another shape or a nonfinite value; an error of the
/// closure returns unchanged. No later batch is predicted after an error.
///
/// Theory: batching bounds the rows, and so the working memory, of each model call; the grid and
/// the joined predictions keep their full size. A wrong row count in one batch would shift the rows
/// of later batches without an error, so each batch is checked on its own.
fn predict_rows(
    predict: &mut dyn FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
    rows: ArrayView2<'_, f64>,
    batch: Option<usize>,
    measures: usize,
) -> Result<Array2<f64>> {
    let total = rows.nrows();
    let size = batch.unwrap_or(total).max(1);
    let mut output = Array2::zeros((total, measures));
    let mut start = 0;
    while start < total {
        let end = start.saturating_add(size).min(total);
        let values = predict(rows.slice_axis(ArrayAxis(0), Slice::from(start..end)))?;
        if values.dim() != (end - start, measures) || values.iter().any(|value| !value.is_finite())
        {
            return Err(DesignOptError::Evaluation(
                "progress predictions must be finite, with one row per query design and one column per measure"
                    .into(),
            ));
        }
        output
            .slice_axis_mut(ArrayAxis(0), Slice::from(start..end))
            .assign(&values);
        start = end;
    }
    Ok(output)
}

/// Grey shading of a map where nothing is predicted.
#[derive(Clone, Copy)]
enum Shading {
    /// No grey region.
    None,
    /// The whole design-space box is grey.
    Whole,
    /// The design-space box is grey outside the queried box `[lower, upper]`, which stays white
    /// with a grey edge.
    Outside([[f64; 2]; 2]),
}

/// The layers of one map: a two-dimensional figure or one slice panel.
struct MapLayers<'a> {
    /// Lower and upper corner of the drawn design-space box in the two map variables.
    view: [[f64; 2]; 2],
    /// Grey shading where nothing is predicted.
    shading: Shading,
    /// Node coordinates of both map axes and the predicted measure at each node in `[y, x]` order;
    /// `None` when nothing is predicted.
    surface: Option<(&'a [f64], &'a [f64], Vec<f64>)>,
    /// Lower and upper limit of the measure; an infinite limit is absent.
    limits: (f64, f64),
    /// Training extrema drawn as a dotted outline, or `None`.
    training_range: Option<[[f64; 2]; 2]>,
    /// Training or observed designs in the two map variables.
    designs: Vec<[f64; 2]>,
    /// Observed violation of each design.
    violates: Vec<bool>,
    /// Selected designs in the two map variables.
    selected: Vec<[f64; 2]>,
    /// Smaller design markers for a dense history.
    dense: bool,
}

/// Return the SVG definition of the pattern `violation`: the light red fill (12 % opacity) and the
/// red diagonal hatch (45 % opacity) of a predicted limit violation. The hatch, not the fill,
/// separates the region from the grey "not predicted" region also in grayscale.
fn violation_pattern() -> String {
    let red = hex(BAD_COLOR);
    format!(
        "<defs><pattern id=\"violation\" width=\"7\" height=\"7\" patternUnits=\"userSpaceOnUse\" patternTransform=\"rotate(45)\"><rect width=\"7\" height=\"7\" fill=\"{red}\" fill-opacity=\"0.12\"/><path d=\"M0,0v7\" stroke=\"{red}\" stroke-opacity=\"0.45\" stroke-width=\"0.9\"/></pattern></defs>"
    )
}

/// Return the radius and the outline width of the training-design markers, in pixels: smaller and
/// thinner for a dense history.
fn training_marker(dense: bool) -> (f64, f64) {
    if dense { (3.1, 1.0) } else { (3.7, 1.25) }
}

/// Draw the layers of one map into an open canvas: the grey shading, the violation fill, the limit
/// contours, the training range, a closed frame, and, outside the clipped data group so that
/// markers on the box faces stay whole, the designs.
///
/// Inputs: an open canvas whose axes span `layers.view`, and the layers. Errors: an input error of
/// [`contours_2d`] for a grid beyond its limits.
fn draw_map(canvas: &mut Canvas, layers: &MapLayers<'_>) -> Result<()> {
    canvas.svg.push_str(&violation_pattern());
    let rectangle = |canvas: &Canvas, [low, high]: [[f64; 2]; 2]| {
        let (x0, y0) = canvas.point(low[0], low[1]);
        let (x1, y1) = canvas.point(high[0], high[1]);
        (x0.min(x1), y0.min(y1), (x1 - x0).abs(), (y1 - y0).abs())
    };
    if !matches!(layers.shading, Shading::None) {
        let (x, y, width, height) = rectangle(canvas, layers.view);
        write!(
            canvas.svg,
            "<rect x=\"{x:.3}\" y=\"{y:.3}\" width=\"{width:.3}\" height=\"{height:.3}\" fill=\"{}\" fill-opacity=\"{UNPREDICTED_OPACITY}\"/>",
            hex(PHASE_COLOR)
        )
        .unwrap();
    }
    if let Shading::Outside(query) = layers.shading {
        let (x, y, width, height) = rectangle(canvas, query);
        write!(
            canvas.svg,
            "<rect x=\"{x:.3}\" y=\"{y:.3}\" width=\"{width:.3}\" height=\"{height:.3}\" fill=\"{BACKGROUND}\" stroke=\"{}\" stroke-width=\"0.8\"/>",
            hex(PHASE_EDGE_COLOR)
        )
        .unwrap();
    }
    let (lower, upper) = layers.limits;
    if let Some((x, y, values)) = &layers.surface {
        let n = x.len();
        // The predicted violation region: below the lower limit, then above the upper limit.
        let coordinates = Array2::from_shape_fn(
            (n, 2),
            |(node, axis)| {
                if axis == 0 { x[node] } else { y[node] }
            },
        );
        let low = values.iter().copied().fold(f64::INFINITY, f64::min);
        let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        // Each band holds the signed distance of every node from one limit, negative where the
        // prediction violates it. The subnormal numbers fill the gap around zero (gradual
        // underflow), so the difference of two finite values is zero only when the prediction
        // equals the limit, and it keeps the sign of the exact difference. A node at the limit is
        // therefore a crossing of the fill boundary itself, also when the distances are subnormal.
        let mut bands = Vec::new();
        if lower.is_finite() && low < lower {
            bands.push(values.iter().map(|&v| v - lower).collect::<Vec<_>>());
        }
        if upper.is_finite() && high > upper {
            bands.push(values.iter().map(|&v| upper - v).collect::<Vec<_>>());
        }
        for distances in bands {
            let mut path = String::new();
            for triangle in filled_negative_region(&coordinates, &distances) {
                let [a, b, c] = triangle.map(|point| canvas.point(point[0], point[1]));
                write!(
                    path,
                    "M{:.3},{:.3}L{:.3},{:.3}L{:.3},{:.3}Z",
                    a.0, a.1, b.0, b.1, c.0, c.1
                )
                .unwrap();
            }
            if !path.is_empty() {
                write!(canvas.svg, "<path d=\"{path}\" fill=\"url(#violation)\"/>").unwrap();
            }
        }
        // The predicted limit boundaries: dashed lower limit, solid upper limit.
        let surface = ArrayView2::from_shape((n, n), values.as_slice())
            .expect("a map holds one value per node");
        let spans = [x[n - 1] - x[0], y[n - 1] - y[0]];
        for (limit, color, dash) in [
            (lower, item_color(0), Some(LOWER_DASH)),
            (upper, item_color(3), None),
        ] {
            if !limit.is_finite() {
                continue;
            }
            let contour = contours_2d(x, y, surface, &[limit], &FieldLimits::default())?;
            let segments: Vec<&ContourSegment> = contour.segments.iter().collect();
            let mut path = String::new();
            for chain in polylines(&segments, spans) {
                for (index, point) in chain.iter().enumerate() {
                    let (px, py) = canvas.point(point[0], point[1]);
                    write!(
                        path,
                        "{}{px:.3},{py:.3}",
                        if index == 0 { 'M' } else { 'L' }
                    )
                    .unwrap();
                }
            }
            if !path.is_empty() {
                write!(
                    canvas.svg,
                    "<path d=\"{path}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.8\" stroke-linejoin=\"round\"{}/>",
                    hex(color),
                    dash.map(|dash| format!(" stroke-dasharray=\"{dash}\""))
                        .unwrap_or_default()
                )
                .unwrap();
            }
        }
    }
    if let Some(range) = layers.training_range {
        let (x, y, width, height) = rectangle(canvas, range);
        write!(
            canvas.svg,
            "<rect x=\"{x:.3}\" y=\"{y:.3}\" width=\"{width:.3}\" height=\"{height:.3}\" fill=\"none\" stroke=\"{}\" stroke-width=\"1\" stroke-dasharray=\"{DOTTED}\"/>",
            hex(NEUTRAL_COLOR)
        )
        .unwrap();
    }
    // The map fills the design-space box, so its frame is closed. The designs lie outside the
    // clipped data group, so markers on the box faces stay whole.
    canvas.svg.push_str("</g>");
    let (x, y, width, height) = rectangle(canvas, layers.view);
    write!(
        canvas.svg,
        "<rect x=\"{x:.3}\" y=\"{y:.3}\" width=\"{width:.3}\" height=\"{height:.3}\" fill=\"none\" stroke=\"{AXIS}\" stroke-width=\"{SPINE_PIXELS:.2}\"/>"
    )
    .unwrap();
    // A design with an observed violation shows its cross alone: a circle under the cross
    // would show at the ends of the white halo.
    let (radius, width) = training_marker(layers.dense);
    for (design, _) in layers
        .designs
        .iter()
        .zip(&layers.violates)
        .filter(|(_, violated)| !**violated)
    {
        let (px, py) = canvas.point(design[0], design[1]);
        open_marker_svg(
            &mut canvas.svg,
            Shape::Circle,
            px,
            py,
            radius,
            TRAINING_EDGE_COLOR,
            width,
            None,
            1.0,
        );
    }
    // Observed violations: red crosses with a white halo, so a cross stays visible on the red
    // hatch.
    for (design, _) in layers
        .designs
        .iter()
        .zip(&layers.violates)
        .filter(|(_, violated)| **violated)
    {
        let (px, py) = canvas.point(design[0], design[1]);
        cross_with_halo(&mut canvas.svg, px, py, 4.2);
    }
    // Selected designs: open dark-yellow diamonds, drawn last and larger than a cross. A
    // selected design never hides an observation at the same place: the observation shows
    // inside the open diamond. A white halo would cut a cross that lies under the outline.
    for design in &layers.selected {
        let (px, py) = canvas.point(design[0], design[1]);
        open_marker_svg(
            &mut canvas.svg,
            Shape::Diamond,
            px,
            py,
            SELECTED_RADIUS,
            selected_color(),
            SELECTED_WIDTH,
            None,
            1.0,
        );
    }
    canvas.svg.push_str("<g>");
    Ok(())
}

/// Draw a red cross of radius-equivalent `radius` on a white halo: the stroke geometry of the
/// cross marker of [`marker_svg`], first in white and two pixels wider.
fn cross_with_halo(svg: &mut String, x: f64, y: f64, radius: f64) {
    let arm = radius * 0.95;
    let width = (radius * 0.55).max(1.2) + 2.0;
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
    marker_svg(svg, Shape::Cross, x, y, radius, BAD_COLOR, 1.0);
}

/// Return the legend of a map or slice figure: the regions and limits, then the designs.
///
/// Regions: an observation-only figure has the grey key `not predicted (no model snapshot)`.
/// Otherwise: the violation key `predicted <f> violation (bad)` when a limit is finite, one key
/// `predicted <f> = <limit> (lower limit)` or `(upper limit)` per finite limit, the grey key
/// `not predicted (outside training)` for the training domain, and `training range` when
/// `training_range` is true. Designs: `training design` or `observed design`, the cross key
/// `observed <f> violation (bad)` when the figure marks observed violations, and
/// `selected (for any measure)`.
fn map_legend(spec: &FigureSpec<'_>, training_range: bool) -> Vec<LegendEntry> {
    let name = FigureText::STANDARD.markup(spec.measure_name);
    let grey = Handle::Patch {
        fill: rgb(PHASE_COLOR),
        opacity: UNPREDICTED_OPACITY,
        stroke: Some(PHASE_EDGE_COLOR),
    };
    let mut legend = Vec::new();
    if spec.observation_only {
        legend.push(LegendEntry {
            text: "not predicted (no model snapshot)".into(),
            handle: grey,
        });
    } else {
        let (lower, upper) = spec.limits;
        if lower.is_finite() || upper.is_finite() {
            legend.push(LegendEntry {
                text: format!("predicted {name} violation (bad)"),
                handle: Handle::Patch {
                    fill: "url(#violation)".into(),
                    opacity: 1.0,
                    stroke: None,
                },
            });
        }
        for (limit, side, color, dash) in [
            (lower, "lower", item_color(0), Some(LOWER_DASH)),
            (upper, "upper", item_color(3), None),
        ] {
            if limit.is_finite() {
                legend.push(LegendEntry {
                    text: format!("predicted {name} = {} ({side} limit)", number(limit)),
                    handle: Handle::Line {
                        color,
                        width: 1.8,
                        dash,
                        marker: None,
                        open: false,
                    },
                });
            }
        }
        if spec.training_domain {
            legend.push(LegendEntry {
                text: "not predicted (outside training)".into(),
                handle: grey,
            });
        }
        if training_range {
            legend.push(LegendEntry {
                text: "training range".into(),
                handle: Handle::Line {
                    color: NEUTRAL_COLOR,
                    width: 1.0,
                    dash: Some(DOTTED),
                    marker: None,
                    open: false,
                },
            });
        }
    }
    let (_, width) = training_marker(spec.dense);
    legend.push(LegendEntry {
        text: if spec.observation_only {
            "observed design"
        } else {
            "training design"
        }
        .into(),
        handle: Handle::OpenMarker {
            color: TRAINING_EDGE_COLOR,
            shape: Shape::Circle,
            width,
            radius: None,
        },
    });
    if spec.crosses {
        legend.push(LegendEntry {
            text: format!("observed {name} violation (bad)"),
            handle: Handle::Marker {
                color: BAD_COLOR,
                shape: Shape::Cross,
            },
        });
    }
    legend.push(LegendEntry {
        text: "selected (for any measure)".into(),
        handle: Handle::OpenMarker {
            color: selected_color(),
            shape: Shape::Diamond,
            width: SELECTED_WIDTH,
            radius: None,
        },
    });
    legend
}

/// Radius-equivalent in pixels of the open diamond of a selected design: larger than a cross
/// (4.2), so the diamond surrounds an observation at the same place.
const SELECTED_RADIUS: f64 = 7.0;

/// Line width in pixels of the open diamond of a selected design.
const SELECTED_WIDTH: f64 = 2.0;

/// Return the edge color of a selected design: the yellow of the palette, darkened so a thin
/// outline keeps its contrast on white.
fn selected_color() -> [u8; 3] {
    darker_color(item_color(2), 0.7)
}

/// Return the selected rows of a design matrix in its first two columns, the map variables.
fn planar(designs: ArrayView2<'_, f64>, rows: impl Iterator<Item = usize>) -> Vec<[f64; 2]> {
    rows.map(|row| [designs[[row, 0]], designs[[row, 1]]])
        .collect()
}

/// Draw the two-dimensional progress map of one measure and one round.
///
/// Inputs: the figure data, the predicted grid of the round (`None` without a snapshot or for a
/// query box of zero width), the measure column, and the options. Output: the figure described in
/// [`top_down_iteration_progress_svg`], with `plotted` equal to the drawn designs.
fn map_figure(
    spec: &FigureSpec<'_>,
    grid: Option<&Grid>,
    measure: usize,
    options: &ProgressPlotOptions,
) -> Result<SvgPlot> {
    let figure = FigureOptions {
        title: spec.title[0].clone(),
        width: options.width,
        height: options.height,
        ..FigureOptions::default()
    };
    let axes = AxesOptions {
        x_label: spec.names[0].clone(),
        y_label: spec.names[1].clone(),
        x_limits: Some((spec.lower[0], spec.upper[0])),
        y_limits: Some((spec.lower[1], spec.upper[1])),
        ..AxesOptions::default()
    };
    let mut note: Vec<String> = spec.title[1..]
        .iter()
        .map(|line| figure.text().markup(line))
        .collect();
    if spec.unpredictable {
        note.push(NO_PREDICTION.into());
    }
    let design_space = !spec.observation_only && !spec.training_domain;
    let decor = Decor {
        legend: map_legend(spec, design_space),
        note: note.join("\n"),
        equal_aspect: spec.square,
        tick_count: Some(MAP_TICKS),
        items: "designs",
        ..Decor::default()
    };
    let x = Axis {
        low: spec.lower[0],
        high: spec.upper[0],
    };
    let y = Axis {
        low: spec.lower[1],
        high: spec.upper[1],
    };
    let mut canvas = Canvas::new(&figure, &axes, x, y, &decor)?;
    let view = [
        [spec.lower[0], spec.lower[1]],
        [spec.upper[0], spec.upper[1]],
    ];
    let shading = match (spec.observation_only, spec.training_domain, grid) {
        (true, _, _) | (false, true, None) => Shading::Whole,
        (false, true, Some(_)) => Shading::Outside([
            [spec.query[0].0, spec.query[1].0],
            [spec.query[0].1, spec.query[1].1],
        ]),
        (false, false, _) => Shading::None,
    };
    let training_range = design_space.then(|| {
        let column = |j: usize| {
            spec.designs
                .column(j)
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &v| {
                    (low.min(v), high.max(v))
                })
        };
        let (first, second) = (column(0), column(1));
        [[first.0, second.0], [first.1, second.1]]
    });
    let layers = MapLayers {
        view,
        shading,
        surface: grid.map(|grid| {
            (
                grid.nodes[0].as_slice(),
                grid.nodes[1].as_slice(),
                grid.values.column(measure).to_vec(),
            )
        }),
        limits: spec.limits,
        training_range,
        designs: planar(spec.designs.view(), 0..spec.designs.nrows()),
        violates: spec.violates.clone(),
        selected: planar(spec.selected, 0..spec.selected.nrows()),
        dense: spec.dense,
    };
    draw_map(&mut canvas, &layers)?;
    Ok(canvas.finish(spec.designs.nrows() + spec.selected.nrows(), 0))
}

/// Draw the slice figure of one measure and one round: one map per slab of the third design
/// variable, composed in a grid of at most `max_columns` panels per row.
///
/// Inputs: the figure data, the predicted slice grids of the round (`None` without a snapshot), the
/// slice count, the measure column, and the options. Output: the figure described in
/// [`top_down_iteration_progress_svg`], with `plotted` equal to the designs drawn in the panels.
fn slice_figure(
    spec: &FigureSpec<'_>,
    grids: Option<&[Option<Grid>]>,
    count: usize,
    measure: usize,
    options: &ProgressPlotOptions,
) -> Result<SvgPlot> {
    let (edges, centers) = slab_edges(spec.lower[2], spec.upper[2], count);
    let columns = count.min(options.max_columns);
    let rows = count.div_ceil(columns);
    let x = Axis {
        low: spec.lower[0],
        high: spec.upper[0],
    };
    let y = Axis {
        low: spec.lower[1],
        high: spec.upper[1],
    };
    // Layout: the first column holds the vertical tick labels and axis label; the bottom panels the
    // horizontal ones. The other panels leave these bands out, so every data area has one size.
    // The figure draws the default text sizes of `FigureOptions` (`ProgressPlotOptions` has no
    // text-size fields): the gutter holds the tick labels and the vertical label band.
    let text = FigureText::STANDARD;
    let gutter = (Ticks::new(y, SLICE_TICKS, false).max_width(text.axes)
        + 14.0
        + (text.label + 10.0)
        + 10.0)
        .ceil();
    let gaps = (columns - 1) as f64 * INNER_LEFT + columns as f64 * RIGHT_MARGIN;
    let data_width = ((f64::from(options.slice_width) - gutter - gaps) / columns as f64)
        .floor()
        .max(100.0);
    let ratio = (0.5 * y.high - 0.5 * y.low) / (0.5 * x.high - 0.5 * x.low);
    let data_height = if spec.square {
        (data_width * ratio).clamp(60.0, 4.0 * data_width)
    } else {
        data_width
    }
    .floor();
    let first_width = gutter + data_width + RIGHT_MARGIN;
    let inner_width = INNER_LEFT + data_width + RIGHT_MARGIN;
    let x3 = text.markup(&spec.names[2]);
    let mut stacks: Vec<(usize, usize, GridCell)> = Vec::with_capacity(count);
    let mut plotted = 0;
    for (index, &center) in centers.iter().enumerate() {
        let (row, column) = (index / columns, index % columns);
        let bottom = row + 1 == rows || index + columns >= count;
        let first = column == 0;
        let in_slab = |designs: ArrayView2<'_, f64>| {
            (0..designs.nrows())
                .filter(|&row| slab_holds(&edges, index, designs[[row, 2]]))
                .collect::<Vec<usize>>()
        };
        let training_rows = in_slab(spec.designs.view());
        let selected_rows = in_slab(spec.selected);
        let grid = grids.and_then(|grids| grids[index].as_ref());
        let shading = if spec.observation_only || spec.training_domain {
            match grid {
                Some(_) => Shading::Outside([
                    [spec.query[0].0, spec.query[1].0],
                    [spec.query[0].1, spec.query[1].1],
                ]),
                None => Shading::Whole,
            }
        } else {
            Shading::None
        };
        let note = format!(
            "{x3} = {} ({} designs)\nslab {} to {}",
            number(center),
            training_rows.len(),
            number(edges[index]),
            number(edges[index + 1])
        );
        let panel = FigureOptions {
            title: String::new(),
            width: (if first { first_width } else { inner_width }) as u32,
            height: (SLICE_TOP_BAND
                + data_height
                + if bottom {
                    SLICE_BOTTOM_BAND
                } else {
                    SLICE_INNER_BAND
                }) as u32,
            ..FigureOptions::default()
        };
        let panel_axes = AxesOptions {
            x_label: if bottom {
                spec.names[0].clone()
            } else {
                String::new()
            },
            y_label: if first {
                spec.names[1].clone()
            } else {
                String::new()
            },
            x_limits: Some((x.low, x.high)),
            y_limits: Some((y.low, y.high)),
            ..AxesOptions::default()
        };
        let decor = Decor {
            left_margin: Some(if first { gutter } else { INNER_LEFT }),
            x_tick_labels: bottom,
            y_tick_labels: first,
            reserve_x_label: bottom,
            tick_count: Some(SLICE_TICKS),
            note,
            equal_aspect: spec.square,
            items: "designs",
            ..Decor::default()
        };
        let mut canvas = Canvas::new(&panel, &panel_axes, x, y, &decor)?;
        let layers = MapLayers {
            view: [[x.low, y.low], [x.high, y.high]],
            shading,
            surface: grid.map(|grid| {
                (
                    grid.nodes[0].as_slice(),
                    grid.nodes[1].as_slice(),
                    grid.values.column(measure).to_vec(),
                )
            }),
            limits: spec.limits,
            training_range: None,
            designs: planar(spec.designs.view(), training_rows.iter().copied()),
            violates: training_rows
                .iter()
                .map(|&row| spec.violates[row])
                .collect(),
            selected: planar(spec.selected, selected_rows.iter().copied()),
            dense: spec.dense,
        };
        draw_map(&mut canvas, &layers)?;
        let shown = training_rows.len() + selected_rows.len();
        let height = canvas.figure_height - NOTE_LINE;
        let plot = canvas.finish(shown, 0);
        plotted += shown;
        stacks.push((
            row,
            column,
            GridCell {
                // The panel omits nothing, so it has no count note to remove.
                content: panel_content(&plot, ""),
                left: if first {
                    0.0
                } else {
                    first_width + (column - 1) as f64 * inner_width
                },
                top: 0.0,
                width: panel.width,
                height: height as u32,
            },
        ));
    }
    // One row height for each grid row.
    let mut row_heights = vec![0.0_f64; rows];
    for (row, _, cell) in &stacks {
        row_heights[*row] = row_heights[*row].max(f64::from(cell.height));
    }
    let cells = stacks
        .into_iter()
        .map(|(row, _, cell)| GridCell {
            top: row_heights[..row].iter().sum(),
            ..cell
        })
        .collect();
    let footer = if spec.observation_only {
        vec![format!(
            "the slabs split the design-space box in {x3}; titles count the observed designs of each slab"
        )]
    } else {
        vec![
            format!(
                "the slabs split the design-space box in {x3}; titles count the training designs of each slab;"
            ),
            format!(
                "regions hold at the slice's {x3}, designs at their own {x3}, so a design can lie on the other predicted side"
            ),
        ]
    };
    let mut header_notes: Vec<String> = spec.title[1..]
        .iter()
        .map(|line| text.markup(line))
        .collect();
    if spec.unpredictable {
        header_notes.push(NO_PREDICTION.into());
    }
    let svg = compose_figure(ComposedFigure {
        name: "Learning progress slices",
        text,
        title: text.markup(&spec.title[0]),
        header_notes,
        legend: map_legend(spec, false),
        legend_marker: None,
        definitions: violation_pattern(),
        cells,
        footer_notes: footer,
        // The view omits no design, so it writes no count note.
        count_note: String::new(),
    });
    Ok(SvgPlot {
        svg: crate::coordinate_band::bound_coordinates(svg),
        plotted,
        skipped: 0,
        hidden_back_faces: 0,
    })
}

/// Draw the three-dimensional progress view of one measure and one round as a scene.
///
/// Inputs: the figure data, the predicted volume of the round (`None` without a snapshot or for a
/// query box of zero width), the measure column, and the options. Output: the figure described in
/// [`top_down_iteration_progress_svg`], with `plotted` equal to the drawn designs.
///
/// Errors: an input error of [`isosurfaces_3d`] for a surface beyond its triangle limit, and the
/// layout errors of the scene renderer.
fn volume_figure(
    spec: &FigureSpec<'_>,
    grid: Option<&Grid>,
    measure: usize,
    options: &ProgressPlotOptions,
) -> Result<SvgPlot> {
    let box_limits: [[f64; 2]; 3] =
        std::array::from_fn(|axis| [spec.lower[axis], spec.upper[axis]]);
    let mut scene = Scene3d {
        axis_limits: Some(box_limits),
        title: spec.title[0].clone(),
        ..Scene3d::default()
    };
    let name = spec.measure_name;
    let mut unreached = Vec::new();
    if !spec.observation_only {
        let (lower, upper) = spec.limits;
        for (limit, side, relation, color, opacity) in [
            (lower, "lower", "<", item_color(0), 0.35),
            (upper, "upper", ">", item_color(3), 0.15),
        ] {
            if !limit.is_finite() {
                continue;
            }
            if let Some(grid) = grid {
                let n = grid.nodes[0].len();
                let column = grid.values.column(measure).to_vec();
                let volume = ArrayView3::from_shape((n, n, n), column.as_slice())
                    .expect("a volume holds one value per node");
                let surface = isosurfaces_3d(
                    &grid.nodes[0],
                    &grid.nodes[1],
                    &grid.nodes[2],
                    volume,
                    &[limit],
                    &FieldLimits::default(),
                )?;
                if surface.triangles.is_empty() {
                    unreached.push(format!("{side} limit"));
                }
                scene
                    .triangles
                    .extend(surface.triangles.into_iter().map(|triangle| Triangle3d {
                        points: triangle.points,
                        color,
                        opacity,
                        closed_surface: false,
                    }));
            }
            let level = number_text(limit);
            scene.legend.push(SceneLegendEntry {
                label: format!(
                    "predicted {name} = {level}; violated where {name} {relation} {level}"
                ),
                color,
                symbol: SceneSymbol::Surface,
                count: false,
            });
        }
        // The query box as dotted lines when it is smaller than the design-space box.
        let smaller = spec
            .query
            .iter()
            .zip(spec.lower.iter().zip(spec.upper))
            .any(|(&(low, high), (&box_low, &box_high))| low > box_low || high < box_high);
        if grid.is_some() && smaller {
            let corner = |index: usize| -> [f64; 3] {
                std::array::from_fn(|axis| {
                    if index >> axis & 1 == 1 {
                        spec.query[axis].1
                    } else {
                        spec.query[axis].0
                    }
                })
            };
            for first in 0..8 {
                for bit in 0..3 {
                    let second = first | 1 << bit;
                    if second != first {
                        scene.lines.push(Line3d {
                            points: [corner(first), corner(second)],
                            color: GUIDE_COLOR,
                            width: 0.8,
                            pattern: LinePattern::Dotted,
                            opacity: 1.0,
                            layer: LineLayer::Data,
                        });
                    }
                }
            }
        }
    }
    // Designs: grey training (or observed) points, red crosses at observed violations above them,
    // and larger yellow selected points.
    let position = |row: ArrayView1<'_, f64>| [row[0], row[1], row[2]];
    let (radius, _) = training_marker(spec.dense);
    scene
        .points
        .extend(spec.designs.rows().into_iter().map(|row| Point3d {
            position: position(row),
            color: TRAINING_EDGE_COLOR,
            radius,
            opacity: 1.0,
            marker: SceneMarker::Disc,
            role: PointRole::Design,
        }));
    scene.points.extend(
        spec.designs
            .rows()
            .into_iter()
            .zip(&spec.violates)
            .filter(|(_, violated)| **violated)
            .map(|(row, _)| Point3d {
                position: position(row),
                color: BAD_COLOR,
                radius: 4.2,
                opacity: 1.0,
                marker: SceneMarker::Cross,
                role: PointRole::Mark,
            }),
    );
    scene
        .points
        .extend(spec.selected.rows().into_iter().map(|row| Point3d {
            position: position(row),
            color: item_color(2),
            radius: 5.5,
            opacity: 1.0,
            marker: SceneMarker::Disc,
            role: PointRole::Design,
        }));
    scene.legend.push(SceneLegendEntry {
        label: if spec.observation_only {
            "observed design"
        } else {
            "training design"
        }
        .into(),
        color: TRAINING_EDGE_COLOR,
        symbol: SceneSymbol::Point,
        count: true,
    });
    if spec.crosses {
        scene.legend.push(SceneLegendEntry {
            label: format!("observed {name} violation (bad)"),
            color: BAD_COLOR,
            symbol: SceneSymbol::Point,
            count: true,
        });
    }
    scene.legend.push(SceneLegendEntry {
        label: "selected (for any measure)".into(),
        color: item_color(2),
        symbol: SceneSymbol::Point,
        count: true,
    });
    // Title lines under the title: a limit without a surface is named on the last line.
    let mut lines: Vec<String> = spec.title[1..].to_vec();
    if !unreached.is_empty() {
        let last = lines.last_mut().expect("a title has a second line");
        write!(last, "; {} not reached", unreached.join(" and ")).unwrap();
    }
    if spec.observation_only {
        lines.push("no model snapshot: no predicted boundary".into());
    } else if spec.unpredictable {
        lines.push(NO_PREDICTION.into());
    }
    let extra_note: String = lines
        .iter()
        .map(|line| format!("\n{}", FigureText::STANDARD.markup(line)))
        .collect();
    let (elevation, azimuth) = CAMERA_ANGLES;
    let camera = Camera3d {
        azimuth,
        elevation,
        normalize_axes: true,
        axis_labels: std::array::from_fn(|axis| spec.names[axis].clone()),
        ..Camera3d::default()
    };
    // The primitive limit covers every primitive, so a valid input never fails after the
    // predictions; the design limit was checked before them.
    let primitives = scene.points.len() + scene.lines.len() + scene.triangles.len();
    let figure = FigureOptions {
        width: options.width,
        height: options.height,
        max_points: primitives.max(1),
        ..FigureOptions::default()
    };
    let shown = spec.designs.nrows() + spec.selected.nrows();
    let mut plot = render_scene(
        &scene,
        &camera,
        &figure,
        &AxesOptions::default(),
        SceneRenderExtras {
            extra_note,
            // The view omits no design, so it writes no count note.
            count_note: Some(String::new()),
            ..SceneRenderExtras::default()
        },
    )?;
    plot.plotted = shown;
    plot.skipped = 0;
    Ok(plot)
}
