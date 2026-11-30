//! Convert retained runs of `designopt_point::bayesian` into the progress frames and the history
//! view of `designopt-plotting`.
//!
//! Behavior: [`bayesian_progress_1d`] reads a one-variable `BayesianOptimizationResult` and the
//! design box of the run. It returns one [`BayesianProgressFigure`] for the initial design and one
//! for each selected iteration record. Each figure holds its file stem (`InitialData`,
//! `Iteration-<n>`), the frame record that it draws, and the SVG figure of
//! `designopt_plotting::bayesian_frame_svg`. The upper panel draws the retained model of the frame
//! on an evenly spaced grid of the design interval: its mean, its 95 % band, the objective curve
//! of [`ObjectiveCurve`], the earlier designs, and the new designs. The lower panel draws the
//! acquisition of the model before the iteration. [`BayesianProgressOptions`] sets the grid size
//! and its cap, the objective-curve source, the frame stride, and the legend. [`bayesian_history`]
//! copies the scalar records of a run of any dimension into a `BayesianHistory` for
//! `designopt_plotting::bayesian_history_svg`; it needs no model and calls nothing. A program
//! saves the figures:
//!
//! ```rust,no_run
//! use designopt_core::DesignBox;
//! use designopt_examples::bayesian_progress::{
//!     BayesianProgressOptions, bayesian_history, bayesian_progress_1d,
//! };
//! use designopt_plotting::output::create_run_folder;
//! use designopt_plotting::{BayesianFigureOptions, PlotOptions, bayesian_history_svg};
//! use designopt_point::bayesian::{AcquisitionFunction, BayesianOptions, bayesian_optimization};
//! use designopt_point::population::PopulationProblem;
//! use ndarray::{ArrayView1, array};
//! use rand::SeedableRng;
//! use rand_chacha::ChaCha8Rng;
//!
//! let bounds = DesignBox::new(array![-1.0], array![1.0])?;
//! let mut objective = |x: ArrayView1<'_, f64>| -> designopt_core::Result<f64> {
//!     Ok((x[0] - 0.25).powi(2))
//! };
//! let options = BayesianOptions {
//!     initial_evaluations: 3,
//!     max_iterations: 5,
//!     ..BayesianOptions::default()
//! };
//! let mut problem = PopulationProblem::new(&mut objective, &bounds);
//! let result = bayesian_optimization(&mut problem, None, &mut ChaCha8Rng::seed_from_u64(1), &options)?;
//! drop(problem);
//! // The frames evaluate the objective once on the grid, outside the solver counts.
//! let figures = bayesian_progress_1d(
//!     &result,
//!     &bounds,
//!     Some(&mut objective),
//!     &mut AcquisitionFunction::default(),
//!     &BayesianProgressOptions::default(),
//!     &PlotOptions::default(),
//! )?;
//! let folder = create_run_folder("RESULTS", "bayesian_progress")?;
//! for figure in &figures {
//!     figure.plot.write(folder.join(format!("{}.svg", figure.name)))?;
//! }
//! let history_plot = PlotOptions { height: 260, ..PlotOptions::default() };
//! bayesian_history_svg(&bayesian_history(&result), &BayesianFigureOptions::default(), &history_plot)?
//!     .write(folder.join("bayesian_history.svg"))?;
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```
//!
//! Theory: the model before an iteration chose that iteration's new design, so the acquisition
//! panel shows the acquisition of `previous_surrogate`, with the previous best value and the
//! exploration offset of the record. The upper panel shows the model updated with the new
//! observation. The band `mean ± 1.96 standard deviations` is the central 95 % interval of the
//! Gaussian prediction with response uncertainty; it shows the predictive spread of the model,
//! not a calibrated probability. The acquisition uses the latent uncertainty, as the solver does.
//! The frames read retained evidence only: they never refit a model and never rerun an
//! acquisition search. The objective curve and the acquisition evaluations are plot work outside
//! the solver, so they do not change the counts of the result. The history view draws the
//! retained scalars only; a gap in the retained iteration numbers breaks its lines, so it does not
//! claim values between retained records. The ports follow DesignOptPy `plot_bayesian_progress_1d`
//! and `plot_bayesian_history`.
//!
//! Under modeled feasibility (`BayesianOptions::modeled_feasibility`) the stored score of an iteration
//! is the acquisition weighted by the modeled probability of feasibility, or the probability alone
//! before a feasible observation exists. The frames then draw that score with the feasibility model of
//! the record (`previous_feasibility_model`), and both views name it by the `acquisition_kind` of the
//! record (`designopt_plotting::BayesianScoreKind`).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::rc::Rc;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_plotting::{
    AcquisitionZeroTest, BayesianAcquisitionPanel, BayesianCurve, BayesianFigureOptions,
    BayesianFrame, BayesianHistory, BayesianHistoryRecord, BayesianScoreKind, PlotOptions, SvgPlot,
    bayesian_frame_svg,
};
use designopt_point::Objective;
use designopt_point::bayesian::{
    AcquisitionFunction, BayesianAcquisitionKind, BayesianIteration, BayesianOptimizationResult,
    FeasibilityModel, SurrogateModel, UncertaintyKind, expected_improvement,
    probability_of_improvement,
};
use ndarray::{Array2, ArrayView2};

use crate::population_stages::linspace;

/// Source of the objective curve of the Bayesian progress frames.
///
/// The DesignOptPy names of the choices are `evaluate`, `omit`, and an array.
#[derive(Debug, Clone, Default)]
pub enum ObjectiveCurve {
    /// `evaluate`: call the objective once with every grid row and draw the values as
    /// `objective (true)`. This is the default.
    #[default]
    Evaluate,
    /// `omit`: draw no objective curve and call nothing.
    Omit,
    /// A supplied curve of shape `(n, 2)`, `n >= 2`, with finite entries: column 0 holds designs
    /// and column 1 objective values. It is drawn in row order as `objective (supplied)`, and
    /// nothing is called.
    Supplied(Array2<f64>),
}

/// Controls of [`bayesian_progress_1d`]. Size, title, and item budget come from `PlotOptions`.
#[derive(Debug, Clone)]
pub struct BayesianProgressOptions {
    /// Grid points of every drawn curve, evenly spaced from the lower to the upper bound, both
    /// included. At least 2; default 1000.
    pub number_evaluation_points: usize,
    /// Largest accepted `number_evaluation_points`, at least 1; default 1000000. A larger grid is
    /// an input error before the grid exists and before any call, so a mistyped size cannot start
    /// a long computation.
    pub max_evaluation_points: usize,
    /// Source of the objective curve; default [`ObjectiveCurve::Evaluate`].
    pub objective_curve: ObjectiveCurve,
    /// Positive record stride, default 1: the frames show record `k` (zero-based, in the retained
    /// history) when `k % frame_stride == 0`, and always the last record.
    pub frame_stride: usize,
    /// Legend switch of every frame.
    pub figure: BayesianFigureOptions,
}

impl Default for BayesianProgressOptions {
    /// Return the DesignOptPy defaults: 1000 grid points, the cap 1000000, the evaluated
    /// objective curve, every record, and a legend.
    fn default() -> Self {
        Self {
            number_evaluation_points: 1000,
            max_evaluation_points: 1_000_000,
            objective_curve: ObjectiveCurve::Evaluate,
            frame_stride: 1,
            figure: BayesianFigureOptions::default(),
        }
    }
}

impl BayesianProgressOptions {
    /// Check the controls that need no result.
    ///
    /// Errors (`InvalidInput`), in this order: `frame_stride` zero ("frame_stride must be a
    /// positive integer"); `number_evaluation_points` below 2 ("number_evaluation_points must be at
    /// least two"); `max_evaluation_points` zero ("max_evaluation_points must be a positive
    /// integer"); a supplied curve that is not finite, not two columns wide, or shorter than two
    /// rows ("objective_curve must be 'evaluate', 'omit', or a finite array with two columns and
    /// at least two rows"); and `number_evaluation_points > max_evaluation_points`
    /// ("number_evaluation_points exceeds max_evaluation_points"). The texts are the DesignOptPy
    /// texts without the final period.
    pub fn validate(&self) -> Result<()> {
        if self.frame_stride == 0 {
            return input_error("frame_stride must be a positive integer");
        }
        if self.number_evaluation_points < 2 {
            return input_error("number_evaluation_points must be at least two");
        }
        if self.max_evaluation_points == 0 {
            return input_error("max_evaluation_points must be a positive integer");
        }
        if let ObjectiveCurve::Supplied(curve) = &self.objective_curve
            && (curve.ncols() != 2 || curve.nrows() < 2 || curve.iter().any(|v| !v.is_finite()))
        {
            return input_error(
                "objective_curve must be 'evaluate', 'omit', or a finite array with two columns and at least two rows",
            );
        }
        // The cap is checked before the grid exists, so no allocation or call precedes it.
        if self.number_evaluation_points > self.max_evaluation_points {
            return input_error("number_evaluation_points exceeds max_evaluation_points");
        }
        Ok(())
    }
}

/// One drawn progress frame of [`bayesian_progress_1d`].
#[derive(Debug, Clone)]
pub struct BayesianProgressFigure {
    /// File stem: `InitialData`, or `Iteration-<n>` with the iteration number padded with zeros
    /// to the digits of the largest retained iteration number, such as `Iteration-007`. The names
    /// therefore sort in iteration order. Save the figure as `<name>.svg`.
    pub name: String,
    /// The frame record that `plot` draws: grid, prediction, objective curve, designs, and the
    /// acquisition panel with its values and zero test. Tests and callers read the drawn numbers
    /// here instead of from the SVG text.
    pub frame: BayesianFrame,
    /// The SVG figure of `designopt_plotting::bayesian_frame_svg`.
    pub plot: SvgPlot,
}

/// Draw the progress frames of a retained one-variable Bayesian optimization run.
///
/// Inputs:
///
/// - `result`: a result of `designopt_point::bayesian` with one design variable. The frames need
///   `initial_points`, `initial_surrogate`, and, for each selected record, `surrogate` and
///   `previous_surrogate` (`BayesianOptions::retain_surrogates`, the default, and retained
///   iteration history). The first `initial_points.nrows()` rows of `evaluated_points` are the
///   initial designs; record `r` shows the first `r.evaluation_offset` rows as earlier designs (all
///   rows when the offset is larger) and its own `evaluated_points` as new designs.
/// - `bounds`: the design box of the run, which the result does not keep; one variable with
///   `lower < upper`. The grid holds `number_evaluation_points` evenly spaced designs from the
///   lower to the upper bound, both included.
/// - `objective`: the objective of the run, needed exactly for [`ObjectiveCurve::Evaluate`] and
///   `None` otherwise. It receives every grid row in one `evaluate_rows` call.
/// - `acquisition_function`: the acquisition of the run. Each selected record calls it once on
///   the grid as `(grid, previous_surrogate, previous_best_value, exploration)`.
///   `ExpectedImprovement` (the default) calls `expected_improvement` and is named `expected
///   improvement (EI)` with the zero test against the objective scale (`objective range`);
///   `ProbabilityOfImprovement` calls `probability_of_improvement` and is named `probability of
///   improvement (PI)` with the zero test against 1 (`scale`); `Custom(callback)` calls the
///   callback and is named `acquisition` of a `supplied function`, without a zero test, because
///   its scale is unknown. The curve is truthful only when this is the acquisition of the run;
///   the result does not record which function the run used.
/// - `options`: grid size and cap, objective-curve source, frame stride, and legend.
/// - `plot`: size, title, and item budget of every frame (see `bayesian_frame_svg`).
///
/// Output: the initial frame, then one frame per selected record in record order. The initial
/// frame is titled `Bayesian optimization, initial data (<n> designs)` and shows the initial
/// model and designs; an iteration frame is titled `Bayesian optimization, iteration <i>`, with
/// the actual iteration number of the record, and shows the updated model. Each band uses
/// `predict(grid, UncertaintyKind::Response)`. The objective scale of the expected-improvement
/// zero test is the range (largest minus smallest value) of the drawn objective curve; without a
/// curve, of the finite `evaluated_objectives` of the result (a fresh final observation
/// included); 1 when that range is zero. The objective and acquisition calls are outside the
/// solver counts.
///
/// Order of the checks: `options.validate()`, `plot.validate()`, one design variable in `bounds`
/// and in `evaluated_points` with `lower < upper`, aligned observations, the objective rule, the
/// initial evidence, the retained models of the initial frame and of every selected record, the
/// item budget of the largest frame against `plot.max_points`, the layout dry run, and the grid.
/// The layout dry run draws a stand-in frame of each legend layout with `bayesian_frame_svg`: two
/// grid points, zero values, and the texts of the drawn frames. The renderer checks that read
/// only `plot` and the frame texts (linear axes, and room for the title, the legend, and the axes)
/// do not depend on the drawn values, so a stand-in fails them exactly when a drawn frame would.
/// Then the objective is called once. A call that fails a check therefore makes no objective call
/// and no model call. The finite scale of the expected-improvement zero test is checked after the
/// objective call, because an evaluated curve sets it, and before any model call.
///
/// Errors:
///
/// - `InvalidInput`: the errors of [`BayesianProgressOptions::validate`] and of
///   `PlotOptions::validate`; another dimension ("Bayesian progress frames need one design
///   variable"); a fixed design variable; `evaluated_objectives` or a record's
///   `evaluated_objectives` without one value per evaluated row; `Evaluate` without an objective
///   ("objective_curve Evaluate needs the objective; pass it"); an objective with `Omit` or
///   `Supplied` ("the objective is used only for objective_curve Evaluate; pass None");
///   `initial_points` `None` ("initial DOE evidence is unavailable") or without rows ("the result
///   does not retain its initial design of experiments"); a missing model ("the result does not
///   retain a surrogate for this frame; rerun the optimization with
///   BayesianOptions::retain_surrogates set and retained iteration history"); a frame with more
///   grid points, curve points, and designs than `plot.max_points`; from the layout dry run, a
///   `plot.x_scale` or `plot.y_scale` that is not linear ("this plot draws linear axes only: set
///   x_scale and y_scale to linear") and a figure too small for its title, legend, and axes; a
///   design interval without a finite, strictly increasing grid of `number_evaluation_points`
///   designs, as for a very narrow or a very wide interval ("the design interval gives no finite,
///   strictly increasing grid of number_evaluation_points designs: rescale the design variable or
///   use fewer grid points"); an objective range that overflows to infinity (objective values near
///   the largest `f64`), which leaves the expected-improvement zero test without a finite scale
///   ("the objective range overflows to infinity, so the expected-improvement zero test has no
///   finite scale"); and the errors of `bayesian_frame_svg` on the drawn values, such as an
///   overflowing 95 % band.
/// - `Evaluation`: a failing objective, model, or acquisition (propagated); an objective that
///   does not return one finite value per grid point ("objective must return one finite scalar
///   per evaluation point"); a model that does not predict one value per grid point; and an
///   acquisition that does not return one finite nonnegative value per grid point
///   ("acquisition_function must return one finite nonnegative value per grid point").
///
/// Score of a record (the DesignOptPy label rule): a record of kind `FeasibilityWeighted` draws
/// `acquisition(grid, previous_surrogate, previous_best_value, exploration) *
/// previous_feasibility_model.probability(grid)`, and a record of kind `Feasibility` draws
/// `previous_feasibility_model.probability(grid)` with the zero-test scale 1 (`scale`); the score check
/// (one finite nonnegative value per grid point) applies to the product. The panel carries the kind,
/// so `bayesian_frame_svg` names the score. A record of these kinds without `previous_feasibility_model`
/// is the `InvalidInput` "the result does not retain a feasibility model for this frame; rerun the
/// optimization with BayesianOptions::retain_surrogates set and retained iteration history", checked
/// with the retained models, before any call. Theory: the search optimized this product with these
/// models, so the curve shows the search score, not the plain acquisition of the objective model.
pub fn bayesian_progress_1d(
    result: &BayesianOptimizationResult,
    bounds: &DesignBox,
    objective: Option<&mut dyn Objective>,
    acquisition_function: &mut AcquisitionFunction<'_>,
    options: &BayesianProgressOptions,
    plot: &PlotOptions,
) -> Result<Vec<BayesianProgressFigure>> {
    options.validate()?;
    plot.validate()?;
    if bounds.dimension() != 1 || result.evaluated_points.ncols() != 1 {
        return input_error("Bayesian progress frames need one design variable");
    }
    let (lower, upper) = (bounds.lower()[0], bounds.upper()[0]);
    if lower >= upper {
        return input_error(
            "Bayesian progress frames need lower < upper of the design variable, so the grid spans an interval",
        );
    }
    let evaluated = &result.evaluated_points;
    let objectives = &result.evaluated_objectives;
    if objectives.len() != evaluated.nrows() {
        return input_error(
            "evaluated_objectives of the result must hold one value per evaluated point",
        );
    }
    let objective = match (&options.objective_curve, objective) {
        (ObjectiveCurve::Evaluate, Some(objective)) => Some(objective),
        (ObjectiveCurve::Evaluate, None) => {
            return input_error("objective_curve Evaluate needs the objective; pass it");
        }
        (_, Some(_)) => {
            return input_error(
                "the objective is used only for objective_curve Evaluate; pass None",
            );
        }
        (_, None) => None,
    };
    let initial_count = match &result.initial_points {
        None => return input_error("initial DOE evidence is unavailable"),
        Some(points) if points.nrows() == 0 => {
            return input_error("the result does not retain its initial design of experiments");
        }
        Some(points) => points.nrows(),
    };
    let initial_model = retained_model(&result.initial_surrogate)?;
    // A record is drawn when its index is a multiple of the stride, and the last record always.
    let records = &result.history;
    let selected: Vec<_> = records
        .iter()
        .enumerate()
        .filter(|(index, _)| index % options.frame_stride == 0 || index + 1 == records.len())
        .map(|(_, record)| record)
        .collect();
    for record in &selected {
        retained_model(&record.surrogate)?;
        retained_model(&record.previous_surrogate)?;
        if record.acquisition_kind != BayesianAcquisitionKind::Acquisition {
            retained_feasibility_model(record)?;
        }
        if record.evaluated_points.ncols() != 1
            || record.evaluated_objectives.len() != record.evaluated_points.nrows()
        {
            return input_error(
                "the evaluated points of a record need one design variable and one objective per row",
            );
        }
    }
    let n = options.number_evaluation_points;
    let curve_points = match &options.objective_curve {
        ObjectiveCurve::Evaluate => n,
        ObjectiveCurve::Omit => 0,
        ObjectiveCurve::Supplied(curve) => curve.nrows(),
    };
    // Each frame draws the grid, the curve, and its designs; the largest frame decides the budget.
    let largest_frame = selected
        .iter()
        .map(|record| {
            record
                .evaluation_offset
                .min(evaluated.nrows())
                .saturating_add(record.evaluated_points.nrows())
        })
        .chain([initial_count.min(evaluated.nrows())])
        .max()
        .unwrap_or(0)
        .saturating_add(n)
        .saturating_add(curve_points);
    if largest_frame > plot.max_points {
        return input_error(&format!(
            "the Bayesian frame has {largest_frame} grid points, curve points, and designs, more than plot.max_points"
        ));
    }
    // Layout dry run: the linear-axes rule and the room for the title, the legend, and the axes
    // depend only on `plot` and on the frame texts, not on the drawn values. A stand-in frame of
    // each legend layout (two grid points, zero values, the texts of the frame) therefore fails
    // these checks of `bayesian_frame_svg` exactly when a drawn frame would.
    let curve_label = match &options.objective_curve {
        ObjectiveCurve::Evaluate => Some(EVALUATED_CURVE_LABEL),
        ObjectiveCurve::Omit => None,
        ObjectiveCurve::Supplied(_) => Some(SUPPLIED_CURVE_LABEL),
    };
    let stand_in_panel = acquisition_panel(acquisition_function, 1.0);
    let dry_run =
        |iteration: Option<usize>, new_design: bool, kind: BayesianScoreKind| -> Result<()> {
            let (title, mean_label, earlier_label) = frame_texts(iteration, initial_count);
            let stand_in = BayesianFrame {
                title,
                design: vec![lower, upper],
                mean: vec![0.0; 2],
                standard_deviation: vec![0.0; 2],
                mean_label: mean_label.into(),
                objective_curve: curve_label.map(|label| BayesianCurve {
                    label: label.into(),
                    points: Vec::new(),
                }),
                earlier_designs: Vec::new(),
                earlier_label: earlier_label.into(),
                new_designs: if new_design {
                    vec![[lower, 0.0]]
                } else {
                    Vec::new()
                },
                acquisition: BayesianAcquisitionPanel {
                    values: iteration.map(|_| vec![0.0; 2]),
                    acquisition_kind: kind,
                    ..stand_in_panel.clone()
                },
            };
            bayesian_frame_svg(&stand_in, &options.figure, plot).map(drop)
        };
    dry_run(None, false, BayesianScoreKind::Acquisition)?;
    // An iteration frame lists `new design` in its legend only when its record evaluated a design,
    // and its score kind sets the panel texts.
    for kind in BayesianScoreKind::ALL {
        for new_design in [true, false] {
            if let Some(record) = selected.iter().find(|record| {
                (record.evaluated_points.nrows() > 0) == new_design
                    && score_kind(record.acquisition_kind) == kind
            }) {
                dry_run(Some(record.iteration), new_design, kind)?;
            }
        }
    }
    // Evenly spaced points of a very narrow interval can round to one value, and the step of a
    // very wide interval overflows. Such a grid has no drawable design axis.
    let design = linspace(lower, upper, n);
    if design.iter().any(|v| !v.is_finite()) || design.windows(2).any(|w| w[0] >= w[1]) {
        return input_error(
            "the design interval gives no finite, strictly increasing grid of number_evaluation_points designs: rescale the design variable or use fewer grid points",
        );
    }

    // Every input check passed; the one objective call follows.
    let grid = Array2::from_shape_vec((n, 1), design.clone()).expect("one grid row per design");
    let objective_curve = match (&options.objective_curve, objective) {
        (ObjectiveCurve::Evaluate, Some(objective)) => {
            let values = objective.evaluate_rows(grid.view())?;
            if values.len() != n || values.iter().any(|v| !v.is_finite()) {
                return Err(DesignOptError::Evaluation(
                    "objective must return one finite scalar per evaluation point".into(),
                ));
            }
            Some(BayesianCurve {
                label: EVALUATED_CURVE_LABEL.into(),
                points: design.iter().zip(&values).map(|(&x, &y)| [x, y]).collect(),
            })
        }
        (ObjectiveCurve::Supplied(curve), _) => Some(BayesianCurve {
            label: SUPPLIED_CURVE_LABEL.into(),
            points: curve
                .rows()
                .into_iter()
                .map(|row| [row[0], row[1]])
                .collect(),
        }),
        _ => None,
    };
    // The zero test of expected improvement compares with the range of the drawn objective;
    // without a curve, with the range of the observed objectives.
    let scale_values: Vec<f64> = match &objective_curve {
        Some(curve) => curve.points.iter().map(|p| p[1]).collect(),
        None => objectives.to_vec(),
    };
    let objective_scale = match finite_range(&scale_values) {
        range if range > 0.0 => range,
        _ => 1.0,
    };
    let panel = acquisition_panel(acquisition_function, objective_scale);
    // Objective values near the largest f64 give a range that overflows to infinity. The zero
    // test then has no finite scale. The check runs here, before any model call; only an
    // evaluated objective curve must come first, because its values set the range.
    if panel
        .zero_test
        .as_ref()
        .is_some_and(|test| !test.scale.is_finite())
    {
        return input_error(
            "the objective range overflows to infinity, so the expected-improvement zero test has no finite scale",
        );
    }
    // The digits of the largest retained iteration number, so Iteration-005 sorts before
    // Iteration-100 also in a sparse history.
    let digits = records
        .iter()
        .map(|record| record.iteration)
        .max()
        .unwrap_or(0)
        .to_string()
        .len();
    let designs = |count: usize| -> Vec<[f64; 2]> {
        (0..count.min(evaluated.nrows()))
            .map(|row| [evaluated[[row, 0]], objectives[row]])
            .collect()
    };

    let mut figures = Vec::with_capacity(selected.len() + 1);
    let (mean, standard_deviation) = prediction(initial_model.as_ref(), grid.view())?;
    let (title, mean_label, earlier_label) = frame_texts(None, initial_count);
    let frame = BayesianFrame {
        title,
        design: design.clone(),
        mean,
        standard_deviation,
        mean_label: mean_label.into(),
        objective_curve: objective_curve.clone(),
        earlier_designs: designs(initial_count),
        earlier_label: earlier_label.into(),
        new_designs: Vec::new(),
        acquisition: panel.clone(),
    };
    figures.push(drawn("InitialData".into(), frame, options, plot)?);
    for record in selected {
        let previous_model = retained_model(&record.previous_surrogate)?;
        let kind = score_kind(record.acquisition_kind);
        let values = match kind {
            BayesianScoreKind::Acquisition => acquisition_scores(
                acquisition_function,
                grid.view(),
                previous_model,
                record.previous_best_value,
                record.exploration,
            )?,
            BayesianScoreKind::FeasibilityWeighted => {
                let scores = acquisition_scores(
                    acquisition_function,
                    grid.view(),
                    previous_model,
                    record.previous_best_value,
                    record.exploration,
                )?;
                let probability = retained_feasibility_model(record)?.probability(grid.view())?;
                checked_scores(
                    scores
                        .iter()
                        .zip(&probability)
                        .map(|(score, pf)| score * pf)
                        .collect(),
                )?
            }
            BayesianScoreKind::Feasibility => checked_scores(
                retained_feasibility_model(record)?
                    .probability(grid.view())?
                    .to_vec(),
            )?,
        };
        // Probability alone lies in [0, 1], so its zero test uses the scale 1; the weighted score
        // keeps the test of the acquisition, because `EI * PF <= EI`.
        let zero_test = match kind {
            BayesianScoreKind::Feasibility => Some(AcquisitionZeroTest {
                scale: 1.0,
                scale_label: "scale".into(),
            }),
            _ => panel.zero_test.clone(),
        };
        let (mean, standard_deviation) =
            prediction(retained_model(&record.surrogate)?.as_ref(), grid.view())?;
        let (title, mean_label, earlier_label) = frame_texts(Some(record.iteration), initial_count);
        let frame = BayesianFrame {
            title,
            design: design.clone(),
            mean,
            standard_deviation,
            mean_label: mean_label.into(),
            objective_curve: objective_curve.clone(),
            earlier_designs: designs(record.evaluation_offset),
            earlier_label: earlier_label.into(),
            new_designs: record
                .evaluated_points
                .rows()
                .into_iter()
                .zip(&record.evaluated_objectives)
                .map(|(row, &value)| [row[0], value])
                .collect(),
            acquisition: BayesianAcquisitionPanel {
                values: Some(values),
                zero_test,
                acquisition_kind: kind,
                ..panel.clone()
            },
        };
        let name = format!("Iteration-{:0digits$}", record.iteration);
        figures.push(drawn(name, frame, options, plot)?);
    }
    Ok(figures)
}

/// Return the scalar history of a Bayesian run for `designopt_plotting::bayesian_history_svg`.
///
/// Input: a result of `designopt_point::bayesian` of any dimension. Only
/// `initial_objective_value`, `n_iterations`, and the `iteration`, `objective_value`,
/// `predicted_improvement`, and `acquisition_kind` of each retained record are read; no model is
/// needed and nothing is called. Output: the history with the records in result order. `None` stays `None` (the view
/// draws no initial point), and nonfinite values stay nonfinite (the view breaks its lines there),
/// as in DesignOptPy. An empty `history` gives a history without records, which the view shows
/// with its note. The function cannot fail.
pub fn bayesian_history(result: &BayesianOptimizationResult) -> BayesianHistory {
    BayesianHistory {
        initial_objective_value: result.initial_objective_value,
        records: result
            .history
            .iter()
            .map(|record| BayesianHistoryRecord {
                iteration: record.iteration,
                objective_value: record.objective_value,
                predicted_improvement: record.predicted_improvement.to_vec(),
                acquisition_kind: score_kind(record.acquisition_kind),
            })
            .collect(),
        n_iterations: result.n_iterations,
    }
}

/// Legend text of an evaluated objective curve.
const EVALUATED_CURVE_LABEL: &str = "objective (true)";
/// Legend text of a supplied objective curve.
const SUPPLIED_CURVE_LABEL: &str = "objective (supplied)";

/// Return the title and the legend texts of the mean and of the earlier designs of a frame.
///
/// Inputs: `None` for the initial frame or `Some(i)` for the frame of iteration `i`, and the
/// number of initial designs. Output: `(title, mean label, earlier-design label)`. The drawn
/// frames and the stand-in frames of the layout dry run use the same texts, so the dry run checks
/// the layout that is drawn.
fn frame_texts(
    iteration: Option<usize>,
    initial_count: usize,
) -> (String, &'static str, &'static str) {
    match iteration {
        None => (
            format!("Bayesian optimization, initial data ({initial_count} designs)"),
            "surrogate mean",
            "evaluated design",
        ),
        Some(iteration) => (
            format!("Bayesian optimization, iteration {iteration}"),
            "surrogate mean (updated)",
            "earlier design",
        ),
    }
}

/// Return an `InvalidInput` error with the given message.
fn input_error<T>(message: &str) -> Result<T> {
    Err(DesignOptError::InvalidInput(message.into()))
}

/// Return the retained model, or the input error that names the retention option.
fn retained_model(model: &Option<Rc<dyn SurrogateModel>>) -> Result<&Rc<dyn SurrogateModel>> {
    model.as_ref().ok_or_else(|| {
        DesignOptError::InvalidInput(
            "the result does not retain a surrogate for this frame; rerun the optimization with BayesianOptions::retain_surrogates set and retained iteration history".into(),
        )
    })
}

/// Return the plotting score kind of a record kind; the two enums map one to one.
fn score_kind(kind: BayesianAcquisitionKind) -> BayesianScoreKind {
    match kind {
        BayesianAcquisitionKind::Acquisition => BayesianScoreKind::Acquisition,
        BayesianAcquisitionKind::FeasibilityWeighted => BayesianScoreKind::FeasibilityWeighted,
        BayesianAcquisitionKind::Feasibility => BayesianScoreKind::Feasibility,
    }
}

/// Return the retained feasibility model of a modeled-feasibility record, or the input error that
/// names the retention option.
fn retained_feasibility_model(record: &BayesianIteration) -> Result<&FeasibilityModel> {
    record.previous_feasibility_model.as_ref().ok_or_else(|| {
        DesignOptError::InvalidInput(
            "the result does not retain a feasibility model for this frame; rerun the optimization with BayesianOptions::retain_surrogates set and retained iteration history".into(),
        )
    })
}

/// Return the scores of a frame after the score check: one finite nonnegative value per grid point.
fn checked_scores(scores: Vec<f64>) -> Result<Vec<f64>> {
    if scores.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
        return Err(DesignOptError::Evaluation(
            "acquisition_function must return one finite nonnegative value per grid point".into(),
        ));
    }
    Ok(scores)
}

/// Return the mean and the response standard deviation of `model` on the grid.
///
/// Errors: the model error, or `Evaluation` when the prediction does not hold one value per grid
/// point.
fn prediction(
    model: &dyn SurrogateModel,
    grid: ArrayView2<'_, f64>,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let prediction = model.predict(grid, UncertaintyKind::Response)?;
    if prediction.mean().len() != grid.nrows() {
        return Err(DesignOptError::Evaluation(
            "surrogate model prediction must hold one value per query row".into(),
        ));
    }
    Ok((
        prediction.mean().to_vec(),
        prediction.standard_deviation().to_vec(),
    ))
}

/// Return the acquisition scores of the previous model on the grid.
///
/// Inputs: the acquisition, the grid rows, the shared handle of the model before the iteration
/// (the record's `previous_surrogate`, as the solver passed it), its incumbent objective
/// (`previous_best_value`), and the exploration offset of the record.
/// Errors: the acquisition or model error, or `Evaluation` when the scores are not one finite
/// nonnegative value per grid point (the score contract of the solver).
fn acquisition_scores(
    acquisition: &mut AcquisitionFunction<'_>,
    grid: ArrayView2<'_, f64>,
    model: &Rc<dyn SurrogateModel>,
    previous_best_value: f64,
    exploration: f64,
) -> Result<Vec<f64>> {
    let scores = match acquisition {
        AcquisitionFunction::ExpectedImprovement => {
            expected_improvement(grid, model.as_ref(), previous_best_value, exploration)?
        }
        AcquisitionFunction::ProbabilityOfImprovement => {
            probability_of_improvement(grid, model.as_ref(), previous_best_value, exploration)?
        }
        AcquisitionFunction::Custom(callback) => {
            (**callback)(grid, model, previous_best_value, exploration)?
        }
    };
    if scores.len() != grid.nrows() || scores.iter().any(|v| !(v.is_finite() && *v >= 0.0)) {
        return Err(DesignOptError::Evaluation(
            "acquisition_function must return one finite nonnegative value per grid point".into(),
        ));
    }
    Ok(scores.to_vec())
}

/// Return the acquisition panel without values: the name, the abbreviation, and the zero test
/// that the acquisition decides.
///
/// Expected improvement is in objective units, so its rounding noise is small compared with the
/// objective range (`objective_scale`, finite and positive). Probability of improvement lies in
/// `[0, 1]`, so its scale is 1. A custom acquisition has an unknown scale and no zero test.
fn acquisition_panel(
    acquisition: &AcquisitionFunction<'_>,
    objective_scale: f64,
) -> BayesianAcquisitionPanel {
    let (name, abbreviation, zero_test) = match acquisition {
        AcquisitionFunction::ExpectedImprovement => (
            "expected improvement",
            Some("EI"),
            Some((objective_scale, "objective range")),
        ),
        AcquisitionFunction::ProbabilityOfImprovement => (
            "probability of improvement",
            Some("PI"),
            Some((1.0, "scale")),
        ),
        AcquisitionFunction::Custom(_) => ("acquisition", None, None),
    };
    BayesianAcquisitionPanel {
        name: name.into(),
        abbreviation: abbreviation.map(Into::into),
        values: None,
        zero_test: zero_test.map(|(scale, label)| AcquisitionZeroTest {
            scale,
            scale_label: label.into(),
        }),
        acquisition_kind: BayesianScoreKind::Acquisition,
    }
}

/// Return the largest minus the smallest finite value, or 0 without a finite value.
fn finite_range(values: &[f64]) -> f64 {
    let (low, high) = values
        .iter()
        .filter(|v| v.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &v| {
            (low.min(v), high.max(v))
        });
    if low.is_finite() { high - low } else { 0.0 }
}

/// Draw one frame and keep its name and record.
fn drawn(
    name: String,
    frame: BayesianFrame,
    options: &BayesianProgressOptions,
    plot: &PlotOptions,
) -> Result<BayesianProgressFigure> {
    let svg = bayesian_frame_svg(&frame, &options.figure, plot)?;
    Ok(BayesianProgressFigure {
        name,
        frame,
        plot: svg,
    })
}
