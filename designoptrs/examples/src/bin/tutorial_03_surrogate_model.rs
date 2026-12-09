//! Tutorial 03: learn a surrogate of a hollow sphere in two active-learning stages, and validate its labels.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_03_surrogate_model --release`.
//!
//! The problem: three design variables lie in `[-6, 6]`. The system function is the distance `d = |x|` of a
//! design from the origin, the system function idea of tutorial 01. A design is good when `2 <= d <= 5` (both
//! limits included), so the good designs fill a hollow sphere. A surrogate, an approximate model learned from
//! evaluated designs, predicts the distance. The lesson asks how well the surrogate labels designs.
//!
//! The two stages: (1) top-down active learning from 10 random initial designs with the point-prediction
//! regional pool; (2) a boundary-band refit, `designopt_surrogate::select_boundary_band`: a new model of the
//! same class fits only the first-stage designs near a limit, and active learning resumes from it.
//! Independent random validation designs then check the first-stage model and the final model on the same
//! designs. The lesson prints one line per stage, the refit selection, and the validation error rates.
//!
//! A plain run saves its console lines, `training_data.svg` (the final training designs and the two limit
//! spheres), `incorrect_predictions.svg` (the wrong labels of both models in 3-D and in the slice
//! `|x3| <= 0.5`), and `Results.json` (the settings, the stage counts, the refit selection, and the validation
//! rates) in a new run folder below `RESULTS`, then opens the figure index `index.html`.
//! `--no-show` keeps the viewer closed, `--no-save` writes no file, and `--output DIRECTORY` replaces `RESULTS`.
//!
//! Options (`--help` lists them): `--seed N` (default 4), `--surrogate-model quadratic|feedforward-network`
//! (default `quadratic`, the total-degree-2 polynomial; the network searches its settings at every fit with 50
//! trials of 5-fold cross-validation, so it is much slower), `--iterations N` (20), `--candidate-count N`
//! (100000 per acquisition request), `--boundary-band X|none` (0.1; `none` runs one stage), and
//! `--validation-sample-count N` (100000). `--fast-first-run` starts from 10 iterations and 10000 validation
//! designs wherever it appears; every explicit option then replaces one value. `--diagnostics` prints the
//! absolute deficit and the selection flag of every first-stage design, and the work and stop reason of each
//! stage. Start the network with `--iterations 1 --boundary-band none`.
//!
//! Theory: least squares gives every design the same weight. The quadratic `q* = 10/7 + |x|^2/7` equals the
//! distance on both spheres, so it labels every design correctly, but it has large residuals far from them
//! (`q*(8)` is about 10.57). A fit to all designs therefore prefers a quadratic whose outer predicted boundary
//! lies too far out. The refit keeps the designs whose absolute deficit `min(|d - 2|, |d - 5|) / 3` is at most
//! the band (at least 20 designs, twice the 10 quadratic coefficients): a weighted least-squares fit with weight
//! one inside the band and zero outside, a local fit. The second stage then samples near the corrected
//! boundaries. A rate of an empty class is unavailable (`nan`), not zero. Limits: training does not certify
//! accuracy, and a larger validation set makes the error estimate precise, not the model better. The network
//! search is random, so its numbers change with the seed.
//!
//! Measured with the default run (seed 4) on one development computer: stage 1 evaluated 36 designs, fewer than
//! 20 of them lie in the band 0.1, so the refit uses the 20 designs nearest to a limit (largest absolute deficit
//! 0.163). Stage 2 added 26 designs, so the final model fits 46 designs. The validation error rate fell from 0.0737
//! (first stage; false-positive rate 0.1003) to 0.0130 (final model; false-positive rate 0.0157).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;
use std::ffi::OsString;
use std::time::Instant;

use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignOptError, Result, classification_metrics,
    confusion_matrix, format_general, measure_to_deficit, sample_box,
};
use designopt_examples::run_results::{number, numbers, optional_number, unavailable};
use designopt_examples::{Capabilities, RunOptions, RunOutput, height_below_title, say};
use designopt_plotting::style::{
    BAD_COLOR, FigureColumn, FigureShape, GOOD_COLOR, NEUTRAL_COLOR, item_color,
};
use designopt_plotting::{
    AxesOptions, Camera3d, CoordinateOrder, FieldLimits, FigureOptions, Point3d, PointRole,
    Scene3d, SceneLegendEntry, SceneMarker, SceneSymbol, Series2d, SeriesStyle, SvgPlot,
    diagnostic_svg, ellipsoid_scene, scene3d_svg, svg_grid, svg_grid_with_title,
};
use designopt_surrogate::{
    BoundaryBandOptions, BoundaryBandSelection, IndividualLimitCadence, LearningSnapshotMode,
    LearningSnapshotPolicy, LearningWorkflowCallbacks, LearningWorkflowInitialization,
    LearningWorkflowOptions, LearningWorkflowResult, NeuralNetworkOptions, PolynomialOptions,
    PolynomialSurrogate, RegressionFactoryFamily, RegressionFactoryOptions,
    RegressionFactorySurrogate, ResponseLimits, ScheduledTopDownStrategy, SurrogateModel,
    TopDownSelector, select_boundary_band, train_learning_workflow,
};
use ndarray::{Array1, Array2, ArrayView2, Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

/// Half-width of the design space `[-6, 6]^3`.
const DESIGN_BOUND: f64 = 6.0;
/// Smallest good distance from the origin: the inner sphere.
const LOWER_LIMIT: f64 = 2.0;
/// Largest good distance from the origin: the outer sphere.
const UPPER_LIMIT: f64 = 5.0;
/// Smallest number of designs of the boundary refit, twice the 10 quadratic coefficients.
const MINIMUM_REFIT_DESIGNS: usize = 20;
/// Half-width of the slice `|x3| <= 0.5` of the error views.
const SLICE_HALF_WIDTH: f64 = 0.5;
/// Width of one panel of the error figure, in pixels.
const PANEL_WIDTH: u32 = 640;

/// The model class of both stages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SurrogateModelName {
    /// `quadratic`: the total-degree-2 polynomial with 10 coefficients, one least-squares solve per fit.
    Quadratic,
    /// `feedforward-network`: a feedforward network whose settings are searched at every fit.
    FeedforwardNetwork,
}

impl SurrogateModelName {
    /// Return the command-line spelling of the model class: `quadratic` or `feedforward-network`.
    fn name(self) -> &'static str {
        match self {
            Self::Quadratic => "quadratic",
            Self::FeedforwardNetwork => "feedforward-network",
        }
    }
}

/// The lesson settings after the command-line options.
#[derive(Clone, Debug)]
struct Settings {
    /// Seed of the one lesson generator. Default 4.
    seed: u64,
    /// Model class of both stages. Default quadratic.
    surrogate_model: SurrogateModelName,
    /// Positive iteration limit of each active-learning stage. Default 20.
    iterations: usize,
    /// Positive candidate pool of each acquisition request. Default 100000.
    candidate_count: usize,
    /// Positive finite band of the refit in absolute-deficit units, or `None` for one stage. Default 0.1.
    boundary_band: Option<f64>,
    /// Positive number of uniform validation designs in `[-6, 6]^3`. Default 100000.
    validation_sample_count: usize,
}

impl Default for Settings {
    /// Return the full lesson: seed 4, the quadratic, 20 iterations, 100000 candidates, band 0.1, and
    /// 100000 validation designs.
    fn default() -> Self {
        Self {
            seed: 4,
            surrogate_model: SurrogateModelName::Quadratic,
            iterations: 20,
            candidate_count: 100_000,
            boundary_band: Some(0.1),
            validation_sample_count: 100_000,
        }
    }
}

/// Parse one value of a flag. Return an input error that names the flag when the value does not parse.
fn parse<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T> {
    value.parse().map_err(|_| {
        DesignOptError::InvalidInput(format!("{flag} cannot read the value {value:?}"))
    })
}

/// Parse a positive count of a flag. Return an input error that names the flag for zero.
fn positive(flag: &str, value: &str) -> Result<usize> {
    let count: usize = parse(flag, value)?;
    if count == 0 {
        return Err(DesignOptError::InvalidInput(format!(
            "{flag} must be at least 1"
        )));
    }
    Ok(count)
}

/// Read the options from the command line. `--fast-first-run` sets 10 iterations and 10000 validation designs
/// wherever it appears; every other option then replaces one value. The common options go to [`RunOptions`].
/// `--help` prints the options and returns `None`. Return an input error for an unknown option, a missing
/// value, or a value outside its domain. Reading creates no file.
fn arguments() -> Result<Option<(Settings, RunOptions)>> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let inputs: Vec<OsString> = std::env::args_os().skip(1).collect();
    let mut settings = Settings::default();
    if inputs.iter().any(|input| input == "--fast-first-run") {
        settings.iterations = 10;
        settings.validation_sample_count = 10_000;
    }
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: true,
        },
    );
    let mut inputs = inputs.into_iter();
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = flag.to_string_lossy().into_owned();
        match flag.as_str() {
            "--help" | "-h" => {
                // The help text prints before a run starts, so no run folder records it.
                println!(
                    "Tutorial 03: two-stage active learning of a hollow sphere\n\n\
                     --seed N                      Seed of the lesson generator (default 4)\n\
                     --surrogate-model NAME        quadratic or feedforward-network (default quadratic)\n\
                     --iterations N                Iterations of each active-learning stage (default 20)\n\
                     --candidate-count N           Candidates of each acquisition request (default 100000)\n\
                     --boundary-band X|none        Band of the boundary refit; none runs one stage (default 0.1)\n\
                     --validation-sample-count N   Uniform validation designs (default 100000)\n\
                     --fast-first-run              Start from 10 iterations and 10000 validation designs\n\
                     --diagnostics                 Print the refit selection and the work of each stage\n\
                     --no-show                     Save the run folder, but do not open the figure index\n\
                     --no-save                     Write no file\n\
                     --output DIRECTORY            Create the run folder below DIRECTORY instead of RESULTS"
                );
                return Ok(None);
            }
            "--fast-first-run" => continue,
            _ => {}
        }
        let value = inputs
            .next()
            .map(|value| value.to_string_lossy().into_owned())
            .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?;
        match flag.as_str() {
            "--seed" => settings.seed = parse(&flag, &value)?,
            "--surrogate-model" => {
                settings.surrogate_model = match designopt_core::choice!(
                    value.as_str(),
                    ["quadratic", "feedforward-network"]
                ) {
                    Some("quadratic") => SurrogateModelName::Quadratic,
                    Some("feedforward-network") => SurrogateModelName::FeedforwardNetwork,
                    _ => {
                        return Err(DesignOptError::InvalidInput(
                            "--surrogate-model must be quadratic or feedforward-network".into(),
                        ));
                    }
                };
            }
            "--iterations" => settings.iterations = positive(&flag, &value)?,
            "--candidate-count" => settings.candidate_count = positive(&flag, &value)?,
            "--validation-sample-count" => {
                settings.validation_sample_count = positive(&flag, &value)?;
            }
            "--boundary-band" => {
                settings.boundary_band = if value == "none" {
                    None
                } else {
                    let band: f64 = parse(&flag, &value)?;
                    if !band.is_finite() || band <= 0.0 {
                        return Err(DesignOptError::InvalidInput(
                            "--boundary-band must be positive and finite".into(),
                        ));
                    }
                    Some(band)
                };
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; use --help to list the options"
                )));
            }
        }
    }
    Ok(Some((settings, run)))
}

/// Return the distance of each design from the origin, the system function of the lesson.
///
/// Input: finite designs, one per row with three columns. Output: one column of Euclidean norms `|x|`,
/// nonnegative: the single performance measure. Each norm is the square root of the left-to-right sum of
/// squares.
fn distance_from_center(designs: ArrayView2<'_, f64>) -> Array2<f64> {
    Array2::from_shape_fn((designs.nrows(), 1), |(row, _)| {
        designs
            .row(row)
            .iter()
            .fold(0.0, |sum, value| sum + value * value)
            .sqrt()
    })
}

/// Return the deficit conversion of the hollow sphere `2 <= d <= 5`, with the automatic normalization factor
/// `5 - 2 = 3`. Both limits are set: an omitted upper limit would mean zero.
fn hollow_sphere_conversion() -> DeficitConversionPolicy {
    DeficitConversionPolicy {
        lower_limit: Some(array![LOWER_LIMIT]),
        upper_limit: Some(array![UPPER_LIMIT]),
        ..Default::default()
    }
}

/// The true and the predicted labels of one model on the validation designs, and their error rates.
/// A label is true for a good design (`2 <= distance <= 5`).
struct LabelValidation {
    /// Predicted good, truly bad; one entry per validation design.
    false_positive: Array1<bool>,
    /// Predicted bad, truly good; one entry per validation design.
    false_negative: Array1<bool>,
    /// Number of validation designs.
    sample_count: usize,
    /// Fraction of wrong labels, `count(false_positive | false_negative) / sample_count`, in `[0, 1]`.
    error_rate: f64,
    /// False positives divided by the truly bad designs, in `[0, 1]`; NaN without a truly bad design.
    false_positive_rate: f64,
    /// False negatives divided by the truly good designs, in `[0, 1]`; NaN without a truly good design.
    false_negative_rate: f64,
}

/// Predict the label of each validation design and compare it with its true label.
///
/// Inputs: a fitted distance surrogate with one output; at least one validation design per row; the true
/// distance of each design. Output: the masks, the exact error rate, and the two conditional rates.
/// Both measures pass through the same deficit conversion with the limits 2 and 5, and a deficit at or below
/// zero is a good label. The masks come from `confusion_matrix` with the good label as the positive class, and
/// the rates from `classification_metrics` (NaN for an empty class). Errors: the prediction errors of the model,
/// and an input error of `measure_to_deficit` for a NaN prediction.
fn validate_labels<M: SurrogateModel>(
    model: &M,
    designs: ArrayView2<'_, f64>,
    true_measure: ArrayView2<'_, f64>,
) -> Result<LabelValidation> {
    let predicted_measure = model.predict(designs)?.mean;
    let conversion = hollow_sphere_conversion();
    let (true_deficit, _) = measure_to_deficit(true_measure, &conversion)?;
    let (predicted_deficit, _) = measure_to_deficit(predicted_measure.view(), &conversion)?;
    let true_label = true_deficit.column(0).mapv(|deficit| deficit <= 0.0);
    let predicted_label = predicted_deficit.column(0).mapv(|deficit| deficit <= 0.0);
    let masks = confusion_matrix(
        true_label.view().into_dyn(),
        predicted_label.view().into_dyn(),
    )?;
    let rates = classification_metrics(
        true_label.view().into_dyn(),
        predicted_label.view().into_dyn(),
    )?;
    let false_positive: Array1<bool> = masks.false_positive.iter().copied().collect();
    let false_negative: Array1<bool> = masks.false_negative.iter().copied().collect();
    let errors = false_positive
        .iter()
        .zip(&false_negative)
        .filter(|(positive, negative)| **positive || **negative)
        .count();
    let sample_count = designs.nrows();
    Ok(LabelValidation {
        false_positive,
        false_negative,
        sample_count,
        error_rate: errors as f64 / sample_count as f64,
        false_positive_rate: rates.false_positive_rate,
        false_negative_rate: rates.false_negative_rate,
    })
}

/// Return one label validation as an object of the `results` part of `Results.json`.
///
/// Input: the validation of one model. Output: the keys `sample_count`, `error_rate` (a float), `false_positive_rate`
/// and `false_negative_rate` (floats, or the unavailable tag for the NaN rate of an empty class), and
/// `false_positive_count` and `false_negative_count` (the `true` entries of the two masks, integers).
fn validation_record(record: &LabelValidation) -> Value {
    let rate = |value: f64| optional_number(Some(value).filter(|rate| !rate.is_nan()));
    let count = |mask: &Array1<bool>| mask.iter().filter(|wrong| **wrong).count();
    json!({
        "sample_count": record.sample_count,
        "error_rate": number(record.error_rate),
        "false_positive_rate": rate(record.false_positive_rate),
        "false_negative_rate": rate(record.false_negative_rate),
        "false_positive_count": count(&record.false_positive),
        "false_negative_count": count(&record.false_negative),
    })
}

/// Return `value` with four decimals (the `%.4f` text of C), or `nan` for an unavailable rate.
fn fixed4(value: f64) -> String {
    if value.is_nan() {
        "nan".into()
    } else {
        format!("{value:.4}")
    }
}

/// Run the lesson with the model class of `factory`: two stages, the refit, the validation, and the figures.
///
/// Inputs: the run output, the checked settings, and a factory that returns a new unfitted model of the class.
/// `main` selects the factory, so each model class runs this one generic function (monomorphization), and the
/// defining calls stay visible here. Output: nothing; the function prints and saves. Errors: the errors of the
/// library calls, and a numerical error when a lesson identity fails (a defect).
fn two_stage_lesson<M, F>(out: &RunOutput, settings: &Settings, mut factory: F) -> Result<()>
where
    M: SurrogateModel + Clone,
    F: FnMut() -> Result<M>,
{
    let started = Instant::now();
    let bounds = DesignBox::new(
        Array1::from_elem(3, -DESIGN_BOUND),
        Array1::from_elem(3, DESIGN_BOUND),
    )?;
    let mut rng = ChaCha8Rng::seed_from_u64(settings.seed);
    // The evaluator counts every row that it receives, so the lesson can check the reported stage counts.
    let evaluated = Cell::new(0usize);
    let mut evaluate = |designs: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
        evaluated.set(evaluated.get() + designs.nrows());
        Ok(distance_from_center(designs))
    };
    // Step 1: the top-down route with the point-prediction regional pool: random candidates near the
    // predicted boundaries, ranked by distance to the training designs (maximin). Every round requests the
    // combined limits, every third round the upper and the lower limit separately, and no round explores.
    let mut selector = TopDownSelector::regional_pool(Some(settings.candidate_count));
    let mut strategy = ScheduledTopDownStrategy::new(ResponseLimits::new(
        array![LOWER_LIMIT],
        array![UPPER_LIMIT],
    )?);
    strategy.individual_limit_cadence = IndividualLimitCadence::Every(3);
    strategy.exploration_cadence = None;
    strategy.limit_selector = Some(&mut selector);
    let mut options = LearningWorkflowOptions::top_down();
    options.run.iterations = settings.iterations;
    options.run.initial_evaluations = 10;
    options.run.retain_history = out.diagnostics();
    // Without diagnostics, no pre-update model copy is kept. With diagnostics, every pre-update model is kept.
    if !out.diagnostics() {
        options.snapshot = LearningSnapshotPolicy {
            mode: LearningSnapshotMode::MetricsOnly,
            cadence: 1,
            retain_final: false,
        };
    }
    let mut copy_model = |model: &M| Ok(model.clone());

    say!(
        out,
        "First stage: active learning from random initial designs."
    );
    let first = {
        let mut callbacks = LearningWorkflowCallbacks::<M>::default();
        if out.diagnostics() {
            callbacks.model_snapshotter = Some(&mut copy_model);
        }
        train_learning_workflow(
            &mut factory,
            &mut evaluate,
            &bounds,
            LearningWorkflowInitialization::Sample { region: None },
            &mut strategy,
            &options,
            &mut callbacks,
            &mut rng,
        )?
    };
    let first_model = first
        .model
        .clone()
        .ok_or_else(|| DesignOptError::Numerical("the first stage returned no model".into()))?;
    let first_rows = first.design_samples.nrows();

    // Step 2: the boundary refit. A new model of the same class fits only the first-stage designs near a
    // limit (a local fit); active learning resumes from it.
    let mut stages: Vec<LearningWorkflowResult<M, (), ()>> = Vec::new();
    let mut selection: Option<BoundaryBandSelection> = None;
    let mut model = first_model.clone();
    if let Some(band) = settings.boundary_band {
        let (deficits, _) = measure_to_deficit(first.measures.view(), &hollow_sphere_conversion())?;
        let chosen = select_boundary_band(
            deficits.view(),
            &BoundaryBandOptions {
                band,
                minimum_count: MINIMUM_REFIT_DESIGNS,
            },
        )?;
        let largest = chosen.largest_deficit.map_or_else(
            || "unavailable".to_string(),
            |value| format_general(value, 3),
        );
        say!(
            out,
            "Boundary refit: {} of {first_rows} first-stage designs, largest absolute deficit {largest} (band {}).",
            chosen.design_count,
            format_general(band, 6)
        );
        if chosen.is_widened {
            say!(
                out,
                "Fewer than {MINIMUM_REFIT_DESIGNS} designs lie in the band, so the refit uses the {} designs nearest to a limit.",
                chosen.design_count
            );
        }
        let rows: Vec<usize> = (0..first_rows)
            .filter(|&row| chosen.is_selected[row])
            .collect();
        let mut refit = factory()?;
        refit.fit(
            first.design_samples.select(Axis(0), &rows).view(),
            first.measures.select(Axis(0), &rows).view(),
        )?;
        say!(
            out,
            "Second stage: active learning from the refitted model."
        );
        // A resumed model costs no initial evaluation. Each append update fits the retained (selected) designs
        // and the new designs together.
        let second = {
            let mut callbacks = LearningWorkflowCallbacks::<M>::default();
            if out.diagnostics() {
                callbacks.model_snapshotter = Some(&mut copy_model);
            }
            train_learning_workflow(
                &mut factory,
                &mut evaluate,
                &bounds,
                LearningWorkflowInitialization::Model(refit),
                &mut strategy,
                &options,
                &mut callbacks,
                &mut rng,
            )?
        };
        model = second.model.clone().ok_or_else(|| {
            DesignOptError::Numerical("the second stage returned no model".into())
        })?;
        selection = Some(chosen);
        stages.push(first);
        stages.push(second);
    } else {
        stages.push(first);
    }

    // Step 3: the cost is every design evaluated with the system function.
    let evaluation_count: usize = stages.iter().map(|stage| stage.evaluated_rows).sum();
    let final_rows = stages[stages.len() - 1].design_samples.nrows();
    // Lesson identities. A failure is a defect, not a property of the problem.
    if evaluated.get() != evaluation_count {
        return Err(DesignOptError::Numerical(format!(
            "the evaluator received {} rows, but the stages report {evaluation_count}",
            evaluated.get()
        )));
    }
    if let (Some(chosen), Some(band)) = (&selection, settings.boundary_band) {
        // The absolute deficit min(|d - 2|, |d - 5|) / 3, computed here without the library selection.
        let in_band = stages[0]
            .measures
            .column(0)
            .iter()
            .filter(|&&d| (d - LOWER_LIMIT).abs().min((d - UPPER_LIMIT).abs()) / 3.0 <= band)
            .count();
        let expected = in_band.max(MINIMUM_REFIT_DESIGNS.min(first_rows));
        if chosen.design_count != expected {
            return Err(DesignOptError::Numerical(format!(
                "the refit selected {} designs, but the band rule gives {expected}",
                chosen.design_count
            )));
        }
    }
    if out.diagnostics() {
        if let Some(chosen) = &selection {
            for (row, (absolute, selected)) in chosen
                .absolute_deficit
                .iter()
                .zip(&chosen.is_selected)
                .enumerate()
            {
                say!(
                    out,
                    "First-stage design {}: distance {}, absolute deficit {}, selected {}",
                    row + 1,
                    format_general(stages[0].measures[[row, 0]], 6),
                    format_general(*absolute, 6),
                    if *selected { "yes" } else { "no" }
                );
            }
        }
        for (index, stage) in stages.iter().enumerate() {
            say!(
                out,
                "Stage {}: {} evaluated rows, {} model fits, {} training rows, stop reason {}",
                index + 1,
                stage.evaluated_rows,
                stage.model_fits,
                stage.design_samples.nrows(),
                stage.stop_reason.as_str()
            );
        }
    }

    // Step 4: independent validation designs, drawn from the lesson generator after training, check both models
    // on the same designs. They are drawn after both stages, so they cannot change the training.
    let validation_designs = sample_box(&bounds, settings.validation_sample_count, &mut rng)?;
    let true_measure = distance_from_center(validation_designs.view());
    let validation = validate_labels(&model, validation_designs.view(), true_measure.view())?;
    let first_validation = if selection.is_some() {
        Some(validate_labels(
            &first_model,
            validation_designs.view(),
            true_measure.view(),
        )?)
    } else {
        None
    };
    say!(
        out,
        "Validation with {} independent designs:",
        settings.validation_sample_count
    );
    let mut rows = Vec::new();
    if let Some(record) = &first_validation {
        rows.push(("First stage, fit to all", first_rows, record));
    }
    rows.push(("Final model, fit to", final_rows, &validation));
    for (label, count, record) in &rows {
        say!(
            out,
            "  {label} {count} designs: error rate {}, false-positive rate {}, false-negative rate {}",
            fixed4(record.error_rate),
            fixed4(record.false_positive_rate),
            fixed4(record.false_negative_rate)
        );
    }

    // Step 5: the figures, only for a saved run.
    if out.folder().is_some() {
        let left_out = selection.as_ref().map(|chosen| {
            let rows: Vec<usize> = (0..first_rows)
                .filter(|&row| !chosen.is_selected[row])
                .collect();
            stages[0].design_samples.select(Axis(0), &rows)
        });
        let last = &stages[stages.len() - 1];
        out.write_svg(
            "training_data.svg",
            &training_figure(
                last.design_samples.view(),
                last.measures.view(),
                left_out.as_ref().map(|designs| designs.view()),
                evaluation_count,
            )?,
        )?;
        let mut panels = Vec::new();
        if let Some(record) = &first_validation {
            panels.push((
                record,
                format!("First stage, fit to all {first_rows} designs"),
            ));
        }
        panels.push((
            &validation,
            format!("Final model, fit to {final_rows} of {evaluation_count} designs"),
        ));
        out.write_svg(
            "incorrect_predictions.svg",
            &error_figure(&panels, validation_designs.view())?,
        )?;
    }
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    // Step 6: the results file of a saved run. A NaN rate of an empty class is written as unavailable. Without a
    // refit, the first-stage model is the final model, so both validation objects hold the same record. The
    // validation designs and predictions stay in memory.
    if out.folder().is_some() {
        let boundary_refit = selection.as_ref().map_or_else(unavailable, |chosen| {
            json!({
                "band": number(chosen.band),
                "minimum_count": chosen.minimum_count,
                "design_count": chosen.design_count,
                "largest_deficit": optional_number(chosen.largest_deficit),
                "is_widened": chosen.is_widened,
                "is_selected": chosen.is_selected.to_vec(),
                "absolute_deficit": numbers(chosen.absolute_deficit.iter().copied()),
            })
        });
        let stage_records: Vec<Value> = stages
            .iter()
            .map(|stage| {
                json!({
                    "evaluated_rows": stage.evaluated_rows,
                    "training_rows": stage.design_samples.nrows(),
                })
            })
            .collect();
        out.write_results(
            json!({
                "seed": settings.seed,
                "surrogate_model": settings.surrogate_model.name(),
                "iterations": settings.iterations,
                "candidate_count": settings.candidate_count,
                "boundary_band": optional_number(settings.boundary_band),
                "validation_sample_count": settings.validation_sample_count,
            }),
            json!({
                "evaluation_count": evaluation_count,
                "stages": stage_records,
                "boundary_refit": boundary_refit,
                "first_stage_validation":
                    validation_record(first_validation.as_ref().unwrap_or(&validation)),
                "validation": validation_record(&validation),
            }),
        )?;
    }
    Ok(())
}

/// Return the scene of the two limit spheres `r = 2` and `r = 5` as translucent neutral surfaces.
///
/// Output: a scene with the triangles of both spheres (24 latitude and 48 longitude subdivisions, opacity 0.1,
/// `NEUTRAL_COLOR`), the legend entries `boundary r = 2` and `boundary r = 5`, and the axis limits `[-6, 6]` on
/// all three axes. The spheres are requirement limits, references without a good or bad meaning, so they are
/// neutral. Errors: the input errors of `ellipsoid_scene`.
fn limit_spheres() -> Result<Scene3d> {
    let mut scene = Scene3d {
        axis_limits: Some([[-DESIGN_BOUND, DESIGN_BOUND]; 3]),
        ..Default::default()
    };
    for radius in [LOWER_LIMIT, UPPER_LIMIT] {
        let sphere = ellipsoid_scene(
            [0.0; 3],
            [[radius, 0.0, 0.0], [0.0, radius, 0.0], [0.0, 0.0, radius]],
            24,
            48,
            &FieldLimits::default(),
        )?;
        scene
            .triangles
            .extend(sphere.triangles.into_iter().map(|mut triangle| {
                triangle.color = NEUTRAL_COLOR;
                triangle.opacity = 0.1;
                triangle
            }));
        scene.legend.push(SceneLegendEntry {
            label: format!("boundary r = {}", format_general(radius, 6)),
            color: NEUTRAL_COLOR,
            symbol: SceneSymbol::Surface,
            count: false,
        });
    }
    Ok(scene)
}

/// Return the camera of the lesson scenes: the default view with the axis names `x1`, `x2`, and `x3`.
fn camera() -> Camera3d {
    Camera3d {
        axis_labels: ["x1".into(), "x2".into(), "x3".into()],
        ..Default::default()
    }
}

/// Draw the training designs of the final model and the first-stage designs that the refit left out.
///
/// Inputs: the training designs and measured distances of the final model (one row each); the left-out
/// first-stage designs, or `None` without a refit; the evaluated design count of all stages, for the title.
/// Output: one 3-D scene with the limit spheres, the good designs (measured `2 <= d <= 5`) in `GOOD_COLOR`, the
/// bad designs in `BAD_COLOR` (drawn as crosses, so they differ also without color), and the left-out designs as
/// small neutral markers (only when any exist), in a 480 x 480 square figure; a title too wide for the figure moves
/// its first part into a grid title band inside the square, above the view. Errors: the input errors of the scene
/// renderer and of the grid.
fn training_figure(
    designs: ArrayView2<'_, f64>,
    measures: ArrayView2<'_, f64>,
    left_out: Option<ArrayView2<'_, f64>>,
    evaluation_count: usize,
) -> Result<SvgPlot> {
    let mut scene = limit_spheres()?;
    let point = |row: ndarray::ArrayView1<'_, f64>, color: [u8; 3], radius: f64| Point3d {
        position: [row[0], row[1], row[2]],
        color,
        radius,
        opacity: 1.0,
        marker: if color == BAD_COLOR {
            SceneMarker::Cross
        } else {
            SceneMarker::Disc
        },
        role: PointRole::Design,
    };
    for (row, distance) in designs.rows().into_iter().zip(measures.column(0)) {
        let good = (LOWER_LIMIT..=UPPER_LIMIT).contains(distance);
        let color = if good { GOOD_COLOR } else { BAD_COLOR };
        scene.points.push(point(row, color, 3.5));
    }
    let mut entries = vec![
        ("good, in the final fit", GOOD_COLOR),
        ("bad, in the final fit", BAD_COLOR),
    ];
    if let Some(left_out) = left_out.filter(|designs| designs.nrows() > 0) {
        for row in left_out.rows() {
            scene.points.push(point(row, NEUTRAL_COLOR, 2.0));
        }
        entries.push(("not in the final fit", NEUTRAL_COLOR));
    }
    // The point entries come first in the legend.
    let spheres = std::mem::take(&mut scene.legend);
    scene.legend = entries
        .into_iter()
        .map(|(label, color)| SceneLegendEntry {
            label: label.into(),
            color,
            symbol: SceneSymbol::Point,
            count: true,
        })
        .chain(spheres)
        .collect();
    // A square 3D view; a title wider than the figure is split into a grid title and the panel title, and the view
    // takes the square height less the grid title band.
    let square = FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full);
    let first_line =
        format!("Surrogate modeling: active learning, {evaluation_count} evaluated designs");
    let joined = format!("{first_line}; training data");
    if fits_one_line(&joined, square.width) {
        return scene3d_svg(
            &scene,
            &camera(),
            &FigureOptions {
                title: joined,
                ..square
            },
            &AxesOptions::default(),
        );
    }
    let title_size = square.title_font_size;
    let height = height_below_title([square.width, square.height], title_size)?;
    let view = scene3d_svg(
        &scene,
        &camera(),
        &FigureOptions {
            title: "training data".into(),
            height,
            ..square
        },
        &AxesOptions::default(),
    )?;
    svg_grid_with_title(&[view], 1, &first_line, title_size)
}

/// Return true when `title` fits on one title line of a panel of `width` pixels.
///
/// The estimate gives each character 0.55 of the 18-pixel title size, about the mean width of a serif font,
/// and keeps a 24-pixel margin. A title that does not fit is split into a grid title and a panel title.
fn fits_one_line(title: &str, width: u32) -> bool {
    title.chars().count() as f64 * 0.55 * 18.0 <= f64::from(width) - 24.0
}

/// Draw the wrong labels of each validated model in a 3-D view (top row) and in the slice `|x3| <= 0.5`
/// (bottom row), one column per model.
///
/// Inputs: one validation record and its first title line per column, from left to right; the validation designs
/// of all records. Output: a grid of two rows and one column per record. The 3-D view shows every false positive
/// (`item_color(1)`) and false negative (`item_color(3)`) with the limit spheres; its title is the first title line
/// and `prediction error rate: <100 * rate>%`, joined with `"; "` when they fit one line, else stacked as a grid
/// title above the panel title (a figure has one title line). The 3-D view hides depth, so the slice shows the
/// validation designs with `|x3| <= 0.5` and the circles `r = 2` and `r = 5`: there the distance of an error
/// from its circle is visible. The two circles are two neutral line series, the second without a label, so the
/// legend names them once and the count note counts no break record. The slice has one screen scale and the
/// limits `[-6, 6]`. Errors: the input errors of the renderers.
fn error_figure(
    panels: &[(&LabelValidation, String)],
    designs: ArrayView2<'_, f64>,
) -> Result<SvgPlot> {
    let in_slice: Vec<bool> = designs
        .column(2)
        .iter()
        .map(|value| value.abs() <= SLICE_HALF_WIDTH)
        .collect();
    let slice_count = in_slice.iter().filter(|&&inside| inside).count();
    let circle = |radius: f64| -> Vec<[f64; 2]> {
        (0..=360)
            .map(|step| {
                let angle = (step as f64).to_radians();
                [radius * angle.cos(), radius * angle.sin()]
            })
            .collect()
    };
    let mut views = Vec::new();
    let mut slices = Vec::new();
    for (record, first_line) in panels {
        let mut scene = limit_spheres()?;
        let mut add = |mask: &Array1<bool>, color: [u8; 3], radius: f64| {
            for (row, _) in designs
                .rows()
                .into_iter()
                .zip(mask)
                .filter(|(_, error)| **error)
            {
                scene.points.push(Point3d {
                    position: [row[0], row[1], row[2]],
                    color,
                    radius,
                    opacity: 1.0,
                    marker: SceneMarker::Disc,
                    role: PointRole::Design,
                });
            }
        };
        add(&record.false_positive, item_color(1), 1.5);
        add(&record.false_negative, item_color(3), 2.0);
        let spheres = std::mem::take(&mut scene.legend);
        scene.legend = [
            ("false positive", item_color(1)),
            ("false negative", item_color(3)),
        ]
        .into_iter()
        .map(|(label, color)| SceneLegendEntry {
            label: label.into(),
            color,
            symbol: SceneSymbol::Point,
            count: true,
        })
        .chain(spheres)
        .collect();
        let rate = format!(
            "prediction error rate: {}%",
            format_general(100.0 * record.error_rate, 6)
        );
        let joined = format!("{first_line}; {rate}");
        let size = |title: String| FigureOptions {
            title,
            width: PANEL_WIDTH,
            height: 600,
            ..Default::default()
        };
        views.push(if fits_one_line(&joined, PANEL_WIDTH) {
            scene3d_svg(&scene, &camera(), &size(joined), &AxesOptions::default())?
        } else {
            svg_grid_with_title(
                &[scene3d_svg(
                    &scene,
                    &camera(),
                    &size(rate),
                    &AxesOptions::default(),
                )?],
                1,
                first_line,
                FigureOptions::default().title_font_size,
            )?
        });

        let in_slice_points = |mask: &Array1<bool>| -> Vec<[f64; 2]> {
            designs
                .rows()
                .into_iter()
                .zip(mask)
                .zip(&in_slice)
                .filter(|((_, error), inside)| **error && **inside)
                .map(|((row, _), _)| [row[0], row[1]])
                .collect()
        };
        let positive = in_slice_points(&record.false_positive);
        let negative = in_slice_points(&record.false_negative);
        let line = |label: &str, radius: f64| Series2d {
            label: label.into(),
            points: circle(radius),
            color: NEUTRAL_COLOR,
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: false,
        };
        let scatter = |label: String, points: Vec<[f64; 2]>, color: [u8; 3]| Series2d {
            label,
            points,
            color,
            style: SeriesStyle::Scatter,
            dashed: false,
        };
        let series = [
            line("r = 2 and r = 5", LOWER_LIMIT),
            line("", UPPER_LIMIT),
            scatter(
                format!("false positive ({})", positive.len()),
                positive,
                item_color(1),
            ),
            scatter(
                format!("false negative ({})", negative.len()),
                negative,
                item_color(3),
            ),
        ];
        slices.push(diagnostic_svg(
            &series,
            &[],
            &[],
            &FigureOptions {
                title: format!(
                    "slice |x3| <= {}: {slice_count} of {} validation designs",
                    format_general(SLICE_HALF_WIDTH, 6),
                    record.sample_count
                ),
                width: PANEL_WIDTH,
                height: 640,
                ..FigureOptions::default()
            },
            &AxesOptions {
                x_label: "x1".into(),
                y_label: "x2".into(),
                x_limits: Some((-DESIGN_BOUND, DESIGN_BOUND)),
                y_limits: Some((-DESIGN_BOUND, DESIGN_BOUND)),
                equal_aspect: Some(true),
                ..AxesOptions::default()
            },
        )?);
    }
    let columns = views.len();
    views.extend(slices);
    svg_grid(&views, columns)
}

/// Train a hollow-sphere surrogate in two stages and validate its labels.
///
/// Reference: stage 1 evaluates `10 + iterations + floor(iterations / 3)` designs (36 by default) unless a round
/// finds no novel design, stage 2 evaluates `iterations + floor(iterations / 3)` more, and the final model fits
/// the selected designs and the second-stage designs. The quadratic `q*` labels every design correctly, so a
/// good refit brings the validation error rate down; the rates estimate the error on random designs and certify
/// no design. The run fails with an error when a lesson identity fails: the evaluated rows must equal the stage
/// counts, and the refit must select `max(band count, min(20, n))` designs.
fn main() -> Result<()> {
    let Some((settings, mut run)) = arguments()? else {
        return Ok(());
    };
    // Show INFO records, so the active-learning records appear live in the console.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    match settings.surrogate_model {
        SurrogateModelName::Quadratic => two_stage_lesson(&out, &settings, || {
            Ok(PolynomialSurrogate::new(PolynomialOptions {
                degree: 2,
                ..Default::default()
            }))
        })?,
        // Automatic search: 50 random settings, each scored by 5-fold cross-validation, at every fit.
        SurrogateModelName::FeedforwardNetwork => two_stage_lesson(&out, &settings, || {
            Ok(RegressionFactorySurrogate::new(RegressionFactoryOptions {
                family: RegressionFactoryFamily::Network(NeuralNetworkOptions::default()),
                ..Default::default()
            }))
        })?,
    }
    out.finish()
}
