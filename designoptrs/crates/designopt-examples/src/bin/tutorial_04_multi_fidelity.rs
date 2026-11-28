//! Tutorial 04: compare box searches with the true model, a surrogate, and both together.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_04_multi_fidelity --release`.
//!
//! The problem: three design variables lie in `[-6, 6]`. The system function is the distance `d = |x|` of a
//! design from the origin, the system function idea of tutorial 01. A design is good when `d <= 5`, so the good
//! designs fill a ball. The largest axis-aligned box in the ball is the cube whose corners lie on the sphere:
//! half-width `5 / sqrt(3)` (about 2.887), side `10 / sqrt(3)` (about 5.774), and volume `(10 / sqrt(3))^3`
//! (about 192.45). It is the analytical reference of every returned box.
//!
//! The steps: (1) train a surrogate of the distance: top-down active learning near the limit `d = 5`
//! (default), or one Latin hypercube sample; (2) calibrate an uncertainty score threshold of the surrogate with
//! true-model checks (`find_uncertainty_score_with`); (3) build three evaluators: high fidelity (the true model),
//! low fidelity (the surrogate only), and multi-fidelity (the surrogate, with the rows whose absolute predicted
//! score is at most the threshold replaced by true-model rows); (4) run box solution space optimization (SSO)
//! from `[3, 0, 0]` with each evaluator, with the same options and the same random state; (5) count the
//! true-model evaluations of each method, and compare each box with the analytical cube on new uniform
//! validation designs. The lesson prints one line as each stage starts, the cost table, and the comparison table.
//!
//! A plain run saves its console lines, `boxes.svg` (the three boxes, the sphere, and the cube in 3-D),
//! `projections.svg` (their outlines in the three coordinate planes), and `Results.json` (the settings, the costs,
//! the calibration, the search records, and the comparison) in a new run folder below `RESULTS`, then opens the
//! figure index `index.html`. A saved run retains the iteration history of the three searches for their records
//! in `Results.json`; the retention changes no search result. `--no-show` keeps the viewer closed, `--no-save` writes no file, and
//! `--output DIRECTORY` replaces `RESULTS`. The default run trains with one million candidates per acquisition
//! request, so it is long; `--fast-first-run` starts from 5 iterations, 100000 candidates, and 10000 validation
//! designs wherever it appears, and every explicit option then replaces one value.
//!
//! Options (`--help` lists them): `--seed N` (4), `--surrogate-model polynomial|cascade-forward-network`
//! (`polynomial`), `--surrogate-degree N` (2; only with the polynomial), `--training-method
//! active-learning|latin-hypercube` (`active-learning`), `--training-sample-count N` (40, Latin hypercube only),
//! `--iterations N` (30: active-learning rounds and the iterations of each search phase), `--candidate-count N`
//! (1000000), `--number-samples N` (100 designs per search iteration), `--growth-rate X` (0.2),
//! `--calibration-candidate-count N` (2000), `--calibration-maximum-evaluations N` (500),
//! `--calibration-batch-size N` (64), `--calibration-region L1,L2,L3,U1,U2,U3` (default: the box around the good
//! training designs), and `--validation-sample-count N` (100000). A search schedule
//! `2 * iterations * number-samples` above the largest `usize` count is an input error before the run starts.
//! `--diagnostics` prints the calibration batches and the scheduled search rows beside the counted ones.
//!
//! Theory: the threshold is the largest absolute predicted score of a checked design with a wrong label, so it
//! depends on the largest wrong-label score, not on the number of wrong labels. When calibration observes no
//! error, the threshold is unavailable, and the conservative policy sends every query to high fidelity. For
//! example, with the approximate model `0.9 * |x|^2`, the requirement `|x|^2 <= 1`, and the threshold 0.15, the
//! far design `[2, 0]` keeps its approximate deficit `0.9 * 4 - 1 = 2.6` with the correct label, while the boundary
//! design `[1.02, 0]` is corrected. The three searches start from the same generator state (common random
//! numbers), so their differences come from the evaluators. A true-model evaluation is one design row sent to the
//! distance function by a method; the high-fidelity search costs `2 * 30 * 100 = 6000` rows by default and the
//! default active learning `10 + 30 = 40`. A box larger than the analytical cube must contain bad designs, so a
//! larger box is not a better box; the sampled purity is a check whose evaluations are not a method cost.
//! Limits: an error-free calibration does not prove the untested predictions. The native optimizers and seeds
//! differ from DesignOptPy (NumPy), so the numbers differ from the DesignOptPy lesson.
//!
//! Measured with the default run (seed 4, quadratic, active learning) on one development computer: training
//! evaluated 40 designs; calibration observed 5 wrong labels in 500 checked designs and returned the score threshold
//! 0.02574. The high-fidelity box has the volume ratio 1.14 and the sampled purity 0.9994 (6000 true-model
//! evaluations), the low-fidelity box the ratio 1.03 and the purity 0.9995 (40 evaluations), and the multi-fidelity
//! box the ratio 1.18 and the purity 0.9991 (862 evaluations: 40 + 500 + 322 replaced predictions). Every ratio
//! exceeds 1, so every box holds bad designs. Most of a saved run goes to the active learning with one million
//! candidates per request. The run-time tables of the crate README give the saved run as a multiple of
//! `tutorial_02_box_solution_space` in each build.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;
use std::ffi::OsString;
use std::time::Instant;

use designopt_core::{
    DeficitConversionPolicy, DeficitScoringPolicy, DesignBox, DesignEvaluation, DesignOptError,
    Result, format_general, measure_to_deficit, sample_latin_hypercube,
};
use designopt_examples::lesson_records::{bounds_record, box_search_record};
use designopt_examples::run_results::{
    number, numbers, optional_count, optional_number, unavailable,
};
use designopt_examples::{Capabilities, RunOptions, RunOutput, height_below_title, say};
use designopt_plotting::style::{FigureColumn, FigureShape, NEUTRAL_COLOR, item_color};
use designopt_plotting::{
    BoxSceneStyle, Camera3d, CoordinateOrder, FieldLimits, LinePattern, PlotOptions, Scene3d,
    SceneLegendEntry, SceneSymbol, Series2d, SeriesStyle, SvgPlot, box_scene, diagnostic_svg,
    ellipsoid_scene, scene3d_svg, svg_grid, svg_grid_with_title,
};
use designopt_sso::evaluation::{
    CalibrationEvidence, FastForwardEvaluator, MultiFidelityEvaluator, PredictionGroup,
    PredictionRange, ScoreThreshold, ScoreThresholdDecision,
};
use designopt_sso::{BoxOptimizationResult, BoxSsoOptions, PurityRegion, optimize_box};
use designopt_sso::{SolutionSpacePurityEstimate, estimate_solution_space_purity};
use designopt_surrogate::{
    IndividualLimitCadence, LearningEvaluation, LearningSnapshotMode, LearningSnapshotPolicy,
    LearningWorkflowCallbacks, LearningWorkflowInitialization, LearningWorkflowOptions,
    NeuralNetworkSurrogate, PolynomialOptions, PolynomialSurrogate, ResponseLimits,
    ScheduledTopDownStrategy, SurrogateModel, TopDownSelector, UncertaintyScoreSearchCallbacks,
    UncertaintyScoreSearchOptions, UncertaintyValidationStatus, find_uncertainty_score_with,
    train_learning_workflow,
};
use ndarray::{Array1, Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

/// Half-width of the design space `[-6, 6]^3`.
const DESIGN_BOUND: f64 = 6.0;
/// Largest good distance from the origin: the radius of the ball.
const UPPER_LIMIT: f64 = 5.0;

/// The surrogate class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SurrogateModelName {
    /// `polynomial`: the polynomial of total degree `--surrogate-degree`.
    Polynomial,
    /// `cascade-forward-network`: one hidden layer of 10 neurons, and every layer also receives the inputs.
    CascadeForwardNetwork,
}

impl SurrogateModelName {
    /// Return the command-line spelling of the surrogate class, which equals the DesignOptPy value:
    /// `polynomial` or `cascade-forward-network`.
    fn name(self) -> &'static str {
        match self {
            Self::Polynomial => "polynomial",
            Self::CascadeForwardNetwork => "cascade-forward-network",
        }
    }
}

/// The selection of the training designs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrainingMethod {
    /// `active-learning`: the top-down point-prediction route, 10 initial designs and one design per round.
    ActiveLearning,
    /// `latin-hypercube`: one Latin hypercube sample, evaluated and fitted once.
    LatinHypercube,
}

impl TrainingMethod {
    /// Return the command-line spelling of the training method, which equals the DesignOptPy value:
    /// `active-learning` or `latin-hypercube`.
    fn name(self) -> &'static str {
        match self {
            Self::ActiveLearning => "active-learning",
            Self::LatinHypercube => "latin-hypercube",
        }
    }
}

/// The lesson settings after the command-line options.
#[derive(Clone, Debug)]
struct Settings {
    /// Seed of the one lesson generator. Default 4.
    seed: u64,
    /// Surrogate class. Default polynomial.
    surrogate_model: SurrogateModelName,
    /// Resolved total degree of the polynomial (default 2), or `None` for the network.
    surrogate_degree: Option<usize>,
    /// Selection of the training designs. Default active learning.
    training_method: TrainingMethod,
    /// Positive number of Latin hypercube designs. Default 40.
    training_sample_count: usize,
    /// Positive active-learning rounds and iterations of each search phase. Default 30.
    iterations: usize,
    /// Positive candidate pool of each acquisition request. Default 1000000.
    candidate_count: usize,
    /// Positive number of designs per search iteration. Default 100.
    number_samples: usize,
    /// Nonnegative finite initial growth rate of the searches; adaptive growth then changes it. Default 0.2.
    growth_rate: f64,
    /// Positive number of calibration candidates. Default 2000.
    calibration_candidate_count: usize,
    /// Positive largest number of calibration designs checked with the true model. Default 500.
    calibration_maximum_evaluations: usize,
    /// Positive largest number of calibration designs per true-model call. Default 64.
    calibration_batch_size: usize,
    /// Three-variable box of the calibration candidates; `None` uses the box around the good training designs.
    calibration_region: Option<DesignBox>,
    /// Positive number of uniform validation designs in each box. Default 100000.
    validation_sample_count: usize,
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

/// Read the options from the command line. `--fast-first-run` sets 5 iterations, 100000 candidates, and 10000
/// validation designs wherever it appears; every other option then replaces one value. The common options go
/// to [`RunOptions`]. `--help` prints the options and returns `None`. Return an input error for an unknown
/// option, a missing value, a value outside its domain, a degree with the network, and a search schedule
/// `2 * iterations * number-samples` above the largest `usize` count. Reading creates no file.
fn arguments() -> Result<Option<(Settings, RunOptions)>> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let inputs: Vec<OsString> = std::env::args_os().skip(1).collect();
    let fast = inputs.iter().any(|input| input == "--fast-first-run");
    let mut settings = Settings {
        seed: 4,
        surrogate_model: SurrogateModelName::Polynomial,
        surrogate_degree: None,
        training_method: TrainingMethod::ActiveLearning,
        training_sample_count: 40,
        iterations: if fast { 5 } else { 30 },
        candidate_count: if fast { 100_000 } else { 1_000_000 },
        number_samples: 100,
        growth_rate: 0.2,
        calibration_candidate_count: 2_000,
        calibration_maximum_evaluations: 500,
        calibration_batch_size: 64,
        calibration_region: None,
        validation_sample_count: if fast { 10_000 } else { 100_000 },
    };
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
                    "Tutorial 04: box searches with the true model, a surrogate, and both together\n\n\
                     --seed N                              Seed of the lesson generator (default 4)\n\
                     --surrogate-model NAME                polynomial or cascade-forward-network (default polynomial)\n\
                     --surrogate-degree N                  Total degree of the polynomial (default 2)\n\
                     --training-method NAME                active-learning or latin-hypercube (default active-learning)\n\
                     --training-sample-count N             Latin hypercube designs (default 40)\n\
                     --iterations N                        Active-learning rounds and iterations per search phase (default 30)\n\
                     --candidate-count N                   Candidates of each acquisition request (default 1000000)\n\
                     --number-samples N                    Designs per search iteration (default 100)\n\
                     --growth-rate X                       Initial growth rate of the searches (default 0.2)\n\
                     --calibration-candidate-count N       Calibration candidates (default 2000)\n\
                     --calibration-maximum-evaluations N   Most checked calibration designs (default 500)\n\
                     --calibration-batch-size N            Most calibration designs per call (default 64)\n\
                     --calibration-region L1,L2,L3,U1,U2,U3  Calibration box (default: around the good training designs)\n\
                     --validation-sample-count N           Uniform validation designs per box (default 100000)\n\
                     --fast-first-run                      Start from 5 iterations, 100000 candidates, 10000 validation designs\n\
                     --diagnostics                         Print the calibration batches and the scheduled search rows\n\
                     --no-show                             Save the run folder, but do not open the figure index\n\
                     --no-save                             Write no file\n\
                     --output DIRECTORY                    Create the run folder below DIRECTORY instead of RESULTS"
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
                    ["polynomial", "cascade-forward-network"]
                ) {
                    Some("polynomial") => SurrogateModelName::Polynomial,
                    Some("cascade-forward-network") => SurrogateModelName::CascadeForwardNetwork,
                    _ => {
                        return Err(DesignOptError::InvalidInput(
                            "--surrogate-model must be polynomial or cascade-forward-network"
                                .into(),
                        ));
                    }
                };
            }
            "--surrogate-degree" => settings.surrogate_degree = Some(positive(&flag, &value)?),
            "--training-method" => {
                settings.training_method = match designopt_core::choice!(
                    value.as_str(),
                    ["active-learning", "latin-hypercube"]
                ) {
                    Some("active-learning") => TrainingMethod::ActiveLearning,
                    Some("latin-hypercube") => TrainingMethod::LatinHypercube,
                    _ => {
                        return Err(DesignOptError::InvalidInput(
                            "--training-method must be active-learning or latin-hypercube".into(),
                        ));
                    }
                };
            }
            "--training-sample-count" => settings.training_sample_count = positive(&flag, &value)?,
            "--iterations" => settings.iterations = positive(&flag, &value)?,
            "--candidate-count" => settings.candidate_count = positive(&flag, &value)?,
            "--number-samples" => settings.number_samples = positive(&flag, &value)?,
            "--growth-rate" => {
                let rate: f64 = parse(&flag, &value)?;
                if !rate.is_finite() || rate < 0.0 {
                    return Err(DesignOptError::InvalidInput(
                        "--growth-rate must be nonnegative and finite".into(),
                    ));
                }
                settings.growth_rate = rate;
            }
            "--calibration-candidate-count" => {
                settings.calibration_candidate_count = positive(&flag, &value)?;
            }
            "--calibration-maximum-evaluations" => {
                settings.calibration_maximum_evaluations = positive(&flag, &value)?;
            }
            "--calibration-batch-size" => {
                settings.calibration_batch_size = positive(&flag, &value)?;
            }
            "--calibration-region" => {
                let bounds: Vec<f64> = value
                    .split(',')
                    .map(|item| parse(&flag, item.trim()))
                    .collect::<Result<_>>()?;
                if bounds.len() != 6 || !bounds.iter().all(|bound| bound.is_finite()) {
                    return Err(DesignOptError::InvalidInput(
                        "--calibration-region needs six finite numbers L1,L2,L3,U1,U2,U3".into(),
                    ));
                }
                // DesignBox checks that every lower bound is at most its upper bound.
                settings.calibration_region = Some(DesignBox::new(
                    Array1::from(bounds[..3].to_vec()),
                    Array1::from(bounds[3..].to_vec()),
                )?);
            }
            "--validation-sample-count" => {
                settings.validation_sample_count = positive(&flag, &value)?;
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; use --help to list the options"
                )));
            }
        }
    }
    // A degree means a polynomial. An explicit degree with the network would be an unused input.
    match settings.surrogate_model {
        SurrogateModelName::Polynomial => {
            settings.surrogate_degree = Some(settings.surrogate_degree.unwrap_or(2));
        }
        SurrogateModelName::CascadeForwardNetwork if settings.surrogate_degree.is_some() => {
            return Err(DesignOptError::InvalidInput(
                "--surrogate-degree applies only to the polynomial surrogate".into(),
            ));
        }
        SurrogateModelName::CascadeForwardNetwork => {}
    }
    // The lesson counts true-model rows in `usize`. With fixed iterations, the high-fidelity search schedules
    // `2 * iterations * number-samples` rows, so that product must be a count. It then bounds `iterations` by half
    // the largest count, so the active-learning schedule `10 + iterations` is a count too.
    let (iterations, samples) = (settings.iterations, settings.number_samples);
    if iterations
        .checked_mul(samples)
        .and_then(|rows| rows.checked_mul(2))
        .is_none()
    {
        return Err(DesignOptError::InvalidInput(format!(
            "--iterations {iterations} and --number-samples {samples} schedule 2 * {iterations} * {samples} \
             high-fidelity search rows, more than the largest count {}",
            usize::MAX
        )));
    }
    Ok(Some((settings, run)))
}

/// Return the distance of each design from the origin, the system function of the lesson.
///
/// Input: finite designs, one per row with three columns. Output: one column of Euclidean norms `|x|`,
/// nonnegative: the single performance measure. Each norm is the square root of the left-to-right sum of
/// squares, the calculation of the DesignOptPy lesson (`numpy.linalg.norm`).
fn distance_from_center(designs: ArrayView2<'_, f64>) -> Array2<f64> {
    Array2::from_shape_fn((designs.nrows(), 1), |(row, _)| {
        designs
            .row(row)
            .iter()
            .fold(0.0, |sum, value| sum + value * value)
            .sqrt()
    })
}

/// Return the deficit conversion of the ball `d <= 5`: no lower limit and the upper limit 5, so the automatic
/// normalization factor is 5. Every evaluator and the calibration use it, so the true deficits, the surrogate
/// deficits, and the calibration scores share one normalization.
fn ball_conversion() -> DeficitConversionPolicy {
    DeficitConversionPolicy {
        lower_limit: None,
        upper_limit: Some(array![UPPER_LIMIT]),
        ..Default::default()
    }
}

/// Return the deficit evaluation of the true distances of `designs` with the conversion of the ball and no
/// physical feasibility requirement (zero columns). Errors: the conversion errors.
fn true_evaluation(designs: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let (performance_deficit, _) =
        measure_to_deficit(distance_from_center(designs).view(), &ball_conversion())?;
    DesignEvaluation::new(performance_deficit, Array2::zeros((designs.nrows(), 0)))
}

/// Return the printed name of the surrogate: `quadratic polynomial`, `linear polynomial`,
/// `polynomial of degree <p>`, or `cascade-forward network` (`degree` is `None`).
fn model_description(degree: Option<usize>) -> String {
    match degree {
        None => "cascade-forward network".into(),
        Some(1) => "linear polynomial".into(),
        Some(2) => "quadratic polynomial".into(),
        Some(degree) => format!("polynomial of degree {degree}"),
    }
}

/// Compare one returned box with the analytical cube on new validation designs.
struct ReferenceComparison {
    /// `High fidelity`, `Low fidelity`, or `Multi-fidelity`.
    name: &'static str,
    /// Product of the box widths, nonnegative. A zero-width box has volume 0.
    volume: f64,
    /// Volume of the analytical cube, `(10 / sqrt(3))^3`.
    reference_volume: f64,
    /// `volume / reference_volume`. A ratio above 1 proves that the box holds bad designs.
    volume_ratio: f64,
    /// Fraction of the validation designs in the box that are good, in `[0, 1]`; `None` without a draw.
    purity: Option<f64>,
    /// 95 percent Wilson interval of the purity, or `None` like `purity`.
    purity_interval: Option<(f64, f64)>,
}

/// Run the lesson with the surrogate class of `factory`: training, calibration, the three searches, the costs,
/// the comparison, and the figures.
///
/// Inputs: the run output, the checked settings, and a factory that returns a new unfitted model of the class.
/// `main` selects the factory, so each class runs this one generic function, and the defining calls stay visible.
/// Output: nothing; the function prints and saves. Errors: the errors of the library calls, and a numerical
/// error when a cost identity fails (a defect).
fn multi_fidelity_lesson<M, F>(out: &RunOutput, settings: &Settings, mut factory: F) -> Result<()>
where
    M: SurrogateModel + Clone,
    F: FnMut() -> Result<M>,
{
    let started = Instant::now();
    let design_space = DesignBox::new(
        Array1::from_elem(3, -DESIGN_BOUND),
        Array1::from_elem(3, DESIGN_BOUND),
    )?;
    let mut rng = ChaCha8Rng::seed_from_u64(settings.seed);
    // The counter is the only way to the true model, so its row count is the cost of each stage.
    let counter = Cell::new(0usize);
    let true_model = |designs: ArrayView2<'_, f64>| {
        counter.set(counter.get() + designs.nrows());
        distance_from_center(designs)
    };
    let model_name = model_description(settings.surrogate_degree);

    // Step 1: training. Its cost is the change of the counter.
    let before = counter.get();
    let (surrogate, scheduled_training) = match settings.training_method {
        TrainingMethod::LatinHypercube => {
            say!(
                out,
                "Training: Latin hypercube of {} designs, {model_name}.",
                settings.training_sample_count
            );
            let designs =
                sample_latin_hypercube(&design_space, settings.training_sample_count, &mut rng)?;
            let measures = true_model(designs.view());
            let mut surrogate = factory()?;
            surrogate.fit(designs.view(), measures.view())?;
            (surrogate, settings.training_sample_count)
        }
        TrainingMethod::ActiveLearning => {
            say!(
                out,
                "Training: active learning, 10 initial designs and {} iterations, {model_name}.",
                settings.iterations
            );
            // One finite limit (d <= 5), so each round requests one design near it.
            let mut selector = TopDownSelector::regional_pool(Some(settings.candidate_count));
            let mut strategy = ScheduledTopDownStrategy::new(ResponseLimits::new(
                array![f64::NEG_INFINITY],
                array![UPPER_LIMIT],
            )?);
            strategy.individual_limit_cadence = IndividualLimitCadence::Every(3);
            strategy.exploration_cadence = None;
            strategy.limit_selector = Some(&mut selector);
            let mut options = LearningWorkflowOptions::top_down();
            options.run.iterations = settings.iterations;
            options.run.initial_evaluations = 10;
            // No lesson line or figure reads the round history; --diagnostics keeps it.
            options.run.retain_history = out.diagnostics();
            if !out.diagnostics() {
                options.snapshot = LearningSnapshotPolicy {
                    mode: LearningSnapshotMode::MetricsOnly,
                    cadence: 1,
                    retain_final: false,
                };
            }
            let mut copy_model = |model: &M| Ok(model.clone());
            let mut callbacks = LearningWorkflowCallbacks::<M>::default();
            if out.diagnostics() {
                callbacks.model_snapshotter = Some(&mut copy_model);
            }
            let result = train_learning_workflow(
                &mut factory,
                |designs: ArrayView2<'_, f64>| Ok(true_model(designs)),
                &design_space,
                LearningWorkflowInitialization::Sample { region: None },
                &mut strategy,
                &options,
                &mut callbacks,
                &mut rng,
            )?;
            let evaluated_rows = result.evaluated_rows;
            let surrogate = result.model.ok_or_else(|| {
                DesignOptError::Numerical("active learning returned no model".into())
            })?;
            (surrogate, evaluated_rows)
        }
    };
    let training_evaluations = counter.get() - before;

    // Step 2: calibration. The threshold is the largest absolute predicted score of a checked design with a
    // wrong label.
    say!(
        out,
        "Calibration: up to {} checked designs from {} candidates.",
        settings.calibration_maximum_evaluations,
        settings.calibration_candidate_count
    );
    let before = counter.get();
    let calibration = find_uncertainty_score_with(
        &surrogate,
        |designs: ArrayView2<'_, f64>| {
            Ok(LearningEvaluation::<()> {
                performance: Some(true_model(designs)),
                physical_feasibility: None,
                metadata: None,
            })
        },
        settings.calibration_region.as_ref(),
        &ball_conversion(),
        &DeficitScoringPolicy::default(),
        &UncertaintyScoreSearchOptions {
            candidate_count: settings.calibration_candidate_count,
            evaluation_budget: Some(settings.calibration_maximum_evaluations),
            evaluation_batch_size: settings.calibration_batch_size,
            retain_history: out.diagnostics(),
            ..Default::default()
        },
        UncertaintyScoreSearchCallbacks::default(),
        &mut rng,
    )?;
    let calibration_evaluations = counter.get() - before;
    match (calibration.status, calibration.threshold) {
        (UncertaintyValidationStatus::ObservedErrors, Some(threshold)) => say!(
            out,
            "Calibration observed {} label errors in {} checked designs; the score threshold is {}.",
            calibration.error_count,
            calibration.tested_rows,
            format_general(threshold, 4)
        ),
        _ => say!(
            out,
            "Calibration observed no label errors in {} checked designs. The threshold is unavailable; conservative selection uses high fidelity for every query.",
            calibration.tested_rows
        ),
    }
    if out.diagnostics() {
        let (low, high) = calibration.tested_absolute_score_range;
        say!(
            out,
            "Calibration evidence: {} checked rows, {} errors, checked absolute scores {} to {}, sampling box {} to {}",
            calibration.tested_rows,
            calibration.error_count,
            format_general(low, 6),
            format_general(high, 6),
            calibration.sampling_box.lower(),
            calibration.sampling_box.upper()
        );
        for batch in calibration.history.iter().flatten() {
            let errors = batch
                .predicted_label
                .iter()
                .zip(&batch.evaluated_label)
                .filter(|(predicted, evaluated)| predicted != evaluated)
                .count();
            say!(
                out,
                "Calibration batch {}: {} rows, {errors} errors",
                batch.iteration,
                batch.checked_indices.len()
            );
        }
    }

    // Step 3: the three evaluators share the upper limit 5. A row goes to high fidelity when its absolute
    // predicted score is at most the threshold. Without an observed error, the conservative policy sends every row.
    let mut high = |designs: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
        counter.set(counter.get() + designs.nrows());
        true_evaluation(designs)
    };
    // Every row is trusted (`Unrestricted`), as in the DesignOptPy `FastForwardEvaluator`.
    let surrogate_group = || {
        PredictionGroup::new(
            |designs: ArrayView2<'_, f64>| Ok(surrogate.predict(designs)?.mean),
            ball_conversion(),
            PredictionRange::Unrestricted,
        )
    };
    let mut low = FastForwardEvaluator::new(
        surrogate_group()?,
        PredictionGroup::default_deficit(Array1::zeros(0))?,
    );
    let decision = ScoreThresholdDecision {
        performance: ScoreThreshold {
            interval: calibration
                .threshold
                .map(|threshold| (-threshold, threshold)),
            calibration: match calibration.status {
                UncertaintyValidationStatus::ObservedErrors => CalibrationEvidence::ObservedErrors,
                UncertaintyValidationStatus::NoErrorsObserved => {
                    CalibrationEvidence::NoErrorsConservative
                }
            },
            ..Default::default()
        },
        ..Default::default()
    };

    // Step 4: three searches with the same options from the same generator state (common random numbers). A saved
    // run retains the iteration history for the search records of `Results.json`; retention changes no result.
    let search_options = BoxSsoOptions {
        number_samples: settings.number_samples,
        growth_rate: settings.growth_rate,
        adaptive_growth: true,
        maximum_exploration_iterations: Some(settings.iterations),
        maximum_consolidation_iterations: Some(settings.iterations),
        fixed_exploration_iterations: true,
        fixed_consolidation_iterations: true,
        retain_history: out.diagnostics() || out.folder().is_some(),
        ..Default::default()
    };
    let initial = DesignBox::new(array![3.0, 0.0, 0.0], array![3.0, 0.0, 0.0])?;
    let start = rng.clone();
    say!(out, "High-fidelity search: box SSO with the true model.");
    let before = counter.get();
    let high_fidelity = optimize_box(
        &mut high,
        &initial,
        &design_space,
        &search_options,
        &mut start.clone(),
    )?;
    let high_fidelity_evaluations = counter.get() - before;
    say!(out, "Low-fidelity search: box SSO with the surrogate only.");
    let before = counter.get();
    let low_fidelity = optimize_box(
        &mut low,
        &initial,
        &design_space,
        &search_options,
        &mut start.clone(),
    )?;
    let low_fidelity_evaluations = counter.get() - before;
    say!(
        out,
        "Multi-fidelity search: box SSO with calibrated replacement."
    );
    let mut multi = MultiFidelityEvaluator::new(
        FastForwardEvaluator::new(
            surrogate_group()?,
            PredictionGroup::default_deficit(Array1::zeros(0))?,
        ),
        &mut high,
        decision,
    );
    // The validation continues this generator after the search.
    let mut validation_rng = start.clone();
    let before = counter.get();
    let multi_fidelity = optimize_box(
        &mut multi,
        &initial,
        &design_space,
        &search_options,
        &mut validation_rng,
    )?;
    let replaced_evaluations = counter.get() - before;
    let multi_fidelity_evaluations =
        training_evaluations + calibration_evaluations + replaced_evaluations;

    // Cost identities. A failure is a defect: each counted cost must match the work that its method reports.
    let identities = [
        (
            "training",
            training_evaluations,
            scheduled_training,
            training_evaluations == scheduled_training,
        ),
        (
            "calibration",
            calibration_evaluations,
            calibration.tested_rows,
            calibration_evaluations == calibration.tested_rows,
        ),
        (
            "high-fidelity search",
            high_fidelity_evaluations,
            high_fidelity.evaluated_rows,
            high_fidelity_evaluations == high_fidelity.evaluated_rows,
        ),
        (
            "low-fidelity search",
            low_fidelity_evaluations,
            0,
            low_fidelity_evaluations == 0,
        ),
        (
            "multi-fidelity replacements",
            replaced_evaluations,
            multi_fidelity.evaluated_rows,
            replaced_evaluations <= multi_fidelity.evaluated_rows,
        ),
    ];
    for (stage, counted, reported, holds) in identities {
        if !holds {
            return Err(DesignOptError::Numerical(format!(
                "the {stage} counted {counted} true-model rows, which disagrees with its reported {reported} rows"
            )));
        }
    }

    // Step 5: the costs in separate categories before their total.
    say!(out, "{}", "=".repeat(80));
    say!(
        out,
        "{:>14} - true-model evaluations = {high_fidelity_evaluations}",
        "High fidelity"
    );
    say!(
        out,
        "{:>14} - true-model evaluations = {training_evaluations}",
        "Low fidelity"
    );
    say!(
        out,
        "{:>14} - true-model evaluations = {training_evaluations} + {calibration_evaluations} + {replaced_evaluations} = {multi_fidelity_evaluations}",
        "Multi-fidelity"
    );
    if out.diagnostics() {
        // The scheduled counts hold only when no search stops early and no active-learning proposal repeats a design.
        let training = match settings.training_method {
            TrainingMethod::ActiveLearning => format!(
                "active learning 10 + {} = {}",
                settings.iterations,
                10 + settings.iterations
            ),
            TrainingMethod::LatinHypercube => {
                format!("Latin hypercube {}", settings.training_sample_count)
            }
        };
        say!(
            out,
            "Scheduled rows: high-fidelity search 2 * {} * {} = {}, counted {high_fidelity_evaluations}; {training}, counted {training_evaluations}.",
            settings.iterations,
            settings.number_samples,
            2 * settings.iterations * settings.number_samples
        );
        for (name, search) in [
            ("High fidelity", &high_fidelity),
            ("Low fidelity", &low_fidelity),
            ("Multi-fidelity", &multi_fidelity),
        ] {
            say!(
                out,
                "{name} search: {} iterations, {} evaluated rows, final measure {}",
                search.n_iterations,
                search.evaluated_rows,
                format_general(search.final_measure, 6)
            );
        }
    }

    // Step 6: compare each box with the analytical cube on new validation designs. The true model labels them
    // without the counter: validation is not a method cost.
    let half_width = UPPER_LIMIT / 3.0_f64.sqrt();
    let analytical_box = DesignBox::new(
        Array1::from_elem(3, -half_width),
        Array1::from_elem(3, half_width),
    )?;
    let reference_volume = analytical_box.lengths().product();
    let mut truth = true_evaluation;
    let mut comparison = Vec::new();
    for (name, search) in [
        ("High fidelity", &high_fidelity),
        ("Low fidelity", &low_fidelity),
        ("Multi-fidelity", &multi_fidelity),
    ] {
        let candidate = &search.candidate_box;
        let estimate: Option<SolutionSpacePurityEstimate> = estimate_solution_space_purity(
            &mut truth,
            PurityRegion::Box(candidate),
            settings.validation_sample_count,
            &mut validation_rng,
        )?;
        let volume = candidate.lengths().product();
        comparison.push(ReferenceComparison {
            name,
            volume,
            reference_volume,
            volume_ratio: volume / reference_volume,
            purity: estimate.as_ref().and_then(|value| value.empirical_purity),
            purity_interval: estimate.as_ref().and_then(|value| value.purity_interval),
        });
    }
    say!(
        out,
        "Size and sampled purity of the result ({} uniform validation samples per region)",
        settings.validation_sample_count
    );
    say!(
        out,
        "  {:<28} {:>10} {:>10} {:>8} {:>8}  95% Wilson interval",
        "Region",
        "Volume",
        "Reference",
        "Ratio",
        "Purity"
    );
    for row in &comparison {
        let purity = row
            .purity
            .map_or_else(|| "unavailable".to_string(), |value| format!("{value:.4}"));
        let interval = row.purity_interval.map_or_else(
            || "unavailable".to_string(),
            |(low, high)| format!("[{low:.4}, {high:.4}]"),
        );
        say!(
            out,
            "  {:<28} {:>10} {:>10} {:>8.3} {purity:>8}  {interval}",
            row.name,
            format_general(row.volume, 4),
            format_general(row.reference_volume, 4),
            row.volume_ratio
        );
    }
    say!(
        out,
        "  Ratio is the volume divided by the analytical reference volume. A ratio above 1 means that the region contains bad designs, even when its sampled purity is close to 1."
    );

    // Step 7: the figures, only for a saved run. Item colors: high fidelity blue, low fidelity yellow,
    // multi-fidelity cyan; the sphere and the cube are neutral references.
    if out.folder().is_some() {
        let boxes = [
            ("high fidelity", &high_fidelity, item_color(0)),
            ("low fidelity", &low_fidelity, item_color(2)),
            ("multi-fidelity", &multi_fidelity, item_color(1)),
        ];
        out.write_svg(
            "boxes.svg",
            &boxes_figure(&boxes, &analytical_box, &comparison)?,
        )?;
        out.write_svg(
            "projections.svg",
            &projections_figure(&boxes, &analytical_box)?,
        )?;
    }
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    // Step 8: the results file of a saved run. The calibration status text differs between DesignOptRs and
    // DesignOptPy, so the file holds the Boolean `errors_observed`. The training designs and the surrogate stay in
    // memory.
    if out.folder().is_some() {
        let comparison_records: Vec<Value> = comparison
            .iter()
            .map(|row| {
                json!({
                    "name": row.name,
                    "volume": number(row.volume),
                    "reference_volume": number(row.reference_volume),
                    "volume_ratio": number(row.volume_ratio),
                    "purity": optional_number(row.purity),
                    "purity_interval": row
                        .purity_interval
                        .map_or_else(unavailable, |(low, high)| numbers([low, high])),
                    "validation_sample_count": settings.validation_sample_count,
                })
            })
            .collect();
        out.write_results(
            json!({
                "seed": settings.seed,
                "surrogate_model": settings.surrogate_model.name(),
                "surrogate_degree": optional_count(settings.surrogate_degree),
                "training_method": settings.training_method.name(),
                "training_sample_count": settings.training_sample_count,
                "iterations": settings.iterations,
                "candidate_count": settings.candidate_count,
                "number_samples": settings.number_samples,
                "growth_rate": number(settings.growth_rate),
                "calibration_candidate_count": settings.calibration_candidate_count,
                "calibration_maximum_evaluations": settings.calibration_maximum_evaluations,
                "calibration_batch_size": settings.calibration_batch_size,
                "calibration_region": settings
                    .calibration_region
                    .as_ref()
                    .map_or_else(unavailable, bounds_record),
                "validation_sample_count": settings.validation_sample_count,
            }),
            json!({
                "training_evaluations": training_evaluations,
                "calibration_evaluations": calibration_evaluations,
                "high_fidelity_evaluations": high_fidelity_evaluations,
                "replaced_evaluations": replaced_evaluations,
                "multi_fidelity_evaluations": multi_fidelity_evaluations,
                "calibration": {
                    "errors_observed":
                        calibration.status == UncertaintyValidationStatus::ObservedErrors,
                    "score_threshold": optional_number(calibration.threshold),
                    "tested_rows": calibration.tested_rows,
                    "error_count": calibration.error_count,
                    "sampling_box": bounds_record(&calibration.sampling_box),
                },
                "analytical_box": bounds_record(&analytical_box),
                "searches": {
                    "high_fidelity": box_search_record(&high_fidelity)?,
                    "low_fidelity": box_search_record(&low_fidelity)?,
                    "multi_fidelity": box_search_record(&multi_fidelity)?,
                },
                "comparison": comparison_records,
            }),
        )?;
    }
    Ok(())
}

/// Draw the three boxes, the sphere `r = 5`, and the analytical cube in one 3-D scene.
///
/// Inputs: the legend name, the search result, and the item color of each box, in table order; the analytical
/// cube; the comparison rows in the same order, for the sampled purity in the legend. Output: a 480 x 480 square
/// figure, the scene below the figure title `Radius-five sphere: exact, surrogate, and multi-fidelity boxes` (a title
/// band inside the square), with the scene title
/// `purity: sampled fraction of good designs` (a figure has one title line, so the two lines of the DesignOptPy
/// title become the grid title and the scene title). The sphere is a translucent neutral surface (opacity 0.1),
/// each box a translucent box (face opacity 0.1, edge width 1.5), and the cube has neutral dashed edges and no
/// fill. The axes span `[-6, 6]`. Errors: the input errors of the scene builders and the renderer.
fn boxes_figure(
    boxes: &[(&str, &BoxOptimizationResult, [u8; 3])],
    analytical_box: &DesignBox,
    comparison: &[ReferenceComparison],
) -> Result<SvgPlot> {
    let sphere = ellipsoid_scene(
        [0.0; 3],
        [
            [UPPER_LIMIT, 0.0, 0.0],
            [0.0, UPPER_LIMIT, 0.0],
            [0.0, 0.0, UPPER_LIMIT],
        ],
        24,
        48,
        &FieldLimits::default(),
    )?;
    let mut scene = Scene3d {
        axis_limits: Some([[-DESIGN_BOUND, DESIGN_BOUND]; 3]),
        title: "purity: sampled fraction of good designs".into(),
        ..Default::default()
    };
    scene
        .triangles
        .extend(sphere.triangles.into_iter().map(|mut triangle| {
            triangle.color = NEUTRAL_COLOR;
            triangle.opacity = 0.1;
            triangle
        }));
    scene.legend.push(SceneLegendEntry {
        label: "sphere r = 5".into(),
        color: NEUTRAL_COLOR,
        symbol: SceneSymbol::Surface,
    });
    for ((name, search, color), row) in boxes.iter().zip(comparison) {
        let candidate = &search.candidate_box;
        let part = box_scene(
            &candidate.lower().to_vec(),
            &candidate.upper().to_vec(),
            None,
            &BoxSceneStyle {
                color: *color,
                alpha: 0.1,
                line_width: 1.5,
            },
        )?;
        scene.lines.extend(part.lines);
        scene.triangles.extend(part.triangles);
        let purity = row
            .purity
            .map_or_else(|| "unavailable".to_string(), |value| format!("{value:.3}"));
        scene.legend.push(SceneLegendEntry {
            label: format!("{name}; sampled purity {purity}"),
            color: *color,
            symbol: SceneSymbol::Line,
        });
    }
    let cube = box_scene(
        &analytical_box.lower().to_vec(),
        &analytical_box.upper().to_vec(),
        None,
        &BoxSceneStyle {
            color: NEUTRAL_COLOR,
            alpha: 0.0,
            line_width: 1.5,
        },
    )?;
    scene.lines.extend(cube.lines.into_iter().map(|mut line| {
        line.pattern = LinePattern::Dashed;
        line
    }));
    scene.legend.push(SceneLegendEntry {
        label: "analytical cube".into(),
        color: NEUTRAL_COLOR,
        symbol: SceneSymbol::DashedLine,
    });
    let camera = Camera3d {
        axis_labels: ["x1".into(), "x2".into(), "x3".into()],
        ..Default::default()
    };
    // A square figure: the grid title band takes its room inside the square, and the view gets the rest.
    let square = PlotOptions::with_shape(FigureShape::Square, FigureColumn::Full);
    let height = height_below_title([square.width, square.height], square.title_font_size)?;
    let view = scene3d_svg(
        &scene,
        &camera,
        &PlotOptions {
            height,
            ..square.clone()
        },
    )?;
    svg_grid_with_title(
        &[view],
        1,
        "Radius-five sphere: exact, surrogate, and multi-fidelity boxes",
        square.title_font_size,
    )
}

/// Draw the outlines of the three boxes and of the cube in the coordinate planes `[x1, x2]`, `[x1, x3]`, and
/// `[x2, x3]`, one panel each, filled row by row in a grid of two columns.
///
/// Inputs: as for [`boxes_figure`], without the comparison. Output: the grid. Each outline is a closed five-point
/// line (the cube dashed and neutral); every panel has the limits `[-4, 4]`, so the cube of half-width about 2.89
/// and the boxes around it fill most of the panel. The legend names `high fidelity`, `low fidelity`,
/// `multi-fidelity`, and `analytical cube` above each panel. Errors: the input errors of the renderers.
fn projections_figure(
    boxes: &[(&str, &BoxOptimizationResult, [u8; 3])],
    analytical_box: &DesignBox,
) -> Result<SvgPlot> {
    let outline = |region: &DesignBox, first: usize, second: usize| -> Vec<[f64; 2]> {
        let (lower, upper) = (region.lower(), region.upper());
        vec![
            [lower[first], lower[second]],
            [upper[first], lower[second]],
            [upper[first], upper[second]],
            [lower[first], upper[second]],
            [lower[first], lower[second]],
        ]
    };
    let mut panels = Vec::new();
    for (first, second) in [(0, 1), (0, 2), (1, 2)] {
        let mut series: Vec<Series2d> = boxes
            .iter()
            .map(|(name, search, color)| Series2d {
                label: (*name).into(),
                points: outline(&search.candidate_box, first, second),
                color: *color,
                style: SeriesStyle::Line(CoordinateOrder::AsProvided),
                dashed: false,
            })
            .collect();
        series.push(Series2d {
            label: "analytical cube".into(),
            points: outline(analytical_box, first, second),
            color: NEUTRAL_COLOR,
            style: SeriesStyle::Line(CoordinateOrder::AsProvided),
            dashed: true,
        });
        panels.push(diagnostic_svg(
            &series,
            &[],
            &[],
            &PlotOptions {
                x_label: format!("x{}", first + 1),
                y_label: format!("x{}", second + 1),
                width: 480,
                height: 480,
                x_limits: Some((-4.0, 4.0)),
                y_limits: Some((-4.0, 4.0)),
                ..Default::default()
            },
        )?);
    }
    svg_grid(&panels, 2)
}

/// Train a surrogate, calibrate it, and compare three box searches and their true-model costs.
///
/// Reference: the analytical cube of volume about 192.45. A box above it holds bad designs. The high-fidelity
/// search costs every row of its run; the low-fidelity search costs only its training; the multi-fidelity search
/// costs training, calibration, and the replaced predictions. Sampled purity is a check, not a certificate.
/// The run fails with an error when a cost identity fails: the counted training, calibration, and high-fidelity
/// rows must equal the reported rows, the low-fidelity search must call no true model, and the replaced rows
/// cannot exceed the multi-fidelity search rows.
fn main() -> Result<()> {
    let Some((settings, mut run)) = arguments()? else {
        return Ok(());
    };
    // The DesignOptPy lesson displays INFO records, so the training and search records appear live here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    match settings.surrogate_degree {
        Some(degree) => multi_fidelity_lesson(&out, &settings, || {
            Ok(PolynomialSurrogate::new(PolynomialOptions {
                degree,
                ..Default::default()
            }))
        })?,
        // One hidden layer of 10 hyperbolic-tangent neurons with cascade connections, trained by L-BFGS.
        None => multi_fidelity_lesson(&out, &settings, || {
            Ok(NeuralNetworkSurrogate::cascade_forward(None))
        })?,
    }
    out.finish()
}
