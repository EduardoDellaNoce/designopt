//! Modeled feasibility, the model-fit and acquisition-row budgets, and warm-started fits of the native
//! Bayesian optimization.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::Cell;
use std::path::Path;
use std::rc::Rc;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_point::OptimizationStatus;
use designopt_point::bayesian::*;
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::population::PopulationProblem;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

/// Read one reference vector file of `tests/data/reference-vectors`.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Decode a list of numbers.
fn vector(value: &Value) -> Array1<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_f64().unwrap())
        .collect()
}

/// Decode a list of one-coordinate rows.
fn rows(value: &Value) -> Array2<f64> {
    let list = value.as_array().unwrap();
    Array2::from_shape_fn((list.len(), 1), |(row, _)| list[row][0].as_f64().unwrap())
}

/// Assert `abs(actual - expected) <= relative * abs(expected)` for each entry.
fn assert_relative(actual: ArrayView1<'_, f64>, expected: &Array1<f64>, relative: f64) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!((a - e).abs() <= relative * e.abs(), "{a} != {e}");
    }
}

/// The nearest-neighbor model of the fixture: the prediction at `x` is the training value of the nearest
/// training design (the first on a tie), and the latent and response deviation is the distance to it.
struct NearestNeighbor {
    points: Array2<f64>,
    values: Array1<f64>,
}

impl SurrogateModel for NearestNeighbor {
    fn predict(
        &self,
        points: ArrayView2<'_, f64>,
        uncertainty_kind: UncertaintyKind,
    ) -> Result<GaussianProcessPrediction> {
        let mut mean = Array1::zeros(points.nrows());
        let mut deviation = Array1::zeros(points.nrows());
        for (row, query) in points.rows().into_iter().enumerate() {
            let mut best = (f64::INFINITY, 0);
            for (index, training) in self.points.rows().into_iter().enumerate() {
                let distance = (&query - &training).mapv(|v| v * v).sum().sqrt();
                if distance < best.0 {
                    best = (distance, index);
                }
            }
            mean[row] = self.values[best.1];
            deviation[row] = best.0;
        }
        GaussianProcessPrediction::new(mean, deviation, uncertainty_kind)
    }
}

/// Fit the nearest-neighbor model to the training window.
fn nearest_neighbor(
    points: ArrayView2<'_, f64>,
    values: ArrayView1<'_, f64>,
    _: &BayesianOptions,
) -> Result<Rc<dyn SurrogateModel>> {
    Ok(Rc::new(NearestNeighbor {
        points: points.to_owned(),
        values: values.to_owned(),
    }))
}

/// Return the start of the acquisition search without calling the score.
fn return_start(problem: &mut AcquisitionProblem<'_>) -> Result<AcquisitionOptimizerOutput> {
    Ok(AcquisitionOptimizerOutput::design_only(
        problem.start.to_owned(),
    ))
}

/// Return a sampler that gives the fixture trial starts: `[0.1, 0.3, 0.95]`, then `[0.2, 0.7, 0.85]`,
/// then `[0.4, 0.6, 0.05]` for any later call.
fn fixture_sampler()
-> impl FnMut(&DesignBox, usize, &mut dyn RngCore, SamplingPhase) -> Result<Array2<f64>> {
    let calls = Cell::new(0);
    move |_: &DesignBox, count: usize, _: &mut dyn RngCore, _: SamplingPhase| {
        let batches = [[0.1, 0.3, 0.95], [0.2, 0.7, 0.85], [0.4, 0.6, 0.05]];
        let batch = batches[calls.get().min(2)];
        calls.set(calls.get() + 1);
        assert_eq!(count, 3);
        Ok(Array2::from_shape_fn((3, 1), |(row, _)| batch[row]))
    }
}

/// The objective `(x - 0.5)^2` of the fixture.
fn objective_value(x: ArrayView1<'_, f64>) -> f64 {
    (x[0] - 0.5).powi(2)
}

/// Options of the deterministic fixture: two supplied initial rows, three trial starts, one evaluated
/// candidate per iteration.
fn fixture_options() -> BayesianOptions {
    BayesianOptions {
        initial_evaluations: 2,
        trial_batch_size: 3,
        evaluate_from_batch: 1,
        constraint_tolerance: Some(0.0),
        ..BayesianOptions::default()
    }
}

/// Modeled feasibility first seeks feasibility, then weights the expected improvement by the probability of
/// feasibility, and reproduces the DesignOptPy reference loop.
///
/// Fixture (`G346-feasibility-weighted-loop.json`): minimize `(x - 0.5)^2` on `[0, 1]` subject to
/// `0.04 - (x - 0.5)^2 <= 0` with tolerance 0, the initial designs `[0.45]` and `[0.55]` (both infeasible),
/// the nearest-neighbor model, the trial starts of the vector, and an acquisition optimizer that returns its
/// start. Iteration 1 has kind `Feasibility` with `predicted_feasibility == predicted_improvement` and
/// evaluates `[0.95]`; iteration 2 has kind `FeasibilityWeighted` with exploration `0.1` and evaluates `[0.2]`.
/// Tolerances: scores, probabilities, and objectives relative `1e-12`; kinds, points, counts, and the status
/// exact. The acquisition search makes no constraint query, so the constraint rows are the two initial rows
/// plus one per evaluated design. Each record keeps the feasibility model of its search, and its probability
/// at the candidates equals the stored `predicted_feasibility` bitwise.
///
/// Regression: the probability is missing, multiplies an expected improvement without a feasible incumbent,
/// the search queries the constraints, or the record keeps another feasibility model than the search used.
#[test]
fn modeled_feasibility_seeks_feasibility_then_weights_the_acquisition() {
    let vectors = reference_vector("G346-feasibility-weighted-loop.json");
    let case = &vectors["cases"][0];
    let expected = &case["expected"];
    let bounds = DesignBox::new(vector(&case["lower"]), vector(&case["upper"])).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(objective_value(x)) };
    let mut residuals = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![0.04 - (x[0] - 0.5).powi(2)], array![])
    };
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None).unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let flags = &case["options"];
    let options = BayesianOptions {
        modeled_feasibility: flags["modeled_feasibility"].as_bool().unwrap(),
        max_iterations: flags["max_iterations"].as_u64().unwrap() as usize,
        initial_exploration: flags["initial_exploration"].as_f64().unwrap(),
        retain_surrogates: flags["retain_surrogates"].as_bool().unwrap(),
        ..fixture_options()
    };
    let mut sampler = fixture_sampler();
    let mut optimizer = return_start;
    let mut trainer = nearest_neighbor;
    let mut callbacks = BayesianCallbacks {
        sampling_function: Some(&mut sampler),
        acquisition_optimizer: Some(&mut optimizer),
        model_trainer: Some(&mut trainer),
        ..BayesianCallbacks::default()
    };
    let initial = rows(&case["initial_design"]);
    let result = bayesian_optimization_with_callbacks(
        &mut problem,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        &mut callbacks,
    )
    .unwrap();

    let records = expected["iterations"].as_array().unwrap();
    assert_eq!(result.history.len(), records.len());
    for (record, wanted) in result.history.iter().zip(records) {
        assert_eq!(
            record.acquisition_kind.as_str(),
            wanted["acquisition_kind"].as_str().unwrap()
        );
        assert_eq!(record.trial_points, rows(&wanted["trial_points"]));
        assert_relative(
            array![record.exploration].view(),
            &array![wanted["exploration"].as_f64().unwrap()],
            1e-12,
        );
        assert_relative(
            array![record.previous_best_value].view(),
            &array![wanted["previous_best_value"].as_f64().unwrap()],
            1e-12,
        );
        let feasibility = record.predicted_feasibility.as_ref().unwrap();
        assert_relative(
            feasibility.view(),
            &vector(&wanted["predicted_feasibility"]),
            1e-12,
        );
        assert_relative(
            record.predicted_improvement.view(),
            &vector(&wanted["predicted_improvement"]),
            1e-12,
        );
        assert_eq!(record.evaluated_points, rows(&wanted["evaluated_points"]));
        assert_relative(
            record.evaluated_objectives.view(),
            &vector(&wanted["evaluated_objectives"]),
            1e-12,
        );
        let model = record.previous_feasibility_model.as_ref().unwrap();
        let recomputed = model.probability(record.candidate_points.view()).unwrap();
        assert!(
            recomputed
                .iter()
                .zip(feasibility)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    assert_eq!(
        result.history[0].predicted_feasibility.as_ref().unwrap(),
        result.history[0].predicted_improvement
    );
    assert_eq!(
        result.model_fits as u64,
        expected["model_fits"].as_u64().unwrap()
    );
    assert_eq!(
        result.acquisition_rows as u64,
        expected["acquisition_rows"].as_u64().unwrap()
    );
    assert_eq!(result.status.as_str(), expected["status"].as_str().unwrap());
    assert_eq!(result.point, vector(&expected["point"]));
    assert_relative(
        array![result.objective_value.unwrap()].view(),
        &array![expected["objective_value"].as_f64().unwrap()],
        1e-12,
    );
    // No constraint query in the search: two initial rows and one row per evaluated design.
    assert_eq!(result.counts.constraints, 4);
}

/// Run the objective-only fixture with the nearest-neighbor trainer, three iterations, and the given
/// budgets and stop callback.
fn budget_run(
    max_model_fits: Option<usize>,
    max_acquisition_rows: Option<usize>,
    stop_at: Option<usize>,
) -> BayesianOptimizationResult {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(objective_value(x)) };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let options = BayesianOptions {
        max_iterations: 3,
        max_model_fits,
        max_acquisition_rows,
        constraint_tolerance: None,
        ..fixture_options()
    };
    let mut sampler = fixture_sampler();
    let mut optimizer = return_start;
    let mut trainer = nearest_neighbor;
    let mut stop = |record: &BayesianIteration| Some(record.iteration) == stop_at;
    let mut callbacks = BayesianCallbacks {
        sampling_function: Some(&mut sampler),
        acquisition_optimizer: Some(&mut optimizer),
        model_trainer: Some(&mut trainer),
        stop_callback: Some(&mut stop),
        ..BayesianCallbacks::default()
    };
    bayesian_optimization_with_callbacks(
        &mut problem,
        Some(array![[0.45], [0.55]].view()),
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        &mut callbacks,
    )
    .unwrap()
}

/// The model-fit and acquisition-row budgets stop the run with their own statuses and report a denied refit
/// truthfully.
///
/// Fixture: the objective of the reference loop without constraints, the nearest-neighbor trainer (each call
/// is one model fit), the fixture starts, the start-returning optimizer, `retain_surrogates` true, and three
/// iterations. (a) `max_model_fits = 2`: the initial fit and the refit after batch 1 use the budget, iteration
/// 2 runs with the current model, and its refit is denied: status `MaxModelFits`, two iterations, the second
/// record and the result without a model, the first record with its model, and `model_fits == 2`. (a') The
/// same run with a stop callback that stops at iteration 2: status `Stopped`, and the same models. (b)
/// `max_acquisition_rows = 4` (each candidate costs one scoring row): iteration 1 uses 3 rows, and iteration 2
/// scores its first candidate and is denied at the second: status `MaxAcquisitionRows`, one iteration, one
/// record, and `acquisition_rows == 4`. No run is a useful completion.
///
/// Regression: a budget is ignored, a status is misattributed, or a stale model is reported as current.
#[test]
fn model_fit_and_acquisition_row_budgets_stop_with_their_statuses() {
    let fits = budget_run(Some(2), None, None);
    assert_eq!(fits.status, OptimizationStatus::MaxModelFits);
    assert_eq!(fits.status.as_str(), "max_model_fits");
    assert_eq!(fits.message, "The model-fit budget denied a model fit.");
    assert_eq!(fits.n_iterations, 2);
    assert_eq!(fits.history.len(), 2);
    assert!(fits.history[0].surrogate.is_some());
    assert!(fits.history[1].surrogate.is_none());
    assert!(fits.history[1].training_sample_count.is_none());
    assert!(fits.surrogate.is_none());
    assert_eq!(fits.model_fits, 2);
    assert!(!fits.useful_completion);

    let stopped = budget_run(Some(2), None, Some(2));
    assert_eq!(stopped.status, OptimizationStatus::Stopped);
    assert!(stopped.surrogate.is_none());
    assert!(stopped.history[1].surrogate.is_none());
    assert!(stopped.history[0].surrogate.is_some());

    let rows = budget_run(None, Some(4), None);
    assert_eq!(rows.status, OptimizationStatus::MaxAcquisitionRows);
    assert_eq!(rows.status.as_str(), "max_acquisition_rows");
    assert_eq!(
        rows.message,
        "The acquisition-row budget denied an acquisition request."
    );
    assert_eq!(rows.n_iterations, 1);
    assert_eq!(rows.history.len(), 1);
    assert_eq!(rows.acquisition_rows, 4);
    assert!(!rows.useful_completion);
}

/// Predict a model at a fixed grid with latent uncertainty and return the bits of the means and deviations.
fn prediction_bits(model: &dyn SurrogateModel) -> Vec<u64> {
    let grid = Array2::from_shape_fn((11, 1), |(row, _)| row as f64 / 10.0);
    let prediction = model.predict(grid.view(), UncertaintyKind::Latent).unwrap();
    prediction
        .mean()
        .iter()
        .chain(prediction.standard_deviation())
        .map(|value| value.to_bits())
        .collect()
}

/// A warm-started refit starts at the fitted values of the previous fit of the same response.
///
/// Fixture: the objective of the reference loop without constraints, the fixture starts, the start-returning
/// optimizer, one iteration, `retain_surrogates` true, and the built-in fit. The initial model is
/// `GaussianProcess::fit` of the two initial rows with `BayesianOptions::fit_options`. With
/// `warm_start_hyperparameters`, the result model predicts bitwise as `GaussianProcess::fit` of the three
/// observations with the fitted `length_scale`, `signal_variance`, and `noise` of the initial model as start
/// values; without it, as the default fit of the same data. The grid is `0, 0.1, ..., 1`.
///
/// Regression: the warm start is ignored, or it starts from another fit.
#[test]
fn warm_started_fit_starts_at_the_previous_fitted_values() {
    let run = |warm_start_hyperparameters: bool| {
        let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(objective_value(x)) };
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        let options = BayesianOptions {
            max_iterations: 1,
            warm_start_hyperparameters,
            constraint_tolerance: None,
            ..fixture_options()
        };
        let mut sampler = fixture_sampler();
        let mut optimizer = return_start;
        let mut callbacks = BayesianCallbacks {
            sampling_function: Some(&mut sampler),
            acquisition_optimizer: Some(&mut optimizer),
            ..BayesianCallbacks::default()
        };
        let result = bayesian_optimization_with_callbacks(
            &mut problem,
            Some(array![[0.45], [0.55]].view()),
            &mut ChaCha8Rng::seed_from_u64(1),
            &options,
            &mut callbacks,
        )
        .unwrap();
        (result, options)
    };
    for warm in [true, false] {
        let (result, options) = run(warm);
        assert_eq!(result.evaluated_points.nrows(), 3);
        let initial_rows = result.initial_points.clone().unwrap();
        let initial_values = result
            .evaluated_objectives
            .slice_axis(ndarray::Axis(0), ndarray::Slice::from(0..2))
            .to_owned();
        let initial = GaussianProcess::fit(
            initial_rows.view(),
            initial_values.view(),
            &options.fit_options(),
        )
        .unwrap();
        assert_eq!(
            prediction_bits(result.initial_surrogate.as_deref().unwrap()),
            prediction_bits(&initial)
        );
        let mut start = options.fit_options();
        if warm {
            start.length_scale = Some(initial.length_scale());
            start.signal_variance = Some(initial.signal_variance());
            start.noise = Some(initial.noise());
        }
        let expected = GaussianProcess::fit(
            result.evaluated_points.view(),
            result.evaluated_objectives.view(),
            &start,
        )
        .unwrap();
        assert_eq!(
            prediction_bits(result.surrogate.as_deref().unwrap()),
            prediction_bits(&expected),
            "warm start {warm}"
        );
        assert_eq!(result.model_fits, 2);
        if warm {
            // The fixture is sensitive: the warm start changes the fit, so an ignored start fails.
            let default = GaussianProcess::fit(
                result.evaluated_points.view(),
                result.evaluated_objectives.view(),
                &options.fit_options(),
            )
            .unwrap();
            assert_ne!(prediction_bits(&default), prediction_bits(&expected));
        }
    }
}

/// Inputs that modeled feasibility, the budgets, or the warm start cannot use are input errors before any
/// callback; an equality column that only the first evaluation reveals is an error before any model fit.
///
/// Fixture: the objective and inequality of the reference loop, with counting callbacks. Each case expects
/// `InvalidInput` and no callback call: a zero `max_model_fits` or `max_acquisition_rows`; a warm start
/// without fitted hyperparameters; modeled feasibility together with surrogate constraints; modeled
/// feasibility without a constraint source, with a bound-only source, or with sized equality tolerances; and
/// a warm start with a `model_trainer`. With omitted tolerances and a callback that also returns an equality
/// residual, the error comes after the initial evaluation (two objective calls) and before any trainer call.
///
/// Regression: an unused or conflicting input reaches the solver, or an equality column is fitted.
#[test]
fn bayesian_feasibility_options_reject_unused_or_conflicting_inputs() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let modeled = BayesianOptions {
        modeled_feasibility: true,
        ..fixture_options()
    };
    let option_cases = [
        BayesianOptions {
            max_model_fits: Some(0),
            ..fixture_options()
        },
        BayesianOptions {
            max_acquisition_rows: Some(0),
            ..fixture_options()
        },
        BayesianOptions {
            warm_start_hyperparameters: true,
            fit_hyperparameters: false,
            ..fixture_options()
        },
        BayesianOptions {
            use_surrogate_constraints: true,
            ..modeled.clone()
        },
    ];
    for options in &option_cases {
        assert!(matches!(
            options.validate(),
            Err(DesignOptError::InvalidInput(_))
        ));
    }

    // Each problem case: (constraint source kind, options, with a trainer).
    for case in 0..5 {
        let calls = Cell::new(0);
        let trainer_calls = Cell::new(0);
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
            calls.set(calls.get() + 1);
            Ok(objective_value(x))
        };
        let mut inequality = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![0.04 - (x[0] - 0.5).powi(2)], array![])
        };
        let mut both = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![0.04 - (x[0] - 0.5).powi(2)], array![x[0] - 0.5])
        };
        let mut empty = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
        let mut source = match case {
            1 => Some(NonlinearConstraints::bound_only(&mut empty)),
            2 => Some(
                NonlinearConstraints::with_optional_tolerances(
                    &mut both,
                    Some(array![1e-6]),
                    Some(array![1e-6]),
                )
                .unwrap(),
            ),
            3 => Some(
                NonlinearConstraints::with_optional_tolerances(&mut inequality, None, None)
                    .unwrap(),
            ),
            4 => {
                Some(NonlinearConstraints::with_optional_tolerances(&mut both, None, None).unwrap())
            }
            _ => None,
        };
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        problem.constraints = source.as_mut();
        let options = if case == 3 {
            BayesianOptions {
                warm_start_hyperparameters: true,
                ..fixture_options()
            }
        } else {
            modeled.clone()
        };
        let mut trainer = |points: ArrayView2<'_, f64>,
                           values: ArrayView1<'_, f64>,
                           options: &BayesianOptions|
         -> Result<Rc<dyn SurrogateModel>> {
            trainer_calls.set(trainer_calls.get() + 1);
            nearest_neighbor(points, values, options)
        };
        let mut callbacks = BayesianCallbacks {
            model_trainer: Some(&mut trainer),
            ..BayesianCallbacks::default()
        };
        let result = bayesian_optimization_with_callbacks(
            &mut problem,
            Some(array![[0.45], [0.55]].view()),
            &mut ChaCha8Rng::seed_from_u64(1),
            &options,
            &mut callbacks,
        );
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "case {case}: {:?}",
            result.map(|found| found.status)
        );
        let expected_calls = if case == 4 { 2 } else { 0 };
        assert_eq!(calls.get(), expected_calls, "case {case}");
        assert_eq!(trainer_calls.get(), 0, "case {case}");
    }
}
