//! Agreement of the native Bayesian optimization with the DesignOptPy reference vectors.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;
use std::rc::Rc;

use designopt_core::{DesignBox, Result};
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

/// Decode a number, the nonfinite tag `{"state": "nonfinite", "value": ...}`, or `null` (`None`).
fn optional_number(value: &Value) -> Option<f64> {
    if value.is_null() {
        return None;
    }
    if let Some(number) = value.as_f64() {
        return Some(number);
    }
    assert_eq!(value["state"], "nonfinite");
    Some(match value["value"].as_str().unwrap() {
        "positive_infinity" => f64::INFINITY,
        "negative_infinity" => f64::NEG_INFINITY,
        _ => f64::NAN,
    })
}

/// Decode a number or a nonfinite tag.
fn number(value: &Value) -> f64 {
    optional_number(value).unwrap()
}

/// Decode a list of numbers.
fn vector(value: &Value) -> Array1<f64> {
    value.as_array().unwrap().iter().map(number).collect()
}

/// Decode a list of rows; an empty list gives a matrix with `width` columns and no row.
fn matrix(value: &Value, width: usize) -> Array2<f64> {
    let rows = value.as_array().unwrap();
    Array2::from_shape_fn((rows.len(), width), |(row, column)| {
        number(&rows[row][column])
    })
}

/// Assert `abs(actual - expected) <= absolute + relative * abs(expected)` for each entry.
fn assert_close(actual: ArrayView1<'_, f64>, expected: &Array1<f64>, relative: f64, absolute: f64) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!(
            (a - b).abs() <= absolute + relative * b.abs(),
            "{a} differs from {b}"
        );
    }
}

/// A model that returns a stored latent mean and deviation, one value per query row.
struct StoredPrediction {
    mean: Array1<f64>,
    deviation: Array1<f64>,
}

impl SurrogateModel for StoredPrediction {
    fn predict(
        &self,
        points: ArrayView2<'_, f64>,
        uncertainty_kind: UncertaintyKind,
    ) -> Result<GaussianProcessPrediction> {
        assert_eq!(points.nrows(), self.mean.len());
        GaussianProcessPrediction::new(self.mean.clone(), self.deviation.clone(), uncertainty_kind)
    }
}

/// A model with zero mean and unit deviation at every design.
struct ZeroMeanModel;

impl SurrogateModel for ZeroMeanModel {
    fn predict(
        &self,
        points: ArrayView2<'_, f64>,
        uncertainty_kind: UncertaintyKind,
    ) -> Result<GaussianProcessPrediction> {
        GaussianProcessPrediction::new(
            Array1::zeros(points.nrows()),
            Array1::ones(points.nrows()),
            uncertainty_kind,
        )
    }
}

#[test]
/// Expected improvement and probability of improvement equal the DesignOptPy values for
/// deterministic limits, ordinary deviations, a tie, and standardized improvements of `+-5e4`.
/// Tolerance: `abs(a - b) <= 1e-12 * max(1, abs(b))`.
///
/// Regression: the native acquisitions diverge from DesignOptPy, for example a zero deviation
/// gives NaN or a large standardized improvement loses its deterministic limit.
fn improvement_acquisitions_match_the_reference_vectors() {
    let vector_file = reference_vector("G092-acquisition-values.json");
    for case in vector_file["cases"].as_array().unwrap() {
        let mean = vector(&case["mean"]);
        let model = StoredPrediction {
            deviation: vector(&case["latent_standard_deviation"]),
            mean: mean.clone(),
        };
        let points = Array2::zeros((mean.len(), 1));
        let best = number(&case["current_best"]);
        let exploration = number(&case["exploration"]);
        for (name, scores) in [
            (
                "expected_improvement",
                expected_improvement(points.view(), &model, best, exploration).unwrap(),
            ),
            (
                "probability_of_improvement",
                probability_of_improvement(points.view(), &model, best, exploration).unwrap(),
            ),
        ] {
            let expected = vector(&case[name]);
            for (&a, &b) in scores.iter().zip(&expected) {
                assert!(
                    (a - b).abs() <= 1e-12 * b.abs().max(1.0),
                    "{}: {name} {a} differs from {b}",
                    case["name"]
                );
            }
        }
    }
}

#[test]
/// A complete loop with stub collaborators reproduces DesignOptPy: the deduplicated initial
/// order, candidate selection, explorations, scores, observation counts, budget denials,
/// statuses, the selected observation, and the records. The objective is `(x - 0.3)^2` on
/// `[0, 1]`; one callback returns `c = 0.2 - x` and `h = max(0, x - 0.8)` with the default
/// tolerance. Tolerance: designs, indices, counts, statuses, and flags exactly; objective values,
/// explorations, and scores within `1e-15` relative.
///
/// Regression: the native port diverges from DesignOptPy in loop order, selection, counts,
/// statuses, or records.
fn deterministic_bayesian_loop_matches_the_reference_vectors() {
    let vector_file = reference_vector("G092-deterministic-loop.json");
    let common = &vector_file["common_inputs"];
    let bounds = DesignBox::new(vector(&common["lower"]), vector(&common["upper"])).unwrap();
    let supplied = matrix(&common["initial_design"], 1);
    let initial_sample = matrix(&common["initial_sample"], 1);
    for case in vector_file["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let inputs = &case["inputs"];
        let expected = &case["expected"];
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 0.3).powi(2)) };
        let mut residuals = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![0.2 - x[0]], array![(x[0] - 0.8).max(0.0)])
        };
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None).unwrap();
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        problem.constraints = Some(&mut constraints);

        let trial_batches: Vec<Array2<f64>> = inputs["trial_batches"]
            .as_array()
            .unwrap()
            .iter()
            .map(|batch| vector(batch).insert_axis(ndarray::Axis(1)))
            .collect();
        let mut next_batch = 0;
        let mut sampler = |_: &DesignBox,
                           count: usize,
                           _: &mut dyn RngCore,
                           phase: SamplingPhase|
         -> Result<Array2<f64>> {
            Ok(match phase {
                SamplingPhase::Initial => {
                    assert_eq!(count, initial_sample.nrows());
                    initial_sample.clone()
                }
                SamplingPhase::Trial => {
                    next_batch += 1;
                    trial_batches[next_batch - 1].clone()
                }
            })
        };
        let mut acquisition = |points: ArrayView2<'_, f64>,
                               _: &Rc<dyn SurrogateModel>,
                               _: f64,
                               _: f64|
         -> Result<Array1<f64>> {
            Ok(points
                .rows()
                .into_iter()
                .map(|row| 1.0 / (1.0 + 10.0 * (row[0] - 0.3).abs()))
                .collect())
        };
        let mut optimizer = |problem: &mut AcquisitionProblem<'_>| {
            Ok(AcquisitionOptimizerOutput::design_only(
                problem.start.to_owned(),
            ))
        };
        let mut trainer = |_: ArrayView2<'_, f64>,
                           _: ArrayView1<'_, f64>,
                           _: &BayesianOptions,
                           _: &BayesianFitContext<'_>|
         -> Result<Rc<dyn SurrogateModel>> { Ok(Rc::new(ZeroMeanModel)) };
        let mut plus_one = |_: f64, current: f64, _: usize| -> Result<f64> { Ok(current + 1.0) };
        let mut callbacks = BayesianCallbacks {
            sampling_function: Some(&mut sampler),
            acquisition_function: AcquisitionFunction::Custom(&mut acquisition),
            acquisition_optimizer: Some(&mut optimizer),
            model_trainer: Some(&mut trainer),
            exploration_update: match inputs["exploration_update"].as_str().unwrap() {
                "plus-one" => Some(&mut plus_one),
                _ => None,
            },
            ..BayesianCallbacks::default()
        };
        let options = BayesianOptions {
            max_iterations: inputs["max_iterations"].as_u64().unwrap() as usize,
            initial_evaluations: common["initial_evaluations"].as_u64().unwrap() as usize,
            trial_batch_size: common["trial_batch_size"].as_u64().unwrap() as usize,
            evaluate_from_batch: inputs["evaluate_from_batch"].as_u64().unwrap() as usize,
            initial_exploration: number(&common["initial_exploration"]),
            objective_threshold: number(&inputs["objective_threshold"]),
            allow_repeated_evaluations: inputs["allow_repeated_evaluations"].as_bool().unwrap(),
            max_evaluations: inputs["budget_total"].as_u64().map(|total| total as usize),
            ..BayesianOptions::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let result = bayesian_optimization_with_callbacks(
            &mut problem,
            Some(supplied.view()),
            &mut rng,
            &options,
            &mut callbacks,
        )
        .unwrap();

        assert_eq!(result.status.as_str(), expected["status"], "{name}");
        assert_eq!(
            result.solver_status.as_str(),
            expected["solver_status"],
            "{name}"
        );
        assert_eq!(result.success, expected["success"], "{name}");
        assert_eq!(
            result.useful_completion, expected["useful_completion"],
            "{name}"
        );
        assert_eq!(
            result.n_iterations as u64,
            expected["n_iterations"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            result.counts.objective as u64,
            expected["counts"]["objective"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            result.counts.constraints as u64,
            expected["counts"]["constraints"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            result.selected_observation_index.map(|index| index as u64),
            expected["selected_observation_index"].as_u64(),
            "{name}"
        );
        assert_eq!(result.point, vector(&expected["point"]), "{name}");
        assert_close(
            Array1::from_elem(1, result.objective_value.unwrap()).view(),
            &Array1::from_elem(1, number(&expected["objective_value"])),
            1e-15,
            0.0,
        );
        assert_eq!(result.feasible, expected["feasible"].as_bool(), "{name}");
        assert_eq!(
            result.evaluated_points,
            matrix(&expected["evaluated_points"], 1),
            "{name}"
        );
        assert_close(
            result.evaluated_objectives.view(),
            &vector(&expected["evaluated_objectives"]),
            1e-15,
            0.0,
        );
        let tolerances = result.constraint_tolerances.as_ref().unwrap();
        let observation_feasible: Vec<Value> = result
            .evaluated_constraints
            .iter()
            .map(|record| Value::Bool(record.feasible(tolerances).unwrap()))
            .collect();
        assert_eq!(
            Value::Array(observation_feasible),
            expected["observation_feasible"],
            "{name}"
        );
        let records = expected["history"]
            .as_array()
            .map_or(&[][..], Vec::as_slice);
        assert_eq!(result.history.len(), records.len(), "{name}");
        for (record, expected_record) in result.history.iter().zip(records) {
            assert_eq!(
                record.iteration as u64,
                expected_record["iteration"].as_u64().unwrap()
            );
            assert_close(
                Array1::from_elem(1, record.exploration).view(),
                &Array1::from_elem(1, number(&expected_record["exploration"])),
                1e-15,
                0.0,
            );
            assert_close(
                record.predicted_improvement.view(),
                &vector(&expected_record["predicted_improvement"]),
                1e-15,
                0.0,
            );
            assert_eq!(
                record.evaluated_points,
                matrix(&expected_record["evaluated_points"], 1),
                "{name}"
            );
            assert_eq!(
                record.evaluation_offset as u64,
                expected_record["evaluation_offset"].as_u64().unwrap()
            );
        }
    }
}

#[test]
/// Fixed-setting Gaussian-process predictions, the profile log marginal likelihood, and the
/// basis coefficients equal the DesignOptPy values for the five kernels with the constant basis,
/// the zero, linear, and quadratic bases, and a two-variable Matern 5/2 model with a linear basis.
/// Tolerance: `abs(a - b) <= 1e-12 + 1e-9 * abs(b)`.
///
/// Regression: a kernel or basis family gives another correlation, trend, coefficient, or
/// likelihood than DesignOptPy, or the zero basis centers the responses.
fn gaussian_process_families_match_the_reference_vectors() {
    let vector_file = reference_vector("G094-gaussian-process-families.json");
    for case in vector_file["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let width = case["training_points"][0].as_array().unwrap().len();
        let points = matrix(&case["training_points"], width);
        let values = vector(&case["training_values"]);
        let queries = matrix(&case["query_points"], width);
        let settings = &case["settings"];
        let settings = GaussianProcessSettings {
            length_scale: number(&settings["length_scale"]),
            signal_variance: number(&settings["signal_variance"]),
            noise: number(&settings["noise"]),
            kernel: GaussianKernel::from_name(settings["kernel"].as_str().unwrap()).unwrap(),
            basis: GaussianBasis::from_name(settings["basis"].as_str().unwrap()).unwrap(),
            rational_quadratic_alpha: optional_number(&settings["rational_quadratic_alpha"]),
        };
        let model = GaussianProcess::new(points.view(), values.view(), &settings).unwrap();
        let latent = model
            .predict(queries.view(), UncertaintyKind::Latent)
            .unwrap();
        let response = model
            .predict(queries.view(), UncertaintyKind::Response)
            .unwrap();
        let (relative, absolute) = (1e-9, 1e-12);
        assert_close(latent.mean(), &vector(&case["mean"]), relative, absolute);
        assert_close(response.mean(), &vector(&case["mean"]), relative, absolute);
        assert_close(
            latent.standard_deviation(),
            &vector(&case["latent_standard_deviation"]),
            relative,
            absolute,
        );
        assert_close(
            response.standard_deviation(),
            &vector(&case["response_standard_deviation"]),
            relative,
            absolute,
        );
        assert_close(
            Array1::from_elem(1, model.log_marginal_likelihood()).view(),
            &Array1::from_elem(1, number(&case["log_marginal_likelihood"])),
            relative,
            absolute,
        );
        assert_close(
            model.basis_coefficients(),
            &vector(&case["basis_coefficients"]),
            relative,
            absolute,
        );
        match optional_number(&case["constant_mean"]) {
            None => assert_eq!(model.constant_mean(), None, "{name}"),
            Some(expected) => assert_close(
                Array1::from_elem(1, model.constant_mean().unwrap()).view(),
                &Array1::from_elem(1, expected),
                relative,
                absolute,
            ),
        }
    }
}
