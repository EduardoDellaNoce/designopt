//! Lazy generation of direct-sampling batches.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::{Cell, RefCell};
use std::path::Path;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::*;
use ndarray::{Array2, ArrayView1, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

/// Read the DesignOptPy reference vector of the lazy sampling batches.
fn lazy_vector() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors/G096-lazy-sampling-batches.json");
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Read a JSON array of numbers.
fn numbers(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}

/// Read a JSON matrix with one array per row.
fn matrix(value: &Value) -> Array2<f64> {
    let rows: Vec<Vec<f64>> = value.as_array().unwrap().iter().map(numbers).collect();
    let width = rows.first().map_or(0, Vec::len);
    Array2::from_shape_fn((rows.len(), width), |(i, j)| rows[i][j])
}

#[test]
/// Lazy direct sampling asks the sampler only for the missing rows of each evaluated batch, as in the DesignOptPy reference.
fn lazy_domain_sampling_follows_the_reference_batches() {
    let vector = lazy_vector();
    let inputs = &vector["inputs"];
    let bounds = DesignBox::new(
        numbers(&inputs["lower"]).into(),
        numbers(&inputs["upper"]).into(),
    )
    .unwrap();
    let sampler_rows = numbers(&inputs["sampler_rows"]);
    for name in ["lazy", "eager"] {
        let expected = &vector["expected"][name];
        let requests = RefCell::new(Vec::new());
        let next = Cell::new(0usize);
        // The threshold stops the run in the second batch, so lazy sampling requests 3 and 4 rows, and eager sampling 9.
        let mut sampler =
            |_: &DesignBox, count: usize, _: &mut dyn RngCore| -> Result<Array2<f64>> {
                requests.borrow_mut().push(count);
                let start = next.get();
                next.set(start + count);
                Ok(Array2::from_shape_fn((count, 1), |(i, _)| {
                    sampler_rows[start + i]
                }))
            };
        let mut callbacks = PopulationCallbacks {
            sampling: Some(&mut sampler),
            ..PopulationCallbacks::default()
        };
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0] * x[0]) };
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        let options = BruteForceOptions {
            max_evaluations: inputs["max_evaluations"].as_u64().unwrap() as usize,
            batch_size: Some(inputs["batch_size"].as_u64().unwrap() as usize),
            objective_threshold: inputs["objective_threshold"].as_f64(),
            initial_designs: Some(matrix(&inputs["initial_design"])),
            lazy_sampling: inputs["cases"][name]["lazy_sampling"].as_bool().unwrap(),
            ..BruteForceOptions::default()
        };
        let result = brute_force_sampling_with_callbacks(
            &mut problem,
            None,
            &mut ChaCha8Rng::seed_from_u64(0),
            &options,
            &PopulationFeasibilityOptions::default(),
            &DirectSamplingOptions::default(),
            &mut callbacks,
            None,
        )
        .unwrap();
        let expected_requests: Vec<usize> = expected["sampler_requests"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as usize)
            .collect();
        assert_eq!(*requests.borrow(), expected_requests, "case {name}");
        let rows = result.final_population.as_ref().unwrap();
        let points = Array2::from_shape_fn((rows.len(), 1), |(i, j)| rows[i].point[j]);
        assert_eq!(points, matrix(&expected["evaluated_points"]), "case {name}");
        let objectives: Vec<f64> = rows.iter().map(|x| x.objective_value.unwrap()).collect();
        assert_eq!(objectives, numbers(&expected["evaluated_objectives"]));
        let point = result.point.clone().unwrap();
        assert_eq!(point.to_vec(), numbers(&expected["point"]));
        assert_eq!(point, rows[6].point, "the selected observation is row 6");
        assert_eq!(result.objective_value, expected["objective_value"].as_f64());
        assert_eq!(
            result.n_iterations as u64,
            expected["n_iterations"].as_u64().unwrap()
        );
        assert_eq!(result.status.as_str(), expected["status"].as_str().unwrap());
    }
}

#[test]
/// The default uniform sampler gives the same rows in lazy batches as in one eager call.
fn lazy_uniform_sampling_evaluates_the_eager_rows() {
    let bounds = DesignBox::new(array![-1.0, 0.0], array![1.0, 5.0]).unwrap();
    let mut runs = Vec::new();
    for lazy_sampling in [false, true] {
        let mut objective =
            |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0] * x[0] + x[1] * x[1]) };
        let result = brute_force_sampling(
            &mut objective,
            &bounds,
            None,
            &mut ChaCha8Rng::seed_from_u64(3),
            &BruteForceOptions {
                max_evaluations: 10,
                batch_size: Some(4),
                lazy_sampling,
                ..BruteForceOptions::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(result.n_iterations, 3);
        runs.push(result);
    }
    let eager = runs[0].final_population.as_ref().unwrap();
    let lazy = runs[1].final_population.as_ref().unwrap();
    assert_eq!(eager.points.nrows(), 10);
    assert_eq!(eager.points, lazy.points);
    assert_eq!(eager.objectives, lazy.objectives);
    assert_eq!(
        runs[0].planned_initial_population,
        runs[1].planned_initial_population
    );
}

#[test]
/// Lazy sampling with explicit points is an input error before any callback, in the plain and the domain route.
fn lazy_sampling_rejects_explicit_points() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let calls = Cell::new(0usize);
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        calls.set(calls.get() + 1);
        Ok(x[0])
    };
    let options = BruteForceOptions {
        lazy_sampling: true,
        ..BruteForceOptions::default()
    };
    let points = array![[0.25], [0.5]];
    let message = "lazy_sampling applies to generated rows; explicit points supply every row";
    let plain = brute_force_sampling(
        &mut objective,
        &bounds,
        Some(points.view()),
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        None,
    );
    assert!(matches!(&plain, Err(DesignOptError::InvalidInput(m)) if m == message));
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let domain = brute_force_sampling_with_domain(
        &mut problem,
        Some(points.view()),
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        &PopulationFeasibilityOptions::default(),
        None,
    );
    assert!(matches!(&domain, Err(DesignOptError::InvalidInput(m)) if m == message));
    assert_eq!(calls.get(), 0);
}

#[test]
/// A lazy batch that the budget denies is not generated, except under `reuse_equal_designs`, which reserves its rows first.
fn lazy_sampling_draws_no_denied_batch() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    for reuse_equal_designs in [false, true] {
        let requests = Cell::new(0usize);
        let mut sampler =
            |_: &DesignBox, count: usize, _: &mut dyn RngCore| -> Result<Array2<f64>> {
                requests.set(requests.get() + 1);
                Ok(Array2::from_shape_fn((count, 1), |(i, _)| {
                    0.5 + 0.1 * i as f64
                }))
            };
        let mut callbacks = PopulationCallbacks {
            sampling: Some(&mut sampler),
            ..PopulationCallbacks::default()
        };
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 2.0], array![]);
        let mut constraints = NonlinearConstraints::new(
            &mut residuals,
            ConstraintTolerances::uniform(1, 0, 0.0).unwrap(),
        )
        .unwrap();
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        problem.constraints = Some(&mut constraints);
        let result = brute_force_sampling_with_callbacks(
            &mut problem,
            None,
            &mut ChaCha8Rng::seed_from_u64(0),
            &BruteForceOptions {
                // Each design costs two rows, so a budget of 4 rows denies the first batch after the initial design.
                max_evaluations: 4,
                batch_size: Some(4),
                initial_designs: Some(array![[0.25]]),
                lazy_sampling: true,
                ..BruteForceOptions::default()
            },
            &PopulationFeasibilityOptions {
                reuse_equal_designs,
                ..PopulationFeasibilityOptions::default()
            },
            &DirectSamplingOptions::default(),
            &mut callbacks,
            None,
        )
        .unwrap();
        assert_eq!(
            result.solver_status,
            FeasiblePopulationStop::MaxTotalEvaluations
        );
        assert_eq!(result.counts.objective, 0);
        assert_eq!(requests.get(), usize::from(reuse_equal_designs));
        let plan = result.planned_initial_population.unwrap();
        assert_eq!(plan.nrows(), if reuse_equal_designs { 4 } else { 1 });
        assert_eq!(result.point.unwrap(), array![0.25]);
    }
}
