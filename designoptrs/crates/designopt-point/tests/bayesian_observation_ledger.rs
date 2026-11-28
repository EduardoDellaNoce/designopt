//! Observation identity, training windows, lazy fits, stop priority, and the final qualification of the native
//! Bayesian optimization.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_point::OptimizationStatus;
use designopt_point::bayesian::*;
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::population::PopulationProblem;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// A model with zero mean and unit deviation at every design.
struct ConstantPredictor;

impl SurrogateModel for ConstantPredictor {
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

/// Return the start of the acquisition search without calling the score.
fn return_start(problem: &mut AcquisitionProblem<'_>) -> Result<AcquisitionOptimizerOutput> {
    Ok(AcquisitionOptimizerOutput::design_only(
        problem.start.to_owned(),
    ))
}

/// Newest-row model windows keep every older observation for the incumbent and the novelty test.
///
/// Fixture: the objective `x` on `[0, 1]`, the initial designs `[0, 0.5, 1]`, two iterations with one trial
/// start each, the start-returning optimizer, `max_training_samples = 2`, and a trainer that records its
/// window. Expected: five observations and five objective rows, the incumbent `[0]` (outside the
/// last window), three fits whose windows are the two newest observations at the time of each fit, and
/// `training_sample_count == Some(2)`.
///
/// Regression: the training window truncates the observation ledger, or the incumbent comes from the window.
#[test]
fn training_windows_do_not_truncate_the_observation_ledger() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let windows = RefCell::new(Vec::new());
    let mut trainer = |points: ArrayView2<'_, f64>,
                       _: ArrayView1<'_, f64>,
                       _: &BayesianOptions,
                       _: &BayesianFitContext<'_>|
     -> Result<Rc<dyn SurrogateModel>> {
        windows.borrow_mut().push(points.to_owned());
        Ok(Rc::new(ConstantPredictor))
    };
    let mut optimizer = return_start;
    let mut callbacks = BayesianCallbacks {
        acquisition_optimizer: Some(&mut optimizer),
        model_trainer: Some(&mut trainer),
        ..BayesianCallbacks::default()
    };
    let options = BayesianOptions {
        initial_evaluations: 3,
        max_iterations: 2,
        trial_batch_size: 1,
        max_training_samples: Some(2),
        ..BayesianOptions::default()
    };
    let result = bayesian_optimization_with_callbacks(
        &mut problem,
        Some(array![[0.0], [0.5], [1.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(19),
        &options,
        &mut callbacks,
    )
    .unwrap();
    assert_eq!(result.n_iterations, 2);
    assert_eq!(result.evaluated_points.nrows(), 5);
    assert_eq!(result.counts.objective, 5);
    assert_eq!(result.point, array![0.0]);
    assert_eq!(result.training_sample_count, Some(2));
    let windows = windows.into_inner();
    assert_eq!(windows.len(), 3);
    assert_eq!(result.model_fits, 3);
    for (fit, window) in windows.iter().enumerate() {
        assert_eq!(window.nrows(), 2);
        for row in 0..2 {
            assert_eq!(window.row(row), result.evaluated_points.row(fit + row + 1));
        }
    }
}

/// A run without iterations and without kept models fits no model, and removes exact initial repeats first.
///
/// Fixture: the initial designs `[0.5, 0, 0.5]`, zero iterations, `retain_surrogates` false, and a trainer
/// that panics. Expected: the sorted unique initial rows `[0, 0.5]`, two objective rows, no fit, and no model.
///
/// Regression: an observation-only run calls the trainer, or evaluates a repeated initial row.
#[test]
fn lazy_zero_iteration_runs_skip_the_trainer() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(x[0]) };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let mut trainer = |_: ArrayView2<'_, f64>,
                       _: ArrayView1<'_, f64>,
                       _: &BayesianOptions,
                       _: &BayesianFitContext<'_>|
     -> Result<Rc<dyn SurrogateModel>> {
        panic!("an observation-only run fitted a model")
    };
    let mut callbacks = BayesianCallbacks {
        model_trainer: Some(&mut trainer),
        ..BayesianCallbacks::default()
    };
    let options = BayesianOptions {
        initial_evaluations: 3,
        max_iterations: 0,
        retain_surrogates: false,
        ..BayesianOptions::default()
    };
    let result = bayesian_optimization_with_callbacks(
        &mut problem,
        Some(array![[0.5], [0.0], [0.5]].view()),
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        &mut callbacks,
    )
    .unwrap();
    assert_eq!(result.initial_points, Some(array![[0.0], [0.5]]));
    assert_eq!(result.counts.objective, 2);
    assert_eq!(result.model_fits, 0);
    assert!(result.surrogate.is_none());
    assert_eq!(result.training_sample_count, None);
}

/// An iteration without a new design keeps its record, and its stop request keeps priority over a fresh
/// observation that reaches the threshold.
///
/// Fixture: the fixed box `[0, 0]`, the initial design `[0]`, one trial start, an objective that returns `2`
/// and then `0.5`, the threshold `1`, `reevaluate_final_candidate`, and a stop callback that always stops.
/// Expected: one record without evaluated rows, one counted iteration, status `Stopped`, the fresh observation
/// selected (`selected_observation_index == Some(1)`, objective `0.5`), and no success.
///
/// Regression: the empty iteration is not recorded, or a fresh threshold hit replaces the stop status.
#[test]
fn empty_iteration_stop_request_keeps_priority_over_a_fresh_threshold_hit() {
    let bounds = DesignBox::new(array![0.0], array![0.0]).unwrap();
    let calls = Cell::new(0);
    let mut objective = |_: ArrayView1<'_, f64>| -> Result<f64> {
        calls.set(calls.get() + 1);
        Ok(if calls.get() == 1 { 2.0 } else { 0.5 })
    };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let records = Cell::new(0);
    let mut stop = |record: &BayesianIteration| {
        records.set(records.get() + 1);
        assert_eq!(record.evaluated_points.nrows(), 0);
        true
    };
    let mut trainer = |_: ArrayView2<'_, f64>,
                       _: ArrayView1<'_, f64>,
                       _: &BayesianOptions,
                       _: &BayesianFitContext<'_>|
     -> Result<Rc<dyn SurrogateModel>> { Ok(Rc::new(ConstantPredictor)) };
    let mut optimizer = return_start;
    let mut callbacks = BayesianCallbacks {
        acquisition_optimizer: Some(&mut optimizer),
        model_trainer: Some(&mut trainer),
        stop_callback: Some(&mut stop),
        ..BayesianCallbacks::default()
    };
    let options = BayesianOptions {
        initial_evaluations: 1,
        max_iterations: 2,
        trial_batch_size: 1,
        retain_surrogates: false,
        objective_threshold: 1.0,
        reevaluate_final_candidate: true,
        ..BayesianOptions::default()
    };
    let result = bayesian_optimization_with_callbacks(
        &mut problem,
        Some(array![[0.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(1),
        &options,
        &mut callbacks,
    )
    .unwrap();
    assert_eq!(records.get(), 1);
    assert_eq!(result.n_iterations, 1);
    assert_eq!(result.history.len(), 1);
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.final_reevaluated, Some(true));
    assert_eq!(result.selected_observation_index, Some(1));
    assert_eq!(result.evaluated_objectives[1], 0.5);
    assert!(!result.success);
}

/// A fresh final observation can withdraw an earlier threshold success, and a denied fresh observation gives
/// no final verdict.
///
/// Fixture: one initial design `[0.5]` with objective `1` and residual `-1`, zero iterations, the threshold
/// `1.5`, `reevaluate_final_candidate`, and a fresh observation of: objective `2` and residual `-1` (status
/// `FinalObjectiveThresholdFailed`, feasible); objective `1` and residual `1` (status `FinalFeasibilityFailed`,
/// infeasible); or any values with `max_evaluations = 2`, which denies the fresh objective row (status
/// `MaxEvaluations`, feasibility unavailable). No run is a success.
///
/// Regression: a fresh observation that fails the threshold or the constraint keeps the success, or a denied
/// fresh observation still claims a verdict.
#[test]
fn fresh_final_observation_controls_the_returned_threshold_verdict() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    for (fresh, budget, expected, feasible) in [
        (
            [2.0, -1.0],
            4,
            OptimizationStatus::FinalObjectiveThresholdFailed,
            Some(true),
        ),
        (
            [1.0, 1.0],
            4,
            OptimizationStatus::FinalFeasibilityFailed,
            Some(false),
        ),
        ([1.0, -1.0], 2, OptimizationStatus::MaxEvaluations, None),
    ] {
        let objective_calls = Cell::new(0);
        let constraint_calls = Cell::new(0);
        let mut objective = |_: ArrayView1<'_, f64>| -> Result<f64> {
            objective_calls.set(objective_calls.get() + 1);
            Ok(if objective_calls.get() == 1 {
                1.0
            } else {
                fresh[0]
            })
        };
        let mut residuals = |_: ArrayView1<'_, f64>| {
            constraint_calls.set(constraint_calls.get() + 1);
            let value = if constraint_calls.get() == 1 {
                -1.0
            } else {
                fresh[1]
            };
            ConstraintResiduals::new(array![value], array![])
        };
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None).unwrap();
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        problem.constraints = Some(&mut constraints);
        let options = BayesianOptions {
            initial_evaluations: 1,
            max_iterations: 0,
            retain_surrogates: false,
            objective_threshold: 1.5,
            reevaluate_final_candidate: true,
            max_evaluations: Some(budget),
            ..BayesianOptions::default()
        };
        let result = bayesian_optimization(
            &mut problem,
            Some(array![[0.5]].view()),
            &mut ChaCha8Rng::seed_from_u64(1),
            &options,
        )
        .unwrap();
        assert_eq!(result.status, expected);
        assert_eq!(
            result.solver_status,
            if budget == 4 {
                expected
            } else {
                OptimizationStatus::ObjectiveThreshold
            }
        );
        assert_eq!(result.feasible, feasible);
        assert_eq!(result.counts.total(), budget);
        assert_eq!(result.final_reevaluated, Some(budget == 4));
        assert_eq!(result.selected_observation_index, Some(budget / 2 - 1));
        assert!(!result.success);
    }
}

/// An empty initial design of the region width samples every initial row; an empty design of another width
/// is an input error before any callback.
///
/// Fixture: the objective `x` on `[0, 1]` with `initial_evaluations = 3` and zero iterations. A `(0, 1)` design
/// gives three sampled rows inside the box and three objective rows; a `(0, 2)` design gives `InvalidInput`
/// without an objective call.
///
/// Regression: an empty initial design is rejected or under-sampled, or a design of the wrong width is accepted.
#[test]
fn empty_initial_designs_sample_every_row_and_need_the_region_width() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let options = BayesianOptions {
        initial_evaluations: 3,
        max_iterations: 0,
        ..BayesianOptions::default()
    };
    for width in [1, 2] {
        let calls = Cell::new(0);
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
            calls.set(calls.get() + 1);
            Ok(x[0])
        };
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        let empty = Array2::<f64>::zeros((0, width));
        let result = bayesian_optimization(
            &mut problem,
            Some(empty.view()),
            &mut ChaCha8Rng::seed_from_u64(1),
            &options,
        );
        if width == 1 {
            let result = result.unwrap();
            let initial = result.initial_points.unwrap();
            assert_eq!(initial.nrows(), 3);
            assert!(initial.iter().all(|value| (0.0..=1.0).contains(value)));
            assert_eq!(calls.get(), 3);
        } else {
            assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
            assert_eq!(calls.get(), 0);
        }
    }
}
