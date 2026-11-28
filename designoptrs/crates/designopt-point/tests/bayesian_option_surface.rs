//! Option surface, budget rules, and result signals of the native Bayesian optimization.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_point::OptimizationStatus;
use designopt_point::bayesian::*;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::PopulationProblem;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// A model whose prediction is the mean of its training responses at every design, with unit
/// deviation.
struct TrainingMean(f64);

impl SurrogateModel for TrainingMean {
    fn predict(
        &self,
        points: ArrayView2<'_, f64>,
        uncertainty_kind: UncertaintyKind,
    ) -> Result<GaussianProcessPrediction> {
        GaussianProcessPrediction::new(
            Array1::from_elem(points.nrows(), self.0),
            Array1::ones(points.nrows()),
            uncertainty_kind,
        )
    }
}

/// Fit a `TrainingMean` model to the training window.
fn training_mean(
    _: ArrayView2<'_, f64>,
    values: ArrayView1<'_, f64>,
    _: &BayesianOptions,
    _: &BayesianFitContext<'_>,
) -> Result<Rc<dyn SurrogateModel>> {
    Ok(Rc::new(TrainingMean(values.mean().unwrap())))
}

/// Return the start of the acquisition search as a design without evidence.
fn return_start(problem: &mut AcquisitionProblem<'_>) -> Result<AcquisitionOptimizerOutput> {
    Ok(AcquisitionOptimizerOutput::design_only(
        problem.start.to_owned(),
    ))
}

#[test]
/// The default SQP search records one output per trial start, with reported evidence and a
/// design whose clipped value is the candidate row. The initial design is sampled completely,
/// and the run records the generator before its first draw. With `retain_trial_points = false`,
/// no record keeps outputs or trial rows.
///
/// Regression: the per-start optimizer evidence of the default search is dropped or misaligned
/// with the starts, or an absent initial design is not sampled.
fn built_in_acquisition_search_reports_one_output_per_trial_start() {
    let bounds = DesignBox::new(array![-2.0], array![2.0]).unwrap();
    for retain_trial_points in [true, false] {
        let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 1.0).powi(2)) };
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        let options = BayesianOptions {
            initial_evaluations: 3,
            max_iterations: 2,
            trial_batch_size: 3,
            retain_trial_points,
            ..BayesianOptions::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let result = bayesian_optimization(&mut problem, None, &mut rng, &options).unwrap();
        assert_eq!(result.initial_points.as_ref().unwrap().nrows(), 3);
        assert_eq!(result.initial_rng_state, Some(ChaCha8Rng::seed_from_u64(7)));
        assert!(!result.history.is_empty());
        for record in &result.history {
            assert_eq!(record.predicted_improvement.len(), 3);
            if !retain_trial_points {
                assert!(record.acquisition_optimizer_outputs.is_empty());
                assert_eq!(record.trial_points.nrows(), 0);
                assert_eq!(record.candidate_points.nrows(), 0);
                continue;
            }
            assert_eq!(record.acquisition_optimizer_outputs.len(), 3);
            for (output, candidate) in record
                .acquisition_optimizer_outputs
                .iter()
                .zip(record.candidate_points.rows())
            {
                assert!(output.converged.is_some());
                assert!(
                    output
                        .termination
                        .as_ref()
                        .is_some_and(|text| !text.is_empty())
                );
                assert!(output.iterations.is_some());
                assert!(
                    output
                        .acquisition_evaluations
                        .is_some_and(|count| count >= 1)
                );
                assert!(output.negative_acquisition.is_some_and(f64::is_finite));
                assert_eq!(output.design.mapv(|x| x.clamp(-2.0, 2.0)).view(), candidate);
            }
        }
    }
}

#[test]
/// A direct acquisition constraint query reserves one constraint row. With 7 rows and an initial
/// batch of 6 rows, the first search exhausts the budget: the run ends with `MaxEvaluations`,
/// counts no iteration, keeps no record, and stays within the budget.
///
/// Regression: direct acquisition queries bypass the budget, or the interrupted iteration keeps
/// a record or counts.
fn direct_acquisition_constraints_consume_the_evaluation_budget() {
    let bounds = DesignBox::new(array![-2.0], array![2.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 1.0).powi(2)) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None).unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let options = BayesianOptions {
        initial_evaluations: 3,
        max_iterations: 2,
        trial_batch_size: 3,
        max_evaluations: Some(7),
        ..BayesianOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let result = bayesian_optimization(&mut problem, None, &mut rng, &options).unwrap();
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(result.n_iterations, 0);
    assert!(result.history.is_empty());
    assert!(result.counts.total() <= 7);
    assert_eq!(result.counts.objective, 3);
    assert!(!result.useful_completion);
    assert!(result.message.contains("during the acquisition search"));
}

#[test]
/// In surrogate mode the acquisition search predicts the residuals, so every constraint row
/// belongs to an observation.
///
/// Regression: the surrogate mode still queries the actual constraints during the search.
fn surrogate_constraints_query_no_constraint_rows_during_acquisition() {
    let bounds = DesignBox::new(array![-2.0], array![2.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 1.0).powi(2)) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None).unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let options = BayesianOptions {
        initial_evaluations: 3,
        max_iterations: 2,
        trial_batch_size: 3,
        use_surrogate_constraints: true,
        ..BayesianOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let result = bayesian_optimization(&mut problem, None, &mut rng, &options).unwrap();
    assert!(result.n_iterations >= 1);
    assert_eq!(result.counts.constraints, result.evaluated_points.nrows());
    assert_eq!(result.counts.objective, result.evaluated_points.nrows());
}

#[test]
/// Surrogate constraint means restrict the search, and actual residuals select the result: the
/// search sees the predicted residuals `c = -0.3625` and `h = -0.0625` (DesignOpt signs) at
/// `0.75`, evaluates `0.75`, and returns `0.5`, the only observation with `h = 0`. Tolerance of
/// the predicted residuals: `1e-12`.
///
/// Regression: predicted residuals decide feasibility, or the equality model does not reach the
/// search.
fn surrogate_constraints_gate_equality_on_actual_residuals() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 0.25).powi(2)) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.8], array![x[0] - 0.5]);
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None).unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let seen: RefCell<Vec<(ConstraintResiduals, ConstraintTolerances)>> = RefCell::new(Vec::new());
    let mut sampler = |_: &DesignBox,
                       count: usize,
                       _: &mut dyn RngCore,
                       _: SamplingPhase|
     -> Result<Array2<f64>> { Ok(Array2::from_elem((count, 1), 0.75)) };
    let mut optimizer =
        |problem: &mut AcquisitionProblem<'_>| -> Result<AcquisitionOptimizerOutput> {
            let start = problem.start.to_owned();
            let residuals = (problem.constraints.as_mut().unwrap())(start.view())?;
            seen.borrow_mut()
                .push((residuals, problem.constraint_tolerances.unwrap().clone()));
            Ok(AcquisitionOptimizerOutput::design_only(start))
        };
    let mut acquisition = |points: ArrayView2<'_, f64>,
                           _: &Rc<dyn SurrogateModel>,
                           _: f64,
                           _: f64|
     -> Result<Array1<f64>> { Ok(points.column(0).to_owned()) };
    let mut trainer = training_mean;
    let mut callbacks = BayesianCallbacks {
        sampling_function: Some(&mut sampler),
        acquisition_function: AcquisitionFunction::Custom(&mut acquisition),
        acquisition_optimizer: Some(&mut optimizer),
        model_trainer: Some(&mut trainer),
        ..BayesianCallbacks::default()
    };
    let options = BayesianOptions {
        initial_evaluations: 4,
        max_iterations: 1,
        trial_batch_size: 2,
        use_surrogate_constraints: true,
        constraint_tolerance: Some(1e-8),
        ..BayesianOptions::default()
    };
    let initial = array![[0.0], [0.25], [0.5], [1.0]];
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let result = bayesian_optimization_with_callbacks(
        &mut problem,
        Some(initial.view()),
        &mut rng,
        &options,
        &mut callbacks,
    )
    .unwrap();
    let seen = seen.into_inner();
    assert_eq!(seen.len(), 2);
    for (residuals, tolerances) in &seen {
        assert!((residuals.inequality[0] + 0.3625).abs() <= 1e-12);
        assert!((residuals.equality[0] + 0.0625).abs() <= 1e-12);
        assert_eq!(tolerances.inequality, array![1e-8]);
        assert_eq!(tolerances.equality, array![1e-8]);
    }
    assert_eq!(result.history[0].evaluated_points, array![[0.75]]);
    assert_eq!(result.point, array![0.5]);
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.counts.constraints, 5);
}

#[test]
/// The exploration update runs from the second iteration with the initial and current offsets
/// and the one-based iteration: `current + 0.1 * iteration` gives the explorations `[0.2, 0.4]`.
///
/// Regression: the update runs in the first iteration, or receives another iteration number.
fn exploration_update_starts_at_the_second_iteration() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 0.5).powi(2)) };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let batch = Cell::new(0);
    let mut sampler = |_: &DesignBox,
                       count: usize,
                       _: &mut dyn RngCore,
                       _: SamplingPhase|
     -> Result<Array2<f64>> {
        batch.set(batch.get() + 1);
        Ok(Array2::from_elem(
            (count, 1),
            if batch.get() == 1 { 0.1 } else { 0.6 },
        ))
    };
    let calls = RefCell::new(Vec::new());
    let mut update = |initial: f64, current: f64, iteration: usize| -> Result<f64> {
        calls.borrow_mut().push((initial, current, iteration));
        Ok(current + 0.1 * iteration as f64)
    };
    let mut optimizer = return_start;
    let mut trainer = training_mean;
    let mut callbacks = BayesianCallbacks {
        sampling_function: Some(&mut sampler),
        acquisition_optimizer: Some(&mut optimizer),
        exploration_update: Some(&mut update),
        model_trainer: Some(&mut trainer),
        ..BayesianCallbacks::default()
    };
    let options = BayesianOptions {
        initial_evaluations: 1,
        max_iterations: 2,
        trial_batch_size: 1,
        ..BayesianOptions::default()
    };
    let initial = array![[0.9]];
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let result = bayesian_optimization_with_callbacks(
        &mut problem,
        Some(initial.view()),
        &mut rng,
        &options,
        &mut callbacks,
    )
    .unwrap();
    let explorations: Vec<f64> = result
        .history
        .iter()
        .map(|record| record.exploration)
        .collect();
    assert_eq!(explorations.len(), 2);
    assert!((explorations[0] - 0.2).abs() <= 1e-15);
    assert!((explorations[1] - 0.4).abs() <= 1e-15);
    assert_eq!(calls.into_inner(), vec![(0.2, 0.2, 2)]);
}

#[test]
/// Each invalid control returns `InvalidInput` before any objective call; `history_limit = 0`
/// is valid and keeps no record. A fixed-setting `GaussianProcess::fit` checks the family before
/// its early return.
///
/// Regression: an invalid control is accepted or detected after callback work, or the early
/// return of a fixed-setting fit skips a family check.
fn bayesian_options_reject_invalid_controls() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let calls = Cell::new(0);
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        calls.set(calls.get() + 1);
        Ok(x[0])
    };
    let invalid = [
        BayesianOptions {
            initial_evaluations: 0,
            ..BayesianOptions::default()
        },
        BayesianOptions {
            trial_batch_size: 0,
            ..BayesianOptions::default()
        },
        BayesianOptions {
            evaluate_from_batch: 0,
            ..BayesianOptions::default()
        },
        BayesianOptions {
            history_stride: 0,
            ..BayesianOptions::default()
        },
        BayesianOptions {
            hyperparameter_max_iterations: 0,
            ..BayesianOptions::default()
        },
        BayesianOptions {
            acquisition_max_iterations: 0,
            ..BayesianOptions::default()
        },
        BayesianOptions {
            trial_batch_size: 2,
            evaluate_from_batch: 3,
            ..BayesianOptions::default()
        },
        BayesianOptions {
            max_training_samples: Some(0),
            ..BayesianOptions::default()
        },
        BayesianOptions {
            initial_exploration: -0.1,
            ..BayesianOptions::default()
        },
        BayesianOptions {
            initial_exploration: f64::INFINITY,
            ..BayesianOptions::default()
        },
        BayesianOptions {
            constraint_tolerance: Some(-1e-6),
            ..BayesianOptions::default()
        },
        BayesianOptions {
            noise: Some(-1.0),
            ..BayesianOptions::default()
        },
        BayesianOptions {
            noise_standard_deviation_lower_bound: Some(f64::NAN),
            ..BayesianOptions::default()
        },
        BayesianOptions {
            kernel_length_scale: Some(0.0),
            ..BayesianOptions::default()
        },
        BayesianOptions {
            signal_variance: Some(f64::INFINITY),
            ..BayesianOptions::default()
        },
        BayesianOptions {
            kernel: GaussianKernel::RationalQuadratic,
            rational_quadratic_alpha: Some(0.0),
            ..BayesianOptions::default()
        },
        BayesianOptions {
            rational_quadratic_alpha: Some(2.0),
            ..BayesianOptions::default()
        },
        BayesianOptions {
            objective_threshold: f64::NAN,
            ..BayesianOptions::default()
        },
    ];
    for options in &invalid {
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let result = bayesian_optimization(&mut problem, None, &mut rng, options);
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "{options:?}"
        );
    }
    assert_eq!(calls.get(), 0);

    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let mut trainer = training_mean;
    let mut optimizer = return_start;
    let mut callbacks = BayesianCallbacks {
        model_trainer: Some(&mut trainer),
        acquisition_optimizer: Some(&mut optimizer),
        ..BayesianCallbacks::default()
    };
    let options = BayesianOptions {
        initial_evaluations: 2,
        max_iterations: 2,
        trial_batch_size: 2,
        history_limit: Some(0),
        ..BayesianOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let result = bayesian_optimization_with_callbacks(
        &mut problem,
        None,
        &mut rng,
        &options,
        &mut callbacks,
    )
    .unwrap();
    assert!(result.history.is_empty());
    assert_eq!(result.n_iterations, 2);

    let fixed = GaussianProcess::fit(
        array![[0.0], [0.5], [1.0]].view(),
        array![0.0, 0.3, 1.0].view(),
        &GaussianProcessFitOptions {
            optimize_hyperparameters: false,
            rational_quadratic_alpha: Some(2.0),
            ..GaussianProcessFitOptions::default()
        },
    );
    assert!(matches!(fixed, Err(DesignOptError::InvalidInput(_))));
}

#[test]
/// A NaN source constraint tolerance returns `InvalidInput` before any draw, objective call, or
/// residual call. This also holds with `max_evaluations = Some(0)`, which would deny the
/// initial batch.
///
/// Regression: the entry points skip the check of the public `tolerances` field, so the NaN
/// tolerance reaches the callbacks, or a zero budget returns `MaxEvaluations` with it.
fn bayesian_optimization_rejects_invalid_constraint_tolerances_before_callbacks() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let objective_calls = Cell::new(0);
    let residual_calls = Cell::new(0);
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        objective_calls.set(objective_calls.get() + 1);
        Ok(x[0])
    };
    let mut residuals = |x: ArrayView1<'_, f64>| {
        residual_calls.set(residual_calls.get() + 1);
        ConstraintResiduals::new(array![x[0] - 0.5], array![])
    };
    for max_evaluations in [None, Some(0)] {
        let mut constraints = NonlinearConstraints::with_optional_tolerances(
            &mut residuals,
            Some(array![1e-6]),
            None,
        )
        .unwrap();
        constraints.tolerances.inequality[0] = f64::NAN;
        let mut problem = PopulationProblem::new(&mut objective, &bounds);
        problem.constraints = Some(&mut constraints);
        let options = BayesianOptions {
            initial_evaluations: 2,
            max_iterations: 1,
            max_evaluations,
            ..BayesianOptions::default()
        };
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let result = bayesian_optimization(&mut problem, None, &mut rng, &options);
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "{max_evaluations:?}"
        );
        assert_eq!(rng, ChaCha8Rng::seed_from_u64(1));
    }
    assert_eq!(objective_calls.get(), 0);
    assert_eq!(residual_calls.get(), 0);
}

#[test]
/// The rational quadratic keeps its true correlation for every finite positive shape: the
/// squared-exponential limit `exp(-0.125)` for the shape `1e308` (where `2 alpha` overflows), zero
/// for an infinite squared distance, and `q^(-alpha)` for the shape `1e-6` where
/// `q = (d^2 / 2) / alpha` overflows. One training row `x = 0`, `y = 2`, length scale 0.5, signal
/// variance 1, and noise `1e-12` give the latent deviation `sqrt(1 - rho^2 / (1 + 1e-12))` and the
/// mean 2. Tolerance: `1e-12` relative.
///
/// Regression: an overflow of `2 alpha` or of `q` gives a wrong deviation, or an infinite squared
/// distance gives NaN or a nonzero correlation.
fn rational_quadratic_correlation_keeps_its_limits_for_extreme_shapes() {
    let cases = [
        (1e308, 0.25, (-0.125_f64).exp()),
        (1e308, 1e200, 0.0),
        (1e-6, 5e151, 5e303_f64.powf(-1e-6) * 1e-6_f64.powf(1e-6)),
    ];
    for (shape, distance, correlation) in cases {
        let model = GaussianProcess::new(
            array![[0.0]].view(),
            array![2.0].view(),
            &GaussianProcessSettings {
                length_scale: 0.5,
                signal_variance: 1.0,
                noise: 1e-12,
                kernel: GaussianKernel::RationalQuadratic,
                rational_quadratic_alpha: Some(shape),
                ..GaussianProcessSettings::default()
            },
        )
        .unwrap();
        let prediction = model
            .predict(array![[distance]].view(), UncertaintyKind::Latent)
            .unwrap();
        let expected = (1.0 - correlation * correlation / (1.0 + 1e-12)).sqrt();
        let deviation = prediction.standard_deviation()[0];
        assert!(
            (deviation - expected).abs() <= 1e-12 * expected,
            "shape {shape}: {deviation} differs from {expected}"
        );
        assert!((prediction.mean()[0] - 2.0).abs() <= 1e-12 * 2.0);
    }
}

#[test]
/// Expected improvement is exactly zero where its two Gaussian terms cancel in the far tail. The
/// prediction has the mean 38.4 and the deviation 1, and the incumbent is 0 without exploration,
/// so the improvement is -38.4 and the standardized improvement is `z = -38.4`.
///
/// Regression: the terms `I Phi(z)` and `s phi(z)` cancel to the negative subnormal `-1.24e-322`,
/// so a run whose acquisition search meets such a candidate stops with an `Evaluation` error and
/// the Bayesian frame views reject the grid score.
fn expected_improvement_is_zero_where_its_far_tail_terms_cancel() {
    let points = Array2::zeros((1, 1));
    let scores = expected_improvement(points.view(), &TrainingMean(38.4), 0.0, 0.0).unwrap();
    assert_eq!(scores[0], 0.0, "expected improvement {:e}", scores[0]);
}

#[test]
/// A run whose bounds fix every variable completes: the only design is already observed, so the
/// run stops with `NoFeasibleStep` after one record with one output at the fixed design.
///
/// Regression: the default acquisition search returns an error when the bounds fix every
/// variable.
fn default_acquisition_search_completes_when_the_bounds_fix_every_variable() {
    let bounds = DesignBox::new(array![1.0], array![1.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 1.0).powi(2)) };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let options = BayesianOptions {
        initial_evaluations: 1,
        max_iterations: 1,
        trial_batch_size: 1,
        ..BayesianOptions::default()
    };
    let initial = array![[1.0]];
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let result =
        bayesian_optimization(&mut problem, Some(initial.view()), &mut rng, &options).unwrap();
    assert_eq!(result.status, OptimizationStatus::NoFeasibleStep);
    assert_eq!(result.n_iterations, 1);
    assert_eq!(result.history.len(), 1);
    let outputs = &result.history[0].acquisition_optimizer_outputs;
    assert_eq!(outputs.len(), 1);
    assert_eq!(outputs[0].design, array![1.0]);
}

#[test]
/// `constraint_violation` is the raw excess of the selected observation, without tolerances.
///
/// Two initial rows, no acquisition iteration, and no kept model. With the shared tolerance
/// `0.25`, the row `x = 0.5` is feasible (inequality `x - 0.3 = 0.2`, equality `x - 0.5 = 0`) and
/// the row `x = 0.1` is not (equality `-0.4`). The selected row `0.5` has the violation `0.2`
/// (tolerance `1e-12`), not zero. A problem without constraints reports `Some(0.0)`, and a denied
/// initial batch reports `None` together with `feasible`.
///
/// Regression: the violation applies the tolerance, reads another row than the verdict, or
/// reports a value without a verdict.
fn constraint_violation_reports_the_raw_excess_of_the_selected_observation() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let initial = array![[0.1], [0.5]];
    let options = BayesianOptions {
        initial_evaluations: 2,
        max_iterations: 0,
        retain_surrogates: false,
        constraint_tolerance: Some(0.25),
        ..BayesianOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(7);

    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(-x[0]) };
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.3], array![x[0] - 0.5]);
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None).unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let result =
        bayesian_optimization(&mut problem, Some(initial.view()), &mut rng, &options).unwrap();
    assert_eq!(result.point, array![0.5]);
    assert_eq!(result.feasible, Some(true));
    let violation = result.constraint_violation.unwrap();
    assert!((violation - 0.2).abs() <= 1e-12, "violation {violation}");

    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(-x[0]) };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let result =
        bayesian_optimization(&mut problem, Some(initial.view()), &mut rng, &options).unwrap();
    assert_eq!(result.feasible, Some(true));
    assert_eq!(result.constraint_violation, Some(0.0));

    let denied = BayesianOptions {
        max_evaluations: Some(0),
        ..options
    };
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(-x[0]) };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let result =
        bayesian_optimization(&mut problem, Some(initial.view()), &mut rng, &denied).unwrap();
    assert_eq!(result.feasible, None);
    assert_eq!(result.constraint_violation, None);
}

#[test]
/// A custom acquisition receives a shared handle to the model that its record keeps, and a kept
/// handle still predicts after the run. Fixture: the built-in fit of `(x - 0.3)^2` on `[0, 1]`,
/// three sampled initial rows, two iterations of two starts, the start as the design (so each
/// iteration scores its two candidates once), and a constant acquisition that keeps a clone of
/// every handle. Each kept handle is the `previous_surrogate` of its iteration (`Rc::ptr_eq`).
///
/// Regression: the acquisition receives a copy or another model than the record keeps, so an
/// interface binding cannot give the solver's fitted model to a host language.
fn custom_acquisition_receives_the_shared_model_of_its_record() {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 0.3).powi(2)) };
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    let kept: RefCell<Vec<Rc<dyn SurrogateModel>>> = RefCell::new(Vec::new());
    let mut acquisition = |points: ArrayView2<'_, f64>,
                           model: &Rc<dyn SurrogateModel>,
                           _: f64,
                           _: f64|
     -> Result<Array1<f64>> {
        kept.borrow_mut().push(Rc::clone(model));
        Ok(Array1::ones(points.nrows()))
    };
    let mut optimizer = return_start;
    let mut callbacks = BayesianCallbacks {
        acquisition_function: AcquisitionFunction::Custom(&mut acquisition),
        acquisition_optimizer: Some(&mut optimizer),
        ..BayesianCallbacks::default()
    };
    let options = BayesianOptions {
        initial_evaluations: 3,
        max_iterations: 2,
        trial_batch_size: 2,
        ..BayesianOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let result = bayesian_optimization_with_callbacks(
        &mut problem,
        None,
        &mut rng,
        &options,
        &mut callbacks,
    )
    .unwrap();
    assert_eq!(result.n_iterations, 2);
    let kept = kept.borrow();
    assert_eq!(kept.len(), 4);
    for (index, handle) in kept.iter().enumerate() {
        let previous = result.history[index / 2]
            .previous_surrogate
            .as_ref()
            .unwrap();
        assert!(Rc::ptr_eq(handle, previous));
    }
    let prediction = kept[0]
        .predict(array![[0.5]].view(), UncertaintyKind::Latent)
        .unwrap();
    assert!(prediction.mean()[0].is_finite());
}
