//! Fit context and warm starts of a caller-supplied model trainer of the native Bayesian optimization.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use designopt_core::{DesignBox, Result};
use designopt_point::bayesian::*;
use designopt_point::constrained::{ConstraintCallback, ConstraintResiduals, NonlinearConstraints};
use designopt_point::population::PopulationProblem;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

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

/// Run the fixture: minimize `(x - 0.5)^2` on `[0, 1]` with the residuals of `residuals`, the initial
/// designs `[0.45]` and `[0.55]`, three trial starts per iteration, the start-returning optimizer, two
/// iterations, tolerance 0, and the given options and trainer (`None`: the built-in fit).
fn fixture_run(
    residuals: &mut dyn ConstraintCallback,
    options: BayesianOptions,
    mut trainer: Option<&mut ModelTrainer<'_>>,
) -> BayesianOptimizationResult {
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok((x[0] - 0.5).powi(2)) };
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(residuals, None, None).unwrap();
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let options = BayesianOptions {
        initial_evaluations: 2,
        trial_batch_size: 3,
        max_iterations: 2,
        constraint_tolerance: Some(0.0),
        ..options
    };
    let mut sampler = fixture_sampler();
    let mut optimizer = return_start;
    // The callbacks share one lifetime, so a local closure forwards each fit to the caller's trainer.
    let built_in = trainer.is_none();
    let mut forward = |points: ArrayView2<'_, f64>,
                       values: ArrayView1<'_, f64>,
                       options: &BayesianOptions,
                       context: &BayesianFitContext<'_>|
     -> Result<Rc<dyn SurrogateModel>> {
        trainer.as_deref_mut().expect("a trainer is supplied")(points, values, options, context)
    };
    let mut callbacks = BayesianCallbacks {
        sampling_function: Some(&mut sampler),
        acquisition_optimizer: Some(&mut optimizer),
        model_trainer: if built_in { None } else { Some(&mut forward) },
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

/// Return the bits of the fitted length scale, signal variance, and noise of every model of the records:
/// the objective model and the inequality models of each record, in record order.
fn fitted_settings(result: &BayesianOptimizationResult) -> Vec<[u64; 3]> {
    let mut settings = Vec::new();
    for record in &result.history {
        let feasibility = record.previous_feasibility_model.as_ref().unwrap();
        let models = record
            .surrogate
            .iter()
            .chain(&feasibility.inequality_models);
        for model in models {
            let process = model.gaussian_process().unwrap();
            settings.push([
                process.length_scale().to_bits(),
                process.signal_variance().to_bits(),
                process.noise().to_bits(),
            ]);
        }
    }
    settings
}

/// A trainer that calls `fit_bayesian_model` with its previous model reproduces the built-in warm start.
///
/// Fixture: modeled feasibility on the ring constraint `0.04 - (x - 0.5)^2 <= 0`, warm starts, and the
/// same trial starts, so each run fits the objective and the inequality column several times (five fits).
/// The built-in fit calls `fit_bayesian_model` with the previous model of the same response. The trainer
/// receives that model in `BayesianFitContext::previous` and makes the same call, so the observations and
/// the fitted length scale, signal variance, and noise of every model are equal bit for bit. The same
/// trainer without warm starts fits other settings, so the fixture detects a lost warm start.
///
/// Regression: the trainer path loses the warm start, or the public fit differs from the built-in fit.
#[test]
fn trainer_that_calls_the_public_fit_reproduces_the_builtin_warm_start() {
    let mut ring = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![0.04 - (x[0] - 0.5).powi(2)], array![])
    };
    let options = |warm_start_hyperparameters: bool| BayesianOptions {
        modeled_feasibility: true,
        warm_start_hyperparameters,
        ..BayesianOptions::default()
    };
    let built_in = fixture_run(&mut ring, options(true), None);
    let [trained, cold] = [true, false].map(|warm| {
        let mut trainer = |points: ArrayView2<'_, f64>,
                           values: ArrayView1<'_, f64>,
                           options: &BayesianOptions,
                           context: &BayesianFitContext<'_>|
         -> Result<Rc<dyn SurrogateModel>> {
            let previous = context.previous.map(|model| model.as_ref());
            Ok(Rc::new(fit_bayesian_model(
                points, values, options, previous,
            )?))
        };
        fixture_run(&mut ring, options(warm), Some(&mut trainer))
    });
    assert_eq!(built_in.evaluated_points, trained.evaluated_points);
    assert_eq!(built_in.model_fits, 5);
    assert_eq!(trained.model_fits, 5);
    assert_eq!(fitted_settings(&built_in), fitted_settings(&trained));
    assert_ne!(fitted_settings(&trained), fitted_settings(&cold));
}

/// Each trainer call names its response and, with warm starts, receives the model of its previous fit.
///
/// Fixture: surrogate constraints with one inequality column (`0.04 - (x - 0.5)^2`) and one equality column
/// (`x - 0.2`), two iterations, and a trainer that returns a new nearest-neighbor model and records its
/// context. The run fits the objective, then in each iteration the inequality and the equality column, and
/// refits the objective after each batch: seven fits, named `("objective", None)`, `("inequality", Some(0))`,
/// and `("equality", Some(0))` by `kind_str` and `column`. With warm starts, the first fit of each response
/// receives `None`, and each later fit receives the model that the trainer returned at the previous fit of
/// the same response (the same allocation). Without warm starts, every fit receives `None`.
///
/// Regression: a wrong column identity, a previous model of another response, or a previous model without
/// the option.
#[test]
fn trainer_receives_the_response_and_its_previous_model() {
    type Call = (
        BayesianResponse,
        Option<Rc<dyn SurrogateModel>>,
        Rc<dyn SurrogateModel>,
    );
    for warm in [true, false] {
        let calls: RefCell<Vec<Call>> = RefCell::new(Vec::new());
        let mut trainer = |points: ArrayView2<'_, f64>,
                           values: ArrayView1<'_, f64>,
                           _: &BayesianOptions,
                           context: &BayesianFitContext<'_>|
         -> Result<Rc<dyn SurrogateModel>> {
            let model: Rc<dyn SurrogateModel> = Rc::new(NearestNeighbor {
                points: points.to_owned(),
                values: values.to_owned(),
            });
            calls.borrow_mut().push((
                context.response,
                context.previous.map(Rc::clone),
                Rc::clone(&model),
            ));
            Ok(model)
        };
        let mut residuals = |x: ArrayView1<'_, f64>| {
            ConstraintResiduals::new(array![0.04 - (x[0] - 0.5).powi(2)], array![x[0] - 0.2])
        };
        let options = BayesianOptions {
            use_surrogate_constraints: true,
            warm_start_hyperparameters: warm,
            ..BayesianOptions::default()
        };
        fixture_run(&mut residuals, options, Some(&mut trainer));

        let calls = calls.into_inner();
        let names: Vec<(&str, Option<usize>)> = calls
            .iter()
            .map(|(response, _, _)| (response.kind_str(), response.column()))
            .collect();
        let objective = ("objective", None);
        let inequality = ("inequality", Some(0));
        let equality = ("equality", Some(0));
        assert_eq!(
            names,
            [
                objective, inequality, equality, objective, inequality, equality, objective
            ]
        );
        for (index, (response, previous, _)) in calls.iter().enumerate() {
            let expected = calls[..index]
                .iter()
                .rev()
                .find(|(earlier, _, _)| earlier == response)
                .filter(|_| warm)
                .map(|(_, _, model)| model);
            match (previous, expected) {
                (None, None) => {}
                (Some(previous), Some(expected)) => assert!(Rc::ptr_eq(previous, expected)),
                _ => panic!("fit {index} (warm start {warm}) received the wrong previous model"),
            }
        }
    }
}
