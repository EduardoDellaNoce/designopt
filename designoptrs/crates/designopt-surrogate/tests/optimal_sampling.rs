//! Behavioral checks for multistart native sampling and truthful custom optimizer evidence.

use designopt_core::DesignBox;
use designopt_surrogate::*;
use ndarray::{Array2, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

struct UncertainModel {
    data: TrainingData,
    calls: Cell<usize>,
    rows: Cell<usize>,
    /// Declared mean equality. `predict` changes only the deviation, so `true` is a true claim.
    equal_means: bool,
}
impl UncertainModel {
    fn new() -> Self {
        let x = array![[0.0], [1.0]];
        Self {
            data: TrainingData::from_arrays(x.view(), x.view(), None).unwrap(),
            calls: Cell::new(0),
            rows: Cell::new(0),
            equal_means: true,
        }
    }
}
impl PredictionModel for UncertainModel {
    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Prediction> {
        let mut prediction = self.predict_latent(x)?;
        prediction.standard_deviation = prediction
            .standard_deviation
            .map(|sigma| sigma.mapv(|v| (v * v + 0.25).sqrt()));
        prediction.uncertainty_kind = Some(UncertaintyKind::Response);
        Ok(prediction)
    }
    fn predict_latent(&self, x: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.calls.set(self.calls.get() + 1);
        self.rows.set(self.rows.get() + x.nrows());
        let sigma = x.mapv(|v| 1.0 - (v - 0.8).powi(2));
        Prediction::new(x.to_owned(), Some(sigma), Some(UncertaintyKind::Latent))
    }
    fn latent_mean_equals_mean(&self) -> bool {
        self.equal_means
    }
}
impl TrainableModel for UncertainModel {
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView2<'_, f64>) -> Result<()> {
        self.data = TrainingData::from_arrays(x, y, None)?;
        Ok(())
    }
}
impl SurrogateModel for UncertainModel {
    fn training_data(&self) -> Option<&TrainingData> {
        Some(&self.data)
    }
}

#[test]
fn native_constrained_sampling_finds_a_closed_regional_maximum_and_counts_all_predictions() {
    let model = UncertainModel::new();
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let ledger = Array2::zeros((0, 1));
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: false,
        requested_count: 1,
    };
    let mut sampler = |_: &DesignBox, _: usize, _: &mut dyn RngCore| Ok(array![[0.1], [0.9]]);
    let mut callbacks = OptimalSamplingCallbacks {
        sampler: Some(&mut sampler),
        acquisition: None,
        optimizer: None,
    };
    let options = OptimalSamplingOptions {
        trial_count: 2,
        retain_candidates: true,
        ..Default::default()
    };
    let result = sample_exploration_optimal_acquisition(
        &request,
        &SamplingTarget {
            output: 0,
            lower: Some(0.2),
            upper: Some(0.4),
        },
        &options,
        Some(&mut callbacks),
        &mut ChaCha8Rng::seed_from_u64(3),
    )
    .unwrap();
    let point = result.selection.designs[[0, 0]];
    assert!((point - 0.4).abs() < 1e-4);
    assert!((0.2..=0.4).contains(&point));
    assert_eq!(result.is_in_requested_region.unwrap().to_vec(), vec![true]);
    assert_eq!(result.selection.used_region_fallback, Some(false));
    assert_eq!(result.diagnostics.predictor_calls, model.calls.get());
    assert_eq!(result.diagnostics.predictor_rows, model.rows.get());
    assert_eq!(result.diagnostics.optimizer_calls, 2);
    assert_eq!(result.diagnostics.combined_converged, Some(true));
    // The native optimizer reports acquisition and constraint rows. Each constraint request reuses the
    // prediction of the batch that the acquisition has just scored, so only half of them are model rows.
    assert_eq!(
        result.diagnostics.constraint_calls,
        result.diagnostics.acquisition_calls
    );
    assert_eq!(
        result.diagnostics.predictor_rows,
        result.diagnostics.reported_optimizer_rows.unwrap() / 2
            + result.diagnostics.novel_candidates
    );
}

/// A model that does not declare equal latent and ordinary means gets no mean reuse.
/// Regression protected: a custom model whose latent mean differs from its ordinary mean must have its
/// constraint predicted with the ordinary mean, so every reported optimizer row is a model row.
#[test]
fn constraint_reuses_acquisition_means_only_for_a_declared_equal_mean_model() {
    let model = UncertainModel {
        equal_means: false,
        ..UncertainModel::new()
    };
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let ledger = Array2::zeros((0, 1));
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: false,
        requested_count: 1,
    };
    let mut sampler = |_: &DesignBox, _: usize, _: &mut dyn RngCore| Ok(array![[0.1], [0.9]]);
    let mut callbacks = OptimalSamplingCallbacks {
        sampler: Some(&mut sampler),
        acquisition: None,
        optimizer: None,
    };
    let options = OptimalSamplingOptions {
        trial_count: 2,
        retain_candidates: true,
        ..Default::default()
    };
    let result = sample_exploration_optimal_acquisition(
        &request,
        &SamplingTarget {
            output: 0,
            lower: Some(0.2),
            upper: Some(0.4),
        },
        &options,
        Some(&mut callbacks),
        &mut ChaCha8Rng::seed_from_u64(3),
    )
    .unwrap();
    assert_eq!(result.diagnostics.predictor_rows, model.rows.get());
    assert_eq!(
        result.diagnostics.predictor_rows,
        result.diagnostics.reported_optimizer_rows.unwrap() + result.diagnostics.novel_candidates
    );
}

#[test]
fn coordinate_only_optimizer_keeps_unknown_convergence_and_uses_latent_selected_output() {
    let model = UncertainModel::new();
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let ledger = Array2::zeros((0, 1));
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: false,
        requested_count: 1,
    };
    let mut sampler = |_: &DesignBox, _: usize, _: &mut dyn RngCore| Ok(array![[0.5]]);
    let mut acquisition = |prediction: &Prediction, limits: &ResponseLimits, factor: f64| {
        assert_eq!(prediction.uncertainty_kind, Some(UncertaintyKind::Latent));
        assert_eq!(prediction.mean.ncols(), 1);
        assert!(factor.is_infinite());
        assert_eq!(limits.lower[0], f64::NEG_INFINITY);
        assert_eq!(limits.upper[0], f64::INFINITY);
        Ok(prediction
            .standard_deviation
            .as_ref()
            .unwrap()
            .column(0)
            .to_owned())
    };
    let mut optimizer = |problem: &mut SamplingAcquisitionProblem<'_>, _: &mut dyn RngCore| {
        let gain = problem
            .acquisition
            .evaluate(problem.start.insert_axis(ndarray::Axis(0)))?[0];
        Ok(SamplingOptimizationTrial::coordinates(
            problem.start.to_owned(),
            -gain,
        ))
    };
    let mut callbacks = OptimalSamplingCallbacks {
        sampler: Some(&mut sampler),
        acquisition: Some(&mut acquisition),
        optimizer: Some(&mut optimizer),
    };
    let options = OptimalSamplingOptions {
        trial_count: 1,
        ..Default::default()
    };
    let result = sample_exploration_optimal_acquisition(
        &request,
        &SamplingTarget {
            output: 0,
            lower: None,
            upper: Some(0.5),
        },
        &options,
        Some(&mut callbacks),
        &mut ChaCha8Rng::seed_from_u64(3),
    )
    .unwrap();
    assert_eq!(result.selection.designs, array![[0.5]]);
    assert_eq!(result.is_in_requested_region.unwrap().to_vec(), vec![false]);
    assert_eq!(result.selection.used_region_fallback, Some(true));
    assert_eq!(result.diagnostics.combined_converged, None);
    assert_eq!(result.diagnostics.reported_optimizer_iterations, None);
    assert_eq!(result.diagnostics.reported_optimizer_rows, None);
    assert_eq!(result.diagnostics.predictor_rows, 2);
    assert_eq!(result.diagnostics.constraint_calls, 0);
    assert_eq!(result.diagnostics.acquisition_calls, 1);
    assert!(result.selection.optimizer_result.is_none());
    let empty_region = sample_exploration_optimal_acquisition(
        &request,
        &SamplingTarget {
            output: 0,
            lower: None,
            upper: None,
        },
        &options,
        Some(&mut callbacks),
        &mut ChaCha8Rng::seed_from_u64(3),
    )
    .is_err();
    assert!(empty_region);
}

/// A one-sided boundary cannot outrank a strict exterior member, even with a better reported objective.
#[test]
fn optimized_exploration_ranks_strict_members_before_boundary_candidates() {
    let model = UncertainModel::new();
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let ledger = Array2::zeros((0, 1));
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: false,
        requested_count: 1,
    };
    for (lower, upper, boundary, member) in
        [(Some(0.25), None, 0.25, 0.1), (None, Some(0.75), 0.75, 0.9)]
    {
        let mut sampler =
            |_: &DesignBox, _: usize, _: &mut dyn RngCore| Ok(array![[boundary], [member]]);
        let mut optimizer = |problem: &mut SamplingAcquisitionProblem<'_>, _: &mut dyn RngCore| {
            Ok(SamplingOptimizationTrial::coordinates(
                problem.start.to_owned(),
                if problem.start[0] == boundary {
                    -1.0
                } else {
                    -0.5
                },
            ))
        };
        let mut callbacks = OptimalSamplingCallbacks {
            sampler: Some(&mut sampler),
            optimizer: Some(&mut optimizer),
            acquisition: None,
        };
        let options = OptimalSamplingOptions {
            trial_count: 2,
            ..Default::default()
        };
        let result = sample_exploration_optimal_acquisition(
            &request,
            &SamplingTarget {
                output: 0,
                lower,
                upper,
            },
            &options,
            Some(&mut callbacks),
            &mut ChaCha8Rng::seed_from_u64(0),
        )
        .unwrap();
        assert_eq!(result.selection.designs, array![[member]]);
        assert_eq!(result.is_in_requested_region.unwrap().to_vec(), vec![true]);
        assert_eq!(result.selection.used_region_fallback, Some(false));
    }
}

#[test]
fn known_refinements_fall_back_to_novel_starts_and_explicit_nonconvergence_can_error() {
    let model = UncertainModel::new();
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let ledger = array![[1.0]];
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: false,
        requested_count: 1,
    };
    let mut sampler = |_: &DesignBox, _: usize, _: &mut dyn RngCore| Ok(array![[0.2], [0.8]]);
    let mut optimizer = |problem: &mut SamplingAcquisitionProblem<'_>, _: &mut dyn RngCore| {
        let point = array![1.0];
        let gain = problem
            .acquisition
            .evaluate(point.view().insert_axis(ndarray::Axis(0)))?[0];
        Ok(SamplingOptimizationTrial::coordinates(point, -gain))
    };
    let mut callbacks = OptimalSamplingCallbacks {
        sampler: Some(&mut sampler),
        acquisition: None,
        optimizer: Some(&mut optimizer),
    };
    let options = OptimalSamplingOptions {
        trial_count: 2,
        exploration_factor: Some(f64::INFINITY),
        ..Default::default()
    };
    let result = sample_limit_optimal_acquisition(
        &request,
        &SamplingTarget {
            output: 0,
            lower: None,
            upper: Some(0.5),
        },
        &options,
        Some(&mut callbacks),
        &mut ChaCha8Rng::seed_from_u64(1),
    )
    .unwrap();
    assert_eq!(result.selection.designs, array![[0.8]]);
    assert_eq!(
        result.diagnostics.used_start_fallback.to_vec(),
        vec![true, true]
    );
    assert!(
        result
            .diagnostics
            .trial_results
            .iter()
            .all(|trial| trial.design == array![1.0])
    );
    assert_eq!(result.diagnostics.predictor_rows, 4);
    let mut unconverged = |problem: &mut SamplingAcquisitionProblem<'_>, _: &mut dyn RngCore| {
        let mut result = SamplingOptimizationTrial::coordinates(problem.start.to_owned(), -1.0);
        result.converged = Some(false);
        result.termination = Some("iteration_limit".into());
        Ok(result)
    };
    let mut callbacks = OptimalSamplingCallbacks {
        sampler: Some(&mut sampler),
        acquisition: None,
        optimizer: Some(&mut unconverged),
    };
    let error_options = OptimalSamplingOptions {
        nonconvergence: SamplingNonconvergence::Error,
        ..options
    };
    assert!(matches!(
        sample_limit_optimal_acquisition(
            &request,
            &SamplingTarget {
                output: 0,
                lower: None,
                upper: Some(0.5)
            },
            &error_options,
            Some(&mut callbacks),
            &mut ChaCha8Rng::seed_from_u64(1)
        ),
        Err(DesignOptError::Numerical(_))
    ));
}
