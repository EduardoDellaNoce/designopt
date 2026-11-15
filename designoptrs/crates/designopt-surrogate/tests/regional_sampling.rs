//! Behavioral checks for native two-ray boundary sampling and regional chord exploration.

use designopt_core::DesignBox;
use designopt_surrogate::*;
use ndarray::{Array2, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

/// Return a fitted exact coordinate response with retained training rows and externally visible prediction work.
struct CoordinateModel {
    data: TrainingData,
    calls: Cell<usize>,
    rows: Cell<usize>,
    extreme_response: bool,
}

impl CoordinateModel {
    fn new(points: &[f64]) -> Self {
        let x = Array2::from_shape_fn((points.len(), 1), |(i, _)| points[i]);
        Self {
            data: TrainingData::from_arrays(x.view(), x.view(), None).unwrap(),
            calls: Cell::new(0),
            rows: Cell::new(0),
            extreme_response: false,
        }
    }
}
impl PredictionModel for CoordinateModel {
    fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Prediction> {
        self.calls.set(self.calls.get() + 1);
        self.rows.set(self.rows.get() + x.nrows());
        let mean = if self.extreme_response {
            x.mapv(|value| -1e308 - 2e307 * value)
        } else {
            x.to_owned()
        };
        Prediction::new(mean, None, None)
    }
}
impl TrainableModel for CoordinateModel {
    fn fit(&mut self, x: ArrayView2<'_, f64>, y: ArrayView2<'_, f64>) -> Result<()> {
        self.data = TrainingData::from_arrays(x, y, None)?;
        Ok(())
    }
}
impl SurrogateModel for CoordinateModel {
    fn training_data(&self) -> Option<&TrainingData> {
        Some(&self.data)
    }
}

/// Protects the actual work counts: two rays from one start row predict that start once for both directions.
/// The rays use one training row, or two training rows with equal coordinates (two different start indices).
/// The shared start query is the first positive history entry, and the traced rows add up to the reported rows.
#[test]
fn limit_rays_find_bounded_crossings_and_count_actual_predictor_rows() {
    // The second and the fourth training rows are the two in-target starts. Both lie at 0.5.
    for start_indices in [vec![0, 0], vec![0, 1]] {
        let model = CoordinateModel::new(&[0.0, 0.5, 1.0, 0.5]);
        let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
        let ledger = Array2::zeros((0, 1));
        let request = CandidateRequest {
            model: &model,
            bounds: &bounds,
            evaluation_ledger: ledger.view(),
            allow_repeated_evaluations: false,
            requested_count: 1,
        };
        let mut first = |_: usize, _: usize, _: &mut dyn RngCore| Ok(start_indices.clone());
        let mut directions = |count: usize, dimension: usize, _: &mut dyn RngCore| {
            Ok(Array2::from_elem((count, dimension), 1e308))
        };
        let mut callbacks = RaySamplingCallbacks {
            start_selector: Some(&mut first),
            direction_sampler: Some(&mut directions),
        };
        let options = LineSearchSamplingOptions {
            maximum_line_search_iterations: 15,
            retain_rays: true,
            retain_history: true,
            retain_candidates: true,
            ..Default::default()
        };
        let result = sample_limit_line_search(
            &request,
            &SamplingTarget {
                output: 0,
                lower: Some(0.25),
                upper: Some(0.75),
            },
            2,
            &options,
            Some(&mut callbacks),
            &mut ChaCha8Rng::seed_from_u64(7),
        )
        .unwrap();
        let x = result.selection.designs[[0, 0]];
        assert!((x - 0.25).abs().min((x - 0.75).abs()) < 1e-4);
        assert!((0.25..=0.75).contains(&x));
        assert_eq!(result.diagnostics.predictor_calls, model.calls.get());
        assert_eq!(result.diagnostics.predictor_rows, model.rows.get());
        let rays = result.diagnostics.rays.unwrap();
        let positive = rays.positive.history.unwrap();
        let negative = rays.negative.history.unwrap();
        assert_eq!(positive[0].phase, SamplingRayPhase::Initial);
        assert_eq!(positive[0].ray_indices, vec![0], "{start_indices:?}");
        assert!(
            positive[1..]
                .iter()
                .chain(negative.iter())
                .all(|item| item.phase != SamplingRayPhase::Initial)
        );
        assert_eq!(rays.negative.initial_membership.len(), 2);
        let traced_rows: usize = positive
            .iter()
            .chain(negative.iter())
            .map(|item| item.designs.nrows())
            .sum();
        assert_eq!(
            result.diagnostics.predictor_rows,
            traced_rows + result.diagnostics.novel_candidates
        );
        assert!(result.selection.acquisition.is_none());
        assert!(result.selection.used_region_fallback.is_none());
        assert!(result.is_in_requested_region.is_none());
    }
}

/// Protects the decided default ray counts: an omitted count requests `default_ray_count` rays from the start
/// selector, and the whole call predicts at most one default random pool of rows.
#[test]
fn omitted_ray_counts_use_the_prediction_budget_defaults() {
    let model = CoordinateModel::new(&[0.0, 0.5, 1.0]);
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let ledger = Array2::zeros((0, 1));
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: false,
        requested_count: 1,
    };
    let target = SamplingTarget {
        output: 0,
        lower: Some(0.25),
        upper: Some(0.75),
    };
    for (mode, expected) in [
        (RegionalSamplingMode::Limit, 11_764),
        (RegionalSamplingMode::Exploration, 11_904),
    ] {
        let requested = Cell::new(0);
        let mut first = |_: usize, count: usize, _: &mut dyn RngCore| {
            requested.set(count);
            Ok(vec![0; count])
        };
        let mut callbacks = RaySamplingCallbacks {
            start_selector: Some(&mut first),
            direction_sampler: None,
        };
        let options = LineSearchSamplingOptions::default();
        let rng = &mut ChaCha8Rng::seed_from_u64(2);
        let result = match mode {
            RegionalSamplingMode::Limit => sample_limit_line_search(
                &request,
                &target,
                None,
                &options,
                Some(&mut callbacks),
                rng,
            ),
            RegionalSamplingMode::Exploration => sample_exploration_line_search(
                &request,
                &target,
                None,
                &options,
                Some(&mut callbacks),
                rng,
            ),
        }
        .unwrap();
        assert_eq!(requested.get(), expected);
        assert_eq!(default_ray_count(1, mode).unwrap(), expected);
        assert!(result.diagnostics.predictor_rows <= default_candidate_count(1).unwrap());
    }
}

#[test]
fn exploration_chords_cover_intervals_and_both_strict_exteriors() {
    let model = CoordinateModel::new(&[0.0, 0.5, 1.0]);
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let ledger = Array2::zeros((0, 1));
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: false,
        requested_count: 1,
    };
    for (lower, upper) in [
        (Some(0.25), Some(0.75)),
        (None, Some(0.75)),
        (Some(0.25), None),
    ] {
        let mut first = |_: usize, count: usize, _: &mut dyn RngCore| Ok(vec![0; count]);
        let mut direction = |count: usize, dimension: usize, _: &mut dyn RngCore| {
            Ok(Array2::ones((count, dimension)))
        };
        let mut callbacks = RaySamplingCallbacks {
            start_selector: Some(&mut first),
            direction_sampler: Some(&mut direction),
        };
        let result = sample_exploration_line_search(
            &request,
            &SamplingTarget {
                output: 0,
                lower,
                upper,
            },
            3,
            &LineSearchSamplingOptions::default(),
            Some(&mut callbacks),
            &mut ChaCha8Rng::seed_from_u64(13),
        )
        .unwrap();
        let x = result.selection.designs[[0, 0]];
        assert!(match (lower, upper) {
            (Some(lo), Some(hi)) => x >= lo && x <= hi,
            (None, Some(hi)) => x > hi,
            (Some(lo), None) => x < lo,
            _ => false,
        });
        assert_eq!(result.is_in_requested_region.unwrap().to_vec(), vec![true]);
        assert_eq!(result.selection.used_region_fallback, Some(false));
    }
}

#[test]
fn narrowed_domains_preserve_training_and_fallbacks_remain_explicit() {
    let model = CoordinateModel::new(&[0.0, 1.0]);
    let bounds = DesignBox::new(array![0.25], array![0.75]).unwrap();
    let ledger = Array2::zeros((0, 1));
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: false,
        requested_count: 1,
    };
    let mut first = |_: usize, count: usize, _: &mut dyn RngCore| Ok(vec![0; count]);
    let mut direction =
        |count: usize, dimension: usize, _: &mut dyn RngCore| Ok(Array2::ones((count, dimension)));
    let mut callbacks = RaySamplingCallbacks {
        start_selector: Some(&mut first),
        direction_sampler: Some(&mut direction),
    };
    let result = sample_limit_line_search(
        &request,
        &SamplingTarget {
            output: 0,
            lower: None,
            upper: Some(0.5),
        },
        1,
        &LineSearchSamplingOptions::default(),
        Some(&mut callbacks),
        &mut ChaCha8Rng::seed_from_u64(1),
    )
    .unwrap();
    assert!((result.selection.designs[[0, 0]] - 0.5).abs() < 1e-5);
    assert_eq!(model.data.samples, array![[0.0], [1.0]]);
    let fallback = sample_exploration_line_search(
        &request,
        &SamplingTarget {
            output: 0,
            lower: Some(2.0),
            upper: Some(3.0),
        },
        4,
        &LineSearchSamplingOptions::default(),
        None,
        &mut ChaCha8Rng::seed_from_u64(1),
    )
    .unwrap();
    assert_eq!(
        fallback.is_in_requested_region.unwrap().to_vec(),
        vec![false]
    );
    assert_eq!(fallback.selection.used_region_fallback, Some(true));
    assert!(fallback.diagnostics.used_all_training_starts);
    let unit = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let unit_request = CandidateRequest {
        bounds: &unit,
        ..request
    };
    let coarse = LineSearchSamplingOptions {
        maximum_line_search_iterations: 1,
        ..Default::default()
    };
    let boundary_fallback = sample_limit_line_search(
        &unit_request,
        &SamplingTarget {
            output: 0,
            lower: None,
            upper: Some(0.3),
        },
        1,
        &coarse,
        Some(&mut callbacks),
        &mut ChaCha8Rng::seed_from_u64(1),
    )
    .unwrap();
    assert!(boundary_fallback.diagnostics.used_closest_boundary_fallback);
    assert_eq!(boundary_fallback.diagnostics.boundary_cutoff, Some(0.1));
    assert!((boundary_fallback.selection.designs[[0, 0]] - 0.25).abs() < 1e-15);
    assert!(boundary_fallback.selection.used_region_fallback.is_none());
}

#[test]
fn fixed_domain_exhaustion_and_invalid_callbacks_do_not_fabricate_candidates() {
    let model = CoordinateModel::new(&[0.5]);
    let bounds = DesignBox::new(array![0.5], array![0.5]).unwrap();
    let ledger = array![[0.5]];
    let target = SamplingTarget {
        output: 0,
        lower: Some(0.0),
        upper: Some(1.0),
    };
    for repeats in [false, true] {
        let request = CandidateRequest {
            model: &model,
            bounds: &bounds,
            evaluation_ledger: ledger.view(),
            allow_repeated_evaluations: repeats,
            requested_count: 1,
        };
        let result = sample_exploration_line_search(
            &request,
            &target,
            2,
            &LineSearchSamplingOptions::default(),
            None,
            &mut ChaCha8Rng::seed_from_u64(3),
        )
        .unwrap();
        assert_eq!(result.selection.designs.nrows(), usize::from(repeats));
        assert_eq!(
            result.diagnostics.novel_candidates,
            if repeats { 2 } else { 0 }
        );
        if !repeats {
            assert!(result.is_in_requested_region.is_none());
            // Both rays start at the one training row: one shared start row and one probe row per ray and direction.
            assert_eq!(result.diagnostics.predictor_rows, 5);
        }
    }
    let mut direction =
        |count: usize, dimension: usize, _: &mut dyn RngCore| Ok(Array2::zeros((count, dimension)));
    let mut callbacks = RaySamplingCallbacks {
        start_selector: None,
        direction_sampler: Some(&mut direction),
    };
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: false,
        requested_count: 1,
    };
    let before = model.calls.get();
    assert!(
        sample_limit_line_search(
            &request,
            &target,
            1,
            &LineSearchSamplingOptions::default(),
            Some(&mut callbacks),
            &mut ChaCha8Rng::seed_from_u64(1)
        )
        .is_err()
    );
    assert_eq!(model.calls.get(), before);
}

#[test]
fn regional_pools_filter_known_rows_before_boundary_and_strict_region_ranking() {
    let model = CoordinateModel::new(&[0.0, 1.0]);
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let ledger = array![[0.5]];
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: false,
        requested_count: 1,
    };
    let options = RegionalPoolOptions {
        region_growth_rate: 1.0,
        retain_candidates: true,
        ..Default::default()
    };
    let mut sampler =
        |_: &DesignBox, _: usize, _: &mut dyn RngCore| Ok(array![[0.5], [0.51], [0.9]]);
    let result = sample_limit_random(
        &request,
        &SamplingTarget {
            output: 0,
            lower: None,
            upper: Some(0.5),
        },
        3,
        &options,
        Some(&mut sampler),
        &mut ChaCha8Rng::seed_from_u64(1),
    )
    .unwrap();
    assert_eq!(result.selection.designs, array![[0.51]]);
    assert_eq!(result.diagnostics.proposed_candidates, 3);
    assert_eq!(result.diagnostics.predictor_rows, 2);
    assert_eq!(model.rows.get(), 2);
    assert!(!result.diagnostics.used_closest_boundary_fallback);
    assert!(result.selection.acquisition.is_none());
    let mut sampler =
        |_: &DesignBox, _: usize, _: &mut dyn RngCore| Ok(array![[0.5], [0.6], [0.9]]);
    let ledger = array![[0.6]];
    let request = CandidateRequest {
        evaluation_ledger: ledger.view(),
        ..request
    };
    let target = SamplingTarget {
        output: 0,
        lower: None,
        upper: Some(0.5),
    };
    let result = sample_exploration_random(
        &request,
        &target,
        3,
        &options,
        Some(&mut sampler),
        &mut ChaCha8Rng::seed_from_u64(1),
    )
    .unwrap();
    assert_eq!(result.selection.designs, array![[0.9]]);
    assert_eq!(result.is_in_requested_region.unwrap().to_vec(), vec![true]);
    let ledger = array![[0.6], [0.9]];
    let request = CandidateRequest {
        evaluation_ledger: ledger.view(),
        ..request
    };
    let fallback = sample_exploration_random(
        &request,
        &target,
        3,
        &options,
        Some(&mut sampler),
        &mut ChaCha8Rng::seed_from_u64(1),
    )
    .unwrap();
    assert_eq!(fallback.selection.designs, array![[0.5]]);
    assert_eq!(
        fallback.is_in_requested_region.unwrap().to_vec(),
        vec![false]
    );
    assert_eq!(fallback.selection.used_region_fallback, Some(true));
}

#[test]
fn regional_maximin_uses_the_requested_core_distance_and_rejects_unbounded_sampler_rows() {
    let mut model = LinearSurrogate::default();
    model
        .fit(
            array![[0.0, 0.0], [1.0, 1.0]].view(),
            array![[0.0], [0.0]].view(),
        )
        .unwrap();
    let bounds = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let ledger = Array2::zeros((0, 2));
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: false,
        requested_count: 1,
    };
    let target = SamplingTarget {
        output: 0,
        lower: Some(-1.0),
        upper: Some(1.0),
    };
    let mut sampler =
        |_: &DesignBox, _: usize, _: &mut dyn RngCore| Ok(array![[0.9, 0.1], [0.5, 0.5]]);
    let mut options = RegionalPoolOptions {
        region_growth_rate: 1.0,
        ..Default::default()
    };
    let euclidean = sample_exploration_random(
        &request,
        &target,
        2,
        &options,
        Some(&mut sampler),
        &mut ChaCha8Rng::seed_from_u64(1),
    )
    .unwrap();
    assert_eq!(euclidean.selection.designs, array![[0.9, 0.1]]);
    options.distance_metric = designopt_core::DistanceMetric::StandardizedEuclidean {
        variance: array![0.01, 100.0],
    };
    let scaled = sample_exploration_random(
        &request,
        &target,
        2,
        &options,
        Some(&mut sampler),
        &mut ChaCha8Rng::seed_from_u64(1),
    )
    .unwrap();
    assert_eq!(scaled.selection.designs, array![[0.5, 0.5]]);
    let mut invalid =
        |_: &DesignBox, _: usize, _: &mut dyn RngCore| Ok(array![[2.0, 0.1], [0.5, 0.5]]);
    assert!(matches!(
        sample_exploration_random(
            &request,
            &target,
            2,
            &options,
            Some(&mut invalid),
            &mut ChaCha8Rng::seed_from_u64(1)
        ),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// Overflow must not create false fallback ties. Configured infinite limits retain their distinct mathematical meaning.
#[test]
fn finite_regional_margin_overflow_errors_while_configured_infinite_limits_remain_usable() {
    let mut model = CoordinateModel::new(&[0.5]);
    model.extreme_response = true;
    model.data.measures = array![[-1.1e308]];
    let bounds = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let ledger = Array2::zeros((0, 1));
    let request = CandidateRequest {
        model: &model,
        bounds: &bounds,
        evaluation_ledger: ledger.view(),
        allow_repeated_evaluations: false,
        requested_count: 1,
    };
    let target = SamplingTarget {
        output: 0,
        lower: None,
        upper: Some(1e308),
    };
    let options = LineSearchSamplingOptions {
        first_search: designopt_core::RaySearchStrategy::None,
        retain_candidates: true,
        ..Default::default()
    };
    let mut first = |_: usize, count: usize, _: &mut dyn RngCore| Ok(vec![0; count]);
    let mut direction =
        |count: usize, dimension: usize, _: &mut dyn RngCore| Ok(Array2::ones((count, dimension)));
    let mut callbacks = RaySamplingCallbacks {
        start_selector: Some(&mut first),
        direction_sampler: Some(&mut direction),
    };
    assert!(matches!(
        sample_exploration_line_search(
            &request,
            &target,
            8,
            &options,
            Some(&mut callbacks),
            &mut ChaCha8Rng::seed_from_u64(73)
        ),
        Err(DesignOptError::Numerical(_))
    ));
    let mut sampler = |_: &DesignBox, _: usize, _: &mut dyn RngCore| Ok(array![[0.2], [0.9]]);
    assert!(matches!(
        sample_exploration_random(
            &request,
            &target,
            2,
            &RegionalPoolOptions {
                region_growth_rate: 1.0,
                ..Default::default()
            },
            Some(&mut sampler),
            &mut ChaCha8Rng::seed_from_u64(73)
        ),
        Err(DesignOptError::Numerical(_))
    ));
    let mut acquisition = |prediction: &Prediction, _: &ResponseLimits, _: f64| {
        Ok(ndarray::Array1::ones(prediction.mean.nrows()))
    };
    let mut optimizer_callbacks = OptimalSamplingCallbacks {
        sampler: None,
        acquisition: Some(&mut acquisition),
        optimizer: None,
    };
    assert!(matches!(
        sample_exploration_optimal_acquisition(
            &request,
            &target,
            &OptimalSamplingOptions {
                trial_count: 1,
                ..Default::default()
            },
            Some(&mut optimizer_callbacks),
            &mut ChaCha8Rng::seed_from_u64(73)
        ),
        Err(DesignOptError::Numerical(_))
    ));
    for (lower, upper, inside) in [
        (None, Some(f64::INFINITY), false),
        (Some(f64::NEG_INFINITY), Some(f64::INFINITY), true),
        (Some(f64::NEG_INFINITY), None, false),
    ] {
        let result = sample_exploration_line_search(
            &request,
            &SamplingTarget {
                output: 0,
                lower,
                upper,
            },
            2,
            &options,
            Some(&mut callbacks),
            &mut ChaCha8Rng::seed_from_u64(73),
        )
        .unwrap();
        assert_eq!(
            result.is_in_requested_region.unwrap().to_vec(),
            vec![inside]
        );
        assert_eq!(result.selection.used_region_fallback, Some(!inside));
    }
}
