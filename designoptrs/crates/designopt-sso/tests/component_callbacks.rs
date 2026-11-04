//! Behavioral fixtures for checked mutable component strategies.

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::*;
use designopt_sso::components::*;
use designopt_sso::{LabelScorers, LeannessPolicy, RequirementSpace};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Return a scalar unit region and a short source consolidation request without optional leanness.
fn fixture() -> (DesignBox, ComponentLayout, Vec<Region>, ComponentSsoOptions) {
    let domain = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let layout = ComponentLayout::new(vec![vec![0]], 1).unwrap();
    let regions = vec![Region::BoundingBox(
        BoundingBoxRegion::new(domain.clone()).unwrap(),
    )];
    let options = ComponentSsoOptions {
        number_samples: 2,
        maximum_exploration_iterations: Some(0),
        maximum_consolidation_iterations: Some(1),
        apply_leanness: LeannessPolicy::Never,
        shape_exploration: None,
        shape_consolidation: None,
        use_padding: false,
        retain_evaluations: true,
        retain_samples: true,
        requirement_space: RequirementSpace::Omega0,
        ..Default::default()
    };
    (domain, layout, regions, options)
}

/// Make a complete callback sample with explicit proposal work and no padding.
fn rows(points: Array2<f64>, proposals: usize) -> RegionSamplingResult {
    RegionSamplingResult {
        requested: points.nrows(),
        padding_samples: Array2::zeros((0, points.ncols())),
        samples: points,
        attempted_count: proposals,
        batches: 1,
        direction_draws: 0,
        termination: RegionSamplingTermination::Complete,
        history: None,
        elapsed_seconds: 0.0,
    }
}

/// Mark every finite row acceptable without physical requirements.
fn good_model(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    DesignEvaluation::new(
        Array2::from_elem((samples.nrows(), 1), -1.0),
        Array2::zeros((samples.nrows(), 0)),
    )
}

/// Minimum proposal preflight applies even to custom samplers and prevents both sampler and evaluator calls.
#[test]
fn candidate_preflight_prevents_hidden_work() {
    let (domain, layout, regions, mut options) = fixture();
    options.sampling.maximum_proposals = Some(1);
    let mut sampled = false;
    let mut evaluated = false;
    let mut sampler = |_: &[Region],
                       _: &ComponentLayout,
                       _: usize,
                       _: &mut dyn RngCore,
                       _: &RegionSamplingOptions| {
        sampled = true;
        Ok(rows(array![[0.25], [0.75]], 2))
    };
    let mut evaluator = |points: ArrayView2<'_, f64>| {
        evaluated = true;
        good_model(points)
    };
    let mut callbacks = ComponentSsoCallbacks {
        sampler: Some(&mut sampler),
        ..Default::default()
    };
    let result = optimize_components_with_callbacks(
        &mut evaluator,
        &regions,
        &domain,
        &layout,
        &options,
        &mut ChaCha8Rng::seed_from_u64(1),
        &mut callbacks,
    )
    .unwrap();
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::NotRun
    );
    assert_eq!(
        result.termination_reasons,
        vec![
            ComponentTerminationReason::NotRun,
            ComponentTerminationReason::WorkLimit
        ]
    );
    assert_eq!(result.sampler_proposals, 0);
    assert_eq!(result.evaluated_rows, 0);
    assert!(!sampled && !evaluated);
}

/// Outside callback rows and false complete row counts fail before any model evaluation.
#[test]
fn invalid_candidate_outputs_are_rejected_before_evaluation() {
    let (domain, layout, regions, options) = fixture();
    for bad in [rows(array![[0.25], [1.5]], 2), rows(array![[0.25]], 1)] {
        let mut sampler = |_: &[Region],
                           _: &ComponentLayout,
                           _: usize,
                           _: &mut dyn RngCore,
                           _: &RegionSamplingOptions| Ok(bad.clone());
        let mut evaluated = false;
        let mut evaluator = |points: ArrayView2<'_, f64>| {
            evaluated = true;
            good_model(points)
        };
        let mut callbacks = ComponentSsoCallbacks {
            sampler: Some(&mut sampler),
            ..Default::default()
        };
        assert!(
            optimize_components_with_callbacks(
                &mut evaluator,
                &regions,
                &domain,
                &layout,
                &options,
                &mut ChaCha8Rng::seed_from_u64(2),
                &mut callbacks
            )
            .is_err()
        );
        assert!(!evaluated);
    }
}

/// Custom scoring changes ranking only; the validated ordering sees those scores and the original rejected label.
#[test]
fn custom_scores_and_ordering_preserve_model_labels() {
    let (domain, layout, regions, options) = fixture();
    let mut sampler =
        |_: &[Region],
         _: &ComponentLayout,
         _: usize,
         _: &mut dyn RngCore,
         _: &RegionSamplingOptions| Ok(rows(array![[0.25], [0.75]], 2));
    let mut model = |_: ArrayView2<'_, f64>| {
        DesignEvaluation::new(array![[-1.0], [1.0]], Array2::zeros((2, 0)))
    };
    let mut good = |values: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| {
        Ok(Array1::from_elem(values.nrows(), 9.0))
    };
    let mut bad = |values: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| {
        Ok(Array1::from_elem(values.nrows(), -4.0))
    };
    let mut received = Vec::new();
    let mut ordering = |scores: ArrayView1<'_, f64>| {
        received = scores.to_vec();
        Ok(vec![vec![0]])
    };
    let mut callbacks = ComponentSsoCallbacks {
        sampler: Some(&mut sampler),
        ordering: Some(&mut ordering),
        scorers: LabelScorers {
            performance_good: Some(&mut good),
            performance_bad: Some(&mut bad),
            ..Default::default()
        },
        ..Default::default()
    };
    let result = optimize_components_with_callbacks(
        &mut model,
        &regions,
        &domain,
        &layout,
        &options,
        &mut ChaCha8Rng::seed_from_u64(3),
        &mut callbacks,
    )
    .unwrap();
    assert_eq!(received, vec![-4.0]);
    let labels = result.iterations[0].labels.as_ref().unwrap();
    assert_eq!(labels.is_acceptable, array![true, false]);
    assert_eq!(labels.score, array![9.0, -4.0]);
    assert!(
        result.candidate_regions[0]
            .classify(array![[0.25], [0.75]].view())
            .unwrap()
            .is_inside
            == array![true, false]
    );
}

/// Fresh custom padding keeps fixed auxiliary labels, respects its proposal box, and consumes no model rows.
#[test]
fn custom_padding_is_checked_and_separate_from_model_evidence() {
    let (domain, layout, regions, mut options) = fixture();
    options.use_padding = true;
    options.minimum_padding = 1;
    options.maximum_padding = Some(1);
    options.retain_padding_samples = true;
    let mut sampler =
        |_: &[Region],
         _: &ComponentLayout,
         _: usize,
         _: &mut dyn RngCore,
         _: &RegionSamplingOptions| Ok(rows(array![[0.25], [0.75]], 2));
    let mut padding =
        |_: &DesignBox, count: usize, _: &mut dyn RngCore| Ok(Array2::from_elem((count, 1), 0.9));
    let mut callbacks = ComponentSsoCallbacks {
        sampler: Some(&mut sampler),
        padding_sampler: Some(&mut padding),
        ..Default::default()
    };
    let result = optimize_components_with_callbacks(
        &mut good_model,
        &regions,
        &domain,
        &layout,
        &options,
        &mut ChaCha8Rng::seed_from_u64(4),
        &mut callbacks,
    )
    .unwrap();
    assert_eq!(result.evaluated_rows, 2);
    assert_eq!(result.sampler_proposals, 3);
    assert_eq!(
        result.iterations[0].padding_samples.as_ref().unwrap(),
        &array![[0.9]]
    );
}

/// Custom source growth uses clipped purity, multiplier bounds, and rate bounds; full purity bypass remains explicit.
#[test]
fn custom_growth_preserves_source_clipping_and_bypass() {
    let options = ComponentSsoOptions::default();
    let mut received = None;
    let mut multiplier = |purity: f64, target: f64, dimension: usize, fraction: f64| {
        received = Some((purity, target, dimension, fraction));
        Ok(100.0)
    };
    let grown =
        adapt_component_growth_with(0.1, 0.0, 2.0, 1.0, 2, &options, &mut Some(&mut multiplier))
            .unwrap();
    assert!((grown - 0.15).abs() < 1e-12);
    assert_eq!(received.unwrap(), (0.001, 0.7, 2, 0.0));
    let mut never = |_: f64, _: f64, _: usize, _: f64| -> Result<f64> {
        panic!("full purity bypass must not invoke adaptation")
    };
    assert_eq!(
        adapt_component_growth_with(0.3, 1.0, 2.0, 1.0, 2, &options, &mut Some(&mut never))
            .unwrap(),
        0.3
    );
    let mut invalid = |_: f64, _: f64, _: usize, _: f64| Ok(f64::NAN);
    assert!(
        adapt_component_growth_with(0.1, 0.5, 2.0, 1.0, 2, &options, &mut Some(&mut invalid))
            .is_err()
    );
}

/// Boundary-complement sampling uses the chosen candidate strategy and preserves finite total caps across blocks.
#[test]
fn advanced_shapes_use_custom_complements_and_cumulative_limits() {
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2).unwrap();
    let regions = initialize_component_regions(
        &domain,
        &domain,
        &layout,
        &[
            ComponentRegionKind::BoundingBox,
            ComponentRegionKind::BoundingBox,
        ],
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    let mut calls = 0;
    let mut sampler = |_: &[Region],
                       _: &ComponentLayout,
                       count: usize,
                       _: &mut dyn RngCore,
                       _: &RegionSamplingOptions| {
        calls += 1;
        Ok(rows(Array2::from_elem((count, 2), 0.5), 2 * count))
    };
    let controls = RegionSamplingOptions {
        maximum_proposals: Some(4),
        ..Default::default()
    };
    let result = sample_component_shapes_with_sampler(
        &regions,
        &layout,
        ComponentShapeType::Advanced,
        &mut ChaCha8Rng::seed_from_u64(5),
        &controls,
        &mut Some(&mut sampler),
    )
    .unwrap();
    assert_eq!(calls, 1);
    assert_eq!(result.attempted_count, 4);
    assert_eq!(result.termination, RegionSamplingTermination::ProposalLimit);
    assert_eq!(result.samples, array![[0.0, 0.5], [1.0, 0.5]]);
}

/// Custom shape strategies reuse the selected complement sampler and retain auxiliary labels without model reevaluation.
#[test]
fn custom_shapes_keep_unevaluated_evidence_explicit() {
    let (domain, layout, regions, mut options) = fixture();
    options.shape_consolidation = Some(ComponentShapeType::Simple);
    options.retain_shape_samples = true;
    options.retain_trimming_samples = true;
    let mut sampler = |_: &[Region],
                       _: &ComponentLayout,
                       count: usize,
                       _: &mut dyn RngCore,
                       _: &RegionSamplingOptions| {
        Ok(rows(
            Array2::from_shape_fn((count, 1), |(i, _)| if i == 0 { 0.25 } else { 0.75 }),
            count,
        ))
    };
    let mut shape = |regions: &[Region],
                     layout: &ComponentLayout,
                     _: ComponentShapeType,
                     rng: &mut dyn RngCore,
                     controls: &mut ComponentShapeControls<'_>| {
        let mut output = controls.sample_complements(regions, layout, 1, rng)?;
        output.samples[[0, 0]] = 0.5;
        Ok(output)
    };
    let mut model = |points: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::from_shape_fn((points.nrows(), 1), |(i, _)| points[[i, 0]] - 0.6),
            Array2::zeros((points.nrows(), 0)),
        )
    };
    let mut callbacks = ComponentSsoCallbacks {
        sampler: Some(&mut sampler),
        shape_sampler: Some(&mut shape),
        ..Default::default()
    };
    let result = optimize_components_with_callbacks(
        &mut model,
        &regions,
        &domain,
        &layout,
        &options,
        &mut ChaCha8Rng::seed_from_u64(6),
        &mut callbacks,
    )
    .unwrap();
    assert_eq!(result.evaluated_rows, 2);
    assert_eq!(result.sampler_proposals, 3);
    assert_eq!(
        result.iterations[0].shape_samples.as_ref().unwrap(),
        &array![[0.5]]
    );
    let data = result.iterations[0].trimming_data.as_ref().unwrap();
    assert_eq!(data.is_auxiliary, array![false, false, true]);
    assert!(data.acceptable[2] && !data.useful[2] && data.score[2] == 0.0);
}

/// Leanness uses the first checked custom permutation while protecting the original evaluated viable evidence.
#[test]
fn custom_ordering_also_controls_leanness() {
    let (_, layout, regions, _) = fixture();
    let data = ComponentTrimData {
        samples: array![[0.25], [0.75], [0.9]],
        acceptable: array![true, true, true],
        useful: array![true, false, false],
        score: array![1.0, 2.0, 3.0],
        is_auxiliary: array![false, false, false],
    };
    let mut ordering = |scores: ArrayView1<'_, f64>| {
        assert_eq!(scores, array![2.0, 3.0].view());
        Ok(vec![vec![1, 0]])
    };
    let result = make_components_lean_with_ordering(
        &regions,
        &layout,
        &data,
        &ComponentTrimmingOptions {
            retain_diagnostics: true,
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(7),
        Some(&mut ordering),
    )
    .unwrap();
    assert!(result.search_complete);
    assert!(result.is_inside[0]);
    assert_eq!(result.diagnostics.unwrap()[0].target, 2);
}
