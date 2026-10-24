//! Behavioral qualification of native component solution-space optimization.

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::{CandidateRegion, GeometryWorkPolicy, MeasureOptions};
use designopt_sso::components::*;
use designopt_sso::{RequirementSpace, TrimmingPasses};
use ndarray::{Array2, ArrayView2, Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Construct a two-coordinate domain, independent scalar components, and native candidate regions.
fn component_fixture(
    kinds: &[ComponentRegionKind],
) -> (DesignBox, ComponentLayout, Vec<designopt_regions::Region>) {
    let domain = DesignBox::new(array![0., 0.], array![1., 1.]).unwrap();
    let layout = ComponentLayout::new(vec![vec![1], vec![0]], 2).unwrap();
    let initial = DesignBox::new(array![0.1, 0.1], array![0.4, 0.4]).unwrap();
    let regions = initialize_component_regions(
        &initial,
        &domain,
        &layout,
        kinds,
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    (domain, layout, regions)
}

/// Evaluate the coupled linear acceptance requirement x + y <= 0.9 without physical requirements.
fn coupled_requirement(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    DesignEvaluation::new(
        Array2::from_shape_fn((samples.nrows(), 1), |(i, _)| {
            samples[[i, 0]] + samples[[i, 1]] - 0.9
        }),
        Array2::zeros((samples.nrows(), 0)),
    )
}

/// Native box, hull, half-space, and corner components all support real sampled growth workflows.
#[test]
fn component_workflows_evaluate_real_designs_and_preserve_diagnostics() {
    for kind in [
        ComponentRegionKind::BoundingBox,
        ComponentRegionKind::ConvexHull,
        ComponentRegionKind::Planar,
        ComponentRegionKind::CornerRemoval,
    ] {
        let (domain, layout, regions) = component_fixture(&[kind, kind]);
        let options = ComponentSsoOptions {
            number_samples: 8,
            maximum_exploration_iterations: Some(1),
            maximum_consolidation_iterations: Some(1),
            adaptive_growth: false,
            growth_rate: 0.05,
            requirement_space: RequirementSpace::Omega0,
            retain_samples: true,
            retain_evaluations: true,
            retain_regions: true,
            trimming: ComponentTrimmingOptions {
                measure: MeasureOptions {
                    number_samples: Some(200),
                    ..MeasureOptions::default()
                },
                ..ComponentTrimmingOptions::default()
            },
            ..ComponentSsoOptions::default()
        };
        let mut calls = 0usize;
        let mut evaluated = 0usize;
        let mut evaluator = |samples: ArrayView2<'_, f64>| {
            calls += 1;
            evaluated += samples.nrows();
            coupled_requirement(samples)
        };
        let result =
            optimize_components_seeded(&mut evaluator, &regions, &domain, &layout, &options, 13)
                .unwrap();
        assert_eq!(result.evaluated_rows, evaluated);
        assert_eq!(result.evaluation_batches, calls);
        assert_eq!(result.n_iterations, result.iterations.len());
        assert!(result.n_iterations >= 1);
        assert!(result.final_measure.unwrap().is_finite());
        assert!(result.final_measure.unwrap() > 0.0);
        for record in &result.iterations {
            let points = record.samples.as_ref().unwrap();
            assert_eq!(points.nrows(), 8);
            assert_eq!(record.evaluation.as_ref().unwrap().n_samples(), 8);
            for (component, region) in record.regions_before.as_ref().unwrap().iter().enumerate() {
                let local = points.select(Axis(1), &layout.indices()[component]);
                assert!(
                    region
                        .classify(local.view())
                        .unwrap()
                        .is_inside
                        .iter()
                        .all(|v| *v)
                );
            }
        }
    }
}

/// Component-local cuts remove actual rejected full designs while preserving jointly viable evidence.
#[test]
fn component_trimming_reports_actual_product_membership() {
    let domain = DesignBox::new(array![0., 0.], array![1., 1.]).unwrap();
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2).unwrap();
    let kinds = [
        ComponentRegionKind::Planar,
        ComponentRegionKind::CornerRemoval,
    ];
    let regions = initialize_component_regions(
        &domain,
        &domain,
        &layout,
        &kinds,
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    let samples = array![[0.1, 0.1], [0.2, 0.2], [0.8, 0.8]];
    let options = ComponentTrimmingOptions {
        retain_diagnostics: true,
        measure: MeasureOptions {
            number_samples: Some(500),
            ..MeasureOptions::default()
        },
        ..ComponentTrimmingOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let result = trim_components(
        &regions,
        &layout,
        samples.view(),
        array![true, true, false].view(),
        array![true, true, true].view(),
        array![-0.8, -0.6, 0.6].view(),
        &options,
        &mut rng,
    )
    .unwrap();
    assert!(result.search_complete);
    assert_eq!(result.status, ComponentTrimStatus::Complete);
    assert_eq!(result.residual_exclusions, 0);
    assert_eq!(result.retained_viable, 2);
    assert_eq!(result.passes_completed, 6);
    assert!(result.candidates_evaluated > 0);
    assert!(!result.diagnostics.as_ref().unwrap().is_empty());
    let mut actual = vec![true; samples.nrows()];
    for (component, region) in result.candidate_regions.iter().enumerate() {
        let local = samples.select(Axis(1), &layout.indices()[component]);
        let inside = region.classify(local.view()).unwrap().is_inside;
        for i in 0..actual.len() {
            actual[i] &= inside[i];
        }
    }
    assert_eq!(result.is_inside.to_vec(), actual);
    assert_eq!(actual, vec![true, true, false]);
    let planar = initialize_component_regions(
        &domain,
        &domain,
        &layout,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    let limited = ComponentTrimmingOptions {
        measure: MeasureOptions {
            maximum_evaluations: Some(0),
            ..MeasureOptions::default()
        },
        ..options
    };
    let unavailable = trim_components(
        &planar,
        &layout,
        samples.view(),
        array![true, true, false].view(),
        array![true, true, true].view(),
        array![-0.8, -0.6, 0.6].view(),
        &limited,
        &mut rng,
    )
    .unwrap();
    assert_eq!(unavailable.status, ComponentTrimStatus::WorkLimit);
    assert!(!unavailable.search_complete);
    assert!(unavailable.measure.is_none());
}

/// Work caps and whole-batch model budgets stop truthfully and keep the prior accepted geometry.
#[test]
fn component_work_limits_preserve_last_accepted_regions_and_counts() {
    let (domain, layout, regions) = component_fixture(&[
        ComponentRegionKind::BoundingBox,
        ComponentRegionKind::BoundingBox,
    ]);
    let mut evaluator = coupled_requirement;
    let capped = ComponentSsoOptions {
        number_samples: 8,
        maximum_function_evaluations: Some(7),
        ..ComponentSsoOptions::default()
    };
    let result =
        optimize_components_seeded(&mut evaluator, &regions, &domain, &layout, &capped, 0).unwrap();
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::NotRun
    );
    assert_eq!(result.evaluated_rows, 0);
    assert_eq!(result.n_iterations, 0);
    assert_eq!(
        result.candidate_regions[0].sampling_box(),
        regions[0].sampling_box()
    );
    let sampler_limit = ComponentSsoOptions {
        sampling: designopt_regions::RegionSamplingOptions {
            maximum_proposals: Some(1),
            ..designopt_regions::RegionSamplingOptions::default()
        },
        ..capped
    };
    let sampler_limit = ComponentSsoOptions {
        maximum_function_evaluations: None,
        ..sampler_limit
    };
    let result = optimize_components_seeded(
        &mut evaluator,
        &regions,
        &domain,
        &layout,
        &sampler_limit,
        0,
    )
    .unwrap();
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::NotRun
    );
    assert_eq!(result.evaluated_rows, 0);
    assert_eq!(result.sampler_proposals, 0);
    let full = initialize_component_regions(
        &domain,
        &domain,
        &layout,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    let options = ComponentSsoOptions {
        number_samples: 20,
        maximum_exploration_iterations: Some(1),
        maximum_consolidation_iterations: Some(0),
        retain_trimming: true,
        trimming: ComponentTrimmingOptions {
            maximum_candidates: Some(0),
            ..ComponentTrimmingOptions::default()
        },
        ..ComponentSsoOptions::default()
    };
    let result =
        optimize_components_seeded(&mut evaluator, &full, &domain, &layout, &options, 18).unwrap();
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::WorkLimit
    );
    assert_eq!(result.evaluated_rows, 20);
    assert!(!result.iterations[0].rolled_back);
    assert!(
        !result.iterations[0]
            .trimming
            .as_ref()
            .unwrap()
            .search_complete
    );
    assert_eq!(
        result.candidate_regions[0].sampling_box(),
        full[0].sampling_box()
    );
}

/// Public layout validation rejects gaps and overlapping columns; optional history does not change actual work.
#[test]
fn component_layout_and_retention_keep_strict_contracts() {
    assert!(ComponentLayout::new(vec![vec![0], vec![0]], 2).is_err());
    assert!(ComponentLayout::new(vec![vec![0]], 2).is_err());
    let (domain, layout, regions) = component_fixture(&[
        ComponentRegionKind::Planar,
        ComponentRegionKind::CornerRemoval,
    ]);
    let options = ComponentSsoOptions {
        maximum_exploration_iterations: Some(0),
        maximum_consolidation_iterations: Some(1),
        number_samples: 4,
        retain_iterations: false,
        trimming: ComponentTrimmingOptions {
            passes: TrimmingPasses::Single,
            ..ComponentTrimmingOptions::default()
        },
        ..ComponentSsoOptions::default()
    };
    let mut evaluator = coupled_requirement;
    let mut rng = ChaCha8Rng::seed_from_u64(9);
    let mut callback_count = 0;
    let mut callback = |record: &ComponentIterationRecord| {
        callback_count += 1;
        assert_eq!(record.number_samples, 4);
        true
    };
    let result = optimize_components_with(
        &mut evaluator,
        &regions,
        &domain,
        &layout,
        &options,
        &mut rng,
        Some(&mut callback),
    )
    .unwrap();
    assert_eq!(callback_count, 1);
    assert_eq!(result.n_iterations, 1);
    assert_eq!(result.evaluated_rows, 4);
    assert!(result.iterations.is_empty());
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::Stopped
    );
}
