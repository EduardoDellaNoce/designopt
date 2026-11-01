//! Behavioral fixtures for source component padding, shape, reuse, and leanness policies.

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::{
    CandidateRegion, CornerCut, CornerRemovalRegion, PlanarRegion, PlanarRegionOptions, Region,
    RegionSamplingOptions, RegionSamplingTermination, ShapeDefinition,
};
use designopt_sso::components::*;
use designopt_sso::{LeannessPolicy, RequirementSpace};
use ndarray::{Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Construct the unit interval used by local component fixtures.
fn interval_domain() -> DesignBox {
    DesignBox::new(array![0.0], array![1.0]).unwrap()
}

/// Local rejection padding is completed in ordered coordinates; shape completions preserve their defining local rows.
#[test]
fn padding_and_shape_completions_preserve_local_evidence_and_caps() {
    let layout = ComponentLayout::new(vec![vec![2, 0], vec![1]], 3).unwrap();
    let domain = interval_domain();
    // A corner interval now tightens its sampling box without changing its hard membership envelope.
    let clipped = CornerRemovalRegion::from_box(
        domain.clone(),
        domain.clone(),
        vec![CornerCut::new(array![0.25], array![true]).unwrap()],
    )
    .unwrap()
    .with_evidence(array![[0.1], [0.9]].view())
    .unwrap();
    assert_eq!(clipped.membership_box(), Some(&domain));
    assert_eq!(
        clipped.sampling_box(),
        &DesignBox::new(array![0.0], array![0.25]).unwrap()
    );
    assert_eq!(
        clipped
            .classify(array![[0.1], [0.25], [0.9]].view())
            .unwrap()
            .is_inside,
        array![true, true, false]
    );
    // A two-dimensional L-shaped region has a full unit sampling box and genuine rejection rows.
    // It preserves the padding test's purpose after exact one-dimensional box tightening.
    let plane_domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let clipped = CornerRemovalRegion::from_box(
        plane_domain.clone(),
        plane_domain.clone(),
        vec![CornerCut::new(array![0.25, 0.25], array![true, true]).unwrap()],
    )
    .unwrap()
    .with_evidence(array![[0.1, 0.1], [0.9, 0.9]].view())
    .unwrap();
    assert_eq!(clipped.membership_box(), Some(&plane_domain));
    assert_eq!(clipped.sampling_box(), &plane_domain);
    let bounded = designopt_regions::BoundingBoxRegion::from_box(
        domain.clone(),
        DesignBox::new(array![0.2], array![0.8]).unwrap(),
    )
    .unwrap();
    let regions = vec![Region::CornerRemoval(clipped), Region::BoundingBox(bounded)];
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let controls = RegionSamplingOptions {
        maximum_proposals: Some(500),
        maximum_padding: 10,
        ..RegionSamplingOptions::default()
    };
    let sampled = sample_individual_feasible(&regions, &layout, 8, &mut rng, &controls).unwrap();
    assert_eq!(sampled.termination, RegionSamplingTermination::Complete);
    assert_eq!(sampled.samples.nrows(), 8);
    assert!(sampled.padding_samples.nrows() > 0 && sampled.padding_samples.nrows() <= 10);
    assert!(sampled.attempted_count <= 500);
    assert!(
        sampled
            .samples
            .rows()
            .into_iter()
            .all(|row| !(row[2] > 0.25 && row[0] > 0.25) && row[1] >= 0.2 && row[1] <= 0.8)
    );
    assert!(
        sampled
            .padding_samples
            .rows()
            .into_iter()
            .all(|row| row[2] > 0.25 && row[0] > 0.25 && row[1] >= 0.2 && row[1] <= 0.8)
    );
    let simple = sample_component_shapes(
        &regions,
        &layout,
        ComponentShapeType::Simple,
        &mut rng,
        &controls,
    )
    .unwrap();
    assert_eq!(simple.termination, RegionSamplingTermination::Complete);
    assert_eq!(simple.samples.nrows(), 3);
    assert!(
        simple
            .samples
            .rows()
            .into_iter()
            .any(|row| row[2] == 0.9 && row[0] == 0.9)
    );
    let advanced = sample_component_shapes(
        &regions,
        &layout,
        ComponentShapeType::Advanced,
        &mut rng,
        &controls,
    )
    .unwrap();
    assert_eq!(advanced.termination, RegionSamplingTermination::Complete);
    assert_eq!(advanced.samples.nrows(), 4);
    assert!(
        advanced
            .samples
            .rows()
            .into_iter()
            .all(|row| row[1] >= 0.2 && row[1] <= 0.8)
    );
    let cap = RegionSamplingOptions {
        maximum_proposals: Some(0),
        ..controls
    };
    let limited = sample_component_shapes(
        &regions,
        &layout,
        ComponentShapeType::Advanced,
        &mut rng,
        &cap,
    )
    .unwrap();
    assert_eq!(
        limited.termination,
        RegionSamplingTermination::ProposalLimit
    );
    assert_eq!(limited.attempted_count, 0);
}

/// Evaluated viable rows remain protected, while a useful synthetic shape row cannot block leanness removal.
#[test]
fn leanness_protects_evaluated_rows_and_ignores_synthetic_anchors() {
    let layout = ComponentLayout::new(vec![vec![0]], 1).unwrap();
    let regions = vec![Region::Planar(
        PlanarRegion::new(interval_domain(), Vec::new()).unwrap(),
    )];
    let data = ComponentTrimData {
        samples: array![[0.1], [0.2], [0.8], [0.9]],
        acceptable: array![true, true, true, true],
        useful: array![true, true, false, true],
        score: array![-1.0, -1.0, -2.0, 0.0],
        is_auxiliary: array![false, false, false, true],
    };
    let lean = make_components_lean(
        &regions,
        &layout,
        &data,
        &ComponentTrimmingOptions::default(),
    )
    .unwrap();
    assert!(lean.search_complete);
    assert_eq!(lean.protected_rows, 2);
    assert_eq!(lean.residual_removals, 0);
    assert_eq!(lean.is_inside, array![true, true, false, false]);
    assert!(lean.cuts_applied > 0);
    let limited = ComponentTrimmingOptions {
        maximum_candidates: Some(0),
        ..ComponentTrimmingOptions::default()
    };
    let stopped = make_components_lean(&regions, &layout, &data, &limited).unwrap();
    assert!(!stopped.search_complete);
    assert_eq!(stopped.status, ComponentTrimStatus::WorkLimit);
    assert_eq!(stopped.is_inside, array![true, true, true, true]);
    assert!(stopped.measure.is_none());
}

/// Consolidation reuse and synthetic shape/padding augmentation add no model rows.
#[test]
fn workflow_reuse_and_auxiliary_rows_do_not_add_model_evaluations() {
    let domain = interval_domain();
    let layout = ComponentLayout::new(vec![vec![0]], 1).unwrap();
    let region = PlanarRegion::new(domain.clone(), Vec::new())
        .unwrap()
        .with_options(PlanarRegionOptions {
            shape_definition: ShapeDefinition::ExtremesAndAnchors,
            ..Default::default()
        })
        .unwrap()
        .with_evidence(array![[0.0], [1.0]].view())
        .unwrap();
    let options = ComponentSsoOptions {
        number_samples: 6,
        maximum_exploration_iterations: Some(0),
        maximum_consolidation_iterations: Some(3),
        stop_on_pure_consolidation: false,
        phase_policy: ComponentPhasePolicy::Native,
        reuse_previous_samples: true,
        minimum_padding: 2,
        maximum_padding: Some(2),
        retain_trimming_samples: true,
        retain_shape_samples: true,
        retain_padding_samples: true,
        retain_trimming: true,
        ..ComponentSsoOptions::default()
    };
    let mut calls = 0usize;
    let mut rows = 0usize;
    let mut evaluator = |samples: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
        calls += 1;
        rows += samples.nrows();
        DesignEvaluation::new(
            Array2::from_shape_fn((samples.nrows(), 1), |(i, _)| samples[[i, 0]] - 0.7),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    let result = optimize_components_seeded(
        &mut evaluator,
        &[Region::Planar(region)],
        &domain,
        &layout,
        &options,
        12,
    )
    .unwrap();
    assert_eq!(result.n_iterations, 3);
    assert_eq!(result.evaluated_rows, 18);
    assert_eq!(rows, 18);
    assert_eq!(calls, 3);
    assert_eq!(
        result
            .iterations
            .iter()
            .map(|record| record.reused_samples)
            .collect::<Vec<_>>(),
        vec![0, 6, 12]
    );
    for record in &result.iterations {
        let data = record.trimming_data.as_ref().unwrap();
        assert_eq!(record.generated_padding, 2);
        assert_eq!(record.used_padding, 2);
        assert_eq!(
            data.samples.nrows(),
            6 + record.reused_samples + record.shape_samples_count + 2
        );
        let auxiliary: Vec<usize> = data
            .is_auxiliary
            .iter()
            .enumerate()
            .filter_map(|(i, &value)| value.then_some(i))
            .collect();
        assert_eq!(auxiliary.len(), record.shape_samples_count + 2);
        assert!(
            auxiliary
                .iter()
                .all(|&i| data.acceptable[i] && !data.useful[i])
        );
        assert!(record.shape_samples_count > 0);
    }
    assert_eq!(
        result.final_leanness_status,
        Some(ComponentTrimStatus::Complete)
    );
}

/// End-only leanness runs after a sampled-pure consolidation stop and keeps evaluated feasible designs.
#[test]
fn final_leanness_uses_current_pure_sample_without_extra_model_calls() {
    let domain = interval_domain();
    let layout = ComponentLayout::new(vec![vec![0]], 1).unwrap();
    let regions = vec![Region::CornerRemoval(
        CornerRemovalRegion::new(domain.clone(), Vec::new()).unwrap(),
    )];
    let options = ComponentSsoOptions {
        number_samples: 20,
        maximum_exploration_iterations: Some(0),
        maximum_consolidation_iterations: Some(3),
        requirement_space: RequirementSpace::Omega2,
        apply_leanness: LeannessPolicy::EndOnly,
        fixed_consolidation_iterations: false,
        retain_samples: true,
        retain_evaluations: true,
        ..ComponentSsoOptions::default()
    };
    let mut calls = 0usize;
    let mut evaluator = |samples: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
        calls += 1;
        DesignEvaluation::new(
            Array2::from_elem((samples.nrows(), 1), -1.0),
            Array2::from_shape_fn((samples.nrows(), 1), |(i, _)| samples[[i, 0]] - 0.5),
        )
    };
    let result =
        optimize_components_seeded(&mut evaluator, &regions, &domain, &layout, &options, 6)
            .unwrap();
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::ConsolidationComplete
    );
    assert_eq!(calls, 1);
    assert_eq!(result.evaluated_rows, 20);
    assert!(result.final_measure.unwrap() < 1.0);
    assert!(result.leanness_cuts > 0);
    let record = &result.iterations[0];
    let points = record.samples.as_ref().unwrap();
    let labels = record.labels.as_ref().unwrap();
    let actual = result.candidate_regions[0]
        .classify(points.view())
        .unwrap()
        .is_inside;
    for i in 0..points.nrows() {
        if labels.is_acceptable[i] && labels.is_useful[i] {
            assert!(actual[i]);
        }
    }
}
