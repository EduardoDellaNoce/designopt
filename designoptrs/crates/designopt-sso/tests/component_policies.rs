//! Behavioral fixtures for source component padding, shape, reuse, and leanness policies.

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::{
    CandidateRegion, CornerCut, CornerRemovalRegion, DynamicCutPayload, DynamicRegion,
    DynamicRegionProvider, DynamicRegionSnapshot, DynamicSubsetEvidence, DynamicTrimmingProposal,
    GeometryWorkPolicy, PlanarRegion, PlanarRegionOptions, Region, RegionCapabilities,
    RegionClassification, RegionDescriptor, RegionResult, RegionSamplingOptions,
    RegionSamplingTermination, ShapeDefinition,
};
use designopt_sso::components::*;
use designopt_sso::{LeannessPolicy, RequirementSpace};
use ndarray::{Array2, ArrayView1, ArrayView2, array};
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
        maximum_evaluations: Some(500),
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
        maximum_evaluations: Some(0),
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
}

/// Opaque cut of the interval fixture. Its geometry is decided by the update mode.
#[derive(Clone)]
struct IntervalCut;

impl DynamicCutPayload for IntervalCut {
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicCutPayload>> {
        Ok(Box::new(self.clone()))
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Interval `[0, upper]` whose proposal cuts at 0.5 in a trial and at 0.1 in the final update.
/// The `DynamicRegionProvider` contract allows a provider to separate the two.
#[derive(Clone)]
struct TrialDiffersFromFinal {
    upper: f64,
}

impl DynamicRegionProvider for TrialDiffersFromFinal {
    fn clone_box(&self) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        Ok(Box::new(self.clone()))
    }
    fn config_snapshot(&self) -> RegionResult<DynamicRegionSnapshot> {
        let domain = interval_domain();
        DynamicRegionSnapshot::new(
            RegionDescriptor::new("test.interval", 1, serde_json::json!({"upper": self.upper}))?,
            domain.clone(),
            domain.clone(),
            Some(domain),
            None,
            RegionCapabilities {
                trimming: true,
                containment: true,
                ..Default::default()
            },
        )
    }
    fn classify(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        let score = samples.column(0).mapv(|x| (x - self.upper).max(-x));
        Ok(RegionClassification {
            is_inside: score.mapv(|x| x <= 0.0),
            score,
        })
    }
    fn propose_trimming(
        &mut self,
        samples: ArrayView2<'_, f64>,
        _target: usize,
        _keep: ArrayView1<'_, bool>,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<Vec<DynamicTrimmingProposal>> {
        Ok(vec![DynamicTrimmingProposal {
            removal: samples.column(0).mapv(|x| x > 0.5),
            metadata: serde_json::Value::Null,
            payload: Box::new(IntervalCut),
        }])
    }
    fn apply_trimmings(
        &mut self,
        _samples: ArrayView2<'_, f64>,
        _retained: ArrayView1<'_, bool>,
        cuts: &[Box<dyn DynamicCutPayload>],
        trial: bool,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<Box<dyn DynamicRegionProvider>> {
        let upper = match (cuts.is_empty(), trial) {
            (true, _) => self.upper,
            (false, true) => 0.5,
            (false, false) => 0.1,
        };
        Ok(Box::new(Self { upper }))
    }
    fn geometry_subset_evidence(
        &mut self,
        container: &Region,
        _policy: &GeometryWorkPolicy,
    ) -> RegionResult<DynamicSubsetEvidence> {
        let prior = container
            .as_dynamic()
            .unwrap()
            .provider_as_any()
            .downcast_ref::<Self>()
            .unwrap();
        Ok(DynamicSubsetEvidence {
            is_subset: Some(self.upper <= prior.upper),
            complete: true,
            status: None,
            method: "interval upper endpoints".into(),
            work: None,
        })
    }
}

/// Protects a regression: a trial kept the protected row 0.2, the final update removed it, and the run reported completion.
/// Safety follows the final update, which gives the applied membership. This cut is not safe.
#[test]
fn leanness_rejects_a_cut_whose_final_update_loses_a_protected_row() {
    let layout = ComponentLayout::new(vec![vec![0]], 1).unwrap();
    let region = DynamicRegion::new(Box::new(TrialDiffersFromFinal { upper: 1.0 })).unwrap();
    let data = ComponentTrimData {
        samples: array![[0.2], [0.8]],
        acceptable: array![true, true],
        useful: array![true, false],
        score: array![0.0, 1.0],
        is_auxiliary: array![false, false],
    };
    let lean = make_components_lean(
        &[Region::Dynamic(region)],
        &layout,
        &data,
        &ComponentTrimmingOptions::default(),
    )
    .unwrap();
    assert_eq!(lean.protected_rows, 1);
    assert_eq!(lean.is_inside, array![true, true]);
    assert_eq!(lean.cuts_applied, 0);
    assert_eq!(lean.residual_removals, 1);
}

/// Protects the reused-row cap: with `maximum_reused_samples`, consolidation keeps only the newest reused
/// rows before each append, so the reused count stops growing and the trimming evidence starts with the
/// newest earlier batches.
#[test]
fn reused_row_cap_keeps_the_newest_consolidation_rows() {
    let domain = interval_domain();
    let layout = ComponentLayout::new(vec![vec![0]], 1).unwrap();
    let region = PlanarRegion::new(domain.clone(), Vec::new())
        .unwrap()
        .with_evidence(array![[0.0], [1.0]].view())
        .unwrap();
    let options = ComponentSsoOptions {
        number_samples: 6,
        maximum_exploration_iterations: Some(0),
        maximum_consolidation_iterations: Some(4),
        reuse_previous_samples: true,
        maximum_reused_samples: Some(8),
        use_padding: false,
        shape_consolidation: None,
        retain_samples: true,
        retain_trimming_samples: true,
        ..ComponentSsoOptions::default()
    };
    // The first row of each batch is rejected, so every batch is trimmed and keeps its trimming evidence.
    let mut evaluator = |samples: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
        DesignEvaluation::new(
            Array2::from_shape_fn(
                (samples.nrows(), 1),
                |(i, _)| {
                    if i == 0 { 1.0 } else { -1.0 }
                },
            ),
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
    assert_eq!(result.n_iterations, 4);
    assert_eq!(
        result
            .iterations
            .iter()
            .map(|record| record.reused_samples)
            .collect::<Vec<_>>(),
        vec![0, 6, 8, 8]
    );
    // The reused rows of the last iteration are the newest 8 evaluated rows of the earlier iterations.
    let earlier: Vec<f64> = result.iterations[..3]
        .iter()
        .flat_map(|record| record.samples.as_ref().unwrap().column(0).to_vec())
        .collect();
    let data = result.iterations[3]
        .trimming_data
        .as_ref()
        .expect("the last batch has rejected rows, so it is trimmed");
    assert_eq!(
        data.samples.column(0).to_vec()[..8],
        earlier[earlier.len() - 8..]
    );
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
        // A pure batch needs no trim, so it holds no trimming evidence.
        let Some(data) = record.trimming_data.as_ref() else {
            continue;
        };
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
