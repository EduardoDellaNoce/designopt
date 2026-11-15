//! Behavioral regressions for numerical comparison and initial measurement stop signals.

use designopt_core::{DesignBox, DesignEvaluation};
use designopt_regions::{
    BoundingBoxRegion, CandidateRegion, GeometryStatus, MeasureOptions, Region,
};
use designopt_sso::components::*;
use ndarray::{Array2, ArrayView2, array};

/// Rounded component descriptions can coincide while the raw endpoint metric retains its underflow guard.
#[test]
fn rounded_component_geometry_keeps_the_raw_endpoint_underflow_guard_separate() {
    let domain = DesignBox::new(array![-5e307], array![5e307]).unwrap();
    let first = Region::BoundingBox(
        BoundingBoxRegion::from_box(
            domain.clone(),
            DesignBox::new(array![0.0], array![1e-100]).unwrap(),
        )
        .unwrap(),
    );
    let second = Region::BoundingBox(
        BoundingBoxRegion::from_box(domain, DesignBox::new(array![0.0], array![2e-100]).unwrap())
            .unwrap(),
    );
    assert!(
        designopt_core::box_relative_change(
            first.sampling_box(),
            second.sampling_box(),
            first.bounds(),
        )
        .is_err()
    );
    let evidence = component_geometry_change(&first, &second).unwrap();
    // Target precision_digits=12 intentionally compares rounded normalized descriptions.
    assert_eq!(evidence.change, Some(0.0));
    assert!(evidence.complete);
    assert_eq!(evidence.status, ComponentGeometryChangeStatus::Complete);
    let identical = component_geometry_change(&first, &first).unwrap();
    assert_eq!(identical.change, Some(0.0));
    assert!(identical.complete);
}

/// Initial measure limits return unchanged regions and typed ordinary stops without fabricated measures or work.
#[test]
fn initial_measure_failure_preserves_regions_and_typed_empty_work_evidence() {
    let domain = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let layout = ComponentLayout::new(vec![vec![0]], 1).unwrap();
    let initial = vec![Region::BoundingBox(
        BoundingBoxRegion::new(domain.clone()).unwrap(),
    )];
    let options = ComponentSsoOptions {
        maximum_exploration_iterations: Some(1),
        maximum_consolidation_iterations: Some(0),
        trimming: ComponentTrimmingOptions {
            measure: MeasureOptions {
                prefer_exact: false,
                number_samples: Some(4),
                maximum_membership_rows: Some(0),
                ..Default::default()
            },
            ..Default::default()
        },
        ..Default::default()
    };
    let mut calls = 0;
    let mut model = |samples: ArrayView2<'_, f64>| {
        calls += 1;
        DesignEvaluation::new(
            Array2::zeros((samples.nrows(), 0)),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    let result =
        optimize_components_seeded(&mut model, &initial, &domain, &layout, &options, 18).unwrap();
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::NotRun
    );
    assert_eq!(result.geometry_status, Some(GeometryStatus::WorkLimit));
    assert_eq!(result.final_measure, None);
    assert!(result.final_component_measures.is_empty());
    assert_eq!(
        result.candidate_regions[0].sampling_box(),
        initial[0].sampling_box()
    );
    assert_eq!(
        result.initial_regions[0].sampling_box(),
        initial[0].sampling_box()
    );
    assert_eq!(result.n_iterations, 0);
    assert_eq!(result.evaluated_rows, 0);
    assert_eq!(result.evaluation_batches, 0);
    assert_eq!(result.sampler_proposals, 0);
    assert_eq!(result.leanness_candidates, 0);
    assert_eq!(result.leanness_cuts, 0);
    assert!(result.iterations.is_empty());
    assert!(result.random_provenance.is_some());
    // Each exact component size fits f64. Their product does not.
    let local = DesignBox::new(array![0.0], array![1e200]).unwrap();
    let large = DesignBox::new(array![0.0, 0.0], array![1e200, 1e200]).unwrap();
    let large_layout = ComponentLayout::new(vec![vec![0], vec![1]], 2).unwrap();
    let large_regions = vec![
        Region::BoundingBox(BoundingBoxRegion::new(local.clone()).unwrap()),
        Region::BoundingBox(BoundingBoxRegion::new(local).unwrap()),
    ];
    let unavailable = optimize_components_seeded(
        &mut model,
        &large_regions,
        &large,
        &large_layout,
        &ComponentSsoOptions::default(),
        18,
    )
    .unwrap();
    assert_eq!(
        unavailable.termination_reason,
        ComponentTerminationReason::NotRun
    );
    assert_eq!(
        unavailable.geometry_status,
        Some(GeometryStatus::ArithmeticUnavailable)
    );
    assert_eq!(unavailable.final_measure, None);
    assert!(unavailable.final_component_measures.is_empty());
    assert_eq!(unavailable.evaluated_rows, 0);
    assert_eq!(calls, 0);
}
