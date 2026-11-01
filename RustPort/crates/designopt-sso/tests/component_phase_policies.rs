//! Behavioral fixtures for source phase schedules, growth adaptation, and complete convergence evidence.

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::{BoundingBoxRegion, PlanarCut, PlanarRegion, Region};
use designopt_sso::components::*;
use designopt_sso::{GrowthAdaptation, LeannessPolicy, OptimizationPhase};
use ndarray::{Array2, ArrayView2, array};

/// Return the finite unit domain and its scalar layout.
fn scalar_fixture() -> (DesignBox, ComponentLayout) {
    (
        DesignBox::new(array![0.0], array![1.0]).unwrap(),
        ComponentLayout::new(vec![vec![0]], 1).unwrap(),
    )
}

/// Return acceptable and useful labels for every supplied finite design row.
fn good_model(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    DesignEvaluation::new(
        Array2::from_elem((samples.nrows(), 1), -1.0),
        Array2::zeros((samples.nrows(), 0)),
    )
}

/// Source fixed consolidation skips every pure trim, repeats schedules, and counts padding without model calls.
#[test]
fn fixed_pure_consolidation_skips_trimming_and_repeats_schedules() {
    let (domain, layout) = scalar_fixture();
    let initial = vec![Region::BoundingBox(
        BoundingBoxRegion::new(domain.clone()).unwrap(),
    )];
    let options = ComponentSsoOptions {
        maximum_exploration_iterations: Some(0),
        maximum_consolidation_iterations: Some(3),
        consolidation_samples: Some(ComponentCountSchedule::Values(vec![2, 3])),
        minimum_padding_schedule: Some(ComponentCountSchedule::Values(vec![1, 2])),
        maximum_padding_schedule: Some(ComponentCountSchedule::Fixed(2)),
        retain_padding_samples: true,
        trimming: ComponentTrimmingOptions {
            maximum_candidates: Some(0),
            ..Default::default()
        },
        ..Default::default()
    };
    let result =
        optimize_components_seeded(&mut good_model, &initial, &domain, &layout, &options, 2)
            .unwrap();
    assert_eq!(result.n_iterations, 3);
    assert_eq!(result.evaluated_rows, 8);
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::ConsolidationComplete
    );
    assert_eq!(
        result
            .iterations
            .iter()
            .map(|r| r.generated_padding)
            .collect::<Vec<_>>(),
        vec![1, 2, 2]
    );
    assert!(
        result
            .iterations
            .iter()
            .all(|r| r.trimming_status.is_none() && !r.phase_converged && r.used_padding == 0)
    );
    assert_eq!(result.final_measure, Some(1.0));
    let invalid = ComponentSsoOptions {
        minimum_padding_schedule: Some(ComponentCountSchedule::Values(vec![0, 3])),
        maximum_padding_schedule: Some(ComponentCountSchedule::Fixed(2)),
        ..Default::default()
    };
    assert!(invalid.validate().is_err());
    let overridden = ComponentSsoOptions {
        minimum_padding: 9,
        maximum_padding: Some(1),
        minimum_padding_schedule: Some(ComponentCountSchedule::Fixed(0)),
        maximum_padding_schedule: Some(ComponentCountSchedule::Fixed(2)),
        ..Default::default()
    };
    assert!(overridden.validate().is_ok());
}

/// Consolidation's threshold controls skip-trim independently of fixed-iteration early stopping.
#[test]
fn consolidation_threshold_skips_rejected_rows_without_claiming_continuous_feasibility() {
    let (domain, layout) = scalar_fixture();
    let initial = vec![Region::BoundingBox(
        BoundingBoxRegion::new(domain.clone()).unwrap(),
    )];
    let options = ComponentSsoOptions {
        number_samples: 5,
        maximum_exploration_iterations: Some(0),
        maximum_consolidation_iterations: Some(3),
        consolidation_purity: 0.8,
        fixed_consolidation_iterations: false,
        apply_leanness: LeannessPolicy::Never,
        trimming: ComponentTrimmingOptions {
            maximum_candidates: Some(0),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut model = |samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::from_shape_fn(
                (samples.nrows(), 1),
                |(i, _)| if i == 4 { 1.0 } else { -1.0 },
            ),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    let result =
        optimize_components_seeded(&mut model, &initial, &domain, &layout, &options, 4).unwrap();
    assert_eq!(result.evaluated_rows, 5);
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::ConsolidationComplete
    );
    assert_eq!(result.iterations[0].purity, 0.8);
    assert!(result.iterations[0].trimming_status.is_none());
    assert_eq!(result.final_measure, Some(1.0));
}

/// An unfundable exploration batch does not consume consolidation's independent cap or smaller scheduled batch.
#[test]
fn phase_budgets_preserve_whole_batches_and_allow_consolidation() {
    let (domain, layout) = scalar_fixture();
    let initial = vec![Region::Planar(
        PlanarRegion::new(domain.clone(), Vec::new()).unwrap(),
    )];
    let options = ComponentSsoOptions {
        maximum_exploration_iterations: Some(4),
        maximum_consolidation_iterations: Some(4),
        exploration_samples: Some(ComponentCountSchedule::Fixed(4)),
        consolidation_samples: Some(ComponentCountSchedule::Values(vec![2, 3])),
        maximum_function_evaluations: Some(7),
        maximum_exploration_evaluations: Some(3),
        maximum_consolidation_evaluations: Some(5),
        apply_leanness: LeannessPolicy::Never,
        ..Default::default()
    };
    let result =
        optimize_components_seeded(&mut good_model, &initial, &domain, &layout, &options, 5)
            .unwrap();
    assert_eq!(result.evaluated_rows, 5);
    assert_eq!(result.evaluation_batches, 2);
    assert!(
        result
            .iterations
            .iter()
            .all(|r| r.phase == OptimizationPhase::Consolidation)
    );
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::ConsolidationComplete
    );
}

/// Stable exact geometry ends exploration only, then executes configured consolidation iterations.
#[test]
fn complete_geometry_convergence_transitions_into_consolidation() {
    let (domain, layout) = scalar_fixture();
    let initial = vec![Region::Planar(
        // This fixture requires an explicit envelope independent of later sample evidence.
        PlanarRegion::from_box(domain.clone(), domain.clone(), Vec::new()).unwrap(),
    )];
    let options = ComponentSsoOptions {
        number_samples: 4,
        growth_rate: 0.0,
        adaptive_growth: false,
        maximum_exploration_iterations: Some(5),
        maximum_consolidation_iterations: Some(1),
        fixed_exploration_iterations: false,
        exploration_geometry_tolerance: 0.0,
        shape_exploration: None,
        shape_consolidation: None,
        apply_leanness: LeannessPolicy::Never,
        ..Default::default()
    };
    let result =
        optimize_components_seeded(&mut good_model, &initial, &domain, &layout, &options, 8)
            .unwrap();
    assert_eq!(result.n_iterations, 2);
    assert!(result.iterations[0].phase_converged);
    assert_eq!(result.iterations[0].geometry_evidence[0].change, Some(0.0));
    assert_eq!(result.iterations[1].phase, OptimizationPhase::Consolidation);
    let first = Region::BoundingBox(
        BoundingBoxRegion::from_box(
            domain.clone(),
            DesignBox::new(array![0.0], array![0.5]).unwrap(),
        )
        .unwrap(),
    );
    let second = Region::BoundingBox(
        BoundingBoxRegion::from_box(
            domain.clone(),
            DesignBox::new(array![0.1], array![0.6]).unwrap(),
        )
        .unwrap(),
    );
    assert!(
        (component_geometry_change(&first, &second)
            .unwrap()
            .change
            .unwrap()
            - 0.1)
            .abs()
            < 1e-15
    );
    let changed = Region::Planar(
        PlanarRegion::new(
            domain,
            vec![PlanarCut::new(array![0.5], array![-1.0], array![1.0]).unwrap()],
        )
        .unwrap(),
    );
    let compared = component_geometry_change(&initial[0], &changed).unwrap();
    assert!(compared.complete);
    assert!((compared.change.unwrap() - 0.5).abs() < 1e-9);
    assert_eq!(compared.status, ComponentGeometryChangeStatus::Complete);
}

/// Source adaptation preserves its full-purity bypass and distinct volume, conservative, and linear factors.
#[test]
fn growth_policies_use_measured_volume_clipping_and_full_purity_bypass() {
    let mut options = ComponentSsoOptions::default();
    assert_eq!(
        adapt_component_growth(0.8, 1.0, 2.0, 1.0, 2, &options).unwrap(),
        0.8
    );
    let volume = adapt_component_growth(0.1, 0.8, 2.0, 1.0, 2, &options).unwrap();
    assert!((volume - 0.1 * (12.0_f64 / 7.0).powf(1.0 / 1.4)).abs() < 1e-14);
    options.growth_adaptation = GrowthAdaptation::VolumeConservative;
    let conservative = adapt_component_growth(0.1, 0.8, 2.0, 1.0, 2, &options).unwrap();
    assert!((conservative - 0.1 * 1.5_f64.powf(1.0 / 1.4)).abs() < 1e-14);
    options.growth_adaptation = GrowthAdaptation::Linear;
    let linear = adapt_component_growth(0.1, 0.8, 2.0, 1.0, 2, &options).unwrap();
    assert!((linear - 0.1 * 0.8 / 0.7).abs() < 1e-14);
    let native = ComponentSsoOptions::native();
    assert_eq!(
        adapt_component_growth(0.1, 1.0, 2.0, 1.0, 2, &native).unwrap(),
        0.1
    );
}
