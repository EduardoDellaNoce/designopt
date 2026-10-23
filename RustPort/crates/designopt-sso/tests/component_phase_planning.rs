//! Automatic component phase allocation from repeat-last schedules and whole-batch row budgets.

use designopt_core::{DesignBox, DesignEvaluation};
use designopt_regions::{BoundingBoxRegion, Region};
use designopt_sso::components::*;
use designopt_sso::{LeannessPolicy, OptimizationPhase};
use ndarray::{Array2, ArrayView2, array};

/// Missing phase limits use the source allocation priority and repeat scheduled tails without iteration.
#[test]
fn automatic_phase_counts_follow_explicit_budget_and_total_allocation_rules() {
    assert_eq!(
        ComponentSsoOptions::default().phase_iterations().unwrap(),
        (20, 20)
    );
    let total = ComponentSsoOptions {
        maximum_iterations: Some(5),
        ..Default::default()
    };
    assert_eq!(total.phase_iterations().unwrap(), (2, 3));
    let explicit = ComponentSsoOptions {
        maximum_exploration_iterations: Some(7),
        ..Default::default()
    };
    assert_eq!(explicit.phase_iterations().unwrap(), (7, 33));
    let long_explicit = ComponentSsoOptions {
        maximum_exploration_iterations: Some(50),
        ..Default::default()
    };
    assert_eq!(long_explicit.phase_iterations().unwrap(), (50, 0));
    let divided = ComponentSsoOptions {
        maximum_function_evaluations: Some(17),
        sample_schedule: Some(ComponentCountSchedule::Values(vec![2, 3])),
        ..Default::default()
    };
    assert_eq!(divided.phase_iterations().unwrap(), (3, 3));
    let mut scheduled = ComponentSsoOptions {
        maximum_function_evaluations: Some(23),
        maximum_exploration_iterations: Some(2),
        exploration_samples: Some(ComponentCountSchedule::Values(vec![2, 5])),
        consolidation_samples: Some(ComponentCountSchedule::Values(vec![3, 4])),
        ..Default::default()
    };
    assert_eq!(scheduled.phase_iterations().unwrap(), (2, 4));
    scheduled.maximum_exploration_iterations = None;
    scheduled.maximum_consolidation_iterations = Some(3);
    assert_eq!(scheduled.phase_iterations().unwrap(), (3, 3));
    let largest = ComponentSsoOptions {
        number_samples: 1,
        maximum_function_evaluations: Some(usize::MAX),
        ..Default::default()
    };
    assert_eq!(
        largest.phase_iterations().unwrap(),
        (usize::MAX / 2, usize::MAX - usize::MAX / 2)
    );
}

/// Competing allocation sources and unrepresentable explicit sums are invalid before model work starts.
#[test]
fn phase_count_conflicts_return_input_errors() {
    for options in [
        ComponentSsoOptions {
            maximum_iterations: Some(8),
            maximum_exploration_iterations: Some(3),
            maximum_consolidation_iterations: Some(4),
            ..Default::default()
        },
        ComponentSsoOptions {
            maximum_iterations: Some(8),
            maximum_exploration_iterations: Some(3),
            maximum_function_evaluations: Some(20),
            ..Default::default()
        },
        ComponentSsoOptions {
            maximum_iterations: Some(8),
            maximum_consolidation_iterations: Some(9),
            ..Default::default()
        },
        ComponentSsoOptions {
            maximum_iterations: Some(usize::MAX),
            maximum_exploration_iterations: Some(usize::MAX),
            maximum_consolidation_iterations: Some(1),
            ..Default::default()
        },
    ] {
        assert!(options.phase_iterations().is_err());
    }
    let explicit = ComponentSsoOptions {
        maximum_iterations: Some(7),
        maximum_exploration_iterations: Some(3),
        maximum_consolidation_iterations: Some(4),
        maximum_function_evaluations: Some(1),
        ..Default::default()
    };
    assert_eq!(explicit.phase_iterations().unwrap(), (3, 4));
}

/// Automatic counts preserve budget reservations, actual model rows, and the zero-funded versus explicit-zero stop distinction.
#[test]
fn planned_phase_work_uses_only_funded_complete_batches() {
    let domain = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let initial = vec![Region::BoundingBox(
        BoundingBoxRegion::new(domain.clone()).unwrap(),
    )];
    let layout = ComponentLayout::new(vec![vec![0]], 1).unwrap();
    let options = ComponentSsoOptions {
        maximum_function_evaluations: Some(10),
        exploration_samples: Some(ComponentCountSchedule::Fixed(2)),
        consolidation_samples: Some(ComponentCountSchedule::Fixed(3)),
        adaptive_growth: false,
        growth_rate: 0.0,
        shape_exploration: None,
        shape_consolidation: None,
        use_padding: false,
        apply_leanness: LeannessPolicy::Never,
        ..Default::default()
    };
    let mut model = |samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::zeros((samples.nrows(), 0)),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    let result =
        optimize_components_seeded(&mut model, &initial, &domain, &layout, &options, 31).unwrap();
    assert_eq!(result.evaluated_rows, 7);
    assert_eq!(result.n_iterations, 3);
    assert_eq!(
        result
            .iterations
            .iter()
            .map(|r| (r.phase, r.number_samples))
            .collect::<Vec<_>>(),
        vec![
            (OptimizationPhase::Exploration, 2),
            (OptimizationPhase::Exploration, 2),
            (OptimizationPhase::Consolidation, 3)
        ]
    );
    let zero_funded = ComponentSsoOptions {
        maximum_function_evaluations: Some(1),
        ..Default::default()
    };
    let result =
        optimize_components_seeded(&mut model, &initial, &domain, &layout, &zero_funded, 31)
            .unwrap();
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::EvaluationLimit
    );
    assert_eq!(result.evaluated_rows, 0);
    let explicit_zero = ComponentSsoOptions {
        maximum_exploration_iterations: Some(0),
        maximum_consolidation_iterations: Some(0),
        ..zero_funded
    };
    let result =
        optimize_components_seeded(&mut model, &initial, &domain, &layout, &explicit_zero, 31)
            .unwrap();
    assert_eq!(
        result.termination_reason,
        ComponentTerminationReason::NotRun
    );
}
