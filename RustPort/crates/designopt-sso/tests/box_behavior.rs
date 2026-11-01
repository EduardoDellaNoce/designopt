//! Protect box trimming, work budgets, evidence, replay, and callback behavior.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_sso::*;
use ndarray::{Array2, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Return one signed interval requirement per finite design and no physical requirements.
fn interval_evaluator(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let deficit = Array2::from_shape_fn((samples.nrows(), 1), |(i, _)| samples[[i, 0]].abs() - 0.5);
    DesignEvaluation::new(deficit, Array2::zeros((samples.nrows(), 0)))
}

#[test]
fn full_trim_removes_rejections_and_protects_viable_rows() -> Result<()> {
    let samples = array![[-0.8], [-0.2], [0.2], [0.8]];
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    let result = trim_box(
        samples.view(),
        array![false, true, true, false].view(),
        &[vec![0, 3], vec![3, 0]],
        &bounds,
        &TrimOptions::default(),
    )?;
    assert_eq!(result.candidate_box.lower(), &array![-0.5]);
    assert_eq!(result.candidate_box.upper(), &array![0.5]);
    assert_eq!(result.residual_exclusions, 0);
    assert!(result.search_complete);
    assert_eq!(result.passes_completed, 6);
    assert_eq!(result.measure, 1.0);
    Ok(())
}

#[test]
fn fixed_coordinates_and_coincident_rows_keep_truthful_exclusion_evidence() -> Result<()> {
    let samples = array![[-0.8, 0.0], [-0.2, 0.0], [0.2, 0.0], [0.8, 0.0]];
    let bounds = DesignBox::new(array![-1.0, 0.0], array![1.0, 0.0])?;
    let result = trim_box(
        samples.view(),
        array![false, true, true, false].view(),
        &[vec![0, 3]],
        &bounds,
        &TrimOptions::default(),
    )?;
    assert_eq!(result.measure, 0.0);
    assert_eq!(result.residual_exclusions, 0);
    assert_eq!(
        result.candidate_box.contains(samples.view())?,
        array![false, true, true, false]
    );
    let coincident = array![[0.0], [0.0]];
    let result = trim_box(
        coincident.view(),
        array![true, false].view(),
        &[vec![1]],
        &DesignBox::new(array![-1.0], array![1.0])?,
        &TrimOptions::default(),
    )?;
    assert_eq!(result.residual_exclusions, 1);
    assert!(result.search_complete);
    Ok(())
}

#[test]
fn trimming_cap_reports_an_incomplete_search() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    let result = trim_box(
        array![[-0.8], [0.0], [0.8]].view(),
        array![false, true, false].view(),
        &[vec![0, 2], vec![2, 0]],
        &bounds,
        &TrimOptions {
            maximum_passes: Some(1),
            ..TrimOptions::default()
        },
    )?;
    assert_eq!(result.passes_completed, 1);
    assert!(!result.search_complete);
    Ok(())
}

#[test]
fn equal_scores_preserve_original_order_in_both_directions() -> Result<()> {
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let orders = trimming_order(
        array![true, true, true].view(),
        array![2.0, 2.0, 1.0].view(),
        TrimmingOrderMode::ScoreAscendingThenDescending,
        &mut rng,
    )?;
    assert_eq!(orders, vec![vec![2, 0, 1], vec![0, 1, 2]]);
    Ok(())
}

#[test]
fn whole_batch_budget_and_history_retention_do_not_change_work_or_geometry() -> Result<()> {
    let domain = DesignBox::new(array![-1.0], array![1.0])?;
    let initial = DesignBox::new(array![0.0], array![0.0])?;
    let mut options = BoxSsoOptions {
        number_samples: 20,
        maximum_function_evaluations: Some(45),
        maximum_exploration_iterations: Some(2),
        maximum_consolidation_iterations: Some(2),
        ..BoxSsoOptions::default()
    };
    let result = optimize_box_seeded(&mut interval_evaluator, &initial, &domain, &options, 7)?;
    assert_eq!(result.evaluated_rows, 40);
    assert_eq!(result.evaluation_batches, 2);
    assert_eq!(result.n_iterations, 2);
    assert_eq!(
        result.termination_reason,
        SsoTerminationReason::EvaluationLimit
    );
    assert_eq!(result.iterations.len(), 2);
    assert!(result.random_provenance.is_some());
    options.retain_history = false;
    let lean_result = optimize_box_seeded(&mut interval_evaluator, &initial, &domain, &options, 7)?;
    assert_eq!(lean_result.candidate_box, result.candidate_box);
    assert_eq!(lean_result.evaluated_rows, result.evaluated_rows);
    assert!(lean_result.iterations.is_empty());
    Ok(())
}

#[test]
fn invalid_consolidation_sample_rolls_back_and_does_not_claim_convergence() -> Result<()> {
    let domain = DesignBox::new(array![-1.0], array![1.0])?;
    let initial = DesignBox::new(array![-0.1], array![0.1])?;
    let mut evaluator = |samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::ones((samples.nrows(), 1)),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    let result = optimize_box_seeded(
        &mut evaluator,
        &initial,
        &domain,
        &BoxSsoOptions {
            maximum_exploration_iterations: Some(0),
            maximum_consolidation_iterations: Some(5),
            fixed_consolidation_iterations: false,
            ..BoxSsoOptions::default()
        },
        7,
    )?;
    assert_eq!(result.candidate_box, initial);
    assert_eq!(result.n_iterations, 1);
    assert_eq!(
        result.termination_reason,
        SsoTerminationReason::NoValidSample
    );
    assert!(result.iterations[0].rolled_back);
    Ok(())
}

#[test]
fn progress_observes_iterations_without_history_and_can_stop() -> Result<()> {
    let domain = DesignBox::new(array![-1.0], array![1.0])?;
    let initial = DesignBox::new(array![0.0], array![0.0])?;
    let mut observations = 0;
    let mut progress = |record: &BoxIterationRecord| {
        observations += 1;
        assert_eq!(record.number_samples, 10);
        observations == 2
    };
    let result = optimize_box_with(
        &mut interval_evaluator,
        &initial,
        &domain,
        &BoxSsoOptions {
            number_samples: 10,
            retain_history: false,
            ..BoxSsoOptions::default()
        },
        &mut ChaCha8Rng::seed_from_u64(7),
        &mut BoxSsoCallbacks {
            progress: Some(&mut progress),
            measure: None,
            ..BoxSsoCallbacks::default()
        },
    )?;
    assert_eq!(observations, 2);
    assert_eq!(result.n_iterations, 2);
    assert_eq!(result.termination_reason, SsoTerminationReason::Stopped);
    assert!(result.iterations.is_empty());
    Ok(())
}

#[test]
fn requirement_spaces_separate_acceptance_usefulness_and_physical_rejection() -> Result<()> {
    let evaluation = DesignEvaluation::new(
        array![[-1.0], [1.0], [-1.0], [1.0]],
        array![[-1.0], [-1.0], [f64::INFINITY], [1.0]],
    )?;
    let labels = label_evaluation(&evaluation, RequirementSpace::Omega2)?;
    assert_eq!(labels.is_acceptable, array![true, false, true, false]);
    assert_eq!(labels.is_useful, array![true, true, false, false]);
    let labels = label_evaluation(&evaluation, RequirementSpace::Omega3)?;
    assert_eq!(labels.is_acceptable, array![true, false, true, true]);
    assert_eq!(labels.is_useful, array![true, true, false, false]);
    Ok(())
}

#[test]
fn overflowing_domain_width_does_not_hide_relative_endpoint_motion() -> Result<()> {
    let domain = DesignBox::new(array![-1e308], array![1e308])?;
    let initial = DesignBox::new(array![0.0], array![0.0])?;
    let mut evaluator = |samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::zeros((samples.nrows(), 0)),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    let options = BoxSsoOptions {
        number_samples: 2,
        maximum_exploration_iterations: Some(1),
        maximum_consolidation_iterations: Some(0),
        fixed_exploration_iterations: false,
        apply_leanness: LeannessPolicy::Never,
        ..BoxSsoOptions::default()
    };
    let result = optimize_box_seeded(&mut evaluator, &initial, &domain, &options, 7)?;
    assert_eq!(
        result.termination_reason,
        SsoTerminationReason::IterationLimit
    );
    assert!(result.candidate_box.lower()[0] < -1.9e307);
    assert!(result.candidate_box.upper()[0] > 1.9e307);
    Ok(())
}

#[test]
fn custom_sampler_is_checked_before_the_evaluator_runs() -> Result<()> {
    let domain = DesignBox::new(array![-1.0], array![1.0])?;
    let initial = DesignBox::new(array![0.0], array![0.0])?;
    let mut model_calls = 0;
    let mut evaluator = |samples: ArrayView2<'_, f64>| {
        model_calls += 1;
        interval_evaluator(samples)
    };
    let mut sampler = |_bounds: &DesignBox, count: usize, _rng: &mut dyn rand::RngCore| {
        Ok(Array2::from_elem((count, 1), 2.0))
    };
    let result = optimize_box_with(
        &mut evaluator,
        &initial,
        &domain,
        &BoxSsoOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(7),
        &mut BoxSsoCallbacks {
            sampler: Some(&mut sampler),
            ..BoxSsoCallbacks::default()
        },
    );
    assert!(result.is_err());
    assert_eq!(model_calls, 0);
    Ok(())
}

#[test]
fn custom_scoring_changes_rankings_without_changing_requirement_labels() -> Result<()> {
    use designopt_core::{DeficitScoringPolicy, GoodScorePolicy};
    let evaluation =
        DesignEvaluation::new(array![[-0.5, -1.0], [-0.1, -2.0]], Array2::zeros((2, 0)))?;
    let labels = label_evaluation_with_policy(
        &evaluation,
        RequirementSpace::Omega2,
        &DeficitScoringPolicy {
            good: GoodScorePolicy::WorstCase,
            ..DeficitScoringPolicy::default()
        },
        &DeficitScoringPolicy::default(),
        Some(array![2.0, 1.0].view()),
        None,
    )?;
    assert_eq!(labels.is_acceptable, array![true, true]);
    // Target named good scores divide nonpositive margins by their positive ranking weights.
    assert_eq!(labels.score, array![-0.25, -0.05]);
    Ok(())
}

#[test]
fn contextual_box_work_limit_preserves_partial_composite_evidence_and_leaf_counts() -> Result<()> {
    use designopt_sso::evaluation::MultiFidelityEvaluator;
    use designopt_sso::model_work::{LeafEvaluator, ModelWorkContext, ModelWorkPolicy};
    let domain = DesignBox::new(array![-1.0], array![1.0])?;
    let initial = DesignBox::new(array![0.0], array![0.0])?;
    let low = |samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::from_elem((samples.nrows(), 1), -1.0),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    let mut high_calls = 0;
    let high = |samples: ArrayView2<'_, f64>| {
        high_calls += 1;
        interval_evaluator(samples)
    };
    let decision = |samples: ArrayView2<'_, f64>, _low: &DesignEvaluation| {
        Ok(ndarray::Array1::from_elem(samples.nrows(), true))
    };
    let mut evaluator =
        MultiFidelityEvaluator::new(LeafEvaluator::new(low), LeafEvaluator::new(high), decision);
    let mut context = ModelWorkContext::new(ModelWorkPolicy {
        maximum_rows: Some(3),
    });
    let result = optimize_box_with_work(
        &mut evaluator,
        &initial,
        &domain,
        &BoxSsoOptions {
            number_samples: 2,
            ..BoxSsoOptions::default()
        },
        &mut ChaCha8Rng::seed_from_u64(7),
        &mut context,
        &mut BoxSsoCallbacks::default(),
    )?;
    assert_eq!(result.termination_reason, SsoTerminationReason::NotRun);
    assert_eq!(
        result.termination_reasons,
        vec![
            SsoTerminationReason::NotRun,
            SsoTerminationReason::WorkLimit
        ]
    );
    assert_eq!(result.candidate_box, initial);
    assert_eq!(result.evaluated_rows, 0);
    assert_eq!(result.n_iterations, 0);
    assert_eq!(result.evaluation_batches, 1);
    assert_eq!(result.model_work.unwrap().low_rows, 2);
    assert_eq!(result.model_work.unwrap().high_rows, 0);
    assert!(!result.partial_evaluation.is_empty());
    assert_eq!(high_calls, 0);
    Ok(())
}

#[test]
fn strict_tolerance_keeps_representable_motion_in_an_overflowing_domain() -> Result<()> {
    let domain = DesignBox::new(array![-1e308], array![1.7e308])?;
    let initial = DesignBox::new(array![8.6e307], array![1.7e308])?;
    let mut evaluator = |samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::zeros((samples.nrows(), 0)),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    let options = BoxSsoOptions {
        number_samples: 2,
        growth_rate: 3e-17,
        exploration_geometry_tolerance: 0.0,
        fixed_exploration_iterations: false,
        maximum_exploration_iterations: Some(1),
        maximum_consolidation_iterations: Some(0),
        apply_leanness: LeannessPolicy::Never,
        ..BoxSsoOptions::default()
    };
    let result = optimize_box_seeded(&mut evaluator, &initial, &domain, &options, 7)?;
    assert_ne!(result.candidate_box.lower()[0], initial.lower()[0]);
    assert_eq!(
        result.termination_reason,
        SsoTerminationReason::IterationLimit
    );
    Ok(())
}

#[test]
fn retained_trimming_evidence_describes_the_lean_geometry_and_measure() -> Result<()> {
    let domain = DesignBox::new(array![-1.0], array![1.0])?;
    let mut sampler = |_bounds: &DesignBox, _count: usize, _rng: &mut dyn rand::RngCore| {
        Ok(array![[-0.8], [0.0], [0.8]])
    };
    let mut evaluator = |_samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(array![[-1.0], [-1.0], [-1.0]], array![[1.0], [-1.0], [1.0]])
    };
    let options = BoxSsoOptions {
        number_samples: 3,
        growth_rate: 0.0,
        maximum_exploration_iterations: Some(1),
        maximum_consolidation_iterations: Some(0),
        save_candidate_box_after_trim: true,
        ..BoxSsoOptions::default()
    };
    let result = optimize_box_with(
        &mut evaluator,
        &domain,
        &domain,
        &options,
        &mut ChaCha8Rng::seed_from_u64(7),
        &mut BoxSsoCallbacks {
            sampler: Some(&mut sampler),
            ..BoxSsoCallbacks::default()
        },
    )?;
    let record = &result.iterations[0];
    let trimming = record.trimming.as_ref().unwrap();
    assert_eq!(
        trimming.candidate_box,
        record.candidate_box_after_trim.as_ref().unwrap().clone()
    );
    assert_eq!(trimming.measure, record.measure_after);
    assert_eq!(trimming.candidate_box.lower(), &array![-0.4]);
    assert_eq!(trimming.candidate_box.upper(), &array![0.4]);
    assert_eq!(trimming.measure, 0.8);
    Ok(())
}
