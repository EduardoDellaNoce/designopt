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

/// An invalid consolidation batch records its own measure before the trim, and the accepted measure after the rollback.
/// Regression: both values held the accepted measure, so the batch's useful fraction was lost.
#[test]
fn invalid_consolidation_batch_records_its_own_measure_before_the_trim() -> Result<()> {
    let domain = DesignBox::new(array![-1.0], array![1.0])?;
    let initial = DesignBox::new(array![-0.25], array![0.25])?;
    // No row is physically feasible, so no row is useful, and the batch's useful fraction is zero.
    let mut evaluator = |samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::zeros((samples.nrows(), 0)),
            Array2::ones((samples.nrows(), 1)),
        )
    };
    let result = optimize_box_seeded(
        &mut evaluator,
        &initial,
        &domain,
        &BoxSsoOptions {
            maximum_exploration_iterations: Some(0),
            maximum_consolidation_iterations: Some(1),
            ..BoxSsoOptions::default()
        },
        7,
    )?;
    assert!(result.iterations[0].rolled_back);
    assert_eq!(result.iterations[0].measure_before, 0.0);
    assert_eq!(result.iterations[0].measure_after, 0.5);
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
        Some(array![2.0, 1.0].view()),
    )?;
    assert_eq!(labels.is_acceptable, array![true, true]);
    // Target named good scores divide nonpositive margins by their positive ranking weights.
    assert_eq!(labels.score, array![-0.25, -0.05]);
    Ok(())
}

/// Protects the physical labels without a physical score. The first row has physical deficits whose
/// default score overflows (the violation norm of two `f64::MAX` values). Labeling must still return
/// the sign labels, because no output holds a physical score.
#[test]
fn physical_labels_need_no_representable_physical_score() -> Result<()> {
    let evaluation = DesignEvaluation::new(
        array![[-1.0], [-1.0], [-1.0]],
        array![[f64::MAX, f64::MAX], [-1.0, f64::NEG_INFINITY], [0.0, -2.0]],
    )?;
    let labels = label_evaluation(&evaluation, RequirementSpace::Omega1)?;
    assert_eq!(labels.is_physically_feasible, array![false, true, true]);
    assert_eq!(labels.is_acceptable, array![false, true, true]);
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

/// A trimmer that returns its input box with the measure 1.25, a complete search, and no pass.
/// It reports no residual exclusion, so the workflow must recount them.
struct KeepInputBox;

impl BoxTrimmer for KeepInputBox {
    /// Return the input box unchanged, so the trimmed box differs from the lean box of the iteration.
    fn trim(
        &mut self,
        _samples: ArrayView2<'_, f64>,
        _viable: ndarray::ArrayView1<'_, bool>,
        _orders: &[Vec<usize>],
        candidate: &DesignBox,
        _options: &TrimOptions,
        _measure: &BoxMeasure<'_>,
    ) -> Result<TrimResult> {
        Ok(TrimResult {
            candidate_box: candidate.clone(),
            measure: 1.25,
            passes_completed: 0,
            search_complete: true,
            residual_exclusions: 0,
            residual_exclusion_indices: Vec::new(),
        })
    }
}

/// The trimming evidence of a box record describes the trimmed box before iteration leanness, and the after-trim
/// fields describe the accepted lean box. Row 2 is bad and physically infeasible, so it is neither acceptable nor
/// useful. It stays inside the trimmed box `[-1, 1]` and counts as a residual exclusion. Leanness keeps rows 0 and 1
/// and moves the upper face to `0.5 * 0.8 + 0.5 * 0.0 = 0.4`; the default measure is `1.4 * 1` (relative `1e-12`).
/// Hand check: purity `2/3` is above `minimum_purity_reset = 0.15`, so the batch does not roll back.
///
/// Regression: iteration leanness overwrites the trimming evidence.
#[test]
fn retained_trimming_evidence_describes_the_trimmed_box() -> Result<()> {
    let domain = DesignBox::new(array![-1.0], array![1.0])?;
    let mut sampler = |_bounds: &DesignBox, _count: usize, _rng: &mut dyn rand::RngCore| {
        Ok(array![[-0.8], [0.0], [0.8]])
    };
    let mut evaluator = |_samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(array![[-1.0], [-1.0], [1.0]], array![[-1.0], [-1.0], [1.0]])
    };
    let options = BoxSsoOptions {
        number_samples: 3,
        growth_rate: 0.0,
        maximum_exploration_iterations: Some(1),
        maximum_consolidation_iterations: Some(0),
        save_candidate_box_after_trim: true,
        ..BoxSsoOptions::default()
    };
    let mut trimmer = KeepInputBox;
    let result = optimize_box_with(
        &mut evaluator,
        &domain,
        &domain,
        &options,
        &mut ChaCha8Rng::seed_from_u64(7),
        &mut BoxSsoCallbacks {
            sampler: Some(&mut sampler),
            trimmer: Some(&mut trimmer),
            ..BoxSsoCallbacks::default()
        },
    )?;
    let record = &result.iterations[0];
    assert!(!record.rolled_back);
    let trimming = record.trimming.as_ref().unwrap();
    assert_eq!(trimming.candidate_box, domain);
    assert_eq!(trimming.measure, 1.25);
    assert_eq!(trimming.residual_exclusions, 1);
    let accepted = record.candidate_box_after_trim.as_ref().unwrap();
    assert_eq!(accepted.lower(), &array![-1.0]);
    assert_eq!(accepted.upper(), &array![0.4]);
    assert!((record.measure_after - 1.4).abs() <= 1e-12 * 1.4);
    Ok(())
}
