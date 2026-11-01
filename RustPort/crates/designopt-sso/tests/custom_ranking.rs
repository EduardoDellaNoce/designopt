// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_sso::{
    BoxSsoCallbacks, BoxSsoOptions, LabelScorers, LeannessPolicy, TrimmingOrderMode,
    optimize_box_with, trimming_order_with,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[test]
fn mutable_ranking_and_ordering_preserve_deficit_labels_in_the_workflow() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    let mut evaluator = |_samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(array![[-1.0], [0.2], [1.0]], Array2::zeros((3, 0)))
    };
    let mut sampler = |_bounds: &DesignBox, _count: usize, _rng: &mut dyn rand::RngCore| {
        Ok(array![[-0.8], [0.0], [0.8]])
    };
    let mut good_calls = 0;
    let mut good = |rows: ArrayView2<'_, f64>, weights: ArrayView1<'_, f64>| {
        good_calls += 1;
        assert_eq!(rows, array![[-1.0]]);
        assert_eq!(weights, array![1.0]);
        Ok(Array1::from_elem(rows.nrows(), 100.0))
    };
    let mut bad = |rows: ArrayView2<'_, f64>, _weights: ArrayView1<'_, f64>| {
        assert_eq!(rows, array![[0.2], [1.0]]);
        Ok(Array1::from_elem(rows.nrows(), -9.0))
    };
    let mut observed_scores = Vec::new();
    let mut ordering = |scores: ArrayView1<'_, f64>| {
        observed_scores.push(scores.to_vec());
        Ok(vec![vec![1, 0]])
    };
    let result = optimize_box_with(
        &mut evaluator,
        &bounds,
        &bounds,
        &BoxSsoOptions {
            number_samples: 3,
            growth_rate: 0.0,
            maximum_exploration_iterations: Some(1),
            maximum_consolidation_iterations: Some(0),
            apply_leanness: LeannessPolicy::Never,
            save_labels: true,
            ..BoxSsoOptions::default()
        },
        &mut ChaCha8Rng::seed_from_u64(3),
        &mut BoxSsoCallbacks {
            sampler: Some(&mut sampler),
            scorers: LabelScorers {
                performance_good: Some(&mut good),
                performance_bad: Some(&mut bad),
                ..LabelScorers::default()
            },
            ordering: Some(&mut ordering),
            ..BoxSsoCallbacks::default()
        },
    )?;
    let labels = result.iterations[0].labels.as_ref().unwrap();
    assert_eq!(labels.score, array![100.0, -9.0, -9.0]);
    assert_eq!(labels.is_acceptable, array![true, false, false]);
    assert_eq!(good_calls, 1);
    assert_eq!(observed_scores, vec![vec![-9.0, -9.0]]);
    Ok(())
}

#[test]
fn custom_orders_map_selected_rows_and_reject_incomplete_permutations() -> Result<()> {
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let mut ordering = |_scores: ArrayView1<'_, f64>| Ok(vec![vec![1, 0]]);
    let orders = trimming_order_with(
        array![false, true, false, true].view(),
        array![-1.0, 2.0, -0.5, f64::INFINITY].view(),
        TrimmingOrderMode::ScoreAscendingThenDescending,
        &mut rng,
        Some(&mut ordering),
    )?;
    assert_eq!(orders, vec![vec![3, 1]]);
    let mut duplicate = |_scores: ArrayView1<'_, f64>| Ok(vec![vec![0, 0]]);
    assert!(
        trimming_order_with(
            array![true, true].view(),
            array![1.0, 2.0].view(),
            TrimmingOrderMode::ScoreAscendingThenDescending,
            &mut rng,
            Some(&mut duplicate),
        )
        .is_err()
    );
    Ok(())
}

#[test]
fn custom_ordering_also_controls_leanness_visits() -> Result<()> {
    let bounds = DesignBox::new(array![-1.0], array![1.0])?;
    let mut sampler = |_bounds: &DesignBox, _count: usize, _rng: &mut dyn rand::RngCore| {
        Ok(array![[-0.8], [0.0], [0.8]])
    };
    let mut evaluator = |_samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(array![[-1.0], [-1.0], [-1.0]], array![[1.0], [-1.0], [1.0]])
    };
    let mut no_visits = |scores: ArrayView1<'_, f64>| {
        assert_eq!(scores, array![-1.0, -1.0]);
        Ok(Vec::new())
    };
    let result = optimize_box_with(
        &mut evaluator,
        &bounds,
        &bounds,
        &BoxSsoOptions {
            number_samples: 3,
            growth_rate: 0.0,
            maximum_exploration_iterations: Some(1),
            maximum_consolidation_iterations: Some(0),
            ..BoxSsoOptions::default()
        },
        &mut ChaCha8Rng::seed_from_u64(5),
        &mut BoxSsoCallbacks {
            sampler: Some(&mut sampler),
            ordering: Some(&mut no_visits),
            ..BoxSsoCallbacks::default()
        },
    )?;
    assert_eq!(result.candidate_box, bounds);
    Ok(())
}
