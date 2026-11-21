//! Protect the built-in leanness order option of box and component runs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, DesignOptError, Result};
use designopt_regions::GeometryWorkPolicy;
use designopt_sso::components::{
    ComponentLayout, ComponentRegionKind, ComponentSsoOptions, ComponentTrimData,
    ComponentTrimmingOptions, initialize_component_regions, make_components_lean,
};
use designopt_sso::{
    BoxOrdering, BoxSsoCallbacks, BoxSsoOptions, LeannessPolicy, TrimmingOrderMode,
    optimize_box_seeded, optimize_box_with,
};
use ndarray::{ArrayView1, ArrayView2, Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// The shared error text of a leanness order with two orders.
const TWO_ORDER_MESSAGE: &str =
    "leanness_order must give one order: score-ascending, score-descending, or random";

/// Return whether a result is the input error of a leanness order with two orders.
fn is_two_order_error<T>(result: Result<T>) -> bool {
    matches!(result, Err(DesignOptError::InvalidInput(message)) if message == TWO_ORDER_MESSAGE)
}

/// Return the physical disk fixture: performance deficit `x1^2 + x2^2 - 0.5` and physical feasibility deficit
/// `x2 - 0.3`. Rows above `x2 = 0.3` are good but not useful, so leanness has rows to remove.
fn physical_disk(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let performance = samples.map_axis(Axis(1), |row| row.dot(&row) - 0.5);
    let physical = samples.column(1).mapv(|x2| x2 - 0.3);
    DesignEvaluation::new(
        performance.insert_axis(Axis(1)),
        physical.insert_axis(Axis(1)),
    )
}

/// A leanness order with two orders is the shared input error in box options, component options, and direct
/// component leanness, before any evaluation.
///
/// Regression: leanness accepts the two-order mode, or reports it with another message.
#[test]
fn two_order_leanness_is_an_input_error() -> Result<()> {
    let box_options = BoxSsoOptions {
        leanness_order: TrimmingOrderMode::ScoreAscendingThenDescending,
        ..BoxSsoOptions::default()
    };
    assert!(is_two_order_error(box_options.validate()));
    let domain = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let seed = DesignBox::new(array![-0.1, -0.1], array![0.1, 0.1])?;
    let mut calls = 0;
    let mut counted = |samples: ArrayView2<'_, f64>| {
        calls += 1;
        physical_disk(samples)
    };
    assert!(is_two_order_error(optimize_box_seeded(
        &mut counted,
        &seed,
        &domain,
        &box_options,
        0
    )));
    assert_eq!(calls, 0);

    let mut component_options = ComponentSsoOptions::default();
    component_options.trimming.leanness_order = TrimmingOrderMode::ScoreAscendingThenDescending;
    assert!(is_two_order_error(component_options.validate()));
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2)?;
    let regions = initialize_component_regions(
        &domain,
        &domain,
        &layout,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &GeometryWorkPolicy::default(),
    )?;
    let data = ComponentTrimData {
        samples: array![[0.0, 0.0], [0.5, 0.5]],
        acceptable: array![true, true],
        useful: array![true, false],
        score: array![-1.0, -0.5],
        is_auxiliary: array![false, false],
    };
    let trimming = ComponentTrimmingOptions {
        leanness_order: TrimmingOrderMode::ScoreAscendingThenDescending,
        ..ComponentTrimmingOptions::default()
    };
    assert!(is_two_order_error(make_components_lean(
        &regions, &layout, &data, &trimming
    )));
    Ok(())
}

/// The built-in descending leanness order equals a `leanness_ordering` callback that returns the stable
/// descending permutation, in a seeded box run where leanness removes rows.
///
/// Both runs draw the same samples, because neither order draws from the run generator, so every record and the
/// final box must agree. A third run with the default ascending order selects other boxes in this fixture, so the
/// comparison detects an ignored option. Tolerance: exact.
/// Regression: the leanness order ignores the option and keeps ascending scores.
#[test]
fn descending_leanness_equals_an_equivalent_callback() -> Result<()> {
    let domain = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let seed = DesignBox::new(array![-0.1, -0.1], array![0.1, 0.1])?;
    let options = BoxSsoOptions {
        number_samples: 40,
        maximum_exploration_iterations: Some(4),
        maximum_consolidation_iterations: Some(2),
        apply_leanness: LeannessPolicy::Always,
        save_candidate_box_after_trim: true,
        ..BoxSsoOptions::default()
    };
    let descending = optimize_box_seeded(
        &mut physical_disk,
        &seed,
        &domain,
        &BoxSsoOptions {
            leanness_order: TrimmingOrderMode::ScoreDescending,
            ..options.clone()
        },
        11,
    )?;
    // A stable sort keeps equal scores in row order, as the built-in order does.
    let mut stable_descending = |scores: ArrayView1<'_, f64>| -> Result<Vec<Vec<usize>>> {
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|a, b| scores[*b].partial_cmp(&scores[*a]).unwrap());
        Ok(vec![order])
    };
    let callback = optimize_box_with(
        &mut physical_disk,
        &seed,
        &domain,
        &options,
        &mut ChaCha8Rng::seed_from_u64(11),
        &mut BoxSsoCallbacks {
            leanness_ordering: Some(&mut stable_descending as &mut dyn BoxOrdering),
            ..BoxSsoCallbacks::default()
        },
    )?;
    assert_eq!(descending.candidate_box, callback.candidate_box);
    assert_eq!(descending.iterations.len(), callback.iterations.len());
    for (first, second) in descending.iterations.iter().zip(&callback.iterations) {
        assert_eq!(first.measure_after, second.measure_after);
        assert_eq!(
            first.candidate_box_after_trim,
            second.candidate_box_after_trim
        );
    }
    // The fixture gives leanness rows that are not useful, and the default ascending order selects other boxes,
    // so the comparison can detect an ignored option.
    assert!(
        descending
            .iterations
            .iter()
            .any(|record| record.number_useful < record.number_samples)
    );
    let ascending = optimize_box_seeded(&mut physical_disk, &seed, &domain, &options, 11)?;
    assert!(
        ascending
            .iterations
            .iter()
            .zip(&descending.iterations)
            .any(
                |(first, second)| first.candidate_box_after_trim != second.candidate_box_after_trim
            )
    );
    Ok(())
}
