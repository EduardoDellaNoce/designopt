//! Protect the stage accounting of component iteration timings.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignEvaluation, Result};
use designopt_regions::GeometryWorkPolicy;
use designopt_sso::components::{
    ComponentLayout, ComponentRegionKind, ComponentSsoOptions, initialize_component_regions,
    optimize_components_seeded,
};
use ndarray::{Array2, ArrayView2, Axis, array};

/// Every stage that ran (`Some`) in a seeded two-component planar run is finite and nonnegative. The stages do not
/// overlap, so their sum stays within the iteration total (clock slack `1e-3` s), and each total stays within the run.
/// The disk fixture `x1^2 + x2^2 - 0.5` has bad rows, so the run trims, builds shape rows, and runs leanness.
///
/// Regression: shape and order times are hidden in other stages, or a measure counts in two stages.
#[test]
fn component_stage_times_account_for_the_iteration() -> Result<()> {
    let domain = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let seed = DesignBox::new(array![-0.1, -0.1], array![0.1, 0.1])?;
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2)?;
    let initial = initialize_component_regions(
        &seed,
        &domain,
        &layout,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &GeometryWorkPolicy::default(),
    )?;
    let options = ComponentSsoOptions {
        number_samples: 30,
        maximum_exploration_iterations: Some(4),
        maximum_consolidation_iterations: Some(2),
        ..ComponentSsoOptions::default()
    };
    let mut model = |samples: ArrayView2<'_, f64>| {
        let deficits = samples.map_axis(Axis(1), |row| row.dot(&row) - 0.5);
        DesignEvaluation::new(
            deficits.insert_axis(Axis(1)),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    let result = optimize_components_seeded(&mut model, &initial, &domain, &layout, &options, 5)?;
    assert!(!result.iterations.is_empty());
    assert!(
        result
            .iterations
            .iter()
            .any(|record| record.trimming_status.is_some()),
        "the fixture must trim at least once"
    );
    for record in &result.iterations {
        let timings = &record.timings;
        let stages: Vec<f64> = [
            timings.adapt_growth_rate,
            timings.grow,
            timings.generate,
            timings.evaluate,
            timings.label,
            timings.count,
            timings.shape,
            timings.prepare,
            timings.trimming_order,
            timings.trim,
            timings.leanness,
            timings.measure,
            timings.convergence,
        ]
        .into_iter()
        .flatten()
        .collect();
        for &seconds in &stages {
            assert!(seconds.is_finite() && seconds >= 0.0, "{timings:?}");
        }
        assert!(timings.total.is_finite());
        assert!(
            stages.iter().sum::<f64>() <= timings.total + 1e-3,
            "{timings:?}"
        );
        assert!(timings.total <= result.elapsed_seconds, "{timings:?}");
    }
    Ok(())
}

/// A component stage that did not run is unavailable (`None`), not a measured zero.
///
/// Every row of the disk fixture is bad, so both exploration batches roll back, and the consolidation batch is
/// invalid. A rolled-back exploration batch grows, adapts the rate, samples, evaluates, labels, and counts. Its grown
/// regions are measured inside `grow`, so it has no `measure`, and it runs no shape, preparation, order, trim, leanness,
/// or convergence stage. The invalid consolidation batch does not grow or adapt, measures its pre-trim regions, and
/// runs none of the trimming or convergence stages either.
/// Regression: a skipped stage reads as a measured zero, or a rolled-back batch reports a convergence test.
#[test]
fn component_skipped_stages_are_unavailable_not_zero() -> Result<()> {
    let domain = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
    let seed = DesignBox::new(array![-0.1, -0.1], array![0.1, 0.1])?;
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2)?;
    let initial = initialize_component_regions(
        &seed,
        &domain,
        &layout,
        &[ComponentRegionKind::Planar, ComponentRegionKind::Planar],
        &GeometryWorkPolicy::default(),
    )?;
    let options = ComponentSsoOptions {
        number_samples: 5,
        maximum_exploration_iterations: Some(2),
        maximum_consolidation_iterations: Some(1),
        ..ComponentSsoOptions::default()
    };
    let mut all_bad = |samples: ArrayView2<'_, f64>| {
        DesignEvaluation::new(
            Array2::from_elem((samples.nrows(), 1), 1.0),
            Array2::zeros((samples.nrows(), 0)),
        )
    };
    let result = optimize_components_seeded(&mut all_bad, &initial, &domain, &layout, &options, 5)?;
    assert_eq!(result.iterations.len(), 3);
    for record in &result.iterations {
        let timings = &record.timings;
        assert!(record.rolled_back, "{timings:?}");
        for ran in [
            timings.generate,
            timings.evaluate,
            timings.label,
            timings.count,
        ] {
            assert!(ran.is_some_and(|seconds| seconds >= 0.0), "{timings:?}");
        }
        for skipped in [
            timings.shape,
            timings.prepare,
            timings.trimming_order,
            timings.trim,
            timings.leanness,
            timings.convergence,
        ] {
            assert_eq!(skipped, None, "{timings:?}");
        }
        let exploration = record.phase == designopt_sso::OptimizationPhase::Exploration;
        assert_eq!(timings.grow.is_some(), exploration, "{timings:?}");
        assert_eq!(
            timings.adapt_growth_rate.is_some(),
            exploration,
            "{timings:?}"
        );
        assert_eq!(timings.measure.is_some(), !exploration, "{timings:?}");
    }
    Ok(())
}
