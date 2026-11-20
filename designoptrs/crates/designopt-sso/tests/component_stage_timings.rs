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

/// Every stage of a seeded two-component planar run is finite and nonnegative. The stages do not overlap,
/// so their sum stays within the iteration total (clock slack `1e-3` s), and each total stays within the run.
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
        let stages = [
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
        ];
        for seconds in stages {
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
