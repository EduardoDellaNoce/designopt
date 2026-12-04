//! Max-distance hit-and-run thinning with pooled statistics: unit invariance and singular estimates.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{
    DesignBox, DesignOptError, DistanceMetricSource, HitAndRunOptions, HitAndRunResult,
    StatisticalDistance, sample_hit_and_run,
};
use ndarray::{Array1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Run a short chain with an always-true criterion, pooled standardized thinning, and no normalization.
fn pooled_chain(bounds: &DesignBox, count: usize) -> designopt_core::Result<HitAndRunResult> {
    let mut accept_all = |points: ArrayView2<'_, f64>| Ok(Array1::from_elem(points.nrows(), true));
    let options = HitAndRunOptions {
        burn_in_steps: 20,
        thinning_steps: 5,
        thinning_normalize_dimensions: false,
        thinning_distance_metric: DistanceMetricSource::Pooled(
            StatisticalDistance::StandardizedEuclidean,
        ),
        ..HitAndRunOptions::default()
    };
    sample_hit_and_run(
        bounds,
        count,
        &mut ChaCha8Rng::seed_from_u64(7),
        &mut accept_all,
        &options,
    )
}

/// Pooled standardized distance selects the same thinning states in any coordinate unit.
#[test]
fn pooled_standardized_thinning_is_invariant_to_coordinate_units() {
    // The chain runs in unit box coordinates, so one seed gives the same states in both boxes. The pooled
    // standard deviation cancels the factor 1000; a plain Euclidean selection would follow the wide coordinate.
    let unit = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let wide = DesignBox::new(array![0.0, 0.0], array![1000.0, 1.0]).unwrap();
    let first = pooled_chain(&unit, 20).unwrap().samples;
    let second = pooled_chain(&wide, 20).unwrap().samples;
    assert_eq!(first.dim(), (20, 2));
    assert_eq!(second.dim(), (20, 2));
    for (a, b) in first.rows().into_iter().zip(second.rows()) {
        assert!((b[0] / 1000.0 - a[0]).abs() <= 1e-9, "{a} versus {b}");
        assert!((b[1] - a[1]).abs() <= 1e-9, "{a} versus {b}");
    }
}

/// A pooled statistic that cannot be estimated stops the chain with an input error.
#[test]
fn pooled_thinning_reports_a_singular_statistic() {
    // The fixed second coordinate has zero pooled variance.
    let bounds = DesignBox::new(array![0.0, 2.0], array![1.0, 2.0]).unwrap();
    // The second returned sample needs the first max-distance selection.
    let result = pooled_chain(&bounds, 3);
    assert!(
        matches!(result, Err(DesignOptError::InvalidInput(_))),
        "{result:?}"
    );
}
