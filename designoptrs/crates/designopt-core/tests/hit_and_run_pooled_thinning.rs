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
///
/// The chain runs in unit box coordinates, so the same seed gives the same states in the boxes `[0, 1]^2` and
/// `[0, 1000] x [0, 1]`. Pooled standardized distance divides each coordinate difference by the pooled standard
/// deviation of that coordinate, so the factor 1000 cancels and every selection is the same.
/// The second run's first coordinate divided by 1000 equals the first run's (absolute tolerance `1e-9`), and
/// the second coordinates are equal (same tolerance).
///
/// Regression: thinning that ignores the pooled statistics, for example a plain Euclidean selection, in which
/// the wide first coordinate dominates the distances.
#[test]
fn pooled_standardized_thinning_is_invariant_to_coordinate_units() {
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
///
/// The box `[0, 1] x [2, 2]` fixes the second coordinate, so every pooled row has the same second value and the
/// pooled variance of that coordinate is zero. The second returned sample needs the first max-distance selection,
/// which returns `InvalidInput`.
///
/// Regression: a singular estimate replaced silently by another metric or by a zero distance.
#[test]
fn pooled_thinning_reports_a_singular_statistic() {
    let bounds = DesignBox::new(array![0.0, 2.0], array![1.0, 2.0]).unwrap();
    let result = pooled_chain(&bounds, 3);
    assert!(
        matches!(result, Err(DesignOptError::InvalidInput(_))),
        "{result:?}"
    );
}
