//! Protects the batched Monte Carlo measure estimate: the batch size bounds memory and changes no estimate.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, array};

/// Every evaluation batch size gives the same Monte Carlo estimate, and each estimate records its batch size.
///
/// A planar region on `[0, 1]^2` with the cut `x + y <= 1`, which has no exact measure, is estimated with 1000 rows
/// and seed 5, with `refresh` (otherwise every call after the first is a cache hit that draws no row). The
/// batch sizes None, 1, 7, 1000, and 5000 each classify 1000 rows and give equal values, inside counts, standard
/// errors, and intervals, compared exactly. A cache hit and the exact measure of the uncut region draw no row and
/// still echo the request.
/// A zero batch size is an input error.
///
/// Regression: batching must bound memory without changing the estimate.
#[test]
fn measure_estimate_does_not_depend_on_evaluation_batch_size() {
    let domain = DesignBox::new(Array1::zeros(2), Array1::ones(2)).unwrap();
    let cut = PlanarCut::new(array![0.5, 0.5], array![-1.0, -1.0], Array1::ones(2)).unwrap();
    let region = PlanarRegion::from_box(domain.clone(), domain, vec![cut]).unwrap();
    let policy = GeometryWorkPolicy::default();
    let options = |evaluation_batch_size: Option<usize>| MeasureOptions {
        number_samples: Some(1000),
        seed: 5,
        refresh: true,
        evaluation_batch_size,
        ..Default::default()
    };
    let reference = estimate_measure(&region, &options(None), &policy).unwrap();
    assert_eq!(reference.evaluations, 1000);
    assert!(!reference.exact);
    for batch_size in [None, Some(1), Some(7), Some(1000), Some(5000)] {
        let estimate = estimate_measure(&region, &options(batch_size), &policy).unwrap();
        assert_eq!(estimate.evaluations, 1000, "batch {batch_size:?}");
        assert_eq!(estimate.evaluation_batch_size, batch_size);
        assert_eq!(estimate.value, reference.value, "batch {batch_size:?}");
        assert_eq!(estimate.inside_count, reference.inside_count);
        assert_eq!(estimate.standard_error, reference.standard_error);
        assert_eq!(estimate.fraction_interval, reference.fraction_interval);
        assert_eq!(estimate.measure_interval, reference.measure_interval);
    }
    let cached = MeasureOptions {
        refresh: false,
        ..options(Some(7))
    };
    let hit = estimate_measure(&region, &cached, &policy).unwrap();
    assert!(hit.cache_hit);
    assert_eq!(hit.evaluation_batch_size, Some(7));
    assert_eq!(hit.value, reference.value);
    let uncut =
        PlanarRegion::from_box(region.bounds().clone(), region.bounds().clone(), vec![]).unwrap();
    let exact = estimate_measure(&uncut, &options(Some(7)), &policy).unwrap();
    assert!(exact.exact);
    assert_eq!(exact.evaluation_batch_size, Some(7));
    assert!(matches!(
        estimate_measure(&region, &options(Some(0)), &policy),
        Err(RegionError::InvalidInput(message)) if message == "evaluation_batch_size must be positive"
    ));
}
