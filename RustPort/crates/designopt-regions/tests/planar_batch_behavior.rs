//! Preserve planar batch scores, extreme arithmetic, and ordered numerical failures.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, score_deficits};
use designopt_regions::{
    BoundingBoxRegion, CandidateRegion, GeometryStatus, PlanarCut, PlanarRegion, RegionError,
};
use ndarray::{Array2, Axis, Slice, array};

/// Finite strided queries match public scalar cut scores under both aggregate score policies.
/// Excluded backing coordinates contain NaN. Only the selected view belongs to the query.
#[test]
fn planar_batch_scores_match_scalar_queries_for_strided_points() {
    let domain = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0]).unwrap();
    let cuts = vec![
        PlanarCut::new(array![0.25, -0.5], array![3.0, -2.0], array![2.0, -4.0]).unwrap(),
        PlanarCut::new(array![-0.25, 0.25], array![-2.0, 1.0], array![4.0, -2.0]).unwrap(),
    ];
    let backing = array![
        [-0.5, f64::NAN, 0.25, f64::NAN],
        [f64::NAN, f64::NAN, f64::NAN, f64::NAN],
        [0.0, f64::NAN, -0.5, f64::NAN],
        [f64::NAN, f64::NAN, f64::NAN, f64::NAN],
        [0.5, f64::NAN, 0.75, f64::NAN],
    ];
    let selected_rows = backing.slice_axis(Axis(0), Slice::new(0, None, 2));
    let selected_columns = selected_rows.slice_axis(Axis(1), Slice::new(0, None, 2));
    let samples = selected_columns.slice_axis(Axis(0), Slice::new(0, None, -1));
    let box_region = BoundingBoxRegion::new(domain.clone()).unwrap();
    let mut deficits = Array2::zeros((samples.nrows(), cuts.len()));
    for (i, point) in samples.rows().into_iter().enumerate() {
        for (j, cut) in cuts.iter().enumerate() {
            deficits[[i, j]] = cut.deficit(point, None).unwrap();
        }
    }
    for variant in [false, true] {
        let mut expected = box_region.classify(samples).unwrap();
        let (inside, scores) = if variant {
            score_deficits(deficits.view(), None).unwrap()
        } else {
            let scores = deficits.map_axis(Axis(1), |row| {
                row.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            });
            (scores.mapv(|score| score <= 0.0), scores)
        };
        for i in 0..samples.nrows() {
            expected.is_inside[i] &= inside[i];
            expected.score[i] = expected.score[i].max(scores[i]);
        }
        let actual = PlanarRegion::new(domain.clone(), cuts.clone())
            .unwrap()
            .with_variant_score(variant)
            .classify(samples)
            .unwrap();
        assert_eq!(actual.is_inside, expected.is_inside);
        assert_eq!(
            actual.score.mapv(f64::to_bits),
            expected.score.mapv(f64::to_bits)
        );
    }
}

/// Maximum scales and minimum subnormal queries retain exact scores and zero-normal semantics.
/// The positive subnormal deficit remains an outside label. A lost product stays unavailable.
#[test]
fn planar_queries_preserve_subnormal_and_zero_normal_behavior() {
    let minimum = f64::from_bits(1);
    let domain = DesignBox::new(array![-1.0], array![1.0]).unwrap();
    let unit = PlanarCut::new(array![0.0], array![f64::MAX], array![f64::MAX]).unwrap();
    assert_eq!(
        unit.deficit(array![-f64::MAX].view(), Some(0.0))
            .unwrap()
            .to_bits(),
        f64::MAX.to_bits()
    );
    let result = PlanarRegion::new(domain.clone(), vec![unit])
        .unwrap()
        .classify(array![[-minimum], [0.0], [minimum]].view())
        .unwrap();
    assert_eq!(result.is_inside, array![false, true, true]);
    assert_eq!(
        result.score.mapv(f64::to_bits),
        array![minimum, 0.0, -minimum].mapv(f64::to_bits)
    );
    let lost = PlanarCut::new(array![0.0], array![minimum], array![1.0]).unwrap();
    let error = PlanarRegion::new(domain, vec![lost])
        .unwrap()
        .classify(array![[-0.5]].view())
        .unwrap_err();
    assert_eq!(
        error,
        RegionError::GeometryUnavailable {
            status: GeometryStatus::ArithmeticUnavailable,
            message: "a nonzero planar projection term underflowed".into(),
        }
    );
    let skip = PlanarCut::new(array![f64::MAX, 0.0], array![-0.0, 1.0], array![1.0, -0.0]).unwrap();
    assert_eq!(
        skip.deficit(array![-f64::MAX, 0.0].view(), None)
            .unwrap()
            .to_bits(),
        0.0_f64.to_bits()
    );
    let square = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0]).unwrap();
    assert!(
        PlanarRegion::new(square, vec![skip])
            .unwrap()
            .classify(array![[-f64::MAX, 0.0]].view())
            .is_ok()
    );
}

/// Batch validation precedes projections, which retain point order and then cut order.
/// Empty batches and empty cut groups keep their public labels, scores, and dimension checks.
#[test]
fn planar_batch_validation_and_first_projection_errors_stay_ordered() {
    let minimum = f64::from_bits(1);
    let domain = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0]).unwrap();
    let cuts = vec![
        PlanarCut::new(array![0.0, 0.0], array![2.0, 0.0], array![1.0, 1.0]).unwrap(),
        PlanarCut::new(array![0.0, 0.0], array![0.0, minimum], array![1.0, 1.0]).unwrap(),
    ];
    let region = PlanarRegion::new(domain.clone(), cuts).unwrap();
    for (samples, message) in [
        (
            array![[0.0, -0.5], [-f64::MAX, 0.0]],
            "a nonzero planar projection term underflowed",
        ),
        (
            array![[-f64::MAX, 0.0], [0.0, -0.5]],
            "planar projection is outside the floating-point range",
        ),
    ] {
        assert_eq!(
            region.classify(samples.view()).unwrap_err(),
            RegionError::GeometryUnavailable {
                status: GeometryStatus::ArithmeticUnavailable,
                message: message.into(),
            }
        );
    }
    assert_eq!(
        region
            .classify(array![[0.0, -0.5], [f64::NAN, 0.0]].view())
            .unwrap_err(),
        RegionError::InvalidInput("samples require finite rows of the region dimension".into())
    );
    assert!(region.classify(Array2::zeros((0, 1)).view()).is_err());
    let empty = region.classify(Array2::zeros((0, 2)).view()).unwrap();
    assert!(empty.is_inside.is_empty() && empty.score.is_empty());
    let samples = array![[0.0, 0.5], [1.0, 1.0], [2.0, 0.0]];
    let actual = PlanarRegion::new(domain.clone(), vec![])
        .unwrap()
        .classify(samples.view())
        .unwrap();
    let expected = BoundingBoxRegion::new(domain)
        .unwrap()
        .classify(samples.view())
        .unwrap();
    assert_eq!(actual.is_inside, expected.is_inside);
    assert_eq!(
        actual.score.mapv(f64::to_bits),
        expected.score.mapv(f64::to_bits)
    );
}
