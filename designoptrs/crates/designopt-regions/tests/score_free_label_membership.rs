//! Score-free label queries of box, hull, and planar regions give the labels of the scored membership.
//!
//! They protect against a label path that disagrees with `classify` on faces, planes, hull vertices,
//! or signed zeros, and they record the relaxed error contract of `inside_labels`: arithmetic that only
//! the scores or a skipped cut need no longer fails a label query.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, Array2, array, concatenate};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Return random rows in a slightly larger box than the unit domain, with dyadic rows on faces and planes.
fn query_rows(rng: &mut ChaCha8Rng, dimension: usize) -> Array2<f64> {
    let mut rows = Array2::from_shape_fn((300, dimension), |_| rng.random_range(-0.25..1.25));
    for i in 0..150 {
        for j in 0..dimension {
            rows[[i, j]] = f64::from(rng.random_range(0_u8..9)) / 8.0;
        }
    }
    rows[[0, 0]] = -0.0;
    rows
}

/// Planar, hull, and box label queries equal the `is_inside` labels of `classify` in two and three coordinates.
/// It protects against an early stop or a box test that changes a label at a face, a plane, or a vertex.
#[test]
fn labels_without_score_equal_scored_labels() {
    let mut rng = ChaCha8Rng::seed_from_u64(17);
    let policy = GeometryWorkPolicy::default();
    for dimension in [2_usize, 3] {
        let domain = DesignBox::new(Array1::zeros(dimension), Array1::ones(dimension)).unwrap();
        let envelope = DesignBox::new(
            Array1::from_elem(dimension, 0.125),
            Array1::from_elem(dimension, 0.875),
        )
        .unwrap();
        let rows = query_rows(&mut rng, dimension);

        // Planar cuts with dyadic anchors and normals, so some grid rows lie exactly on a plane.
        let cuts: Vec<PlanarCut> = (0..5)
            .map(|_| {
                let anchor = Array1::from_shape_fn(dimension, |_| {
                    f64::from(rng.random_range(2_u8..7)) / 8.0
                });
                let normal =
                    Array1::from_shape_fn(dimension, |_| f64::from(rng.random_range(-2_i8..3)));
                let normal = if normal.iter().all(|value| *value == 0.0) {
                    Array1::ones(dimension)
                } else {
                    normal
                };
                PlanarCut::new(anchor, normal, Array1::ones(dimension)).unwrap()
            })
            .collect();
        let planar = PlanarRegion::from_box(domain.clone(), envelope.clone(), cuts).unwrap();
        let scored = planar.classify(rows.view()).unwrap().is_inside;
        assert_eq!(planar.inside_labels(rows.view()).unwrap(), scored);
        for (include_envelope, tolerance) in [(false, None), (true, Some(0.0)), (false, Some(0.01))]
        {
            assert_eq!(
                planar
                    .inside_labels_with_options(rows.view(), include_envelope, tolerance)
                    .unwrap(),
                planar
                    .classify_with_options(rows.view(), include_envelope, tolerance)
                    .unwrap()
                    .is_inside,
                "planar dimension {dimension}, envelope {include_envelope}, tolerance {tolerance:?}"
            );
        }

        // A hull of random interior rows. Its vertices are query rows too, so rows on facets take part.
        let evidence = Array2::from_shape_fn((20, dimension), |_| rng.random_range(0.1..0.9));
        let hull = ConvexHullRegion::fit(
            domain.clone(),
            evidence.view(),
            Array1::from_elem(20, true).view(),
            &policy,
        )
        .unwrap();
        let hull_rows = concatenate![ndarray::Axis(0), rows.view(), hull.vertices().view()];
        let scored = hull.classify(hull_rows.view()).unwrap().is_inside;
        let labels = hull.inside_labels(hull_rows.view()).unwrap();
        assert_eq!(labels, scored, "hull dimension {dimension}");
        assert!(labels.iter().any(|inside| *inside) && labels.iter().any(|inside| !*inside));

        let pending =
            ConvexHullRegion::from_box(domain.clone(), envelope.clone(), &policy).unwrap();
        assert_eq!(
            pending.inside_labels(rows.view()).unwrap(),
            pending.classify(rows.view()).unwrap().is_inside
        );

        let bounding = BoundingBoxRegion::from_box(domain, envelope).unwrap();
        assert_eq!(
            bounding.inside_labels(rows.view()).unwrap(),
            bounding.classify(rows.view()).unwrap().is_inside
        );
        // The owned variant dispatches to the same label paths.
        let owned = Region::Planar(planar);
        assert_eq!(
            owned.inside_labels(rows.view()).unwrap(),
            owned.classify(rows.view()).unwrap().is_inside
        );
    }
}

/// A label query skips the box score and the cuts after the first removing cut, so their arithmetic
/// failures no longer fail it, while `classify` still reports them. Invalid rows stay input errors.
/// It protects the relaxed error contract of `inside_labels` and the label agreement on such rows.
#[test]
fn label_queries_skip_score_and_skipped_cut_arithmetic() {
    // A box of width 1e-300: the face score of a far row overflows, the label does not.
    let domain = DesignBox::new(array![-1e10], array![1e10]).unwrap();
    let thin =
        BoundingBoxRegion::from_box(domain, DesignBox::new(array![0.0], array![1e-300]).unwrap())
            .unwrap();
    let far = array![[1e10], [0.0]];
    assert!(matches!(
        thin.classify(far.view()),
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::ArithmeticUnavailable,
            ..
        })
    ));
    assert_eq!(thin.inside_labels(far.view()).unwrap(), array![false, true]);

    // The first cut removes the row. The deficit of the second cut lies outside the floating-point range.
    let unit = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let removing = PlanarCut::new(array![0.5, 0.5], array![1.0, 0.0], array![1.0, 1.0]).unwrap();
    // Its two projection terms, 0.75 * 1.5e308 and 1.0 * 1.5e308, are finite, but their sum is not.
    let huge =
        PlanarCut::new(array![1.0, 1.0], array![1.5e308, 1.5e308], array![1.0, 1.0]).unwrap();
    let planar = PlanarRegion::from_box(unit.clone(), unit, vec![removing, huge]).unwrap();
    let row = array![[0.25, 0.0]];
    assert!(matches!(
        planar.classify(row.view()),
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::ArithmeticUnavailable,
            ..
        })
    ));
    assert_eq!(planar.inside_labels(row.view()).unwrap(), array![false]);

    // Rows of the wrong width or with a nonfinite value stay invalid input on the label path.
    assert!(matches!(
        thin.inside_labels(array![[f64::NAN]].view()),
        Err(RegionError::InvalidInput(_))
    ));
    assert!(matches!(
        planar.inside_labels(array![[0.5]].view()),
        Err(RegionError::InvalidInput(_))
    ));
}
