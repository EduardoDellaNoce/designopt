//! `keep_defining_rows_only` bounds the evidence of box and hull regions without changing the update.
//!
//! It protects against a reduced record that changes the fitted box or hull, its membership, its
//! shape rows, or its classification planes, and against evidence that still grows with the option.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, Array2, Axis};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Return random rows of the unit square and mixed labels: inside a disk whose radius shrinks with `step`.
fn update_rows(rng: &mut ChaCha8Rng, step: usize) -> (Array2<f64>, Array1<bool>) {
    let rows = Array2::from_shape_fn((120, 2), |_| rng.random::<f64>());
    let radius = 0.45 - 0.03 * step as f64;
    let labels = Array1::from_iter(
        rows.rows()
            .into_iter()
            .map(|row| (row[0] - 0.5).hypot(row[1] - 0.5) <= radius),
    );
    (rows, labels)
}

/// Return the evidence rows marked as shape rows, in stored order.
fn shape_rows(definition: &RegionDefinition) -> Array2<f64> {
    let rows: Vec<usize> = (0..definition.samples().nrows())
        .filter(|&i| definition.is_shape()[i])
        .collect();
    definition.samples().select(Axis(0), &rows)
}

/// A box with `keep_defining_rows_only` fits the same box as the default box in every update, keeps the shape
/// rows of the first update, and keeps at most `6 * d` rows, while the default evidence grows.
#[test]
fn box_option_keeps_the_box_and_bounds_its_evidence() {
    let mut rng = ChaCha8Rng::seed_from_u64(5);
    let policy = GeometryWorkPolicy::default();
    let domain = DesignBox::new(Array1::zeros(2), Array1::ones(2)).unwrap();
    let start = BoundingBoxRegion::from_box(domain.clone(), domain).unwrap();
    assert!(!start.options().keep_defining_rows_only);
    let mut plain = Region::BoundingBox(start.clone());
    let mut bounded = Region::BoundingBox(
        start
            .with_options(BoxRegionOptions {
                keep_defining_rows_only: true,
                ..Default::default()
            })
            .unwrap(),
    );
    let queries = Array2::from_shape_fn((400, 2), |_| rng.random_range(-0.1..1.1));
    for step in 0..6 {
        let (rows, labels) = update_rows(&mut rng, step);
        plain = plain
            .apply_trimmings(rows.view(), labels.view(), &[], &policy)
            .unwrap();
        bounded = bounded
            .apply_trimmings(rows.view(), labels.view(), &[], &policy)
            .unwrap();
        assert_eq!(plain.sampling_box(), bounded.sampling_box(), "step {step}");
        assert_eq!(
            plain.classify(queries.view()).unwrap(),
            bounded.classify(queries.view()).unwrap()
        );
        let (full, kept) = (plain.definition().unwrap(), bounded.definition().unwrap());
        if step == 0 {
            assert_eq!(shape_rows(full), shape_rows(kept));
        }
        assert!(kept.samples().nrows() <= 12, "step {step}");
        assert!(full.samples().nrows() > 100 * (step + 1), "step {step}");
    }
}

/// A hull with `keep_defining_rows_only` keeps the vertices, the planes, the measure, and the membership of its
/// refit. Rebuilding the planes from the reduced record gives the same planes. Later evidence stays bounded.
#[test]
fn hull_option_keeps_the_refit_record_and_bounds_its_evidence() {
    let mut rng = ChaCha8Rng::seed_from_u64(9);
    let policy = GeometryWorkPolicy::default();
    let domain = DesignBox::new(Array1::zeros(2), Array1::ones(2)).unwrap();
    let options = HullRegionOptions {
        keep_defining_rows_only: true,
        ..Default::default()
    };
    let start = ConvexHullRegion::from_box(domain.clone(), domain, &policy).unwrap();
    let queries = Array2::from_shape_fn((400, 2), |_| rng.random_range(-0.1..1.1));
    let (rows, labels) = update_rows(&mut rng, 0);
    let full = start.refit(rows.view(), labels.view(), &policy).unwrap();
    let kept = start
        .clone()
        .with_options(options.clone())
        .unwrap()
        .refit(rows.view(), labels.view(), &policy)
        .unwrap();
    assert_eq!(full.vertices(), kept.vertices());
    assert_eq!(full.classification_planes(), kept.classification_planes());
    assert_eq!(
        full.exact_measure(&policy).unwrap(),
        kept.exact_measure(&policy).unwrap()
    );
    assert_eq!(
        full.classify(queries.view()).unwrap(),
        kept.classify(queries.view()).unwrap()
    );
    let (full_record, kept_record) = (full.definition().unwrap(), kept.definition().unwrap());
    assert_eq!(shape_rows(full_record), shape_rows(kept_record));
    assert!(kept_record.samples().nrows() < full_record.samples().nrows());
    // The reduced record places the same classification planes again.
    let rebuilt = kept.clone().with_options(options).unwrap();
    assert_eq!(
        rebuilt.classification_planes(),
        kept.classification_planes()
    );

    let (mut plain, mut bounded) = (full, kept);
    for step in 1..5 {
        let (rows, labels) = update_rows(&mut rng, step);
        plain = plain.refit(rows.view(), labels.view(), &policy).unwrap();
        bounded = bounded.refit(rows.view(), labels.view(), &policy).unwrap();
        let limit = bounded.vertices().nrows() + 4 + bounded.facets().len();
        assert!(bounded.definition().unwrap().samples().nrows() <= limit);
        assert!(plain.definition().unwrap().samples().nrows() > 100 * (step + 1));
    }
}
