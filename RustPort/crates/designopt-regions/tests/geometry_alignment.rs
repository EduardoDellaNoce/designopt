//! Behavior changes in evidence envelopes, bounded proofs, hull tolerances, and measure signals.

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, Array2, array};

/// Return the positive-width unit square used by the bounded geometric fixtures.
fn square() -> DesignBox {
    DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap()
}

/// An uninitialized cut region has no observed measure. Its first evidence refresh infers the retained envelope.
#[test]
fn initial_evidence_defines_an_envelope_without_replacing_explicit_seeds() {
    let domain = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let pending = Region::Planar(PlanarRegion::new(domain.clone(), vec![]).unwrap());
    assert!(pending.needs_initial_evidence());
    let undefined = estimate_measure(
        &pending,
        &MeasureOptions::default(),
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    assert_eq!(undefined.value, None);
    assert_eq!(undefined.standard_error, None);
    assert_eq!(undefined.fraction_interval, None);
    assert_eq!((undefined.sample_count, undefined.evaluations), (0, 0));
    let rows = array![[0.25], [0.75]];
    assert_eq!(
        pending.evidence_classification_rows(rows.view()).unwrap(),
        2
    );
    let refreshed = pending.with_evidence(rows.view()).unwrap();
    assert!(!refreshed.needs_initial_evidence());
    assert_eq!(refreshed.membership_box().unwrap().lower(), &array![0.25]);
    let measure = estimate_measure(
        &refreshed,
        &MeasureOptions::default(),
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    assert_eq!(measure.value, Some(0.5));
    assert_eq!(measure.fraction_interval, Some((1.0, 1.0)));
    assert_eq!(measure.measure_interval, Some((0.5, 0.5)));
    let explicit = Region::Planar(PlanarRegion::from_box(domain.clone(), domain, vec![]).unwrap());
    assert!(!explicit.needs_initial_evidence());
    assert_eq!(
        explicit
            .with_evidence(rows.view())
            .unwrap()
            .exact_measure(&GeometryWorkPolicy::default())
            .unwrap(),
        Some(1.0)
    );
}

/// Near-parallel distinct normals retain their narrow strip, and plane growth moves by the domain-unit normal.
#[test]
fn planar_pruning_preserves_distinct_normals_and_growth_uses_unit_plane_distance() {
    let cuts = vec![
        PlanarCut::new(array![0.5, 0.0], array![1.0, 0.0], array![1.0, 1.0]).unwrap(),
        PlanarCut::new(array![0.5, 1.0], array![1.0, 4e-11], array![1.0, 1.0]).unwrap(),
    ];
    let (retained, _) = prune_planar_cuts(&cuts, &square(), 1e-6, true, &[]).unwrap();
    assert_eq!(retained.len(), 2);
    let strip = PlanarRegion::from_box(square(), square(), retained).unwrap();
    assert!(
        !strip
            .classify(array![[0.5 + 2e-11, 0.0]].view())
            .unwrap()
            .is_inside[0]
    );
    let domain = DesignBox::new(array![0.0, 0.0], array![10.0, 1.0]).unwrap();
    let region = PlanarRegion::from_box(
        domain.clone(),
        domain,
        vec![PlanarCut::new(array![5.0, 0.5], array![1.0, 1.0], array![1.0, 1.0]).unwrap()],
    )
    .unwrap()
    .with_evidence(array![[0.0, 0.0], [10.0, 1.0], [5.0, 0.5]].view())
    .unwrap();
    let grown = region
        .expanded(0.1, &GeometryWorkPolicy::default())
        .unwrap();
    assert!((grown.cuts()[0].anchor()[0] - (5.0 - 10.0 / 101.0_f64.sqrt())).abs() < 1e-12);
    assert!((grown.cuts()[0].anchor()[1] - (0.5 - 0.1 / 101.0_f64.sqrt())).abs() < 1e-12);
}

/// A union proof removes a cut covered by several cuts. Strict opposing boundaries remain necessary.
#[test]
fn corner_union_proofs_obey_caps_and_update_cadence() {
    let cuts = vec![
        CornerCut::new(array![0.5, 0.8], array![true, false]).unwrap(),
        CornerCut::new(array![0.4, 0.7], array![true, true]).unwrap(),
        CornerCut::new(array![0.5, 0.5], array![true, true]).unwrap(),
    ];
    assert_eq!(
        prune_corner_cuts_detailed(&cuts, &square(), 100_000)
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        prune_corner_cuts_detailed(&cuts, &square(), 1)
            .unwrap()
            .len(),
        3
    );
    let region = CornerRemovalRegion::from_box(square(), square(), cuts)
        .unwrap()
        .with_options(CornerRegionOptions {
            check_redundancy_cadence: 1,
            ..Default::default()
        })
        .unwrap()
        .with_evidence(array![[0.0, 0.0], [1.0, 1.0]].view())
        .unwrap();
    let refreshed = region
        .updated(
            Array2::zeros((0, 2)).view(),
            &[],
            false,
            &GeometryWorkPolicy::default(),
        )
        .unwrap();
    assert_eq!(refreshed.cuts().len(), 3);
    let changed = refreshed
        .updated(
            Array2::zeros((0, 2)).view(),
            &[CornerCut::new(array![0.1, 0.1], array![false, false]).unwrap()],
            false,
            &GeometryWorkPolicy::default(),
        )
        .unwrap();
    assert_eq!(changed.cuts().len(), 3);
    let interval = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let opposing = vec![
        CornerCut::new(array![0.5], array![true]).unwrap(),
        CornerCut::new(array![0.5], array![false]).unwrap(),
    ];
    assert_eq!(
        prune_corner_cuts_detailed(&opposing, &interval, 100)
            .unwrap()
            .len(),
        2
    );
}

/// Pure admission accessors match the final evidence pass and the actual distinct proposal directions.
#[test]
fn native_cut_admission_counts_match_prepared_operations() {
    let domain = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let rows = array![[0.0], [0.55], [1.0]];
    let region = Region::Planar(
        PlanarRegion::from_box(domain.clone(), domain, vec![])
            .unwrap()
            .with_evidence(rows.view())
            .unwrap(),
    );
    let keep = array![false, false, true];
    let options = PlanarTrimmingOptions {
        tolerance: Some(0.2),
        ..Default::default()
    };
    assert_eq!(
        region
            .proposal_classification_rows(
                rows.view(),
                0,
                keep.view(),
                &options,
                &Default::default(),
                &Default::default()
            )
            .unwrap(),
        3
    );
    let proposals = region
        .propose_trimming(
            rows.view(),
            0,
            keep.view(),
            &options,
            &Default::default(),
            &Default::default(),
        )
        .unwrap();
    assert_eq!(proposals.len(), 1);
    match &proposals[0].cut {
        RegionCut::Planar(cut) => assert_eq!(cut.anchor(), &array![0.5]),
        _ => unreachable!(),
    }
    assert_eq!(proposals[0].removal, array![true, false, false]);
    let cuts = vec![proposals[0].cut.clone()];
    let cost = region
        .trimming_classification_rows(rows.view(), keep.view(), &cuts, false, &Default::default())
        .unwrap();
    let updated = region
        .apply_trimmings(rows.view(), keep.view(), &cuts, &Default::default())
        .unwrap();
    assert_eq!(cost, updated.definition().unwrap().samples().nrows());
    assert_eq!(
        region
            .proposal_classification_rows(
                rows.view(),
                0,
                array![false, false, false].view(),
                &options,
                &Default::default(),
                &Default::default()
            )
            .unwrap(),
        0
    );
}

/// Pending hulls grow as boxes and postpone corner expansion until a real refit needs the seed.
#[test]
fn pending_hulls_preserve_box_seeds_and_enforce_first_fit_corner_limits() {
    let policy = GeometryWorkPolicy::default();
    let seed = DesignBox::new(array![0.3, 0.3], array![0.7, 0.7]).unwrap();
    let pending = ConvexHullRegion::from_box(square(), seed, &policy).unwrap();
    assert!(!pending.is_fitted());
    assert_eq!(pending.vertices().nrows(), 0);
    assert!((pending.exact_measure(&policy).unwrap().unwrap() - 0.16).abs() < 1e-14);
    let grown = pending.expanded(0.1, &policy).unwrap();
    assert!(!grown.is_fitted());
    assert!((grown.exact_measure(&policy).unwrap().unwrap() - 0.36).abs() < 1e-14);
    let domain = DesignBox::new(Array1::zeros(17), Array1::ones(17)).unwrap();
    let high = ConvexHullRegion::from_box(domain.clone(), domain, &policy).unwrap();
    assert!(matches!(
        high.refit(
            Array2::zeros((0, 17)).view(),
            Array1::from_vec(vec![]).view(),
            &policy
        ),
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::WorkLimit,
            ..
        })
    ));
}

/// Explicit zero uses fitted outward support offsets. Optional weights change ranking while retaining labels.
#[test]
fn hull_tolerance_and_weights_preserve_generators_and_membership_labels() {
    let points = array![[0.1, 0.1], [0.9, 0.2], [0.3, 0.9], [0.4, 0.4]];
    let hull = ConvexHullRegion::fit_with_options(
        square(),
        points.view(),
        array![true, true, true, true].view(),
        &Default::default(),
        HullRegionOptions {
            classification_tolerance: Some(0.0),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        hull.classify(points.view())
            .unwrap()
            .is_inside
            .iter()
            .all(|value| *value)
    );
    let domain = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let hull = ConvexHullRegion::fit_with_options(
        domain,
        array![[0.25], [0.75]].view(),
        array![true, true].view(),
        &Default::default(),
        HullRegionOptions {
            classification_tolerance: Some(0.0),
            scoring: RegionScoringOptions {
                enabled: true,
                weights: Some(array![3.0]),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    let classification = hull.classify(array![[0.5], [1.0]].view()).unwrap();
    assert_eq!(classification.is_inside, array![true, false]);
    assert!((classification.score[1] - 0.75).abs() < 1e-14);
    let expanded_membership = hull
        .with_options(HullRegionOptions {
            classification_tolerance: Some(0.25),
            ..Default::default()
        })
        .unwrap();
    assert!(
        expanded_membership
            .classify(array![[1.0]].view())
            .unwrap()
            .is_inside[0]
    );
}

/// Wilson intervals keep positive uncertainty at zero or full hits. Cached estimates avoid new membership work.
#[test]
fn wilson_intervals_and_measure_cache_retain_truthful_evidence() {
    let zero = wilson_interval(0, 20, 0.95).unwrap();
    let full = wilson_interval(20, 20, 0.95).unwrap();
    assert_eq!(zero.0, 0.0);
    assert_eq!(full.1, 1.0);
    assert!((zero.1 - 0.1611251580528194).abs() < 1e-12);
    assert!((full.0 - (1.0 - zero.1)).abs() < 1e-14);
    let cut = PlanarCut::new(array![0.5, 0.0], array![1.0, 0.0], array![1.0, 1.0]).unwrap();
    let region = PlanarRegion::from_box(square(), square(), vec![cut]).unwrap();
    let options = MeasureOptions {
        number_samples: Some(20),
        ..Default::default()
    };
    let first = estimate_measure(&region, &options, &Default::default()).unwrap();
    let cached = estimate_measure(
        &region,
        &MeasureOptions {
            confidence_level: 0.9,
            ..options.clone()
        },
        &Default::default(),
    )
    .unwrap();
    assert_eq!(cached.value, first.value);
    assert!(cached.cache_hit);
    assert_eq!(cached.evaluations, 0);
    assert_ne!(cached.fraction_interval, first.fraction_interval);
    let refreshed = estimate_measure(
        &region,
        &MeasureOptions {
            refresh: true,
            ..options
        },
        &Default::default(),
    )
    .unwrap();
    assert!(!refreshed.cache_hit);
    assert_eq!(refreshed.evaluations, 20);
}

/// Rounded endpoint comparison is explicit, and pending boxes do not enumerate high-dimensional corners.
#[test]
fn comparison_precision_controls_box_descriptions_without_corner_expansion() {
    let domain = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let boxed = |upper| {
        Region::BoundingBox(
            BoundingBoxRegion::from_box(
                domain.clone(),
                DesignBox::new(array![0.0], array![upper]).unwrap(),
            )
            .unwrap(),
        )
    };
    let first = boxed(0.6);
    let second = boxed(0.6 + 1e-13);
    assert_eq!(
        geometry_change(&first, &second, &Default::default()).unwrap(),
        0.0
    );
    assert!(
        geometry_change(
            &first,
            &second,
            &GeometryWorkPolicy {
                precision_digits: 15,
                ..Default::default()
            }
        )
        .unwrap()
            > 0.0
    );
    let domain = DesignBox::new(Array1::zeros(50), Array1::ones(50)).unwrap();
    let seed = DesignBox::new(Array1::from_elem(50, 0.5), Array1::from_elem(50, 0.5)).unwrap();
    let pending =
        Region::ConvexHull(ConvexHullRegion::from_box(domain, seed, &Default::default()).unwrap());
    assert_eq!(
        geometry_change(
            &pending,
            &pending,
            &GeometryWorkPolicy {
                maximum_cells: Some(0),
                ..Default::default()
            }
        )
        .unwrap(),
        0.0
    );
}
