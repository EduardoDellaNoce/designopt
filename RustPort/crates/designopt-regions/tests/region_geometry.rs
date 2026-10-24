//! Behavioral fixtures for native region geometry, evidence, and bounded sampling.

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, Array2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Construct the unit square used by the finite geometric fixtures.
fn square_domain() -> DesignBox {
    DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap()
}

/// A real triangle hull excludes its envelope's missing corner and reports triangle area.
#[test]
fn triangle_hull_keeps_geometric_membership_and_area() {
    let points = array![[0., 0.], [1., 0.], [0., 1.], [0.2, 0.2], [1., 1.]];
    let region = ConvexHullRegion::fit(
        square_domain(),
        points.view(),
        array![true, true, true, true, false].view(),
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    let classification = region
        .classify(array![[0.2, 0.2], [0.8, 0.8], [0.5, 0.5], [0., 0.]].view())
        .unwrap();
    assert_eq!(classification.is_inside, array![true, false, true, true]);
    assert!(
        (region
            .exact_measure(&GeometryWorkPolicy::default())
            .unwrap()
            .unwrap()
            - 0.5)
            .abs()
            < 1e-12
    );
    assert!(!region.definition().unwrap().is_inside()[4]);
}

/// The incremental algorithm supports full dimension, interior rows, and explicit degeneracy signals.
#[test]
fn general_dimension_hulls_report_real_volume_and_rank_failures() {
    let policy = GeometryWorkPolicy::default();
    for dimension in 1..=5 {
        let domain = DesignBox::new(Array1::zeros(dimension), Array1::ones(dimension)).unwrap();
        let mut simplex = Array2::zeros((dimension + 2, dimension));
        for j in 0..dimension {
            simplex[[j + 1, j]] = 1.0;
            simplex[[dimension + 1, j]] = 0.25 / dimension as f64;
        }
        let hull = ConvexHullRegion::fit(
            domain.clone(),
            simplex.view(),
            Array1::from_elem(simplex.nrows(), true).view(),
            &policy,
        )
        .unwrap();
        let factorial = (1..=dimension).product::<usize>() as f64;
        assert!((hull.exact_measure(&policy).unwrap().unwrap() - 1.0 / factorial).abs() < 1e-11);
        if dimension <= 5 {
            let cube = ConvexHullRegion::from_box(domain.clone(), domain.clone(), &policy).unwrap();
            assert!((cube.exact_measure(&policy).unwrap().unwrap() - 1.0).abs() < 1e-10);
        }
    }
    let error = ConvexHullRegion::fit(
        square_domain(),
        array![[0., 0.], [0.5, 0.5], [1., 1.]].view(),
        array![true, true, true].view(),
        &policy,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        RegionError::GeometryUnavailable {
            status: GeometryStatus::Degenerate,
            ..
        }
    ));
    let limited = GeometryWorkPolicy {
        maximum_facets: Some(2),
        ..policy
    };
    assert!(matches!(
        ConvexHullRegion::fit(
            square_domain(),
            array![[0., 0.], [1., 0.], [0., 1.]].view(),
            array![true, true, true].view(),
            &limited
        ),
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::WorkLimit,
            ..
        })
    ));
}

/// Half-space and strict-corner boundaries remain retained while evidence follows actual geometry.
#[test]
fn cuts_keep_boundaries_and_compute_real_geometry() {
    let domain = square_domain();
    let policy = GeometryWorkPolicy::default();
    let cut = PlanarCut::new(array![1., 0.], array![-1., -1.], array![1., 1.]).unwrap();
    let planar = PlanarRegion::from_box(domain.clone(), domain.clone(), vec![cut])
        .unwrap()
        .with_evidence(array![[0., 0.], [1., 0.], [0.9, 0.9]].view())
        .unwrap();
    assert_eq!(
        planar.definition().unwrap().is_inside(),
        &array![true, true, false]
    );
    assert!(
        (planar
            .convex_hull(&policy)
            .unwrap()
            .exact_measure(&policy)
            .unwrap()
            .unwrap()
            - 0.5)
            .abs()
            < 1e-12
    );
    let corner = CornerRemovalRegion::from_box(
        domain.clone(),
        domain,
        vec![CornerCut::new(array![0.5, 0.5], array![true, true]).unwrap()],
    )
    .unwrap()
    .with_options(CornerRegionOptions {
        growth_direction: CornerGrowthDirection::Diagonal,
        ..Default::default()
    })
    .unwrap()
    .with_evidence(Array2::zeros((0, 2)).view())
    .unwrap();
    assert_eq!(
        corner
            .classify(array![[0.5, 0.8], [0.8, 0.5], [0.8, 0.8], [0.2, 0.2]].view())
            .unwrap()
            .is_inside,
        array![true, true, false, true]
    );
    assert!((corner.exact_measure(&policy).unwrap().unwrap() - 0.75).abs() < 1e-12);
    let grown = corner.expanded(0.1, &policy).unwrap();
    let removed_side = 0.5 - 0.1 / 2.0_f64.sqrt();
    assert!(
        (grown.exact_measure(&policy).unwrap().unwrap() - (1.0 - removed_side * removed_side))
            .abs()
            < 1e-12
    );
    let limited = GeometryWorkPolicy {
        maximum_cells: Some(2),
        ..policy
    };
    assert!(matches!(
        corner.exact_measure(&limited),
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::WorkLimit,
            ..
        })
    ));
    let external_anchor = PlanarCut::new(array![-5., 5.], array![1., 1.], array![1., 1.]).unwrap();
    let external = PlanarRegion::new(square_domain(), vec![external_anchor])
        .unwrap()
        .with_evidence(array![[0., 0.], [0.2, 0.2]].view())
        .unwrap();
    let expanded = external
        .expanded(0.1, &GeometryWorkPolicy::default())
        .unwrap();
    assert!(
        expanded
            .classify(array![[0., 0.], [0.2, 0.2]].view())
            .unwrap()
            .is_inside
            .iter()
            .all(|v| *v)
    );
    assert!(expanded.definition().unwrap().samples().nrows() >= 2);
    let tiny_domain = DesignBox::new(array![0.0], array![f64::from_bits(2)]).unwrap();
    let tiny = CornerRemovalRegion::from_box(
        tiny_domain.clone(),
        tiny_domain,
        vec![CornerCut::new(array![0.0], array![true]).unwrap()],
    )
    .unwrap();
    assert_eq!(
        tiny.exact_measure(&GeometryWorkPolicy::default()).unwrap(),
        Some(0.0)
    );
}

/// Underflowing geometric coefficients and outside ranking scores remain unavailable, rather than false boundaries.
#[test]
fn unrepresentable_geometry_does_not_report_false_membership_scores() {
    assert!(PlanarCut::new(array![0.0, 0.0], array![1e-300, 1.0], array![1e300, 1.0]).is_err());
    let huge = DesignBox::new(array![0.0], array![1e308]).unwrap();
    let region = BoundingBoxRegion::new(huge).unwrap();
    assert!(matches!(
        region.classify(array![[-f64::from_bits(1)]].view()),
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::ArithmeticUnavailable,
            ..
        })
    ));
}

/// Large normal/scale factors do not erase a representable small outside deficit.
#[test]
fn scaled_planar_projection_keeps_representable_deficits() {
    let cut = PlanarCut::new(array![0.0], array![1e200], array![1e200]).unwrap();
    let domain = DesignBox::new(array![-1e-200], array![1e-200]).unwrap();
    assert_eq!(
        cut.deficit(array![-1e-200].view(), Some(0.0)).unwrap(),
        1e-200
    );
    let region = PlanarRegion::new(domain, vec![cut]).unwrap();
    let classification = region
        .classify(array![[-1e-200], [0.0], [1e-200]].view())
        .unwrap();
    assert_eq!(classification.is_inside, array![false, true, true]);
    assert!(classification.score[0] > 0.0);
    let lost = PlanarCut::new(array![0.0], array![1e-200], array![1.0]).unwrap();
    assert!(matches!(
        lost.deficit(array![-1e-200].view(), Some(0.0)),
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::ArithmeticUnavailable,
            ..
        })
    ));
}

/// Rejection limits retain truthful partial output; repeated measure requests use an isolated seed.
#[test]
fn sampling_limits_and_seeded_measure_remain_truthful() {
    let cut = PlanarCut::new(array![0.25, 0.], array![-1., 0.], array![1., 1.]).unwrap();
    let region = Region::Planar(
        PlanarRegion::from_box(square_domain(), square_domain(), vec![cut]).unwrap(),
    );
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let result = sample_rejection(
        &region,
        100,
        &mut rng,
        &RegionSamplingOptions {
            maximum_proposals: Some(4),
            retain_history: true,
            ..RegionSamplingOptions::default()
        },
    )
    .unwrap();
    assert_eq!(result.termination, RegionSamplingTermination::ProposalLimit);
    assert_eq!(result.attempted_count, 4);
    assert!(result.samples.nrows() <= 4);
    assert!(
        region
            .classify(result.samples.view())
            .unwrap()
            .is_inside
            .iter()
            .all(|v| *v)
    );
    let options = MeasureOptions {
        number_samples: Some(20_000),
        ..MeasureOptions::default()
    };
    let a = estimate_measure(&region, &options, &GeometryWorkPolicy::default()).unwrap();
    let b = estimate_measure(&region, &options, &GeometryWorkPolicy::default()).unwrap();
    assert_eq!(a.value, b.value);
    assert!(!a.exact);
    assert_eq!(a.evaluations, 20_000);
    assert!((a.value.unwrap() - 0.25).abs() < 0.015);
    let estimate_limit = MeasureOptions {
        maximum_evaluations: Some(10),
        refresh: true,
        ..options
    };
    assert!(matches!(
        estimate_measure(&region, &estimate_limit, &GeometryWorkPolicy::default()),
        Err(RegionError::GeometryUnavailable {
            status: GeometryStatus::WorkLimit,
            ..
        })
    ));
}

/// Exact line-interval sampling traverses disconnected corner regions and returns only retained points.
#[test]
fn hit_and_run_keeps_all_disconnected_line_intervals() {
    // Crossed orthants can split a line into separate retained intervals.
    let cuts = vec![
        CornerCut::new(array![0.4, 0.4], array![true, false]).unwrap(),
        CornerCut::new(array![0.6, 0.6], array![false, true]).unwrap(),
    ];
    let region = Region::CornerRemoval(CornerRemovalRegion::new(square_domain(), cuts).unwrap());
    let mut rng = ChaCha8Rng::seed_from_u64(12);
    let options = HitAndRunOptions {
        burn_in: 20,
        thinning: 2,
        initial_point: Some(array![0.2, 0.2]),
        ..HitAndRunOptions::default()
    };
    let sample = sample_hit_and_run(&region, 100, &mut rng, &options).unwrap();
    assert_eq!(sample.termination, RegionSamplingTermination::Complete);
    assert_eq!(sample.samples.nrows(), 100);
    assert!(
        region
            .classify(sample.samples.view())
            .unwrap()
            .is_inside
            .iter()
            .all(|v| *v)
    );
    assert!(
        sample
            .samples
            .rows()
            .into_iter()
            .any(|row| row[0] > 0.6 && row[1] > 0.6)
    );
}

/// Proposal masks match actual cut rules, and slack one can leave the requested target retained.
#[test]
fn trimming_proposals_preserve_defining_boundary_semantics() {
    let samples = array![[0., 0.], [0.2, 0.2], [0.8, 0.8]];
    let keep = array![true, true, false];
    let policy = GeometryWorkPolicy::default();
    let planes = planar_trimming_candidates(
        samples.view(),
        2,
        keep.view(),
        &PlanarTrimmingOptions::default(),
        &policy,
    )
    .unwrap();
    assert!(
        planes
            .iter()
            .any(|proposal| proposal.removal[2] && !proposal.removal[0] && !proposal.removal[1])
    );
    let corners = corner_removal_candidates(
        samples.view(),
        2,
        keep.view(),
        &CornerTrimmingOptions::default(),
        &policy,
    )
    .unwrap();
    assert_eq!(corners.len(), 4);
    assert!(corners.iter().any(|proposal| proposal.removal[2]));
    let options = CornerTrimmingOptions {
        trimming_slack: 1.0,
        ..CornerTrimmingOptions::default()
    };
    assert!(
        corner_removal_candidates(samples.view(), 2, keep.view(), &options, &policy)
            .unwrap()
            .iter()
            .all(|proposal| !proposal.removal[2])
    );
}
