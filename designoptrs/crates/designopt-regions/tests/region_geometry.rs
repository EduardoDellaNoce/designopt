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

/// Protects a regression: a region without evidence grew its envelope but kept its anchor, so it excluded grown space.
/// Diagonal growth needs no evidence. It moves the anchor a distance 0.1 along the unit diagonal (1, 1)/sqrt(2),
/// so each coordinate becomes 0.5 + 0.1/sqrt(2).
#[test]
fn corner_growth_moves_the_cuts_of_a_region_without_evidence() {
    let domain = square_domain();
    let cut = CornerCut::new(array![0.5, 0.5], array![true, true]).unwrap();
    let corner = CornerRemovalRegion::from_box(domain.clone(), domain, vec![cut])
        .unwrap()
        .with_options(CornerRegionOptions {
            growth_direction: CornerGrowthDirection::Diagonal,
            ..Default::default()
        })
        .unwrap();
    let grown = corner
        .expanded(0.1, &GeometryWorkPolicy::default())
        .unwrap();
    let moved = 0.5 + 0.1 / 2.0_f64.sqrt();
    let anchor = grown.cuts()[0].anchor();
    assert!((anchor[0] - moved).abs() < 1e-12 && (anchor[1] - moved).abs() < 1e-12);
    let query = array![[0.55, 0.55]];
    assert!(grown.classify(query.view()).unwrap().is_inside[0]);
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
    // Too many cells select the Monte Carlo estimate. They do not end the measure request.
    let limited = GeometryWorkPolicy {
        maximum_cells: Some(2),
        ..policy
    };
    assert_eq!(corner.exact_measure(&limited).unwrap(), None);
    let estimated = estimate_measure(
        &corner,
        &MeasureOptions {
            number_samples: Some(20_000),
            ..MeasureOptions::default()
        },
        &limited,
    )
    .unwrap();
    assert!(!estimated.exact);
    assert!((estimated.value.unwrap() - 0.75).abs() < 0.02);
    // Growth moves a cut first. It deletes the cut when the moved half-space retains the domain.
    let near_corner = PlanarCut::new(array![0.05, 0.], array![1., 1.], array![1., 1.]).unwrap();
    let expanded = PlanarRegion::new(square_domain(), vec![near_corner])
        .unwrap()
        .with_evidence(array![[0.1, 0.1], [0.2, 0.2]].view())
        .unwrap()
        .expanded(0.1, &GeometryWorkPolicy::default())
        .unwrap();
    assert!(expanded.cuts().is_empty());
    assert!(
        expanded
            .classify(array![[0.1, 0.1], [0.2, 0.2]].view())
            .unwrap()
            .is_inside
            .iter()
            .all(|v| *v)
    );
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

/// Exhausted rejection limits raise WorkLimit without a partial sample. Repeated measure requests use an isolated seed.
#[test]
fn rejection_limits_report_their_work_and_seeded_measure_is_repeatable() {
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
            maximum_evaluations: Some(4),
            ..RegionSamplingOptions::default()
        },
    );
    assert!(matches!(
        result,
        Err(RegionError::SamplingLimit {
            limit: RegionSamplingTermination::ProposalLimit,
            attempted_count: 4,
            ..
        })
    ));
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
        maximum_membership_rows: Some(10),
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
    let planes = planar_trimming_candidates(
        samples.view(),
        2,
        keep.view(),
        &PlanarTrimmingOptions::default(),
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
    )
    .unwrap();
    assert_eq!(corners.len(), 4);
    assert!(corners.iter().any(|proposal| proposal.removal[2]));
    let options = CornerTrimmingOptions {
        trimming_slack: 1.0,
        ..CornerTrimmingOptions::default()
    };
    assert!(
        corner_removal_candidates(samples.view(), 2, keep.view(), &options)
            .unwrap()
            .iter()
            .all(|proposal| !proposal.removal[2])
    );
}

/// The default limit ends a request for an empty region after 1000 batches of the requested row count.
/// Regression: the default had no limit, so an empty region ran forever.
#[test]
fn default_rejection_limit_ends_a_request_for_an_empty_region() {
    let outside = PlanarCut::new(array![2.0, 0.0], array![1.0, 0.0], array![1.0, 1.0]).unwrap();
    let empty = Region::Planar(
        PlanarRegion::from_box(square_domain(), square_domain(), vec![outside]).unwrap(),
    );
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    match sample_rejection(&empty, 2, &mut rng, &RegionSamplingOptions::default()) {
        Err(RegionError::SamplingLimit {
            limit: RegionSamplingTermination::BatchLimit,
            attempted_count: 2000,
            batches: 1000,
            ..
        }) => (),
        other => panic!("unexpected sampling result: {other:?}"),
    }
}

/// Hit-and-run chords stay in hull and planar regions. Regression: no test exercised these two chord rules.
#[test]
fn hit_and_run_chords_stay_inside_hull_and_planar_regions() {
    let triangle = array![[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]];
    let hull = ConvexHullRegion::fit(
        square_domain(),
        triangle.view(),
        array![true, true, true].view(),
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    let cut = PlanarCut::new(array![1.0, 0.0], array![-1.0, -1.0], array![1.0, 1.0]).unwrap();
    let planar = PlanarRegion::from_box(square_domain(), square_domain(), vec![cut]).unwrap();
    for region in [Region::ConvexHull(hull), Region::Planar(planar)] {
        let sampled = sample_hit_and_run(
            &region,
            50,
            &mut ChaCha8Rng::seed_from_u64(3),
            &HitAndRunOptions::default(),
        )
        .unwrap();
        assert_eq!(sampled.termination, RegionSamplingTermination::Complete);
        assert_eq!(sampled.samples.nrows(), 50);
        assert!(sampled.samples.column(0).iter().any(|value| *value > 0.3));
        assert!(
            region
                .classify(sampled.samples.view())
                .unwrap()
                .is_inside
                .iter()
                .all(|inside| *inside)
        );
    }
}

/// Box scores use the width of the box, and a fixed coordinate uses its physical distance.
/// Regression: scores used the domain width, so a row 0.25 outside a box of width 0.5 scored 0.25 instead of 0.5.
/// The fixed coordinate scores its physical distance, so a row 0.25 above the fixed value scores 0.25.
#[test]
fn box_scores_use_the_box_width_and_fixed_coordinates_use_physical_distance() {
    let candidate = DesignBox::new(array![0.0, 0.25], array![0.5, 0.25]).unwrap();
    let region = BoundingBoxRegion::from_box(square_domain(), candidate).unwrap();
    let score = region
        .classify(array![[0.75, 0.25], [0.25, 0.5]].view())
        .unwrap()
        .score;
    assert_eq!(score, array![0.5, 0.25]);
}

/// An analytical region without a score function and a box has an unavailable score. Membership is unaffected.
/// Regression: every row scored zero, which reads as a row on the boundary, and the comment claimed that Python did this.
#[test]
fn analytical_region_without_a_score_function_and_a_box_has_an_unavailable_score() {
    let region = analytical_region(
        RegionDescriptor::new("fixture.analytical", 1, serde_json::json!({})).unwrap(),
        square_domain(),
        None,
        false,
        None,
    )
    .unwrap();
    let classified = region.classify(array![[0.5, 0.5]].view()).unwrap();
    assert_eq!(classified.is_inside, array![true]);
    assert!(classified.score[0].is_nan());
}

/// A corner cell whose width product underflows selects the Monte Carlo estimate.
/// Regression: this failure ended the measure, although the estimate needs no cell arithmetic.
#[test]
fn corner_measure_selects_the_estimate_when_cell_arithmetic_is_not_representable() {
    use designopt_regions::{CornerCut, CornerRemovalRegion};
    let cut = CornerCut::new(array![1e-200, 1e-200], array![false, false]).unwrap();
    let region = Region::CornerRemoval(
        CornerRemovalRegion::from_box(square_domain(), square_domain(), vec![cut]).unwrap(),
    );
    let estimate = estimate_measure(
        &region,
        &MeasureOptions {
            number_samples: Some(100),
            ..MeasureOptions::default()
        },
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    assert!(!estimate.exact);
    assert_eq!(estimate.value, Some(1.0));
}

/// Comparison rounding sends exact ties to even. Regression: ties went away from zero, so `2^-13` differed from its even neighbor by one rounding unit.
#[test]
fn comparison_rounding_sends_ties_to_even() {
    let unit = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let region = |upper: f64| {
        Region::BoundingBox(
            designopt_regions::BoundingBoxRegion::from_box(
                unit.clone(),
                DesignBox::new(array![0.0], array![upper]).unwrap(),
            )
            .unwrap(),
        )
    };
    let change = designopt_regions::geometry_change_evidence(
        &region(0.0001220703125),
        &region(0.000122070312),
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    assert_eq!(change.change, Some(0.0));
}

/// An analytical region without a score function reports the box score.
/// Regression: every inside row scored zero, which reads as a row on the boundary.
#[test]
fn analytical_region_without_a_score_function_reports_the_box_score() {
    let region = analytical_region(
        RegionDescriptor::new("fixture.analytical", 1, serde_json::json!({})).unwrap(),
        square_domain(),
        None,
        true,
        None,
    )
    .unwrap();
    let classified = region
        .classify(array![[0.5, 0.5], [1.5, 0.5]].view())
        .unwrap();
    assert_eq!(classified.is_inside, array![true, false]);
    assert_eq!(classified.score, array![-0.5, 0.5]);
}
