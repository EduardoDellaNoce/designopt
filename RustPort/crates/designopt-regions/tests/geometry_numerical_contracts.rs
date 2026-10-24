//! Exact cancellation and reconstruction-work regressions from independent geometry review.

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, array};

/// A defining offset with severe cancellation still clips the cube by x+y+z>=1.
#[test]
fn cancelled_defining_offset_cannot_certify_equal_geometry_or_containment() {
    let domain = DesignBox::new(Array1::zeros(3), Array1::ones(3)).unwrap();
    let full = Region::BoundingBox(BoundingBoxRegion::new(domain.clone()).unwrap());
    let high = 2.0_f64.powi(54);
    let clipped = Region::Planar(
        PlanarRegion::new(
            domain,
            vec![
                PlanarCut::new(array![-high, 1.0, high], Array1::ones(3), Array1::ones(3)).unwrap(),
            ],
        )
        .unwrap(),
    );
    let policy = GeometryWorkPolicy::default();
    let comparison = geometry_change_evidence(&full, &clipped, &policy).unwrap();
    let subset = geometry_is_subset(&full, &clipped, &policy).unwrap();
    println!(
        "cancelled plane: change={:?}, complete={}, subset={subset}",
        comparison.change, comparison.complete
    );
    assert!(comparison.complete);
    assert!((comparison.change.unwrap() - 1.0 / 3.0).abs() < 1e-9);
    assert!(!subset);
}

/// Fixed planar points count reconstruction work and use the separate planar-combination policy.
#[test]
fn fixed_planar_point_uses_the_separate_combination_cap_and_counts_reconstruction() {
    let domain = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let point = Region::Planar(
        PlanarRegion::from_box(
            domain,
            DesignBox::new(array![0.5], array![0.5]).unwrap(),
            vec![PlanarCut::new(array![0.4], array![1.0], array![1.0]).unwrap()],
        )
        .unwrap(),
    );
    let stopped = geometry_change_evidence(
        &point,
        &point,
        &GeometryWorkPolicy {
            maximum_cells: Some(0),
            ..Default::default()
        },
    )
    .unwrap();
    println!(
        "fixed point cap0: change={:?}, complete={}, cells={}, solves={}",
        stopped.change, stopped.complete, stopped.geometry_cells, stopped.linear_programs
    );
    // Planar reconstruction now uses its separate positive combination cap.
    assert!(stopped.complete);
    assert_eq!(stopped.change, Some(0.0));
    assert_eq!(stopped.geometry_cells, 2);
    let completed = geometry_change_evidence(
        &point,
        &point,
        &GeometryWorkPolicy {
            maximum_cells: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(completed.complete);
    assert_eq!(completed.change, Some(0.0));
    assert_eq!(completed.geometry_cells, 2);
}

/// Distinct exact wedge offsets cannot become equal geometry after coefficient conversion.
#[test]
fn near_opposing_planes_preserve_separation_or_report_unavailable_arithmetic() {
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let point = Region::Planar(
        PlanarRegion::from_box(
            domain.clone(),
            DesignBox::new(array![0.25, 0.25], array![0.25, 0.25]).unwrap(),
            vec![],
        )
        .unwrap(),
    );
    let policy = GeometryWorkPolicy::default();
    for (power, epsilon) in [
        (28, 2.0_f64.powi(-30)),
        (32, 2.0_f64.powi(-26)),
        (36, 2.0_f64.powi(-22)),
        (40, 2.0_f64.powi(-18)),
        (40, 2.0_f64.powi(-40)),
        (40, 2.0_f64.powi(-52)),
    ] {
        let delta = 2.0_f64.powi(-power);
        let wedge = |shift| {
            Region::Planar(
                PlanarRegion::new(
                    domain.clone(),
                    vec![
                        PlanarCut::new(array![0.5, 0.0], array![1.0, 1.0], array![1.0, 1.0])
                            .unwrap(),
                        PlanarCut::new(
                            array![0.25 + shift, 0.25 - shift],
                            array![-1.0, -(1.0 + delta)],
                            array![1.0, 1.0],
                        )
                        .unwrap(),
                    ],
                )
                .unwrap(),
            )
        };
        let first = wedge(0.0);
        let second = wedge(epsilon);
        let evidence = geometry_change_evidence(&first, &second, &policy).unwrap();
        println!("power={power}, exact distance={epsilon}: {evidence:?}");
        if evidence.complete {
            if epsilon > 1e-12 {
                assert!(evidence.change.unwrap() > 0.0);
            }
            assert!((evidence.change.unwrap() - epsilon).abs() <= 1e-9);
        } else {
            assert_eq!(evidence.change, None);
            assert_eq!(evidence.status, Some(GeometryStatus::ArithmeticUnavailable));
            assert!(evidence.geometry_cells > 0);
        }
        match geometry_is_subset(&point, &second, &policy) {
            Ok(is_subset) => assert_eq!(is_subset, epsilon <= 1e-9),
            Err(RegionError::GeometryUnavailable { status, .. }) => {
                assert_eq!(status, GeometryStatus::ArithmeticUnavailable);
            }
            result => panic!("unexpected containment result: {result:?}"),
        }
        assert!(
            !second
                .classify(array![[0.25, 0.25]].view())
                .unwrap()
                .is_inside[0]
        );
        if epsilon < 1e-11 {
            assert!(geometry_is_subset(&second, &first, &policy).unwrap());
            let unchanged = geometry_change_evidence(&second, &second, &policy).unwrap();
            assert!(unchanged.complete, "{unchanged:?}");
            assert_eq!(unchanged.change, Some(0.0));
        }
    }
}

/// Well-conditioned inexact coefficients stay usable and their complete validation work obeys the cell cap.
#[test]
fn ordinary_inexact_plane_conversion_retains_distance_and_counts_validation_work() {
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let region = |anchor| {
        Region::Planar(
            PlanarRegion::new(
                domain.clone(),
                vec![
                    PlanarCut::new(array![anchor, 0.1], array![1.0, 3.0], array![1.0, 1.0])
                        .unwrap(),
                ],
            )
            .unwrap(),
        )
    };
    let first = region(0.2);
    let second = region(0.3);
    let policy = GeometryWorkPolicy {
        maximum_combinations: Some(20),
        ..Default::default()
    };
    let evidence = geometry_change_evidence(&first, &second, &policy).unwrap();
    assert!(evidence.complete, "{evidence:?}");
    assert!((evidence.change.unwrap() - 0.025).abs() < 1e-9);
    assert_eq!(evidence.geometry_cells, 40);
    assert!(geometry_is_subset(&second, &first, &policy).unwrap());
    assert!(!geometry_is_subset(&first, &second, &policy).unwrap());
    let stopped = geometry_change_evidence(
        &first,
        &second,
        &GeometryWorkPolicy {
            maximum_combinations: Some(19),
            ..policy
        },
    )
    .unwrap();
    assert_eq!(stopped.status, Some(GeometryStatus::WorkLimit));
    assert_eq!(stopped.change, None);
    assert_eq!(stopped.geometry_cells, 0);
    assert_eq!(stopped.linear_programs, 0);
}
