//! Analytic fixtures for native convex distance and canonical corner comparisons.

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, array};

/// Return the unit interval used by finite convex fixtures.
fn interval() -> DesignBox {
    DesignBox::new(array![0.0], array![1.0]).unwrap()
}

/// Real nearest-set distance sees moved hull boundaries and checks complete solve budgets before optimization.
#[test]
fn convex_distance_uses_actual_sets_and_explicit_solver_work() {
    let policy = GeometryWorkPolicy::default();
    let first = Region::ConvexHull(
        ConvexHullRegion::fit(
            interval(),
            array![[0.4], [0.6]].view(),
            array![true, true].view(),
            &policy,
        )
        .unwrap(),
    );
    let second = Region::ConvexHull(
        ConvexHullRegion::fit(
            interval(),
            array![[0.3], [0.7]].view(),
            array![true, true].view(),
            &policy,
        )
        .unwrap(),
    );
    let evidence = geometry_change_evidence(&first, &second, &policy).unwrap();
    assert!(evidence.complete);
    assert!((evidence.change.unwrap() - 0.1).abs() < 1e-9);
    assert_eq!(evidence.metric, GeometryMetric::ConvexHausdorff);
    assert_eq!(evidence.linear_programs, evidence.planned_linear_programs);
    assert!(geometry_is_subset(&first, &second, &policy).unwrap());
    assert!(!geometry_is_subset(&second, &first, &policy).unwrap());
    let limited = GeometryWorkPolicy {
        maximum_linear_programs: Some(evidence.planned_linear_programs - 1),
        ..policy.clone()
    };
    let stopped = geometry_change_evidence(&first, &second, &limited).unwrap();
    assert_eq!(stopped.change, None);
    assert_eq!(stopped.status, Some(GeometryStatus::WorkLimit));
    assert_eq!(
        stopped.planned_linear_programs,
        evidence.planned_linear_programs
    );
    assert_eq!(stopped.linear_programs, 0);
    let no_pivots = GeometryWorkPolicy {
        maximum_linear_program_iterations: Some(0),
        ..policy
    };
    assert_eq!(
        geometry_change_evidence(&first, &second, &no_pivots)
            .unwrap()
            .status,
        Some(GeometryStatus::WorkLimit)
    );
}

/// Changed planes are measured geometrically; reordered and redundant cuts do not create artificial set movement.
#[test]
fn planar_distance_ignores_redundancy_and_detects_changed_slopes() {
    let policy = GeometryWorkPolicy::default();
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let first = Region::Planar(
        PlanarRegion::new(
            domain.clone(),
            vec![PlanarCut::new(array![0.0, 0.0], array![1.0, -1.0], array![1.0, 1.0]).unwrap()],
        )
        .unwrap(),
    );
    let second = Region::Planar(
        PlanarRegion::new(
            domain.clone(),
            vec![PlanarCut::new(array![0.0, 0.0], array![1.0, -2.0], array![1.0, 1.0]).unwrap()],
        )
        .unwrap(),
    );
    assert!((geometry_change(&first, &second, &policy).unwrap() - 0.5).abs() < 1e-9);
    let active = PlanarCut::new(array![0.2, 0.0], array![1.0, 0.0], array![1.0, 1.0]).unwrap();
    let redundant = PlanarCut::new(array![0.1, 0.0], array![1.0, 0.0], array![1.0, 1.0]).unwrap();
    let original = Region::Planar(PlanarRegion::new(domain.clone(), vec![active.clone()]).unwrap());
    let repeated =
        Region::Planar(PlanarRegion::new(domain, vec![redundant, active.clone(), active]).unwrap());
    assert!(geometry_change(&original, &repeated, &policy).unwrap() < 1e-9);
}

/// Vertices that keep the rounding margin inside a box or planar target have distance zero and solve no program.
///
/// The box `[0.4, 0.6]^2` lies inside the planar region `x + y <= 1.8` of the unit square. Its four corners
/// need no program in the forward direction. The five planar vertices lie outside the box, so they keep their
/// programs. Protects against a regression that loses the interior proof (nine programs again) or that skips a
/// vertex outside the target (a wrong change or containment).
#[test]
fn vertices_inside_a_planar_target_solve_no_distance_program() {
    let policy = GeometryWorkPolicy::default();
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let inner = Region::BoundingBox(
        BoundingBoxRegion::from_box(
            domain.clone(),
            DesignBox::new(array![0.4, 0.4], array![0.6, 0.6]).unwrap(),
        )
        .unwrap(),
    );
    let outer = Region::Planar(
        PlanarRegion::new(
            domain,
            vec![PlanarCut::new(array![0.9, 0.9], array![-1.0, -1.0], array![1.0, 1.0]).unwrap()],
        )
        .unwrap(),
    );
    let evidence = geometry_change_evidence(&inner, &outer, &policy).unwrap();
    assert!(evidence.complete);
    assert!((evidence.change.unwrap() - 0.4).abs() < 1e-9);
    assert_eq!(evidence.planned_linear_programs, 9);
    assert_eq!(evidence.linear_programs, 5);
    assert!(geometry_is_subset(&inner, &outer, &policy).unwrap());
    assert!(!geometry_is_subset(&outer, &inner, &policy).unwrap());
}

/// Convex reconstruction includes fixed-coordinate geometry and retains the explicit empty-set convention.
#[test]
fn lower_dimensional_and_empty_convex_geometry_remain_distinct() {
    let policy = GeometryWorkPolicy::default();
    let domain = interval();
    let empty = Region::Planar(
        PlanarRegion::new(
            domain.clone(),
            vec![PlanarCut::new(array![2.0], array![1.0], array![1.0]).unwrap()],
        )
        .unwrap(),
    );
    let point = Region::Planar(
        PlanarRegion::from_box(
            domain.clone(),
            DesignBox::new(array![0.5], array![0.5]).unwrap(),
            vec![PlanarCut::new(array![0.4], array![1.0], array![1.0]).unwrap()],
        )
        .unwrap(),
    );
    let full = Region::BoundingBox(BoundingBoxRegion::new(domain).unwrap());
    let evidence = geometry_change_evidence(&empty, &point, &policy).unwrap();
    assert_eq!(evidence.change, Some(1.0));
    assert_eq!(evidence.metric, GeometryMetric::EmptySetConvention);
    assert_eq!(geometry_change(&empty, &empty, &policy).unwrap(), 0.0);
    assert!(geometry_is_subset(&empty, &point, &policy).unwrap());
    assert!(!geometry_is_subset(&point, &empty, &policy).unwrap());
    assert!((geometry_change(&point, &full, &policy).unwrap() - 0.5).abs() < 1e-9);
}

/// Exposed corner faces distinguish movement, redundant partitions, isolated points, and empty geometry.
#[test]
fn corner_faces_preserve_redundancy_and_boundary_set_semantics() {
    let policy = GeometryWorkPolicy::default();
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let cut = CornerCut::new(array![0.4, 0.4], array![true, true]).unwrap();
    let first =
        Region::CornerRemoval(CornerRemovalRegion::new(domain.clone(), vec![cut.clone()]).unwrap());
    let redundant = Region::CornerRemoval(
        CornerRemovalRegion::new(
            domain.clone(),
            vec![
                cut,
                CornerCut::new(array![0.7, 0.7], array![true, true]).unwrap(),
            ],
        )
        .unwrap(),
    );
    let moved = Region::CornerRemoval(
        CornerRemovalRegion::new(
            domain,
            vec![CornerCut::new(array![0.6, 0.4], array![true, true]).unwrap()],
        )
        .unwrap(),
    );
    assert_eq!(geometry_change(&first, &redundant, &policy).unwrap(), 0.0);
    assert!((geometry_change(&first, &moved, &policy).unwrap() - 0.2).abs() < 1e-12);
    assert!(geometry_is_subset(&first, &moved, &policy).unwrap());
    assert!(!geometry_is_subset(&moved, &first, &policy).unwrap());
    let point = Region::CornerRemoval(
        CornerRemovalRegion::new(
            interval(),
            vec![
                CornerCut::new(array![0.5], array![false]).unwrap(),
                CornerCut::new(array![0.5], array![true]).unwrap(),
            ],
        )
        .unwrap(),
    );
    let empty = Region::CornerRemoval(
        CornerRemovalRegion::new(
            interval(),
            vec![
                CornerCut::new(array![0.6], array![false]).unwrap(),
                CornerCut::new(array![0.4], array![true]).unwrap(),
            ],
        )
        .unwrap(),
    );
    assert_eq!(geometry_change(&point, &empty, &policy).unwrap(), 1.0);
    assert!(!geometry_is_subset(&point, &empty, &policy).unwrap());
    let limited = GeometryWorkPolicy {
        maximum_cells: Some(3),
        ..policy
    };
    assert_eq!(
        geometry_change_evidence(&first, &first, &limited)
            .unwrap()
            .status,
        Some(GeometryStatus::WorkLimit)
    );
}

/// Three-dimensional plane combinations with exactly dependent normals do not masquerade as unavailable changed geometry.
#[test]
fn general_dimensional_convex_comparison_handles_dependent_intersections() {
    let policy = GeometryWorkPolicy::default();
    let domain = DesignBox::new(Array1::zeros(3), Array1::ones(3)).unwrap();
    let first = Region::Planar(
        PlanarRegion::new(
            domain.clone(),
            vec![
                PlanarCut::new(
                    array![1.0, 0.0, 0.0],
                    array![-1.0, -1.0, 0.0],
                    Array1::ones(3),
                )
                .unwrap(),
            ],
        )
        .unwrap(),
    );
    let second = Region::Planar(
        PlanarRegion::new(
            domain,
            vec![
                PlanarCut::new(
                    array![0.8, 0.0, 0.0],
                    array![-1.0, -1.0, 0.0],
                    Array1::ones(3),
                )
                .unwrap(),
            ],
        )
        .unwrap(),
    );
    assert!((geometry_change(&first, &second, &policy).unwrap() - 0.2).abs() < 1e-9);
}

/// Lost scaled coefficients and full-rank near-singular intersections cannot become false zero-change proofs.
#[test]
fn unavailable_convex_arithmetic_never_becomes_unchanged_geometry() {
    let domain = DesignBox::new(array![0.0, 0.0], array![1.0, 1.0]).unwrap();
    let scaled = Region::Planar(
        PlanarRegion::new(
            domain.clone(),
            vec![
                PlanarCut::new(array![0.5, 0.5], array![1e308, 1e-300], array![1.0, 1.0]).unwrap(),
            ],
        )
        .unwrap(),
    );
    let near_singular = Region::Planar(
        PlanarRegion::new(
            domain,
            vec![
                PlanarCut::new(array![0.5, 0.5], array![1.0, 1.0], array![1.0, 1.0]).unwrap(),
                PlanarCut::new(array![0.5, 0.5], array![1.0, 1.0 + 1e-14], array![1.0, 1.0])
                    .unwrap(),
            ],
        )
        .unwrap(),
    );
    for region in [scaled, near_singular] {
        let evidence =
            geometry_change_evidence(&region, &region, &GeometryWorkPolicy::default()).unwrap();
        assert_eq!(evidence.change, None);
        assert!(!evidence.complete);
        assert_eq!(evidence.status, Some(GeometryStatus::ArithmeticUnavailable));
    }
}

/// Read one reference vector of this crate.
///
/// Input: the file name in `tests/data/reference-vectors`. Output: the parsed JSON value.
fn reference_vector(name: &str) -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Convert a JSON array of numbers to an owned vector.
fn floats(value: &serde_json::Value) -> Array1<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item.as_f64().unwrap())
        .collect()
}

/// The solver tolerance of the convex comparisons is also their containment allowance, and its domain is checked.
///
/// The vector `G034-subset-tolerance.json` comes from DesignOptPy: the container is the planar triangle `x + y <= 1`
/// on the unit square, and the proposed box `[0, 0.5 + 5e-7] x [0, 0.5]` has the corner `(0.5000005, 0.5)` at
/// infinity-norm distance `2.5e-7` from it. The default tolerance `1e-9` refuses containment; `1e-6` accepts it.
/// The Booleans compare exactly. A convex comparison under `1e-6` reports that tolerance as its evidence. The
/// tolerances `1e-11`, `0.01`, NaN, and infinity are input errors.
///
/// Regression: the allowance must follow the configured tolerance, and the default must not move.
#[test]
fn linear_program_tolerance_sets_the_containment_allowance() {
    let vector = reference_vector("G034-subset-tolerance.json");
    let domain = DesignBox::new(
        floats(&vector["bounds"]["lower"]),
        floats(&vector["bounds"]["upper"]),
    )
    .unwrap();
    let container = &vector["container"];
    let cuts = container["cuts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|cut| {
            PlanarCut::new(
                floats(&cut["anchor"]),
                floats(&cut["inward_normal"]),
                floats(&cut["normalization"]),
            )
            .unwrap()
        })
        .collect();
    let envelope = DesignBox::new(
        floats(&container["envelope"]["lower"]),
        floats(&container["envelope"]["upper"]),
    )
    .unwrap();
    let container = Region::Planar(PlanarRegion::from_box(domain.clone(), envelope, cuts).unwrap());
    let proposed_box = DesignBox::new(
        floats(&vector["proposed_box"]["lower"]),
        floats(&vector["proposed_box"]["upper"]),
    )
    .unwrap();
    let proposed = Region::BoundingBox(BoundingBoxRegion::from_box(domain, proposed_box).unwrap());
    assert_eq!(GeometryWorkPolicy::default().linear_program_tolerance, 1e-9);
    for case in vector["cases"].as_array().unwrap() {
        let tolerance = case["linear_program_tolerance"].as_f64().unwrap();
        let policy = GeometryWorkPolicy {
            linear_program_tolerance: tolerance,
            ..Default::default()
        };
        assert_eq!(
            geometry_is_subset(&proposed, &container, &policy).unwrap(),
            case["is_subset"].as_bool().unwrap(),
            "tolerance {tolerance}"
        );
        let evidence = geometry_change_evidence(&proposed, &container, &policy).unwrap();
        assert_eq!(evidence.metric, GeometryMetric::ConvexHausdorff);
        assert_eq!(evidence.numerical_tolerance, Some(tolerance));
    }
    let invalid = vector["invalid_tolerances"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_f64().unwrap())
        .chain([f64::NAN, f64::INFINITY]);
    for tolerance in invalid {
        let policy = GeometryWorkPolicy {
            linear_program_tolerance: tolerance,
            ..Default::default()
        };
        assert!(matches!(
            geometry_is_subset(&proposed, &container, &policy),
            Err(RegionError::InvalidInput(message))
                if message == "linear_program_tolerance must lie in [1e-10, 1e-3]"
        ));
    }
}
