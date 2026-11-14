//! Behavior of the two planar vertex methods of convex geometry comparisons.

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::{Array1, array};

/// Return a chamfered unit cube: each corner `s` keeps `s · (x - 0.5) <= 1.25`, and with `edges` each
/// edge keeps `s_i (x_i - 0.5) + s_j (x_j - 0.5) <= 0.875`. With `moved` the cut of the corner `(1, 1, 1)`
/// keeps `<= 1.125` instead. All values are binary fractions, so the vertices are exact in binary64.
fn chamfered_cube(edges: bool, moved: bool) -> Region {
    let domain = DesignBox::new(Array1::zeros(3), Array1::ones(3)).unwrap();
    let mut cuts = Vec::new();
    for corner in 0..8 {
        let sign = Array1::from_shape_fn(3, |j| if (corner >> j) & 1 == 1 { 1.0 } else { -1.0 });
        let reach = if moved && corner == 7 {
            array![0.5, 0.375, 0.25]
        } else {
            array![0.5, 0.5, 0.25]
        };
        let anchor = 0.5 + &sign * &reach;
        cuts.push(PlanarCut::new(anchor, -&sign, Array1::ones(3)).unwrap());
    }
    if edges {
        for (first, second) in [(0, 1), (0, 2), (1, 2)] {
            for signs in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                let mut normal = Array1::zeros(3);
                normal[first] = signs.0;
                normal[second] = signs.1;
                let mut anchor = Array1::from_elem(3, 0.5);
                anchor[first] += signs.0 * 0.5;
                anchor[second] += signs.1 * 0.375;
                cuts.push(PlanarCut::new(anchor, -normal, Array1::ones(3)).unwrap());
            }
        }
    }
    Region::Planar(PlanarRegion::new(domain, cuts).unwrap())
}

/// Return the default policy with the selected vertex method and combination cap.
fn policy(method: PlanarVertexMethod, maximum_combinations: Option<usize>) -> GeometryWorkPolicy {
    GeometryWorkPolicy {
        planar_vertex_method: method,
        maximum_combinations,
        ..GeometryWorkPolicy::default()
    }
}

/// The incremental method returns the vertices of the enumeration, so comparisons give the same change
/// and the same containment answers.
/// Protects against an incremental construction that loses or adds a vertex, or that reuses vertices of
/// the other method from the comparison cache.
#[test]
fn incremental_vertices_give_the_enumerated_comparison() {
    let first = chamfered_cube(false, false);
    let second = chamfered_cube(false, true);
    let enumeration = policy(PlanarVertexMethod::Enumeration, None);
    let incremental = policy(PlanarVertexMethod::Incremental, None);
    let expected = geometry_change_evidence(&first, &second, &enumeration).unwrap();
    let actual = geometry_change_evidence(&first, &second, &incremental).unwrap();
    assert!(
        expected.complete && actual.complete,
        "{expected:?} {actual:?}"
    );
    assert_eq!(actual.metric, GeometryMetric::ConvexHausdorff);
    assert_eq!(actual.change, expected.change);
    assert!(actual.change.unwrap() > 0.0);
    assert_eq!(
        geometry_is_subset(&first, &second, &incremental).unwrap(),
        geometry_is_subset(&first, &second, &enumeration).unwrap()
    );
    assert_eq!(
        geometry_is_subset(&second, &first, &incremental).unwrap(),
        geometry_is_subset(&second, &first, &enumeration).unwrap()
    );
}

/// The combination cap admits the work of the selected method: the enumeration plans every row choice
/// before any work and stops, while the incremental method needs fewer work units and completes.
/// Protects the documented contract of the opt-in method: it can complete where the enumeration reports
/// `WorkLimit`, and the default keeps the enumeration limit.
#[test]
fn incremental_vertices_complete_below_the_enumeration_cap() {
    let first = chamfered_cube(true, false);
    let second = chamfered_cube(true, true);
    let reference = geometry_change_evidence(
        &first,
        &second,
        &policy(PlanarVertexMethod::Enumeration, None),
    )
    .unwrap();
    assert!(reference.complete, "{reference:?}");
    // Twenty cuts and six box rows in three coordinates give C(26, 3) = 2600 row choices per region.
    let cap = Some(2000);
    let stopped = geometry_change_evidence(
        &first,
        &second,
        &policy(PlanarVertexMethod::Enumeration, cap),
    )
    .unwrap();
    assert_eq!(stopped.status, Some(GeometryStatus::WorkLimit));
    assert_eq!(
        GeometryWorkPolicy::default().planar_vertex_method,
        PlanarVertexMethod::Enumeration
    );
    let completed = geometry_change_evidence(
        &first,
        &second,
        &policy(PlanarVertexMethod::Incremental, cap),
    )
    .unwrap();
    assert!(completed.complete, "{completed:?}");
    assert_eq!(completed.change, reference.change);
    assert!(completed.geometry_cells < reference.geometry_cells);
}
