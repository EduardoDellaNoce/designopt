//! Point-matrix hull functions: facets, measures, facet references, inward facets, and facet-normal membership.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{BadScorePolicy, DeficitScoringPolicy, GoodScorePolicy};
use designopt_regions::{
    FacePointPreference, FacetMembershipOptions, GeometryStatus, GeometryWorkPolicy, RegionError,
    RegionScoringOptions, compute_convex_hull, find_convex_hull_facet_normal_inside,
    find_facet_reference_point_normal, is_in_convex_hull_with_facet_normal,
    is_in_convex_hull_with_facet_normal_with_callbacks,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use serde_json::Value;
use std::collections::BTreeSet;
use std::path::Path;

/// Read one reference-vector file of `tests/data/reference-vectors`.
fn reference_vectors(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Decode a number, including the tagged nonfinite form of the reference vectors.
fn number(value: &Value) -> f64 {
    if let Some(number) = value.as_f64() {
        return number;
    }
    assert_eq!(value["state"], "nonfinite", "not a number: {value}");
    match value["value"].as_str().unwrap() {
        "nan" => f64::NAN,
        "positive_infinity" => f64::INFINITY,
        "negative_infinity" => f64::NEG_INFINITY,
        other => panic!("unknown nonfinite value {other}"),
    }
}

/// Decode an optional value: the tag `{"state": "unavailable"}` is None.
fn optional(value: &Value) -> Option<&Value> {
    (value.get("state") != Some(&Value::from("unavailable"))).then_some(value)
}

/// Decode a nonempty matrix of numbers.
fn matrix(value: &Value) -> Array2<f64> {
    let rows = value.as_array().unwrap();
    let width = rows[0].as_array().unwrap().len();
    Array2::from_shape_fn((rows.len(), width), |(i, j)| number(&rows[i][j]))
}

/// Decode a nonempty matrix of zero-based indices.
fn index_matrix(value: &Value) -> Array2<usize> {
    let rows = value.as_array().unwrap();
    let width = rows[0].as_array().unwrap().len();
    Array2::from_shape_fn((rows.len(), width), |(i, j)| {
        rows[i][j].as_u64().unwrap() as usize
    })
}

/// Decode a vector of numbers.
fn vector(value: &Value) -> Array1<f64> {
    value.as_array().unwrap().iter().map(number).collect()
}

/// Decode a vector of zero-based indices.
fn indices(value: &Value) -> Vec<usize> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| entry.as_u64().unwrap() as usize)
        .collect()
}

/// Return the sorted vertex set of each facet, sorted.
fn facet_sets(facets: ArrayView2<'_, usize>) -> BTreeSet<Vec<usize>> {
    facets
        .rows()
        .into_iter()
        .map(|row| {
            let mut vertices = row.to_vec();
            vertices.sort_unstable();
            vertices
        })
        .collect()
}

/// Return the dot product of two equally long vectors.
fn dot(first: ArrayView1<'_, f64>, second: ArrayView1<'_, f64>) -> f64 {
    first.iter().zip(second).map(|(a, b)| a * b).sum()
}

/// Return whether `actual` agrees with `expected` within an absolute and a relative tolerance.
fn close(actual: f64, expected: f64, absolute: f64, relative: f64) -> bool {
    (actual - expected).abs() <= absolute + relative * expected.abs()
}

/// The point-matrix hull functions reproduce the DesignOptPy reference vectors.
///
/// Tolerances, from the file descriptions: measures relative `1e-12`; facet counts, vertex sets, and the
/// one-coordinate facet order exact; reference points absolute `1e-15` and normals `|dot| >= 1 - 1e-12`;
/// inward facet points and normals absolute `1e-12`, with offsets in `[0, 1e-12]`; membership labels exact and
/// scores absolute `1e-15` plus relative `1e-12`, and the spacing cases exact in units of `spacing(e)`.
/// Facet order and triangulation are not compared, because they are not part of the contract.
///
/// Regression: a port difference in the rank test, the construction, the orientation, the offsets, the
/// automatic tolerance, or the scores.
#[test]
fn point_hull_functions_match_designoptpy_reference_vectors() {
    let policy = GeometryWorkPolicy::default();
    for case in reference_vectors("G168-compute-convex-hull.json")["cases"]
        .as_array()
        .unwrap()
    {
        let name = case["name"].as_str().unwrap();
        let hull = compute_convex_hull(matrix(&case["points"]).view(), &policy).unwrap();
        assert!(
            close(hull.measure, number(&case["measure"]), 0.0, 1e-12),
            "{name}"
        );
        assert_eq!(
            hull.facet_indices.nrows(),
            case["facet_count"].as_u64().unwrap() as usize,
            "{name}"
        );
        let vertex_set: BTreeSet<usize> = hull.facet_indices.iter().copied().collect();
        let expected: BTreeSet<usize> = indices(&case["vertex_set"]).into_iter().collect();
        assert_eq!(vertex_set, expected, "{name}");
        let expected: BTreeSet<Vec<usize>> = case["facet_sets"]
            .as_array()
            .unwrap()
            .iter()
            .map(indices)
            .collect();
        assert_eq!(facet_sets(hull.facet_indices.view()), expected, "{name}");
        if let Some(order) = case.get("facet_indices") {
            assert_eq!(hull.facet_indices, index_matrix(order), "{name}");
        }
    }

    for case in reference_vectors("G168-facet-reference-normal.json")["cases"]
        .as_array()
        .unwrap()
    {
        let name = case["name"].as_str().unwrap();
        let preference =
            FacePointPreference::from_name(case["face_point_preference"].as_str().unwrap())
                .unwrap();
        let references = find_facet_reference_point_normal(
            matrix(&case["facet_vertices"]).view(),
            index_matrix(&case["facet_indices"]).view(),
            preference,
        )
        .unwrap();
        let expected_points = matrix(&case["reference_points"]);
        let expected_normals = matrix(&case["normals"]);
        assert_eq!(references.reference_points.dim(), expected_points.dim());
        for (actual, expected) in references.reference_points.iter().zip(&expected_points) {
            assert!(close(*actual, *expected, 1e-15, 0.0), "{name}");
        }
        for (actual, expected) in references
            .normals
            .rows()
            .into_iter()
            .zip(expected_normals.rows())
        {
            assert!(dot(actual, expected).abs() >= 1.0 - 1e-12, "{name}");
        }
    }

    for case in reference_vectors("G168-inward-hull-facets.json")["cases"]
        .as_array()
        .unwrap()
    {
        let name = case["name"].as_str().unwrap();
        let points = matrix(&case["points"]);
        let inward = find_convex_hull_facet_normal_inside(
            points.view(),
            FacePointPreference::Center,
            &policy,
        )
        .unwrap();
        assert!(
            close(inward.measure, number(&case["measure"]), 0.0, 1e-12),
            "{name}"
        );
        let expected = case["facets"].as_array().unwrap();
        assert_eq!(inward.facet_indices.nrows(), expected.len(), "{name}");
        for facet in expected {
            let key = indices(&facet["vertex_set"]);
            let row = (0..inward.facet_indices.nrows())
                .find(|&row| {
                    let mut vertices = inward.facet_indices.row(row).to_vec();
                    vertices.sort_unstable();
                    vertices == key
                })
                .unwrap_or_else(|| panic!("{name}: no facet {key:?}"));
            for (actual, expected) in inward
                .facet_points
                .row(row)
                .iter()
                .zip(&vector(&facet["facet_point"]))
            {
                assert!(close(*actual, *expected, 1e-12, 0.0), "{name}");
            }
            for (actual, expected) in inward
                .inward_normals
                .row(row)
                .iter()
                .zip(&vector(&facet["inward_normal"]))
            {
                assert!(close(*actual, *expected, 1e-12, 0.0), "{name}");
            }
            let offset = inward.facet_offsets[row];
            assert!((0.0..=1e-12).contains(&offset), "{name}: offset {offset}");
            assert!((0.0..=1e-12).contains(&number(&facet["facet_offset"])));
        }
    }

    for case in reference_vectors("G168-facet-normal-membership.json")["cases"]
        .as_array()
        .unwrap()
    {
        let name = case["name"].as_str().unwrap();
        let scoring = match optional(&case["variant_score"]) {
            None => RegionScoringOptions::default(),
            Some(variant) => RegionScoringOptions {
                enabled: true,
                weights: None,
                policy: DeficitScoringPolicy {
                    good: GoodScorePolicy::from_name(variant["score_good"].as_str().unwrap())
                        .unwrap(),
                    bad: BadScorePolicy::from_name(variant["score_bad"].as_str().unwrap()).unwrap(),
                },
            },
        };
        let options = FacetMembershipOptions {
            tolerance: optional(&case["tolerance"]).map(number),
            facet_offset: optional(&case["facet_offset"]).map(vector),
            scoring,
            ..FacetMembershipOptions::default()
        };
        let result = is_in_convex_hull_with_facet_normal(
            matrix(&case["facet_points"]).view(),
            matrix(&case["inward_normals"]).view(),
            matrix(&case["query_points"]).view(),
            &options,
        )
        .unwrap();
        let labels: Vec<bool> = case["inside"]
            .as_array()
            .unwrap()
            .iter()
            .map(|label| label.as_bool().unwrap())
            .collect();
        assert_eq!(result.is_inside.to_vec(), labels, "{name}");
        let expected = vector(&case["score"]);
        for (actual, expected) in result.score.iter().zip(&expected) {
            assert!(
                close(*actual, *expected, 1e-15, 1e-12),
                "{name}: {actual} vs {expected}"
            );
        }
        if let Some(unit) = case.get("spacing_unit") {
            let unit = number(unit);
            let units = vector(&case["score_in_spacing_units"]);
            assert_eq!(result.score.mapv(|score| score / unit), units, "{name}");
        }
    }
}

/// Points of lower affine rank have no point-matrix hull.
///
/// Three points on a line in two coordinates, and two points in two coordinates, span one direction only.
/// Regression: a lower-dimensional point set reported as a hull with facets and a zero measure.
#[test]
fn rank_deficient_points_have_no_point_hull() {
    let policy = GeometryWorkPolicy::default();
    for points in [
        array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]],
        array![[0.0, 0.0], [1.0, 0.0]],
    ] {
        let result = compute_convex_hull(points.view(), &policy);
        assert!(
            matches!(
                result,
                Err(RegionError::GeometryUnavailable {
                    status: GeometryStatus::Degenerate,
                    ..
                })
            ),
            "{result:?}"
        );
    }
}

/// The hull of the 16 corners of the four-dimensional unit cube has only facets with a well-defined normal.
///
/// A cube face holds eight corners, so a triangulated boundary splits it into simplices. A split can create
/// simplices of zero volume, whose vertices span fewer than `d - 1` directions. The native construction returns
/// none of them, so every facet passes the normal search, the inward-facet function succeeds, and with its
/// offsets every corner classifies inside at zero tolerance. The measure is 1 within relative `1e-12`.
///
/// Regression: a zero-volume simplex of a flat face returned as a facet, which makes the inward-normal function
/// fail ("facet is degenerate").
#[test]
fn four_dimensional_cube_hull_has_no_zero_volume_facet() {
    let policy = GeometryWorkPolicy::default();
    let corners = Array2::from_shape_fn((16, 4), |(row, j)| ((row >> j) & 1) as f64);
    let hull = compute_convex_hull(corners.view(), &policy).unwrap();
    assert!(close(hull.measure, 1.0, 0.0, 1e-12), "{}", hull.measure);
    find_facet_reference_point_normal(
        corners.view(),
        hull.facet_indices.view(),
        FacePointPreference::Center,
    )
    .unwrap();
    let inward =
        find_convex_hull_facet_normal_inside(corners.view(), FacePointPreference::Center, &policy)
            .unwrap();
    let options = FacetMembershipOptions {
        tolerance: Some(0.0),
        facet_offset: Some(inward.facet_offsets.clone()),
        ..FacetMembershipOptions::default()
    };
    let result = is_in_convex_hull_with_facet_normal(
        inward.facet_points.view(),
        inward.inward_normals.view(),
        corners.view(),
        &options,
    )
    .unwrap();
    assert!(result.is_inside.iter().all(|inside| *inside));
}

/// The vertex reference choice of the inward hull keeps the normals, facets, and measure of the center choice,
/// and its offsets still keep every input point inside.
///
/// Fixtures: the five-point triangle `[[0.1, 0.2], [0.7, 0.3], [0.4, 0.9], [0.35, 0.45], [0.3, 0.6]]` and the
/// tetrahedron with an interior point `[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [0.1, 0.1, 0.1]]`. For
/// [`FacePointPreference::Vertex`]: every facet point equals the input row of the first facet index (exact); the
/// inward normals equal those of [`FacePointPreference::Center`] bitwise; facet indices and measures are equal;
/// every offset lies in `[0, 1e-12)` (compared as `>= 0.0`, because an offset can be negative zero); every input
/// point is inside with tolerance `0` and the offsets; and the queries `[[0.4, 0.45], [0.05, 0.2]]` (triangle) and
/// `[[0.2, 0.2, 0.2], [0.6, 0.6, 0.6]]` (tetrahedron) give the labels `[true, false]` with both choices.
/// Facet order and the first vertex of a facet are those of this implementation; the test compares within it.
///
/// Regression: the argument is ignored, the normals are reoriented, or the offsets refer to another point than
/// the reference point.
#[test]
fn inward_hull_vertex_reference_points_keep_normals_and_cover_the_points() {
    let policy = GeometryWorkPolicy::default();
    let fixtures = [
        (
            array![[0.1, 0.2], [0.7, 0.3], [0.4, 0.9], [0.35, 0.45], [0.3, 0.6]],
            array![[0.4, 0.45], [0.05, 0.2]],
        ),
        (
            array![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [0.1, 0.1, 0.1]
            ],
            array![[0.2, 0.2, 0.2], [0.6, 0.6, 0.6]],
        ),
    ];
    for (points, queries) in fixtures {
        let center = find_convex_hull_facet_normal_inside(
            points.view(),
            FacePointPreference::Center,
            &policy,
        )
        .unwrap();
        let vertex = find_convex_hull_facet_normal_inside(
            points.view(),
            FacePointPreference::Vertex,
            &policy,
        )
        .unwrap();
        for facet in 0..vertex.facet_indices.nrows() {
            let first = vertex.facet_indices[[facet, 0]];
            assert_eq!(vertex.facet_points.row(facet), points.row(first));
        }
        assert_eq!(vertex.inward_normals, center.inward_normals);
        assert_eq!(vertex.facet_indices, center.facet_indices);
        assert_eq!(vertex.measure.to_bits(), center.measure.to_bits());
        assert!(
            vertex
                .facet_offsets
                .iter()
                .all(|offset| *offset >= 0.0 && *offset < 1e-12),
            "{:?}",
            vertex.facet_offsets
        );
        let own_points = is_in_convex_hull_with_facet_normal(
            vertex.facet_points.view(),
            vertex.inward_normals.view(),
            points.view(),
            &FacetMembershipOptions {
                tolerance: Some(0.0),
                facet_offset: Some(vertex.facet_offsets.clone()),
                ..FacetMembershipOptions::default()
            },
        )
        .unwrap();
        assert!(own_points.is_inside.iter().all(|inside| *inside));
        for inward in [&center, &vertex] {
            let labels = is_in_convex_hull_with_facet_normal(
                inward.facet_points.view(),
                inward.inward_normals.view(),
                queries.view(),
                &FacetMembershipOptions::default(),
            )
            .unwrap();
            assert_eq!(labels.is_inside.to_vec(), vec![true, false]);
        }
    }
}

/// Facet membership rejects facets that define no half-space, invalid or ignored options, and callbacks that
/// would be ignored.
///
/// A zero normal row and zero facets define no half-space. A batch size of zero holds no row. A coordinate range
/// needs one nonnegative value per coordinate, and it applies only to the automatic tolerance, so it cannot be
/// combined with an explicit tolerance. A score callback without `scoring.enabled` would not be called. Each case
/// returns `InvalidInput`.
/// Regression: silent acceptance of inputs that define no half-space, of an option that would be ignored or has
/// no meaning, or of an unused callback.
#[test]
fn facet_membership_rejects_invalid_facets_options_and_unused_callbacks() {
    let queries = array![[1.0, 1.0]];
    let options = FacetMembershipOptions::default();
    let zero_normal = is_in_convex_hull_with_facet_normal(
        array![[0.0, 0.0]].view(),
        array![[0.0, 0.0]].view(),
        queries.view(),
        &options,
    );
    assert!(matches!(zero_normal, Err(RegionError::InvalidInput(_))));
    let no_facets = is_in_convex_hull_with_facet_normal(
        Array2::<f64>::zeros((0, 2)).view(),
        Array2::<f64>::zeros((0, 2)).view(),
        queries.view(),
        &options,
    );
    assert!(matches!(no_facets, Err(RegionError::InvalidInput(_))));
    for invalid in [
        FacetMembershipOptions {
            membership_batch_size: Some(0),
            ..FacetMembershipOptions::default()
        },
        FacetMembershipOptions {
            coordinate_range: Some(array![-1.0]),
            ..FacetMembershipOptions::default()
        },
        FacetMembershipOptions {
            coordinate_range: Some(array![1.0, 1.0]),
            ..FacetMembershipOptions::default()
        },
        FacetMembershipOptions {
            tolerance: Some(0.0),
            coordinate_range: Some(array![1.0]),
            ..FacetMembershipOptions::default()
        },
    ] {
        let result = is_in_convex_hull_with_facet_normal(
            array![[0.0], [1.0]].view(),
            array![[1.0], [-1.0]].view(),
            array![[0.5]].view(),
            &invalid,
        );
        assert!(
            matches!(result, Err(RegionError::InvalidInput(_))),
            "{invalid:?}: {result:?}"
        );
    }
    let mut scorer =
        |deficits: ArrayView2<'_, f64>, _: ArrayView1<'_, f64>| Ok(Array1::zeros(deficits.nrows()));
    let unused = is_in_convex_hull_with_facet_normal_with_callbacks(
        array![[0.0, 0.0]].view(),
        array![[1.0, 0.0]].view(),
        queries.view(),
        &options,
        Some(&mut scorer),
        None,
    );
    assert!(matches!(unused, Err(RegionError::InvalidInput(_))));
}

/// Return the worst-case variant score options: worst-case good rows and the Euclidean norm for bad rows.
fn worst_case_scoring() -> RegionScoringOptions {
    RegionScoringOptions {
        enabled: true,
        weights: None,
        policy: DeficitScoringPolicy {
            good: GoodScorePolicy::WorstCase,
            bad: BadScorePolicy::EuclideanNorm,
        },
    }
}

/// The facet-membership options `coordinate_range` and `membership_batch_size` reproduce the DesignOptPy
/// reference vectors: a supplied hull range sets the automatic tolerance, and batches of one row, two rows, and
/// all rows give the same labels and scores, with and without the worst-case variant score.
///
/// Tolerances, from the file description: labels exact, scores relative `1e-12`.
/// Regression: the allowance ignores the supplied hull range, or batching changes labels or scores.
#[test]
fn facet_membership_options_match_designoptpy_reference_vectors() {
    let cases = reference_vectors("G172-facet-membership-options.json");
    let cases = cases["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let scoring = match optional(&case["variant_score"]) {
            None => RegionScoringOptions::default(),
            Some(variant) => {
                assert_eq!(variant, "worst-case", "{name}");
                worst_case_scoring()
            }
        };
        let options = FacetMembershipOptions {
            coordinate_range: optional(&case["coordinate_range"]).map(vector),
            membership_batch_size: optional(&case["membership_batch_size"])
                .map(|size| size.as_u64().unwrap() as usize),
            scoring,
            ..FacetMembershipOptions::default()
        };
        let result = is_in_convex_hull_with_facet_normal(
            matrix(&case["facet_points"]).view(),
            matrix(&case["inward_normals"]).view(),
            matrix(&case["query_points"]).view(),
            &options,
        )
        .unwrap();
        let labels: Vec<bool> = case["is_inside"]
            .as_array()
            .unwrap()
            .iter()
            .map(|label| label.as_bool().unwrap())
            .collect();
        assert_eq!(result.is_inside.to_vec(), labels, "{name}");
        let expected = vector(&case["score"]);
        assert_eq!(result.score.len(), expected.len(), "{name}");
        for (actual, expected) in result.score.iter().zip(&expected) {
            assert!(
                close(*actual, *expected, 0.0, 1e-12),
                "{name}: {actual} vs {expected}"
            );
        }
    }
}

/// Labels and scores of facet membership do not depend on `membership_batch_size`, and a custom scorer receives
/// one call per batch.
///
/// Five queries against the unit square give bitwise equal labels and scores for batch sizes 1, 2, and None,
/// without scoring and with the worst-case variant score. For five inside queries and batch size 2, a counting
/// good scorer that returns the largest deficit of each row receives 2, 2, and 1 rows, and one call of 5 rows
/// without batches; both calls give bitwise equal scores.
/// Regression: batching changes labels or scores, or a callback receives more rows than the batch size.
#[test]
fn facet_membership_batch_size_does_not_change_labels_or_scores() {
    let facet_points = array![[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [0.0, 1.0]];
    let inward_normals = array![[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]];
    let queries = array![[0.5, 0.5], [1.2, 0.5], [1.0, 0.25], [0.9, 0.1], [-0.5, 2.0]];
    for scoring in [RegionScoringOptions::default(), worst_case_scoring()] {
        let results: Vec<_> = [Some(1), Some(2), None]
            .into_iter()
            .map(|membership_batch_size| {
                is_in_convex_hull_with_facet_normal(
                    facet_points.view(),
                    inward_normals.view(),
                    queries.view(),
                    &FacetMembershipOptions {
                        scoring: scoring.clone(),
                        membership_batch_size,
                        ..FacetMembershipOptions::default()
                    },
                )
                .unwrap()
            })
            .collect();
        assert_eq!(
            results[0].is_inside.to_vec(),
            [true, false, true, true, false]
        );
        for result in &results[1..] {
            assert_eq!(result.is_inside, results[0].is_inside);
            assert_eq!(
                result.score.mapv(f64::to_bits),
                results[0].score.mapv(f64::to_bits)
            );
        }
    }

    let inside = array![
        [0.5, 0.5],
        [0.25, 0.25],
        [0.75, 0.25],
        [0.25, 0.75],
        [0.75, 0.75]
    ];
    let mut calls = Vec::new();
    let mut largest_deficit = |deficits: ArrayView2<'_, f64>,
                               _: ArrayView1<'_, f64>|
     -> designopt_core::Result<Array1<f64>> {
        calls.push(deficits.nrows());
        Ok(deficits
            .rows()
            .into_iter()
            .map(|row| row.iter().copied().fold(f64::NEG_INFINITY, f64::max))
            .collect())
    };
    let mut classify = |membership_batch_size: Option<usize>| {
        is_in_convex_hull_with_facet_normal_with_callbacks(
            facet_points.view(),
            inward_normals.view(),
            inside.view(),
            &FacetMembershipOptions {
                scoring: RegionScoringOptions {
                    enabled: true,
                    ..RegionScoringOptions::default()
                },
                membership_batch_size,
                ..FacetMembershipOptions::default()
            },
            Some(&mut largest_deficit),
            None,
        )
        .unwrap()
    };
    let batched = classify(Some(2));
    let unbatched = classify(None);
    assert_eq!(calls, [2, 2, 1, 5]);
    assert_eq!(batched.is_inside, unbatched.is_inside);
    assert!(batched.is_inside.iter().all(|label| *label));
    assert_eq!(
        batched.score.mapv(f64::to_bits),
        unbatched.score.mapv(f64::to_bits)
    );
}
