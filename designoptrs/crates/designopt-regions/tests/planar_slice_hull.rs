//! Protects the fixed-coordinate slice hull of planar regions: vertices, facets, measure, and status.

use designopt_core::DesignBox;
use designopt_regions::*;
use ndarray::Array1;
use serde_json::Value;
use std::path::Path;

/// Read one reference vector of this crate.
///
/// Input: the file name in `tests/data/reference-vectors`. Output: the parsed JSON value.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Read one number of a vector, with the tagged form `{"state": "nonfinite", "value": "nan"}` for NaN.
fn number(value: &Value) -> f64 {
    match value.as_f64() {
        Some(number) => number,
        None => match value["value"].as_str().unwrap() {
            "nan" => f64::NAN,
            "positive_infinity" => f64::INFINITY,
            "negative_infinity" => f64::NEG_INFINITY,
            other => panic!("unknown tagged number {other}"),
        },
    }
}

/// Convert a JSON array of numbers to an owned vector.
fn floats(value: &Value) -> Array1<f64> {
    value.as_array().unwrap().iter().map(number).collect()
}

/// Build the planar region of one case: domain `[0, 1]^d`, the case cuts, and the explicit envelope `[0, 1]^d`
/// when the case is defined (otherwise no envelope and no evidence).
fn case_region(case: &Value) -> PlanarRegion {
    let dimension = usize::try_from(case["dimension"].as_u64().unwrap()).unwrap();
    let domain = DesignBox::new(Array1::zeros(dimension), Array1::ones(dimension)).unwrap();
    let cuts = case["cuts"]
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
    if case["defined"].as_bool().unwrap() {
        PlanarRegion::from_box(domain.clone(), domain, cuts).unwrap()
    } else {
        PlanarRegion::new(domain, cuts).unwrap()
    }
}

/// Read the options of one case.
fn case_options(case: &Value) -> PlanarHullOptions {
    PlanarHullOptions {
        tolerance: case["tolerance"].as_f64().unwrap(),
        fixed_variables: (!case["fixed_variables"].is_null())
            .then(|| floats(&case["fixed_variables"])),
        maximum_candidates: case["maximum_candidates"]
            .as_u64()
            .map(|cap| usize::try_from(cap).unwrap()),
    }
}

/// Slices, empty and lower-dimensional results, the counting convention of a fixed point, the undefined
/// status, the work limit, and the input errors match DesignOptPy `PlanarRegion.convex_hull_evidence`.
///
/// The vector `G032-planar-slice-hull.json` comes from DesignOptPy. Status, completeness, vertex shape, and the
/// facet rows (as sets of vertex indices; every case is simplicial, so its facets are unique) are compared exactly;
/// vertex coordinates within `1e-10` times the domain width (one); measures within relative `1e-10`.
///
/// Regression: Rust planar regions had only full-region vertices, which refuse fixed slices, empty sets, and
/// lower-dimensional sets, so slice geometry and its counting convention could not match DesignOptPy.
#[test]
fn slice_hull_matches_the_reference_slices() {
    let vector = reference_vector("G032-planar-slice-hull.json");
    for case in vector["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let evidence = case_region(case)
            .convex_hull_evidence(&case_options(case))
            .unwrap();
        assert_eq!(
            evidence.status.as_str(),
            case["status"].as_str().unwrap(),
            "{name}"
        );
        assert_eq!(
            evidence.complete,
            case["complete"].as_bool().unwrap(),
            "{name}"
        );
        if !evidence.complete {
            assert!(
                evidence.vertices.is_none() && evidence.simplices.is_none(),
                "{name}"
            );
            assert!(evidence.measure.is_none(), "{name}");
            continue;
        }
        let vertices = evidence.vertices.unwrap();
        let shape: Vec<usize> = case["vertex_shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| usize::try_from(value.as_u64().unwrap()).unwrap())
            .collect();
        assert_eq!(vec![vertices.nrows(), vertices.ncols()], shape, "{name}");
        for (row, expected) in vertices
            .rows()
            .into_iter()
            .zip(case["vertices"].as_array().unwrap())
        {
            for (value, wanted) in row.iter().zip(floats(expected)) {
                assert!(
                    (value - wanted).abs() <= 1e-10,
                    "{name}: vertex {value} differs from {wanted}"
                );
            }
        }
        let simplices = evidence.simplices.unwrap();
        let facet_set = |rows: Vec<Vec<usize>>| {
            let mut rows: Vec<Vec<usize>> = rows
                .into_iter()
                .map(|mut row| {
                    row.sort_unstable();
                    row
                })
                .collect();
            rows.sort();
            rows
        };
        let actual = facet_set(
            simplices
                .rows()
                .into_iter()
                .map(|row| row.to_vec())
                .collect(),
        );
        let expected = facet_set(
            case["facets"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| {
                    row.as_array()
                        .unwrap()
                        .iter()
                        .map(|value| usize::try_from(value.as_u64().unwrap()).unwrap())
                        .collect()
                })
                .collect(),
        );
        assert_eq!(
            actual.len(),
            case["facet_count"].as_u64().unwrap() as usize,
            "{name}"
        );
        assert_eq!(actual, expected, "{name}");
        let measure = evidence.measure.unwrap();
        let wanted = number(&case["measure"]);
        assert!(
            (measure - wanted).abs() <= 1e-10 * wanted.abs(),
            "{name}: measure {measure} differs from {wanted}"
        );
    }

    // Invalid inputs are input errors, also for a region that a limit would stop.
    let triangle = case_region(&vector["cases"][0]);
    for invalid in vector["invalid"].as_array().unwrap() {
        let options = PlanarHullOptions {
            tolerance: invalid["tolerance"].as_f64().unwrap(),
            fixed_variables: (!invalid["fixed_variables"].is_null())
                .then(|| floats(&invalid["fixed_variables"])),
            ..Default::default()
        };
        assert!(
            matches!(
                triangle.convex_hull_evidence(&options),
                Err(RegionError::InvalidInput(message)) if message == invalid["message"].as_str().unwrap()
            ),
            "{}",
            invalid["name"]
        );
    }
    let zero_cap = PlanarHullOptions {
        maximum_candidates: Some(0),
        ..Default::default()
    };
    assert!(matches!(
        triangle.convex_hull_evidence(&zero_cap),
        Err(RegionError::InvalidInput(_))
    ));
    assert_eq!(
        PlanarHullStatus::from_name("arithmetic-unavailable"),
        Some(PlanarHullStatus::ArithmeticUnavailable)
    );
}
