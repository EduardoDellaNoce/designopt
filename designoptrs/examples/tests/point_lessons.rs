//! Behavior tests of the point-lesson module: the independent check, the swarm stability terms, the
//! results-file record, and the comparison figures.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_core::{DesignOptError, Result};
use designopt_examples::point_lessons::{
    INVALID_NUMERICAL_RESULT, LessonConstraints, PointLesson, PointRun, PointRunSummary,
    lesson_figures, point_run_record, summarize_point_result, swarm_order_two_terms,
};
use designopt_examples::run_results::run_results_document;
use designopt_point::constrained::ConstraintResiduals;
use designopt_point::trajectory::PointTrajectory;
use ndarray::{Array1, Array2, ArrayView1, array};
use serde_json::{Value, json};

/// Read one reference-vector file of this crate as a JSON value.
fn reference_vector(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Decode a JSON number, the NaN tag as NaN, or the unavailable tag as `None`.
fn number(value: &Value) -> Option<f64> {
    if let Some(number) = value.as_f64() {
        return Some(number);
    }
    match (value["state"].as_str(), value["value"].as_str()) {
        (Some("nonfinite"), Some("nan")) => Some(f64::NAN),
        (Some("unavailable"), _) => None,
        _ => panic!("unexpected reference value {value}"),
    }
}

/// Decode a value that Rust holds as `Option<f64>`: the NaN tag and the unavailable tag both read as `None`.
fn optional(value: &Value) -> Option<f64> {
    number(value).filter(|v| !v.is_nan())
}

/// Return a JSON array of numbers or tags as an array; a NaN tag becomes NaN.
fn vector(value: &Value) -> Array1<f64> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|entry| number(entry).unwrap())
        .collect()
}

/// Return a JSON matrix of numbers as an array with one row per entry.
fn matrix(value: &Value) -> Array2<f64> {
    let rows: Vec<Array1<f64>> = value.as_array().unwrap().iter().map(vector).collect();
    let columns = rows.first().map_or(0, Array1::len);
    Array2::from_shape_fn((rows.len(), columns), |(i, j)| rows[i][j])
}

/// Assert that two optional numbers agree: both `None`, or within relative `1e-12` (absolute floor `1e-15`).
fn assert_close(actual: Option<f64>, expected: Option<f64>, what: &str) {
    match (actual, expected) {
        (None, None) => {}
        (Some(a), Some(e)) => assert!(
            (a - e).abs() <= 1e-12 * e.abs() + 1e-15,
            "{what}: {a} differs from {e}"
        ),
        _ => panic!("{what}: {actual:?} differs from {expected:?}"),
    }
}

/// Return a run with a one-row trajectory at its design, as a check case needs no path.
fn run_at(
    point: Array1<f64>,
    objective_value: Option<f64>,
    status: &str,
    success: bool,
) -> PointRun {
    PointRun {
        method: "case".into(),
        trajectory: PointTrajectory {
            iterations: vec![0.0],
            points: point.clone().insert_axis(ndarray::Axis(0)),
            objective_values: vec![objective_value],
            gradients: vec![None],
            feasible: vec![None],
        },
        point,
        objective_value,
        status: status.into(),
        n_iterations: 3,
        solver_success: success,
    }
}

/// Check one case of `G243-point-lesson-checks.json` and return the check and its objective call count.
fn summarize_reference_case(case: &Value) -> (PointRunSummary, usize) {
    let name = case["name"].as_str().unwrap();
    assert_eq!(case["objective"], "sum_of_squares", "{name}");
    let lesson = PointLesson {
        name: name.into(),
        lower: vector(&case["lower"]),
        upper: vector(&case["upper"]),
        reference_points: matrix(&case["reference_points"]),
        reference_objective: case["reference_objective"].as_f64().unwrap(),
    };
    let run = &case["run"];
    let point = vector(&run["point"]);
    let objective_value = optional(&run["objective_value"]);
    let mut objective_calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        objective_calls += 1;
        Ok(x[0] * x[0] + x[1] * x[1])
    };
    let mut constraint =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
    let constraints: Option<&mut LessonConstraints<'_>> = match case["constraint"].as_str().unwrap()
    {
        "x1_at_most_half" => Some(&mut constraint),
        "none" => None,
        other => panic!("unknown constraint fixture {other}"),
    };
    let summary: PointRunSummary = summarize_point_result(
        &lesson,
        run_at(
            point,
            objective_value,
            run["status"].as_str().unwrap(),
            run["solver_success"].as_bool().unwrap(),
        ),
        &mut objective,
        constraints,
        case["feasibility_tolerance"].as_f64().unwrap(),
    )
    .unwrap();
    (summary, objective_calls)
}

/// The independent check reproduces every field of the DesignOptPy check for the seven reference cases.
#[test]
fn point_run_summaries_match_reference_vectors() {
    let vectors = reference_vector("G243-point-lesson-checks.json");
    let cases = vectors["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 7);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let (summary, objective_calls) = summarize_reference_case(case);
        let expected = &case["expected"];
        assert_close(
            summary.recomputed_objective,
            optional(&expected["recomputed_objective"]),
            name,
        );
        assert_eq!(
            summary.termination_reason,
            expected["termination_reason"].as_str().unwrap(),
            "{name}"
        );
        assert_close(
            summary.constraint_violation,
            optional(&expected["constraint_violation"]),
            name,
        );
        assert_eq!(summary.feasible, expected["feasible"].as_bool(), "{name}");
        assert_eq!(
            summary.useful_completion,
            expected["useful_completion"].as_bool().unwrap(),
            "{name}"
        );
        assert_close(
            summary.reference_distance,
            optional(&expected["reference_distance"]),
            name,
        );
        assert_close(
            summary.objective_error,
            optional(&expected["objective_error"]),
            name,
        );
        // A nonfinite design runs no callback.
        assert_eq!(objective_calls, usize::from(name != "g"), "{name}");
    }
    assert_eq!(INVALID_NUMERICAL_RESULT, "invalid_numerical_result");
}

/// The results-file record writes a missing objective as NaN, apart from an unavailable check value.
#[test]
fn point_run_record_keeps_a_missing_objective_apart_from_unavailable_checks() {
    // The thirteen keys of DesignOptPy `point_run_record`.
    const KEYS: [&str; 13] = [
        "constraint_violation",
        "feasible",
        "method",
        "n_iterations",
        "objective_error",
        "objective_value",
        "point",
        "recomputed_objective",
        "reference_distance",
        "solver_success",
        "status",
        "termination_reason",
        "useful_completion",
    ];
    let unavailable = json!({"state": "unavailable"});
    let nan = json!({"state": "nonfinite", "value": "nan"});
    let vectors = reference_vector("G243-point-lesson-checks.json");
    let mut records = Vec::new();
    for case in vectors["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let (summary, _) = summarize_reference_case(case);
        let record = point_run_record(&summary);
        let keys: Vec<&str> = record
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(keys, KEYS, "{name}");
        for key in ["objective_value", "recomputed_objective"] {
            assert!(
                record[key].is_f64() || record[key] == nan,
                "{name}: {key} is {}",
                record[key]
            );
        }
        assert_eq!(
            record["objective_value"] == nan,
            summary.run.objective_value.is_none(),
            "{name}"
        );
        assert_eq!(
            record["recomputed_objective"] == nan,
            summary.recomputed_objective.is_none(),
            "{name}"
        );
        for (key, missing) in [
            ("feasible", summary.feasible.is_none()),
            (
                "constraint_violation",
                summary.constraint_violation.is_none(),
            ),
            ("reference_distance", summary.reference_distance.is_none()),
            ("objective_error", summary.objective_error.is_none()),
        ] {
            assert_eq!(record[key] == unavailable, missing, "{name}: {key}");
        }
        records.push(record);
    }
    // Cases f and g hold the missing objectives and the unavailable checks, so both rules are exercised.
    assert!(
        records
            .iter()
            .any(|record| record["objective_value"] == nan)
    );
    assert!(
        records
            .iter()
            .any(|record| record["recomputed_objective"] == nan)
    );
    assert!(
        records
            .iter()
            .any(|record| record["feasible"] == unavailable)
    );
    assert!(
        run_results_document("point_lessons", 0.0, json!({}), json!({ "runs": records })).is_ok()
    );
}

/// The order-2 terms of the swarm equal the DesignOptPy values, and out-of-domain inputs are input errors.
#[test]
fn swarm_order_two_terms_match_reference_vectors() {
    let vectors = reference_vector("G242-swarm-order-two-terms.json");
    let cases = vectors["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 8);
    // The cases include the asymmetric swarm `(0.7298, 0, 3.3)` that a sum test calls stable,
    // the equality case `(0.001, 0, 0)`, and coefficients of `1e200` that overflow a square.
    for case in cases {
        let (w, c1, c2) = (
            case["inertia"].as_f64().unwrap(),
            case["cognitive"].as_f64().unwrap(),
            case["social"].as_f64().unwrap(),
        );
        let what = format!("({w}, {c1}, {c2})");
        let expected = &case["expected"];
        let terms = swarm_order_two_terms(w, c1, c2);
        if expected["error"] == "invalid_input" {
            assert!(
                matches!(terms, Err(DesignOptError::InvalidInput(_))),
                "{what}: {terms:?}"
            );
        } else if expected["state"] == "unavailable" {
            assert!(matches!(terms, Ok(None)), "{what}: {terms:?}");
        } else {
            let (left, right) = terms.unwrap().unwrap();
            assert_close(Some(left), expected["left"].as_f64(), &what);
            assert_close(Some(right), expected["right"].as_f64(), &what);
            // Exact comparison, so the equality case must not be stable.
            assert_eq!(
                left > right,
                expected["stable"].as_bool().unwrap(),
                "{what}"
            );
        }
    }
}

/// Return the number of SVG elements of `svg` that have the name `element`, after parsing the whole document.
fn count_elements(svg: &str, element: &[u8]) -> usize {
    let mut reader = quick_xml::Reader::from_str(svg);
    let mut count = 0;
    loop {
        match reader.read_event().unwrap() {
            quick_xml::events::Event::Eof => break,
            quick_xml::events::Event::Start(tag) | quick_xml::events::Event::Empty(tag)
                if tag.name().as_ref() == element =>
            {
                count += 1;
            }
            _ => {}
        }
    }
    count
}

/// The path figure draws every run, the boundary, and the minimum; the error figure draws every run's error.
#[test]
fn lesson_figures_draw_each_path_and_its_error() {
    let lesson = PointLesson {
        name: "bowl".into(),
        lower: array![-3.0, -3.0],
        upper: array![3.0, 3.0],
        reference_points: array![[1.0, 1.0]],
        reference_objective: 0.0,
    };
    let summary = |method: &str, path: Array2<f64>, objectives: [f64; 2]| PointRunSummary {
        run: PointRun {
            method: method.into(),
            point: path.row(1).to_owned(),
            objective_value: Some(objectives[1]),
            status: "converged".into(),
            n_iterations: 1,
            solver_success: true,
            trajectory: PointTrajectory {
                iterations: vec![0.0, 1.0],
                points: path,
                objective_values: objectives.map(Some).to_vec(),
                gradients: vec![None, None],
                feasible: vec![None, None],
            },
        },
        recomputed_objective: Some(objectives[1]),
        termination_reason: "converged".into(),
        constraint_violation: Some(0.0),
        feasible: Some(true),
        useful_completion: true,
        reference_distance: Some(0.0),
        objective_error: Some(objectives[1]),
    };
    let summaries = [
        summary("first run", array![[0.0, 0.0], [1.0, 1.0]], [2.0, 0.0]),
        summary("second run", array![[2.0, 2.0], [1.5, 1.5]], [2.0, 0.5]),
    ];
    let mut objective =
        |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0) * (x[0] - 1.0) + (x[1] - 1.0) * (x[1] - 1.0));
    let mut constraint =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.5], array![]);
    let (paths, errors) =
        lesson_figures(&lesson, &summaries, &mut objective, Some(&mut constraint)).unwrap();
    assert!(count_elements(&paths.svg, b"path") > 0);
    for label in [
        "first run",
        "second run",
        "objective contours",
        "inequality boundary 1",
        "analytical minimum",
    ] {
        assert_eq!(
            paths.svg.matches(&format!(">{label}</text>")).count(),
            1,
            "{label}"
        );
    }
    // The four path records and the minimum.
    assert_eq!((paths.plotted, paths.skipped), (5, 0));
    assert!(count_elements(&errors.svg, b"path") > 0);
    for label in ["first run", "second run"] {
        assert_eq!(
            errors.svg.matches(&format!(">{label}</text>")).count(),
            1,
            "{label}"
        );
    }
    // The exact zero error has no position on the logarithmic axis.
    assert_eq!((errors.plotted, errors.skipped), (3, 1));
    assert!(
        errors
            .svg
            .contains("omitted as nonpositive on a log axis: 1")
    );
}
