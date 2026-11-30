//! Protect exact segment kinematics, unreachable launch behavior, refined cycloid travel time, the
//! cycloid solve evidence and stops, and the quadratic-grid bead mapping of DesignOptPy with its height-count check.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_core::{
    BottomUpMapping, DesignOptError, InterpolationCurve, InterpolationMethod, Result,
};
use designopt_examples::bead::{
    BEAD_GRAVITY, CycloidCheck, CycloidReference, CycloidSolveOptions, CycloidSolveStep,
    CycloidSolveTermination, bead_curve_time, bead_polyline_time, bead_slide_mapping,
    bead_slide_time, brachistochrone_endpoint_error, solve_cycloid, solve_cycloid_with,
};
use ndarray::{Array2, ArrayView1, array};

/// Compare a straight segment with constant tangential acceleration and verify smooth cycloid refinement independently.
#[test]
fn bead_segment_times_and_cycloid_refinement_follow_energy_conservation() -> Result<()> {
    let gravity = 9.8;
    let expected = 2.0 * 2.0_f64.sqrt() / (2.0_f64 * gravity).sqrt();
    let time = bead_polyline_time(array![0.0, 1.0].view(), array![1.0, 0.0].view(), gravity)?;
    assert!((time - expected).abs() < 1e-14);
    let straight = InterpolationCurve::new(
        array![0.0, 1.0],
        array![1.0, 0.0],
        InterpolationMethod::Linear,
        false,
    )?;
    assert!((bead_curve_time(&straight, 16, gravity)? - expected).abs() < 1e-14);
    assert_eq!(
        bead_polyline_time(
            array![0.0, 0.5, 1.0].view(),
            array![1.0, 1.0, 0.0].view(),
            gravity
        )?,
        f64::INFINITY
    );
    assert!(
        bead_polyline_time(
            array![0.0, 0.5, 1.0].view(),
            array![1.0, 1.1, 0.0].view(),
            gravity
        )
        .is_err()
    );
    let reference = solve_cycloid(1.0, 1.0)?;
    let analytic = reference.travel_time(gravity)?;
    let coarse = reference.sample(9)?;
    let fine = reference.sample(513)?;
    let coarse_error =
        (bead_polyline_time(coarse.column(0), coarse.column(1), gravity)? - analytic).abs();
    let fine_error =
        (bead_polyline_time(fine.column(0), fine.column(1), gravity)? - analytic).abs();
    assert!(fine_error < coarse_error && fine_error < 1e-5);
    assert_eq!(fine.row(0), array![0.0, 1.0]);
    assert_eq!(fine.row(512), array![1.0, 0.0]);
    Ok(())
}

/// Signed endpoint errors retain direction and the series keeps horizontal accuracy near its switching angle.
#[test]
fn signed_cycloid_endpoint_errors_retain_sign_and_small_angle_accuracy() -> Result<()> {
    let residual = brachistochrone_endpoint_error([1.0, 1.0], [4.0, 2.0])?;
    assert!((residual[0] + 3.8414709848078967).abs() < 1e-14);
    assert!((residual[1] - 1.5403023058681398).abs() < 1e-14);
    for (angle, reference) in [
        (0.002, 1.333333066666692e-9),
        (0.999, 0.1580697381433786),
        (1.0, 0.1585290151921035),
        (1.5, 0.5025050133959456),
    ] {
        let value = brachistochrone_endpoint_error([1.0, angle], [reference, 0.0])?;
        assert!(value[0].abs() <= 4.0 * f64::EPSILON * reference);
    }
    let near_vertical =
        brachistochrone_endpoint_error([1e12, 1e-6], [1.6666666666665833e-7, 0.4999999999999583])?;
    assert!(near_vertical.iter().all(|value| value.abs() <= 1e-13));
    let inconsistent = CycloidReference {
        radius: 1.0,
        angle: 1.0,
        horizontal_distance: 4.0,
        vertical_distance: 2.0,
        endpoint_tolerance: 1e-8,
    };
    assert!(inconsistent.sample(2).is_err());
    Ok(())
}

/// Read one reference-vector file of this crate as a JSON value.
fn reference_vector(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Return a number of a reference vector, or `None` for the tag `{"state": "unavailable"}`.
fn optional_number(value: &serde_json::Value) -> Option<f64> {
    if value.get("state").and_then(serde_json::Value::as_str) == Some("unavailable") {
        None
    } else {
        Some(value.as_f64().unwrap())
    }
}

/// Assert that two finite values agree within a relative tolerance.
fn assert_relative(actual: f64, expected: f64, tolerance: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs(),
        "{what}: {actual} differs from {expected}"
    );
}

/// The cycloid solve gives the DesignOptPy radius, angle, time, termination, and failed checks.
///
/// Fixture: `G221-cycloid-reference.json`, the qualified solves of the end points `(4, 2)`, `(1, 1)`,
/// `(pi, 2)`, `(1, 1000)`, and `(1000, 1)`, and the allowance stops 1 and 2 at `(4, 2)`.
/// Tolerance: radius, angle, and travel time within `1e-12` relative; termination, failed checks,
/// the evaluation counts of the stop cases, and their angles exact. The iteration counts are not
/// compared, because bisection steps and Brent steps differ.
///
/// Regression: a different root, check, or stop rule than DesignOptPy.
#[test]
fn cycloid_solve_matches_the_reference_vectors() -> Result<()> {
    let vectors = reference_vector("G221-cycloid-reference.json");
    let cases = vectors["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 7);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let options = CycloidSolveOptions {
            max_function_evaluations: optional_number(&case["max_function_evaluations"])
                .map(|value| value as usize),
            endpoint_tolerance: case["endpoint_tolerance"].as_f64().unwrap(),
            ..Default::default()
        };
        let solve = solve_cycloid_with(
            case["horizontal_distance"].as_f64().unwrap(),
            case["vertical_distance"].as_f64().unwrap(),
            &options,
            None,
        )?;
        let evidence = &solve.evidence;
        assert_eq!(
            Some(evidence.termination),
            CycloidSolveTermination::from_name(case["termination"].as_str().unwrap()),
            "{name}: termination"
        );
        let failed: Vec<Option<CycloidCheck>> = case["failed_checks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|check| CycloidCheck::from_name(check.as_str().unwrap()))
            .collect();
        assert_eq!(
            failed,
            evidence
                .failed_checks
                .iter()
                .map(|check| Some(*check))
                .collect::<Vec<_>>(),
            "{name}: failed checks"
        );
        let expected_radius = optional_number(&case["radius"]);
        match case.get("function_evaluations") {
            // A stop case: exact counts and angle; the radius agrees or is unavailable in both.
            Some(count) => {
                assert!(solve.reference.is_none(), "{name}: a stop never qualifies");
                assert_eq!(
                    evidence.function_evaluations as u64,
                    count.as_u64().unwrap(),
                    "{name}: evaluations"
                );
                assert_eq!(
                    evidence.angle,
                    case["angle"].as_f64().unwrap(),
                    "{name}: angle"
                );
                assert_eq!(
                    evidence.radius.is_some(),
                    expected_radius.is_some(),
                    "{name}"
                );
                if let (Some(actual), Some(expected)) = (evidence.radius, expected_radius) {
                    assert_relative(actual, expected, 1e-12, name);
                }
            }
            None => {
                let reference = solve.reference.as_ref().unwrap();
                assert_relative(reference.radius, expected_radius.unwrap(), 1e-12, name);
                assert_relative(
                    reference.angle,
                    case["angle"].as_f64().unwrap(),
                    1e-12,
                    name,
                );
                assert_relative(
                    reference.travel_time(BEAD_GRAVITY)?,
                    case["travel_time"].as_f64().unwrap(),
                    1e-12,
                    name,
                );
            }
        }
    }
    Ok(())
}

/// The callback sees every residual evaluation in order, and a `true` return stops the solve.
///
/// Fixture: the end point `(4, 2)` with the default options, once with a recording callback that
/// returns `false` and once with a callback that returns `true` at evaluation 3.
///
/// Regression: skipped evaluations, an ignored stop request, or a stopped solve that qualifies.
#[test]
fn cycloid_callback_sees_every_evaluation_and_can_stop() -> Result<()> {
    let options = CycloidSolveOptions::default();
    let mut steps = Vec::new();
    let mut record = |step: &CycloidSolveStep| {
        steps.push(*step);
        false
    };
    let solve = solve_cycloid_with(4.0, 2.0, &options, Some(&mut record))?;
    assert!(solve.reference.is_some());
    let evaluations: Vec<usize> = steps.iter().map(|step| step.evaluation).collect();
    assert_eq!(
        evaluations,
        (1..=solve.evidence.function_evaluations).collect::<Vec<_>>()
    );
    assert_eq!(steps[0].angle, 0.0);
    assert_eq!(steps[1].angle, std::f64::consts::TAU);

    let mut stop = |step: &CycloidSolveStep| step.evaluation == 3;
    let stopped = solve_cycloid_with(4.0, 2.0, &options, Some(&mut stop))?;
    assert!(stopped.reference.is_none());
    assert_eq!(
        stopped.evidence.termination,
        CycloidSolveTermination::CallbackStop
    );
    assert_eq!(stopped.evidence.function_evaluations, 3);
    assert_eq!(stopped.evidence.failed_checks[0], CycloidCheck::Termination);
    Ok(())
}

/// Invalid options are input errors before the first evaluation, and a bracket without a sign
/// change is a numerical error after the two bracket ends.
///
/// Fixture: `max_iterations: 0` and `max_function_evaluations: Some(0)` at `(4, 2)`; the shallow
/// end point `(1e33, 1)`, whose computed residual at `2*pi` stays positive. A counting callback
/// records the evaluations of each call.
///
/// Regression: work before validation, or a converged termination on a bracket without a root.
#[test]
fn cycloid_solve_rejects_invalid_options_before_evaluating() {
    for options in [
        CycloidSolveOptions {
            max_iterations: 0,
            ..Default::default()
        },
        CycloidSolveOptions {
            max_function_evaluations: Some(0),
            ..Default::default()
        },
    ] {
        let mut count = 0;
        let mut counter = |_: &CycloidSolveStep| {
            count += 1;
            false
        };
        assert!(matches!(
            solve_cycloid_with(4.0, 2.0, &options, Some(&mut counter)),
            Err(DesignOptError::InvalidInput(_))
        ));
        assert_eq!(count, 0);
    }
    let mut count = 0;
    let mut counter = |_: &CycloidSolveStep| {
        count += 1;
        false
    };
    assert!(matches!(
        solve_cycloid_with(
            1e33,
            1.0,
            &CycloidSolveOptions::default(),
            Some(&mut counter)
        ),
        Err(DesignOptError::Numerical(_))
    ));
    assert_eq!(count, 2);
}

/// The quadratic-grid time model is exact for the straight line at every grid size.
///
/// Fixture: `H = 4`, `V = 2`, the straight line `h = V*(1 - x/H)`, and 2, 17, and 5000 points.
/// Tolerance: `1e-12` relative to `sqrt(2*(H^2 + V^2)/(g*V))`.
///
/// Regression: a different grid, speed rule, or segment time than DesignOptPy `bead_slide_time`.
#[test]
fn bead_slide_time_is_exact_for_the_straight_line() -> Result<()> {
    let (horizontal, vertical) = (4.0, 2.0);
    let exact =
        (2.0 * (horizontal * horizontal + vertical * vertical) / (BEAD_GRAVITY * vertical)).sqrt();
    for points in [2, 17, 5000] {
        let mut line = |x: ArrayView1<'_, f64>| Ok(x.mapv(|x| vertical * (1.0 - x / horizontal)));
        let time = bead_slide_time(&mut line, horizontal, vertical, points)?;
        assert_relative(time, exact, 1e-12, &format!("{points} points"));
    }
    Ok(())
}

/// The bead mapping rejects the height count whose spacing `H/(N + 1)` has no `N + 1`.
///
/// Fixture: `H = 4`, `V = 2`, `N = usize::MAX`, and 2 grid points. The check comes before any allocation,
/// so the test allocates nothing large.
///
/// Regression: an arithmetic overflow instead of an input error (a panic in a debug build, and a spacing
/// `H / 0` in a release build).
#[test]
fn bead_slide_mapping_rejects_a_height_count_without_a_spacing() {
    match bead_slide_mapping(4.0, 2.0, usize::MAX, 2) {
        Err(DesignOptError::InvalidInput(message)) => {
            assert_eq!(message, "number_heights must be less than usize::MAX");
        }
        other => panic!("expected an input error, got {:?}", other.map(|_| ())),
    }
}

/// The bead mapping gives the DesignOptPy node positions and PCHIP travel times.
///
/// Fixture: `G220-bead-slide-pchip-times.json`: `H = 4`, `V = 2`, three heights, 101 and 5000 grid
/// points, and four designs (the straight line, a curve below it, a curve near the start height, and a
/// curve flat at the start height). Tolerance: node positions exact; finite times within `1e-10`
/// relative; `+inf` exact.
///
/// Regression: a different grid, interpolant, or launch rule than DesignOptPy.
#[test]
fn bead_slide_mapping_matches_the_reference_vectors() -> Result<()> {
    let vectors = reference_vector("G220-bead-slide-pchip-times.json");
    for case in vectors["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let mut setup = bead_slide_mapping(
            case["horizontal_distance"].as_f64().unwrap(),
            case["vertical_distance"].as_f64().unwrap(),
            case["number_heights"].as_u64().unwrap() as usize,
            case["interpolation_points"].as_u64().unwrap() as usize,
        )?;
        let positions: Vec<f64> = case["node_positions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|value| value.as_f64().unwrap())
            .collect();
        assert_eq!(setup.node_positions.to_vec(), positions, "{name}: nodes");
        let rows = case["designs"].as_array().unwrap();
        let designs = Array2::from_shape_vec(
            (rows.len(), positions.len()),
            rows.iter()
                .flat_map(|row| row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()))
                .collect(),
        )
        .unwrap();
        let response = setup.mapping.map(designs.view())?;
        let times = response.performance_measure();
        for (row, expected) in case["travel_times"].as_array().unwrap().iter().enumerate() {
            let actual = times[(row, 0)];
            if expected.get("value").and_then(serde_json::Value::as_str)
                == Some("positive_infinity")
            {
                assert_eq!(actual, f64::INFINITY, "{name}: row {row}");
            } else {
                assert_relative(actual, expected.as_f64().unwrap(), 1e-10, name);
            }
        }
    }
    Ok(())
}
