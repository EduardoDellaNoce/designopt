//! Protects the gradient-arrow policies of result figures: retained selection, reference
//! differences, and the input rules that keep every policy free of hidden objective calls.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::differentiation::{
    CoordinateControl, DEFAULT_FORWARD_GRADIENT_STEP, FirstDerivativeStencil,
};
use designopt_point::trajectory::{
    GradientPolicy, PointTrajectory, ReferenceGradientOptions, RetainedGradient, summary_gradient,
};
use designopt_point::{Objective, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, array};
use serde_json::Value;
use std::cell::Cell;
use std::path::Path;

/// Read one reference-vector file of this crate.
fn reference_vectors(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).expect("reference vector exists"))
        .expect("reference vector is JSON")
}

/// Decode a list of numbers.
fn vector(item: &Value) -> Array1<f64> {
    item.as_array()
        .expect("a list")
        .iter()
        .map(|v| v.as_f64().expect("a number"))
        .collect()
}

/// Return the grid box `[-1, 1]^2` of the fixtures.
fn unit_region() -> PointBounds {
    PointBounds::new(array![-1.0, -1.0], array![1.0, 1.0]).unwrap()
}

/// Return a trajectory of one row at `start`, without retained gradients.
fn start_only(start: [f64; 2]) -> PointTrajectory {
    PointTrajectory {
        iterations: vec![0.0],
        points: Array2::from_shape_vec((1, 2), start.to_vec()).unwrap(),
        objective_values: vec![None],
        gradients: vec![None],
        feasible: vec![None],
    }
}

/// The retained policy selects the DesignOptPy record: the first one with a two-entry finite
/// nonzero gradient whose origin lies in the grid box; an empty gradient, a zero gradient, and an
/// origin outside the box are skipped, and no usable record gives no arrow.
///
/// Fixture: `G132-retained-gradient-selection.json` (grid box `[-1, 1]^2`; records with an empty
/// gradient, a zero gradient, an origin `[2, 0]`, and an origin `[0.2, -0.4]` with gradient
/// `[3, 4]`; then the same records without the last one, expected `{"state": "unavailable"}`).
/// Each record is one trajectory row after the initial row; the empty gradient becomes a
/// zero-length `RetainedGradient::gradient`. Comparison: the iteration exactly, the origin and the
/// gradient within absolute `1e-12`; no objective call and `evaluations == 0`.
/// Regression: an empty gradient drawn as zero, an arrow at an undrawn design, or a derivative
/// query under the retained policy.
#[test]
fn retained_policy_matches_the_selection_vectors() {
    let vectors = reference_vectors("G132-retained-gradient-selection.json");
    for case in vectors["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let records = case["history"].as_array().unwrap();
        let rows = records.len() + 1;
        let mut points = Array2::zeros((rows, 2));
        let mut iterations = vec![0.0];
        let mut gradients = vec![None];
        for (k, record) in records.iter().enumerate() {
            let origin = vector(&record["starting_point"]);
            points.row_mut(k + 1).assign(&origin);
            iterations.push(record["iteration"].as_f64().unwrap());
            gradients.push(Some(RetainedGradient {
                origin,
                gradient: vector(&record["gradient"]),
            }));
        }
        let trajectory = PointTrajectory {
            iterations,
            points,
            objective_values: vec![Some(0.0); rows],
            gradients,
            feasible: vec![None; rows],
        };
        let region =
            PointBounds::new(vector(&case["grid_low"]), vector(&case["grid_high"])).unwrap();
        let selected =
            summary_gradient(&trajectory, GradientPolicy::Retained, &region, None, None).unwrap();
        let expected = &case["expected"];
        if expected["iteration"]["state"] == "unavailable" {
            assert!(selected.is_none(), "{name}");
            continue;
        }
        let selected = selected.expect(name);
        assert_eq!(selected.policy, GradientPolicy::Retained);
        assert_eq!(
            selected.iteration,
            Some(expected["iteration"].as_u64().unwrap() as usize),
            "{name}"
        );
        assert_eq!(selected.evaluations, 0);
        for (actual, wanted) in [
            (&selected.origin, vector(&expected["origin"])),
            (&selected.gradient, vector(&expected["gradient"])),
        ] {
            for (a, w) in actual.iter().zip(&wanted) {
                assert!((a - w).abs() <= 1e-12, "{name}: {a} differs from {w}");
            }
        }
        assert_eq!(
            selected.legend_label(),
            "retained gradient, iteration 4 (ascent, schematic)"
        );
    }
}

/// The reference policy differentiates the objective at the start design with the requested
/// stencil and counts the rows it evaluated.
///
/// Fixture: a one-row trajectory at `[0.5, -0.25]`, region `[-1, 1]^2`, and the objective
/// `x0^2 + 3 x1^2` (gradient `[1, -1.5]`), whose calls a closure counts. The central stencil
/// (default options) is exact for a quadratic up to rounding: tolerance `1e-8`, 4 rows (two probes
/// per coordinate, no center). The forward stencil with `DEFAULT_FORWARD_GRADIENT_STEP` has an
/// `O(h)` error: tolerance `1e-6`, 3 rows (the center and one probe per coordinate). Each time
/// `evaluations` equals the counted calls, and the origin is the start design.
/// Regression: a wrong gradient, a moved origin, a stencil option without effect, or a row count
/// that differs from the calls.
#[test]
fn reference_policy_returns_the_central_difference_gradient_of_a_quadratic() {
    let calls = Cell::new(0_usize);
    let mut objective = |x: ArrayView1<'_, f64>| -> Result<f64> {
        calls.set(calls.get() + 1);
        Ok(x[0] * x[0] + 3.0 * x[1] * x[1])
    };
    let trajectory = start_only([0.5, -0.25]);
    let forward = ReferenceGradientOptions {
        relative_step: CoordinateControl::Scalar(DEFAULT_FORWARD_GRADIENT_STEP),
        stencil: FirstDerivativeStencil::Forward,
        ..ReferenceGradientOptions::default()
    };
    for (options, tolerance, rows) in [(None, 1e-8, 4), (Some(&forward), 1e-6, 3)] {
        calls.set(0);
        let arrow = summary_gradient(
            &trajectory,
            GradientPolicy::Reference,
            &unit_region(),
            Some(&mut objective as &mut dyn Objective),
            options,
        )
        .unwrap()
        .expect("the reference policy draws an arrow");
        assert_eq!(arrow.origin, array![0.5, -0.25]);
        assert!((arrow.gradient[0] - 1.0).abs() <= tolerance, "{arrow:?}");
        assert!((arrow.gradient[1] + 1.5).abs() <= tolerance, "{arrow:?}");
        assert_eq!((arrow.evaluations, calls.get()), (rows, rows));
        assert_eq!(arrow.iteration, None);
        assert_eq!(
            arrow.legend_label(),
            "gradient at the start (ascent, schematic)"
        );
    }
}

/// The retained and none policies make no objective call: an objective or reference options
/// passed with them are input errors, and the none policy without them gives no arrow.
///
/// Fixture: the one-row trajectory and an objective that counts its calls; the policies
/// `Retained` and `GradientPolicy::None` with that objective, `Retained` with default reference
/// options, and `GradientPolicy::None` alone. Expect `InvalidInput`, `InvalidInput`,
/// `InvalidInput`, and `Ok(None)`, and zero calls.
/// Regression: an input without effect, or a derivative call under a policy that promises none.
#[test]
fn retained_and_none_policies_reject_an_objective_and_make_no_call() {
    let calls = Cell::new(0_usize);
    let mut objective = |_: ArrayView1<'_, f64>| -> Result<f64> {
        calls.set(calls.get() + 1);
        Ok(0.0)
    };
    let trajectory = start_only([0.5, -0.25]);
    let region = unit_region();
    for policy in [GradientPolicy::Retained, GradientPolicy::None] {
        let result = summary_gradient(
            &trajectory,
            policy,
            &region,
            Some(&mut objective as &mut dyn Objective),
            None,
        );
        assert!(
            matches!(result, Err(DesignOptError::InvalidInput(_))),
            "{}",
            policy.as_str()
        );
    }
    let options = ReferenceGradientOptions::default();
    assert!(matches!(
        summary_gradient(
            &trajectory,
            GradientPolicy::Retained,
            &region,
            None,
            Some(&options)
        ),
        Err(DesignOptError::InvalidInput(_))
    ));
    assert!(
        summary_gradient(&trajectory, GradientPolicy::None, &region, None, None)
            .unwrap()
            .is_none()
    );
    assert_eq!(calls.get(), 0);
}

/// The reference policy without an objective is an input error, and the policy names round-trip
/// under the choice-name rule.
///
/// Fixture: the one-row trajectory and the policy `Reference` without an objective; the names
/// `"retained"`, `"reference"`, `"none"`, `"Reference"` in another letter case, and the near miss `"ref"`.
/// Regression: a silent missing arrow where the caller asked for a derivative, or a name that
/// differs from DesignOptPy.
#[test]
fn reference_policy_without_objective_is_an_input_error() {
    let result = summary_gradient(
        &start_only([0.5, -0.25]),
        GradientPolicy::Reference,
        &unit_region(),
        None,
        None,
    );
    assert!(matches!(
        result,
        Err(DesignOptError::InvalidInput(message))
            if message == "the reference gradient policy needs an objective"
    ));
    for policy in [
        GradientPolicy::Retained,
        GradientPolicy::Reference,
        GradientPolicy::None,
    ] {
        assert_eq!(GradientPolicy::from_name(policy.as_str()), Some(policy));
    }
    assert_eq!(
        GradientPolicy::from_name("Reference"),
        Some(GradientPolicy::Reference)
    );
    assert_eq!(GradientPolicy::from_name("ref"), None);
    assert_eq!(GradientPolicy::default(), GradientPolicy::Reference);
}
