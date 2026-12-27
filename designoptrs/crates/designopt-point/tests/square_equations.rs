//! Check the square-system observation contract independently of a solver.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::{EquationOptions, EquationProblem, EvaluationBudget, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, array};
use serde::Deserialize;

#[derive(Deserialize)]
struct Vector {
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    residual: String,
    initial_design: Vec<f64>,
    points: Vec<[f64; 2]>,
    residuals: Option<Vec<[f64; 2]>>,
    error: Option<String>,
}

/// Direct calls bypass the solver cap, reject bad rows, and preserve the empty matrix shape.
#[test]
fn square_observations_match_designoptpy() -> Result<()> {
    let vector: Vector = serde_json::from_str(include_str!(
        "data/reference-vectors/G076-square-equations.json"
    ))
    .unwrap();
    for case in vector.cases {
        let mut calls = 0;
        let mut residual = |x: ArrayView1<'_, f64>| {
            calls += 1;
            Ok(match case.residual.as_str() {
                "quadratic" => x.mapv(|t| t * t - 4.0),
                "rectangular" => array![x[0]],
                "nonfinite" => Array1::from_elem(x.len(), f64::INFINITY),
                _ => panic!("unknown vector model"),
            })
        };
        let mut problem = EquationProblem::new(
            &mut residual,
            case.initial_design.into(),
            None,
            Some(PointBounds::new(array![0., 0.], array![4., 4.])?),
            EvaluationBudget { total: Some(0) },
        )?;
        let points = Array2::from(case.points);
        let result = problem.evaluate_residuals(points.view());
        if let Some(expected) = case.residuals {
            assert_eq!(result?, Array2::from(expected));
            assert_eq!(calls, points.nrows());
        } else {
            assert_eq!(case.error.as_deref(), Some("ValueError"));
            assert!(result.is_err());
            assert_eq!(calls, usize::from(case.residual != "quadratic"));
        }
    }
    Ok(())
}

/// Reject invalid controls and starts before any model call, but permit zero work limits.
#[test]
fn validation_precedes_evaluation() -> Result<()> {
    let mut residual =
        |_: ArrayView1<'_, f64>| -> Result<Array1<f64>> { panic!("unexpected callback") };
    for start in [array![], array![f64::NAN], array![-1.], array![0., 1.]] {
        assert!(
            EquationProblem::new(
                &mut residual,
                start,
                None,
                Some(PointBounds::new(array![0.], array![1.])?),
                Default::default(),
            )
            .is_err()
        );
    }
    let valid = EquationOptions {
        max_iterations: 0,
        max_evaluations: Some(0),
        ..Default::default()
    };
    valid.validate()?;
    for (field, invalid) in [
        (
            "gradient_tolerance",
            EquationOptions {
                gradient_tolerance: f64::INFINITY,
                ..valid
            },
        ),
        (
            "step_tolerance",
            EquationOptions {
                step_tolerance: -1.,
                ..valid
            },
        ),
        (
            "residual_tolerance",
            EquationOptions {
                residual_tolerance: f64::NAN,
                ..valid
            },
        ),
        (
            "jacobian_step",
            EquationOptions {
                jacobian_step: 0.,
                ..valid
            },
        ),
        (
            "history_stride",
            EquationOptions {
                history_stride: 0,
                ..valid
            },
        ),
        (
            "history_limit",
            EquationOptions {
                history_limit: Some(0),
                ..valid
            },
        ),
        (
            "evaluation_batch_size",
            EquationOptions {
                evaluation_batch_size: Some(0),
                ..valid
            },
        ),
    ] {
        assert!(invalid.validate().unwrap_err().to_string().contains(field));
    }
    Ok(())
}
