//! Projection, release, restoration and evidence in Rosen gradient projection.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::hock_schittkowski;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstraintJacobians, ConstraintResiduals, ConstraintTolerances,
    DifferenceScheme, NonlinearConstraints,
};
use designopt_point::gradient_projection::{
    GradientProjectionOptions, gradient_projection, gradient_projection_with_callbacks,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array1, Array2, ArrayView1, Axis, array};
use serde_json::Value;

fn vector(value: &Value) -> Array1<f64> {
    Array1::from_iter(
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap()),
    )
}

fn check_vector(actual: &Array1<f64>, expected: &Value) {
    let expected = vector(expected);
    assert_eq!(actual.len(), expected.len());
    assert!(
        (actual - &expected).iter().all(|v| v.abs() <= 1e-12),
        "{actual:?} != {expected:?}"
    );
}

/// Count only trial residuals until restoration succeeds and a trial objective is needed.
#[test]
fn projection_and_restoration_match_designoptpy() -> Result<()> {
    let data: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G086-gradient-projection.json"
    ))
    .unwrap();
    let bounds = PointBounds::new(array![-3., -3.], array![3., 3.])?;
    for case in data["cases"].as_array().unwrap() {
        let mut options = GradientProjectionOptions::default();
        for (key, value) in case["options"].as_object().unwrap() {
            match key.as_str() {
                "max_iterations" => {
                    options.common.max_iterations = value.as_u64().unwrap() as usize
                }
                "max_evaluations" => {
                    options.common.max_evaluations = Some(value.as_u64().unwrap() as usize)
                }
                "max_restorations" => options.max_restorations = value.as_u64().unwrap() as usize,
                "max_backtracks" => options.max_backtracks = value.as_u64().unwrap() as usize,
                "tolerance" => options.tolerance = value.as_f64().unwrap(),
                _ => panic!("Unknown option {key}"),
            }
        }
        let mut circle =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![x.dot(&x) - 1.]);
        let mut constraints =
            NonlinearConstraints::new(&mut circle, ConstraintTolerances::uniform(0, 1, 1e-6)?)?;
        let result = gradient_projection_with_callbacks(
            &mut |x: ArrayView1<'_, f64>| Ok(-x.sum()),
            vector(&case["initial_design"]).view(),
            &bounds,
            &mut constraints,
            &options,
            &mut ConstrainedCallbacks {
                gradient: Some(&mut |_: ArrayView1<'_, f64>| Ok(array![-1., -1.])),
                jacobian: Some(&mut |x: ArrayView1<'_, f64>| {
                    Ok(ConstraintJacobians {
                        inequality: Array2::zeros((0, 2)),
                        equality: (2. * &x).insert_axis(Axis(0)),
                    })
                }),
                ..Default::default()
            },
            None,
        );
        if let Some(message) = case["error"].as_str() {
            assert!(matches!(result,Err(DesignOptError::InvalidInput(text)) if text==message));
            continue;
        }
        let r = result?;
        let expected = &case["result"];
        assert_eq!(expected["status"], r.status.as_str(), "{case}");
        assert_eq!(expected["success"], r.success);
        assert_eq!(expected["feasible"].as_bool(), r.feasible);
        check_vector(&r.point, &expected["point"]);
        assert!(
            (r.objective_value.unwrap() - expected["objective_value"].as_f64().unwrap()).abs()
                <= 1e-12
        );
        assert_eq!(expected["n_iterations"], r.n_iterations);
        for (name, count) in r.counts.named_counts() {
            if let Some(value) = expected["counts"].get(name) {
                assert_eq!(value, count.unwrap(), "{name} in {case}");
            }
        }
        let steps = expected["history"].as_array().unwrap();
        assert_eq!(steps.len(), r.history.len());
        for (record, step) in r.history.iter().zip(steps) {
            let evidence = record.gradient_projection.as_ref().unwrap();
            assert_eq!(
                evidence.evaluation.as_ref().unwrap().objective,
                record.objective_value
            );
            check_vector(&record.point, &step["point"]);
            assert_eq!(step["restorations"], evidence.restorations);
            assert_eq!(step["active_rank"], evidence.active_rank);
            assert_eq!(step["step_length"], evidence.step_length);
            if let Some(direction) = &evidence.direction {
                check_vector(direction, &step["direction"]);
            } else {
                assert_eq!(step["direction"]["state"], "unavailable");
            }
        }
        let check = &expected["kkt"];
        if let Some(kkt) = r.kkt {
            check_vector(&kkt.equality_multipliers, &check["equality_multipliers"]);
            assert!(
                (kkt.stationarity_residual - check["stationarity_residual"].as_f64().unwrap())
                    .abs()
                    <= 1e-12
            );
        } else {
            assert_eq!(check["state"], "unavailable");
        }
        let lp = &expected["stationarity_evidence"];
        if let Some(evidence) = r.stationarity_evidence {
            assert_eq!(lp["stationary"], evidence.stationary);
            assert_eq!(lp["threshold"], evidence.threshold);
        } else {
            assert_eq!(lp["state"], "unavailable");
        }
    }
    Ok(())
}

/// A cycle of releases must not hide a stationary vertex with dependent normals.
#[test]
fn dependent_contacts_have_nonnegative_multipliers() -> Result<()> {
    let rows = array![
        [-1., -2., 3., 0.],
        [-1., 0., 3., 2.],
        [3., 2., 1., 3.],
        [0., 0., 0., 3.],
        [1., -4., 0., 0.],
        [2., 4., -1., 0.]
    ];
    let gradient = array![-2., -3., 0., -1.];
    let mut residuals = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(rows.dot(&x), array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(6, 0, 1e-6)?)?;
    let result = gradient_projection_with_callbacks(
        &mut |x: ArrayView1<'_, f64>| Ok(x.dot(&gradient)),
        Array1::zeros(4).view(),
        &PointBounds::new(Array1::from_elem(4, -1.), Array1::ones(4))?,
        &mut constraints,
        &GradientProjectionOptions::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut |_: ArrayView1<'_, f64>| Ok(gradient.clone())),
            jacobian: Some(&mut |_: ArrayView1<'_, f64>| {
                Ok(ConstraintJacobians {
                    inequality: rows.clone(),
                    equality: Array2::zeros((0, 4)),
                })
            }),
            ..Default::default()
        },
        None,
    )?;
    assert!(result.success, "{result:?}");
    assert_eq!(result.n_iterations, 0);
    let lambda = result.kkt.unwrap().inequality_multipliers;
    assert!(lambda.iter().all(|&x| x >= 0.));
    assert!(
        (rows.t().dot(&lambda) + gradient)
            .iter()
            .all(|x| x.abs() < 1e-12)
    );
    Ok(())
}

/// A released row can block the tangent exposed by another release.
#[test]
fn released_contact_can_block_again() -> Result<()> {
    let rows = array![[-2., -1.], [-3., -1.], [1., 3.]];
    let mut residuals = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(rows.dot(&x), array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(3, 0, 1e-6)?)?;
    let result = gradient_projection_with_callbacks(
        &mut |x: ArrayView1<'_, f64>| Ok(-2. * x[0] + 2. * x[1]),
        array![0., 0.].view(),
        &PointBounds::new(array![-1., -1.], array![1., 1.])?,
        &mut constraints,
        &GradientProjectionOptions::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut |_: ArrayView1<'_, f64>| Ok(array![-2., 2.])),
            jacobian: Some(&mut |_: ArrayView1<'_, f64>| {
                Ok(ConstraintJacobians {
                    inequality: rows.clone(),
                    equality: Array2::zeros((0, 2)),
                })
            }),
            ..Default::default()
        },
        None,
    )?;
    assert!(result.success);
    assert_eq!(result.point, array![1., -1.]);
    Ok(())
}

/// A fixed variable's analytic derivatives determine its bound multipliers.
#[test]
fn analytic_fixed_columns_contribute_to_bound_multipliers() -> Result<()> {
    let mut rows =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![2. * x[0] + x[1]]);
    let mut constraints =
        NonlinearConstraints::new(&mut rows, ConstraintTolerances::uniform(0, 1, 1e-6)?)?;
    let result = gradient_projection_with_callbacks(
        &mut |x: ArrayView1<'_, f64>| Ok(3. * x[0] + x[1]),
        array![0., 0.].view(),
        &PointBounds::new(array![0., -1.], array![0., 1.])?,
        &mut constraints,
        &GradientProjectionOptions::default(),
        &mut ConstrainedCallbacks {
            gradient: Some(&mut |_: ArrayView1<'_, f64>| Ok(array![3., 1.])),
            jacobian: Some(&mut |_: ArrayView1<'_, f64>| {
                Ok(ConstraintJacobians {
                    inequality: Array2::zeros((0, 2)),
                    equality: array![[2., 1.]],
                })
            }),
            ..Default::default()
        },
        None,
    )?;
    assert!(result.success);
    let kkt = result.kkt.unwrap();
    assert_eq!(kkt.equality_multipliers, array![-1.]);
    assert_eq!(kkt.lower_multipliers, array![1., 0.]);
    assert_eq!(kkt.upper_multipliers, array![0., 0.]);
    Ok(())
}

/// A rounded first hit must turn exactly onto the bound before the second step.
#[test]
fn bound_hit_and_progress_precede_convergence() -> Result<()> {
    let mut empty = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
    let mut options = GradientProjectionOptions::default();
    options.common.history_limit = Some(0);
    let result = gradient_projection_with_callbacks(
        &mut |x: ArrayView1<'_, f64>| Ok(1000. - 49. * x[0] - x[1]),
        array![0., 0.].view(),
        &PointBounds::new(array![-1., -1.], array![1., 1.])?,
        &mut NonlinearConstraints::bound_only(&mut empty),
        &options,
        &mut ConstrainedCallbacks {
            gradient: Some(&mut |_: ArrayView1<'_, f64>| Ok(array![-49., -1.])),
            ..Default::default()
        },
        Some(&mut |step| {
            assert_eq!(step.point[0], 1.);
            step.iteration == 2
        }),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.point, array![1., 1.]);
    assert_eq!(result.counts.constraints, 1);
    assert!(result.history.is_empty() && result.kkt.is_none());
    Ok(())
}

/// A one-sided gradient can fit while central verification cannot.
#[test]
fn denied_verification_does_not_claim_success() -> Result<()> {
    let mut empty = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
    let mut options = GradientProjectionOptions::default();
    options.common.difference_scheme = DifferenceScheme::OneSided;
    options.common.max_evaluations = Some(3);
    let result = gradient_projection(
        &mut |_: ArrayView1<'_, f64>| Ok(0.),
        array![0.].view(),
        &PointBounds::unbounded(1)?,
        &mut NonlinearConstraints::bound_only(&mut empty),
        &options,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(result.kkt.is_some() && result.stationarity_evidence.is_none() && !result.success);
    Ok(())
}

/// Verify curved and linear examples with independently published solutions.
#[test]
fn hock_schittkowski_reference_minima() -> Result<()> {
    for number in [6, 12, 24] {
        let case = hock_schittkowski(number)?;
        let p = &case.problem;
        let mut rows = |x: ArrayView1<'_, f64>| p.evaluate_constraints(x);
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
        let result = gradient_projection(
            &mut |x: ArrayView1<'_, f64>| p.objective(x),
            p.initial_design.view(),
            &p.bounds,
            &mut constraints,
            &GradientProjectionOptions::default(),
            None,
        )?;
        assert!(
            result.success,
            "HS{number}: {:?}, {:?}",
            result.status, result.point
        );
        assert!((result.objective_value.unwrap() - case.value).abs() < 1e-8);
        assert!(
            (&result.point - &case.design)
                .iter()
                .all(|x| x.abs() < 5e-6)
        );
        for record in &result.history {
            assert!(record.constraints.feasible(&constraints.tolerances)?);
        }
    }
    Ok(())
}
