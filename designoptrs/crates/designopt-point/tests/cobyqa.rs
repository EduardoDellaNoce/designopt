//! Behavioral checks for constrained optimization by quadratic approximations.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::benchmarks::hock_schittkowski;
use designopt_point::cobyqa::{CobyqaDiagnostics, CobyqaOptions, cobyqa};
use designopt_point::constrained::{
    ConstrainedDiagnostics, ConstrainedIteration, ConstraintResiduals, NonlinearConstraints,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{ArrayView1, array};

fn diagnostics(record: &ConstrainedIteration) -> &CobyqaDiagnostics {
    match record.diagnostics.as_deref() {
        Some(ConstrainedDiagnostics::Cobyqa(step)) => step,
        _ => panic!("Missing COBYQA diagnostics."),
    }
}

/// Check the curved equations, inequalities and bounds of Hock and Schittkowski.
#[test]
fn reference_minima_with_active_constraints() -> Result<()> {
    for number in [6, 14, 71, 76] {
        let case = hock_schittkowski(number)?;
        let problem = &case.problem;
        let mut rows = |x: ArrayView1<'_, f64>| problem.evaluate_constraints(x);
        let mut constraints =
            NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
        let result = cobyqa(
            &mut |x: ArrayView1<'_, f64>| problem.objective(x),
            problem.initial_design.view(),
            &problem.bounds,
            &mut constraints,
            &CobyqaOptions::default(),
            None,
        )?;
        assert!(
            result.success && result.feasible == Some(true),
            "HS{number} after {} trials at {:?}: {:?} {}",
            result.n_iterations,
            result.point,
            result.status,
            result.message
        );
        assert!((result.objective_value.unwrap() - case.value).abs() < 1e-8);
        assert!(
            (&result.point - &case.design)
                .iter()
                .all(|d| d.abs() < 2e-6)
        );
        assert!(result.stationarity_evidence.is_none());
        let last = diagnostics(result.history.last().unwrap());
        assert_eq!(last.radius, CobyqaOptions::default().final_radius);
        assert!(last.model_hessians.is_none());
    }
    Ok(())
}

/// Compare the corrected trial, stored derivatives, witness and work to DesignOptPy.
#[test]
fn first_correction_matches_designoptpy() -> Result<()> {
    let expected: serde_json::Value =
        serde_json::from_str(include_str!("data/reference-vectors/G125-cobyqa.json")).unwrap();
    let controls = &expected["options"];
    let mut rows = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![x[0] * x[0] - 4. * x[1]], array![])
    };
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let result = cobyqa(
        &mut |x: ArrayView1<'_, f64>| Ok(2. * x[1] - x[0]),
        array![0., 0.].view(),
        &PointBounds::new(array![-4., -4.], array![4., 4.])?,
        &mut constraints,
        &CobyqaOptions {
            initial_radius: controls["initial_radius"].as_f64().unwrap(),
            max_iterations: controls["max_iterations"].as_u64().unwrap() as usize,
            retain_model: controls["retain_model"].as_bool().unwrap(),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(expected["status"], result.status.as_str());
    assert_eq!(expected["success"], result.success);
    assert_eq!(expected["feasible"], result.feasible.unwrap());
    assert_eq!(expected["objective"], result.counts.objective);
    assert_eq!(expected["constraints"], result.counts.constraints);
    assert_eq!(expected["subproblems"], result.counts.subproblems);
    let step = diagnostics(&result.history[0]);
    assert!(step.accepted);
    assert_eq!(expected["step_kind"], step.step_kind);
    let close = |x: f64, y: &serde_json::Value| {
        assert!(
            (x - y.as_f64().unwrap()).abs() < 1e-12,
            "{x} differs from {y}"
        )
    };
    close(
        result.objective_value.unwrap(),
        &expected["objective_value"],
    );
    close(
        result.final_constraints.unwrap().inequality[0],
        &expected["inequality"][0],
    );
    close(step.penalty, &expected["penalty"]);
    close(
        step.predicted_reduction.unwrap(),
        &expected["predicted_reduction"],
    );
    close(step.reduction_ratio.unwrap(), &expected["reduction_ratio"]);
    for (name, values) in [
        ("point", &result.point),
        ("normal_step", step.normal_step.as_ref().unwrap()),
        ("tangential_step", step.tangential_step.as_ref().unwrap()),
        ("trial_point", step.trial_point.as_ref().unwrap()),
    ] {
        for (i, &value) in values.iter().enumerate() {
            close(value, &expected[name][i]);
        }
    }
    for ((i, j), &v) in step.model_gradients.as_ref().unwrap().indexed_iter() {
        close(v, &expected["model_gradients"][i][j]);
    }
    for ((i, j, k), &v) in step.model_hessians.as_ref().unwrap().indexed_iter() {
        close(v, &expected["model_hessians"][i][j][k]);
    }
    let payload = serde_json::to_value(step).unwrap();
    assert_eq!(
        payload["model_hessians"]["dim"],
        serde_json::json!([2, 2, 2])
    );
    Ok(())
}

/// A negative-infinite row must leave the finite constraint and the original witness intact.
#[test]
fn inactive_inequality_has_zero_model_derivatives() -> Result<()> {
    let mut rows = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![f64::NEG_INFINITY, x[0] - 0.5], array![])
    };
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?.with_rejection();
    let result = cobyqa(
        &mut |x: ArrayView1<'_, f64>| Ok(-x[0]),
        array![0.].view(),
        &PointBounds::new(array![-2.], array![2.])?,
        &mut constraints,
        &CobyqaOptions {
            retain_model: true,
            ..Default::default()
        },
        None,
    )?;
    assert!(result.success && (result.point[0] - 0.5).abs() < 1e-6);
    assert_eq!(result.rejected_evaluations, 0);
    assert_eq!(
        result.final_constraints.unwrap().inequality[0],
        f64::NEG_INFINITY
    );
    let model = diagnostics(&result.history[0]);
    assert_eq!(model.model_gradients.as_ref().unwrap()[(1, 0)], 0.);
    assert_eq!(model.model_hessians.as_ref().unwrap()[(1, 0, 0)], 0.);
    Ok(())
}

/// A finite row at the final short trial invalidates an otherwise inactive model.
#[test]
fn final_trial_cannot_hide_a_changed_inequality() -> Result<()> {
    let mut rows = |x: ArrayView1<'_, f64>| {
        let g = if (x[0] - 0.25).abs() < 0.1 {
            -1.
        } else {
            f64::NEG_INFINITY
        };
        ConstraintResiduals::new(array![g], array![])
    };
    let mut constraints =
        NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?.with_rejection();
    let result = cobyqa(
        &mut |x: ArrayView1<'_, f64>| Ok((x[0] - 0.25).powi(2)),
        array![0.].view(),
        &PointBounds::new(array![-2.], array![2.])?,
        &mut constraints,
        &CobyqaOptions {
            final_radius: 1.,
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert!(!result.success);
    assert_eq!(result.counts.constraints, 4);
    assert_eq!(result.point, array![0.]);
    assert_eq!(
        result.final_constraints.unwrap().inequality[0],
        f64::NEG_INFINITY
    );
    Ok(())
}

/// A denied residual evaluation leaves the complete witness of the retained sample intact.
#[test]
fn partial_trial_preserves_the_observation() -> Result<()> {
    let mut count = 0;
    let mut rows = |x: ArrayView1<'_, f64>| {
        count += 1;
        ConstraintResiduals::new(array![x[0] - 2. * count as f64], array![])
    };
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let result = cobyqa(
        &mut |x: ArrayView1<'_, f64>| Ok(-x[0]),
        array![0.].view(),
        &PointBounds::new(array![-2.], array![3.])?,
        &mut constraints,
        &CobyqaOptions {
            max_evaluations: 5,
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(result.budget_exhausted && !result.success);
    assert_eq!(result.counts.objective, 3);
    assert_eq!(result.counts.constraints, 2);
    assert_eq!(count, 2);
    assert_eq!(result.point, array![1.]);
    assert_eq!(result.objective_value, Some(-1.));
    assert_eq!(result.final_constraints.unwrap().inequality, array![-3.]);
    assert!(result.observation_witness.is_some());
    Ok(())
}

/// A tangent minimizer can release an incorrectly active coordinate at a corner.
#[test]
fn tangent_releases_the_first_bound() -> Result<()> {
    let mut rows = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
    let mut constraints = NonlinearConstraints::bound_only(&mut rows);
    let result = cobyqa(
        &mut |x: ArrayView1<'_, f64>| {
            Ok(0.5 * ((x[0] - 2. * x[1]).powi(2) + x[1] * x[1]) - 0.1 * x[0] + 0.3 * x[1])
        },
        array![0., 0.].view(),
        &PointBounds::new(array![0., 0.], array![f64::INFINITY, f64::INFINITY])?,
        &mut constraints,
        &CobyqaOptions {
            n_interpolation_points: Some(6),
            final_radius: 1.,
            ..Default::default()
        },
        None,
    )?;
    assert!(result.success);
    assert!((result.point[0] - 0.1).abs() < 1e-12 && result.point[1].abs() < 1e-12);
    Ok(())
}

/// Clipping the dogleg to the corner would erase the available feasibility improvement.
#[test]
fn normal_step_preserves_projected_descent() -> Result<()> {
    let mut rows = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![], array![x[0] - 2. * x[1] - 1., x[1] + 1.])
    };
    let mut constraints = NonlinearConstraints::with_optional_tolerances(&mut rows, None, None)?;
    let result = cobyqa(
        &mut |_: ArrayView1<'_, f64>| Ok(0.),
        array![0., 0.].view(),
        &PointBounds::new(array![0., 0.], array![f64::INFINITY, f64::INFINITY])?,
        &mut constraints,
        &CobyqaOptions {
            initial_radius: 10.,
            final_radius: 10.,
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::Infeasible);
    assert!((result.point[0] - 1.).abs() < 1e-12 && result.point[1].abs() < 1e-12);
    Ok(())
}

/// Callbacks can stop the run before convergence even with history disabled.
#[test]
fn stop_precedes_resolution_and_respects_the_box() -> Result<()> {
    let mut rows = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![], array![]);
    let mut constraints = NonlinearConstraints::bound_only(&mut rows);
    let mut seen = 0;
    let result = cobyqa(
        &mut |x: ArrayView1<'_, f64>| {
            assert!((0.0..=0.5).contains(&x[0]));
            assert_eq!(x[1], 3.);
            Ok(x[0].powi(2))
        },
        array![0., 3.].view(),
        &PointBounds::new(array![0., 3.], array![0.5, 3.])?,
        &mut constraints,
        &CobyqaOptions {
            retain_history: false,
            ..Default::default()
        },
        Some(&mut |record| {
            seen += 1;
            diagnostics(record).step_kind == "converged"
        }),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(!result.success && result.history.is_empty());
    assert_eq!(result.n_iterations, seen);
    Ok(())
}
