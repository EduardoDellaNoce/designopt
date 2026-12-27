//! Check bounded Newton steps, matrix-free work and line-search evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_point::benchmarks::more_garbow_hillstrom;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, PenaltyFunction,
};
use designopt_point::line_search::{LineSearchOptions, LineTrials, WolfeAcceptance};
use designopt_point::merit::logarithmic_barrier;
use designopt_point::truncated_newton::{
    TruncatedNewtonForcing, TruncatedNewtonOptions, TruncatedNewtonPreconditioner,
    truncated_newton, truncated_newton_with_constraints,
};
use designopt_point::{
    EvaluationOptions, HessianVectorDifference, LineSearchResult, Objective, ObjectiveGradient,
    OptimizationStatus, PointBounds,
};
use ndarray::{Array1, ArrayView1, array};
use serde_json::Value;

/// Match both curvature exits, the forcing rules, stationarity, budget and invalid inner limit.
#[test]
fn newton_steps_match_designoptpy() -> Result<()> {
    let vectors: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G079-truncated-newton.json"
    ))
    .unwrap();
    let bounds = PointBounds::new(array![-100., -100.], array![100., 100.])?;
    let pair = |values: &Value| array![values[0].as_f64().unwrap(), values[1].as_f64().unwrap()];
    let close = |actual: f64, expected: &Value| {
        assert!(
            (actual - expected.as_f64().unwrap()).abs() <= 2e-15,
            "{actual} vs {expected}"
        )
    };
    for case in vectors["cases"].as_array().unwrap() {
        let options = TruncatedNewtonOptions {
            forcing: TruncatedNewtonForcing::from_name(case["forcing"].as_str().unwrap()).unwrap(),
            max_iterations: case["max_iterations"].as_u64().unwrap() as usize,
            max_inner_iterations: Some(case["max_inner_iterations"].as_u64().unwrap() as usize),
            max_evaluations: Some(case["max_evaluations"].as_u64().unwrap() as usize),
            ..Default::default()
        };
        if case["error"] == "ValueError" {
            assert!(
                matches!(options.validate(), Err(DesignOptError::InvalidInput(message)) if message.contains("max_inner_iterations"))
            );
            continue;
        }
        let d = pair(&case["diagonal"]);
        let result = truncated_newton(
            &mut |x: ArrayView1<'_, f64>| Ok(x.dot(&(&x * &d)) / 2.),
            pair(&case["initial_design"]).view(),
            &bounds,
            &options,
            Some(&mut |x: ArrayView1<'_, f64>| Ok(&x * &d)),
            Some(&mut |_, v| Ok(&v * &d)),
            None,
            None,
        )?;
        let expected = &case["expected"];
        assert_eq!(expected["status"], result.status.as_str());
        assert_eq!(expected["success"], result.success);
        assert_eq!(expected["n_iterations"], result.n_iterations);
        close(
            result.objective_value.unwrap(),
            &expected["objective_value"],
        );
        close(
            result.projected_gradient_norm.unwrap(),
            &expected["projected_gradient_norm"],
        );
        for i in 0..2 {
            close(result.point[i], &expected["point"][i]);
        }
        let counts = &expected["counts"];
        assert_eq!(counts["objective"], result.counts.objective);
        assert_eq!(counts["gradient"], result.counts.gradient);
        assert_eq!(counts["subproblems"], result.counts.subproblems);
        assert_eq!(
            counts["hessian_vector_products"],
            result.counts.hessian_vector_products
        );
        let history = expected["history"].as_array().unwrap();
        assert_eq!(history.len(), result.history.len());
        for (step, row) in result.history.iter().zip(history) {
            assert_eq!(row["inner_iterations"], step.inner_iterations);
            assert_eq!(row["inner_exit"], step.inner_exit.as_str());
            assert_eq!(row["descent_fallback"], step.descent_fallback);
            assert_eq!(row["hessian_vector_products"], step.hessian_vector_products);
            close(step.step_size, &row["step_size"]);
            for i in 0..2 {
                close(
                    step.search_direction.as_ref().unwrap()[i],
                    &row["search_direction"][i],
                );
            }
        }
    }
    Ok(())
}

/// Numerical gradients and products reach the extended Rosenbrock minimum in twenty variables.
#[test]
fn extended_rosenbrock_minimum() -> Result<()> {
    let pair = more_garbow_hillstrom(1)?;
    let start = Array1::from_shape_fn(20, |i| pair.problem.initial_design[i % 2]);
    let result = truncated_newton(
        &mut |x: ArrayView1<'_, f64>| {
            // Equal pairs have equal derivatives. Sum in magnitude order so moving
            // the perturbed pair does not change rounding in the nested differences.
            let mut costs = x
                .exact_chunks(2)
                .into_iter()
                .map(|p| pair.problem.objective(p))
                .collect::<Result<Vec<_>>>()?;
            costs.sort_unstable_by(f64::total_cmp);
            Ok(costs.iter().sum())
        },
        start.view(),
        &PointBounds::unbounded(20)?,
        &TruncatedNewtonOptions {
            gradient_tolerance: 1e-9,
            evaluation_batch_size: None,
            ..Default::default()
        },
        None,
        None,
        None,
        None,
    )?;
    assert!(result.success, "{} {:?}", result.message, result.point);
    for (i, &x) in result.point.iter().enumerate() {
        assert!((x - pair.design[i % 2]).abs() < 1e-6);
    }
    assert!((result.objective_value.unwrap() - 10. * pair.value).abs() < 1e-12);
    Ok(())
}

/// Only free coordinates enter the diagonal and the accepted Wolfe gradient is reused.
#[test]
fn free_diagonal_and_wolfe_reuse() -> Result<()> {
    let matrix = array![
        [2., 0., 1., -1.],
        [0., 1., 3., 1.],
        [1., 3., 1., 0.],
        [-1., 1., 0., 8.]
    ];
    let linear = array![0., 1., -1., -1.];
    let mut products = 0;
    let result = truncated_newton(
        &mut |x: ArrayView1<'_, f64>| Ok(x.dot(&matrix.dot(&x)) / 2. + x.dot(&linear)),
        Array1::zeros(4).view(),
        &PointBounds::new(array![0., 0., -2., -2.], array![0., 2., 2., 2.])?,
        &TruncatedNewtonOptions {
            max_iterations: 1,
            preconditioner: TruncatedNewtonPreconditioner::Diagonal,
            line_search: LineSearchOptions::StrongWolfe(Default::default()),
            ..Default::default()
        },
        Some(&mut |x: ArrayView1<'_, f64>| Ok(matrix.dot(&x) + &linear)),
        Some(&mut |_, v| {
            assert_eq!((v[0], v[1]), (0., 0.));
            products += 1;
            Ok(matrix.dot(&v))
        }),
        None,
        None,
    )?;
    assert!(result.success);
    assert_eq!(result.point, array![0., 0., 1., 0.125]);
    let step = &result.history[0];
    assert_eq!(step.inner_iterations, 1);
    assert_eq!(
        step.line_search.as_ref().unwrap().acceptance_condition,
        Some(WolfeAcceptance::StrongWolfe)
    );
    assert_eq!(products, 3);
    assert_eq!(step.hessian_vector_products, products);
    assert_eq!(result.counts.hessian_vector_products, products);
    assert_eq!((result.counts.gradient, result.counts.objective), (2, 2));
    Ok(())
}

/// First-pass negative curvature falls back to the projected gradient until the bound is active.
#[test]
fn concave_ray_reaches_bound() -> Result<()> {
    let result = truncated_newton(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2) - x[1].powi(2)),
        array![0., 1.].view(),
        &PointBounds::new(array![-100., -100.], array![100., 100.])?,
        &TruncatedNewtonOptions {
            history_stride: 3,
            ..Default::default()
        },
        Some(&mut |x: ArrayView1<'_, f64>| Ok(array![2. * x[0], -2. * x[1]])),
        None,
        None,
        None,
    )?;
    assert!(result.success);
    assert_eq!(result.point, array![0., 100.]);
    assert_eq!(result.projected_gradient_norm, Some(0.));
    assert_eq!(result.counts.hessian_vector_products, result.n_iterations);
    assert_eq!(result.counts.gradient, 2 * result.n_iterations + 1);
    assert_eq!(
        result
            .history
            .iter()
            .map(|row| row.iteration)
            .collect::<Vec<_>>(),
        [1, 3, 5]
    );
    assert!(result.history.iter().all(|row| row.descent_fallback));
    Ok(())
}

/// A denied second gradient probe counts the callback but leaves the product incomplete.
#[test]
fn interrupted_central_product() -> Result<()> {
    let mut gradient =
        ObjectiveGradient::new(|scalar: &mut dyn Objective, x: ArrayView1<'_, f64>| {
            scalar.evaluate(x)?;
            Ok(array![-2. * x[0]])
        });
    let result = truncated_newton(
        &mut |x: ArrayView1<'_, f64>| Ok(-x[0].powi(2)),
        array![1.].view(),
        &PointBounds::unbounded(1)?,
        &TruncatedNewtonOptions {
            max_evaluations: Some(3),
            hessian_vector_difference: Some(HessianVectorDifference::Central),
            ..Default::default()
        },
        Some(&mut gradient),
        None,
        None,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert!(!result.success);
    assert_eq!(
        (
            result.counts.objective,
            result.counts.gradient,
            result.counts.analytic_gradient
        ),
        (3, 3, Some(3))
    );
    assert_eq!(result.counts.subproblems, 1);
    assert_eq!(
        (result.n_iterations, result.counts.hessian_vector_products),
        (0, 0)
    );
    assert_eq!(result.point, array![1.]);
    Ok(())
}

/// A callback stop takes priority over search rejection even with diagnostics disabled.
#[test]
fn stop_on_rejected_search() -> Result<()> {
    let result = truncated_newton(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0].powi(2)),
        array![1.].view(),
        &PointBounds::unbounded(1)?,
        &TruncatedNewtonOptions {
            retain_evaluations: false,
            retain_derivatives: false,
            retain_line_search: false,
            retain_derivative_records: true,
            ..Default::default()
        },
        None,
        Some(&mut |_, v| Ok(&v * 2.)),
        Some(&mut |_: &mut dyn LineTrials,
                   _: ArrayView1<'_, f64>,
                   _: ArrayView1<'_, f64>,
                   _: f64| Ok(LineSearchResult::default())),
        Some(&mut |step| {
            assert_eq!(step.step_size, 0.);
            assert!(step.gradient_record.is_some());
            assert!(step.gradient.is_none() && step.search_direction.is_none());
            assert!(step.evaluation.is_none() && step.line_search.is_none());
            true
        }),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.point, array![1.]);
    assert_eq!(result.n_iterations, 1);
    Ok(())
}

/// Finite-difference Wolfe probes cannot replace the accepted residual or hide infeasibility.
#[test]
fn constrained_wolfe_witness() -> Result<()> {
    let mut residual =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let result = truncated_newton_with_constraints(
        &mut |x: ArrayView1<'_, f64>| Ok((x[0] - 2.).powi(2)),
        array![0.].view(),
        &PointBounds::unbounded(1)?,
        &mut constraints,
        &TruncatedNewtonOptions {
            max_evaluations: Some(12),
            line_search: LineSearchOptions::StrongWolfe(Default::default()),
            ..Default::default()
        },
        &Default::default(),
        None,
        Some(&mut |_, v| Ok(&v * 2.)),
        None,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::Infeasible);
    assert!(!result.success);
    assert_eq!(result.feasible, Some(false));
    assert_eq!((result.counts.objective, result.counts.constraints), (6, 6));
    let observation = result.history[0].evaluation.as_ref().unwrap();
    assert_eq!(observation.point, result.point);
    assert_eq!(
        observation.constraints.as_ref().unwrap().inequality[0],
        result.point[0] - 1.
    );
    Ok(())
}

/// A sampled golden-section endpoint keeps its own residual even after interior probes.
#[test]
fn golden_section_record_at_a_bound() -> Result<()> {
    let mut residual =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 1.], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let result = truncated_newton_with_constraints(
        &mut |x: ArrayView1<'_, f64>| Ok(-x[0]),
        array![0.].view(),
        &PointBounds::new(array![0.], array![1.])?,
        &mut constraints,
        &TruncatedNewtonOptions {
            line_search: LineSearchOptions::GoldenSection(Default::default()),
            ..Default::default()
        },
        &Default::default(),
        Some(&mut |_: ArrayView1<'_, f64>| Ok(array![-1.])),
        Some(&mut |_, _| Ok(array![0.])),
        None,
        None,
    )?;
    assert!(result.success);
    assert_eq!(result.point, array![1.]);
    let observation = result.history[0].evaluation.as_ref().unwrap();
    assert_eq!(observation.point, result.point);
    assert_eq!(observation.constraints.as_ref().unwrap().inequality[0], 0.);
    Ok(())
}

/// An infinite barrier stops before a zero gradient can claim stationarity.
#[test]
fn infinite_merit_has_no_stationarity_evidence() -> Result<()> {
    let mut residual = |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0]], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let result = truncated_newton_with_constraints(
        &mut |_: ArrayView1<'_, f64>| Ok(0.),
        array![0.].view(),
        &PointBounds::unbounded(1)?,
        &mut constraints,
        &Default::default(),
        &EvaluationOptions {
            penalty_constant: 0.5,
            inequality_barrier: Some(PenaltyFunction::new(logarithmic_barrier)),
            ..Default::default()
        },
        Some(&mut |_: ArrayView1<'_, f64>| Ok(array![0.])),
        None,
        None,
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NoFiniteCandidate);
    assert!(!result.success);
    assert!(result.projected_gradient_norm.is_none());
    assert_eq!(result.counts.gradient, 0);
    Ok(())
}
