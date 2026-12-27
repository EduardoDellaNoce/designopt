//! Check the homogeneous predictor-corrector steps and independent program certificates.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::OptimizationStatus;
use designopt_point::benchmarks::maros_meszaros;
use designopt_point::programming::{
    ActiveSetOptions, AdmmOptions, LinearConstraints, LinearProgram, ProgramBounds,
    QuadraticInteriorPointOptions, QuadraticProgram, solve_linear_interior_point,
    solve_quadratic_program, solve_quadratic_program_with_progress,
};
use ndarray::{Array1, Array2, array};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

fn close(actual: f64, expected: &Value) {
    assert!(
        (actual - expected.as_f64().unwrap()).abs() < 1e-8,
        "{actual} differs from {expected}"
    );
}

/// The recorded centering and limited step match the DesignOptPy teaching example.
#[test]
fn predictor_corrector_matches_designoptpy() -> Result<()> {
    let data: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G126-quadratic-interior-point.json"
    ))
    .unwrap();
    let mut model = QuadraticProgram::new(
        array![[1.]],
        array![-4.],
        ProgramBounds::new(array![f64::NEG_INFINITY], array![1.])?,
    )?;
    model.constant = 4.;
    let result = solve_quadratic_program(
        &model,
        array![0.].view(),
        &QuadraticInteriorPointOptions::default(),
    )?;
    assert_eq!(data["status"], result.status.as_str());
    assert_eq!(data["success"], result.success);
    assert_eq!(data["feasible"].as_bool(), result.feasible);
    assert_eq!(data["subproblems"], result.subproblems);
    close(result.point[0], &data["point"][0]);
    close(result.objective_value.unwrap(), &data["objective_value"]);
    close(result.upper_bound_multipliers[0], &data["upper_multiplier"]);
    let proof = result.optimality_certificate.unwrap();
    assert!(proof.certified && proof.primal_feasible);
    close(proof.duality_gap.unwrap(), &data["duality_gap"]);
    close(proof.dual_lower_bound.unwrap(), &data["dual_lower_bound"]);
    let expected = data["history"].as_array().unwrap();
    assert_eq!(result.history.len(), expected.len());
    for (record, step) in result.history.iter().zip(expected) {
        let details = record.interior_point.as_ref().unwrap();
        assert_eq!(record.iteration, details.subproblems);
        assert!(details.elapsed_seconds >= 0.);
        close(record.point[0], &step["point"][0]);
        close(record.objective_value.unwrap(), &step["objective_value"]);
        close(details.tau, &step["tau"]);
        close(details.kappa, &step["kappa"]);
        close(details.centering, &step["centering"]);
        close(details.step_length, &step["step_length"]);
        close(details.complementarity, &step["complementarity"]);
        close(details.primal_residual, &step["primal_residual"]);
        close(details.dual_residual, &step["dual_residual"]);
    }
    Ok(())
}

/// The published minima include an objective offset and a singular quadratic with equalities.
#[test]
fn maros_meszaros_minima() -> Result<()> {
    for name in ["HS21", "HS35", "HS51"] {
        let case = maros_meszaros(name)?;
        let result = solve_quadratic_program(
            &case.problem,
            Array1::zeros(case.design.len()).view(),
            &QuadraticInteriorPointOptions::default(),
        )?;
        assert_eq!(
            result.status,
            OptimizationStatus::Optimal,
            "{name}: {}",
            result.message
        );
        assert!(result.success && result.feasible == Some(true));
        assert!(
            (&result.point - &case.design)
                .iter()
                .all(|d| d.abs() < 1e-7)
        );
        assert!((result.objective_value.unwrap() - case.value).abs() < 1e-8);
        assert!(result.primal_residual.unwrap() < 1e-8 && result.dual_residual.unwrap() < 1e-8);
        assert!(result.optimality_certificate.unwrap().certified);
    }
    Ok(())
}

/// Both methods reach the unique solution of seeded positive-definite problems.
#[test]
fn strictly_convex_agrees_with_active_set() -> Result<()> {
    let mut rng = ChaCha8Rng::seed_from_u64(1168);
    for _ in 0..5 {
        let factor = Array2::from_shape_fn((4, 4), |_| rng.random_range(-1.0..1.0));
        let mut model = QuadraticProgram::new(
            factor.t().dot(&factor) + Array2::<f64>::eye(4),
            Array1::from_shape_fn(4, |_| rng.random_range(-5.0..5.0)),
            ProgramBounds::new(Array1::from_elem(4, -1.), Array1::ones(4))?,
        )?;
        model.constraints = LinearConstraints::new(
            Array2::from_shape_fn((4, 4), |_| rng.random_range(-1.0..1.0)),
            Array1::ones(4),
            Array2::from_shape_fn((1, 4), |_| rng.random_range(-1.0..1.0)),
            Array1::zeros(1),
        )?;
        let initial = Array1::zeros(4);
        let reference =
            solve_quadratic_program(&model, initial.view(), &ActiveSetOptions::default())?;
        let result = solve_quadratic_program(
            &model,
            initial.view(),
            &QuadraticInteriorPointOptions::default(),
        )?;
        assert!(reference.success && result.success);
        assert!(
            (&result.point - &reference.point)
                .iter()
                .all(|d| d.abs() < 1e-6)
        );
    }
    Ok(())
}

/// A small equality still fixes the design when the objective is constant.
#[test]
fn linear_program_uses_normalized_rows() -> Result<()> {
    let mut program = LinearProgram::new(array![0.], ProgramBounds::unbounded(1)?)?;
    program.constraints.equality_matrix = array![[1e-14]];
    program.constraints.equality_rhs = array![1e-14];
    let result = solve_linear_interior_point(&program, &QuadraticInteriorPointOptions::default())?;
    assert!(result.success && (result.point[0] - 1.).abs() < 1e-8);
    Ok(())
}

/// Small caller-unit residuals can be tight even when the normalized row has ample slack.
#[test]
fn tight_rows_use_caller_units() -> Result<()> {
    let mut model = QuadraticProgram::new(
        Array2::eye(3),
        Array1::zeros(3),
        ProgramBounds::unbounded(3)?,
    )?;
    model.constraints.inequality_matrix = array![[1e-14, 1e-14, 1e-14]];
    model.constraints.inequality_rhs = array![1e-14];
    let start = Array1::zeros(3);
    for result in [
        solve_quadratic_program(&model, start.view(), &AdmmOptions::default())?,
        solve_quadratic_program(
            &model,
            start.view(),
            &QuadraticInteriorPointOptions::default(),
        )?,
    ] {
        assert_eq!(result.status, OptimizationStatus::Optimal);
        assert_eq!(
            result.active_inequalities,
            array![true, false, false, false, false, false, false]
        );
    }
    Ok(())
}

/// A verified contradiction takes priority even within the primal tolerance.
#[test]
fn contradiction_precedes_apparent_optimum() -> Result<()> {
    let controls = QuadraticInteriorPointOptions::default();
    let mut program = LinearProgram::new(array![0.], ProgramBounds::unbounded(1)?)?;
    program.constraints.inequality_matrix = array![[1.], [-1.]];
    program.constraints.inequality_rhs = array![0., -1e-10];
    let linear = solve_linear_interior_point(&program, &controls)?;
    let mut model = QuadraticProgram::new(array![[0.]], program.linear, program.bounds)?;
    model.constraints = program.constraints;
    let quadratic = solve_quadratic_program(&model, array![0.].view(), &controls)?;
    for result in [linear, quadratic] {
        assert_eq!(result.status, OptimizationStatus::Infeasible);
        assert!(!result.success && result.feasible == Some(false));
        assert!(result.optimality_certificate.is_none());
        let proof = result.infeasibility_certificate.unwrap();
        assert!(proof.contradiction > 0.);
        assert_eq!(
            proof.inequality_multipliers[0],
            proof.inequality_multipliers[1]
        );
    }
    Ok(())
}

/// The same zero-curvature ray needs a verified feasible origin for unboundedness.
#[test]
fn ray_alone_only_certifies_dual_infeasibility() -> Result<()> {
    let controls = QuadraticInteriorPointOptions::default();
    let mut model = QuadraticProgram::new(
        array![[1., 0.], [0., 0.]],
        array![0., -1.],
        ProgramBounds::unbounded(2)?,
    )?;
    model.constraints.equality_matrix = array![[1., 0.]];
    model.constraints.equality_rhs = array![1.];
    let missing = solve_quadratic_program(&model, array![0., 0.].view(), &controls)?;
    assert_eq!(missing.status, OptimizationStatus::DualInfeasible);
    assert!(!missing.success && missing.unbounded_ray.is_none());
    let direction = missing.dual_infeasibility_ray.unwrap();
    assert!(direction[0] == 0. && direction[1] > 0.);
    let verified = solve_quadratic_program(&model, array![1., 0.].view(), &controls)?;
    assert_eq!(verified.status, OptimizationStatus::Unbounded);
    assert!(verified.feasible == Some(true) && verified.point[0] == 1.);
    let ray = verified.unbounded_ray.unwrap();
    assert!(ray[0] == 0. && ray[1] > 0.);
    Ok(())
}

/// The callback sees steps omitted from history and precedes any success decision.
#[test]
fn early_stops_have_no_certificate() -> Result<()> {
    let case = maros_meszaros("HS35")?;
    let initial = Array1::zeros(3);
    let controls = QuadraticInteriorPointOptions {
        history_limit: Some(0),
        max_iterations: 1,
        ..Default::default()
    };
    let budget = solve_quadratic_program(&case.problem, initial.view(), &controls)?;
    let stopped = solve_quadratic_program_with_progress(
        &case.problem,
        initial.view(),
        &controls,
        &mut |record| record.iteration == 1,
    )?;
    assert_eq!(budget.status, OptimizationStatus::MaxIterations);
    assert_eq!(stopped.status, OptimizationStatus::Stopped);
    for run in [budget, stopped] {
        assert!(run.history.is_empty() && run.n_iterations == 1);
        assert!(!run.success && run.optimality_certificate.is_none());
    }
    assert!(
        QuadraticInteriorPointOptions {
            step_fraction: 1.0,
            ..controls
        }
        .validate()
        .is_err()
    );
    Ok(())
}
