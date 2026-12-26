//! Evidence and stopping rules for the alternating direction method of multipliers (ADMM).

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::OptimizationStatus;
use designopt_point::benchmarks::maros_meszaros;
use designopt_point::programming::{
    AdmmOptions, ProgramBounds, QuadraticProgram, solve_quadratic_program,
    solve_quadratic_program_with_progress,
};
use ndarray::{Array1, Array2, array};
use serde_json::Value;

fn close(actual: f64, expected: &Value) {
    assert!(
        (actual - expected.as_f64().unwrap()).abs() < 1e-10,
        "{actual} differs from {expected}"
    );
}

/// The last step passes both residual tests outside the bound. Polishing certifies the endpoint.
#[test]
fn splitting_and_polishing_match_designoptpy() -> Result<()> {
    let data: Value =
        serde_json::from_str(include_str!("data/reference-vectors/G127-admm.json")).unwrap();
    let mut program = QuadraticProgram::new(
        array![[1.]],
        array![-4.],
        ProgramBounds::new(array![f64::NEG_INFINITY], array![1.])?,
    )?;
    program.constant = 4.;
    let controls = &data["options"];
    let options = AdmmOptions {
        rho: controls["rho"].as_f64().unwrap(),
        sigma: controls["sigma"].as_f64().unwrap(),
        relaxation: controls["relaxation"].as_f64().unwrap(),
        absolute_tolerance: controls["absolute_tolerance"].as_f64().unwrap(),
        relative_tolerance: controls["relative_tolerance"].as_f64().unwrap(),
        ..Default::default()
    };
    let result = solve_quadratic_program(&program, array![0.].view(), &options)?;
    assert_eq!(data["status"], result.status.as_str());
    assert_eq!(data["success"], result.success);
    assert_eq!(data["feasible"].as_bool(), result.feasible);
    assert_eq!(data["subproblems"], result.subproblems);
    close(result.point[0], &data["point"][0]);
    close(result.objective_value.unwrap(), &data["objective_value"]);
    close(
        result.upper_bound_multipliers[0],
        &data["upper_bound_multipliers"][0],
    );
    let proof = result.optimality_certificate.as_ref().unwrap();
    assert!(proof.certified);
    close(proof.dual_lower_bound.unwrap(), &data["dual_lower_bound"]);
    close(proof.duality_gap.unwrap(), &data["duality_gap"]);
    let expected = data["history"].as_array().unwrap();
    assert_eq!(result.history.len(), expected.len());
    for (record, step) in result.history.iter().zip(expected) {
        assert_eq!(step["iteration"], record.iteration);
        close(record.point[0], &step["point"][0]);
        close(record.objective_value.unwrap(), &step["objective_value"]);
        let details = record.admm.as_ref().unwrap();
        assert_eq!(details.subproblems, record.iteration);
        assert!(details.elapsed_seconds >= 0.);
        close(details.rho, &step["rho"]);
        close(details.primal_residual, &step["primal_residual"]);
        close(details.dual_residual, &step["dual_residual"]);
        close(details.primal_limit, &step["primal_limit"]);
        close(details.dual_limit, &step["dual_limit"]);
    }
    let unpolished = solve_quadratic_program(
        &program,
        array![0.].view(),
        &AdmmOptions {
            polish: false,
            ..options
        },
    )?;
    assert_eq!(unpolished.status, OptimizationStatus::Converged);
    assert!(unpolished.success && unpolished.feasible == Some(false));
    assert!(unpolished.optimality_certificate.is_none());
    assert_eq!(unpolished.point, result.history.last().unwrap().point);
    let last = expected.last().unwrap();
    close(
        unpolished.primal_residual.unwrap(),
        &last["primal_residual"],
    );
    close(unpolished.dual_residual.unwrap(), &last["dual_residual"]);
    Ok(())
}

/// The Maros-Meszaros optima exercise lower bounds, inequalities and equalities.
#[test]
fn polishing_certifies_reference_minima() -> Result<()> {
    for name in ["HS21", "HS35", "HS51"] {
        let case = maros_meszaros(name)?;
        let result = solve_quadratic_program(
            &case.problem,
            Array1::zeros(case.design.len()).view(),
            &AdmmOptions::default(),
        )?;
        assert_eq!(
            result.status,
            OptimizationStatus::Optimal,
            "{name}: {}",
            result.message
        );
        assert!(
            (&result.point - &case.design)
                .iter()
                .all(|v| v.abs() < 1e-10)
        );
        assert!((result.objective_value.unwrap() - case.value).abs() < 1e-10);
        assert!((result.evidence.dual_lower_bound.unwrap() - case.value).abs() < 1e-10);
    }
    Ok(())
}

/// A wrong active set must preserve the residual-qualified point when polishing misses the bound.
#[test]
fn failed_polish_keeps_the_qualified_candidate() -> Result<()> {
    let problem = QuadraticProgram::new(
        array![[1.]],
        array![-4.],
        ProgramBounds::new(array![-1.], array![1.])?,
    )?;
    let options = AdmmOptions {
        absolute_tolerance: 4.,
        relaxation: 0.1,
        ..Default::default()
    };
    let result = solve_quadratic_program(&problem, array![0.].view(), &options)?;
    assert_eq!(result.status, OptimizationStatus::Converged);
    assert!(result.point[0] < 1. && result.feasible == Some(true));
    assert!(result.optimality_certificate.is_none());
    assert_eq!(result.point, result.history.last().unwrap().point);
    assert!((result.dual_residual.unwrap() - (2. * result.point[0] - 4.).abs()).abs() < 1e-10);
    Ok(())
}

/// A verified contradiction overrides point feasibility even within the feasibility tolerance.
#[test]
fn separating_differences_prove_infeasibility() -> Result<()> {
    for (linear, gap, tolerance) in [(-1., 1., 1e-6), (0., 1e-12, 1e-16)] {
        let mut problem =
            QuadraticProgram::new(array![[1.]], array![linear], ProgramBounds::unbounded(1)?)?;
        problem.constraints.inequality_matrix = array![[1.], [-1.]];
        problem.constraints.inequality_rhs = array![0., -gap];
        let options = AdmmOptions {
            absolute_tolerance: tolerance,
            relative_tolerance: 0.,
            ..Default::default()
        };
        let result = solve_quadratic_program(&problem, array![0.].view(), &options)?;
        assert_eq!(result.status, OptimizationStatus::Infeasible);
        assert!(!result.success && result.feasible == Some(false));
        let proof = result.infeasibility_certificate.unwrap();
        assert!(proof.contradiction > 0.);
        assert_eq!(
            proof.inequality_multipliers[0],
            proof.inequality_multipliers[1]
        );
    }
    Ok(())
}

/// A descent direction proves unboundedness only with a verified origin.
#[test]
fn descent_requires_a_feasible_origin() -> Result<()> {
    let mut problem = QuadraticProgram::new(
        Array2::zeros((2, 2)),
        array![-1., 0.],
        ProgramBounds::unbounded(2)?,
    )?;
    problem.constraints.equality_matrix = array![[0., 1.]];
    problem.constraints.equality_rhs = array![1.];
    for start in [0., 1.] {
        let result =
            solve_quadratic_program(&problem, array![0., start].view(), &AdmmOptions::default())?;
        assert!(!result.success && result.optimality_certificate.is_none());
        let ray = if start == 1. {
            assert_eq!(result.status, OptimizationStatus::Unbounded);
            assert_eq!(result.feasible, Some(true));
            assert!(result.dual_infeasibility_ray.is_none());
            result.unbounded_ray.unwrap()
        } else {
            assert_eq!(result.status, OptimizationStatus::DualInfeasible);
            assert!(result.unbounded_ray.is_none());
            result.dual_infeasibility_ray.unwrap()
        };
        assert!(ray[0] > 0. && ray[1] == 0.);
    }
    Ok(())
}

/// Positive curvature blocks a ray. Overflow prevents even the first qualified step.
#[test]
fn unavailable_evidence_preserves_the_stop() -> Result<()> {
    let options = AdmmOptions {
        max_iterations: 1,
        retain_history: false,
        ..Default::default()
    };
    for (q, status, count) in [
        (1e-20, OptimizationStatus::MaxIterations, 1),
        (1e308, OptimizationStatus::NumericalError, 0),
    ] {
        let problem =
            QuadraticProgram::new(array![[q]], array![-1.], ProgramBounds::unbounded(1)?)?;
        let result = solve_quadratic_program(&problem, array![0.].view(), &options)?;
        assert_eq!(result.status, status);
        assert_eq!(result.n_iterations, count);
        assert!(!result.success && result.history.is_empty());
        assert!(result.unbounded_ray.is_none() && result.dual_infeasibility_ray.is_none());
        assert!(result.optimality_certificate.is_none());
    }
    Ok(())
}

/// A progress stop takes priority over convergence, even when history is thinned.
#[test]
fn callback_sees_each_step_before_convergence() -> Result<()> {
    let problem = maros_meszaros("HS35")?.problem;
    let mut seen = 0;
    let options = AdmmOptions {
        history_stride: 2,
        history_limit: Some(1),
        ..Default::default()
    };
    let result = solve_quadratic_program_with_progress(
        &problem,
        array![0., 0., 0.].view(),
        &options,
        &mut |record| {
            seen += 1;
            assert_eq!(record.iteration, seen);
            let step = record.admm.as_ref().unwrap();
            step.primal_residual <= step.primal_limit && step.dual_residual <= step.dual_limit
        },
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(!result.success && result.optimality_certificate.is_none());
    assert_eq!(seen, result.n_iterations);
    assert_eq!(result.history.len(), 1);
    assert_eq!(result.history[0].iteration, seen);
    Ok(())
}

/// A weak fixed penalty misses the budget. Adaptive updates reach the same certified endpoint.
#[test]
fn adaptation_can_be_disabled() -> Result<()> {
    let problem = QuadraticProgram::new(
        array![[1.]],
        array![-4.],
        ProgramBounds::new(array![-1.], array![1.])?,
    )?;
    let mut options = AdmmOptions {
        rho: 1e-6,
        max_iterations: 150,
        ..Default::default()
    };
    let adaptive = solve_quadratic_program(&problem, array![0.].view(), &options)?;
    assert_eq!(adaptive.status, OptimizationStatus::Optimal);
    options.adaptive_rho = false;
    let fixed = solve_quadratic_program(&problem, array![0.].view(), &options)?;
    assert_eq!(fixed.status, OptimizationStatus::MaxIterations);
    assert!(
        fixed
            .history
            .iter()
            .all(|step| step.admm.as_ref().unwrap().rho == options.rho)
    );
    Ok(())
}

/// Invalid controls identify the field before the first factorization.
#[test]
fn invalid_options_name_the_field() {
    for (field, options) in [
        (
            "rho",
            AdmmOptions {
                rho: 0.,
                ..Default::default()
            },
        ),
        (
            "relaxation",
            AdmmOptions {
                relaxation: 2.,
                ..Default::default()
            },
        ),
        (
            "relative_tolerance",
            AdmmOptions {
                relative_tolerance: f64::INFINITY,
                ..Default::default()
            },
        ),
    ] {
        assert!(options.validate().unwrap_err().to_string().contains(field));
    }
}
