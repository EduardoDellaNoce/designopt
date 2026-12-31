//! Check scaled local drivers through independent subspace optimization.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_mdo::{
    CoordinationOptions, CoordinationResult, Decomposition, Design, Discipline, Distributed, Mdois,
    Output, Problem, Subproblem, SubproblemOutcome, SubproblemSolver, Term, coordinate,
};
use ndarray::{Axis, array};

fn local(solver: SubproblemSolver) -> Result<CoordinationResult> {
    let x = Design::new("x", array![2., 4.])
        .bounds(array![0., 4.], array![8., 4.])
        .scale(array![2., 3.]);
    let response = Discipline::new(
        "component",
        vec!["x".into()],
        vec![Output::new("y", 1)],
        |rows| Ok(rows.map_axis(Axis(1), |r| r[0] - r[1]).insert_axis(Axis(1))),
    );
    let cost = Term::new(vec!["y".into()], 1, |y| Ok(y.mapv(|v| v * v)));
    let limit = Term::new(vec!["y".into()], 1, |y| Ok(y.mapv(|v| v - 1.)));
    let model = Problem::new(vec![x], vec![response], vec![cost], vec![limit], vec![])?;
    let owners = Decomposition {
        designs: vec![Some(0), Some(0)],
        objectives: vec![Some(0)],
        inequalities: vec![Some(0)],
        equalities: vec![],
    };
    let options = CoordinationOptions {
        discipline_solvers: [("component".into(), solver)].into(),
        ..Default::default()
    };
    coordinate(
        &model,
        Distributed::Mdois(Mdois::default()),
        &owners,
        array![0.].view(),
        &options,
    )
}

/// Both native drivers must restore fixed coordinates and use the physical units.
#[test]
fn local_solver_restores_the_original_design() -> Result<()> {
    for driver in [
        SubproblemSolver::default(),
        SubproblemSolver::Cobyqa {
            max_iterations: 200,
            initial_radius: 1.,
            final_radius: 1e-8,
        },
    ] {
        let result = local(driver)?;
        assert!(result.success, "{}", result.status);
        let x = result.design().unwrap();
        assert_eq!(x[1], 4.);
        assert!((x[0] - 4.).abs() < 1e-5);
    }
    Ok(())
}

/// A driver cannot certify its own endpoint when it violates a requirement.
#[test]
fn custom_solver_requires_a_checked_endpoint() -> Result<()> {
    let solver = SubproblemSolver::custom("suggestion", |problem: Subproblem<'_>| {
        assert_eq!(problem.start, &array![1.]);
        assert_eq!((problem.evaluate)(problem.start)?.cost, 4.);
        Ok(SubproblemOutcome {
            point: array![3.],
            success: true,
            status: "proposed".into(),
            iterations: 1,
        })
    });
    let encoded = serde_json::to_string(&solver).unwrap();
    let saved: SubproblemSolver = serde_json::from_str(&encoded).unwrap();
    assert_eq!(saved.name(), "suggestion");
    assert!(saved.validate().is_err());
    let result = local(solver)?;
    assert!(!result.success);
    assert_eq!(result.status, "subproblem_failed");
    Ok(())
}

/// The fallback cannot reset an exhausted primary iteration budget.
#[test]
fn retry_respects_the_iteration_limit() -> Result<()> {
    let result = local(SubproblemSolver::SqpWithRetry {
        max_iterations: 0,
        objective_tolerance: 1e-14,
        initial_radius: 1.,
        final_radius: 1e-8,
    })?;
    assert!(!result.success);
    assert_eq!(result.status, "subproblem_failed");
    Ok(())
}

/// A custom driver cannot hide an out-of-bounds probe by returning a feasible point.
#[test]
fn custom_solver_cannot_swallow_callback_failure() {
    let solver = SubproblemSolver::custom("invalid probe", |problem: Subproblem<'_>| {
        assert!((problem.evaluate)(&array![-1.]).is_err());
        Ok(SubproblemOutcome {
            point: array![2.],
            success: true,
            status: "proposed".into(),
            iterations: 1,
        })
    });
    assert!(matches!(
        local(solver),
        Err(designopt_core::DesignOptError::InvalidInput(_))
    ));
}
