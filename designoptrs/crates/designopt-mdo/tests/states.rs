//! Verify a local state, its equivalent full equation and the evidence after a failed solve.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_mdo::{
    AnalysisOptions, Architecture, Design, Discipline, Formulation, HistoryOptions,
    LocalSolveOptions, Output, Problem, SolveOptions, State, Term, Work, analyze, derivatives,
    read_results, solve, write_results,
};
use ndarray::{Array2, array};

fn model(reduced: bool) -> Result<Problem> {
    // s = x, y = 2s, b = 3y. The second discipline reads y as an independent
    // target in two formulations. The first retains s in two formulations.
    let mut first = Discipline::implicit(
        "first",
        vec!["x".into()],
        vec![Output::new("y", 1).scale(array![2.])],
        vec![State::new("s", array![1.]).bounds(array![0.], array![5.])],
        |u| {
            Ok(Array2::from_shape_fn((u.nrows(), 2), |(i, j)| {
                if j == 0 {
                    u[[i, 1]] - u[[i, 0]]
                } else {
                    u[[i, 2]] - 2. * u[[i, 1]]
                }
            }))
        },
    )
    .residual_scale(array![1., 4.])
    .residual_jacobian(|_| Ok(array![[-1., 1., 0.], [0., -2., 1.]]))
    .jacobian(|_| Ok(array![[2.]]));
    if reduced {
        first = first.local_solve(LocalSolveOptions::new(array![2.]));
    }
    let second = Discipline::new("second", vec!["y".into()], vec![Output::new("b", 1)], |v| {
        Ok(&v * 3.)
    })
    .algebraic()
    .jacobian(|_| Ok(array![[3.]]));
    let cost = Term::new(vec!["b".into()], 1, |b| Ok(b.mapv(|v| (v - 12.).powi(2))))
        .jacobian(|b| Ok(array![[2. * (b[0] - 12.)]]));
    Problem::new(
        vec![Design::new("x", array![1.]).bounds(array![0.], array![5.])],
        vec![first, second],
        vec![cost],
        vec![],
        vec![],
    )
}

/// State columns precede independent targets. Governing rows keep discipline order.
#[test]
fn raw_equation_jacobians_use_the_correct_proposals() -> Result<()> {
    let p = model(false)?;
    let start = array![2., 6.];
    let mut f = Formulation::new(
        &p,
        Architecture::Aao,
        start.view(),
        &SolveOptions::default(),
    )?;
    let packed = array![2., 3., 5., 1., 4.];
    let trial = f.evaluate(packed.view())?;
    assert_eq!(trial.scaled_governing, array![-1., 0.25, -7.]);
    assert_eq!(trial.scaled_consistency, array![0.5]);
    let grad = derivatives(
        &p,
        Architecture::Aao,
        packed.view(),
        trial.values.view(),
        &mut Work::new(&p, None),
    )?;
    assert_eq!(
        grad.equalities,
        array![
            [-1., 0., 0., 1., 0.],
            [0., 0.25, 0., -0.5, 0.],
            [0., 0., 1., 0., -3.],
            [0., -0.5, 0., 0., 0.5]
        ]
    );
    assert!(
        Formulation::new(
            &p,
            Architecture::Idf,
            start.view(),
            &SolveOptions::default()
        )
        .is_err()
    );
    Ok(())
}

/// Reduced methods charge every equation probe. Full methods expose the internal unknown.
#[test]
fn reduced_and_full_state_solutions_agree() -> Result<()> {
    let p = model(true)?;
    let start = array![2., 6.];
    let analysis = analyze(
        &p,
        array![[1.], [2.]].view(),
        start.view(),
        &AnalysisOptions::default(),
        &HistoryOptions::default(),
    )?;
    assert!(analysis.rows[0] > 2);
    assert!((analysis.values[[1, 2]] - 12.).abs() < 1e-8);
    for architecture in Architecture::ALL {
        let run = solve(
            &p,
            architecture,
            start.view(),
            &SolveOptions {
                analytical: true,
                ..Default::default()
            },
        )?;
        assert!(run.success, "{architecture:?}: {}", run.status);
        assert!((run.design().unwrap()[0] - 2.).abs() < 1e-5);
        if matches!(architecture, Architecture::Aao | Architecture::Sand) {
            assert!((run.states().unwrap()[0] - 2.).abs() < 1e-5);
        } else {
            assert!(run.states().is_none());
        }
        round_trip(&run)?;
    }
    let capped = solve(
        &p,
        Architecture::Mdf,
        start.view(),
        &SolveOptions {
            max_discipline_rows: Some(3),
            ..Default::default()
        },
    )?;
    assert_eq!(capped.status, "max_discipline_rows");
    assert_eq!(capped.work.total(), 3);
    round_trip(&capped)
}

fn round_trip(run: &designopt_mdo::MdoResult) -> Result<()> {
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "states-{}-{:?}.json",
        std::process::id(),
        std::thread::current().id()
    ));
    write_results(&path, run)?;
    let loaded = read_results(&path);
    std::fs::remove_file(path).unwrap();
    let loaded = loaded?;
    assert_eq!(loaded.status, run.status);
    assert_eq!(loaded.states(), run.states());
    Ok(())
}

/// An inner tolerance cannot certify a stricter system check on an equation with no root.
#[test]
fn local_and_outer_tolerances_are_distinct() -> Result<()> {
    for tol in [0.1, 1e-10] {
        let mut options = LocalSolveOptions::new(array![0.]);
        options.tolerance = tol;
        let d = Discipline::implicit(
            "squared",
            vec!["x".into()],
            vec![Output::new("y", 1)],
            vec![],
            |r| {
                Ok(r.column(1)
                    .mapv(|y| y * y + 0.01)
                    .insert_axis(ndarray::Axis(1)))
            },
        )
        .local_solve(options);
        let cost = Term::new(vec!["x".into()], 1, |x| Ok(x.mapv(|v| v * v)));
        let p = Problem::new(
            vec![Design::new("x", array![0.])],
            vec![d],
            vec![cost],
            vec![],
            vec![],
        )?;
        for method in [Architecture::Mdf, Architecture::Idf] {
            let run = solve(&p, method, array![0.].view(), &SolveOptions::default())?;
            assert!(!run.success && run.best_feasible.is_none());
            if tol == 0.1 {
                assert_eq!(run.status, "verification_failed");
                assert_eq!(run.consistent, Some(false));
            } else {
                assert_eq!(run.status, "local_solve_failed");
                assert_eq!(run.work.local_failure.as_ref().unwrap().name, "squared");
            }
            round_trip(&run)?;
        }
    }
    Ok(())
}

/// The feedback and local errors must follow the correct rows after a batch shrinks.
#[test]
fn feedback_keeps_the_final_local_error_per_design() -> Result<()> {
    use designopt_mdo::AnalysisMethod::{GaussSeidel, Newton};
    let d = Discipline::implicit(
        "feedback",
        vec!["x".into(), "y".into()],
        vec![Output::new("y", 1)],
        vec![],
        |u| {
            Ok(Array2::from_shape_fn((u.nrows(), 1), |(i, _)| {
                u[[i, 2]] - 0.25 * u[[i, 1]] - 0.75 * u[[i, 0]]
            }))
        },
    )
    .local_solve(LocalSolveOptions {
        tolerance: 0.1,
        ..LocalSolveOptions::new(array![0.])
    });
    let p = Problem::new(
        vec![Design::new("x", array![0.])],
        vec![d],
        vec![],
        vec![],
        vec![],
    )?;
    for method in [GaussSeidel, Newton] {
        let run = analyze(
            &p,
            array![[0.1], [1.]].view(),
            array![0.].view(),
            &AnalysisOptions {
                method,
                ..Default::default()
            },
            &HistoryOptions::default(),
        )?;
        assert_eq!(run.converged, [true, true]);
        assert!((run.local_error[0] - 0.075).abs() < 1e-12);
        assert!(run.local_error[1] < 1e-8);
        assert!((run.values[[1, 1]] - 1.).abs() < 1e-7);
    }
    Ok(())
}

/// Direct outputs can hide a state outside its physical bounds from reduced methods.
#[test]
fn reduced_outputs_cannot_certify_private_state_bounds() -> Result<()> {
    use designopt_core::DesignOptError;
    use designopt_mdo::{CoordinationOptions, Decomposition, Distributed, Mdois, coordinate};

    let problem = |state: State| {
        let d = Discipline::new(
            "identity",
            vec!["x".into()],
            vec![Output::new("y", 1)],
            |x| Ok(x.to_owned()),
        )
        .residual(vec![state], |u| {
            Ok(Array2::from_shape_fn((u.nrows(), 2), |(i, j)| {
                u[[i, j + 1]] - u[[i, j]]
            }))
        });
        Problem::new(
            vec![Design::new("x", array![1.]).bounds(array![-2.], array![2.])],
            vec![d],
            vec![Term::new(vec!["y".into()], 1, |y| {
                Ok(y.mapv(|v| (v + 1.).powi(2)))
            })],
            vec![],
            vec![],
        )
    };
    let state = State::new("s", array![1.]);
    let bounded = problem(state.clone().bounds(array![0.], array![2.]))?;
    let unbounded = problem(state)?;
    let start = array![1.];
    let options = SolveOptions::default();
    let rejected = |err: DesignOptError| {
        assert!(
            matches!(err, DesignOptError::InvalidInput(ref message)
            if message.contains("state bounds")),
            "{err}"
        );
    };
    for method in [Architecture::Mdf, Architecture::Idf] {
        rejected(solve(&bounded, method, start.view(), &options).unwrap_err());
        let run = solve(&unbounded, method, start.view(), &options)?;
        assert!(run.success && (run.design().unwrap()[0] + 1.).abs() < 1e-5);
    }
    rejected(
        coordinate(
            &bounded,
            Distributed::Mdois(Mdois::default()),
            &Decomposition::shared(&bounded),
            start.view(),
            &CoordinationOptions::default(),
        )
        .unwrap_err(),
    );
    let mut work = Work::new(&bounded, None);
    rejected(
        bounded
            .evaluate_discipline(0, array![[-1., 0.]].view(), &mut work, &mut array![0.])
            .unwrap_err(),
    );
    assert_eq!(work.total(), 0);
    for method in [Architecture::Sand, Architecture::Aao] {
        let run = solve(&bounded, method, start.view(), &options)?;
        assert!(run.success && run.design().unwrap()[0].abs() < 1e-5);
    }
    Ok(())
}
