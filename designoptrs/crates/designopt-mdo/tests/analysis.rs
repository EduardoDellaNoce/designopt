//! Feedback convergence, work and candidate checks against DesignOptPy.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_mdo::{
    AnalysisMethod, AnalysisOptions, Design, Differentiation, Discipline, HistoryOptions, Output,
    Problem, analyze,
};
use ndarray::{Array2, Axis, array};
use serde::Deserialize;

fn coupled() -> Result<Problem> {
    let first = Discipline::new(
        "first",
        vec!["x".into(), "b".into()],
        vec![Output::new("a", 1)],
        |u| Ok((&u.column(0) + &(&u.column(1) * 0.2)).insert_axis(Axis(1))),
    )
    .jacobian(|_| Ok(array![[1., 0.2]]));
    let second = Discipline::new(
        "second",
        vec!["x".into(), "a".into()],
        vec![Output::new("b", 1)],
        |u| Ok((&u.column(0) + &(&u.column(1) / 2.0)).insert_axis(Axis(1))),
    )
    .jacobian(|_| Ok(array![[1., 0.5]]));
    Problem::new(
        vec![Design::new("x", array![3.])],
        vec![first, second],
        vec![],
        vec![],
        vec![],
    )
}

#[derive(Deserialize)]
struct Counts {
    first: usize,
    second: usize,
}

#[derive(Deserialize)]
struct Case {
    method: AnalysisMethod,
    max_sweeps: usize,
    designs: Vec<[f64; 1]>,
    initial_couplings: Vec<f64>,
    values: Vec<[f64; 3]>,
    converged: Vec<bool>,
    scaled_error: Vec<f64>,
    sweeps: Vec<usize>,
    calls: Counts,
    rows: Counts,
}

/// Compare each method at its first step and its terminal candidate.
#[test]
fn matches_python_feedback_vectors() -> Result<()> {
    #[derive(Deserialize)]
    struct Vectors {
        cases: Vec<Case>,
    }
    let model = coupled()?;
    let vectors: Vectors =
        serde_json::from_str(include_str!("data/reference-vectors/feedback.json")).unwrap();
    assert!(!vectors.cases.is_empty());
    for case in vectors.cases {
        let options = AnalysisOptions {
            method: case.method,
            max_sweeps: case.max_sweeps,
            ..Default::default()
        };
        let result = analyze(
            &model,
            Array2::from(case.designs).view(),
            case.initial_couplings.as_slice().into(),
            &options,
            &HistoryOptions::default(),
        )?;
        let name = case.method.as_str();
        assert_eq!(result.converged, case.converged, "{name}");
        assert_eq!(result.sweeps, case.sweeps, "{name}");
        assert_eq!(
            result.calls,
            [case.calls.first, case.calls.second],
            "{name}"
        );
        assert_eq!(result.rows, [case.rows.first, case.rows.second], "{name}");
        let expected = Array2::from(case.values);
        assert_eq!(result.values.dim(), expected.dim());
        assert_eq!(result.scaled_error.len(), case.scaled_error.len());
        for (value, reference) in result
            .values
            .iter()
            .zip(&expected)
            .chain(result.scaled_error.iter().zip(&case.scaled_error))
        {
            assert!(
                (value - reference).abs() <= 1e-10,
                "{name}: {value} differs from {reference}"
            );
        }
    }
    Ok(())
}

/// Only unresolved rows require Jacobian probes, even under parallel evaluation.
#[test]
fn analytical_newton_checks_the_new_point() -> Result<()> {
    let options = AnalysisOptions {
        method: AnalysisMethod::Newton,
        differentiation: Differentiation::Analytical,
        workers: 2,
        ..Default::default()
    };
    let run = analyze(
        &coupled()?,
        array![[3.], [4.]].view(),
        array![4., 5.].view(),
        &options,
        &HistoryOptions::default(),
    )?;
    assert_eq!(run.converged, [true, true]);
    assert_eq!(run.sweeps, [1, 1]);
    assert_eq!(run.calls, [3, 3]);
    assert_eq!(run.rows, [5, 5]);
    assert_eq!(run.history[0].rows, [0, 1]);
    assert!((run.values[[1, 1]] - 16. / 3.).abs() < 1e-12);
    Ok(())
}

/// An unconverged row must not feed a downstream callback or acquire its response.
#[test]
fn failed_rows_stop_at_their_feedback_group() -> Result<()> {
    let feedback = Discipline::new(
        "cycle",
        vec!["x".into(), "y".into()],
        vec![Output::new("y", 1).scale(array![2.])],
        |u| Ok(u.sum_axis(Axis(1)).insert_axis(Axis(1))),
    );
    let downstream = Discipline::new(
        "later",
        vec!["y".into()],
        vec![Output::new("cost", 1)],
        |u| Ok(&u + 3.),
    );
    let problem = Problem::new(
        vec![Design::new("x", array![0.])],
        vec![feedback, downstream],
        vec![],
        vec![],
        vec![],
    )?;
    let options = AnalysisOptions {
        max_sweeps: 5,
        ..Default::default()
    };
    let controls = HistoryOptions {
        history_stride: 3,
        history_limit: Some(2),
        ..Default::default()
    };
    let run = analyze(
        &problem,
        array![[0.], [1.]].view(),
        array![0., 0.].view(),
        &options,
        &controls,
    )?;
    assert_eq!(run.converged, [true, false]);
    assert_eq!(run.scaled_error, array![0., 0.5]);
    assert_eq!(run.rows[1], 1);
    assert_eq!(run.values[[0, 2]], 3.);
    assert!(run.values[[1, 2]].is_nan());
    let data = serde_json::to_string(&run).unwrap();
    let saved: designopt_mdo::AnalysisResult = serde_json::from_str(&data).unwrap();
    assert!(saved.values[[1, 2]].is_nan());
    assert_eq!(saved.converged, run.converged);
    assert_eq!(run.history.len(), 2);
    assert_eq!(run.history[0].number, 3);
    assert_eq!(run.history[1].number, 5);
    assert_eq!(run.history[1].rows, [1]);
    Ok(())
}

/// Aitken relaxation damps oscillation without changing the feedback check.
#[test]
fn adaptive_relaxation_recovers_an_oscillating_row() -> Result<()> {
    let response = Discipline::new("loop", vec!["y".into()], vec![Output::new("y", 1)], |u| {
        Ok(2. - &u)
    });
    let model = Problem::new(
        vec![Design::new("x", array![0.])],
        vec![response],
        vec![],
        vec![],
        vec![],
    )?;
    let options = AnalysisOptions {
        adaptive_relaxation: true,
        max_sweeps: 2,
        ..Default::default()
    };
    let run = analyze(
        &model,
        array![[0.]].view(),
        array![0.].view(),
        &options,
        &HistoryOptions::default(),
    )?;
    assert_eq!(run.sweeps, [2]);
    assert_eq!(run.converged, [true]);
    assert_eq!(run.values[[0, 1]], 1.);
    Ok(())
}

/// Exact agreement cannot follow from a rounded-to-zero scaled residual.
#[test]
fn scaled_underflow_is_not_exact_agreement() -> Result<()> {
    let response = Discipline::new(
        "loop",
        vec!["y".into()],
        vec![Output::new("y", 1).scale(array![f64::MAX])],
        |u| Ok(&u + f64::from_bits(1)),
    );
    let model = Problem::new(
        vec![Design::new("x", array![0.])],
        vec![response],
        vec![],
        vec![],
        vec![],
    )?;
    let options = AnalysisOptions {
        tolerance: 0.,
        max_sweeps: 1,
        ..Default::default()
    };
    let run = analyze(
        &model,
        array![[0.]].view(),
        array![0.].view(),
        &options,
        &HistoryOptions::default(),
    )?;
    assert_eq!(run.converged, [false]);
    assert!(run.scaled_error[0] > 0.);
    Ok(())
}
