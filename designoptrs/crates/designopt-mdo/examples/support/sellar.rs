//! Sellar equations shared by the study and its reference tests.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_mdo::{Design, Discipline, Input, Output, Problem, Term};
use ndarray::{Array2, ArrayView1, ArrayView2, Axis, array};

/// Apply a scalar equation to every input row and return one column.
fn column(rows: ArrayView2<'_, f64>, equation: impl Fn(ArrayView1<'_, f64>) -> f64) -> Array2<f64> {
    rows.map_axis(Axis(1), equation).insert_axis(Axis(1))
}

/// Build the same model and negative-trial extension as the Python Sellar lesson.
pub fn sellar() -> Result<Problem> {
    let z = Design::new("z", array![5., 2.]).bounds(array![-10., 0.], array![10., 10.]);
    let x = Design::new("x", array![1.]).bounds(array![0.], array![10.]);
    let y1 = Output::new("y1", 1).bounds(array![0.], array![122.]);
    let y2 = Output::new("y2", 1).bounds(array![-10.], array![32.]);
    let first = Discipline::new(
        "first",
        vec!["z".into(), "x".into(), "y2".into()],
        vec![y1],
        |rows| Ok(column(rows, |u| u[0].powi(2) + u[1] + u[2] - 0.2 * u[3])),
    )
    .algebraic()
    .jacobian(|u| Ok(array![[2. * u[0], 1., 1., -0.2]]));
    let second = Discipline::new("second", vec!["z".into(), "y1".into()], vec![y2], |rows| {
        Ok(column(rows, |u| u[2].abs().sqrt() + u[0] + u[1]))
    })
    .algebraic()
    .jacobian(|u| {
        if u[2] == 0. {
            return Err(DesignOptError::Evaluation(
                "The square-root extension has no derivative at y1 = 0.".into(),
            ));
        }
        Ok(array![[1., 1., u[2].signum() / (2. * u[2].abs().sqrt())]])
    });
    let cost = Term::new(
        vec!["x".into(), Input::column("z", 1), "y1".into(), "y2".into()],
        1,
        |rows| Ok(column(rows, |u| u[0].powi(2) + u[1] + u[2] + (-u[3]).exp())),
    )
    .jacobian(|u| Ok(array![[2. * u[0], 1., 1., -(-u[3]).exp()]]));
    let lower =
        Term::new(vec!["y1".into()], 1, |rows| Ok(3.16 - &rows)).jacobian(|_| Ok(array![[-1.]]));
    let upper =
        Term::new(vec!["y2".into()], 1, |rows| Ok(&rows - 24.)).jacobian(|_| Ok(array![[1.]]));
    Problem::new(
        vec![z, x],
        vec![first, second],
        vec![cost],
        vec![lower, upper],
        vec![],
    )
}
