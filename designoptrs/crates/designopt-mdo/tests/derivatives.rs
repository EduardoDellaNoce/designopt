//! Check physical derivatives of coupled and optimizer-managed response equations.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod common;

use designopt_core::{DesignOptError, Result};
use designopt_mdo::{
    Architecture, DerivativeMode, Design, Discipline, Output, Problem, Term, Work, derivatives,
    total_derivatives,
};
use ndarray::{Array2, Axis, array};
use serde::Deserialize;

#[derive(Deserialize)]
struct Expected {
    gradient: Vec<f64>,
    inequality_jacobian: Vec<Vec<f64>>,
    equality_jacobian: Vec<Vec<f64>>,
}

/// The Python vectors use an absolute tolerance for differences in operation order.
fn check(actual: &Array2<f64>, expected: &[Vec<f64>], width: usize) {
    assert_eq!(actual.dim(), (expected.len(), width));
    for (row, reference) in actual.rows().into_iter().zip(expected) {
        assert_eq!(reference.len(), width);
        for (&value, &target) in row.iter().zip(reference) {
            assert!((value - target).abs() <= 1e-11, "{value} != {target}");
        }
    }
}

/// A change to target routing, residual signs or component order must fail against Python.
#[test]
fn sellar_derivatives_match_the_python_reference_vectors() -> Result<()> {
    let model = common::sellar()?;
    for case in common::trials::<Expected>() {
        assert_eq!(case.initial_couplings.len(), model.output_scales().len());
        let mut work = Work::new(&model, None);
        let trial = derivatives(
            &model,
            case.architecture,
            case.packed.view(),
            case.values.view(),
            &mut work,
        )?;
        let width = case.packed.len();
        check(
            &trial.gradient.insert_axis(Axis(0)),
            &[case.expected.gradient],
            width,
        );
        check(
            &trial.inequalities,
            &case.expected.inequality_jacobian,
            width,
        );
        check(&trial.equalities, &case.expected.equality_jacobian, width);
        assert_eq!(work.rows, [1, 1]);
        if case.architecture == Architecture::Mdf {
            let direct = total_derivatives(
                &model,
                case.values.view(),
                DerivativeMode::Direct,
                &mut work,
            )?;
            let adjoint = total_derivatives(
                &model,
                case.values.view(),
                DerivativeMode::Adjoint,
                &mut work,
            )?;
            for (a, b) in [
                (direct.outputs, adjoint.outputs),
                (direct.objectives, adjoint.objectives),
                (direct.inequalities, adjoint.inequalities),
            ] {
                assert_eq!(a.dim(), b.dim());
                assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= 1e-11));
            }
        }
    }
    Ok(())
}

/// Build y = 2x + gain * y with a scaled output, two costs and a user equality.
fn feedback(gain: f64) -> Result<Problem> {
    let discipline = Discipline::new(
        "feedback",
        vec!["x".into(), "y".into()],
        vec![Output::new("y", 1).scale(array![4.])],
        move |u| Ok((&u.column(0) * 2. + &u.column(1) * gain).insert_axis(Axis(1))),
    )
    .algebraic()
    .jacobian(move |_| Ok(array![[2., gain]]));
    let design =
        Term::new(vec!["x".into()], 1, |x| Ok(x.to_owned())).jacobian(|_| Ok(array![[1.]]));
    let response =
        Term::new(vec!["y".into()], 1, |y| Ok(y.to_owned())).jacobian(|_| Ok(array![[1.]]));
    let equality = Term::new(vec!["y".into(), "x".into()], 1, |u| {
        Ok((&u.column(0) - &u.column(1)).insert_axis(Axis(1)))
    })
    .jacobian(|_| Ok(array![[1., -1.]]));
    Problem::new(
        vec![Design::new("x", array![0.]).scale(array![10.])],
        vec![discipline],
        vec![design, response],
        vec![],
        vec![equality],
    )
}

/// Only the governing and consistency rows use the output scale.
#[test]
fn design_derivatives_stay_physical_and_user_equalities_come_first() -> Result<()> {
    let model = feedback(0.5)?;
    let mut work = Work::new(&model, None);
    let values = array![0., 0.];
    let coupled = derivatives(
        &model,
        Architecture::Mdf,
        array![0.].view(),
        values.view(),
        &mut work,
    )?;
    assert_eq!(coupled.gradient, array![5.]);
    assert_eq!(coupled.equalities, array![[3.]]);
    let trial = derivatives(
        &model,
        Architecture::Aao,
        array![0., 0., 0.].view(),
        values.view(),
        &mut work,
    )?;
    assert_eq!(trial.gradient, array![1., 1., 0.]);
    assert_eq!(
        trial.equalities,
        array![[-1., 1., 0.], [-0.5, 0.25, -0.125], [0., -0.25, 0.25]]
    );
    Ok(())
}

/// A converged value can have a singular or numerically unresolved linearization.
#[test]
fn reject_unresolved_feedback_before_returning_totals() -> Result<()> {
    for gain in [1., 1. - 1e-12] {
        let model = feedback(gain)?;
        let mut work = Work::new(&model, None);
        let result = total_derivatives(
            &model,
            array![0., 0.].view(),
            DerivativeMode::Adjoint,
            &mut work,
        );
        assert!(matches!(result, Err(DesignOptError::Numerical(_))));
    }
    Ok(())
}
