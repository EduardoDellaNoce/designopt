//! Check reference solutions and independent probe values for the solver benchmark suites.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::benchmarks::*;
use ndarray::{Array1, Array2, ArrayView1, array};
use serde_json::Value;

fn cases(text: &str) -> Vec<Value> {
    let data: Value = serde_json::from_str(text).unwrap();
    data["cases"].as_array().unwrap().clone()
}

fn row(data: &Value) -> Array1<f64> {
    Array1::from_iter(data.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()))
}

fn matrix(data: &Value) -> Array2<f64> {
    let rows = data.as_array().unwrap();
    let n = rows[0].as_array().unwrap().len();
    Array2::from_shape_fn((rows.len(), n), |(i, j)| rows[i][j].as_f64().unwrap())
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1e-12 + 1e-12 * expected.abs(),
        "{actual} differs from {expected}"
    );
}

fn check_row(actual: ArrayView1<'_, f64>, expected: &Value) {
    let target = row(expected);
    assert_eq!(actual.len(), target.len());
    for (&a, &b) in actual.iter().zip(&target) {
        close(a, b);
    }
}

fn check_matrix(actual: Array2<f64>, expected: &Value) {
    let target = matrix(expected);
    assert_eq!(actual.dim(), target.dim());
    for (&a, &b) in actual.iter().zip(&target) {
        close(a, b);
    }
}

/// The published sum of squares is twice the solver cost, including at a nonzero fit.
#[test]
fn residuals_reproduce_starts_and_published_minima() -> Result<()> {
    for case in cases(include_str!(
        "data/reference-vectors/issue-59-residuals.json"
    )) {
        let number = case["number"].as_u64().unwrap() as usize;
        let result = more_garbow_hillstrom(number);
        if case["error"] == "ValueError" {
            assert!(result.is_err());
            continue;
        }
        let reference = result?;
        let problem = &reference.problem;
        assert_eq!(case["name"], problem.name);
        let start = problem.initial_design.view();
        check_row(start, &case["initial_design"]);
        check_row(problem.residual(start)?.view(), &case["residual"]);
        let cost = problem.objective(reference.design.view())?;
        // The fit values have six significant figures. At a root the residual itself rounds.
        assert!(
            (cost - reference.value).abs() <= 1e-5 * reference.value + 1e-24,
            "problem {number}: {cost}"
        );
    }
    Ok(())
}

fn check_reference<T>(reference: &ReferenceMinimum<T>, case: &Value) {
    check_row(reference.design.view(), &case["design"]);
    close(reference.value, case["value"].as_f64().unwrap());
    assert_eq!(case["active_set"], serde_json::json!(reference.active_set));
}

/// The constraint signs, active sets and design coordinates agree at separate starts and solutions.
#[test]
fn constrained_problems_reproduce_values_and_tight_rows() -> Result<()> {
    for case in cases(include_str!(
        "data/reference-vectors/issue-59-constrained.json"
    )) {
        let result = match case["name"].as_str() {
            Some("mixed_integer_linear") => mixed_integer_linear(),
            Some("mixed_integer_nonlinear") => mixed_integer_nonlinear(),
            Some("minimum_enclosing_ball") => minimum_enclosing_ball(),
            Some("lovasz_theta_cycle") => lovasz_theta_cycle(),
            _ => hock_schittkowski(case["number"].as_u64().unwrap() as usize),
        };
        if case["error"] == "ValueError" {
            assert!(result.is_err());
            continue;
        }
        let reference = result?;
        check_reference(&reference, &case);
        let p = &reference.problem;
        let start = p.initial_design.view();
        check_row(start, &case["initial_design"]);
        close(p.objective(start)?, case["objective"].as_f64().unwrap());
        let constraints = p.evaluate_constraints(start)?;
        check_row(constraints.inequality.view(), &case["inequality"]);
        check_row(constraints.equality.view(), &case["equality"]);
        let x = reference.design.view();
        close(p.objective(x)?, reference.value);
        let residuals = p.evaluate_constraints(x)?;
        assert!(residuals.violation() < 1e-12);
        let mut active = Vec::new();
        for (i, &v) in x.iter().enumerate() {
            assert!((p.bounds.lower()[i]..=p.bounds.upper()[i]).contains(&v));
            if v == p.bounds.lower()[i] {
                active.push(format!("lower{}", i + 1));
            }
            if v == p.bounds.upper()[i] {
                active.push(format!("upper{}", i + 1));
            }
        }
        for (i, &v) in residuals.inequality.iter().enumerate() {
            if v.abs() < 1e-12 {
                active.push(format!("g{}", i + 1));
            }
        }
        assert_eq!(active, reference.active_set);
    }
    Ok(())
}

/// The quadratic programs retain the half-Hessian and constant terms of the public records.
#[test]
fn quadratic_programs_reproduce_costs_and_constraints() -> Result<()> {
    for case in cases(include_str!(
        "data/reference-vectors/issue-59-quadratic.json"
    )) {
        let result = maros_meszaros(case["name"].as_str().unwrap());
        if case["error"] == "ValueError" {
            assert!(result.is_err());
            continue;
        }
        let reference = result?;
        check_reference(&reference, &case);
        let p = reference.problem;
        let cost = |x: &Array1<f64>| x.dot(&p.quadratic.dot(x)) + x.dot(&p.linear) + p.constant;
        close(cost(&reference.design), reference.value);
        let x = row(&case["points"]);
        close(cost(&x), case["objective"].as_f64().unwrap());
        let c = &p.constraints;
        check_row(
            (c.inequality_matrix.dot(&x) - &c.inequality_rhs).view(),
            &case["inequality"],
        );
        check_row(
            (c.equality_matrix.dot(&x) - &c.equality_rhs).view(),
            &case["equality"],
        );
    }
    Ok(())
}

/// The functions preserve objective order and refuse positions in disconnected front gaps.
#[test]
fn objective_rows_and_fronts_reproduce_reference_values() -> Result<()> {
    for case in cases(include_str!("data/reference-vectors/issue-59-fronts.json")) {
        let name = case["name"].as_str().unwrap();
        let front = pareto_reference_front(name, matrix(&case["parameters"]).view());
        if case["error"] == "ValueError" {
            assert!(front.is_err());
            continue;
        }
        check_matrix(front?, &case["front"]);
        let points = matrix(&case["points"]);
        let number = case["number"].as_u64().unwrap() as usize;
        let objectives = if name.starts_with("ZDT") {
            zdt(points.view(), number)?
        } else if name.starts_with("DTLZ") {
            dtlz(points.view(), number, 3)?
        } else {
            wfg(
                points.view(),
                number,
                3,
                case["position_variables"].as_u64().map(|k| k as usize),
            )?
        };
        check_matrix(objectives, &case["objectives"]);
    }
    Ok(())
}

/// Singular trial designs, invalid shapes, groups and nonfinite coordinates remain errors.
#[test]
fn invalid_inputs_are_rejected_before_benchmark_evaluation() -> Result<()> {
    assert!(more_garbow_hillstrom(0).is_err());
    assert!(
        more_garbow_hillstrom(6)?
            .problem
            .residual(array![-f64::MAX, 0.0].view())
            .is_err()
    );
    assert!(
        more_garbow_hillstrom(8)?
            .problem
            .residual(array![1.0, 0.0, 0.0].view())
            .is_err()
    );
    assert!(
        more_garbow_hillstrom(10)?
            .problem
            .residual(array![1.0, -1.0, -50.0].view())
            .is_err()
    );
    let p = hock_schittkowski(12)?.problem;
    assert!(p.objective(array![1.0].view()).is_err());
    assert!(
        p.evaluate_constraints(array![1.0, f64::NAN].view())
            .is_err()
    );
    let empty = Array2::zeros((0, 5));
    assert_eq!(dtlz(empty.view(), 2, 5)?.dim(), (0, 5));
    assert!(dtlz(empty.view(), 2, 6).is_err());
    assert_eq!(wfg(empty.view(), 4, 3, None)?.dim(), (0, 3));
    assert!(wfg(empty.view(), 4, 3, Some(3)).is_err());
    assert!(zdt(array![[0.0, 1.1]].view(), 1).is_err());
    assert!(zdt(array![[0.0, 1.1]].view(), 4).is_ok());
    assert!(zdt(Array2::from_elem((1, 80), 0.5).view(), 5).is_err());
    assert!(pareto_reference_front("ZDT5", array![[0.5]].view()).is_err());
    assert!(pareto_reference_front("DTLZ8", array![[0.0]].view()).is_err());
    Ok(())
}

/// At each integer the best continuous endpoint supplies an independent enumeration.
#[test]
fn mixed_integer_minima_agree_with_enumeration() -> Result<()> {
    for case in [mixed_integer_linear()?, mixed_integer_nonlinear()?] {
        let p = &case.problem;
        assert_eq!(p.integer_variables, [0]);
        let mut best = f64::INFINITY;
        for i in [0.0_f64, 1.0, 2.0] {
            let y = if p.linear_constraints.inequality_rhs.is_empty() {
                (4.0 - i * i).sqrt()
            } else {
                4.0_f64.min(4.5 - 1.5 * i)
            };
            let point = array![i, y];
            assert!(p.evaluate_constraints(point.view())?.violation() < 1e-12);
            best = best.min(p.objective(point.view())?);
        }
        close(best, case.value);
    }
    Ok(())
}
