//! Solver derivative options (general stencils, absolute steps, row caps) and the finite-difference
//! records of the iteration records keep the reference behavior of DesignOptPy.
//!
//! Three tests read reference vectors of `tests/data/reference-vectors` that DesignOptPy wrote,
//! and compare with the tolerance that each vector states.

use std::cell::RefCell;
use std::path::Path;

use designopt_core::{DesignOptError, Result, StencilDerivativeResult};
use designopt_point::constrained::{
    ConstrainedIteration, ConstrainedOptions, ConstraintResiduals, ConstraintTolerances,
    DifferenceScheme, NonlinearConstraints, SequentialOptions, sequential_linear_programming,
};
use designopt_point::differentiation::{FirstDerivativeStencil, HessianDifferences};
use designopt_point::gradient_methods::{
    GradientCallbacks, LocalOptions, modified_newton, quasi_newton, steepest_descent,
};
use designopt_point::least_squares::{GaussNewtonOptions, LeastSquaresOptions, gauss_newton};
use designopt_point::{OptimizationStatus, PointBounds, RowBatchObjective};
use ndarray::{Array1, ArrayView1, ArrayView2, array};
use serde_json::Value;

/// Read one reference vector of this crate by its file name.
fn reference(name: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// Flatten a nested JSON list of numbers in row-major order.
fn flat(value: &Value) -> Vec<f64> {
    match value {
        Value::Array(items) => items.iter().flat_map(flat).collect(),
        number => vec![number.as_f64().unwrap()],
    }
}

/// Assert `|actual - expected| <= atol + rtol * |expected|` for every entry, with equal lengths.
fn assert_close(actual: impl IntoIterator<Item = f64>, expected: &[f64], rtol: f64, atol: f64) {
    let actual: Vec<f64> = actual.into_iter().collect();
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert!(
            (a - e).abs() <= atol + rtol * e.abs(),
            "{a} differs from {e} (rtol {rtol}, atol {atol})"
        );
    }
}

/// Compare a gradient record with the `gradient_record` of a reference vector.
///
/// Values use the rtol of the vector, points use rtol 1e-15, and counts are exact.
fn assert_record_matches(record: &StencilDerivativeResult, vector: &Value) {
    let expected = &vector["expected"]["gradient_record"];
    let rtol = vector["tolerances"]["values"]["rtol"].as_f64().unwrap();
    assert_close(
        record.jacobian.iter().copied(),
        &flat(&expected["values"]),
        rtol,
        0.0,
    );
    assert_close(
        record.evaluation_points.iter().copied(),
        &flat(&expected["evaluation_points"]),
        1e-15,
        0.0,
    );
    assert_close(
        record.function_values.iter().copied(),
        &flat(&expected["function_values"]),
        1e-12,
        0.0,
    );
    assert_close(
        record.step_sizes.iter().copied(),
        &flat(&expected["step_sizes"]),
        1e-15,
        0.0,
    );
    assert_eq!(
        record.relative_points.to_vec(),
        flat(&expected["relative_points"])
    );
    assert_eq!(
        record.evaluations as u64,
        expected["evaluations"].as_u64().unwrap()
    );
    assert!(record.batch_metadata.is_empty());
}

/// f(x) = (x0 - 1)^2 + 10 (x1 + 2)^2, the quadratic of the records and quasi-Newton tests.
fn bowl(x: ArrayView1<'_, f64>) -> Result<f64> {
    Ok((x[0] - 1.0).powi(2) + 10.0 * (x[1] + 2.0).powi(2))
}

/// f(x) = (x0 - 1)^4 + (x1 + 2)^2, for which the five-point stencil is exact and three points are not.
fn quartic(x: ArrayView1<'_, f64>) -> Result<f64> {
    Ok((x[0] - 1.0).powi(4) + (x[1] + 2.0).powi(2))
}

/// General gradient offsets drive quasi-Newton to the minimum and replace the nominal stencil.
///
/// (a) Quasi-Newton on the quadratic bowl from (0, 0) in [-10, 10]^2 with the five-point offsets
/// and the absolute step 1e-3 converges within 1e-4 of (1, -2), the bound of its stop rule.
/// (b) One steepest-descent iteration on the quartic with the absolute step 0.1 records the gradient
/// (-4, 4) within 1e-9; the three-point stencil gives -4.04 for the first entry. (c) The first
/// record of the reference vector, with x0 at its lower bound 0, matches DesignOptPy.
/// Regression: general offsets are ignored or break the solver.
#[test]
fn general_gradient_stencil_drives_quasi_newton_to_the_minimum() {
    let bounds = PointBounds::new(array![-10.0, -10.0], array![10.0, 10.0]).unwrap();
    let five = array![-2.0, -1.0, 0.0, 1.0, 2.0];
    let options = LocalOptions {
        gradient_relative_points: Some(five.clone()),
        use_relative_step_size: false,
        gradient_step: 1e-3.into(),
        ..Default::default()
    };
    let result = quasi_newton(
        &mut bowl,
        array![0.0, 0.0].view(),
        &bounds,
        &options,
        GradientCallbacks::default(),
    )
    .unwrap();
    assert_eq!(result.status, OptimizationStatus::Converged);
    assert!((result.point[0] - 1.0).abs() <= 1e-4 && (result.point[1] + 2.0).abs() <= 1e-4);

    let options = LocalOptions {
        max_iterations: 1,
        gradient_step: 0.1.into(),
        ..options
    };
    let result = steepest_descent(
        &mut quartic,
        array![0.0, 0.0].view(),
        &bounds,
        &options,
        GradientCallbacks::default(),
    )
    .unwrap();
    let gradient = result.history[0].gradient.as_ref().unwrap();
    assert_close(gradient.iter().copied(), &[-4.0, 4.0], 0.0, 1e-9);

    let vector = reference("G075-general-stencil-gradient-record.json");
    let shifted = PointBounds::new(array![0.0, -5.0], array![3.0, 5.0]).unwrap();
    let options = LocalOptions {
        gradient_step: 1e-3.into(),
        retain_derivative_records: true,
        ..options
    };
    let result = steepest_descent(
        &mut quartic,
        array![0.0, 0.0].view(),
        &shifted,
        &options,
        GradientCallbacks::default(),
    )
    .unwrap();
    assert_record_matches(result.history[0].gradient_record.as_ref().unwrap(), &vector);
}

/// Absolute steps keep the requested step at large coordinates; relative steps scale it.
///
/// One steepest-descent iteration with records on f(x) = 1e-3 (x0 - 990)^2 + (x1 - 1)^2 from
/// (1000, 0.5) in [900, 1100] x [-10, 10] with `gradient_step = 1e-4` records the steps
/// (1e-4, 1e-4) with absolute steps and (0.1, 1e-4) with relative steps. The absolute record also
/// matches the reference vector. Regression: the step mode is ignored.
#[test]
fn absolute_steps_keep_the_step_at_large_coordinates() {
    let vector = reference("G075-absolute-step-gradient-record.json");
    let bounds = PointBounds::new(array![900.0, -10.0], array![1100.0, 10.0]).unwrap();
    let mut objective =
        |x: ArrayView1<'_, f64>| Ok(1e-3 * (x[0] - 990.0).powi(2) + (x[1] - 1.0).powi(2));
    for (relative, expected) in [(false, [1e-4, 1e-4]), (true, [0.1, 1e-4])] {
        let options = LocalOptions {
            max_iterations: 1,
            gradient_step: 1e-4.into(),
            use_relative_step_size: relative,
            retain_derivative_records: true,
            ..Default::default()
        };
        let result = steepest_descent(
            &mut objective,
            array![1000.0, 0.5].view(),
            &bounds,
            &options,
            GradientCallbacks::default(),
        )
        .unwrap();
        let record = result.history[0].gradient_record.as_ref().unwrap();
        assert_close(record.step_sizes.iter().copied(), &expected, 1e-12, 0.0);
        if !relative {
            assert_record_matches(record, &vector);
        }
    }
}

/// A row cap per batch cuts each gradient sweep into row-batch calls of at most that many rows.
///
/// One steepest-descent iteration on f(x) = x0^2 + x1^2 + x2^2 from (1, 2, 3) with a row-batch
/// objective: the first gradient sweep (6 rows, after the one-row start evaluation) arrives as
/// calls of 4 and 2 rows with `Some(4)`, one call of 6 rows with `None`, and six one-row calls with
/// `Some(1)`. Regression: the cap is ignored or the default path changes.
#[test]
fn evaluation_batch_size_caps_rows_per_row_batch_call() {
    let bounds = PointBounds::new(array![-10.0, -10.0, -10.0], array![10.0, 10.0, 10.0]).unwrap();
    for (cap, expected) in [
        (Some(4), vec![4, 2]),
        (None, vec![6]),
        (Some(1), vec![1, 1, 1, 1, 1, 1]),
    ] {
        let calls = RefCell::new(Vec::new());
        let mut objective = RowBatchObjective::new(|points: ArrayView2<'_, f64>| {
            calls.borrow_mut().push(points.nrows());
            Ok(points.map_axis(ndarray::Axis(1), |row| row.dot(&row)))
        });
        let options = LocalOptions {
            max_iterations: 1,
            evaluation_batch_size: cap,
            ..Default::default()
        };
        steepest_descent(
            &mut objective,
            array![1.0, 2.0, 3.0].view(),
            &bounds,
            &options,
            GradientCallbacks::default(),
        )
        .unwrap();
        let calls = calls.borrow();
        assert_eq!(calls[0], 1);
        assert_eq!(&calls[1..=expected.len()], expected.as_slice());
    }
}

/// Contradictory or malformed derivative options return `InvalidInput` before any model call.
///
/// Cases: gradient offsets with the forward stencil, two Hessian offsets, repeated offsets,
/// Hessian offsets with the two-probe formula, a zero row cap in least squares, and constraint
/// Jacobian offsets with the one-sided scheme. A solver with invalid options calls nothing.
/// Regression: contradictory derivative settings run silently.
#[test]
fn derivative_option_conflicts_are_rejected_before_model_work() {
    let invalid = |result: Result<()>| matches!(result, Err(DesignOptError::InvalidInput(_)));
    let local = [
        LocalOptions {
            gradient_stencil: FirstDerivativeStencil::Forward,
            gradient_relative_points: Some(array![0.0, 1.0]),
            ..Default::default()
        },
        LocalOptions {
            hessian_relative_points: Some(array![0.0, 1.0]),
            ..Default::default()
        },
        LocalOptions {
            gradient_relative_points: Some(array![0.0, 0.0, 1.0]),
            ..Default::default()
        },
        LocalOptions {
            hessian_relative_points: Some(array![-1.0, 0.0, 1.0]),
            hessian_differences: HessianDifferences::ObjectiveTwoProbe,
            ..Default::default()
        },
        LocalOptions {
            evaluation_batch_size: Some(0),
            ..Default::default()
        },
    ];
    for options in &local {
        assert!(invalid(options.validate()));
    }
    assert!(invalid(
        LeastSquaresOptions {
            evaluation_batch_size: Some(0),
            ..Default::default()
        }
        .validate()
    ));
    assert!(invalid(
        ConstrainedOptions {
            difference_scheme: DifferenceScheme::OneSided,
            jacobian_relative_points: Some(array![-1.0, 0.0, 1.0]),
            ..Default::default()
        }
        .validate()
    ));
    let mut calls = 0usize;
    let mut objective = |x: ArrayView1<'_, f64>| {
        calls += 1;
        bowl(x)
    };
    let bounds = PointBounds::new(array![-10.0, -10.0], array![10.0, 10.0]).unwrap();
    let result = steepest_descent(
        &mut objective,
        array![0.0, 0.0].view(),
        &bounds,
        &local[0],
        GradientCallbacks::default(),
    );
    assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
    assert_eq!(calls, 0);
}

/// Each iteration record keeps the probes of its own gradient, only with the record switch.
///
/// Steepest descent on the quadratic bowl from (0, 0) in [-10, 10]^2 for three iterations: each
/// record has 4 evaluated rows, record values equal to the iteration gradient, probes that differ
/// from the starting design in exactly one coordinate, and empty call metadata. The first record
/// matches the reference vector. A five-point run also keeps empty call metadata. Without the
/// switch every record is None. Regression: records are missing, wrong, or kept without the switch.
#[test]
fn derivative_records_hold_the_probes_of_each_iteration() {
    let bounds = PointBounds::new(array![-10.0, -10.0], array![10.0, 10.0]).unwrap();
    let run = |options: &LocalOptions| {
        steepest_descent(
            &mut bowl,
            array![0.0, 0.0].view(),
            &bounds,
            options,
            GradientCallbacks::default(),
        )
        .unwrap()
    };
    let options = LocalOptions {
        max_iterations: 3,
        retain_derivative_records: true,
        ..Default::default()
    };
    let result = run(&options);
    assert!(!result.history.is_empty());
    for record in &result.history {
        let gradient_record = record.gradient_record.as_ref().unwrap();
        assert_eq!(gradient_record.evaluations, 4);
        assert_eq!(
            gradient_record
                .jacobian
                .iter()
                .copied()
                .collect::<Array1<f64>>(),
            *record.gradient.as_ref().unwrap()
        );
        assert!(gradient_record.batch_metadata.is_empty());
        for probe in gradient_record.evaluation_points.rows() {
            let changed = probe
                .iter()
                .zip(&record.starting_point)
                .filter(|(a, b)| a != b)
                .count();
            assert_eq!(changed, 1);
        }
    }
    assert_record_matches(
        result.history[0].gradient_record.as_ref().unwrap(),
        &reference("G081-default-gradient-record.json"),
    );
    let general = run(&LocalOptions {
        max_iterations: 1,
        gradient_relative_points: Some(array![-2.0, -1.0, 0.0, 1.0, 2.0]),
        ..options.clone()
    });
    let general_record = general.history[0].gradient_record.as_ref().unwrap();
    assert!(general_record.batch_metadata.is_empty());
    let plain = run(&LocalOptions {
        retain_derivative_records: false,
        ..options
    });
    assert!(
        plain
            .history
            .iter()
            .all(|record| { record.gradient_record.is_none() && record.hessian_record.is_none() })
    );
}

/// Modified Newton that reads its gradient from the Hessian sweep keeps one shared record.
///
/// One iteration on the quadratic bowl from (0, 0) in [-10, 10]^2 with equal gradient and Hessian
/// steps 1e-4: `gradient_record` equals `hessian_record`, whose Hessian equals the iteration
/// Hessian and whose first derivatives equal the iteration gradient. The same holds with equal
/// five-point offsets, which evaluate the complete core Hessian plan.
/// Regression: the reused gradient loses its evidence or duplicates it.
#[test]
fn newton_reuse_shares_one_record() {
    let bounds = PointBounds::new(array![-10.0, -10.0], array![10.0, 10.0]).unwrap();
    for offsets in [None, Some(array![-2.0, -1.0, 0.0, 1.0, 2.0])] {
        let options = LocalOptions {
            max_iterations: 1,
            gradient_step: 1e-4.into(),
            hessian_step: 1e-4.into(),
            gradient_relative_points: offsets.clone(),
            hessian_relative_points: offsets,
            retain_derivative_records: true,
            ..Default::default()
        };
        let result = modified_newton(
            &mut bowl,
            array![0.0, 0.0].view(),
            &bounds,
            &options,
            GradientCallbacks::default(),
            None,
        )
        .unwrap();
        let record = &result.history[0];
        let gradient_record = record.gradient_record.as_ref().unwrap();
        let hessian_record = record.hessian_record.as_ref().unwrap();
        assert_eq!(
            gradient_record.evaluation_points,
            hessian_record.evaluation_points
        );
        assert_eq!(gradient_record.jacobian, hessian_record.jacobian);
        let hessian = hessian_record.hessian.as_ref().unwrap();
        assert_eq!(
            hessian.iter().copied().collect::<Vec<_>>(),
            record
                .hessian
                .as_ref()
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>()
        );
        assert_eq!(
            hessian_record
                .jacobian
                .iter()
                .copied()
                .collect::<Array1<f64>>(),
            *record.gradient.as_ref().unwrap()
        );
    }
}

/// Least-squares and constrained records keep the outputs of their sweeps.
///
/// Gauss-Newton on r(x) = (x0 - 1, 2 x1 + 1, x0 + x1) from (0, 0) for one iteration: the record
/// Jacobian equals the iteration Jacobian, from 4 residual rows. SLP on min x0 + x1 with the callback
/// constraints x0^2 + x1^2 - 2 <= 0 and x0 - x1 = 0 in [-3, 3]^2 from (0.5, 0.5), move limit 0.25,
/// one iteration: the constraint record holds 4 rows of 2 stacked residuals, and its Jacobian lies
/// within 1e-8 of the analytic [[1, 1], [1, -1]]. Regression: records are missing or mis-stacked.
#[test]
fn least_squares_and_constrained_records_keep_their_outputs() {
    let mut residual =
        |x: ArrayView1<'_, f64>| Ok(array![x[0] - 1.0, 2.0 * x[1] + 1.0, x[0] + x[1]]);
    let options = GaussNewtonOptions {
        common: LeastSquaresOptions {
            max_iterations: 1,
            retain_derivative_records: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = gauss_newton(
        &mut residual,
        array![0.0, 0.0].view(),
        None,
        &options,
        None,
        None,
    )
    .unwrap();
    let record = &result.history[0];
    let jacobian_record = record.jacobian_record.as_ref().unwrap();
    assert_eq!(jacobian_record.evaluations, 4);
    assert_eq!(
        jacobian_record.jacobian.iter().copied().collect::<Vec<_>>(),
        record
            .jacobian
            .as_ref()
            .unwrap()
            .iter()
            .copied()
            .collect::<Vec<_>>()
    );

    let bounds = PointBounds::new(array![-3.0, -3.0], array![3.0, 3.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] + x[1]);
    let mut residuals = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![x[0] * x[0] + x[1] * x[1] - 2.0], array![x[0] - x[1]])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 1, 1e-6).unwrap(),
    )
    .unwrap();
    let options = SequentialOptions {
        move_limit: 0.25,
        common: ConstrainedOptions {
            max_iterations: 1,
            retain_derivative_records: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = sequential_linear_programming(
        &mut objective,
        array![0.5, 0.5].view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    )
    .unwrap();
    let record = result.history[0]
        .constraint_jacobian_record
        .as_ref()
        .unwrap();
    assert_eq!(record.function_values.dim(), (4, 2));
    assert_close(
        record.jacobian.iter().copied(),
        &[1.0, 1.0, 1.0, -1.0],
        0.0,
        1e-8,
    );
    assert!(result.history[0].gradient_record.is_some());
}

/// A rejected probe on the general constraint stencil makes the Jacobian unavailable, without an error.
///
/// SLP under the rejection policy with `jacobian_relative_points = [-1, 0, 1]`: the inequality
/// residual is positive infinity at every probe with x0 above the start. A general stencil needs all
/// its nodes, so the run returns `Ok` with the unavailable-derivative status `NumericalError`.
/// Regression: a rejected probe on the general path raises an evaluation error or silently uses a
/// one-sided difference.
#[test]
fn general_constraint_stencil_reports_rejected_probes_as_unavailable() {
    let bounds = PointBounds::new(array![-3.0, -3.0], array![3.0, 3.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] + x[1]);
    let mut residuals = |x: ArrayView1<'_, f64>| {
        let value = if x[0] > 0.5 {
            f64::INFINITY
        } else {
            x[0] - 1.0
        };
        ConstraintResiduals::new(array![value], array![])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 1e-6).unwrap(),
    )
    .unwrap()
    .with_rejection();
    let mut statuses = Vec::new();
    for offsets in [Some(array![-1.0, 0.0, 1.0]), None] {
        let options = SequentialOptions {
            common: ConstrainedOptions {
                jacobian_relative_points: offsets,
                max_iterations: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        let result = sequential_linear_programming(
            &mut objective,
            array![0.5, 0.5].view(),
            &bounds,
            &mut constraints,
            &options,
            None,
        )
        .unwrap();
        statuses.push(result.status);
    }
    assert_eq!(statuses[0], OptimizationStatus::NumericalError);
    // The nominal stencil uses the available lower side, so the same start is not unavailable there.
    assert_ne!(statuses[1], OptimizationStatus::NumericalError);
}

/// An inactive inequality whose probes become finite makes the general Jacobian unavailable.
///
/// SLP under the rejection policy on min x0 + x1 in [-3, 3]^2 from (0.5, 0.5), one iteration, and
/// a progress callback that stops the run. The inequality residual is negative infinity at the
/// start and x0 + 2 x1 - 3 at every other design, so every probe value is finite. The row is no
/// longer inactive at the probes, and its derivative from an infinite base is unavailable. Both the
/// nominal stencil and the offsets `[-1, 0, 1]` return `Ok` with `NumericalError` and no iteration.
/// Regression: the general path replaced the finite probe values with zeros and returned a zero
/// Jacobian row from an iteration that stopped normally.
#[test]
fn inactive_inequality_with_finite_probes_is_unavailable_on_the_general_stencil() {
    let bounds = PointBounds::new(array![-3.0, -3.0], array![3.0, 3.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0] + x[1]);
    let mut residuals = |x: ArrayView1<'_, f64>| {
        let value = if x[0] == 0.5 && x[1] == 0.5 {
            f64::NEG_INFINITY
        } else {
            x[0] + 2.0 * x[1] - 3.0
        };
        ConstraintResiduals::new(array![value], array![])
    };
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 1e-6).unwrap(),
    )
    .unwrap()
    .with_rejection();
    for offsets in [None, Some(array![-1.0, 0.0, 1.0])] {
        let options = SequentialOptions {
            common: ConstrainedOptions {
                jacobian_relative_points: offsets,
                max_iterations: 1,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut stop = |_: &ConstrainedIteration| true;
        let result = sequential_linear_programming(
            &mut objective,
            array![0.5, 0.5].view(),
            &bounds,
            &mut constraints,
            &options,
            Some(&mut stop),
        )
        .unwrap();
        assert_eq!(result.status, OptimizationStatus::NumericalError);
        assert!(result.history.is_empty());
    }
}

/// Record retention keeps the result of a constrained sweep whose probes are far shorter than the step.
///
/// SLP on min x in [0, 1] from 0.1 with the inequality residual -1, `gradient_step = 1e308`, one
/// iteration, and a progress callback that stops the run. Both probes clip to the bounds, so the
/// applied offsets are about 1e-309 in units of the requested step, and the gradient is 1. Runs
/// with and without `retain_derivative_records` return the same status, point, and iteration count.
/// The retained gradient record reports its stencil as ill-conditioned. Regression: the record
/// formed derivative weights in units of the requested step, and their overflow aborted the run
/// with a `Numerical` error only when records were kept.
#[test]
fn record_retention_keeps_the_result_of_a_far_clipped_constrained_sweep() {
    let bounds = PointBounds::new(array![0.0], array![1.0]).unwrap();
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0]);
    let mut residuals = |_: ArrayView1<'_, f64>| ConstraintResiduals::new(array![-1.0], array![]);
    let mut constraints = NonlinearConstraints::new(
        &mut residuals,
        ConstraintTolerances::uniform(1, 0, 1e-6).unwrap(),
    )
    .unwrap();
    let mut results = Vec::new();
    for retain in [false, true] {
        let options = SequentialOptions {
            common: ConstrainedOptions {
                gradient_step: 1e308,
                max_iterations: 1,
                retain_derivative_records: retain,
                ..Default::default()
            },
            ..Default::default()
        };
        let mut stop = |_: &ConstrainedIteration| true;
        results.push(
            sequential_linear_programming(
                &mut objective,
                array![0.1].view(),
                &bounds,
                &mut constraints,
                &options,
                Some(&mut stop),
            )
            .unwrap(),
        );
    }
    let (plain, retained) = (&results[0], &results[1]);
    assert_eq!(plain.status, OptimizationStatus::Stopped);
    assert_eq!(retained.status, plain.status);
    assert_eq!(retained.point, plain.point);
    assert_eq!(retained.history.len(), 1);
    assert_eq!(plain.history.len(), 1);
    let record = retained.history[0].gradient_record.as_ref().unwrap();
    assert_close(record.jacobian.iter().copied(), &[1.0], 1e-12, 0.0);
    assert!(record.ill_conditioned);
}
