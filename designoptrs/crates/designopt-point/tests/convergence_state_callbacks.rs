//! Protect the state that custom convergence callbacks receive: both designs, both objectives, and the tolerance.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::constrained::{
    ConstrainedCallbacks, ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
    SequentialOptions, sequential_linear_programming_with_callbacks,
};
use designopt_point::gradient_methods::{GradientCallbacks, LocalOptions, steepest_descent};
use designopt_point::{ConvergenceState, OptimizationStatus, PointBounds};
use ndarray::{Array1, ArrayView1, array};

/// Keep an owned copy of one observed `ConvergenceState` and the decision of the displacement rule.
struct Observed {
    iteration: usize,
    point: Array1<f64>,
    starting_point: Array1<f64>,
    objective_value: f64,
    starting_objective_value: f64,
    tolerance: f64,
    constraints: Option<ConstraintResiduals>,
    stop: bool,
}

/// Record one state and return the displacement decision `max|point - starting_point| <= 1e-6`.
fn observe(states: &mut Vec<Observed>, state: &ConvergenceState<'_>) -> bool {
    let stop = (&state.point - &state.starting_point)
        .iter()
        .all(|d| d.abs() <= 1e-6);
    states.push(Observed {
        iteration: state.iteration,
        point: state.point.to_owned(),
        starting_point: state.starting_point.to_owned(),
        objective_value: state.objective_value,
        starting_objective_value: state.starting_objective_value,
        tolerance: state.tolerance,
        constraints: state.constraints.cloned(),
        stop,
    });
    stop
}

/// Custom convergence callbacks receive the designs and objectives that each iteration used.
///
/// Steepest descent minimizes `(x1 - 1)^2 + 4 (x2 + 0.5)^2` on `[-3, 3]^2` from `[2, 2]`. SLP minimizes
/// `(x1 - 1)^2 + (x2 - 1)^2` with `x1 + x2 - 1 <= 0` on `[-2, 2]^2` from `[0, 0]`. The rule records each state and
/// requests a stop when the displacement is at most `1e-6`. For each state, `point` and `objective_value` equal the
/// retained record of the same iteration, `starting_point` and `starting_objective_value` equal the previous record (the
/// initial design for iteration 1), `tolerance` equals `objective_tolerance`, and `constraints` is `None` for steepest
/// descent and the record's residuals for SLP. Steepest descent ends at the first state with a stop request; SLP ends at
/// the first such state with a feasible design, unless its own rules end the run earlier.
///
/// Regression: the rule cannot see the designs, or it sees designs that are not the ones the iteration used.
#[test]
fn convergence_callbacks_receive_consecutive_designs() -> Result<()> {
    // Steepest descent.
    let mut states = Vec::new();
    let mut rule = |state: &ConvergenceState<'_>| observe(&mut states, state);
    let mut objective =
        |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2) + 4.0 * (x[1] + 0.5).powi(2));
    let options = LocalOptions::default();
    let start = array![2.0, 2.0];
    let result = steepest_descent(
        &mut objective,
        start.view(),
        &PointBounds::new(array![-3.0, -3.0], array![3.0, 3.0])?,
        &options,
        GradientCallbacks {
            convergence: Some(&mut rule),
            ..Default::default()
        },
    )?;
    assert!(!states.is_empty(), "{result:#?}");
    let initial_value = result.initial_objective_value.expect("initial objective");
    for state in &states {
        let record = result
            .history
            .iter()
            .find(|record| record.iteration == state.iteration)
            .expect("a retained record of the same iteration");
        assert_eq!(state.point, record.point);
        assert_eq!(state.objective_value, record.objective_value);
        let previous = result
            .history
            .iter()
            .find(|record| record.iteration + 1 == state.iteration);
        let (point, value) = previous.map_or((&start, initial_value), |record| {
            (&record.point, record.objective_value)
        });
        assert_eq!(&state.starting_point, point);
        assert_eq!(state.starting_objective_value, value);
        assert_eq!(state.tolerance, options.objective_tolerance);
        assert!(state.constraints.is_none());
    }
    if let Some(first) = states.iter().find(|state| state.stop) {
        assert_eq!(result.n_iterations, first.iteration, "{result:#?}");
        assert!(matches!(
            result.status,
            OptimizationStatus::Converged | OptimizationStatus::Stalled
        ));
    } else {
        assert_ne!(result.status, OptimizationStatus::Stalled);
    }

    // Sequential linear programming.
    let mut states = Vec::new();
    let mut rule = |state: &ConvergenceState<'_>| observe(&mut states, state);
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2) + (x[1] - 1.0).powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] + x[1] - 1.0], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let options = SequentialOptions::default();
    let start = array![0.0, 0.0];
    let result = sequential_linear_programming_with_callbacks(
        &mut objective,
        start.view(),
        &PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0])?,
        &mut constraints,
        &options,
        &mut ConstrainedCallbacks {
            convergence: Some(&mut rule),
            ..Default::default()
        },
        None,
    )?;
    assert!(!states.is_empty(), "{result:#?}");
    let initial_value = result.initial_objective_value.expect("initial objective");
    for state in &states {
        let record = result
            .history
            .iter()
            .find(|record| record.iteration == state.iteration)
            .expect("a retained record of the same iteration");
        assert_eq!(state.point, record.point);
        assert_eq!(state.objective_value, record.objective_value);
        assert_eq!(state.constraints.as_ref(), Some(&record.constraints));
        let previous = result
            .history
            .iter()
            .find(|record| record.iteration + 1 == state.iteration);
        let (point, value) = previous.map_or((&start, initial_value), |record| {
            (&record.point, record.objective_value)
        });
        assert_eq!(&state.starting_point, point);
        assert_eq!(state.starting_objective_value, value);
        assert_eq!(state.tolerance, options.common.objective_tolerance);
    }
    let first = states.iter().find(|state| {
        state.stop
            && state
                .constraints
                .as_ref()
                .is_some_and(|residuals| residuals.inequality.iter().all(|c| *c <= 1e-6))
    });
    if matches!(
        result.status,
        OptimizationStatus::Converged | OptimizationStatus::Stalled
    ) {
        let first = first.expect("a feasible stop request");
        assert_eq!(result.n_iterations, first.iteration, "{result:#?}");
    }
    Ok(())
}
