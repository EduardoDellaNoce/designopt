//! Protect the optional line-search policies and the reuse of sampled line values.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;

use designopt_core::{DesignOptError, Result};
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints, PenaltyFunction,
};
use designopt_point::gradient_methods::{GradientCallbacks, LocalOptions, steepest_descent};
use designopt_point::line_search::{
    BacktrackingOptions, GoldenSectionOptions, LineSearchPhase, ScalarLineSearchResult,
    backtracking_search, backtracking_search_with_evaluator, golden_section_search,
    golden_section_search_with_evaluator,
};
use designopt_point::merit::logarithmic_barrier;
use designopt_point::{
    EvaluationOptions, LimitedMemoryBfgsOptions, LineSearchIteration, ObjectiveEvaluator,
    OptimizationStatus, PointBounds, limited_memory_bfgs,
};
use ndarray::{ArrayView1, array};

/// Assert that two optional trial records hold the same evidence, field by field and bit for bit.
fn assert_same_trial(
    actual: &Option<LineSearchIteration>,
    expected: &Option<LineSearchIteration>,
    label: &str,
) {
    match (actual, expected) {
        (None, None) => {}
        (Some(a), Some(b)) => {
            assert_eq!(a.iteration, b.iteration, "{label}");
            assert_eq!(a.phase, b.phase, "{label}");
            assert_eq!(a.step_size.to_bits(), b.step_size.to_bits(), "{label}");
            assert_eq!(a.point, b.point, "{label}");
            assert_eq!(a.objective_value, b.objective_value, "{label}");
            assert_eq!(a.working_interval, b.working_interval, "{label}");
        }
        _ => panic!("{label}: {actual:?} != {expected:?}"),
    }
}

/// Run one standalone line-search case of the retention test with the given history switch.
fn retention_case(case: usize, retain_history: bool) -> Result<ScalarLineSearchResult> {
    let mut quadratic = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
    let mut flat = |_: ArrayView1<'_, f64>| Ok(1.0);
    let golden = GoldenSectionOptions {
        retain_history,
        ..Default::default()
    };
    let backtracking = BacktrackingOptions {
        retain_history,
        ..Default::default()
    };
    let start = array![0.0];
    let forward = array![1.0];
    match case {
        0 => golden_section_search(
            &mut quadratic,
            start.view(),
            forward.view(),
            3.0,
            None,
            &golden,
            None,
        ),
        1 => backtracking_search(
            &mut quadratic,
            start.view(),
            forward.view(),
            3.0,
            None,
            None,
            &backtracking,
            None,
        ),
        2 => golden_section_search(
            &mut flat,
            start.view(),
            forward.view(),
            3.0,
            None,
            &golden,
            None,
        ),
        3 => backtracking_search(
            &mut quadratic,
            start.view(),
            forward.view(),
            3.0,
            None,
            Some(-100.0),
            &BacktrackingOptions {
                max_iterations: 1,
                ..backtracking
            },
            None,
        ),
        4 => backtracking_search(
            &mut quadratic,
            start.view(),
            array![-1.0].view(),
            3.0,
            None,
            None,
            &backtracking,
            None,
        ),
        _ => golden_section_search(
            &mut quadratic,
            start.view(),
            forward.view(),
            0.0,
            None,
            &golden,
            None,
        ),
    }
}

/// Protect against a golden-section search that calls the objective again at a sampled step.
/// A decreasing line ends at its maximum step, which the bracketing already sampled.
#[test]
fn golden_section_does_not_evaluate_a_sampled_step_twice() -> Result<()> {
    let steps = RefCell::new(Vec::new());
    let mut decreasing = |x: ArrayView1<'_, f64>| {
        steps.borrow_mut().push(x[0]);
        Ok(-x[0])
    };
    let result = golden_section_search(
        &mut decreasing,
        array![0.0].view(),
        array![1.0].view(),
        3.0,
        None,
        &GoldenSectionOptions::default(),
        Some(0.0),
    )?;
    assert!(result.converged);
    assert_eq!(result.step_size, 3.0);
    assert_eq!(result.objective_value, Some(-3.0));
    let steps = steps.into_inner();
    assert_eq!(result.n_evaluations, steps.len());
    for (index, step) in steps.iter().enumerate() {
        assert!(!steps[..index].contains(step), "{steps:?}");
    }
    let last = result.history.last().expect("final record");
    assert_eq!(last.phase.as_str(), "quadratic_interpolation");
    assert_eq!(last.objective_value, Some(-3.0));
    assert_eq!(result.last_trial_step, 3.0);
    Ok(())
}

/// Protect against three-point sectioning that loses the bracketed minimum.
#[test]
fn bracket_middle_sectioning_finds_the_bracketed_minimum() -> Result<()> {
    for target in [0.3, 2.0, 4.6] {
        let mut quadratic = |x: ArrayView1<'_, f64>| Ok((x[0] - target).powi(2) + 0.5 * x[0]);
        let result = golden_section_search(
            &mut quadratic,
            array![0.0].view(),
            array![1.0].view(),
            5.0,
            None,
            &GoldenSectionOptions {
                reuse_bracket_middle: true,
                ..Default::default()
            },
            None,
        )?;
        // The minimizer of (x - target)^2 + 0.5 x is target - 0.25, and the final parabola is exact.
        assert!(result.converged, "{target}");
        assert!(
            (result.step_size - (target - 0.25)).abs() < 1e-8,
            "{target}: {}",
            result.step_size
        );
    }
    Ok(())
}

/// Protect against a line slope estimate that still differences the full gradient.
#[test]
fn line_slope_estimate_uses_two_probes_along_the_direction() -> Result<()> {
    let calls = RefCell::new(0);
    let mut objective = |x: ArrayView1<'_, f64>| {
        *calls.borrow_mut() += 1;
        Ok(x.iter()
            .enumerate()
            .map(|(i, v)| (i as f64 + 1.0) * v * v)
            .sum::<f64>())
    };
    let start = array![1.0, -1.0, 0.5, 2.0, -0.5];
    let direction = -&array![2.0, -4.0, 3.0, 16.0, -5.0];
    let value = 1.0 + 2.0 + 0.75 + 16.0 + 1.25;
    let result = backtracking_search(
        &mut objective,
        start.view(),
        direction.view(),
        f64::INFINITY,
        None,
        None,
        &BacktrackingOptions {
            line_slope_estimate: true,
            ..Default::default()
        },
        Some(value),
    )?;
    assert!(result.converged);
    let trials = result.history.len() - 1;
    assert_eq!(*calls.borrow(), 2 + trials);
    assert_eq!(result.n_evaluations, 2 + trials);
    Ok(())
}

/// Protect against adaptive first trials that lose convergence or keep the long bracketing.
/// Steps near 5e-5 need many halvings from the fixed first trial 1.
#[test]
fn adaptive_first_trials_save_bracketing_rows_and_still_converge() -> Result<()> {
    let bounds = PointBounds::unbounded(2)?;
    let mut rows = Vec::new();
    for adaptive in [false, true] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(1e4 * (x[0] * x[0] + 2.0 * x[1] * x[1]));
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2e4 * x[0], 4e4 * x[1]]);
        let result = steepest_descent(
            &mut objective,
            array![1.0, 1.0].view(),
            &bounds,
            &LocalOptions {
                adaptive_initial_step: adaptive,
                objective_tolerance: 0.0,
                max_iterations: 500,
                ..Default::default()
            },
            GradientCallbacks {
                gradient: Some(&mut gradient),
                ..Default::default()
            },
        )?;
        assert_eq!(result.status, OptimizationStatus::Converged, "{adaptive}");
        rows.push(result.counts.objective);
    }
    assert!(rows[1] < rows[0], "{rows:?}");

    let mut lbfgs_rows = Vec::new();
    for adaptive in [false, true] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(1e4 * (x[0] * x[0] + 2.0 * x[1] * x[1]));
        let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2e4 * x[0], 4e4 * x[1]]);
        let result = limited_memory_bfgs(
            &mut objective,
            array![1.0, 1.0].view(),
            &bounds,
            &LimitedMemoryBfgsOptions {
                adaptive_initial_step: adaptive,
                ..Default::default()
            },
            Some(&mut gradient),
            None,
        )?;
        assert!(result.success, "{adaptive}: {:?}", result.status);
        lbfgs_rows.push(result.counts.objective);
    }
    assert!(lbfgs_rows[1] < lbfgs_rows[0], "{lbfgs_rows:?}");
    Ok(())
}

/// The history switch changes only the records; decisions, counts, and trial evidence stay.
///
/// Fixtures on `(x - 1)^2` from `0` along `+1` with maximum step `3`: golden section and backtracking
/// (without a directional derivative: start, two central probes, one trial, so 4 calls) both accept
/// step `1`. Rejected cases: golden section on the flat objective `1` (last rejected trial: the
/// quadratic-interpolation record); backtracking with slope `-100` and one trial (the trial at step `1`
/// has value `0`, above the Armijo threshold `-29`); backtracking along `-1` (no descent, no trial, no
/// trial records); a zero-length golden line (the start record at step `0`). Each case runs with and
/// without retained history. Steps, flags, counts, and trial records compare bit for bit. With history,
/// the decisive trial is the last record.
///
/// Regression: retention changes decisions, counts, or evidence, or the trial evidence exists only in
/// retained records.
#[test]
fn line_search_history_switch_keeps_step_counts_and_trials() -> Result<()> {
    for case in 0..6 {
        let retained = retention_case(case, true)?;
        let plain = retention_case(case, false)?;
        let label = format!("case {case}");
        assert!(plain.history.is_empty(), "{label}");
        assert!(!retained.history.is_empty(), "{label}");
        assert_eq!(
            retained.step_size.to_bits(),
            plain.step_size.to_bits(),
            "{label}"
        );
        assert_eq!(retained.converged, plain.converged, "{label}");
        assert_eq!(retained.n_evaluations, plain.n_evaluations, "{label}");
        assert_same_trial(&retained.accepted_trial, &plain.accepted_trial, &label);
        assert_same_trial(
            &retained.last_rejected_trial,
            &plain.last_rejected_trial,
            &label,
        );
        assert!(retained.accepted_evaluation.is_none() && plain.accepted_evaluation.is_none());
        let decisive = if retained.converged {
            &retained.accepted_trial
        } else {
            &retained.last_rejected_trial
        };
        match case {
            0 | 1 => {
                assert!(retained.converged, "{label}");
                assert!((retained.step_size - 1.0).abs() <= 1e-6, "{label}");
                assert!(retained.last_rejected_trial.is_none(), "{label}");
                assert_same_trial(decisive, &retained.history.last().cloned(), &label);
                let expected_phase = if case == 0 {
                    LineSearchPhase::QuadraticInterpolation
                } else {
                    LineSearchPhase::Backtracking
                };
                assert_eq!(decisive.as_ref().unwrap().phase, expected_phase, "{label}");
                if case == 1 {
                    assert_eq!(retained.n_evaluations, 4, "{label}");
                }
            }
            2 => {
                assert!(!retained.converged && retained.accepted_trial.is_none());
                let rejected = decisive.as_ref().expect("rejected golden trial");
                assert_eq!(rejected.phase, LineSearchPhase::QuadraticInterpolation);
                assert_same_trial(decisive, &retained.history.last().cloned(), &label);
            }
            3 => {
                let rejected = decisive.as_ref().expect("rejected Armijo trial");
                assert_eq!(rejected.step_size, 1.0, "{label}");
                assert_eq!(rejected.objective_value, Some(0.0), "{label}");
                assert_eq!(retained.n_evaluations, 2, "{label}");
            }
            4 => {
                assert!(
                    retained.accepted_trial.is_none() && retained.last_rejected_trial.is_none()
                );
            }
            _ => {
                let start = decisive.as_ref().expect("zero-length start record");
                assert_eq!(start.phase, LineSearchPhase::ZeroLength, "{label}");
                assert_eq!(start.step_size, 0.0, "{label}");
                assert_eq!(start.point, array![0.0], "{label}");
            }
        }
    }
    Ok(())
}

/// An evaluator search returns the decomposition record of its accepted design.
///
/// Fixture: `(x - 1)^2` with the inactive inequality `x - 3 <= 0` (tolerance `1e-6`) and the default
/// policy, from `0` along `+1` with maximum step `2`. Golden section and backtracking accept a step near
/// `1`; the record holds the accepted point, the merit of the accepted trial, and the inequality
/// `x - 3` within `1e-12`. The evaluator calls the constraints once per objective row, and the search
/// counts equal the evaluator rows. Backtracking needs 4 calls. Barrier fixture: `x - 0.5 <= 0` with
/// `penalty_constant = 0.5` and the logarithmic barrier; the first golden trials meet `+inf` merits, which
/// stay `+inf` in the records, the search still accepts a step in `(0, 0.5)`, and its record has a finite
/// merit. A central probe across the barrier boundary (backtracking from `0.5 - 1e-12` along `-1`) is an
/// `Evaluation` error.
///
/// Regression: no accepted response record, a record of another design, an infinite trial merit that
/// ends an evaluator search with an error, or a probe at an infinite merit that gives a finite slope.
#[test]
fn evaluator_search_keeps_the_accepted_evaluation() -> Result<()> {
    for backtracking in [false, true] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 3.0], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let mut evaluator = ObjectiveEvaluator::new(
            &mut objective,
            Some(&mut constraints),
            EvaluationOptions::default(),
        )?;
        let result = if backtracking {
            backtracking_search_with_evaluator(
                &mut evaluator,
                array![0.0].view(),
                array![1.0].view(),
                2.0,
                None,
                None,
                &BacktrackingOptions::default(),
                None,
            )?
        } else {
            golden_section_search_with_evaluator(
                &mut evaluator,
                array![0.0].view(),
                array![1.0].view(),
                2.0,
                None,
                &GoldenSectionOptions::default(),
                None,
            )?
        };
        assert!(result.converged, "{backtracking}: {result:?}");
        let trial = result.accepted_trial.as_ref().expect("accepted trial");
        let record = result
            .accepted_evaluation
            .as_ref()
            .expect("accepted record");
        assert_eq!(record.point, trial.point);
        assert_eq!(record.point, result.point);
        assert_eq!(Some(record.objective), trial.objective_value);
        let inequality = record.constraints.as_ref().expect("residuals").inequality[0];
        assert!((inequality - (record.point[0] - 3.0)).abs() <= 1e-12);
        assert!((record.point[0] - 1.0).abs() <= 1e-6, "{record:?}");
        let counts = evaluator.counts();
        assert_eq!(counts.constraints, counts.objective);
        assert_eq!(result.n_evaluations, counts.objective);
        if backtracking {
            assert_eq!(result.n_evaluations, 4);
        }
    }

    let barrier = || EvaluationOptions {
        penalty_constant: 0.5,
        inequality_barrier: Some(PenaltyFunction::new(logarithmic_barrier)),
        ..Default::default()
    };
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut evaluator = ObjectiveEvaluator::new(&mut objective, Some(&mut constraints), barrier())?;
    let result = golden_section_search_with_evaluator(
        &mut evaluator,
        array![0.0].view(),
        array![1.0].view(),
        2.0,
        None,
        &GoldenSectionOptions::default(),
        None,
    )?;
    assert!(result.converged, "{result:?}");
    assert!(
        result.step_size > 0.0 && result.step_size < 0.5,
        "{result:?}"
    );
    let record = result.accepted_evaluation.expect("accepted barrier record");
    assert!(record.objective.is_finite() && record.barrier.is_finite());
    assert!(
        result
            .history
            .iter()
            .any(|sample| sample.objective_value == Some(f64::INFINITY)),
        "{:?}",
        result.history
    );

    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 1.0).powi(2));
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
    let mut evaluator = ObjectiveEvaluator::new(&mut objective, Some(&mut constraints), barrier())?;
    let probe = backtracking_search_with_evaluator(
        &mut evaluator,
        array![0.5 - 1e-12].view(),
        array![-1.0].view(),
        2.0,
        None,
        None,
        &BacktrackingOptions::default(),
        None,
    );
    assert!(
        matches!(probe, Err(DesignOptError::Evaluation(_))),
        "{probe:?}"
    );
    Ok(())
}

/// A rejected trial merit fails the acceptance test of an evaluator search at any objective magnitude.
///
/// Fixture: `f(x) = 1e120 - 1e119 x` with `x - 0.5 <= 0` (tolerance `1e-6`), `penalty_constant = 0.5`,
/// and the logarithmic barrier, from `0` along `+1` with maximum step `1`. The merit is `+inf` at
/// `x >= 0.5` and above `9.5e119` inside. Backtracking gets the directional derivative `-1e119`. Both
/// searches reject the trials at `x >= 0.5`, which keep the merit `+inf` in their records, and accept a
/// step below `0.5` with a finite merit: the DesignOptPy steps `0.707^2 = 0.499849` (backtracking) and
/// `0.4827790731256835` (golden section), within `1e-12`.
///
/// Regression: a finite stand-in for a rejected merit that ranks below a larger finite objective, so a
/// search accepts a design outside the barrier interior.
#[test]
fn rejected_trial_merits_fail_acceptance_at_any_objective_magnitude() -> Result<()> {
    for backtracking in [false, true] {
        let mut objective = |x: ArrayView1<'_, f64>| Ok(1e120 - 1e119 * x[0]);
        let mut residuals =
            |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![x[0] - 0.5], array![]);
        let mut constraints =
            NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 1e-6)?)?;
        let barrier = EvaluationOptions {
            penalty_constant: 0.5,
            inequality_barrier: Some(PenaltyFunction::new(logarithmic_barrier)),
            ..Default::default()
        };
        let mut evaluator =
            ObjectiveEvaluator::new(&mut objective, Some(&mut constraints), barrier)?;
        let result = if backtracking {
            backtracking_search_with_evaluator(
                &mut evaluator,
                array![0.0].view(),
                array![1.0].view(),
                1.0,
                None,
                Some(-1e119),
                &BacktrackingOptions::default(),
                None,
            )?
        } else {
            golden_section_search_with_evaluator(
                &mut evaluator,
                array![0.0].view(),
                array![1.0].view(),
                1.0,
                None,
                &GoldenSectionOptions::default(),
                None,
            )?
        };
        let (label, expected) = if backtracking {
            ("backtracking", 0.707 * 0.707)
        } else {
            ("golden", 0.482_779_073_125_683_5)
        };
        assert!(result.converged, "{label}: {result:?}");
        assert!(
            (result.step_size - expected).abs() <= 1e-12,
            "{label}: {result:?}"
        );
        let trial = result.accepted_trial.as_ref().expect("accepted trial");
        let merit = trial.objective_value.expect("accepted merit");
        assert!(merit.is_finite() && merit < 1e120, "{label}: {merit}");
        let record = result
            .accepted_evaluation
            .as_ref()
            .expect("accepted record");
        assert_eq!(record.objective, merit, "{label}");
        for sample in &result.history {
            if sample.point[0] >= 0.5 {
                assert_eq!(sample.objective_value, Some(f64::INFINITY), "{label}");
            }
        }
        assert!(
            result.history.iter().any(|sample| sample.point[0] >= 0.5),
            "{label}: {:?}",
            result.history
        );
    }
    Ok(())
}
