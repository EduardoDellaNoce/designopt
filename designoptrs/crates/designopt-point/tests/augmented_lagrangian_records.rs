//! Protect the start-of-iteration evidence that augmented-Lagrangian outer records keep.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::PointBounds;
use designopt_point::constrained::{
    AugmentedLagrangianOptions, ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
    augmented_lagrangian,
};
use ndarray::{ArrayView1, array};

/// Return the largest absolute entry, or zero for an empty iterator.
fn max_abs(values: impl Iterator<Item = f64>) -> f64 {
    values.map(f64::abs).fold(0.0, f64::max)
}

/// Each augmented-Lagrangian record keeps the start design, start multipliers, and progress measure that explain the next penalty.
#[test]
fn augmented_lagrangian_records_explain_each_penalty_decision() -> Result<()> {
    let bounds = PointBounds::new(array![-3.0, -3.0], array![3.0, 3.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok((x[0] - 2.0).powi(2) + (x[1] - 1.0).powi(2));
    let mut residuals = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![x[0] - 0.2], array![x[0] + x[1] - 1.0])
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 1, 1e-6)?)?;
    let mut options = AugmentedLagrangianOptions::default();
    options.common.retain_history = true;
    let initial = array![0.0, 0.0];
    let result = augmented_lagrangian(
        &mut objective,
        initial.view(),
        &bounds,
        &mut constraints,
        &options,
        None,
    )?;
    let history = &result.history;
    assert!(history.len() >= 2, "{result:#?}");
    // The progress measure before record 1 is `+inf`, so record 1 never raises the penalty.
    let mut previous_measure = f64::INFINITY;
    for (index, record) in history.iter().enumerate() {
        assert_eq!(record.iteration, index + 1);
        let evidence = record
            .augmented_lagrangian
            .as_ref()
            .expect("augmented-Lagrangian record evidence");
        let penalty = record.penalty_parameter;
        let start = &evidence.starting_inequality_multipliers;
        let c = &record.constraints.inequality;
        let h = &record.constraints.equality;
        let expected = max_abs(h.iter().copied()).max(max_abs(
            c.iter()
                .zip(start.iter())
                .map(|(&value, &multiplier)| value.max(-multiplier / penalty)),
        ));
        // The solver forms the inequality term as `|(max(lambda + p c, 0) - lambda) / p|`.
        // This term cancels when `lambda >> p |c|`, so the tolerance is absolute and scales with `lambda / p`.
        let largest_start = start.iter().copied().fold(0.0, f64::max);
        let tolerance = 8.0
            * f64::EPSILON
            * (1.0
                + max_abs(c.iter().copied())
                + max_abs(h.iter().copied())
                + largest_start / penalty);
        assert!(
            (evidence.progress_measure - expected).abs() <= tolerance,
            "record {}: {} != {expected}",
            record.iteration,
            evidence.progress_measure
        );
        if index == 0 {
            assert_eq!(evidence.starting_point, initial);
            assert!(start.iter().all(|&value| value == 0.0));
            assert!(
                evidence
                    .starting_equality_multipliers
                    .iter()
                    .all(|&value| value == 0.0)
            );
        } else {
            let before = &history[index - 1];
            assert_eq!(evidence.starting_point, before.point);
            assert_eq!(*start, before.inequality_multipliers);
            assert_eq!(
                evidence.starting_equality_multipliers,
                before.equality_multipliers
            );
        }
        if let Some(next) = history.get(index + 1) {
            let expected_penalty =
                if evidence.progress_measure > options.required_progress * previous_measure {
                    (penalty * options.penalty_growth).min(options.maximum_penalty)
                } else {
                    penalty
                };
            assert_eq!(
                next.penalty_parameter, expected_penalty,
                "penalty after record {}",
                record.iteration
            );
        }
        previous_measure = evidence.progress_measure;
    }
    Ok(())
}
