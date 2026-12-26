//! Check multi-fidelity promotions, selection and budget limits.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::successive_halving::{
    SuccessiveHalvingBrackets, SuccessiveHalvingIteration, SuccessiveHalvingOptions,
    successive_halving,
};
use designopt_point::{EvaluationBudget, MultiFidelityProblem, OptimizationStatus, PointBounds};
use ndarray::{Array1, ArrayView2, Axis, array};
use num_bigint::BigUint;
use serde_json::Value;

/// A fixed coordinate makes the schedule and full promotion charges independent of sampling.
#[test]
fn successive_halving_matches_reference_vector() -> Result<()> {
    let vector: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G134-successive-halving.json"
    ))
    .unwrap();
    for case in vector["cases"].as_array().unwrap() {
        let mut objective = |x: ArrayView2<'_, f64>, resource: f64| Ok(&x.column(0) + resource);
        let mut problem = MultiFidelityProblem::new(
            &mut objective,
            PointBounds::new(array![2.], array![2.])?,
            1.,
            9.,
            Default::default(),
            case["resource_budget"].as_f64(),
        )?;
        let options = SuccessiveHalvingOptions {
            brackets: SuccessiveHalvingBrackets::from_name(case["brackets"].as_str().unwrap())
                .unwrap(),
            ..Default::default()
        };
        let result = successive_halving(&mut problem, &options, None)?;
        assert_eq!(result.status.as_str(), case["status"]);
        assert_eq!(result.solver_status, result.status);
        assert!(!result.success);
        assert_eq!(
            result.budget_exhausted,
            result.status == OptimizationStatus::MaxEvaluations
        );
        assert_eq!(result.counts.objective, case["objective"]);
        assert_eq!(result.counts.resource, case["resource"]);
        let expected = case["rungs"].as_array().unwrap();
        assert_eq!(result.rungs.len(), expected.len());
        assert_eq!(result.counts.objective_batches, expected.len());
        for (rung, stage) in result.rungs.iter().zip(expected) {
            assert_eq!(rung.bracket, stage["bracket"]);
            assert_eq!(rung.rung, stage["rung"]);
            assert_eq!(
                rung.planned_size,
                BigUint::from(stage["planned_size"].as_u64().unwrap())
            );
            assert_eq!(rung.designs.nrows(), stage["rows"]);
            assert_eq!(rung.resource, stage["resource"]);
            assert_eq!(
                rung.values,
                Array1::from_elem(rung.designs.nrows(), 2. + rung.resource)
            );
        }
    }
    Ok(())
}

/// A partial promotion keeps the best affordable rows without marking a completed rung.
#[test]
fn partial_promotion_selects_at_the_highest_resource_but_withholds_target_value() -> Result<()> {
    let mut objective = |x: ArrayView2<'_, f64>, r: f64| Ok(x.column(0).mapv(|v| v * v + r));
    let mut problem = MultiFidelityProblem::new(
        &mut objective,
        PointBounds::new(array![-1.], array![1.])?,
        1.,
        9.,
        Default::default(),
        Some(16.),
    )?;
    let options = SuccessiveHalvingOptions {
        seed: 8,
        ..Default::default()
    };
    let mut callbacks = Vec::new();
    let mut observe = |rung: &SuccessiveHalvingIteration| {
        callbacks.push(rung.iteration);
        false
    };
    let result = successive_halving(&mut problem, &options, Some(&mut observe))?;
    let first = &result.rungs[0];
    let partial = &result.rungs[1];
    let mut rank: Vec<_> = (0..first.values.len()).collect();
    rank.sort_by(|&a, &b| first.values[a].total_cmp(&first.values[b]));
    assert_eq!(partial.designs, first.designs.select(Axis(0), &rank[..2]));
    assert_eq!(partial.planned_size, BigUint::from(3u8));
    assert_eq!(result.point, partial.point);
    assert_eq!(result.objective_value, None);
    assert_eq!(result.initial_objective_value, None);
    assert_eq!(result.counts, partial.counts);
    assert_eq!((result.counts.objective, result.counts.resource), (11, 15.));
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(result.n_iterations, 1);
    assert_eq!(result.history.len(), 1);
    assert_eq!(callbacks, [1]);
    let replay = successive_halving(&mut problem, &options, None)?;
    assert_eq!(replay.rungs[0].designs, first.designs);
    Ok(())
}

/// A partial full-resource sample can improve on earlier finalists.
#[test]
fn partial_final_bracket_can_supply_the_best_target() -> Result<()> {
    let mut objective = |x: ArrayView2<'_, f64>, r: f64| {
        let value = if r < 9. {
            -1.
        } else if x.nrows() == 1 {
            2.
        } else {
            1.
        };
        Ok(Array1::from_elem(x.nrows(), value))
    };
    let mut problem = MultiFidelityProblem::new(
        &mut objective,
        PointBounds::new(array![0.], array![1.])?,
        1.,
        9.,
        EvaluationBudget { total: Some(21) },
        None,
    )?;
    let options = SuccessiveHalvingOptions {
        history_stride: 2,
        history_limit: Some(2),
        ..Default::default()
    };
    let result = successive_halving(&mut problem, &options, None)?;
    let last = result.rungs.last().unwrap();
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(result.n_iterations, 5);
    assert_eq!(result.rungs.len(), 6);
    assert_eq!(last.designs.nrows(), 2);
    assert_eq!(result.point, last.point);
    assert_eq!(result.objective_value, Some(1.));
    assert_eq!(
        result
            .history
            .iter()
            .map(|r| r.iteration)
            .collect::<Vec<_>>(),
        [4, 5]
    );
    Ok(())
}

/// A custom sample shortens the bracket, and a callback stop wins an exact budget tie.
#[test]
fn single_bracket_keeps_input_order_for_ties() -> Result<()> {
    let mut objective = |x: ArrayView2<'_, f64>, _: f64| Ok(Array1::zeros(x.nrows()));
    let mut problem = MultiFidelityProblem::new(
        &mut objective,
        PointBounds::new(array![0.], array![1.])?,
        1.,
        10.,
        Default::default(),
        None,
    )?;
    let options = SuccessiveHalvingOptions {
        brackets: SuccessiveHalvingBrackets::Single,
        reduction_factor: 2,
        n_designs: Some(5),
        max_evaluations: Some(8),
        ..Default::default()
    };
    let result = successive_halving(&mut problem, &options, Some(&mut |r| r.iteration == 3))?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert!(!result.success && !result.budget_exhausted);
    let rungs = result.rungs;
    assert_eq!(
        rungs.iter().map(|r| r.resource).collect::<Vec<_>>(),
        [2.5, 5., 10.]
    );
    assert_eq!(rungs[1].designs, rungs[0].designs.select(Axis(0), &[0, 1]));
    assert_eq!(rungs[2].designs, rungs[0].designs.select(Axis(0), &[0]));
    Ok(())
}

/// A rounded total can equal a limit even when the exact charges stay below it.
#[test]
fn exact_limits_override_completion_and_row_limits_override_rung_limits() -> Result<()> {
    let mut objective = |x: ArrayView2<'_, f64>, r: f64| Ok(&x.column(0) + r);
    let mut problem = MultiFidelityProblem::new(
        &mut objective,
        PointBounds::new(array![0.], array![1.])?,
        0.25,
        1.,
        Default::default(),
        Some(2.),
    )?;
    let mut options = SuccessiveHalvingOptions {
        brackets: SuccessiveHalvingBrackets::Single,
        ..Default::default()
    };
    let rounded = successive_halving(&mut problem, &options, None)?;
    assert_eq!(rounded.counts.resource, 2.);
    assert_eq!(rounded.status, OptimizationStatus::EvaluationsCompleted);
    options.max_iterations = Some(2);
    assert_eq!(
        successive_halving(&mut problem, &options, None)?.status,
        OptimizationStatus::MaxIterations
    );
    options.max_evaluations = Some(4);
    assert_eq!(
        successive_halving(&mut problem, &options, None)?.status,
        OptimizationStatus::MaxEvaluations
    );
    options.max_iterations = Some(0);
    let empty = successive_halving(&mut problem, &options, None)?;
    assert_eq!(empty.status, OptimizationStatus::MaxIterations);
    assert_eq!(empty.point, array![0.5]);
    assert_eq!(empty.feasible, None);
    assert!(empty.initial_rng_state.is_none());
    Ok(())
}

/// An overflowing resource ratio still gives an exact schedule before the row cap applies.
#[test]
fn extreme_ratio_samples_only_the_affordable_prefix() -> Result<()> {
    let mut objective = |x: ArrayView2<'_, f64>, _: f64| Ok(x.column(0).to_owned());
    let mut problem = MultiFidelityProblem::new(
        &mut objective,
        PointBounds::new(array![-f64::MAX], array![f64::MAX])?,
        f64::from_bits(1),
        2_f64.powi(1023),
        Default::default(),
        None,
    )?;
    let mut options = SuccessiveHalvingOptions {
        reduction_factor: 2,
        max_evaluations: Some(1),
        ..Default::default()
    };
    let result = successive_halving(&mut problem, &options, None)?;
    assert_eq!(result.status, OptimizationStatus::MaxEvaluations);
    assert_eq!(result.counts.objective, 1);
    assert_eq!(result.counts.resource, problem.min_resource());
    let planned = BigUint::from(2u8).pow(2097);
    assert_eq!(result.rungs[0].planned_size, planned);
    assert_eq!(
        serde_json::to_value(&result.rungs[0]).unwrap()["planned_size"],
        planned.to_string()
    );
    options.max_evaluations = None;
    let error = successive_halving(&mut problem, &options, None).unwrap_err();
    assert!(error.to_string().contains("max_evaluations"));
    Ok(())
}

/// Hyperband sets its own sample sizes, and each promotion must reduce the bracket.
#[test]
fn invalid_schedule_names_the_option() {
    let custom = SuccessiveHalvingOptions {
        n_designs: Some(5),
        ..Default::default()
    };
    assert!(
        custom
            .validate()
            .unwrap_err()
            .to_string()
            .contains("n_designs")
    );
    let constant = SuccessiveHalvingOptions {
        reduction_factor: 1,
        ..Default::default()
    };
    assert!(
        constant
            .validate()
            .unwrap_err()
            .to_string()
            .contains("reduction_factor")
    );
}
