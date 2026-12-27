//! Check mesh adaptive direct search (MADS) and the progressive barrier.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_point::benchmarks::hock_schittkowski;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::{
    ConstrainedPatternSearchOptions, OptimizationStatus, PatternSearchConstraintHandling,
    PatternSearchOptions, PatternSearchPoll, pattern_search, pattern_search_with_constraints,
};
use ndarray::{Array1, ArrayView1, array};
use serde_json::{Value, json};

fn vector(value: &Value) -> Array1<f64> {
    Array1::from(serde_json::from_value::<Vec<f64>>(value.clone()).unwrap())
}

/// Put both native iteration records in the shared vector format.
fn poll_record<'a>(
    mesh: f64,
    frame: f64,
    h_max: Option<f64>,
    infeasible: Option<&Array1<f64>>,
    trials: impl Iterator<Item = (&'a Array1<f64>, bool)>,
) -> Value {
    let (points, accepted): (Vec<_>, Vec<_>) = trials
        .map(|(point, accept)| (point.to_vec(), accept))
        .unzip();
    let limit = match h_max {
        None => json!({"state":"unavailable"}),
        Some(f64::INFINITY) => json!({"state":"nonfinite","value":"positive_infinity"}),
        Some(h) => json!(h),
    };
    json!({"mesh_size":mesh,"frame_size":frame,"h_max":limit,
        "infeasible_point":infeasible.map_or_else(||json!({"state":"unavailable"}),|point|json!(point.to_vec())),
        "poll_points":points,"accepted":accepted})
}

/// Preserve the deterministic bases, both barrier centers, and the stops that preclude convergence.
#[test]
fn adaptive_polls_match_designoptpy() -> Result<()> {
    let data: Value = serde_json::from_str(include_str!(
        "data/reference-vectors/G089-mesh-adaptive-search.json"
    ))
    .unwrap();
    for case in data["cases"].as_array().unwrap() {
        let start = vector(&case["initial_design"]);
        let bounds = DesignBox::new(vector(&case["lower"]), vector(&case["upper"]))?;
        let options = &case["options"];
        let search = PatternSearchOptions {
            poll: serde_json::from_value(options["poll"].clone()).unwrap(),
            constraint_handling: options
                .get("constraint_handling")
                .map(|v| serde_json::from_value(v.clone()).unwrap())
                .unwrap_or_default(),
            max_iterations: options["max_iterations"].as_u64().unwrap_or(100) as usize,
            max_evaluations: options["max_evaluations"]
                .as_u64()
                .or_else(|| case["evaluation_budget"].as_u64())
                .map(|n| n as usize),
            mesh_tolerance: options["mesh_tolerance"].as_f64().unwrap_or(1e-6),
            mesh_contraction: options["mesh_contraction"].as_f64().unwrap_or(0.5),
            initial_mesh_size: options["initial_mesh_size"].as_f64().unwrap_or(0.1),
            complete_poll: options["complete_poll"].as_bool().unwrap_or(false),
            ..Default::default()
        };
        if let Some(error) = case["error"].as_str() {
            assert!(search.validate().unwrap_err().to_string().contains(error));
            continue;
        }
        let mut objective = |x: ArrayView1<'_, f64>| Ok(x.dot(&x));
        let (point, value, status, success, counts, history) = if case["name"] == "barrier" {
            let mut residuals =
                |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![0.5 - x[0]], array![]);
            let mut constraints = NonlinearConstraints::new(
                &mut residuals,
                ConstraintTolerances::uniform(1, 0, 0.0)?,
            )?;
            let result = pattern_search_with_constraints(
                &mut objective,
                start.view(),
                &bounds,
                &mut constraints,
                &ConstrainedPatternSearchOptions {
                    search,
                    skip_ruled_out_constraints: true,
                },
                None,
            )?;
            assert_eq!(result.final_constraints.unwrap().inequality, array![0.0]);
            let history: Vec<_> = result
                .history
                .iter()
                .map(|r| {
                    poll_record(
                        r.mesh_size,
                        r.frame_size,
                        r.h_max,
                        r.infeasible_point.as_ref(),
                        r.poll_evaluations
                            .iter()
                            .map(|trial| (&trial.point, trial.accepted)),
                    )
                })
                .collect();
            (
                result.point,
                result.objective_value,
                result.status,
                result.success,
                result.counts,
                history,
            )
        } else {
            let result = pattern_search(&mut objective, start.view(), &bounds, &search, None)?;
            let history: Vec<_> = result
                .history
                .iter()
                .map(|r| {
                    poll_record(
                        r.mesh_size,
                        r.frame_size,
                        r.h_max,
                        r.infeasible_point.as_ref(),
                        r.poll_evaluations
                            .iter()
                            .map(|trial| (&trial.point, trial.accepted)),
                    )
                })
                .collect();
            (
                result.point,
                result.objective_value,
                result.status,
                result.success,
                result.counts,
                history,
            )
        };
        assert_eq!(point, vector(&case["point"]));
        assert_eq!(value, case["objective_value"].as_f64());
        assert_eq!(case["status"], status.as_str());
        assert_eq!(case["success"], success);
        assert_eq!(case["counts"]["objective"], counts.objective);
        assert_eq!(case["counts"]["constraints"], counts.constraints);
        assert_eq!(case["history"], json!(history), "{}", case["name"]);
    }
    Ok(())
}

/// Each seeded triangular basis spans the free coordinates and repeats with the same seed.
#[test]
fn triangular_poll_retains_integer_geometry_and_replays() -> Result<()> {
    let bounds = DesignBox::new(array![-1., 3., -1.], array![1., 3., 1.])?;
    let run = || {
        pattern_search(
            &mut |x: ArrayView1<'_, f64>| Ok(x.dot(&x)),
            array![0., 3., 0.].view(),
            &bounds,
            &PatternSearchOptions {
                poll: PatternSearchPoll::Ltmads,
                random_seed: 42,
                initial_mesh_size: 0.25,
                max_iterations: 5,
                ..Default::default()
            },
            None,
        )
    };
    let first = run()?;
    let replay = run()?;
    assert_eq!(first.history.len(), 5);
    for (record, repeated) in first.history.iter().zip(replay.history) {
        let radius = 2.0_f64.powi(record.iteration as i32 - 1);
        assert_eq!(record.frame_size, 0.25 / radius);
        assert_eq!(record.mesh_size, 0.25 / (radius * radius));
        let rows = &record.poll_evaluations;
        assert_eq!(rows.len(), 4);
        for (row, copy) in rows.iter().zip(repeated.poll_evaluations) {
            assert_eq!(row.point, copy.point);
            assert_eq!(row.point[1], 3.0);
        }
        let directions: Vec<_> = rows
            .iter()
            .map(|r| array![r.point[0], r.point[2]] / (2.0 * record.mesh_size))
            .collect();
        for i in 0..2 {
            let column = &directions[i];
            assert_eq!(column, &-&directions[i + 2]);
            assert!(column.iter().all(|v| v.fract() == 0.0));
            assert_eq!(column[0].abs().max(column[1].abs()), radius);
        }
        let (a, b) = (&directions[0], &directions[1]);
        assert_eq!((a[0] * b[1] - a[1] * b[0]).abs(), radius * radius);
    }
    Ok(())
}

/// Both adaptive polls reach the published minimum of Hock and Schittkowski problem five.
#[test]
fn adaptive_polls_reach_reference_minimum() -> Result<()> {
    let case = hock_schittkowski(5)?;
    let problem = &case.problem;
    for poll in [PatternSearchPoll::Ltmads, PatternSearchPoll::Orthomads] {
        let result = pattern_search(
            &mut |x: ArrayView1<'_, f64>| problem.objective(x),
            problem.initial_design.view(),
            &problem.bounds.finite_box()?,
            &PatternSearchOptions {
                poll,
                mesh_tolerance: 1e-10,
                random_seed: 42,
                ..Default::default()
            },
            None,
        )?;
        assert!(result.success, "{poll:?} {:?}", result.status);
        assert!((result.objective_value.unwrap() - case.value).abs() < 1e-8);
        assert!(
            (&result.point - &case.design)
                .iter()
                .all(|d| d.abs() < 1e-4)
        );
    }
    Ok(())
}

/// Tightening the barrier can recover a witness outside the retained history.
#[test]
fn barrier_recovers_earlier_witness() -> Result<()> {
    let mut residuals =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![1. - x[0] - x[1] / 2.], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
    let result = pattern_search_with_constraints(
        &mut |x: ArrayView1<'_, f64>| Ok(x[0] + 2. * x[1].powi(2)),
        array![0., 0.].view(),
        &DesignBox::new(array![0., 0.], array![1., 1.])?,
        &mut constraints,
        &ConstrainedPatternSearchOptions {
            search: PatternSearchOptions {
                constraint_handling: PatternSearchConstraintHandling::ProgressiveBarrier,
                complete_poll: true,
                initial_mesh_size: 0.25,
                max_iterations: 2,
                history_limit: Some(1),
                ..Default::default()
            },
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.point, array![0.25, 0.]);
    assert_eq!(result.final_constraints.unwrap().inequality, array![0.75]);
    assert_eq!(result.history.len(), 1);
    assert_eq!(result.history[0].h_max, Some(0.75));
    assert!(
        result.history[0]
            .poll_evaluations
            .iter()
            .all(|trial| !trial.accepted)
    );
    Ok(())
}

/// A progress callback can stop an incomplete adaptive poll before the local row limit.
#[test]
fn callback_precedes_incomplete_poll_limit() -> Result<()> {
    let result = pattern_search(
        &mut |x: ArrayView1<'_, f64>| Ok(x.dot(&x)),
        array![0.].view(),
        &DesignBox::new(array![-1.], array![1.])?,
        &PatternSearchOptions {
            poll: PatternSearchPoll::Orthomads,
            constraint_handling: PatternSearchConstraintHandling::ProgressiveBarrier,
            retain_history: false,
            max_evaluations: Some(2),
            mesh_tolerance: 0.1,
            ..Default::default()
        },
        Some(&mut |record| !record.poll_complete),
    )?;
    assert_eq!(result.status, OptimizationStatus::Stopped);
    assert_eq!(result.counts.objective, 2);
    assert!(result.history.is_empty() && !result.success);
    Ok(())
}

/// Motion at the feasible center cannot conceal rounding at the other center.
#[test]
fn each_barrier_center_must_resolve_every_free_coordinate() -> Result<()> {
    let mut residuals = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(array![if x[0] > 0.0 { 1.0 } else { 0.0 }], array![])
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
    // The feasible center stays at zero. The infeasible center minimizes
    // the objective at (1/2, 0), where small steps eventually round away.
    let result = pattern_search_with_constraints(
        &mut |x: ArrayView1<'_, f64>| Ok((x[0] - 0.5).powi(2) + x[1].powi(2)),
        array![0.0, 0.0].view(),
        &DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?,
        &mut constraints,
        &ConstrainedPatternSearchOptions {
            search: PatternSearchOptions {
                constraint_handling: PatternSearchConstraintHandling::ProgressiveBarrier,
                initial_mesh_size: 0.5,
                mesh_tolerance: 1e-17,
                history_limit: Some(1),
                ..Default::default()
            },
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NoRepresentableProgress);
    assert_eq!(result.point, array![0.0, 0.0]);
    assert_eq!(result.history[0].infeasible_point, Some(array![0.5, 0.0]));
    assert!(!result.success);
    Ok(())
}

/// Adaptive polls cannot use unknown policies or a custom frame schedule.
#[test]
fn unsupported_pattern_choices_fail() {
    assert_eq!(PatternSearchPoll::from_name("random"), None);
    assert_eq!(PatternSearchConstraintHandling::from_name("ignore"), None);
    let options = PatternSearchOptions {
        poll: PatternSearchPoll::Ltmads,
        mesh_expansion: 1.5,
        ..Default::default()
    };
    assert!(
        options
            .validate()
            .unwrap_err()
            .to_string()
            .contains("mesh_expansion")
    );
}

/// A sum of finite violations can overflow and invalidate a failed poll.
#[test]
fn overflowed_violation_cannot_certify_mesh_convergence() -> Result<()> {
    let mut residuals = |x: ArrayView1<'_, f64>| {
        ConstraintResiduals::new(
            Array1::from_elem(2, if x[0] == 0. { -1. } else { 1e308 }),
            array![],
        )
    };
    let mut constraints =
        NonlinearConstraints::new(&mut residuals, ConstraintTolerances::uniform(2, 0, 0.0)?)?;
    let result = pattern_search_with_constraints(
        &mut |x: ArrayView1<'_, f64>| Ok(x.dot(&x)),
        array![0.].view(),
        &DesignBox::new(array![-1.], array![1.])?,
        &mut constraints,
        &ConstrainedPatternSearchOptions {
            search: PatternSearchOptions {
                poll: PatternSearchPoll::Orthomads,
                mesh_tolerance: 0.1,
                ..Default::default()
            },
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.status, OptimizationStatus::NumericalError);
    assert!(!result.success);
    Ok(())
}
