//! Protect the adapters, the cache, and the final qualification of the mapped workflows.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::cell::RefCell;

use designopt_core::{DesignEvaluation, DesignOptError, MappingResponse, Result};
use designopt_point::constrained::SequentialOptions;
use designopt_point::population::{
    ConstraintSelection, DifferentialEvolutionOptions, ParetoSearchOptions,
    PopulationFeasibilityOptions, PopulationOptions,
};
use designopt_point::workflow::{
    MappedOptimizationResult, MappedOptions, ParetoQuantityOptions, ParetoSolver,
    PerformanceScoreOptions, PerformanceScorers, PointProblem, PointSolver, PopulationSolver,
    QuantityMappers, QuantityOptions, SolveResult, SolverDetails, SolverSelection,
    optimize_performance_score, optimize_quantities_of_interest,
    optimize_quantities_of_interest_pareto,
};
use designopt_point::{EvaluationBudget, OptimizationStatus};
use ndarray::{Array1, Array2, ArrayView2, Axis, array};

/// Full designs that the fixture mapping received, one matrix per call.
type Calls = RefCell<Vec<Array2<f64>>>;

/// Return the measures of the three-variable fixture: `p = (x0 - 1)^2 + (x2 - 2)^2` and
/// `q = x0 + x2 - 2`, with `+inf` performance for `x0 > reject_above` and `shift` added to `q`
/// from call `shift_from` on (one-based).
fn three_variable_mapping<'a>(
    calls: &'a Calls,
    reject_above: f64,
    shift_from: usize,
    shift: f64,
) -> impl FnMut(ArrayView2<'_, f64>) -> Result<MappingResponse> + 'a {
    move |designs: ArrayView2<'_, f64>| {
        calls.borrow_mut().push(designs.to_owned());
        let call = calls.borrow().len();
        let rows = designs.nrows();
        let mut performance = Array2::zeros((rows, 1));
        let mut physical = Array2::zeros((rows, 1));
        for (row, x) in designs.rows().into_iter().enumerate() {
            performance[[row, 0]] = if x[0] > reject_above {
                f64::INFINITY
            } else {
                (x[0] - 1.0).powi(2) + (x[2] - 2.0).powi(2)
            };
            physical[[row, 0]] = x[0] + x[2] - 2.0 + if call >= shift_from { shift } else { 0.0 };
        }
        MappingResponse::new(performance, physical)
    }
}

/// Map the performance measure to the objective column.
fn performance_column(p: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    Ok(p.to_owned())
}

/// Map the physical measure to the inequality column.
fn physical_column(_: ArrayView2<'_, f64>, q: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    Ok(q.to_owned())
}

/// Options with `x1` fixed at its start value.
fn fixed_middle() -> MappedOptions {
    MappedOptions {
        fixed_variables: Some(vec![false, true, false]),
        ..Default::default()
    }
}

/// Run the fixture with a solver and options from the start `[0, 0.5, 0]` on `[-5, 5]^2`.
fn run_fixture(
    mapping: &mut dyn designopt_core::BottomUpMapping,
    solver: SolverSelection<'_>,
    options: &QuantityOptions,
) -> Result<MappedOptimizationResult> {
    let mut objective = performance_column;
    let mut inequality = physical_column;
    let mut mappers = QuantityMappers {
        objective: &mut objective,
        inequality: Some(&mut inequality),
        equality: None,
        combined: None,
    };
    optimize_quantities_of_interest(
        mapping,
        array![[0.0, 0.5, 0.0]].view(),
        array![-5.0, -5.0].view(),
        array![5.0, 5.0].view(),
        &mut mappers,
        solver,
        options,
    )
}

/// Build a custom result at a free design with an objective value and a converged status.
fn custom_result(point: Array1<f64>, objective: f64) -> SolveResult {
    let mut result = SolveResult::new(point, SolverDetails::Custom);
    result.objective_value = Some(objective);
    result.status = OptimizationStatus::Converged;
    result.solver_status = OptimizationStatus::Converged;
    result.success = true;
    result
}

/// SQP reaches the projection of `(1, 2)` onto `x0 + x2 <= 2` with `x1` fixed.
///
/// Expected design `[0.5, 0.5, 1.5]` (tolerance `1e-5`) and objective `0.5` (tolerance `1e-6`).
/// Regression: fixed coordinates lost or the mapped constraint ignored.
#[test]
fn quantities_of_interest_reach_the_projected_minimum_with_a_fixed_coordinate() {
    let calls = Calls::default();
    let mut mapping = three_variable_mapping(&calls, f64::INFINITY, usize::MAX, 0.0);
    let options = QuantityOptions {
        mapped: fixed_middle(),
        ..Default::default()
    };
    let result = run_fixture(
        &mut mapping,
        SolverSelection::Native(&PointSolver::default()),
        &options,
    )
    .unwrap();
    for (actual, expected) in result.design.iter().zip([0.5, 0.5, 1.5]) {
        assert!(
            (actual - expected).abs() <= 1e-5,
            "design {}",
            result.design
        );
    }
    assert!((result.objective.unwrap() - 0.5).abs() <= 1e-6);
    assert_eq!(result.optimization.feasible, Some(true));
    assert!(
        result.optimization.success,
        "{}",
        result.optimization.message
    );
    assert!(
        calls
            .borrow()
            .iter()
            .all(|designs| designs.column(1).iter().all(|&x| x == 0.5))
    );
    assert_eq!(
        result.number_of_evaluations,
        calls.borrow().iter().map(Array2::nrows).sum::<usize>()
    );
}

/// Return the fixture measures with a second physical measure `x0 - 0.5`, counting the model rows.
fn two_physical_measures(
    rows: &RefCell<usize>,
) -> impl FnMut(ArrayView2<'_, f64>) -> Result<MappingResponse> + '_ {
    move |designs: ArrayView2<'_, f64>| {
        *rows.borrow_mut() += designs.nrows();
        let p = designs.map_axis(Axis(1), |x| (x[0] - 1.0).powi(2) + (x[2] - 2.0).powi(2));
        let mut q = Array2::zeros((designs.nrows(), 2));
        for (row, x) in designs.rows().into_iter().enumerate() {
            q[[row, 0]] = x[0] + x[2] - 2.0;
            q[[row, 1]] = x[0] - 0.5;
        }
        MappingResponse::new(p.insert_axis(Axis(1)), q)
    }
}

/// A combined constraint mapper gives the result of the equal pair of separate mappers.
///
/// The fixture adds the physical measure `x0 - 0.5`. The separate form maps physical column 0 to
/// the inequality and column 1 to the equality; the combined form returns both columns from one
/// call. The equality is active at the optimum `[0.5, 0.5, 1.5]` (objective `0.5`, tolerance
/// `1e-6`). Both forms give the same design, objective, status, and model rows. Regression: the
/// combined form maps residuals differently or costs extra model rows.
#[test]
fn combined_mapper_matches_separate_mappers() {
    let run = |combined_form: bool| -> (MappedOptimizationResult, usize) {
        let rows = RefCell::new(0_usize);
        let mut mapping = two_physical_measures(&rows);
        let mut objective = performance_column;
        let mut inequality =
            |_: ArrayView2<'_, f64>, q: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
                Ok(q.column(0).to_owned().insert_axis(Axis(1)))
            };
        let mut equality =
            |_: ArrayView2<'_, f64>, q: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
                Ok(q.column(1).to_owned().insert_axis(Axis(1)))
            };
        let mut combined = |_: ArrayView2<'_, f64>,
                            q: ArrayView2<'_, f64>|
         -> Result<(Array2<f64>, Array2<f64>)> {
            Ok((
                q.column(0).to_owned().insert_axis(Axis(1)),
                q.column(1).to_owned().insert_axis(Axis(1)),
            ))
        };
        let mut mappers = if combined_form {
            QuantityMappers {
                objective: &mut objective,
                inequality: None,
                equality: None,
                combined: Some(&mut combined),
            }
        } else {
            QuantityMappers {
                objective: &mut objective,
                inequality: Some(&mut inequality),
                equality: Some(&mut equality),
                combined: None,
            }
        };
        let options = QuantityOptions {
            mapped: fixed_middle(),
            ..Default::default()
        };
        let result = optimize_quantities_of_interest(
            &mut mapping,
            array![[0.0, 0.5, 0.0]].view(),
            array![-5.0, -5.0].view(),
            array![5.0, 5.0].view(),
            &mut mappers,
            SolverSelection::Native(&PointSolver::default()),
            &options,
        )
        .unwrap();
        drop(mapping);
        let rows = *rows.borrow();
        (result, rows)
    };
    let (separate, separate_rows) = run(false);
    let (combined, combined_rows) = run(true);
    for (actual, expected) in separate.design.iter().zip([0.5, 0.5, 1.5]) {
        assert!(
            (actual - expected).abs() <= 1e-6,
            "design {}",
            separate.design
        );
    }
    assert!((separate.objective.unwrap() - 0.5).abs() <= 1e-6);
    assert_eq!(combined.design, separate.design);
    assert_eq!(combined.objective, separate.objective);
    assert_eq!(combined.optimization.status, separate.optimization.status);
    assert_eq!(
        combined.number_of_evaluations,
        separate.number_of_evaluations
    );
    assert_eq!(combined_rows, separate_rows);
}

/// A combined mapper together with a separate one is an input error before any mapping call.
///
/// Both the scalar and the Pareto workflow reject the mix with the documented text. Regression:
/// one mapper is silently ignored, or the mix is found only after model work.
#[test]
fn combined_and_separate_mappers_cannot_be_mixed() {
    let rows = RefCell::new(0_usize);
    let mut mapping = two_physical_measures(&rows);
    let mut objective = performance_column;
    let mut inequality = physical_column;
    let mut combined =
        |p: ArrayView2<'_, f64>, _: ArrayView2<'_, f64>| -> Result<(Array2<f64>, Array2<f64>)> {
            Ok((p.to_owned(), Array2::zeros((p.nrows(), 0))))
        };
    let mut mappers = QuantityMappers {
        objective: &mut objective,
        inequality: Some(&mut inequality),
        equality: None,
        combined: Some(&mut combined),
    };
    let expected = DesignOptError::InvalidInput(
        "combined constraint mappers cannot be mixed with separate inequality or equality mappers"
            .into(),
    );
    let scalar = optimize_quantities_of_interest(
        &mut mapping,
        array![[0.0, 0.5, 0.0]].view(),
        array![-5.0, -5.0].view(),
        array![5.0, 5.0].view(),
        &mut mappers,
        SolverSelection::Native(&PointSolver::default()),
        &QuantityOptions {
            mapped: fixed_middle(),
            ..Default::default()
        },
    );
    assert_eq!(scalar.unwrap_err(), expected);
    let pareto = optimize_quantities_of_interest_pareto(
        &mut mapping,
        array![[0.0, 0.5, 0.0]].view(),
        array![-5.0, -5.0].view(),
        array![5.0, 5.0].view(),
        &mut mappers,
        &ParetoQuantityOptions {
            mapped: fixed_middle(),
            ..Default::default()
        },
    );
    assert_eq!(pareto.unwrap_err(), expected);
    drop(mapping);
    assert_eq!(*rows.borrow(), 0);
}

/// Rejected rows reach no mapper: they get the placeholders and a positive rejection column.
///
/// A custom solver evaluates the free rows `[[0, 0], [4, 0]]`; the mapping rejects `x0 > 3`.
/// Regression: a rejected row reaches a mapper, or a placeholder certifies feasibility.
#[test]
fn rejected_rows_get_finite_placeholders_and_a_rejection_column() {
    let calls = Calls::default();
    let mut mapping = three_variable_mapping(&calls, 3.0, usize::MAX, 0.0);
    let mut observed: Option<(Array1<f64>, Vec<Array1<f64>>)> = None;
    let mut custom = |problem: &mut PointProblem<'_, '_>| -> Result<SolveResult> {
        let rows = array![[0.0, 0.0], [4.0, 0.0]];
        let values = problem.objective.evaluate_rows(rows.view())?;
        let records = problem
            .constraints
            .as_deref_mut()
            .unwrap()
            .evaluate_rows(rows.view())?;
        observed = Some((values, records.into_iter().map(|r| r.inequality).collect()));
        Ok(custom_result(array![0.0, 0.0], 5.0))
    };
    let options = QuantityOptions {
        mapped: fixed_middle(),
        ..Default::default()
    };
    run_fixture(&mut mapping, SolverSelection::Custom(&mut custom), &options).unwrap();
    let (values, inequality) = observed.unwrap();
    assert_eq!(values, array![5.0, 1.0]);
    assert_eq!(inequality, vec![array![-2.0, -1.0], array![0.0, 1.0]]);
}

/// A returned design that the model rejects reports `RejectedDesign` and objective `+inf`.
///
/// Regression: the finite placeholder is reported as an objective, or the mapped qualification
/// changes the solver termination.
#[test]
fn rejected_returned_design_reports_rejected_design() {
    let calls = Calls::default();
    let mut mapping = three_variable_mapping(&calls, 3.0, usize::MAX, 0.0);
    let mut custom = |_: &mut PointProblem<'_, '_>| -> Result<SolveResult> {
        let mut result = custom_result(array![4.0, 0.0], 1.0);
        result.status = OptimizationStatus::MaxIterations;
        result.solver_status = OptimizationStatus::MaxIterations;
        result.success = false;
        Ok(result)
    };
    let options = QuantityOptions {
        mapped: fixed_middle(),
        ..Default::default()
    };
    let result = run_fixture(&mut mapping, SolverSelection::Custom(&mut custom), &options).unwrap();
    assert_eq!(
        result.optimization.status,
        OptimizationStatus::RejectedDesign
    );
    assert_eq!(result.objective, Some(f64::INFINITY));
    assert_eq!(result.optimization.objective_value, Some(f64::INFINITY));
    assert_eq!(result.optimization.feasible, Some(false));
    assert!(!result.optimization.success);
    assert_eq!(
        result.optimization.solver_status,
        OptimizationStatus::MaxIterations
    );
    assert!(result.final_evaluation.is_some());
}

/// Noisy mode qualifies the returned design with one fresh observation.
///
/// The mapping adds `+1` to `q` from its third call on. The custom solver observes `[0.5, 1.5]`
/// (calls 1 and 2, feasible) and returns it with that witness under a finite budget, so `solve`
/// adds no query. The fresh third call violates the mapped constraint.
/// Regression: the solver observation qualifies the design instead of the fresh observation.
#[test]
fn noisy_mode_qualifies_with_one_fresh_observation() {
    let calls = Calls::default();
    let mut mapping = three_variable_mapping(&calls, f64::INFINITY, 3, 1.0);
    let mut custom = |problem: &mut PointProblem<'_, '_>| -> Result<SolveResult> {
        let point = array![0.5, 1.5];
        let value = problem.objective.evaluate(point.view())?;
        let witness = problem
            .constraints
            .as_deref_mut()
            .unwrap()
            .evaluate(point.view())?;
        let mut result = custom_result(point, value);
        result.final_constraints = Some(witness);
        Ok(result)
    };
    let options = QuantityOptions {
        mapped: MappedOptions {
            noisy_repeat_evaluations: true,
            evaluation_budget: EvaluationBudget { total: Some(100) },
            ..fixed_middle()
        },
        ..Default::default()
    };
    let result = run_fixture(&mut mapping, SolverSelection::Custom(&mut custom), &options).unwrap();
    assert_eq!(
        result.optimization.status,
        OptimizationStatus::FinalFeasibilityFailed
    );
    assert_eq!(result.optimization.feasible, Some(false));
    assert!(!result.optimization.success);
    assert_eq!(result.number_of_evaluations, 3);
    let fresh = result.final_evaluation.unwrap();
    assert_eq!(fresh.physical_feasibility, array![[1.0]]);
    assert_eq!(fresh.designs, array![[0.5, 0.5, 1.5]]);
}

/// Noisy mode rechecks a population threshold stop with the fresh objective.
///
/// Differential evolution (6 members, seed 2) with `objective_threshold = 100` stops after its
/// initial population, because every fixture objective is below `100` there (mapping calls 1 and
/// 2). The mapping adds `1000` to `p` from call 3 on, so the fresh final observation misses the
/// threshold. Expect `FinalObjectiveThresholdFailed`, `success == false`, the solver termination
/// `ObjectiveThreshold`, and the verdict of the run kept. Regression: the workflow envelope drops
/// the population threshold, so the recheck never runs.
#[test]
fn noisy_population_threshold_stop_is_rechecked() {
    let calls = std::cell::Cell::new(0_usize);
    let mut mapping = |designs: ArrayView2<'_, f64>| -> Result<MappingResponse> {
        calls.set(calls.get() + 1);
        let shift = if calls.get() >= 3 { 1000.0 } else { 0.0 };
        let p = designs.map_axis(Axis(1), |x| {
            (x[0] - 1.0).powi(2) + (x[2] - 2.0).powi(2) + shift
        });
        let q = designs.map_axis(Axis(1), |x| x[0] + x[2] - 2.0);
        MappingResponse::new(p.insert_axis(Axis(1)), q.insert_axis(Axis(1)))
    };
    let solver = PointSolver::DifferentialEvolution(PopulationSolver {
        options: DifferentialEvolutionOptions {
            population: PopulationOptions {
                population_size: 6,
                objective_threshold: Some(100.0),
                ..Default::default()
            },
            ..Default::default()
        },
        seed: 2,
        ..Default::default()
    });
    let mut objective = performance_column;
    let mut mappers = QuantityMappers {
        objective: &mut objective,
        inequality: None,
        equality: None,
        combined: None,
    };
    let options = QuantityOptions {
        mapped: MappedOptions {
            noisy_repeat_evaluations: true,
            ..fixed_middle()
        },
        ..Default::default()
    };
    let result = optimize_quantities_of_interest(
        &mut mapping,
        array![[0.0, 0.5, 0.0]].view(),
        array![-5.0, -5.0].view(),
        array![5.0, 5.0].view(),
        &mut mappers,
        SolverSelection::Native(&solver),
        &options,
    )
    .unwrap();
    assert_eq!(calls.get(), 3);
    assert_eq!(result.optimization.objective_threshold, Some(100.0));
    assert_eq!(
        result.optimization.solver_status,
        OptimizationStatus::ObjectiveThreshold
    );
    assert_eq!(
        result.optimization.status,
        OptimizationStatus::FinalObjectiveThresholdFailed
    );
    assert!(!result.optimization.success);
    assert_eq!(result.optimization.feasible, Some(true));
    assert!(result.objective.unwrap() > 100.0);
}

/// A budget that denies the initial batch leaves the objective and the verdict unavailable.
///
/// Regression: the workflow observes a design that the solver never evaluated.
#[test]
fn denied_initial_batch_leaves_qualification_unavailable() {
    let calls = Calls::default();
    let mut mapping = three_variable_mapping(&calls, f64::INFINITY, usize::MAX, 0.0);
    let options = QuantityOptions {
        mapped: MappedOptions {
            evaluation_budget: EvaluationBudget { total: Some(0) },
            ..fixed_middle()
        },
        ..Default::default()
    };
    let result = run_fixture(
        &mut mapping,
        SolverSelection::Native(&PointSolver::default()),
        &options,
    )
    .unwrap();
    assert_eq!(result.objective, None);
    assert_eq!(result.optimization.feasible, None);
    assert!(result.final_evaluation.is_none());
    assert_eq!(result.number_of_evaluations, 0);
    assert!(calls.borrow().is_empty());
}

/// Only an identical request reuses a response, and the cache keeps its newest requests.
///
/// A custom solver requests objective `[p]`, constraints `[p]`, objective `[r]`, constraints `[p]`.
/// A one-request cache calls the model 3 times, a two-request cache 2 times; the final observation
/// of `p` is a cache hit in both. Regression: a reordered or different request reuses a response,
/// or the least-recently-used eviction keeps the wrong request.
#[test]
fn response_cache_reuses_only_identical_requests() {
    for (size, expected) in [(1, 3), (2, 2)] {
        let calls = Calls::default();
        let mut mapping = three_variable_mapping(&calls, f64::INFINITY, usize::MAX, 0.0);
        let mut custom = |problem: &mut PointProblem<'_, '_>| -> Result<SolveResult> {
            let (p, r) = (array![0.5, 1.5], array![1.0, 1.0]);
            let value = problem.objective.evaluate(p.view())?;
            problem
                .constraints
                .as_deref_mut()
                .unwrap()
                .evaluate(p.view())?;
            problem.objective.evaluate(r.view())?;
            let witness = problem
                .constraints
                .as_deref_mut()
                .unwrap()
                .evaluate(p.view())?;
            let mut result = custom_result(p, value);
            result.final_constraints = Some(witness);
            Ok(result)
        };
        let options = QuantityOptions {
            mapped: MappedOptions {
                evaluation_budget: EvaluationBudget { total: Some(100) },
                response_cache_size: size,
                ..fixed_middle()
            },
            ..Default::default()
        };
        let result =
            run_fixture(&mut mapping, SolverSelection::Custom(&mut custom), &options).unwrap();
        assert_eq!(result.number_of_evaluations, expected, "cache size {size}");
        assert_eq!(calls.borrow().len(), expected, "cache size {size}");
        assert_eq!(result.optimization.feasible, Some(true));
    }
}

/// Return a one-variable evaluator: performance deficit `x0 - 1`, physical deficit `0.25 - x0`.
fn score_evaluator(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let x = samples.column(0);
    DesignEvaluation::new(
        x.mapv(|x| x - 1.0).insert_axis(Axis(1)),
        x.mapv(|x| 0.25 - x).insert_axis(Axis(1)),
    )
}

/// The performance score is minimized under the physical deficit.
///
/// With one requirement the default score equals the deficit `x0 - 1`, so the constrained minimum
/// is `x0 = 0.25` with score `-0.75`. Regression: the score or the physical inequality is mapped
/// with another sign, or the final raw check rejects the boundary design.
#[test]
fn performance_score_minimizes_the_deficit_score_under_physical_feasibility() {
    let mut evaluator = score_evaluator;
    let result = optimize_performance_score(
        &mut evaluator,
        array![[1.5]].view(),
        array![0.0].view(),
        array![2.0].view(),
        SolverSelection::Native(&PointSolver::default()),
        &PerformanceScoreOptions::default(),
        PerformanceScorers::default(),
    )
    .unwrap();
    assert!(
        (result.design[0] - 0.25).abs() <= 1e-5,
        "design {}",
        result.design
    );
    assert!((result.objective.unwrap() + 0.75).abs() <= 1e-5);
    assert_eq!(
        result.optimization.feasible,
        Some(true),
        "{}",
        result.optimization.message
    );
}

/// A small positive raw physical deficit fails the final check, although the solver tolerance accepts it.
///
/// Regression: the solver tolerance replaces the raw requirement `deficit <= 0`.
#[test]
fn small_positive_physical_deficit_fails_final_qualification() {
    let mut evaluator = score_evaluator;
    let point = 0.25 - 1e-9;
    let mut custom = |_: &mut PointProblem<'_, '_>| -> Result<SolveResult> {
        Ok(custom_result(array![point], point - 1.0))
    };
    let result = optimize_performance_score(
        &mut evaluator,
        array![[1.5]].view(),
        array![0.0].view(),
        array![2.0].view(),
        SolverSelection::Custom(&mut custom),
        &PerformanceScoreOptions::default(),
        PerformanceScorers::default(),
    )
    .unwrap();
    assert_eq!(
        result.optimization.status,
        OptimizationStatus::FinalFeasibilityFailed
    );
    assert_eq!(result.objective, Some(point - 1.0));
    assert_eq!(result.optimization.feasible, Some(false));
}

/// SQP gets a bound-only problem when the rejection column is the only, constant constraint.
///
/// The evaluator has one performance deficit `x0^2 - 1` and no physical requirement. SQP then
/// counts one constraint row (the bound-only check); SLP keeps the rejection column.
/// Regression: the constant rejection inequality costs constraint rows of every SQP iterate, or
/// another solver loses the rejection column.
#[test]
fn default_sqp_omits_the_constant_rejection_inequality() {
    let run = |solver: &PointSolver| -> MappedOptimizationResult {
        let mut evaluator = |samples: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
            let x = samples.column(0);
            DesignEvaluation::new(
                x.mapv(|x| x * x - 1.0).insert_axis(Axis(1)),
                Array2::zeros((samples.nrows(), 0)),
            )
        };
        optimize_performance_score(
            &mut evaluator,
            array![[1.0]].view(),
            array![-2.0].view(),
            array![2.0].view(),
            SolverSelection::Native(solver),
            &PerformanceScoreOptions::default(),
            PerformanceScorers::default(),
        )
        .unwrap()
    };
    let sqp = run(&PointSolver::default());
    assert_eq!(sqp.optimization.counts.constraints, 1);
    assert!(sqp.design[0].abs() <= 1e-5, "design {}", sqp.design);
    let slp = run(&PointSolver::Slp(SequentialOptions::default()));
    assert!(slp.optimization.counts.constraints > 1);
}

/// The mapped Pareto workflow returns full archive designs with their mapped objective rows.
///
/// Objectives `(x0^2, (x0 - 1)^2)` on `[0, 1]` with `x1` fixed at `0.3`. Tolerance `1e-12` for
/// the objective rows. Regression: fixed coordinates lost in the archive, or objective rows that
/// do not belong to their designs.
#[test]
fn mapped_pareto_search_returns_reconstructed_archive_designs() {
    let mut mapping = |designs: ArrayView2<'_, f64>| -> Result<MappingResponse> {
        let x = designs.column(0);
        let mut performance = Array2::zeros((designs.nrows(), 2));
        performance.column_mut(0).assign(&x.mapv(|x| x * x));
        performance
            .column_mut(1)
            .assign(&x.mapv(|x| (x - 1.0).powi(2)));
        MappingResponse::new(performance, Array2::zeros((designs.nrows(), 0)))
    };
    let mut objective = performance_column;
    let mut mappers = QuantityMappers {
        objective: &mut objective,
        inequality: None,
        equality: None,
        combined: None,
    };
    let options = ParetoQuantityOptions {
        mapped: MappedOptions {
            fixed_variables: Some(vec![false, true]),
            ..Default::default()
        },
        pareto: ParetoSolver {
            options: ParetoSearchOptions {
                population_size: 12,
                max_iterations: 10,
                ..Default::default()
            },
            seed: 3,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = optimize_quantities_of_interest_pareto(
        &mut mapping,
        array![[0.5, 0.3]].view(),
        array![0.0].view(),
        array![1.0].view(),
        &mut mappers,
        &options,
    )
    .unwrap();
    assert!(result.designs.nrows() > 0);
    assert!(result.designs.column(1).iter().all(|&x| x == 0.3));
    assert!(result.final_feasible.iter().all(|&passed| passed));
    for (design, objectives) in result
        .designs
        .rows()
        .into_iter()
        .zip(result.objectives.rows())
    {
        assert!((objectives[0] - design[0] * design[0]).abs() <= 1e-12);
        assert!((objectives[1] - (design[0] - 1.0).powi(2)).abs() <= 1e-12);
    }
    assert_eq!(result.feasible, Some(true));
}

/// An empty start runs a population solver, and a local solver rejects it before any model call.
///
/// Regression: an empty start reaches SQP, or a population solver cannot start without a design.
#[test]
fn empty_start_runs_population_solvers_only() {
    let run = |solver: &PointSolver, calls: &Calls| -> Result<MappedOptimizationResult> {
        let mut mapping = three_variable_mapping(calls, f64::INFINITY, usize::MAX, 0.0);
        let mut objective = performance_column;
        let mut inequality = physical_column;
        let mut mappers = QuantityMappers {
            objective: &mut objective,
            inequality: Some(&mut inequality),
            equality: None,
            combined: None,
        };
        optimize_quantities_of_interest(
            &mut mapping,
            Array2::zeros((0, 3)).view(),
            array![-5.0, -5.0, -5.0].view(),
            array![5.0, 5.0, 5.0].view(),
            &mut mappers,
            SolverSelection::Native(solver),
            &QuantityOptions::default(),
        )
    };
    let evolution = PointSolver::DifferentialEvolution(PopulationSolver {
        options: DifferentialEvolutionOptions {
            population: PopulationOptions {
                population_size: 10,
                max_iterations: 15,
                ..Default::default()
            },
            ..Default::default()
        },
        seed: 5,
        ..Default::default()
    });
    let calls = Calls::default();
    let result = run(&evolution, &calls).unwrap();
    assert_eq!(result.design.len(), 3);
    assert!(result.objective.is_some_and(f64::is_finite));
    assert!(!calls.borrow().is_empty());

    let calls = Calls::default();
    let error = run(&PointSolver::default(), &calls).unwrap_err();
    assert!(matches!(error, DesignOptError::InvalidInput(_)), "{error}");
    assert!(calls.borrow().is_empty());
}

/// A mapped run minimizes the merit of its own `evaluation` policy, so a population solver whose
/// feasibility options carry a second merit term is an input error before any model call.
///
/// The solver is scalar-merit differential evolution with an inequality merit weight of 10.
/// Regression: the two policies add their terms on the same mapped residuals without a signal.
#[test]
fn mapped_runs_reject_a_second_merit_policy() {
    let mut feasibility = PopulationFeasibilityOptions {
        constraint_selection: ConstraintSelection::ScalarMerit,
        ..Default::default()
    };
    feasibility.evaluation.inequality_merit_weight = array![10.0];
    let solver = PointSolver::DifferentialEvolution(PopulationSolver {
        feasibility,
        ..Default::default()
    });
    let calls = Calls::default();
    let mut mapping = three_variable_mapping(&calls, f64::INFINITY, usize::MAX, 0.0);
    let error = run_fixture(
        &mut mapping,
        SolverSelection::Native(&solver),
        &QuantityOptions {
            mapped: fixed_middle(),
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(
        matches!(&error, DesignOptError::InvalidInput(message) if message.contains("inequality_merit_weight")),
        "{error}"
    );
    assert!(calls.borrow().is_empty());
}
