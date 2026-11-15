//! Protect the repeated genetic family runs that share their solved assignments in one call.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_regions::{BoundingBoxRegion, CandidateRegion};
use designopt_sso::family::*;
use ndarray::{ArrayView1, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Return genetic family options whose solves draw no random numbers (coordinate polls only).
fn genetic_options() -> FamilyOptimizationOptions {
    let poll = ContinuousSearchOptions {
        method: ContinuousSearchMethod::CoordinatePoll,
        maximum_iterations: 40,
        ..ContinuousSearchOptions::default()
    };
    let common = CommonDesignOptions {
        search: poll.clone(),
        ..CommonDesignOptions::default()
    };
    FamilyOptimizationOptions {
        continuous: poll,
        common_design: common,
        assignment_search: FamilyAssignmentSearch::Genetic(AssignmentGeneticOptions {
            population_size: 4,
            generations: 3,
            mutation_probability: Some(0.5),
            tournament_size: 2,
            ..Default::default()
        }),
        ..FamilyOptimizationOptions::default()
    }
}

/// Return the deterministic family cost: the squared design norm plus one per group.
fn family_cost(point: ArrayView1<'_, f64>, assignment: &AssignmentScheme) -> Result<f64> {
    Ok(point.dot(&point) + assignment.number_of_groups() as f64)
}

/// Protects the shared-memo runs: with deterministic solves, each run of one shared call gives the
/// best assignment, cost, requested entries, and conclusive summaries of an independent run with the
/// same generator, while later runs solve fewer assignments.
/// Regression: a reused answer of an earlier run that is missing from the summaries of the later run.
#[test]
fn shared_runs_keep_independent_results_and_solve_fewer_assignments()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut regions = Vec::new();
    for [lower, upper] in [[0.0, 1.0], [0.5, 1.5], [0.8, 2.0], [2.5, 3.0]] {
        regions.push(BoundingBoxRegion::new(DesignBox::new(
            array![lower],
            array![upper],
        )?)?);
    }
    let queries: Vec<&dyn CandidateRegion> = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect();
    let options = genetic_options();
    let seeds = [11u64, 12, 13];
    let independent: Vec<FamilyOptimizationResult> = seeds
        .iter()
        .map(|&seed| {
            optimize_product_family_with_execution(
                FamilyGeometry::Components { regions: &queries },
                None,
                &options,
                &mut ChaCha8Rng::seed_from_u64(seed),
                family_cost,
                None,
                None,
                &mut FamilyExecution::default(),
            )
        })
        .collect::<Result<_>>()?;
    let mut generators: Vec<ChaCha8Rng> = seeds
        .iter()
        .map(|&seed| ChaCha8Rng::seed_from_u64(seed))
        .collect();
    let mut started = Vec::new();
    let mut run_started = |run: usize| started.push(run);
    let shared = optimize_product_family_runs(
        FamilyGeometry::Components { regions: &queries },
        &options,
        &mut generators,
        family_cost,
        None,
        None,
        &mut FamilyExecution::default(),
        Some(&mut run_started),
    )?;
    assert_eq!(started, vec![0, 1, 2]);
    assert_eq!(shared.len(), 3);
    let summary = |result: &FamilyOptimizationResult| {
        format!(
            "{:?} {:?} {} {:?}",
            result.best.as_ref().map(|best| best.assignment.clone()),
            result.best.as_ref().and_then(|best| best.cost),
            result.processed_assignments,
            result.assignment_results
        )
    };
    for (one, other) in independent.iter().zip(&shared) {
        assert_eq!(summary(one), summary(other));
    }
    let solves = |results: &[FamilyOptimizationResult]| -> usize {
        results
            .iter()
            .map(|result| result.diagnostics.assignment_evaluations)
            .sum()
    };
    assert_eq!(
        shared[0].diagnostics.assignment_evaluations,
        independent[0].diagnostics.assignment_evaluations
    );
    assert!(solves(&shared) < solves(&independent));
    // The second run reuses at least the fixed all-shared and all-unshared assignments of the first run.
    assert!(
        shared[1].diagnostics.assignment_evaluations + 2
            <= independent[1].diagnostics.assignment_evaluations
    );
    Ok(())
}

/// Custom solver that proposes its start and declares itself repeatable or not.
struct StartProposal {
    repeatable: bool,
}

impl FamilyContinuousOptimizer for StartProposal {
    /// Observe the start once and propose it. The solver draws nothing.
    fn optimize(
        &mut self,
        request: ContinuousOptimizerRequest<'_>,
        _rng: &mut dyn RngCore,
        evaluate: &mut dyn FnMut(ArrayView1<'_, f64>) -> Result<Option<FamilyTrial>>,
    ) -> Result<ContinuousOptimizerOutput> {
        let start = request.initial_designs[0].clone();
        evaluate(start.view())?;
        Ok(ContinuousOptimizerOutput {
            proposal: Some(start),
            ..Default::default()
        })
    }

    /// Return the declaration that the test selects.
    fn is_repeatable(&self) -> bool {
        self.repeatable
    }
}

/// Protects the condition of shared runs: every solve must draw no random number and repeat its answer.
/// Regression: shared runs that accept differential evolution, a differential-evolution group score
/// search, or a custom optimizer without the `is_repeatable` declaration. A reused answer of such a solve
/// skips its draws or depends on its entry position, so the GA decisions of later runs could change.
#[test]
fn shared_runs_reject_solves_that_draw_random_numbers()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut regions = Vec::new();
    for [lower, upper] in [[0.0, 1.0], [0.5, 1.5]] {
        regions.push(BoundingBoxRegion::new(DesignBox::new(
            array![lower],
            array![upper],
        )?)?);
    }
    let queries: Vec<&dyn CandidateRegion> = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect();
    let run = |options: &FamilyOptimizationOptions, execution: &mut FamilyExecution<'_>| {
        let mut generators = vec![ChaCha8Rng::seed_from_u64(1), ChaCha8Rng::seed_from_u64(2)];
        optimize_product_family_runs(
            FamilyGeometry::Components { regions: &queries },
            options,
            &mut generators,
            family_cost,
            None,
            None,
            execution,
            None,
        )
    };
    let rejected = |outcome: Result<Vec<FamilyOptimizationResult>>| matches!(outcome, Err(DesignOptError::InvalidInput(message)) if message.contains("repeatable"));
    let mut drawing_solve = genetic_options();
    drawing_solve.continuous.method = ContinuousSearchMethod::DifferentialEvolution;
    assert!(rejected(run(
        &drawing_solve,
        &mut FamilyExecution::default()
    )));
    let mut drawing_groups = genetic_options();
    drawing_groups.common_design.search.method = ContinuousSearchMethod::DifferentialEvolution;
    assert!(rejected(run(
        &drawing_groups,
        &mut FamilyExecution::default()
    )));
    let mut undeclared = StartProposal { repeatable: false };
    let mut execution = FamilyExecution {
        optimizer: Some(&mut undeclared),
        ..Default::default()
    };
    assert!(rejected(run(&genetic_options(), &mut execution)));
    // The declaration admits the same custom solver.
    let mut declared = StartProposal { repeatable: true };
    let mut execution = FamilyExecution {
        optimizer: Some(&mut declared),
        ..Default::default()
    };
    assert_eq!(run(&genetic_options(), &mut execution)?.len(), 2);
    Ok(())
}
