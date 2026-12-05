//! Protect the empty-family result and the final status of the metaheuristic family searches.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_regions::{CandidateRegion, PlanarCut, PlanarRegion};
use designopt_sso::family::*;
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

/// Return a small genetic search: two individuals, one generation, and one elite.
fn small_genetic() -> FamilyAssignmentSearch {
    FamilyAssignmentSearch::Genetic(AssignmentGeneticOptions {
        population_size: 2,
        generations: 1,
        ..AssignmentGeneticOptions::default()
    })
}

/// A metaheuristic search on zero product variants returns an empty `EmptyFamily` result without any model call.
#[test]
fn genetic_search_on_zero_regions_returns_an_empty_family() {
    let regions: [&dyn CandidateRegion; 0] = [];
    let geometry = || FamilyGeometry::Components { regions: &regions };
    let model_calls = Cell::new(0);
    let cost = |_: ArrayView1<'_, f64>, _: &AssignmentScheme| -> Result<f64> {
        model_calls.set(model_calls.get() + 1);
        Ok(0.0)
    };
    let mut constraint = |_: ArrayView1<'_, f64>| -> Result<Vec<f64>> {
        model_calls.set(model_calls.get() + 1);
        Ok(Vec::new())
    };
    let options = FamilyOptimizationOptions {
        assignment_search: small_genetic(),
        ..FamilyOptimizationOptions::default()
    };
    let check = |result: &FamilyOptimizationResult| {
        assert!(result.best.is_none());
        assert!(result.candidates.as_ref().is_some_and(Vec::is_empty));
        assert!(result.traversal_complete);
        assert_eq!(result.termination, FamilyTermination::Complete);
        assert_eq!(result.stop_reason, FamilyStopReason::Completed);
        assert_eq!(result.processed_assignments, 0);
        assert_eq!(result.diagnostics.assignment_evaluations, 0);
        assert_eq!(result.diagnostics.objective_evaluations, 0);
        assert_eq!(result.diagnostics.constraint_evaluations, 0);
        assert_eq!(result.diagnostics.classification_cells, 0);
        assert!(result.selected_assignment.is_none());
        assert!(result.metaheuristic_output.is_none());
        assert_eq!(result.final_status, Some(FamilyFinalStatus::EmptyFamily));
    };
    let genetic = optimize_product_family(
        geometry(),
        None,
        &options,
        &mut ChaCha8Rng::seed_from_u64(1),
        cost,
        Some(&mut constraint),
        None,
    )
    .unwrap();
    check(&genetic);
    let searches = Cell::new(0);
    let mut metaheuristic = |_: &mut dyn FnMut(&[usize]) -> Result<f64>,
                             _: &[usize],
                             _: &[usize]|
     -> Result<AssignmentMetaheuristicResult> {
        searches.set(searches.get() + 1);
        Ok(AssignmentMetaheuristicResult::default())
    };
    let custom = optimize_product_family_with_execution(
        geometry(),
        None,
        &FamilyOptimizationOptions {
            assignment_search: FamilyAssignmentSearch::Custom,
            ..FamilyOptimizationOptions::default()
        },
        &mut ChaCha8Rng::seed_from_u64(2),
        cost,
        None,
        None,
        &mut FamilyExecution {
            metaheuristic: Some(&mut metaheuristic),
            ..Default::default()
        },
    )
    .unwrap();
    check(&custom);
    let mut started = Vec::new();
    let mut report = |run: usize| started.push(run);
    let runs = optimize_product_family_runs(
        geometry(),
        &options,
        &mut [ChaCha8Rng::seed_from_u64(3), ChaCha8Rng::seed_from_u64(4)],
        cost,
        None,
        None,
        &mut FamilyExecution::default(),
        Some(&mut report),
    )
    .unwrap();
    assert_eq!(runs.len(), 2);
    runs.iter().for_each(check);
    assert_eq!(started, vec![0, 1]);
    assert_eq!(model_calls.get(), 0);
    assert_eq!(searches.get(), 0);
    let errors = [
        optimize_product_family(
            geometry(),
            None,
            &FamilyOptimizationOptions::default(),
            &mut ChaCha8Rng::seed_from_u64(5),
            cost,
            None,
            None,
        ),
        optimize_product_family(
            geometry(),
            Some(&[AssignmentScheme::new(Vec::new()).unwrap()]),
            &options,
            &mut ChaCha8Rng::seed_from_u64(6),
            cost,
            None,
            None,
        ),
    ];
    for result in errors {
        assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
    }
}

/// The final status names the reported design of a genetic search, and the exhaustive search has none.
#[test]
fn final_status_follows_the_reported_design() {
    // The cuts `x <= 0.2` and `x >= 0.6` leave one assignment whose group the linear-program certificate proves
    // empty, so the status is `CertifiedInfeasible`.
    let intervals = [
        DesignBox::new(array![0.0], array![1.0]).unwrap(),
        DesignBox::new(array![0.5], array![1.5]).unwrap(),
    ];
    let genetic = FamilyOptimizationOptions {
        assignment_search: small_genetic(),
        ..FamilyOptimizationOptions::default()
    };
    let overlapping = |options: &FamilyOptimizationOptions| {
        optimize_product_family(
            FamilyGeometry::Boxes {
                boxes: &intervals,
                coordinates: &[0],
            },
            None,
            options,
            &mut ChaCha8Rng::seed_from_u64(7),
            |design, _| Ok(design.sum()),
            None,
            None,
        )
        .unwrap()
    };
    let found = overlapping(&genetic);
    assert!(found.best.is_some());
    assert_eq!(found.final_status, Some(FamilyFinalStatus::Feasible));
    assert_eq!(
        overlapping(&FamilyOptimizationOptions::default()).final_status,
        None
    );
    let unit = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let cut = |anchor: f64, normal: f64| {
        PlanarCut::new(array![anchor], array![normal], array![1.0]).unwrap()
    };
    let excluded = PlanarRegion::new(unit, vec![cut(0.2, -1.0), cut(0.6, 1.0)]).unwrap();
    let regions: [&dyn CandidateRegion; 1] = [&excluded];
    let empty = optimize_product_family(
        FamilyGeometry::Components { regions: &regions },
        None,
        &FamilyOptimizationOptions {
            assignment_search: small_genetic(),
            common_design: CommonDesignOptions {
                check_score_optimization: false,
                ..CommonDesignOptions::default()
            },
            ..FamilyOptimizationOptions::default()
        },
        &mut ChaCha8Rng::seed_from_u64(8),
        |design, _| Ok(design.sum()),
        None,
        None,
    )
    .unwrap();
    assert!(empty.best.is_none());
    assert!(empty.processed_assignments > 0);
    assert_eq!(
        empty.final_status,
        Some(FamilyFinalStatus::CertifiedInfeasible)
    );
}

/// A genetic search whose every entry stops at a finder infeasibility claim reports `FinderInfeasible`.
#[test]
fn genetic_final_status_names_an_unchecked_finder_claim() {
    let region =
        PlanarRegion::new(DesignBox::new(array![0.0], array![1.0]).unwrap(), vec![]).unwrap();
    let regions: [&dyn CandidateRegion; 1] = [&region];
    let mut claim = |_: &[&dyn CandidateRegion]| {
        Ok(CommonDesignResult {
            outcome: SearchOutcome::CertifiedInfeasible,
            design: None,
            score: None,
            bounds: None,
            termination: FamilyTermination::Complete,
            diagnostics: FamilyDiagnostics::default(),
            search: None,
            adapter_output: None,
            evidence: None,
            reason: CommonDesignReason::ConfiguredFinder,
            linear_program: None,
        })
    };
    let mut execution = FamilyExecution {
        common: GroupingExecution {
            finder: Some(&mut claim),
            ..Default::default()
        },
        ..Default::default()
    };
    let result = optimize_product_family_with_execution(
        FamilyGeometry::Components { regions: &regions },
        None,
        &FamilyOptimizationOptions {
            assignment_search: small_genetic(),
            ..FamilyOptimizationOptions::default()
        },
        &mut ChaCha8Rng::seed_from_u64(9),
        |design, _| Ok(design.sum()),
        None,
        None,
        &mut execution,
    )
    .unwrap();
    assert!(result.best.is_none());
    assert_eq!(
        result.final_status,
        Some(FamilyFinalStatus::FinderInfeasible)
    );
    assert!(
        result
            .assignment_results
            .iter()
            .all(|entry| entry.status == SearchOutcome::FinderInfeasible)
    );
}
