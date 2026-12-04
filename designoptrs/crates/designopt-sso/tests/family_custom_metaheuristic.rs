//! Protect the caller outer assignment search of the family optimization: its bounds, label decoding, memo use, selection, and input errors.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_sso::family::*;
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

/// Three one-dimensional product boxes; only 0 and 1 overlap, so `[0, 0, 1]` is the cheapest feasible assignment.
fn three_intervals() -> Vec<DesignBox> {
    // `[0, 1, 2]` is also feasible, and the other three assignments are certified infeasible.
    [[0.0, 1.0], [0.5, 1.5], [2.0, 3.0]]
        .into_iter()
        .map(|[lower, upper]| DesignBox::new(array![lower], array![upper]).unwrap())
        .collect()
}

/// Select the custom outer search with a small deterministic assignment solve.
fn custom_options() -> FamilyOptimizationOptions {
    FamilyOptimizationOptions {
        assignment_search: FamilyAssignmentSearch::Custom,
        continuous: ContinuousSearchOptions {
            method: ContinuousSearchMethod::CoordinatePoll,
            maximum_iterations: 20,
            ..ContinuousSearchOptions::default()
        },
        ..FamilyOptimizationOptions::default()
    }
}

/// An outer search that evaluates fixed label vectors and selects the cheapest one.
struct FixedProposals {
    proposals: Vec<Vec<usize>>,
    bounds: Option<(Vec<usize>, Vec<usize>)>,
    costs: Vec<f64>,
}

impl AssignmentMetaheuristic for FixedProposals {
    /// Record the bounds, evaluate every proposal in order, and return the first cheapest proposal.
    fn search(
        &mut self,
        objective: &mut dyn FnMut(&[usize]) -> Result<f64>,
        lower_bounds: &[usize],
        upper_bounds: &[usize],
    ) -> Result<AssignmentMetaheuristicResult> {
        self.bounds = Some((lower_bounds.to_vec(), upper_bounds.to_vec()));
        let mut best: Option<(f64, Vec<usize>)> = None;
        for labels in &self.proposals {
            let cost = objective(labels)?;
            self.costs.push(cost);
            if best.as_ref().is_none_or(|(lowest, _)| cost < *lowest) {
                best = Some((cost, labels.clone()));
            }
        }
        Ok(AssignmentMetaheuristicResult {
            assignment_values: best.map(|(_, labels)| labels).unwrap_or_default(),
            output: Some(format!("{} proposals", self.proposals.len())),
        })
    }
}

/// A custom search receives reduced label bounds, decodes reduced and full labels, reuses the memo, and reports its selection.
#[test]
fn custom_search_receives_reduced_bounds_and_returns_its_selection() {
    let boxes = three_intervals();
    // Reduced `[0, 1]` and full `[5, 5, 9]` both mean `[0, 0, 1]` (cost 2), `[1, 0]` and `[0, 0]` are certified
    // infeasible, and `[1, 2]` means `[0, 1, 2]` (cost 3). With the repeated selection, six entries run, four
    // assignments are solved, and two entries are memo hits.
    let mut search = FixedProposals {
        proposals: vec![
            vec![0, 1],
            vec![1, 0],
            vec![5, 5, 9],
            vec![1, 2],
            vec![0, 0],
        ],
        bounds: None,
        costs: Vec::new(),
    };
    let mut execution = FamilyExecution {
        metaheuristic: Some(&mut search),
        ..Default::default()
    };
    let result = optimize_product_family_with_execution(
        FamilyGeometry::Boxes {
            boxes: &boxes,
            coordinates: &[0],
        },
        None,
        &custom_options(),
        &mut ChaCha8Rng::seed_from_u64(3),
        |_: ArrayView1<'_, f64>, assignment: &AssignmentScheme| {
            Ok(assignment.number_of_groups() as f64)
        },
        None,
        None,
        &mut execution,
    )
    .unwrap();
    // The metaheuristic returns to the execution record after the call.
    assert!(execution.metaheuristic.is_some());
    drop(execution);
    assert_eq!(search.bounds, Some((vec![0, 0], vec![1, 2])));
    assert_eq!(
        search.costs,
        vec![2.0, f64::INFINITY, 2.0, 3.0, f64::INFINITY]
    );
    let selected = result.selected_assignment.as_ref().expect("a selection");
    assert_eq!(selected.groups(), &[0, 0, 1]);
    assert_eq!(result.metaheuristic_output.as_deref(), Some("5 proposals"));
    let best = result.best.as_ref().expect("a verified candidate");
    assert_eq!(best.assignment.groups(), &[0, 0, 1]);
    assert_eq!(best.cost, Some(2.0));
    assert_eq!(result.processed_assignments, 6);
    assert_eq!(result.diagnostics.assignment_evaluations, 4);
    assert_eq!(result.diagnostics.cache_hits, 2);
    assert_eq!(result.assignment_results.len(), 4);
    assert_eq!(result.candidates.as_ref().map(Vec::len), Some(6));
    assert_eq!(result.termination, FamilyTermination::Complete);
}

/// An outer search that makes one proposal, ignores its error, and then asks once more.
struct IgnoresErrors {
    proposal: Vec<usize>,
    later: Option<Result<f64>>,
}

impl AssignmentMetaheuristic for IgnoresErrors {
    /// Evaluate the proposal, drop its result, evaluate valid labels, and select those labels.
    fn search(
        &mut self,
        objective: &mut dyn FnMut(&[usize]) -> Result<f64>,
        _lower_bounds: &[usize],
        _upper_bounds: &[usize],
    ) -> Result<AssignmentMetaheuristicResult> {
        let _ignored = objective(&self.proposal);
        self.later = Some(objective(&[0, 1]));
        Ok(AssignmentMetaheuristicResult {
            assignment_values: vec![0, 1],
            output: None,
        })
    }
}

/// Invalid outer-search labels are input errors of the family call, also when the search ignores them.
#[test]
fn invalid_custom_labels_are_returned_as_input_errors() {
    // The later objective call returns the error again and does no work, so the cost never runs.
    let boxes = three_intervals();
    let run = |execution: &mut FamilyExecution<'_>, cost_calls: &Cell<usize>| {
        optimize_product_family_with_execution(
            FamilyGeometry::Boxes {
                boxes: &boxes,
                coordinates: &[0],
            },
            None,
            &custom_options(),
            &mut ChaCha8Rng::seed_from_u64(3),
            |_: ArrayView1<'_, f64>, assignment: &AssignmentScheme| {
                cost_calls.set(cost_calls.get() + 1);
                Ok(assignment.number_of_groups() as f64)
            },
            None,
            None,
            execution,
        )
    };
    for (proposal, message) in [
        (
            vec![0, 3],
            "metaheuristic assignment is outside its integer bounds",
        ),
        (
            vec![0, 0, 0, 0],
            "metaheuristic assignment has the wrong number of entries",
        ),
    ] {
        let mut search = IgnoresErrors {
            proposal,
            later: None,
        };
        let cost_calls = Cell::new(0);
        let result = run(
            &mut FamilyExecution {
                metaheuristic: Some(&mut search),
                ..Default::default()
            },
            &cost_calls,
        );
        assert_eq!(
            result.err(),
            Some(DesignOptError::InvalidInput(message.into()))
        );
        assert_eq!(
            search.later,
            Some(Err(DesignOptError::InvalidInput(message.into())))
        );
        assert_eq!(cost_calls.get(), 0);
    }
    let mut invalid_selection = |_: &mut dyn FnMut(&[usize]) -> Result<f64>,
                                 _: &[usize],
                                 _: &[usize]|
     -> Result<AssignmentMetaheuristicResult> {
        Ok(AssignmentMetaheuristicResult {
            assignment_values: vec![2, 0],
            output: None,
        })
    };
    let cost_calls = Cell::new(0);
    let result = run(
        &mut FamilyExecution {
            metaheuristic: Some(&mut invalid_selection),
            ..Default::default()
        },
        &cost_calls,
    );
    assert_eq!(
        result.err(),
        Some(DesignOptError::InvalidInput(
            "metaheuristic assignment is outside its integer bounds".into()
        ))
    );
    assert_eq!(cost_calls.get(), 0);
}

/// A metaheuristic and the custom search must come together in every family entry point, before any model call.
#[test]
fn a_metaheuristic_requires_the_custom_search() {
    let boxes = three_intervals();
    let geometry = || FamilyGeometry::Boxes {
        boxes: &boxes,
        coordinates: &[0],
    };
    let searches = Cell::new(0);
    let mut never = |_: &mut dyn FnMut(&[usize]) -> Result<f64>,
                     _: &[usize],
                     _: &[usize]|
     -> Result<AssignmentMetaheuristicResult> {
        searches.set(searches.get() + 1);
        Ok(AssignmentMetaheuristicResult::default())
    };
    let cost_calls = Cell::new(0);
    let cost = |_: ArrayView1<'_, f64>, _: &AssignmentScheme| {
        cost_calls.set(cost_calls.get() + 1);
        Ok(1.0)
    };
    let missing = "assignment_search custom needs FamilyExecution::metaheuristic";
    let unused = "FamilyExecution::metaheuristic needs assignment_search custom";
    let rng = || ChaCha8Rng::seed_from_u64(3);

    let result = optimize_product_family_with_execution(
        geometry(),
        None,
        &custom_options(),
        &mut rng(),
        cost,
        None,
        None,
        &mut FamilyExecution::default(),
    );
    assert_eq!(
        result.err(),
        Some(DesignOptError::InvalidInput(missing.into()))
    );

    let result = optimize_product_family_with_execution(
        geometry(),
        None,
        &FamilyOptimizationOptions::default(),
        &mut rng(),
        cost,
        None,
        None,
        &mut FamilyExecution {
            metaheuristic: Some(&mut never),
            ..Default::default()
        },
    );
    assert_eq!(
        result.err(),
        Some(DesignOptError::InvalidInput(unused.into()))
    );

    let genetic = FamilyOptimizationOptions {
        assignment_search: FamilyAssignmentSearch::Genetic(AssignmentGeneticOptions::default()),
        ..FamilyOptimizationOptions::default()
    };
    let result = optimize_product_family_runs(
        geometry(),
        &genetic,
        &mut [rng()],
        cost,
        None,
        None,
        &mut FamilyExecution {
            metaheuristic: Some(&mut never),
            ..Default::default()
        },
        None,
    );
    assert_eq!(
        result.err(),
        Some(DesignOptError::InvalidInput(unused.into()))
    );

    let result = optimize_box_product_family_exhaustive(
        &boxes,
        &[vec![0], vec![0]],
        None,
        &FamilyOptimizationOptions::default(),
        &mut rng(),
        cost,
        None,
        None,
        &mut [
            FamilyExecution::default(),
            FamilyExecution {
                metaheuristic: Some(&mut never),
                ..Default::default()
            },
        ],
    );
    assert_eq!(
        result.err(),
        Some(DesignOptError::InvalidInput(unused.into()))
    );

    let explicit = [AssignmentScheme::new(vec![0, 0, 1]).unwrap()];
    let result = optimize_product_family_with_execution(
        geometry(),
        Some(&explicit),
        &custom_options(),
        &mut rng(),
        cost,
        None,
        None,
        &mut FamilyExecution {
            metaheuristic: Some(&mut never),
            ..Default::default()
        },
    );
    assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
    assert_eq!(searches.get(), 0);
    assert_eq!(cost_calls.get(), 0);
}
