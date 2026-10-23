//! Protect prepared family inputs, controlled optimizer adapters, and persistent cache evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_regions::{BoundingBoxRegion, CandidateRegion};
use designopt_sso::family::*;
use ndarray::{ArrayView1, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

/// Propose one region-rejected row, then return a better row without supplying a trusted objective value.
struct PreparedAdapter;

impl FamilyContinuousOptimizer for PreparedAdapter {
    /// Check the supplied prepared start and route every attempted model evaluation through the workflow.
    fn optimize(
        &mut self,
        request: ContinuousOptimizerRequest<'_>,
        _: &mut dyn RngCore,
        evaluate: &mut dyn FnMut(ArrayView1<'_, f64>) -> Result<Option<FamilyTrial>>,
    ) -> Result<ContinuousOptimizerOutput> {
        assert_eq!(request.initial_designs[0], array![0.25]);
        let outside = evaluate(array![1.5].view())?.expect("third admitted evaluation");
        assert!(!outside.feasible);
        Ok(ContinuousOptimizerOutput {
            proposal: Some(array![0.6]),
            reported_iterations: Some(45),
            detail: Some("fixture proposal".into()),
        })
    }
}

/// Bypass a disabled witness search using prepared inputs, while preserving membership and real proposal qualification budgets.
#[test]
fn prepared_component_adapter_qualifies_proposals_and_preserves_the_best_admitted_start()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let region = BoundingBoxRegion::new(DesignBox::new(array![0.0], array![1.0])?)?;
    let regions: [&dyn CandidateRegion; 1] = [&region];
    let assignment = AssignmentScheme::new(vec![0])?;
    for cap in [None, Some(3)] {
        let calls = Cell::new(0_usize);
        let mut adapter = PreparedAdapter;
        let mut execution = FamilyExecution {
            optimizer: Some(&mut adapter),
            ..FamilyExecution::default()
        };
        execution.prepared_assignments.insert(
            assignment.clone(),
            PreparedFamilyAssignment {
                bounds: Some(DesignBox::new(array![-1.0], array![2.0])?),
                initial_design: Some(array![0.25]),
            },
        );
        let options = FamilyOptimizationOptions {
            continuous: ContinuousSearchOptions {
                maximum_evaluations: cap,
                ..ContinuousSearchOptions::default()
            },
            common_design: CommonDesignOptions {
                maximum_classification_cells: Some(0),
                ..CommonDesignOptions::default()
            },
            ..FamilyOptimizationOptions::default()
        };
        let mut constraint = |point: ArrayView1<'_, f64>| {
            Ok(FamilyConstraints {
                inequalities: vec![point[0] - 0.6],
                equalities: vec![],
            })
        };
        let result = optimize_product_family_with_execution(
            FamilyGeometry::Components { regions: &regions },
            Some(std::slice::from_ref(&assignment)),
            &options,
            &mut ChaCha8Rng::seed_from_u64(1),
            |point, _| {
                calls.set(calls.get() + 1);
                Ok((point[0] - 0.75).powi(2))
            },
            Some(&mut constraint),
            None,
            &mut execution,
        )?;
        let best = result.best.expect("prepared start is feasible");
        assert_eq!(
            best.design,
            Some(array![if cap.is_some() { 0.5 } else { 0.6 }])
        );
        assert_eq!(
            best.termination,
            if cap.is_some() {
                FamilyTermination::EvaluationLimit
            } else {
                FamilyTermination::Complete
            }
        );
        assert_eq!(calls.get(), if cap.is_some() { 3 } else { 4 });
        assert_eq!(result.diagnostics.objective_evaluations, calls.get());
        assert_eq!(result.diagnostics.classification_cells, calls.get());
        assert_eq!(result.diagnostics.common_design_searches, 0);
        assert_eq!(best.continuous.expect("continuous evidence").iterations, 0);
        assert_eq!(
            best.adapter_output
                .expect("adapter evidence")
                .reported_iterations,
            Some(45)
        );
    }
    Ok(())
}

/// Reuse earlier answers without invented new work, and invalidate changed preparation, policies, geometry, and opaque revisions.
#[test]
fn persistent_family_cache_reuses_qualified_evidence_and_invalidates_changed_inputs() -> Result<()>
{
    let assignment = AssignmentScheme::new(vec![0])?;
    let boxes = [DesignBox::new(array![0.0], array![1.0])?];
    let options = FamilyOptimizationOptions {
        continuous: ContinuousSearchOptions {
            maximum_iterations: 0,
            ..ContinuousSearchOptions::default()
        },
        ..FamilyOptimizationOptions::default()
    };
    let calls = Cell::new(0_usize);
    let mut cache = FamilySearchCache::default();
    let mut execution = FamilyExecution {
        cache: Some(&mut cache),
        problem_revision: "fixture-cost-v1".into(),
        ..FamilyExecution::default()
    };
    let run = |geometry: FamilyGeometry<'_>,
               options: &FamilyOptimizationOptions,
               execution: &mut FamilyExecution<'_>,
               cost: f64| {
        optimize_product_family_with_execution(
            geometry,
            Some(std::slice::from_ref(&assignment)),
            options,
            &mut ChaCha8Rng::seed_from_u64(2),
            |_, _| {
                calls.set(calls.get() + 1);
                Ok(cost)
            },
            None,
            None,
            execution,
        )
    };
    let first = run(
        FamilyGeometry::Boxes {
            boxes: &boxes,
            coordinates: &[0],
        },
        &options,
        &mut execution,
        1.0,
    )?;
    let original_calls = calls.get();
    let second = run(
        FamilyGeometry::Boxes {
            boxes: &boxes,
            coordinates: &[0],
        },
        &options,
        &mut execution,
        1.0,
    )?;
    assert_eq!(calls.get(), original_calls);
    assert_eq!(second.diagnostics.objective_evaluations, 0);
    assert_eq!(second.diagnostics.assignment_evaluations, 0);
    assert_eq!(second.diagnostics.cache_hits, 1);
    let reused = second.best.expect("cached verified answer");
    assert_eq!(
        reused
            .cached_solve_diagnostics
            .expect("original solve evidence")
            .objective_evaluations,
        first.diagnostics.objective_evaluations
    );
    execution.prepared_assignments.insert(
        assignment.clone(),
        PreparedFamilyAssignment {
            initial_design: Some(array![0.2]),
            ..PreparedFamilyAssignment::default()
        },
    );
    let changed = run(
        FamilyGeometry::Boxes {
            boxes: &boxes,
            coordinates: &[0],
        },
        &options,
        &mut execution,
        1.0,
    )?;
    assert!(changed.diagnostics.objective_evaluations > 0);
    assert_eq!(execution.cache.as_ref().expect("cache").invalidations(), 1);
    execution.problem_revision = "fixture-cost-v2".into();
    let revision = run(
        FamilyGeometry::Boxes {
            boxes: &boxes,
            coordinates: &[0],
        },
        &options,
        &mut execution,
        42.0,
    )?;
    assert_eq!(revision.best.expect("new cost answer").cost, Some(42.0));
    let changed_options = FamilyOptimizationOptions {
        inequality_tolerance: 1e-4,
        ..options.clone()
    };
    let policy = run(
        FamilyGeometry::Boxes {
            boxes: &boxes,
            coordinates: &[0],
        },
        &changed_options,
        &mut execution,
        42.0,
    )?;
    assert!(policy.diagnostics.objective_evaluations > 0);
    let new_boxes = [DesignBox::new(array![0.0], array![2.0])?];
    let geometry = run(
        FamilyGeometry::Boxes {
            boxes: &new_boxes,
            coordinates: &[0],
        },
        &changed_options,
        &mut execution,
        42.0,
    )?;
    assert!(geometry.diagnostics.objective_evaluations > 0);
    let cache = execution.cache.as_ref().expect("cache");
    assert_eq!(cache.invalidations(), 4);
    assert_eq!(cache.len(), 1);
    assert_eq!(cache.diagnostics().objective_evaluations, calls.get());
    Ok(())
}

/// Reject an invalid prepared start before any cost work and require an explicit persistent-cache revision.
#[test]
fn invalid_preparation_and_missing_cache_revision_fail_before_model_work() -> Result<()> {
    let assignment = AssignmentScheme::new(vec![0])?;
    let boxes = [DesignBox::new(array![0.0], array![1.0])?];
    let mut cache = FamilySearchCache::default();
    let mut execution = FamilyExecution {
        cache: Some(&mut cache),
        ..FamilyExecution::default()
    };
    let mut calls = 0;
    for missing_revision in [true, false] {
        if !missing_revision {
            execution.problem_revision = "configured".into();
            execution.prepared_assignments.insert(
                assignment.clone(),
                PreparedFamilyAssignment {
                    bounds: Some(boxes[0].clone()),
                    initial_design: Some(array![2.0]),
                },
            );
        }
        assert!(
            optimize_product_family_with_execution(
                FamilyGeometry::Boxes {
                    boxes: &boxes,
                    coordinates: &[0]
                },
                None,
                &FamilyOptimizationOptions::default(),
                &mut ChaCha8Rng::seed_from_u64(3),
                |_, _| {
                    calls += 1;
                    Ok(1.0)
                },
                None,
                None,
                &mut execution
            )
            .is_err()
        );
    }
    assert_eq!(calls, 0);
    Ok(())
}

/// An unresolved search must remain retryable, and a cancelled witness must not make later invocations stay cancelled.
#[test]
fn persistent_cache_retries_search_misses_and_cancelled_component_witnesses()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let bounds = DesignBox::new(array![0.0], array![1.0])?;
    let boxes = [bounds.clone()];
    let options = FamilyOptimizationOptions {
        continuous: ContinuousSearchOptions {
            maximum_iterations: 0,
            ..ContinuousSearchOptions::default()
        },
        common_design: CommonDesignOptions {
            known_designs: vec![array![0.25], array![0.75]],
            search: ContinuousSearchOptions {
                maximum_iterations: 0,
                ..ContinuousSearchOptions::default()
            },
            ..CommonDesignOptions::default()
        },
        ..FamilyOptimizationOptions::default()
    };
    let mut cache = FamilySearchCache::default();
    let mut execution = FamilyExecution {
        cache: Some(&mut cache),
        problem_revision: "unresolved".into(),
        ..FamilyExecution::default()
    };
    let mut reject = |_: ArrayView1<'_, f64>| {
        Ok(FamilyConstraints {
            inequalities: vec![1.0],
            equalities: vec![],
        })
    };
    for _ in 0..2 {
        let missed = optimize_product_family_with_execution(
            FamilyGeometry::Boxes {
                boxes: &boxes,
                coordinates: &[0],
            },
            None,
            &options,
            &mut ChaCha8Rng::seed_from_u64(4),
            |_, _| Ok(1.0),
            Some(&mut reject),
            None,
            &mut execution,
        )?;
        assert!(missed.best.is_none());
        assert_eq!(missed.diagnostics.assignment_evaluations, 1);
        assert_eq!(missed.diagnostics.objective_evaluations, 1);
        assert!(execution.cache.as_ref().expect("cache").is_empty());
    }
    let region = BoundingBoxRegion::new(bounds)?;
    let regions: [&dyn CandidateRegion; 1] = [&region];
    execution.problem_revision = "cancelled-witness".into();
    let mut cancellation_checks = 0;
    let mut cancel = || {
        cancellation_checks += 1;
        cancellation_checks >= 3
    };
    let cancelled = optimize_product_family_with_execution(
        FamilyGeometry::Components { regions: &regions },
        None,
        &options,
        &mut ChaCha8Rng::seed_from_u64(5),
        |_, _| Ok(1.0),
        None,
        Some(&mut cancel),
        &mut execution,
    )?;
    assert_eq!(cancelled.termination, FamilyTermination::Cancelled);
    assert!(execution.cache.as_ref().expect("cache").is_empty());
    let resumed = optimize_product_family_with_execution(
        FamilyGeometry::Components { regions: &regions },
        None,
        &options,
        &mut ChaCha8Rng::seed_from_u64(5),
        |_, _| Ok(1.0),
        None,
        None,
        &mut execution,
    )?;
    assert!(resumed.best.is_some());
    assert_eq!(resumed.diagnostics.common_design_searches, 1);
    Ok(())
}

/// A small adapter checks each assignment's complete prepared vector in genetic traversal.
struct GroupStartAdapter<'a>(&'a Cell<usize>);

impl FamilyContinuousOptimizer for GroupStartAdapter<'_> {
    /// Return the caller's prepared start; the workflow independently requalifies it.
    fn optimize(
        &mut self,
        request: ContinuousOptimizerRequest<'_>,
        _: &mut dyn RngCore,
        _: &mut dyn FnMut(ArrayView1<'_, f64>) -> Result<Option<FamilyTrial>>,
    ) -> Result<ContinuousOptimizerOutput> {
        assert!(
            request.initial_designs[0]
                .iter()
                .all(|value| *value == 0.25)
        );
        self.0.set(self.0.get() + 1);
        Ok(ContinuousOptimizerOutput {
            proposal: Some(request.initial_designs[0].clone()),
            ..ContinuousOptimizerOutput::default()
        })
    }
}

/// Keep prepared blocks and adapters active for genetic proposals, including duplicate assignments that reuse cached work.
#[test]
fn genetic_family_traversal_uses_prepared_blocks_and_conclusive_assignment_cache() -> Result<()> {
    let boxes = [
        DesignBox::new(array![0.0], array![1.0])?,
        DesignBox::new(array![0.0], array![1.0])?,
    ];
    let calls = Cell::new(0);
    let mut adapter = GroupStartAdapter(&calls);
    let mut execution = FamilyExecution {
        optimizer: Some(&mut adapter),
        ..FamilyExecution::default()
    };
    for assignment in AssignmentIter::new(2, AssignmentOrder::ByGroups) {
        let width = assignment.number_of_groups();
        execution.prepared_assignments.insert(
            assignment,
            PreparedFamilyAssignment {
                bounds: Some(DesignBox::new(
                    ndarray::Array1::zeros(width),
                    ndarray::Array1::ones(width),
                )?),
                initial_design: Some(ndarray::Array1::from_elem(width, 0.25)),
            },
        );
    }
    let options = FamilyOptimizationOptions {
        assignment_search: FamilyAssignmentSearch::Genetic(AssignmentGeneticOptions {
            population_size: 4,
            maximum_generations: 1,
            ..AssignmentGeneticOptions::default()
        }),
        ..FamilyOptimizationOptions::default()
    };
    let result = optimize_product_family_with_execution(
        FamilyGeometry::Boxes {
            boxes: &boxes,
            coordinates: &[0],
        },
        None,
        &options,
        &mut ChaCha8Rng::seed_from_u64(8),
        |point, _| Ok(point.iter().sum()),
        None,
        None,
        &mut execution,
    )?;
    assert!(!result.traversal_complete);
    assert_eq!(calls.get(), 2);
    assert_eq!(result.diagnostics.assignment_evaluations, 2);
    assert!(result.diagnostics.cache_hits > 0);
    assert!(result.best.is_some());
    Ok(())
}

/// Return a finite common-design proposal without supplying a trusted feasibility flag.
struct WitnessAdapter;

impl FamilyContinuousOptimizer for WitnessAdapter {
    /// Confirm an actual finite start exists, then return a bounded proposal for independent qualification.
    fn optimize(
        &mut self,
        request: ContinuousOptimizerRequest<'_>,
        _: &mut dyn RngCore,
        _: &mut dyn FnMut(ArrayView1<'_, f64>) -> Result<Option<FamilyTrial>>,
    ) -> Result<ContinuousOptimizerOutput> {
        assert!(!request.initial_designs.is_empty());
        Ok(ContinuousOptimizerOutput {
            proposal: Some(array![0.75]),
            ..ContinuousOptimizerOutput::default()
        })
    }
}

/// Keep direct common-design inequalities strict while giving family witness adapters the reviewed family tolerances.
#[test]
fn common_design_adapters_preserve_strict_public_and_tolerant_family_qualification()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let region = BoundingBoxRegion::new(DesignBox::new(array![0.0], array![1.0])?)?;
    let regions: [&dyn CandidateRegion; 1] = [&region];
    let options = FamilyOptimizationOptions {
        continuous: ContinuousSearchOptions {
            maximum_iterations: 0,
            ..ContinuousSearchOptions::default()
        },
        common_design: CommonDesignOptions {
            known_designs: vec![array![0.25]],
            ..CommonDesignOptions::default()
        },
        ..FamilyOptimizationOptions::default()
    };
    let mut constraint = |_: ArrayView1<'_, f64>| {
        Ok(FamilyConstraints {
            inequalities: vec![1e-10],
            equalities: vec![],
        })
    };
    let mut adapter = WitnessAdapter;
    let direct = find_common_design_with_optimizer(
        &regions,
        &options.common_design,
        &mut ChaCha8Rng::seed_from_u64(9),
        Some(&mut constraint),
        None,
        Some(&mut adapter),
    )?;
    assert_eq!(direct.outcome, SearchOutcome::SearchMiss);
    assert_eq!(direct.diagnostics.scored_rows, 3);
    assert!(direct.adapter_output.is_some());
    let mut execution = FamilyExecution {
        common_optimizer: Some(&mut adapter),
        ..FamilyExecution::default()
    };
    let family = optimize_product_family_with_execution(
        FamilyGeometry::Components { regions: &regions },
        None,
        &options,
        &mut ChaCha8Rng::seed_from_u64(9),
        |_, _| Ok(1.0),
        Some(&mut constraint),
        None,
        &mut execution,
    )?;
    assert!(family.best.is_some());
    assert_eq!(family.diagnostics.common_design_searches, 1);
    assert_eq!(family.diagnostics.scored_rows, 3);
    Ok(())
}
