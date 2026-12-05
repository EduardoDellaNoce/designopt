//! Protect independent final-proposal verification and call-local family evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_regions::{BoundingBoxRegion, CandidateRegion};
use designopt_sso::family::*;
use ndarray::{Array1, ArrayView1, array};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

/// Observe optional intermediate rows, then propose one caller-controlled final vector.
struct Proposal {
    point: Array1<f64>,
    intermediate: Vec<Array1<f64>>,
}

impl FamilyContinuousOptimizer for Proposal {
    /// Keep raw inequality/equality feedback available without treating observed rows as final proposals.
    fn optimize(
        &mut self,
        _: ContinuousOptimizerRequest<'_>,
        _: &mut dyn RngCore,
        evaluate: &mut dyn FnMut(ArrayView1<'_, f64>) -> Result<Option<FamilyTrial>>,
    ) -> Result<ContinuousOptimizerOutput> {
        for point in &self.intermediate {
            if evaluate(point.view())?.is_none() {
                break;
            }
        }
        Ok(ContinuousOptimizerOutput {
            proposal: Some(self.point.clone()),
            reported_iterations: Some(7),
            detail: Some("controlled proposal".into()),
        })
    }
}

/// Build a finite box with one coordinate.
fn bounds() -> Result<DesignBox> {
    DesignBox::new(array![0.0], array![1.0])
}

/// Final out-of-bound and nonfinite-cost proposals leave the verified start available.
#[test]
fn rejected_final_proposals_retain_verified_start_and_rejection_evidence() -> Result<()> {
    for (point, reason) in [
        (-5e-11, RejectionReason::Bounds),
        (0.9, RejectionReason::InvalidCost),
    ] {
        let mut adapter = Proposal {
            point: array![point],
            intermediate: Vec::new(),
        };
        let mut execution = FamilyExecution {
            optimizer: Some(&mut adapter),
            ..Default::default()
        };
        let result = optimize_product_family_with_execution(
            FamilyGeometry::Boxes {
                boxes: &[bounds()?],
                coordinates: &[0],
            },
            None,
            &FamilyOptimizationOptions::default(),
            &mut ChaCha8Rng::seed_from_u64(1),
            |point, _| {
                Ok(if point[0] > 0.8 {
                    f64::NAN
                } else {
                    point[0].powi(2)
                })
            },
            None,
            None,
            &mut execution,
        )?;
        let best = result.best.expect("verified start survives");
        assert_eq!(best.design, Some(array![0.5]));
        assert_eq!(best.evidence.source, CheckSource::Incumbent);
        assert_eq!(
            best.evidence
                .candidate
                .expect("candidate check")
                .rejection_reason,
            Some(reason)
        );
        assert_eq!(
            best.adapter_output
                .expect("raw solver output")
                .reported_iterations,
            Some(7)
        );
    }
    Ok(())
}

/// An intermediate feasible observation does not replace the returned proposal or an infeasible start.
#[test]
fn common_search_does_not_return_an_intermediate_solver_observation()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let region = BoundingBoxRegion::new(bounds()?)?;
    let mut adapter = Proposal {
        point: array![0.9],
        intermediate: vec![array![0.25]],
    };
    let mut physical = |point: ArrayView1<'_, f64>| Ok(vec![point[0] - 0.3]);
    let result = find_common_design_with_execution(
        &[&region],
        &CommonDesignOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(1),
        &mut CommonDesignExecution {
            constraint: Some(&mut physical),
            optimizer: Some(&mut adapter),
            ..Default::default()
        },
        None,
    )?;
    assert_eq!(result.outcome, SearchOutcome::SearchMiss);
    assert_eq!(result.design, Some(array![0.9]));
    let evidence = result.evidence.expect("independent checks");
    assert_eq!(evidence.source, CheckSource::None);
    assert_eq!(
        evidence.candidate.expect("candidate").rejection_reason,
        Some(RejectionReason::NonlinearInequality)
    );
    Ok(())
}

/// Equal recomputed costs retain the start even when a distinct proposal also passes every check.
#[test]
fn equal_cost_keeps_the_start_and_records_the_accepted_proposal() -> Result<()> {
    let mut adapter = Proposal {
        point: array![0.9],
        intermediate: Vec::new(),
    };
    let mut execution = FamilyExecution {
        optimizer: Some(&mut adapter),
        ..Default::default()
    };
    let result = optimize_product_family_with_execution(
        FamilyGeometry::Boxes {
            boxes: &[bounds()?],
            coordinates: &[0],
        },
        None,
        &FamilyOptimizationOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(1),
        |_, _| Ok(1.0),
        None,
        None,
        &mut execution,
    )?;
    let best = result.best.expect("verified start");
    assert_eq!(best.design, Some(array![0.5]));
    assert_eq!(best.evidence.source, CheckSource::Incumbent);
    assert!(best.evidence.candidate.expect("checked proposal").accepted);
    Ok(())
}

/// Complete-family equalities remain raw and use the same single tolerance as physical inequalities.
#[test]
fn family_equalities_apply_the_absolute_tolerance_once() -> Result<()> {
    for residual in [-1.5e-6, -0.5e-6, 0.5e-6, 1e-6, 1.5e-6] {
        let mut adapter = Proposal {
            point: array![0.9],
            intermediate: Vec::new(),
        };
        let mut complete = |_: ArrayView1<'_, f64>, _: &AssignmentScheme| {
            Ok(FamilyConstraints {
                inequalities: vec![-1.0],
                equalities: vec![residual],
            })
        };
        let mut execution = FamilyExecution {
            optimizer: Some(&mut adapter),
            family_constraint: Some(&mut complete),
            ..Default::default()
        };
        let result = optimize_product_family_with_execution(
            FamilyGeometry::Boxes {
                boxes: &[bounds()?],
                coordinates: &[0],
            },
            None,
            &FamilyOptimizationOptions::default(),
            &mut ChaCha8Rng::seed_from_u64(1),
            |point, _| Ok(-point[0]),
            None,
            None,
            &mut execution,
        )?;
        assert_eq!(
            result.best.is_some(),
            residual.abs() <= DEFAULT_FEASIBILITY_TOLERANCE
        );
        let candidate = &result.candidates.as_ref().expect("retained candidates")[0];
        assert_eq!(
            candidate
                .evidence
                .candidate
                .as_ref()
                .expect("checked final proposal")
                .equality,
            Some(vec![residual])
        );
    }
    let conflict = FamilyOptimizationOptions {
        common_design: CommonDesignOptions {
            feasibility_tolerance: 1e-3,
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(conflict.validate().is_err());
    Ok(())
}

/// Requested duplicate entries consume outer budget while one conclusive solve is reused only within that call.
#[test]
fn assignment_budget_counts_requested_entries_and_memo_answers_stay_call_local() -> Result<()> {
    let shared = AssignmentScheme::new(vec![0, 0])?;
    let separate = AssignmentScheme::new(vec![0, 1])?;
    let assignments = [shared.clone(), shared, separate];
    let calls = Cell::new(0_usize);
    for _ in 0..2 {
        let before = calls.get();
        let result = optimize_product_family(
            FamilyGeometry::Boxes {
                boxes: &[bounds()?, bounds()?],
                coordinates: &[0],
            },
            Some(&assignments),
            &FamilyOptimizationOptions {
                evaluation_budget: Some(2),
                continuous: ContinuousSearchOptions {
                    method: ContinuousSearchMethod::SequentialQuadraticProgramming,
                    maximum_iterations: 0,
                    ..Default::default()
                },
                ..Default::default()
            },
            &mut ChaCha8Rng::seed_from_u64(1),
            |point, _| {
                calls.set(calls.get() + 1);
                Ok(point.dot(&point))
            },
            None,
            None,
        )?;
        assert_eq!(result.processed_assignments, 2);
        assert_eq!(result.diagnostics.assignment_evaluations, 1);
        assert_eq!(result.diagnostics.cache_hits, 1);
        assert_eq!(result.candidates.expect("requested entries").len(), 2);
        assert_eq!(result.assignment_results.len(), 1);
        assert_eq!(result.stop_reason, FamilyStopReason::EvaluationBudget);
        assert!(calls.get() > before, "separate calls perform fresh work");
    }
    Ok(())
}

/// Independent box components consume one requested-entry budget rather than restarting it per component.
#[test]
fn box_component_traversal_shares_the_outer_assignment_budget() -> Result<()> {
    let boxes = [
        DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?,
        DesignBox::new(array![0.0, 0.0], array![1.0, 1.0])?,
    ];
    let mut executions = [FamilyExecution::default(), FamilyExecution::default()];
    let result = optimize_box_product_family_exhaustive(
        &boxes,
        &[vec![0], vec![1]],
        None,
        &FamilyOptimizationOptions {
            evaluation_budget: Some(3),
            continuous: ContinuousSearchOptions {
                method: ContinuousSearchMethod::SequentialQuadraticProgramming,
                maximum_iterations: 0,
                ..Default::default()
            },
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(1),
        |point, _| Ok(point.dot(&point)),
        None,
        None,
        &mut executions,
    )?;
    assert_eq!(result.components[0].processed_assignments, 2);
    assert!(result.components[0].traversal_complete);
    assert_eq!(result.components[1].processed_assignments, 1);
    assert_eq!(
        result.components[1].stop_reason,
        FamilyStopReason::EvaluationBudget
    );
    Ok(())
}

/// Construct one configured finder result. Native verification supplies the actual common bounds and score.
fn finder_answer(outcome: SearchOutcome, design: Option<Array1<f64>>) -> CommonDesignResult {
    CommonDesignResult {
        linear_program: None,
        outcome,
        design,
        score: Some(-1.0),
        bounds: None,
        termination: FamilyTermination::Complete,
        diagnostics: FamilyDiagnostics::default(),
        search: None,
        adapter_output: None,
        evidence: None,
        reason: designopt_sso::family::CommonDesignReason::ConfiguredFinder,
    }
}

/// Search misses are retried by default and reused as cache hits only with `reuse_search_misses`.
#[test]
fn search_misses_are_reused_only_when_enabled()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let boxes = [
        BoundingBoxRegion::new(bounds()?)?,
        BoundingBoxRegion::new(bounds()?)?,
        BoundingBoxRegion::new(bounds()?)?,
        BoundingBoxRegion::new(bounds()?)?,
    ];
    let regions = boxes
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect::<Vec<_>>();
    // Both assignments hold the group {0, 1}; the first one also holds {2, 3}. The last assignment is
    // requested twice. Without reuse, the pairs are searched 2 + 1 + 1 times; with reuse, once each.
    let assignments = [
        AssignmentScheme::new(vec![0, 0, 1, 1])?,
        AssignmentScheme::new(vec![0, 0, 1, 2])?,
        AssignmentScheme::new(vec![0, 0, 1, 2])?,
    ];
    for reuse in [false, true] {
        let pair_searches = Cell::new(0_usize);
        let mut miss = |selected: &[&dyn CandidateRegion]| {
            if selected.len() == 2 {
                pair_searches.set(pair_searches.get() + 1);
            }
            Ok(finder_answer(SearchOutcome::SearchMiss, None))
        };
        let mut execution = FamilyExecution {
            common: GroupingExecution {
                finder: Some(&mut miss),
                ..Default::default()
            },
            ..Default::default()
        };
        let options = FamilyOptimizationOptions {
            continuous: ContinuousSearchOptions {
                method: ContinuousSearchMethod::SequentialQuadraticProgramming,
                maximum_iterations: 0,
                ..Default::default()
            },
            reuse_search_misses: reuse,
            ..Default::default()
        };
        // An unavailable cost leaves every assignment a search miss.
        let result = optimize_product_family_with_execution(
            FamilyGeometry::Components { regions: &regions },
            Some(&assignments),
            &options,
            &mut ChaCha8Rng::seed_from_u64(1),
            |_, _| Ok(f64::INFINITY),
            None,
            None,
            &mut execution,
        )?;
        assert!(result.best.is_none());
        assert!(result.assignment_results.is_empty());
        if reuse {
            assert_eq!(pair_searches.get(), 2);
            assert_eq!(result.diagnostics.assignment_evaluations, 2);
            assert_eq!(result.diagnostics.cache_hits, 2);
        } else {
            assert_eq!(pair_searches.get(), 4);
            assert_eq!(result.diagnostics.assignment_evaluations, 3);
            assert_eq!(result.diagnostics.cache_hits, 0);
        }
    }
    Ok(())
}

/// An exhaustive witness miss continues to the cost solve; a finder infeasibility claim stops its own
/// group and prevents a containing search only with `trust_finder_infeasibility`.
#[test]
fn exhaustive_cost_preparation_continues_after_misses_and_prunes_finder_supersets_only_when_trusted()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let boxes = [
        BoundingBoxRegion::new(bounds()?)?,
        BoundingBoxRegion::new(bounds()?)?,
        BoundingBoxRegion::new(bounds()?)?,
    ];
    let regions = boxes
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect::<Vec<_>>();
    let mut miss = |_: &[&dyn CandidateRegion]| Ok(finder_answer(SearchOutcome::SearchMiss, None));
    let mut execution = FamilyExecution {
        common: GroupingExecution {
            finder: Some(&mut miss),
            ..Default::default()
        },
        ..Default::default()
    };
    let options = FamilyOptimizationOptions {
        continuous: ContinuousSearchOptions {
            method: ContinuousSearchMethod::SequentialQuadraticProgramming,
            maximum_iterations: 0,
            ..Default::default()
        },
        ..Default::default()
    };
    let result = optimize_product_family_with_execution(
        FamilyGeometry::Components {
            regions: &regions[..2],
        },
        Some(&[AssignmentScheme::new(vec![0, 0])?]),
        &options,
        &mut ChaCha8Rng::seed_from_u64(1),
        |point, _| Ok(point.dot(&point)),
        None,
        None,
        &mut execution,
    )?;
    assert_eq!(
        result.best.expect("exhaustive fallback").design,
        Some(array![0.5])
    );
    for trust in [false, true] {
        let searched = Cell::new(0_usize);
        let mut claim = |selected: &[&dyn CandidateRegion]| {
            searched.set(searched.get() + 1);
            Ok(if selected.len() == 2 {
                finder_answer(SearchOutcome::CertifiedInfeasible, None)
            } else {
                finder_answer(SearchOutcome::Feasible, Some(array![0.5]))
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
            Some(&[
                AssignmentScheme::new(vec![0, 0, 1])?,
                AssignmentScheme::new(vec![0, 0, 0])?,
            ]),
            &FamilyOptimizationOptions {
                trust_finder_infeasibility: trust,
                ..options.clone()
            },
            &mut ChaCha8Rng::seed_from_u64(1),
            |_, _| Ok(0.0),
            None,
            None,
            &mut execution,
        )?;
        let candidates = result.candidates.expect("retained candidates");
        assert_eq!(candidates[0].outcome, SearchOutcome::FinderInfeasible);
        assert_eq!(
            candidates[0].evidence.reason,
            Some(SubproblemStopReason::FinderInfeasibleGroup)
        );
        if trust {
            assert_eq!(searched.get(), 1);
            assert_eq!(result.diagnostics.failed_superset_prunes, 1);
            assert_eq!(candidates[1].outcome, SearchOutcome::FinderInfeasible);
            assert!(result.subset_results.iter().any(|subset| {
                subset.members == [0, 1, 2]
                    && subset.result.reason == CommonDesignReason::FinderInfeasibleSubset
            }));
        } else {
            assert_eq!(searched.get(), 2);
            assert_eq!(result.diagnostics.failed_superset_prunes, 0);
            assert_eq!(candidates[1].design, Some(array![0.5]));
        }
    }
    Ok(())
}

/// Read one reference vector file of this crate's test data.
fn reference_vectors(name: &str) -> serde_json::Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    let text = std::fs::read_to_string(&path).expect("reference vector file exists");
    serde_json::from_str(&text).expect("reference vector file is JSON")
}

/// Decode a finite vector of numbers.
fn finite_vector(value: &serde_json::Value) -> Array1<f64> {
    value
        .as_array()
        .expect("number array")
        .iter()
        .map(|entry| entry.as_f64().expect("finite number"))
        .collect()
}

/// Decode `{shape: [rows, columns], data: row-major values}` into its rows.
fn matrix_rows(value: &serde_json::Value) -> Vec<Array1<f64>> {
    let columns = value["shape"][1].as_u64().unwrap() as usize;
    let data = finite_vector(&value["data"]);
    data.as_slice()
        .unwrap()
        .chunks(columns.max(1))
        .take(value["shape"][0].as_u64().unwrap() as usize)
        .map(|row| Array1::from_vec(row.to_vec()))
        .collect()
}

/// The retained-sample step reports its pooled rows and the rows inside every region before the physical check.
#[test]
fn pooled_row_counts_match_reference_vectors() -> Result<()> {
    // Of the 5 known designs, 1.5 and 1.2 lie in both boxes `[0, 2]` and `[1, 3]`. The residual `1.4 - x` does not
    // change the count, because the count precedes the physical check.
    let file = reference_vectors("G061-pooled-row-counts.json");
    for case in file["cases"].as_array().unwrap() {
        let label = case["name"].as_str().unwrap();
        let domain = DesignBox::new(
            finite_vector(&case["domain"]["lower"]),
            finite_vector(&case["domain"]["upper"]),
        )?;
        let regions: Vec<BoundingBoxRegion> = case["boxes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|bounds| {
                BoundingBoxRegion::from_box(
                    domain.clone(),
                    DesignBox::new(
                        finite_vector(&bounds["lower"]),
                        finite_vector(&bounds["upper"]),
                    )
                    .unwrap(),
                )
                .unwrap()
            })
            .collect();
        let views: Vec<&dyn CandidateRegion> = regions
            .iter()
            .map(|region| region as &dyn CandidateRegion)
            .collect();
        let flags = &case["options"];
        let options = CommonDesignOptions {
            known_designs: matrix_rows(&case["known_designs"]),
            check_existing_samples: flags["check_existing_samples"].as_bool().unwrap(),
            check_score_optimization: flags["check_score_optimization"].as_bool().unwrap(),
            check_with_linear_program: flags["check_with_linear_program"].as_bool().unwrap(),
            ..Default::default()
        };
        let rows = &case["physical_residual_rows"];
        let residual_rows = rows
            .get("matrix")
            .map(|matrix| (matrix_rows(matrix), finite_vector(&rows["rhs"])));
        let mut physical = |point: ArrayView1<'_, f64>| -> Result<Vec<f64>> {
            let (coefficients, offsets) = residual_rows.as_ref().expect("residual rows exist");
            Ok(coefficients
                .iter()
                .zip(offsets)
                .map(|(row, offset)| row.dot(&point) - offset)
                .collect())
        };
        let result = find_common_design(
            &views,
            &options,
            &mut ChaCha8Rng::seed_from_u64(11),
            residual_rows
                .is_some()
                .then_some(&mut physical as &mut VariantConstraint<'_>),
            None,
        )?;
        let expected = &case["expected"];
        assert_eq!(
            result.outcome == SearchOutcome::Feasible,
            expected["feasible"].as_bool().unwrap(),
            "{label}"
        );
        assert_eq!(
            result.diagnostics.pooled_rows as u64,
            expected["pooled_rows"].as_u64().unwrap(),
            "{label}"
        );
        assert_eq!(
            result.diagnostics.pooled_member_rows as u64,
            expected["pooled_member_rows"].as_u64().unwrap(),
            "{label}"
        );
    }
    Ok(())
}
