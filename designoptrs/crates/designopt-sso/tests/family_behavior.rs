//! Protect finite family search, exact intersections, canonical enumeration, and truthful work signals.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_regions::{
    BoundingBoxRegion, CandidateRegion, GeometryWorkPolicy, RegionClassification, RegionDefinition,
    RegionResult,
};
use designopt_sso::family::*;
use ndarray::{Array1, ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Construct one finite one-dimensional box from ordered endpoints.
fn interval_box(lower: f64, upper: f64) -> Result<DesignBox> {
    DesignBox::new(array![lower], array![upper])
}

/// Use a small deterministic coordinate search for analytical fixtures.
fn small_search() -> ContinuousSearchOptions {
    ContinuousSearchOptions {
        method: ContinuousSearchMethod::CoordinatePoll,
        maximum_iterations: 80,
        ..ContinuousSearchOptions::default()
    }
}

/// Build three component boxes with exactly one overlapping pair.
fn three_regions() -> std::result::Result<Vec<BoundingBoxRegion>, Box<dyn std::error::Error>> {
    [[0.0, 1.0], [0.5, 1.5], [2.0, 3.0]]
        .into_iter()
        .map(|[lower, upper]| Ok(BoundingBoxRegion::new(interval_box(lower, upper)?)?))
        .collect()
}

/// Enumerate each small set partition once and prune only groups that cannot match an allowed pattern.
#[test]
fn canonical_partitions_are_lazy_complete_and_restricted_by_whole_group_patterns() -> Result<()> {
    let schemes = all_assignment_schemes(3, AssignmentOrder::ByGroups)?;
    assert_eq!(
        schemes
            .iter()
            .map(|value| value.groups().to_vec())
            .collect::<Vec<_>>(),
        vec![
            vec![0, 0, 0],
            vec![0, 0, 1],
            vec![0, 1, 0],
            vec![0, 1, 1],
            vec![0, 1, 2]
        ]
    );
    assert_eq!(bell_number(0)?, 1);
    assert_eq!(bell_number(3)?, 5);
    assert_eq!(stirling_numbers(3)?, vec![1, 3, 1]);
    assert_eq!(
        all_assignment_schemes(3, AssignmentOrder::ByGroups)?.len(),
        5
    );
    let prefix = AssignmentIter::new(80, AssignmentOrder::ByGroups)
        .take(2)
        .collect::<Vec<_>>();
    assert_eq!(prefix[0].number_of_groups(), 1);
    assert_eq!(prefix[1].number_of_groups(), 2);
    let patterns = vec![
        vec![true, true, false],
        vec![false, false, true],
        vec![true, false, false],
        vec![false, true, false],
    ];
    let restricted =
        AssignmentIter::restricted(3, &patterns, AssignmentOrder::ByGroups)?.collect::<Vec<_>>();
    assert_eq!(
        restricted
            .iter()
            .map(|value| value.groups().to_vec())
            .collect::<Vec<_>>(),
        vec![vec![0, 0, 1], vec![0, 1, 2]]
    );
    assert!(AssignmentScheme::new(vec![0, 2]).is_err());
    assert_eq!(
        AssignmentScheme::canonicalize(&[8, 3, 8]).groups(),
        &[0, 1, 0]
    );
    Ok(())
}

/// Preserve Boolean-product pattern order and map row values to canonical shared-group blocks.
#[test]
fn commonality_patterns_and_packed_group_values_preserve_member_order() -> Result<()> {
    let patterns = all_commonality_patterns(3, false)?;
    assert_eq!(
        patterns,
        vec![
            vec![true, true, true],
            vec![false, true, true],
            vec![true, false, true],
            vec![true, true, false],
            vec![false, false, true],
            vec![false, true, false],
            vec![true, false, false],
        ]
    );
    assert_eq!(
        BinaryVectorIter::new(3, 2).collect::<Vec<_>>(),
        vec![
            vec![true, true, false],
            vec![true, false, true],
            vec![false, true, true]
        ]
    );
    assert!(all_commonality_patterns(1, true,)?.is_empty());
    let assignment = AssignmentScheme::new(vec![0, 0, 1])?;
    let values = array![[30.0], [21.0], [22.0], [23.0], [10.0], [11.0], [12.0]];
    assert_eq!(
        vectors_for_assignment_scheme(&assignment, &patterns, values.view())?,
        array![23.0, 10.0]
    );
    Ok(())
}

/// Keep exact group intersections when a later coordinate removes an earlier endpoint's owner.
#[test]
fn greedy_box_grouping_reports_exact_intersections_after_later_coordinate_pruning() -> Result<()> {
    let a = DesignBox::new(array![0.0, 2.0], array![3.0, 3.0])?;
    let b = DesignBox::new(array![2.0, 0.0], array![3.0, 1.0])?;
    let grouped = group_boxes(&[a.clone(), b, a.clone()], Some(&[vec![0, 1]]))?;
    assert_eq!(grouped[0].assignment.groups(), &[0, 1, 0]);
    assert_eq!(grouped[0].shared_boxes[0], a);
    assert!(!grouped[0].minimum_group_count_certified);
    let intervals = group_intervals(&[[0.0, 1.0], [1.0, 2.0], [3.0, 4.0]])?;
    assert_eq!(intervals.assignment.groups(), &[0, 0, 1]);
    assert!(intervals.minimum_group_count_certified);
    assert_eq!(intervals.shared_boxes[0], interval_box(1.0, 1.0)?);
    Ok(())
}

/// A custom region that rejects every point while its scores stay negative, so ranking cannot override membership.
#[derive(Clone)]
struct RejectingRegion {
    bounds: DesignBox,
}

impl CandidateRegion for RejectingRegion {
    /// Return the finite outer domain.
    fn bounds(&self) -> &DesignBox {
        &self.bounds
    }
    /// Return a certified containing box, despite the empty accepted set.
    fn sampling_box(&self) -> &DesignBox {
        &self.bounds
    }
    /// Certify the fixture's finite outer box. The empty accepted set lies inside every box.
    fn membership_box(&self) -> Option<&DesignBox> {
        Some(&self.bounds)
    }
    /// Return no stored candidate evidence.
    fn definition(&self) -> Option<&RegionDefinition> {
        None
    }
    /// Return one rejecting label and misleading negative score per supplied row.
    fn classify(&self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        Ok(RegionClassification {
            is_inside: Array1::from_elem(samples.nrows(), false),
            score: Array1::from_elem(samples.nrows(), -1.0),
        })
    }
    /// This fixture does not provide an exact geometric measure.
    fn exact_measure(&self, _: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        Ok(None)
    }
    /// Preserve the fixture during unused growth requests.
    fn expanded(&self, _: f64, _: &GeometryWorkPolicy) -> RegionResult<Self> {
        Ok(self.clone())
    }
}

/// Exhausted random sampling returns the accepted groups and the unresolved variants.
#[test]
fn random_grouping_keeps_accepted_groups_when_sampling_is_exhausted()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let wide = BoundingBoxRegion::new(interval_box(0.0, 1.0)?)?;
    let upper = BoundingBoxRegion::new(interval_box(0.5, 1.0)?)?;
    // Rows at the envelope's lower corner: 0 in the first pass, 0.5 in the second.
    let mut attempts = 0_usize;
    let mut sampler = |envelope: &DesignBox, rows: usize, _rng: &mut dyn rand::RngCore| {
        attempts += 1;
        Ok(ndarray::Array2::from_elem((rows, 1), envelope.lower()[0]))
    };
    // The physical filter rejects every row above 0.2, so the second pass finds no accepted row.
    let mut constraint = |design: ArrayView1<'_, f64>| Ok(vec![design[0] - 0.2]);
    let result = random_compatible_groups(
        &[&wide, &upper],
        &RandomGroupingOptions {
            number_samples: 2,
            maximum_sampling_attempts: 2,
            ..RandomGroupingOptions::default()
        },
        &mut ChaCha8Rng::seed_from_u64(7),
        &mut RandomGroupingExecution {
            constraint: Some(&mut constraint),
            sampler: Some(&mut sampler),
        },
        None,
    )?;
    assert_eq!(attempts, 3);
    assert_eq!(result.termination, FamilyTermination::SamplingExhausted);
    assert_eq!(result.stop_reason, FamilyStopReason::SamplingExhausted);
    assert_eq!(result.variant_indices, vec![0]);
    assert_eq!(result.unresolved_variants, vec![1]);
    assert_eq!(result.designs[0][0], 0.0);
    Ok(())
}

/// Invalid known designs raise an input error also when the region bounds are disjoint.
#[test]
fn invalid_known_designs_raise_before_the_disjoint_bounds_return()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let first = BoundingBoxRegion::new(interval_box(0.0, 1.0)?)?;
    let disjoint = BoundingBoxRegion::new(interval_box(2.0, 3.0)?)?;
    for known in [array![f64::NAN], array![0.0, 0.0]] {
        let result = find_common_design(
            &[&first, &disjoint],
            &CommonDesignOptions {
                known_designs: vec![known],
                ..CommonDesignOptions::default()
            },
            &mut ChaCha8Rng::seed_from_u64(7),
            None,
            None,
        );
        assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
    }
    Ok(())
}

/// Separate exact empty-intersection proofs from finite misses and verify inclusive touching-point witnesses.
#[test]
fn common_design_distinguishes_empty_boxes_search_misses_and_verified_boundary_witnesses()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let first = BoundingBoxRegion::new(interval_box(0.0, 1.0)?)?;
    let disjoint = BoundingBoxRegion::new(interval_box(2.0, 3.0)?)?;
    let empty = find_common_design(
        &[&first, &disjoint],
        &CommonDesignOptions::default(),
        &mut rng,
        None,
        None,
    )?;
    assert_eq!(empty.outcome, SearchOutcome::CertifiedInfeasible);
    assert_eq!(empty.diagnostics.classification_cells, 0);
    let touching = BoundingBoxRegion::new(interval_box(1.0, 2.0)?)?;
    let boundary = find_common_design(
        &[&first, &touching],
        &CommonDesignOptions::default(),
        &mut rng,
        None,
        None,
    )?;
    assert_eq!(boundary.outcome, SearchOutcome::Feasible);
    assert_eq!(boundary.design, Some(array![1.0]));
    let reject = RejectingRegion {
        bounds: interval_box(0.0, 1.0)?,
    };
    let mut settings = CommonDesignOptions::default();
    settings.search.maximum_evaluations = Some(1);
    let missed = find_common_design(&[&reject], &settings, &mut rng, None, None)?;
    assert_eq!(missed.outcome, SearchOutcome::SearchMiss);
    assert!(missed.design.is_none());
    // The single evaluation is reserved for the start check, whose membership test rejects the start.
    assert_eq!(missed.diagnostics.scored_rows, 0);
    assert_eq!(missed.diagnostics.classification_cells, 1);
    Ok(())
}

/// Verify full covers under each selection method and retain unresolved original indices after a work stop.
#[test]
fn grouping_methods_return_verified_covers_and_explicit_unresolved_variants()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let regions = three_regions()?;
    let queries = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect::<Vec<_>>();
    let mut settings = CommonDesignOptions::default();
    settings.search.stop_when_feasible = true;
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let result = clique_compatible_groups(
        &queries,
        CliqueSelectionMethod::RepeatSearch,
        &settings,
        &GroupingOptions::default(),
        &mut rng,
        &mut GroupingExecution::default(),
        None,
    )?;
    assert_eq!(result.assignment.groups(), &[0, 0, 1]);
    for method in [
        CliqueSelectionMethod::RepeatSearch,
        CliqueSelectionMethod::DepthLevel,
        CliqueSelectionMethod::PureBacktracking,
    ] {
        let cover = clique_compatible_groups(
            &queries,
            method,
            &settings,
            &GroupingOptions::default(),
            &mut rng,
            &mut GroupingExecution::default(),
            None,
        )?;
        assert!(cover.complete());
        assert_eq!(cover.assignment.number_of_groups(), 2);
        for (variant, region) in queries.iter().enumerate() {
            let point = &cover.designs[cover.assignment.groups()[variant]];
            assert!(
                region
                    .classify(point.view().insert_axis(ndarray::Axis(0)))?
                    .is_inside[0]
            );
        }
    }
    let capped = clique_compatible_groups(
        &queries,
        CliqueSelectionMethod::RepeatSearch,
        &settings,
        &GroupingOptions {
            evaluation_budget: Some(0),
            ..GroupingOptions::default()
        },
        &mut rng,
        &mut GroupingExecution::default(),
        None,
    )?;
    assert_eq!(capped.unresolved_variants, vec![0, 1, 2]);
    assert!(capped.assignment.groups().is_empty());
    assert_eq!(capped.diagnostics.common_design_searches, 0);
    assert_eq!(capped.termination, FamilyTermination::CommonDesignLimit);
    let sampled = random_compatible_groups(
        &queries,
        &RandomGroupingOptions {
            number_samples: 256,
            ..RandomGroupingOptions::default()
        },
        &mut rng,
        &mut RandomGroupingExecution::default(),
        None,
    )?;
    assert!(sampled.complete());
    assert_eq!(sampled.assignment.groups(), &[0, 0, 1]);
    Ok(())
}

/// Next-level commonality patterns descend, true before false, so a budget stop tests the patterns of DesignOptPy.
#[test]
fn next_level_commonality_patterns_descend() -> Result<()> {
    assert_eq!(
        increase_binary_cardinality(&[vec![false, false, true]])?,
        vec![vec![true, false, true], vec![false, true, true]]
    );
    Ok(())
}

/// Minimize an analytical shared-component cost and compare diagnostic objective counts with actual callback calls.
#[test]
fn exhaustive_family_cost_search_finds_analytic_shared_design_and_counts_real_callback_work()
-> Result<()> {
    let boxes = vec![
        interval_box(0.0, 2.0)?,
        interval_box(1.0, 3.0)?,
        interval_box(4.0, 5.0)?,
    ];
    let options = FamilyOptimizationOptions {
        continuous: small_search(),
        ..FamilyOptimizationOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(1);
    let mut calls = 0_usize;
    let result = optimize_product_family(
        FamilyGeometry::Boxes {
            boxes: &boxes,
            coordinates: &[0],
        },
        None,
        &options,
        &mut rng,
        |point, assignment| {
            calls += 1;
            Ok(assignment.number_of_groups() as f64 + point.dot(&point))
        },
        None,
        None,
    )?;
    assert!(result.traversal_complete);
    assert_eq!(result.diagnostics.assignment_evaluations, 5);
    assert_eq!(result.diagnostics.objective_evaluations, calls);
    let best = result
        .best
        .expect("analytical fixture has a feasible partition");
    assert_eq!(best.assignment.groups(), &[0, 0, 1]);
    assert_eq!(best.design, Some(array![1.0, 4.0]));
    assert_eq!(best.cost, Some(19.0));
    let capped = optimize_product_family(
        FamilyGeometry::Boxes {
            boxes: &boxes,
            coordinates: &[0],
        },
        None,
        &FamilyOptimizationOptions {
            evaluation_budget: Some(1),
            ..options
        },
        &mut rng,
        |point, _| Ok(point.dot(&point)),
        None,
        None,
    )?;
    assert!(!capped.traversal_complete);
    assert_eq!(capped.termination, FamilyTermination::AssignmentLimit);
    assert_eq!(capped.diagnostics.assignment_evaluations, 1);
    assert!(capped.best.is_none());
    Ok(())
}

/// Retain verified component designs while reporting genetic assignment search as heuristic traversal.
#[test]
fn component_family_constraints_and_genetic_search_keep_truthful_heuristic_signals()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let regions = three_regions()?;
    let queries = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect::<Vec<_>>();
    let mut common = CommonDesignOptions::default();
    common.search.stop_when_feasible = true;
    let options = FamilyOptimizationOptions {
        continuous: small_search(),
        common_design: common,
        assignment_search: FamilyAssignmentSearch::Genetic(AssignmentGeneticOptions {
            population_size: 8,
            generations: 3,
            mutation_probability: Some(0.4),
            tournament_size: 2,
            ..Default::default()
        }),
        ..FamilyOptimizationOptions::default()
    };
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    let result = optimize_product_family(
        FamilyGeometry::Components { regions: &queries },
        None,
        &options,
        &mut rng,
        |_, assignment| Ok(assignment.number_of_groups() as f64),
        None,
        None,
    )?;
    assert!(!result.traversal_complete);
    let best = result
        .best
        .expect("all-singleton assignment supplies a feasible start");
    let design = best.design.expect("best candidate has a verified design");
    for (variant, region) in queries.iter().enumerate() {
        let value = design[best.assignment.groups()[variant]];
        assert!(region.classify(array![[value]].view())?.is_inside[0]);
    }
    Ok(())
}

/// The low-level bounded search rejects sequential quadratic programming before any evaluation.
#[test]
fn bounded_search_rejects_sequential_quadratic_programming_at_entry() -> Result<()> {
    let bounds = interval_box(0.0, 1.0)?;
    // Zero iterations would end the search after the starts if the method were checked late.
    let settings = ContinuousSearchOptions {
        method: ContinuousSearchMethod::SequentialQuadraticProgramming,
        maximum_iterations: 0,
        ..ContinuousSearchOptions::default()
    };
    let mut calls = 0_usize;
    let result = search_bounded(
        &bounds,
        &[array![0.5]],
        &settings,
        &mut ChaCha8Rng::seed_from_u64(1),
        |_point| {
            calls += 1;
            Ok((0.0, true, 0.0))
        },
        None,
    );
    assert!(matches!(result, Err(DesignOptError::InvalidInput(_))));
    assert_eq!(calls, 0);
    Ok(())
}

/// Evolve finite bounded designs reproducibly and stop before exceeding the actual callback-row cap.
#[test]
fn differential_evolution_replays_and_caps_real_candidate_evaluations() -> Result<()> {
    let bounds = interval_box(0.0, 1.0)?;
    let settings = ContinuousSearchOptions {
        population_per_dimension: 8,
        maximum_iterations: 60,
        retain_history: true,
        ..ContinuousSearchOptions::default()
    };
    let mut first_rng = ChaCha8Rng::seed_from_u64(55);
    let first = search_bounded(
        &bounds,
        &[],
        &settings,
        &mut first_rng,
        |point| Ok(((point[0] - 0.7).powi(2), true, 0.0)),
        None,
    )?;
    let mut second_rng = ChaCha8Rng::seed_from_u64(55);
    let second = search_bounded(
        &bounds,
        &[],
        &settings,
        &mut second_rng,
        |point| Ok(((point[0] - 0.7).powi(2), true, 0.0)),
        None,
    )?;
    let optimum = first.best.expect("all finite bounded rows are feasible");
    assert!(optimum.objective < 1e-6);
    assert_eq!(Some(optimum.design), second.best.map(|trial| trial.design));
    let mut calls = 0_usize;
    let capped = search_bounded(
        &bounds,
        &[],
        &ContinuousSearchOptions {
            maximum_evaluations: Some(19),
            ..settings
        },
        &mut first_rng,
        |point| {
            calls += 1;
            assert!((0.0..=1.0).contains(&point[0]));
            Ok(((point[0] - 0.7).powi(2), true, 0.0))
        },
        None,
    )?;
    assert_eq!(calls, 19);
    assert_eq!(capped.evaluations, calls);
    assert_eq!(capped.termination, FamilyTermination::EvaluationLimit);
    assert_eq!(capped.history.expect("retention enabled").len(), calls);
    Ok(())
}

/// Group coverage columns precede the raw physical inequalities, with no equality flattening.
#[test]
fn component_constraint_columns_keep_coverage_before_raw_physical_inequalities()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let regions = three_regions()?;
    let refs = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect::<Vec<_>>();
    let assignment = AssignmentScheme::new(vec![0, 0, 1])?;
    let mut physical = |point: ArrayView1<'_, f64>| Ok(vec![point[0] - 2.0]);
    let values = component_product_family_constraints(
        array![[0.75, 2.5], [0.25, 2.5]].view(),
        &refs,
        &assignment,
        true,
        Some(&mut physical),
    )?;
    assert_eq!(values.dim(), (2, 4));
    assert!(values[[0, 0]] <= 0.0 && values[[0, 1]] <= 0.0);
    assert_eq!(values[[0, 2]], -1.25);
    assert_eq!(values[[0, 3]], 0.5);
    assert!(values[[1, 0]] > 0.0);
    Ok(())
}

/// Restricted enumeration returns a truthful state-budget prefix shared by independent component types.
#[test]
fn restricted_state_budget_is_shared_and_reports_the_next_unadmitted_search() -> Result<()> {
    let eye = (0..8)
        .map(|i| (0..8).map(|j| i == j).collect())
        .collect::<Vec<Vec<bool>>>();
    let complete = restricted_assignment_schemes(
        &[8],
        std::slice::from_ref(&eye),
        AssignmentOrder::ByGroups,
        None,
    )?;
    assert_eq!(complete.visited_states, 8);
    assert!(complete.complete);
    let partial = restricted_assignment_schemes(&[8], &[eye], AssignmentOrder::ByGroups, Some(7))?;
    assert_eq!(partial.visited_states, 7);
    assert!(!partial.complete);
    assert!(partial.schemes_by_component[0].is_empty());
    let second = (0..3)
        .map(|i| (0..3).map(|j| i == j).collect())
        .collect::<Vec<Vec<bool>>>();
    let shared = restricted_assignment_schemes(
        &[8, 3],
        &[vec![vec![true; 8]], second],
        AssignmentOrder::ByGroups,
        Some(8),
    )?;
    assert_eq!(shared.schemes_by_component[0][0].groups(), &[0; 8]);
    assert!(shared.schemes_by_component[1].is_empty());
    assert_eq!(shared.visited_states, 8);
    Ok(())
}

/// Restricted enumeration of zero variants returns the empty partition, as unrestricted enumeration does.
#[test]
fn restricted_search_of_zero_variants_returns_the_empty_partition() -> Result<()> {
    let unrestricted = enumerate_assignment_schemes(0, AssignmentOrder::ByGroups, None)?;
    for rows in [vec![], vec![vec![]]] {
        let result = restricted_assignment_schemes(&[0], &[rows], AssignmentOrder::ByGroups, None)?;
        assert_eq!(
            result.schemes_by_component,
            vec![unrestricted.schemes.clone()]
        );
        assert_eq!(unrestricted.schemes.len(), 1);
        assert!(result.complete);
        assert_eq!(result.visited_states, 1);
    }
    Ok(())
}

/// An untrusted finder claim on a pair stays unresolved for supersets; a trusted one prunes them.
#[test]
fn finder_infeasible_pair_decides_supersets_only_when_trusted()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let boxes = [
        BoundingBoxRegion::new(interval_box(0.0, 1.0)?)?,
        BoundingBoxRegion::new(interval_box(0.0, 1.0)?)?,
        BoundingBoxRegion::new(interval_box(0.0, 1.0)?)?,
    ];
    let regions = boxes
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect::<Vec<_>>();
    for trust in [false, true] {
        let triples = std::cell::Cell::new(0_usize);
        // Claim the pair (0, 1) infeasible; witness every other subset at 0.5.
        let mut finder = |selected: &[&dyn CandidateRegion]| {
            if selected.len() == 3 {
                triples.set(triples.get() + 1);
            }
            let claimed = selected.len() == 2
                && std::ptr::addr_eq(selected[0], regions[0])
                && std::ptr::addr_eq(selected[1], regions[1]);
            Ok(CommonDesignResult {
                outcome: if claimed {
                    SearchOutcome::CertifiedInfeasible
                } else {
                    SearchOutcome::Feasible
                },
                design: (!claimed).then(|| array![0.5]),
                score: Some(-1.0),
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
        let mut execution = GroupingExecution {
            finder: Some(&mut finder),
            ..Default::default()
        };
        let options = GroupingOptions {
            trust_finder_infeasibility: trust,
            ..GroupingOptions::default()
        };
        let common = CommonDesignOptions::default();
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let validation = validate_component_commonality(
            &regions,
            None,
            &common,
            &options,
            &mut rng,
            &mut execution,
            None,
        )?;
        let pair = vec![vec![true, true, false]];
        assert!(validation.subset_results.iter().any(|subset| {
            subset.members == [0, 1] && subset.result.outcome == SearchOutcome::FinderInfeasible
        }));
        let grouping = clique_compatible_groups(
            &regions,
            CliqueSelectionMethod::RepeatSearch,
            &common,
            &options,
            &mut rng,
            &mut execution,
            None,
        )?;
        if trust {
            assert_eq!(validation.failed_patterns, pair);
            assert_eq!(validation.number_pruned, 1);
            assert_eq!(triples.get(), 0);
            assert_eq!(grouping.assignment.number_of_groups(), 2);
        } else {
            assert_eq!(validation.unresolved_patterns, pair);
            assert!(validation.failed_patterns.is_empty());
            assert_eq!(triples.get(), 2);
            assert_eq!(grouping.assignment.groups(), &[0, 0, 0]);
        }
    }
    Ok(())
}
