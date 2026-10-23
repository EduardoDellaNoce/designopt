//! Protect finite family search, exact intersections, canonical enumeration, and truthful work signals.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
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
    let schemes = all_assignment_schemes(3, AssignmentOrder::ByGroups, Some(5))?;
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
    assert_eq!(stirling_numbers(3)?, vec![0, 1, 3, 1]);
    assert!(all_assignment_schemes(3, AssignmentOrder::ByGroups, Some(4)).is_err());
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
    let patterns = all_commonality_patterns(3, false, Some(7))?;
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
    assert!(all_commonality_patterns(1, true, Some(0))?.is_empty());
    let assignment = AssignmentScheme::new(vec![0, 0, 1])?;
    let values = array![[30.0], [21.0], [22.0], [23.0], [10.0], [11.0], [12.0]];
    assert_eq!(
        vectors_for_assignment_scheme(&assignment, &patterns, values.view())?,
        array![[23.0], [10.0]]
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

/// Deliberately inconsistent custom region: membership rejects every point while scores remain negative.
/// This tests that a ranking score cannot override an authoritative membership rejection.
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
    assert_eq!(missed.diagnostics.scored_rows, 1);
    assert_eq!(missed.diagnostics.classification_cells, 1);
    settings.maximum_classification_cells = Some(0);
    let unrun = find_common_design(&[&first], &settings, &mut rng, None, None)?;
    assert_eq!(unrun.outcome, SearchOutcome::SearchMiss);
    assert_eq!(unrun.termination, FamilyTermination::ClassificationLimit);
    assert_eq!(unrun.diagnostics.scored_rows, 0);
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
    let result = score_compatible_groups(
        &queries,
        ScoreGroupingMethod::Exhaustive,
        &settings,
        &GroupingOptions::default(),
        &mut rng,
        None,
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
            None,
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
    let capped = score_compatible_groups(
        &queries,
        ScoreGroupingMethod::Exhaustive,
        &settings,
        &GroupingOptions {
            maximum_common_design_searches: Some(0),
            ..GroupingOptions::default()
        },
        &mut rng,
        None,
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
        None,
    )?;
    assert!(sampled.complete());
    assert_eq!(sampled.assignment.groups(), &[0, 0, 1]);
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
            maximum_assignments: Some(1),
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
            maximum_generations: 3,
            mutation_probability: 0.4,
            tournament_size: 2,
        }),
        maximum_objective_evaluations: Some(200),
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
    assert!(result.diagnostics.objective_evaluations <= 200);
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

/// Apply user residuals per canonical group and never let score-only evidence hide membership rejection.
#[test]
fn component_constraint_columns_keep_strict_inequalities_and_explicit_equality_tolerance()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let regions = three_regions()?;
    let queries = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect::<Vec<_>>();
    let assignment = AssignmentScheme::new(vec![0, 0, 1])?;
    let mut residuals = |point: ArrayView1<'_, f64>| -> Result<FamilyConstraints> {
        Ok(FamilyConstraints {
            inequalities: vec![point[0] - 2.0],
            equalities: vec![point[0] - 0.5],
        })
    };
    let values = component_product_family_constraints(
        array![[0.5, 2.5], [0.2, 2.5]].view(),
        &queries,
        &assignment,
        true,
        1e-8,
        Some(&mut residuals),
    )?;
    assert_eq!(values.dim(), (2, 6));
    assert!(values[[0, 0]] <= 0.0);
    assert!(values[[0, 1]] <= 0.0);
    assert_eq!(values[[0, 2]], -1.5);
    assert_eq!(values[[0, 3]], -1e-8);
    assert_eq!(values[[0, 4]], 0.5);
    assert!(values[[1, 0]] > 0.0);
    let mut rng = ChaCha8Rng::seed_from_u64(2);
    let common = CommonDesignOptions {
        known_designs: vec![array![0.5]],
        search: ContinuousSearchOptions {
            maximum_evaluations: Some(1),
            ..ContinuousSearchOptions::default()
        },
        ..CommonDesignOptions::default()
    };
    let witness = find_common_design(&queries[..2], &common, &mut rng, Some(&mut residuals), None)?;
    assert_eq!(witness.outcome, SearchOutcome::Feasible);
    assert_eq!(witness.diagnostics.constraint_evaluations, 1);
    Ok(())
}

/// Prepare component witnesses under the same family tolerances used by exact-box and final cost qualification.
#[test]
fn family_witness_preparation_uses_family_tolerances_without_relaxing_public_common_design()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let bounds = interval_box(0.0, 1.0)?;
    let region = BoundingBoxRegion::new(bounds.clone())?;
    let regions: Vec<&dyn CandidateRegion> = vec![&region];
    let boxes = vec![bounds];
    let search = ContinuousSearchOptions {
        method: ContinuousSearchMethod::CoordinatePoll,
        maximum_iterations: 1,
        maximum_evaluations: Some(4),
        ..ContinuousSearchOptions::default()
    };
    // Family equality tolerance must override the nested setting in both directions.
    for (inequality, equality, family_inequality, family_equality, common_equality, expected) in [
        (5e-9, 0.0, 1e-8, 1e-8, 1e-8, true),
        (5e-9, 0.0, 0.0, 1e-8, 1e-8, false),
        (0.0, 5e-5, 1e-8, 1e-4, 1e-8, true),
        (0.0, 5e-9, 1e-8, 1e-10, 1e-4, false),
    ] {
        let options = FamilyOptimizationOptions {
            inequality_tolerance: family_inequality,
            equality_tolerance: family_equality,
            continuous: search.clone(),
            common_design: CommonDesignOptions {
                equality_tolerance: common_equality,
                search: search.clone(),
                ..CommonDesignOptions::default()
            },
            ..FamilyOptimizationOptions::default()
        };
        let mut constraint = |_point: ArrayView1<'_, f64>| -> Result<FamilyConstraints> {
            Ok(FamilyConstraints {
                inequalities: vec![inequality],
                equalities: vec![equality],
            })
        };
        let mut rng = ChaCha8Rng::seed_from_u64(4);
        let direct = find_common_design(
            &regions,
            &options.common_design,
            &mut rng,
            Some(&mut constraint),
            None,
        )?;
        assert_eq!(
            direct.outcome == SearchOutcome::Feasible,
            inequality <= 0.0 && equality.abs() <= common_equality
        );
        let component = optimize_product_family(
            FamilyGeometry::Components { regions: &regions },
            None,
            &options,
            &mut rng,
            |_, _| Ok(1.0),
            Some(&mut constraint),
            None,
        )?;
        let boxed = optimize_product_family(
            FamilyGeometry::Boxes {
                boxes: &boxes,
                coordinates: &[0],
            },
            None,
            &options,
            &mut rng,
            |_, _| Ok(1.0),
            Some(&mut constraint),
            None,
        )?;
        assert_eq!(
            component.best.is_some(),
            expected,
            "component residuals ({inequality}, {equality})"
        );
        assert_eq!(
            boxed.best.is_some(),
            expected,
            "box residuals ({inequality}, {equality})"
        );
        assert_eq!(component.diagnostics.objective_evaluations > 0, expected);
    }
    Ok(())
}
