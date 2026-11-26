//! Protect declared family domains, witnessed clique alternatives, and filtered random coverage.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_regions::{
    BoundingBoxRegion, CandidateRegion, GeometryWorkPolicy, RegionClassification, RegionDefinition,
    RegionResult,
};
use designopt_sso::family::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::Cell;

/// A query whose actual interval can lie outside its declared proposal box, without a containing certificate.
#[derive(Clone)]
struct IntervalQuery {
    proposal: DesignBox,
    lower: f64,
    upper: f64,
    dependency: Option<String>,
}

impl CandidateRegion for IntervalQuery {
    /// Return the finite declared domain. It is not a membership certificate.
    fn bounds(&self) -> &DesignBox {
        &self.proposal
    }
    /// Return a finite proposal policy that need not cover actual membership.
    fn sampling_box(&self) -> &DesignBox {
        &self.proposal
    }
    /// Declare absent finite membership evidence.
    fn membership_box(&self) -> Option<&DesignBox> {
        None
    }
    /// Declare this callback query dynamic; its declared geometry revision is separate from display metadata.
    fn is_dynamic(&self) -> bool {
        true
    }
    /// Supply a complete interval/dependency revision only when the fixture explicitly configures one.
    fn cache_dependency_key(&self) -> Option<&str> {
        self.dependency.as_deref()
    }
    /// No sample history is attached to this query.
    fn definition(&self) -> Option<&RegionDefinition> {
        None
    }
    /// Classify each finite one-dimensional row against the actual interval, including outside-domain rows.
    fn classify(&self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        Ok(RegionClassification {
            is_inside: Array1::from_iter(
                samples
                    .column(0)
                    .iter()
                    .map(|value| *value >= self.lower && *value <= self.upper),
            ),
            score: Array1::from_iter(
                samples
                    .column(0)
                    .iter()
                    .map(|value| (self.lower - *value).max(*value - self.upper)),
            ),
        })
    }
    /// This query supplies no measure provider.
    fn exact_measure(&self, _: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        Ok(None)
    }
    /// Preserve this fixture during unused growth requests.
    fn expanded(&self, _: f64, _: &GeometryWorkPolicy) -> RegionResult<Self> {
        Ok(self.clone())
    }
}

/// Construct a query with proposal support [0,1] and the supplied actual interval.
fn interval_query(lower: f64, upper: f64) -> Result<IntervalQuery> {
    Ok(IntervalQuery {
        proposal: DesignBox::new(array![0.0], array![1.0])?,
        lower,
        upper,
        dependency: None,
    })
}

/// Declared domains remain family requirements when a classifier supplies no membership certificate.
#[test]
fn declared_domains_bound_uncertified_queries_and_certify_disjoint_family_intersections()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let first = interval_query(0.0, 1.0)?;
    let settings = CommonDesignOptions {
        known_designs: vec![array![0.5]],
        check_score_optimization: false,
        ..Default::default()
    };
    let shared = find_common_design(
        &[&first],
        &settings,
        &mut ChaCha8Rng::seed_from_u64(1),
        None,
        None,
    )?;
    assert_eq!(shared.outcome, SearchOutcome::Feasible);
    assert_eq!(shared.bounds, Some(first.proposal.clone()));
    let outside = BoundingBoxRegion::new(DesignBox::new(array![2.0], array![3.0])?)?;
    assert!(common_bounds(&[&first, &outside])?.is_none());
    let empty = find_common_design(
        &[&first, &outside],
        &settings,
        &mut ChaCha8Rng::seed_from_u64(1),
        None,
        None,
    )?;
    assert_eq!(empty.outcome, SearchOutcome::CertifiedInfeasible);
    assert_eq!(empty.diagnostics.scored_rows, 0);
    Ok(())
}

/// Independent calls use fresh dynamic membership and never require a persistent cache revision.
#[test]
fn repeated_family_calls_verify_current_dynamic_membership() -> Result<()> {
    let mut query = interval_query(0.0, 1.0)?;
    let calls = Cell::new(0_usize);
    let assignment = AssignmentScheme::new(vec![0])?;
    let mut execution = FamilyExecution::default();
    execution.prepared_assignments.insert(
        assignment.clone(),
        PreparedFamilyAssignment {
            bounds: Some(query.proposal.clone()),
            initial_design: Some(array![0.5]),
            ..Default::default()
        },
    );
    let options = FamilyOptimizationOptions {
        continuous: ContinuousSearchOptions {
            method: ContinuousSearchMethod::SequentialQuadraticProgramming,
            maximum_iterations: 0,
            ..Default::default()
        },
        ..Default::default()
    };
    for _ in 0..2 {
        let previous = calls.get();
        let result = optimize_product_family_with_execution(
            FamilyGeometry::Components { regions: &[&query] },
            Some(std::slice::from_ref(&assignment)),
            &options,
            &mut ChaCha8Rng::seed_from_u64(1),
            |point, _| {
                calls.set(calls.get() + 1);
                Ok(point[0].powi(2))
            },
            None,
            None,
            &mut execution,
        )?;
        assert!(result.best.is_some());
        assert!(calls.get() > previous);
        assert_eq!(result.diagnostics.cache_hits, 0);
    }
    query.lower = 0.8;
    let rejected = optimize_product_family_with_execution(
        FamilyGeometry::Components { regions: &[&query] },
        Some(&[assignment]),
        &options,
        &mut ChaCha8Rng::seed_from_u64(1),
        |point, _| Ok(point[0].powi(2)),
        None,
        None,
        &mut execution,
    )?;
    assert!(rejected.best.is_none());
    Ok(())
}

/// Finite discrete-site or scripted-margin query used to make grouping decisions exact.
#[derive(Clone)]
struct WitnessRegion {
    domain: DesignBox,
    sites: Option<Vec<f64>>,
    margins: usize,
    definition: Option<RegionDefinition>,
}

impl CandidateRegion for WitnessRegion {
    /// Return the declared finite product domain.
    fn bounds(&self) -> &DesignBox {
        &self.domain
    }
    /// Use the domain as proposal support.
    fn sampling_box(&self) -> &DesignBox {
        &self.domain
    }
    /// All fixture memberships lie inside their finite domain.
    fn membership_box(&self) -> Option<&DesignBox> {
        Some(&self.domain)
    }
    /// Return retained site witnesses, when present.
    fn definition(&self) -> Option<&RegionDefinition> {
        self.definition.as_ref()
    }
    /// Return exact site membership or scripted accepted margins for each input row.
    fn classify(&self, samples: ArrayView2<'_, f64>) -> RegionResult<RegionClassification> {
        let inside = Array1::from_iter(samples.column(0).iter().map(|value| {
            self.sites
                .as_ref()
                .is_none_or(|sites| sites.contains(value))
        }));
        let score = Array1::from_iter(samples.column(0).iter().zip(&inside).map(
            |(&value, &inside)| {
                if !inside {
                    1.0
                } else if self.margins == 3 {
                    0.2
                } else if self.margins == 1 {
                    if value < 0.5 { -0.2 } else { -0.1 }
                } else if self.margins == 2 {
                    if value < 0.5 { -0.2 } else { -0.9 }
                } else {
                    -1.0
                }
            },
        ));
        Ok(RegionClassification {
            is_inside: inside,
            score,
        })
    }
    /// No exact measure is required for a family query.
    fn exact_measure(&self, _: &GeometryWorkPolicy) -> RegionResult<Option<f64>> {
        Ok(None)
    }
    /// Preserve the test fixture during unused region growth.
    fn expanded(&self, _: f64, _: &GeometryWorkPolicy) -> RegionResult<Self> {
        Ok(self.clone())
    }
}

/// Depth-level search must retry a saved vertex outside its first greedy clique.
#[test]
fn depth_level_retries_saved_alternatives_before_removing_a_depth()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut regions = Vec::new();
    for sites in [
        vec![0.0, 1.0, 2.0],
        vec![0.0, 1.0, 3.0],
        vec![2.0, 3.0],
        vec![0.0],
    ] {
        let lower = sites.iter().copied().fold(f64::INFINITY, f64::min);
        let upper = sites.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let definition = RegionDefinition::new(
            Array2::from_shape_vec((sites.len(), 1), sites.clone())?,
            Array1::from_elem(sites.len(), true),
        )?;
        regions.push(WitnessRegion {
            domain: DesignBox::new(array![lower], array![upper])?,
            sites: Some(sites),
            margins: 0,
            definition: Some(definition),
        });
    }
    let refs = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect::<Vec<_>>();
    let result = clique_compatible_groups(
        &refs,
        CliqueSelectionMethod::DepthLevel,
        &CommonDesignOptions {
            check_score_optimization: false,
            ..Default::default()
        },
        &GroupingOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(1),
        &mut GroupingExecution::default(),
        None,
    )?;
    assert_eq!(result.assignment.groups(), &[0, 0, 1, 0]);
    assert_eq!(result.designs, vec![array![0.0], array![2.0]]);
    assert!(result.diagnostics.backtracking_steps > 0);
    Ok(())
}

/// The validation budget leaves unresolved singleton checks and identifies the pending pair.
#[test]
fn commonality_budget_retains_unresolved_rows_and_the_next_pattern()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let regions = [
        BoundingBoxRegion::new(DesignBox::new(array![0.0], array![1.0])?)?,
        BoundingBoxRegion::new(DesignBox::new(array![0.5], array![1.5])?)?,
    ];
    let result = validate_component_commonality(
        &[&regions[0], &regions[1]],
        None,
        // Without samples, a score search, or the linear program, no search can resolve a pattern.
        &CommonDesignOptions {
            check_existing_samples: false,
            check_score_optimization: false,
            check_with_linear_program: false,
            ..Default::default()
        },
        &GroupingOptions {
            evaluation_budget: Some(2),
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(1),
        &mut GroupingExecution::default(),
        None,
    )?;
    assert!(!result.complete);
    assert_eq!(result.number_evaluations, 2);
    assert_eq!(
        result.unresolved_patterns,
        vec![vec![true, false], vec![false, true]]
    );
    assert_eq!(result.next_pattern, vec![vec![true, true]]);
    assert_eq!(result.stop_reason, FamilyStopReason::EvaluationBudget);
    Ok(())
}

/// Physical rejection removes every membership before the maximum-coverage pattern is selected.
#[test]
fn random_coverage_filters_physical_rejections_before_group_selection()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let regions = [
        BoundingBoxRegion::new(DesignBox::new(array![0.0], array![1.0])?)?,
        BoundingBoxRegion::new(DesignBox::new(array![0.5], array![1.0])?)?,
    ];
    let mut sampler = |bounds: &DesignBox, _: usize, _: &mut dyn rand::RngCore| {
        Ok(array![
            [bounds.lower()[0] + 0.2 * (bounds.upper()[0] - bounds.lower()[0])],
            [bounds.lower()[0] + 0.8 * (bounds.upper()[0] - bounds.lower()[0])]
        ])
    };
    let mut physical = |point: ArrayView1<'_, f64>| Ok(vec![0.05 - (point[0] - 0.8).abs()]);
    let result = random_compatible_groups(
        &[&regions[0], &regions[1]],
        &RandomGroupingOptions {
            number_samples: 2,
            maximum_sampling_attempts: 1,
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(1),
        &mut RandomGroupingExecution {
            constraint: Some(&mut physical),
            sampler: Some(&mut sampler),
        },
        None,
    )?;
    assert_eq!(result.assignment.groups(), &[0, 1]);
    assert!((result.designs[0][0] - 0.2).abs() < 1e-12);
    assert!((result.designs[1][0] - 0.6).abs() < 1e-12);
    Ok(())
}

/// Retained rows and random witnesses use the chosen ranking, while membership signs positive raw scores.
#[test]
fn ranking_rules_select_the_documented_witness_and_membership_controls_score_sign()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let domain = DesignBox::new(array![0.0], array![1.0])?;
    let regions = [
        WitnessRegion {
            domain: domain.clone(),
            sites: None,
            margins: 1,
            definition: None,
        },
        WitnessRegion {
            domain: domain.clone(),
            sites: None,
            margins: 2,
            definition: None,
        },
    ];
    for (ranking, expected) in [
        (SampleRanking::WorstCase, 0.2),
        (SampleRanking::Cumulative, 0.8),
    ] {
        let common = find_common_design(
            &[&regions[0], &regions[1]],
            &CommonDesignOptions {
                known_designs: vec![array![0.2], array![0.8]],
                check_score_optimization: false,
                existing_sample_ranking: ranking,
                ..Default::default()
            },
            &mut ChaCha8Rng::seed_from_u64(1),
            None,
            None,
        )?;
        assert_eq!(common.design, Some(array![expected]));
        let mut sampler =
            |_: &DesignBox, _: usize, _: &mut dyn rand::RngCore| Ok(array![[0.2], [0.8]]);
        let random = random_compatible_groups(
            &[&regions[0], &regions[1]],
            &RandomGroupingOptions {
                number_samples: 2,
                maximum_sampling_attempts: 1,
                sample_ranking: ranking,
                ..Default::default()
            },
            &mut ChaCha8Rng::seed_from_u64(1),
            &mut RandomGroupingExecution {
                sampler: Some(&mut sampler),
                ..Default::default()
            },
            None,
        )?;
        assert_eq!(random.designs, vec![array![expected]]);
    }
    let positive = WitnessRegion {
        domain,
        sites: None,
        margins: 3,
        definition: None,
    };
    assert!(component_cumulative_score(array![[0.5]].view(), &[&positive], true)?[0] < 0.0);
    Ok(())
}
