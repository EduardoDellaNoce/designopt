//! Protect optional membership certificates, proposal limitations, and complete dynamic cache identities.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_regions::{
    BoundingBoxRegion, CandidateRegion, GeometryWorkPolicy, RegionClassification, RegionDefinition,
    RegionResult,
};
use designopt_sso::family::*;
use ndarray::{Array1, ArrayView2, array};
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

/// Skip absent certificates, retain one genuine containing box, and distinguish absence from certified emptiness.
#[test]
fn common_search_uses_real_certificates_and_reports_all_absent_bounds_as_unbounded()
-> std::result::Result<(), Box<dyn std::error::Error>> {
    let query = interval_query(2.0, 3.0)?;
    assert!(matches!(
        certified_common_bounds(&[&query])?,
        CertifiedCommonBounds::Unbounded
    ));
    let error = find_common_design(
        &[&query],
        &CommonDesignOptions::default(),
        &mut ChaCha8Rng::seed_from_u64(1),
        None,
        None,
    )
    .expect_err("unbounded search is explicit");
    assert!(error.to_string().contains("unbounded"));
    let certificate = BoundingBoxRegion::new(DesignBox::new(array![2.0], array![3.0])?)?;
    let regions: [&dyn CandidateRegion; 2] = [&query, &certificate];
    let bounds =
        common_bounds(&regions)?.expect("one genuine certificate bounds the common intersection");
    assert_eq!(bounds.lower(), &array![2.0]);
    assert_eq!(bounds.upper(), &array![3.0]);
    let options = CommonDesignOptions {
        search: ContinuousSearchOptions {
            maximum_iterations: 0,
            ..ContinuousSearchOptions::default()
        },
        ..CommonDesignOptions::default()
    };
    let witness = find_common_design(
        &regions,
        &options,
        &mut ChaCha8Rng::seed_from_u64(1),
        None,
        None,
    )?;
    assert_eq!(witness.outcome, SearchOutcome::Feasible);
    assert_eq!(witness.design, Some(array![2.5]));
    let disjoint = BoundingBoxRegion::new(DesignBox::new(array![4.0], array![5.0])?)?;
    assert!(matches!(
        certified_common_bounds(&[&query, &certificate, &disjoint])?,
        CertifiedCommonBounds::Empty
    ));
    let empty = find_common_design(
        &[&query, &certificate, &disjoint],
        &options,
        &mut ChaCha8Rng::seed_from_u64(1),
        None,
        None,
    )?;
    assert_eq!(empty.outcome, SearchOutcome::CertifiedInfeasible);
    assert_eq!(empty.diagnostics.classification_cells, 0);
    Ok(())
}

/// Proposal-limited random grouping retains unresolved misses and optional certificates on verified sampled groups.
#[test]
fn random_grouping_does_not_promote_uncertified_proposal_support_to_membership_bounds() -> Result<()>
{
    let options = RandomGroupingOptions {
        number_samples: 4,
        maximum_sampling_attempts: 1,
        ..RandomGroupingOptions::default()
    };
    let outside = interval_query(2.0, 3.0)?;
    let missed = random_compatible_groups(
        &[&outside],
        &options,
        &mut ChaCha8Rng::seed_from_u64(2),
        None,
    )?;
    assert_eq!(missed.termination, FamilyTermination::SearchMiss);
    assert_eq!(missed.unresolved_variants, vec![0]);
    assert_eq!(missed.proposal_support_complete, Some(false));
    assert!(missed.bounds.is_empty());
    let inside = interval_query(0.0, 1.0)?;
    let sampled = random_compatible_groups(
        &[&inside],
        &options,
        &mut ChaCha8Rng::seed_from_u64(2),
        None,
    )?;
    assert!(sampled.complete());
    assert_eq!(sampled.proposal_support_complete, Some(false));
    assert_eq!(sampled.bounds.len(), 1);
    assert!(sampled.bounds[0].is_none());
    Ok(())
}

/// Run one explicitly restricted family assignment and count actual cost calls.
fn run_query_family(
    query: &IntervalQuery,
    execution: &mut FamilyExecution<'_>,
    calls: &Cell<usize>,
) -> Result<FamilyOptimizationResult> {
    let options = FamilyOptimizationOptions {
        continuous: ContinuousSearchOptions {
            maximum_iterations: 0,
            ..ContinuousSearchOptions::default()
        },
        ..FamilyOptimizationOptions::default()
    };
    optimize_product_family_with_execution(
        FamilyGeometry::Components { regions: &[query] },
        None,
        &options,
        &mut ChaCha8Rng::seed_from_u64(3),
        |point, _| {
            calls.set(calls.get() + 1);
            Ok(point[0].powi(2))
        },
        None,
        None,
        execution,
    )
}

/// Reuse dynamic answers only with a complete native dependency key or an explicit whole-geometry revision assertion.
#[test]
fn dynamic_family_cache_requires_complete_geometry_dependencies() -> Result<()> {
    let mut query = interval_query(0.0, 1.0)?;
    let calls = Cell::new(0);
    let mut cache = FamilySearchCache::default();
    let mut execution = FamilyExecution {
        cache: Some(&mut cache),
        problem_revision: "cost-and-solver-v1".into(),
        ..FamilyExecution::default()
    };
    execution.prepared_assignments.insert(
        AssignmentScheme::new(vec![0])?,
        PreparedFamilyAssignment {
            bounds: Some(query.proposal.clone()),
            initial_design: Some(array![0.5]),
        },
    );
    for _ in 0..2 {
        let fresh = run_query_family(&query, &mut execution, &calls)?;
        assert!(fresh.best.is_some());
        assert_eq!(fresh.diagnostics.objective_evaluations, 1);
        assert_eq!(fresh.diagnostics.cache_hits, 0);
        assert!(execution.cache.as_ref().expect("cache").is_empty());
    }
    query.dependency = Some("interval=[0,1];external-model-v1".into());
    let native_first = run_query_family(&query, &mut execution, &calls)?;
    let before_hit = calls.get();
    let native_hit = run_query_family(&query, &mut execution, &calls)?;
    assert_eq!(calls.get(), before_hit);
    assert_eq!(native_first.diagnostics.objective_evaluations, 1);
    assert_eq!(native_hit.diagnostics.cache_hits, 1);
    query.dependency = Some("interval=[0,1];external-model-v2".into());
    assert_eq!(
        run_query_family(&query, &mut execution, &calls)?
            .diagnostics
            .objective_evaluations,
        1
    );
    query.dependency = None;
    execution.complete_geometry_revision =
        Some("all-regions-interval=[0,1];all-dependencies-v3".into());
    assert_eq!(
        run_query_family(&query, &mut execution, &calls)?
            .diagnostics
            .objective_evaluations,
        1
    );
    let before_whole_hit = calls.get();
    assert_eq!(
        run_query_family(&query, &mut execution, &calls)?
            .diagnostics
            .cache_hits,
        1
    );
    assert_eq!(calls.get(), before_whole_hit);
    Ok(())
}
