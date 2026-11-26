//! Protect the family behaviors that the product-family lessons show: the search-miss counter, the clique
//! method names, and the grouping, commonality, expansion, and enumeration results of the DesignOptPy lessons.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_regions::{
    AnalyticalScoreProvider, CandidateRegion, DynamicRegion, RegionDescriptor, RegionResult,
    analytical_region,
};
use designopt_sso::family::{
    CliqueSelectionMethod, CommonDesignOptions, GroupingExecution, GroupingOptions,
    clique_compatible_groups,
};
use ndarray::{Array1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Score of a region that accepts a few known points (sites): the distance to the nearest site, less `1e-8`.
#[derive(Clone)]
struct SiteScore {
    /// Accepted site coordinates, at least one.
    centers: Vec<f64>,
}

impl AnalyticalScoreProvider for SiteScore {
    /// Copy the owned sites into independent callback state.
    fn clone_box(&self) -> RegionResult<Box<dyn AnalyticalScoreProvider>> {
        Ok(Box::new(self.clone()))
    }

    /// Return one score per one-column row; a score at or below zero is inside, so only the sites are inside.
    fn score(&mut self, samples: ArrayView2<'_, f64>) -> RegionResult<Array1<f64>> {
        Ok(Array1::from_shape_fn(samples.nrows(), |row| {
            self.centers
                .iter()
                .map(|center| (samples[[row, 0]] - center).abs())
                .fold(f64::INFINITY, f64::min)
                - 1e-8
        }))
    }
}

/// Return a one-dimensional region with declared and sampling bounds `[lower, upper]` that accepts only `site`
/// and retains it as an inside sample.
fn one_site_region(lower: f64, upper: f64, site: f64) -> DynamicRegion {
    analytical_region(
        RegionDescriptor::new("test.one-site", 1, serde_json::Value::Null).unwrap(),
        DesignBox::new(array![lower], array![upper]).unwrap(),
        None,
        true,
        Some(Box::new(SiteScore {
            centers: vec![site],
        })),
    )
    .unwrap()
    .with_evidence(array![[site]].view())
    .unwrap()
}

/// `search_misses` counts the actual searches that end with neither a witness nor a proof of infeasibility.
///
/// Fixture: region A accepts site 0.1 and region B site 0.9, both in bounds `[0, 1]`; region C accepts 2.5 in
/// `[2, 3]`. The search checks only the retained sites (`check_score_optimization = false`,
/// `stop_when_existing_feasible = true`). The automatic method selects repeat search for three products: it
/// searches the pairs AB (miss: the bounds `[0, 1]` prove nothing), AC and BC (certified by empty common
/// bounds), then AB again, then the three singletons. Without `reuse_search_misses`: 7 searches, 2 misses,
/// 0 cache hits; with it, the second AB query is a cache hit: 6 searches, 1 miss, 1 hit. Groups `(0, 1, 2)` in
/// both. These are the DesignOptPy values. Counts compare exactly.
///
/// Regression: a missed search is not counted, or a certified answer or a reused miss is counted as a miss.
#[test]
fn search_misses_count_searches_without_witness_or_proof() {
    let regions = [
        one_site_region(0.0, 1.0, 0.1),
        one_site_region(0.0, 1.0, 0.9),
        one_site_region(2.0, 3.0, 2.5),
    ];
    let refs: Vec<&dyn CandidateRegion> = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect();
    let common = CommonDesignOptions {
        check_score_optimization: false,
        stop_when_existing_feasible: true,
        ..Default::default()
    };
    for (reuse, searches, misses, hits) in [(false, 7, 2, 0), (true, 6, 1, 1)] {
        let result = clique_compatible_groups(
            &refs,
            CliqueSelectionMethod::Auto,
            &common,
            &GroupingOptions {
                reuse_search_misses: reuse,
                ..Default::default()
            },
            &mut ChaCha8Rng::seed_from_u64(0),
            &mut GroupingExecution::default(),
            None,
        )
        .unwrap();
        let diagnostics = &result.diagnostics;
        assert_eq!(result.assignment.groups(), &[0, 1, 2], "reuse {reuse}");
        assert_eq!(
            diagnostics.common_design_searches, searches,
            "reuse {reuse}"
        );
        assert_eq!(diagnostics.search_misses, misses, "reuse {reuse}");
        assert_eq!(diagnostics.cache_hits, hits, "reuse {reuse}");
    }
}

/// `CliqueSelectionMethod::as_str` gives the four DesignOptPy names, which equal the serde names, and
/// `from_name` reads them back exactly, without case folding.
///
/// Regression: the method names that cross into the shared clique-policy CSV file drift from DesignOptPy.
#[test]
fn clique_method_names_round_trip() {
    for (method, name) in [
        (CliqueSelectionMethod::Auto, "auto"),
        (CliqueSelectionMethod::RepeatSearch, "repeat-search"),
        (CliqueSelectionMethod::DepthLevel, "depth-level"),
        (CliqueSelectionMethod::PureBacktracking, "pure-backtracking"),
    ] {
        assert_eq!(method.as_str(), name);
        assert_eq!(
            CliqueSelectionMethod::from_name(method.as_str()),
            Some(method)
        );
        assert_eq!(
            serde_json::to_value(method).unwrap(),
            serde_json::Value::from(name)
        );
    }
    assert_eq!(CliqueSelectionMethod::from_name("Auto"), None);
    assert_eq!(CliqueSelectionMethod::from_name("repeat_search"), None);
}
