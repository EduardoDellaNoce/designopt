//! Protect component proposal counts, anchored results, and pooled shape evidence.

use designopt_core::DesignBox;
use designopt_regions::{BoundingBoxRegion, PlanarRegion, Region, RegionSamplingOptions};
use designopt_sso::component_strategies::*;
use designopt_sso::components::*;
use designopt_sso::{TrimmingOrderMode, TrimmingPasses};
use ndarray::{Array1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Return a scalar unit domain for the small native fixtures.
fn unit() -> DesignBox {
    DesignBox::new(array![0.0], array![1.0]).unwrap()
}

/// A proposal does not receive credit for rejected rows already outside its component.
#[test]
fn component_exclusion_counts_only_newly_removed_rows() {
    let narrow = DesignBox::new(array![0.0], array![0.8]).unwrap();
    let regions = vec![
        Region::Planar(PlanarRegion::from_box(unit(), narrow, Vec::new()).unwrap()),
        Region::Planar(PlanarRegion::from_box(unit(), unit(), Vec::new()).unwrap()),
    ];
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2).unwrap();
    let points = array![[0.0, 0.0], [0.25, 0.25], [1.0, 0.5], [0.75, 1.0]];
    let acceptable = array![true, true, false, false];
    let useful = Array1::from_elem(4, true);
    let scores = array![-1.0, -1.0, 1.0, 2.0];
    let mut observed = 0usize;
    let mut rank = |diagnostic: &mut ComponentCutDiagnostic<'_>| {
        assert_eq!(diagnostic.target, 3);
        assert_eq!(diagnostic.component_excluded_removed, 1);
        observed += 1;
        Ok(vec![diagnostic.viable_inside as f64])
    };
    let options = ComponentTrimmingOptions {
        passes: TrimmingPasses::Single,
        order: TrimmingOrderMode::ScoreAscending,
        ..Default::default()
    };
    let outcome = trim_components_with_strategies(
        ComponentTrimmingInput {
            regions: &regions,
            layout: &layout,
            samples: points.view(),
            acceptable: acceptable.view(),
            useful: useful.view(),
            scores: scores.view(),
            protected: None,
        },
        &options,
        &mut ChaCha8Rng::seed_from_u64(7),
        None,
        &mut ComponentTrimmingStrategies {
            rankings: ComponentRankingStrategies {
                cut: Some(&mut rank),
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(observed > 0);
    assert_eq!(outcome.trimming.unwrap().residual_exclusions, 0);
}

/// Reusing an unanchored prefix preserves complete geometry, evidence, and logical pass history.
#[test]
fn anchored_reuse_matches_complete_pass_results() {
    let regions = vec![Region::Planar(
        PlanarRegion::from_box(unit(), unit(), Vec::new()).unwrap(),
    )];
    let layout = ComponentLayout::new(vec![vec![0]], 1).unwrap();
    let points = array![[0.1], [0.2], [0.4], [0.8], [1.0]];
    let acceptable = array![true, true, true, false, false];
    let useful = Array1::from_elem(5, true);
    let scores = array![-1.0, -1.0, -1.0, 1.0, 2.0];
    let options = ComponentTrimmingOptions {
        retain_diagnostics: true,
        ..Default::default()
    };
    // Custom rankers equal to the defaults run every pass from the start, because replay needs the default selectors.
    let default_rank = |diagnostic: &mut ComponentCutDiagnostic<'_>| {
        Ok(vec![
            diagnostic.viable_inside as f64,
            -(diagnostic.excluded_inside as f64),
            diagnostic.component_excluded_removed as f64,
            diagnostic.component_viable_inside as f64,
            diagnostic.component_nonexcluded_inside as f64,
        ])
    };
    let (mut cut_rank, mut component_rank) = (default_rank, default_rank);
    let full = trim_components_with_strategies(
        ComponentTrimmingInput {
            regions: &regions,
            layout: &layout,
            samples: points.view(),
            acceptable: acceptable.view(),
            useful: useful.view(),
            scores: scores.view(),
            protected: None,
        },
        &options,
        &mut ChaCha8Rng::seed_from_u64(9),
        None,
        &mut ComponentTrimmingStrategies {
            rankings: ComponentRankingStrategies {
                cut: Some(&mut cut_rank),
                component: Some(&mut component_rank),
                pass: None,
            },
            ..Default::default()
        },
    )
    .unwrap()
    .trimming
    .unwrap();
    let run = |options: &ComponentTrimmingOptions, strategy: bool| {
        if strategy {
            trim_components_with_strategies(
                ComponentTrimmingInput {
                    regions: &regions,
                    layout: &layout,
                    samples: points.view(),
                    acceptable: acceptable.view(),
                    useful: useful.view(),
                    scores: scores.view(),
                    protected: None,
                },
                options,
                &mut ChaCha8Rng::seed_from_u64(9),
                None,
                &mut ComponentTrimmingStrategies::default(),
            )
            .unwrap()
            .trimming
            .unwrap()
        } else {
            trim_components(
                &regions,
                &layout,
                points.view(),
                acceptable.view(),
                useful.view(),
                scores.view(),
                options,
                &mut ChaCha8Rng::seed_from_u64(9),
            )
            .unwrap()
        }
    };
    for strategy in [false, true] {
        let reused = run(&options, strategy);
        assert_eq!(reused.is_inside, full.is_inside);
        assert_eq!(reused.residual_exclusions, full.residual_exclusions);
        assert_eq!(reused.passes_completed, full.passes_completed);
        assert_eq!(
            serde_json::to_value(&reused.candidate_regions).unwrap(),
            serde_json::to_value(&full.candidate_regions).unwrap()
        );
        assert_eq!(
            serde_json::to_value(&reused.diagnostics).unwrap(),
            serde_json::to_value(&full.diagnostics).unwrap()
        );
    }
}

/// Pooled contexts do not sample the owner's coordinates, and capped sampling keeps its old physical work.
#[test]
fn advanced_shape_contexts_keep_owner_rows_and_truthful_sampling_work() {
    let first = BoundingBoxRegion::from_box(unit(), unit())
        .unwrap()
        .with_evidence(array![[0.0], [0.5], [1.0]].view())
        .unwrap();
    let regions = vec![
        Region::BoundingBox(first),
        Region::BoundingBox(BoundingBoxRegion::from_box(unit(), unit()).unwrap()),
    ];
    let layout = ComponentLayout::new(vec![vec![0], vec![1]], 2).unwrap();
    let pooled = sample_component_shapes(
        &regions,
        &layout,
        ComponentShapeType::Advanced,
        &mut ChaCha8Rng::seed_from_u64(2),
        &RegionSamplingOptions {
            maximum_batches: None,
            ..Default::default()
        },
    )
    .unwrap();
    let capped = sample_component_shapes(
        &regions,
        &layout,
        ComponentShapeType::Advanced,
        &mut ChaCha8Rng::seed_from_u64(2),
        &RegionSamplingOptions {
            maximum_evaluations: Some(100),
            ..Default::default()
        },
    )
    .unwrap();
    assert!(pooled.requested > 0);
    assert_eq!(pooled.requested, capped.requested);
    // Each component retains its two shape rows. Random complement coordinates can differ.
    for samples in [&pooled.samples, &capped.samples] {
        assert_eq!(samples[[0, 0]], 0.0);
        assert_eq!(samples[[1, 0]], 1.0);
        assert_eq!(samples[[2, 1]], 0.0);
        assert_eq!(samples[[3, 1]], 1.0);
    }
    // Both components need complements. Row work is unchanged; pooling reduces sampler batches.
    assert_eq!(pooled.attempted_count, 2 * pooled.requested);
    assert_eq!(capped.attempted_count, 2 * capped.requested);
    assert_eq!(pooled.batches, 2);
    assert_eq!(capped.batches, 4);
    assert!(
        pooled
            .samples
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0 && *value <= 1.0)
    );
}
