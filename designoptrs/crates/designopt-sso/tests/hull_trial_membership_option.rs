//! Check the `fast_trial_membership` hull option: off by default, the same regions when on, and a rank
//! test that rejects rank-deficient trials in both modes.

use designopt_core::{DesignBox, DesignEvaluation};
use designopt_regions::{
    BoundingBoxRegion, ConvexHullRegion, GeometryWorkPolicy, HullRegionOptions, Region,
};
use designopt_sso::components::{
    ComponentLayout, ComponentOptimizationResult, ComponentRegionKind, ComponentSsoCallbacks,
    ComponentSsoOptions, ComponentTrimResult, ComponentTrimmingOptions,
    initialize_component_regions, optimize_components_with_callbacks, trim_components,
};
use designopt_sso::{GrowthAdaptation, LeannessPolicy, RequirementSpace, TrimmingPasses};
use ndarray::{Array1, Array2, ArrayView2, Axis, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Return the hull with `fast_trial_membership` set to `fast`. Other options are unchanged.
fn with_fast_trials(hull: ConvexHullRegion, fast: bool) -> ConvexHullRegion {
    let options = HullRegionOptions {
        fast_trial_membership: fast,
        ..hull.options().clone()
    };
    hull.with_options(options).unwrap()
}

/// Trim one bad corner row from a box component and a 3D hull component of nearly flat kept rows.
fn trim_nearly_flat_hull(fast: bool) -> ComponentTrimResult {
    // The seven kept rows differ by about 1e-14 in their last coordinate. In this order, the preliminary fit of
    // a full hull trial fails its rank test; the single fit of the sorted rows passes it. The prior hull holds
    // every row, so the hull must remove the bad row by a trial. A seeded random search found these rows.
    let rows = array![
        [0.776079673458083, 0.23875379557428375, 0.5000000000000084],
        [0.3635461587984048, 0.47582218273438864, 0.5000000000000018],
        [0.45616926900402677, 0.4580162759632274, 0.5000000000000052],
        [0.42559725557577627, 0.6398894139206726, 0.500000000000005],
        [0.5352022383285447, 0.2267151785722189, 0.5000000000000028],
        [0.6262912736706251, 0.3944784472329247, 0.5000000000000072],
        [0.3928989741517118, 0.26626368529189814, 0.5000000000000004],
        [1.0, 1.0, 1.0],
    ];
    let mut order: Vec<usize> = (0..rows.nrows()).collect();
    order.sort_by(|&a, &b| rows.row(a).iter().partial_cmp(rows.row(b).iter()).unwrap());
    let domain = DesignBox::new(Array1::zeros(3), Array1::ones(3)).unwrap();
    let prior = ConvexHullRegion::fit(
        domain,
        rows.select(Axis(0), &order).view(),
        Array1::from_elem(rows.nrows(), true).view(),
        &GeometryWorkPolicy::default(),
    )
    .unwrap();
    let unit = DesignBox::new(array![0.0], array![1.0]).unwrap();
    let regions = [
        Region::BoundingBox(BoundingBoxRegion::from_box(unit.clone(), unit).unwrap()),
        Region::ConvexHull(with_fast_trials(prior, fast)),
    ];
    let bad = rows.nrows() - 1;
    let mut samples = Array2::zeros((rows.nrows(), 4));
    samples[[bad, 0]] = 1.0;
    for (i, row) in rows.rows().into_iter().enumerate() {
        for (j, value) in row.iter().enumerate() {
            samples[[i, j + 1]] = *value;
        }
    }
    let acceptable = Array1::from_shape_fn(rows.nrows(), |i| i != bad);
    let scores = Array1::from_shape_fn(rows.nrows(), |i| if i == bad { 1.0 } else { -1.0 });
    let options = ComponentTrimmingOptions {
        passes: TrimmingPasses::Single,
        ..ComponentTrimmingOptions::default()
    };
    trim_components(
        &regions,
        &ComponentLayout::new(vec![vec![0], vec![1, 2, 3]], 4).unwrap(),
        samples.view(),
        acceptable.view(),
        Array1::from_elem(rows.nrows(), true).view(),
        scores.view(),
        &options,
        &mut ChaCha8Rng::seed_from_u64(0),
    )
    .unwrap()
}

/// Both modes reject a trial whose preliminary fit fails its rank test, and both searches stay complete.
#[test]
fn hull_trials_with_a_rank_deficient_preliminary_fit_are_rejected_in_both_modes() {
    // The single-fit shortcut sees sorted rows that pass the rank test, so it must run the exact test too.
    assert!(!HullRegionOptions::default().fast_trial_membership);
    let exact = trim_nearly_flat_hull(false);
    let fast = trim_nearly_flat_hull(true);
    for result in [&exact, &fast] {
        assert!(result.search_complete);
        assert_eq!(result.unavailable_trials, 0);
        assert!(result.rank_deficient_trials > 0);
        assert_eq!(result.residual_exclusions, 0);
    }
    assert_eq!(exact.shortcut_trials, 0);
    assert_eq!(fast.rank_deficient_trials, exact.rank_deficient_trials);
    assert_eq!(fast.is_inside, exact.is_inside);
}

/// Return the deficit `sum((x_j / s_j)^2) - 1` of the benchmark model, with no physical feasibility columns.
fn ellipsoid_deficits(samples: ArrayView2<'_, f64>) -> designopt_core::Result<DesignEvaluation> {
    let scales = [1.0, 0.8, 1.2, 0.9];
    let deficits = Array2::from_shape_fn((samples.nrows(), 1), |(i, _)| {
        samples
            .row(i)
            .iter()
            .zip(scales)
            .fold(-1.0, |total, (value, scale)| {
                total + (value / scale).powi(2)
            })
    });
    DesignEvaluation::new(deficits, Array2::zeros((samples.nrows(), 0)))
}

/// Run the `component_hull_4d` benchmark settings for one seed with a given number of iterations per phase.
fn hull_benchmark_run(seed: u64, iterations: usize, fast: bool) -> ComponentOptimizationResult {
    // The full case (4 iterations per phase) is long in a debug build; the release benchmark probe runs it.
    let domain = DesignBox::new(Array1::from_elem(4, -1.0), Array1::from_elem(4, 1.0)).unwrap();
    let initial = DesignBox::new(Array1::from_elem(4, -0.5), Array1::from_elem(4, 0.5)).unwrap();
    let layout = ComponentLayout::new(vec![vec![0, 1], vec![2, 3]], 4).unwrap();
    let options = ComponentSsoOptions {
        requirement_space: RequirementSpace::Omega2,
        number_samples: 64,
        maximum_exploration_iterations: Some(iterations),
        maximum_consolidation_iterations: Some(iterations),
        growth_rate: 0.1,
        adaptive_growth: true,
        growth_adaptation: GrowthAdaptation::Volume,
        fixed_exploration_iterations: true,
        fixed_consolidation_iterations: true,
        apply_leanness: LeannessPolicy::Always,
        reuse_previous_samples: false,
        trimming: ComponentTrimmingOptions {
            passes: TrimmingPasses::Reduced,
            ..ComponentTrimmingOptions::default()
        },
        ..ComponentSsoOptions::default()
    };
    let regions: Vec<Region> = initialize_component_regions(
        &initial,
        &domain,
        &layout,
        &[ComponentRegionKind::ConvexHull; 2],
        &options.trimming.geometry_work,
    )
    .unwrap()
    .into_iter()
    .map(|region| match region {
        Region::ConvexHull(hull) => Region::ConvexHull(with_fast_trials(hull, fast)),
        other => other,
    })
    .collect();
    optimize_components_with_callbacks(
        &mut ellipsoid_deficits,
        &regions,
        &domain,
        &layout,
        &options,
        &mut ChaCha8Rng::seed_from_u64(seed),
        &mut ComponentSsoCallbacks::default(),
    )
    .unwrap()
}

/// On the first `component_hull_4d` seed, the option keeps the selected hulls and counts its shortcut trials.
#[test]
fn fast_hull_trials_keep_the_benchmark_regions() {
    // The first trim has most shortcut trials, so one iteration per phase suffices.
    let seed = 0;
    let exact = hull_benchmark_run(seed, 1, false);
    let fast = hull_benchmark_run(seed, 1, true);
    assert_eq!(fast.final_measure, exact.final_measure);
    assert_eq!(fast.termination_reason, exact.termination_reason);
    for (fast_region, exact_region) in fast.candidate_regions.iter().zip(&exact.candidate_regions) {
        let (Region::ConvexHull(fast_hull), Region::ConvexHull(exact_hull)) =
            (fast_region, exact_region)
        else {
            panic!("the benchmark regions must stay convex hulls");
        };
        assert_eq!(fast_hull.vertices(), exact_hull.vertices());
    }
    let shortcuts = |result: &ComponentOptimizationResult| -> usize {
        result
            .iterations
            .iter()
            .map(|record| record.trimming_shortcut_trials + record.leanness_shortcut_trials)
            .sum()
    };
    assert_eq!(shortcuts(&exact), 0);
    assert!(shortcuts(&fast) > 0);
}
