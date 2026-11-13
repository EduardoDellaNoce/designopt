//! Protect the study budget of the UAV product-family example, the fixed shared family of the
//! compensation step, and the unavailable family total.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_applications::{CatalogueHull, QuadrotorCatalogues, QuadrotorComponent};
use designopt_examples::uav_product_family::{
    UavStudyOptions, compensation_study, component_columns, cost_summary, qualify_seeds,
};
use designopt_examples::uav_seed_search::{UavSeedEvaluator, uav_problem, uav_variant_evaluator};
use designopt_sso::TrimmingPasses;
use ndarray::{Array1, Array2, Axis, concatenate};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// The default study runs the full budget of every step, and its box search starts with a small growth rate.
///
/// Regression: the example ran its box searches with the generic library budget (growth rate 0.1,
/// 100 samples, 40 iterations). From the racer seed, the first growth steps rolled back, the rate
/// collapsed, and a consolidation batch without a valid design ended the search with `NoValidSample`.
#[test]
fn default_study_runs_the_full_budget_of_every_step() {
    let options = UavStudyOptions::default();
    assert_eq!(options.random_seed, 4);
    assert_eq!(options.individual_maximum_evaluations, Some(100_000));
    assert_eq!(options.family_maximum_evaluations, None);
    assert_eq!(options.commonality_maximum_evaluations, 3000);
    assert_eq!(
        (
            options.number_metaheuristic_runs,
            options.metaheuristic_population_size,
            options.metaheuristic_generations
        ),
        (5, 5, 20)
    );
    assert!(options.run_commonality_heuristic && options.run_metaheuristic);
    assert!(!options.use_compensation);
    assert_eq!(options.compensation_seed_maximum_attempts, None);
    assert_eq!(options.compensation_maximum_evaluations, 3000);
    assert_eq!(options.recovery_maximum_evaluations, 1000);
    let box_options = options.box_sso_options();
    assert_eq!(box_options.phase_iterations().unwrap(), (300, 300));
    assert_eq!(box_options.number_samples, 300);
    assert_eq!(box_options.growth_rate, 0.01);
    assert_eq!(box_options.target_accepted_fraction, 0.8);
    assert_eq!(box_options.trimming.passes, TrimmingPasses::Single);
    let component_options = options.component_sso_options();
    assert_eq!(component_options.phase_iterations().unwrap(), (300, 300));
    assert_eq!(
        (
            component_options.minimum_padding,
            component_options.maximum_padding
        ),
        (1000, Some(10_000))
    );
}

/// A family total stays unavailable when one component has no finite cost; complete totals give the difference.
///
/// Regression: a missing component cost counted as zero and reported a false family saving.
#[test]
fn cost_summary_keeps_a_family_total_unavailable_when_one_component_cost_is_missing() {
    let summary = cost_summary(
        &[10.0, 20.0, 30.0, 40.0, 50.0],
        &[
            (
                "complete".into(),
                vec![Some(9.0), Some(18.0), Some(27.0), Some(36.0), Some(45.0)],
            ),
            (
                "missing".into(),
                vec![Some(1.0), None, Some(1.0), Some(1.0), Some(1.0)],
            ),
        ],
    );
    assert_eq!(summary.individual_total, Some(150.0));
    assert_eq!(summary.searches[0].total, Some(135.0));
    assert!((summary.searches[0].relative_difference_percent.unwrap() + 10.0).abs() < 1e-12);
    assert_eq!(summary.searches[1].total, None);
    assert_eq!(summary.searches[1].relative_difference_percent, None);
}

/// Return a box catalogue hull with the given bounds: two facets per coordinate, inward normals.
fn box_hull(lower: &Array1<f64>, upper: &Array1<f64>) -> CatalogueHull {
    let dimension = lower.len();
    let points = Array2::from_shape_fn((2 * dimension, dimension), |(facet, column)| {
        if facet < dimension && facet == column {
            lower[column]
        } else if facet >= dimension && facet - dimension == column {
            upper[column]
        } else {
            lower[column]
        }
    });
    let normals = Array2::from_shape_fn((2 * dimension, dimension), |(facet, column)| {
        if facet == column {
            1.0
        } else if facet == column + dimension {
            -1.0
        } else {
            0.0
        }
    });
    CatalogueHull::from_facets(points, normals).unwrap()
}

/// With the shared family fixed, each propeller start of the compensation step gives a valid design.
///
/// The catalogues are the boxes of the design bounds, so every in-bound design is physically feasible
/// and the performance requirements decide validity. The budgets are tiny.
/// Regression: a propeller start that changes the shared components, or one that fails a requirement,
/// would make the compensation family invalid for its products.
#[test]
fn compensation_propeller_starts_keep_the_shared_family_valid() {
    let problem = uav_problem().unwrap();
    let hulls: Vec<CatalogueHull> = QuadrotorComponent::all()
        .iter()
        .map(|component| {
            let columns = component_columns(*component);
            box_hull(
                &problem.design_space.lower().select(Axis(0), &columns),
                &problem.design_space.upper().select(Axis(0), &columns),
            )
        })
        .collect();
    let mut hulls = hulls.into_iter();
    let catalogues = QuadrotorCatalogues::new(
        hulls.next().unwrap(),
        hulls.next().unwrap(),
        hulls.next().unwrap(),
        hulls.next().unwrap(),
        hulls.next().unwrap(),
    )
    .unwrap();
    let options = UavStudyOptions {
        use_compensation: true,
        maximum_iterations: 1,
        number_samples: 4,
        minimum_padding: 0,
        maximum_padding: 10,
        family_maximum_evaluations: Some(100),
        commonality_maximum_evaluations: 50,
        compensation_seed_maximum_attempts: Some(2),
        compensation_maximum_evaluations: 30,
        recovery_maximum_evaluations: 50,
        ..Default::default()
    };
    let seeds = qualify_seeds(&problem, &catalogues, &options.seed_repair).unwrap();
    let study = compensation_study(
        &problem,
        &catalogues,
        seeds.seeds.view(),
        &options,
        &mut ChaCha8Rng::seed_from_u64(4),
        0,
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(study.families().len(), 5);
    for variant in 0..problem.variant_names.len() {
        let full = concatenate(
            Axis(0),
            &[
                study.shared_designs.row(variant),
                study.propeller_starts.row(variant),
            ],
        )
        .unwrap();
        let mut evaluator = uav_variant_evaluator(&problem, variant, &catalogues).unwrap();
        let evaluation = evaluator
            .evaluate(full.insert_axis(Axis(0)).view())
            .unwrap()
            .evaluation;
        assert!(
            evaluation
                .performance_deficit()
                .iter()
                .chain(evaluation.physical_feasibility_deficit().iter())
                .all(|deficit| *deficit <= 0.0)
        );
    }
}
