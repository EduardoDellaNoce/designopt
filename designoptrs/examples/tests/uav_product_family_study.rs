//! Protect the study budget of the UAV product-family example, the preview of the stored designs, the
//! fixed shared family of the compensation step, the unavailable family total, the B-space work series of the
//! compensation step, the equal results of the parallel steps, and the region kinds that step 6 accepts.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_examples::applications::{QuadrotorComponent, bundled_quadrotor_catalogues};
use designopt_core::DesignBox;
use designopt_core::parallel::WorkerCount;
use designopt_examples::uav_product_family::{
    EvaluationSeries, IndependentStart, UavStudyOptions, compensation_study, component_columns,
    cost_summary, independent_designs, metaheuristic_study, preview_stored_designs, qualify_seeds,
    solution_spaces,
};
use designopt_examples::uav_seed_search::{UavSeedEvaluator, uav_problem, uav_variant_evaluator};
use designopt_regions::{BoundingBoxRegion, Region};
use designopt_sso::{OptimizationPhase, TrimmingPasses};
use ndarray::{Array1, Array2, Axis, concatenate};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[path = "fixtures/uav_catalogues.rs"]
mod uav_catalogues;
use uav_catalogues::bound_box_catalogues;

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
    assert!(options.run_optimization && UavStudyOptions::fast_first_run().run_optimization);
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

/// Read one reference-vector file of this crate as JSON.
fn reference_vector(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

/// The preview evaluates the stored designs of the five products with the bundled catalogue and 24 V.
///
/// Fixture: `uav_problem()`, `bundled_quadrotor_catalogues()`, and `G253-stored-design-preview.json`, written by
/// DesignOptPy `preview_stored_designs(uav_problem(), None)`. Expected: the product names, the voltage, and both
/// `(5, 5)` matrices equal the vector, each value within relative `1e-9` with an absolute floor `1e-12`.
/// Regression: the preview evaluates another catalogue or another voltage, or swaps rows or columns.
#[test]
fn stored_design_preview_matches_the_reference_vector() {
    let vector = reference_vector("G253-stored-design-preview.json");
    let problem = uav_problem().unwrap();
    let names: Vec<&str> = vector["variant_names"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap())
        .collect();
    assert_eq!(names, problem.variant_names);
    assert_eq!(
        vector["battery_voltage"].as_f64().unwrap(),
        problem.battery_voltage()
    );
    let preview =
        preview_stored_designs(&problem, &bundled_quadrotor_catalogues().unwrap()).unwrap();
    for (key, actual) in [
        ("performance", &preview.performance),
        ("physical_feasibility", &preview.physical_feasibility),
    ] {
        let expected = vector[key].as_array().unwrap();
        assert_eq!(actual.dim(), (expected.len(), 5), "{key}");
        for (row, values) in expected.iter().enumerate() {
            for (column, value) in values.as_array().unwrap().iter().enumerate() {
                let (want, got) = (value.as_f64().unwrap(), actual[[row, column]]);
                assert!(
                    (got - want).abs() <= (1e-9 * want.abs()).max(1e-12),
                    "{key}[{row}, {column}]: {got} against {want}"
                );
            }
        }
    }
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

/// The B-space work series keeps an unavailable batch count as a gap and sums every available count.
///
/// Fixture: the batch counts `[[3], [2, None], [], [4]]` of four A-space iterations with the phases exploration,
/// exploration, consolidation, consolidation; then two iterations whose batches have no count; then unequal lengths.
/// Expected: counts `[Some(3), None, Some(0), Some(4)]` (an iteration without batches evaluated nothing), subtotal
/// `Some(9)` (the available 2 of iteration 2 included), exploration end `Some(1)`; all-`None` batches give the counts
/// `[None, None]` and the subtotal `None`; unequal lengths are `InvalidInput`.
/// Regression: a missing count read as zero, or a subtotal that drops available counts.
#[test]
fn compensation_evaluation_series_keeps_unavailable_counts_as_gaps() {
    use OptimizationPhase::{Consolidation, Exploration};
    let series = EvaluationSeries::from_iterations(
        &[vec![Some(3)], vec![Some(2), None], vec![], vec![Some(4)]],
        &[Exploration, Exploration, Consolidation, Consolidation],
    )
    .unwrap();
    assert_eq!(
        series,
        EvaluationSeries {
            iteration_evaluations: vec![Some(3), None, Some(0), Some(4)],
            observed_subtotal: Some(9),
            exploration_end: Some(1),
        }
    );
    let missing =
        EvaluationSeries::from_iterations(&[vec![None], vec![None]], &[Exploration, Consolidation])
            .unwrap();
    assert_eq!(missing.iteration_evaluations, [None, None]);
    assert_eq!(missing.observed_subtotal, None);
    assert!(matches!(
        EvaluationSeries::from_iterations(&[vec![Some(1)]], &[]),
        Err(designopt_core::DesignOptError::InvalidInput(_))
    ));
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
    let catalogues = bound_box_catalogues(&problem);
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

/// The first GA run of each component requests the same assignments and returns the same result with
/// one and with two runs per component.
///
/// Run `r` of component `c` draws from stream `2^33 + c*2^32 + r`, which does not depend on the
/// number of runs. The budgets are tiny.
/// Regression: a stream number counted over all runs of the step, which gives the components after
/// the first other random numbers when the run count changes.
#[test]
fn ga_run_streams_do_not_depend_on_the_run_count() {
    let problem = uav_problem().unwrap();
    let catalogues = bound_box_catalogues(&problem);
    let options = UavStudyOptions {
        maximum_iterations: 2,
        number_samples: 6,
        minimum_padding: 0,
        maximum_padding: 10,
        family_maximum_evaluations: Some(60),
        metaheuristic_population_size: 3,
        metaheuristic_generations: 2,
        ..Default::default()
    };
    let seeds = qualify_seeds(&problem, &catalogues, &options.seed_repair).unwrap();
    let spaces = solution_spaces(
        &problem,
        &catalogues,
        seeds.seeds.view(),
        &options,
        0,
        &mut |_| {},
    )
    .unwrap();
    let regions = spaces.regions();
    let first_runs = |runs: usize| -> Vec<String> {
        let options = UavStudyOptions {
            number_metaheuristic_runs: runs,
            ..options.clone()
        };
        metaheuristic_study(
            &problem,
            &catalogues,
            &regions,
            &[None; 5],
            &options,
            &mut |_| {},
        )
        .unwrap()
        .iter()
        .map(|component| {
            let run = &component.runs[0];
            let requested: Vec<_> = run
                .result
                .candidates
                .iter()
                .flatten()
                .map(|candidate| &candidate.assignment)
                .collect();
            format!(
                "{requested:?} {:?} {:?} {:?}",
                run.assignment, run.design, run.cost
            )
        })
        .collect()
    };
    assert_eq!(first_runs(1), first_runs(2));
}

/// Remove the trailing time of a progress line, such as `; 0.1 s` or `, 0.0 s`.
fn without_time(line: &str) -> &str {
    match line.strip_suffix(" s") {
        Some(rest) => rest.rfind([',', ';']).map_or(line, |end| &line[..end]),
        None => line,
    }
}

/// Steps 2, 6, and 7 give the same results and progress lines with one and with three workers.
///
/// Each product and each GA run draws from its own stream and reads only its own inputs, and the
/// outputs and progress blocks are collected in product and run order. The budgets are tiny.
/// Regression: a unit that shares a random stream or a region cache with another unit, or outputs
/// and progress lines that follow the thread schedule, would make the study depend on the thread count.
#[test]
fn parallel_study_steps_match_the_serial_steps() {
    let problem = uav_problem().unwrap();
    let catalogues = bound_box_catalogues(&problem);
    let serial = UavStudyOptions {
        maximum_iterations: 2,
        number_samples: 6,
        minimum_padding: 0,
        maximum_padding: 10,
        family_maximum_evaluations: Some(60),
        commonality_maximum_evaluations: 50,
        individual_maximum_evaluations: Some(200),
        number_metaheuristic_runs: 2,
        metaheuristic_population_size: 2,
        metaheuristic_generations: 1,
        ..Default::default()
    };
    let parallel = UavStudyOptions {
        workers: WorkerCount::new(3).unwrap(),
        ..serial.clone()
    };
    let seeds = qualify_seeds(&problem, &catalogues, &serial.seed_repair).unwrap();
    let run = |options: &UavStudyOptions| {
        let mut lines = Vec::new();
        let mut progress = |line: &str| lines.push(without_time(line).to_string());
        let spaces = solution_spaces(
            &problem,
            &catalogues,
            seeds.seeds.view(),
            options,
            1,
            &mut progress,
        )
        .unwrap();
        let study = metaheuristic_study(
            &problem,
            &catalogues,
            &spaces.regions(),
            &[None; 5],
            options,
            &mut progress,
        )
        .unwrap();
        let rows = |designs: &Array2<f64>| -> Vec<Option<Array1<f64>>> {
            designs
                .rows()
                .into_iter()
                .map(|row| Some(row.to_owned()))
                .collect()
        };
        let starts = [
            ("seed".to_string(), rows(&seeds.seeds)),
            ("stored".to_string(), rows(&problem.initial_designs)),
        ];
        let independent =
            independent_designs(&problem, &catalogues, &starts, options, &mut progress).unwrap();
        (lines, spaces, study, independent)
    };
    let (serial_lines, serial_spaces, serial_study, serial_independent) = run(&serial);
    let (parallel_lines, parallel_spaces, parallel_study, parallel_independent) = run(&parallel);

    assert_eq!(serial_lines, parallel_lines);
    for (one, three) in serial_spaces.products.iter().zip(&parallel_spaces.products) {
        let (box_one, box_three) = (&one.box_search, &three.box_search);
        assert_eq!(box_one.candidate_box, box_three.candidate_box);
        assert_eq!(
            (
                box_one.n_iterations,
                box_one.evaluated_rows,
                box_one.evaluation_batches
            ),
            (
                box_three.n_iterations,
                box_three.evaluated_rows,
                box_three.evaluation_batches
            )
        );
        assert_eq!(
            format!("{:?}", box_one.termination_reasons),
            format!("{:?}", box_three.termination_reasons)
        );
        assert_eq!(
            box_one.final_measure.to_bits(),
            box_three.final_measure.to_bits()
        );
        let (component_one, component_three) = (&one.component_search, &three.component_search);
        assert_eq!(
            format!("{:?}", component_one.termination_reason),
            format!("{:?}", component_three.termination_reason)
        );
        assert_eq!(
            (
                component_one.has_useful_retained_evidence,
                component_one.final_measure,
                component_one.evaluated_rows
            ),
            (
                component_three.has_useful_retained_evidence,
                component_three.final_measure,
                component_three.evaluated_rows
            )
        );
        for (region_one, region_three) in component_one
            .candidate_regions
            .iter()
            .zip(&component_three.candidate_regions)
        {
            let (Region::Planar(planar_one), Region::Planar(planar_three)) =
                (region_one, region_three)
            else {
                panic!("step 2 keeps planar component regions");
            };
            assert_eq!(
                format!("{:?}", planar_one.cuts()),
                format!("{:?}", planar_three.cuts())
            );
        }
    }
    for (one, three) in serial_study.iter().zip(&parallel_study) {
        assert_eq!(one.best_run, three.best_run);
        assert_eq!(one.statistics.ranked_runs, three.statistics.ranked_runs);
        assert_eq!(
            one.statistics.best_cost_hits,
            three.statistics.best_cost_hits
        );
        for (run_one, run_three) in one.runs.iter().zip(&three.runs) {
            assert_eq!(run_one.assignment, run_three.assignment);
            assert_eq!(run_one.design, run_three.design);
            assert_eq!(run_one.cost, run_three.cost);
            assert_eq!(
                run_one.finite_cost_assignments,
                run_three.finite_cost_assignments
            );
            let (result_one, result_three) = (&run_one.result, &run_three.result);
            assert_eq!(
                result_one.processed_assignments,
                result_three.processed_assignments
            );
            assert_eq!(
                format!("{:?}", result_one.assignment_results),
                format!("{:?}", result_three.assignment_results)
            );
            let mut diagnostics_one = result_one.diagnostics.clone();
            let mut diagnostics_three = result_three.diagnostics.clone();
            diagnostics_one.elapsed_seconds = 0.0;
            diagnostics_three.elapsed_seconds = 0.0;
            assert_eq!(
                format!("{diagnostics_one:?}"),
                format!("{diagnostics_three:?}")
            );
        }
    }
    assert_eq!(serial_independent.designs, parallel_independent.designs);
    assert_eq!(
        serial_independent.total_cost,
        parallel_independent.total_cost
    );
    assert_eq!(
        serial_independent.kept_start,
        parallel_independent.kept_start
    );
    assert_eq!(
        serial_independent.component_total_cost,
        parallel_independent.component_total_cost
    );
    for (one, three) in serial_independent
        .starts
        .iter()
        .flatten()
        .zip(parallel_independent.starts.iter().flatten())
    {
        assert_eq!(
            (one.status, &one.result, one.cost),
            (three.status, &three.result, three.cost)
        );
        let counts = |start: &IndependentStart| {
            start
                .search
                .as_ref()
                .map(|search| (search.n_iterations, format!("{:?}", search.counts)))
        };
        assert_eq!(counts(one), counts(three));
    }
}

/// Step 6 accepts box component regions with one worker and gives the same GA runs with three workers.
///
/// Each region is the box of the design bounds of its component. The budgets are tiny.
/// Regression: step 6 converted every region to a planar copy for every worker count, so a box,
/// convex hull, corner, or dynamic region failed before the first GA run, also with the default
/// single worker.
#[test]
fn metaheuristic_study_accepts_box_regions_with_one_and_three_workers() {
    let problem = uav_problem().unwrap();
    let catalogues = bound_box_catalogues(&problem);
    let regions: Vec<Vec<Region>> = (0..problem.variant_names.len())
        .map(|_| {
            QuadrotorComponent::all()
                .iter()
                .map(|component| {
                    let columns = component_columns(*component);
                    let bounds = DesignBox::new(
                        problem.design_space.lower().select(Axis(0), &columns),
                        problem.design_space.upper().select(Axis(0), &columns),
                    )
                    .unwrap();
                    Region::BoundingBox(BoundingBoxRegion::new(bounds).unwrap())
                })
                .collect()
        })
        .collect();
    let run = |workers: usize| {
        let options = UavStudyOptions {
            family_maximum_evaluations: Some(60),
            number_metaheuristic_runs: 1,
            metaheuristic_population_size: 2,
            metaheuristic_generations: 1,
            workers: WorkerCount::new(workers).unwrap(),
            ..Default::default()
        };
        metaheuristic_study(
            &problem,
            &catalogues,
            &regions,
            &[None; 5],
            &options,
            &mut |_| {},
        )
        .unwrap()
    };
    let (one, three) = (run(1), run(3));
    assert_eq!(one.len(), 5);
    for (one, three) in one.iter().zip(&three) {
        assert_eq!(one.statistics.ranked_runs, three.statistics.ranked_runs);
        for (run_one, run_three) in one.runs.iter().zip(&three.runs) {
            assert_eq!(
                (&run_one.assignment, &run_one.design, run_one.cost),
                (&run_three.assignment, &run_three.design, run_three.cost)
            );
            assert_eq!(
                format!("{:?}", run_one.result.assignment_results),
                format!("{:?}", run_three.result.assignment_results)
            );
        }
    }
}

/// Step 6 with shared GA assignments keeps the GA choices and costs of independent runs, and it does less work.
///
/// The quadrotor cost and hull constraints are deterministic and the cost searches draw no random numbers,
/// so a reused assignment equals a new solve. The budgets are tiny.
/// Regression: a shared run that changes a GA decision, drops a reused assignment from its summaries,
/// or runs on several workers although sharing needs the runs in order.
#[test]
fn shared_metaheuristic_assignments_keep_the_independent_choices() {
    let problem = uav_problem().unwrap();
    let catalogues = bound_box_catalogues(&problem);
    let independent = UavStudyOptions {
        maximum_iterations: 2,
        number_samples: 6,
        minimum_padding: 0,
        maximum_padding: 10,
        family_maximum_evaluations: Some(60),
        commonality_maximum_evaluations: 50,
        number_metaheuristic_runs: 3,
        metaheuristic_population_size: 2,
        metaheuristic_generations: 2,
        ..Default::default()
    };
    let shared = UavStudyOptions {
        share_metaheuristic_assignments: true,
        ..independent.clone()
    };
    let seeds = qualify_seeds(&problem, &catalogues, &independent.seed_repair).unwrap();
    let spaces = solution_spaces(
        &problem,
        &catalogues,
        seeds.seeds.view(),
        &independent,
        1,
        &mut |_| {},
    )
    .unwrap();
    let study = |options: &UavStudyOptions| {
        metaheuristic_study(
            &problem,
            &catalogues,
            &spaces.regions(),
            &[None; 5],
            options,
            &mut |_| {},
        )
    };
    let one = study(&independent).unwrap();
    let other = study(&shared).unwrap();
    let solves =
        |components: &[designopt_examples::uav_product_family::ComponentMetaheuristic]| {
            components
                .iter()
                .flat_map(|component| &component.runs)
                .map(|run| run.result.diagnostics.assignment_evaluations)
                .sum::<usize>()
        };
    for (first, second) in one.iter().zip(&other) {
        assert_eq!(first.best_run, second.best_run);
        assert_eq!(first.statistics.ranked_runs, second.statistics.ranked_runs);
        for (run_one, run_two) in first.runs.iter().zip(&second.runs) {
            assert_eq!(run_one.assignment, run_two.assignment);
            assert_eq!(run_one.design, run_two.design);
            assert_eq!(run_one.cost, run_two.cost);
            assert_eq!(
                run_one.finite_cost_assignments,
                run_two.finite_cost_assignments
            );
            assert_eq!(
                format!("{:?}", run_one.result.assignment_results),
                format!("{:?}", run_two.result.assignment_results)
            );
        }
    }
    assert!(solves(&other) < solves(&one));
    let parallel = UavStudyOptions {
        workers: WorkerCount::new(3).unwrap(),
        ..shared
    };
    assert!(parallel.validate().is_err());
    assert!(study(&parallel).is_err());
}
