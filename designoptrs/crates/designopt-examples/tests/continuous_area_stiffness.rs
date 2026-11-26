//! Protect physical compliance, numerical range errors, the batch structure, the independent
//! validation counts, the complete component results, the case figures, the equal results of
//! the parallel continuous-area study, and the values of its results file.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::Path;

use designopt_core::DesignOptError;
use designopt_core::parallel::WorkerCount;
use designopt_examples::continuous_area_stiffness::{
    ContinuousAreaConfig, ContinuousAreaMethod, ContinuousAreaProgress, ContinuousAreaSearchResult,
    ContinuousAreaStudy, ContinuousAreaStudyOptions, IterationLogLevel, area_distribution_plot,
    case_figures, normalized_measure_plots, results_record, results_settings,
    run_continuous_area_study, run_continuous_area_study_with_progress, run_summary_lines,
    two_bar_continuous_area_stiffness,
};
use designopt_examples::lesson_records::bounds_record;
use designopt_examples::run_results::run_results_document;
use ndarray::{Array2, array};

/// Constant sections recover E*A/L and a linear taper converges as the trapezoidal grid is refined.
/// Regression: area interpolation or integration that no longer matches the parallel-bar references,
/// or a range failure that returns a number instead of a numerical error.
#[test]
fn sampled_area_compliance_matches_constant_and_tapered_bar_references() {
    let constant = ContinuousAreaConfig::new([1.0, 2.0], [5.0, 7.0], 100).unwrap();
    let result = two_bar_continuous_area_stiffness(array![[2.0, 3.0]].view(), &constant).unwrap();
    assert!((result[0] - 20.5).abs() < 1e-10);
    let exact = 10.0 / 3.0_f64.ln();
    let mut previous_error = f64::INFINITY;
    for points in [11, 101, 2001] {
        let config = ContinuousAreaConfig::new([2.0, 2.0], [5.0, 5.0], points).unwrap();
        let result =
            two_bar_continuous_area_stiffness(array![[1.0, 3.0, 1.0, 3.0]].view(), &config)
                .unwrap();
        let error = (result[0] - exact).abs();
        assert!(error < previous_error);
        previous_error = error;
    }
    assert!(previous_error < 1e-6 * exact);
    let empty = two_bar_continuous_area_stiffness(Array2::zeros((0, 2)).view(), &constant).unwrap();
    assert!(empty.is_empty());
    assert!(two_bar_continuous_area_stiffness(array![[0.0, 1.0]].view(), &constant).is_err());
    let tiny = ContinuousAreaConfig::new([1.0, 1.0], [1e-200, 1e-200], 2).unwrap();
    assert!(matches!(
        two_bar_continuous_area_stiffness(array![[1e-200, 1e-200]].view(), &tiny),
        Err(DesignOptError::Numerical(_))
    ));
}

/// Return a small study budget with every budget field explicit, so the long study default never reaches the tests.
fn small_study(validation_samples: usize) -> ContinuousAreaStudyOptions {
    ContinuousAreaStudyOptions {
        seeds: vec![4],
        divisions: vec![1, 2],
        sample_counts: vec![16, 24],
        iterations_per_phase: 1,
        integration_points: 50,
        minimum_padding: 16,
        maximum_padding: 32,
        validation_samples,
        random_truss_count: 5,
        iteration_log: IterationLogLevel::Off,
        ..ContinuousAreaStudyOptions::default()
    }
}

/// The batch holds one run per division count and sample count, in that order, and every method of every run
/// receives all its independent validation draws inside its region. Disabled validation draws nothing.
/// Regression: a lost or reordered run, a method that lost validation draws, or a disabled validation that drew.
#[test]
fn area_study_runs_every_case_and_validates_every_region() {
    let study = run_continuous_area_study(&small_study(20)).unwrap();
    let cases: Vec<(usize, usize)> = study
        .runs
        .iter()
        .map(|run| (run.divisions, run.samples))
        .collect();
    assert_eq!(cases, [(1, 16), (1, 24), (2, 16), (2, 24)]);
    for run in &study.runs {
        let methods: Vec<_> = run.methods.iter().map(|search| search.method).collect();
        assert_eq!(methods, ContinuousAreaMethod::ALL);
        for search in &run.methods {
            let validation = search.validation.as_ref().unwrap();
            assert_eq!(validation.draw_count, 20);
            assert_eq!(validation.design_samples.dim(), (20, 2 * run.divisions));
            let purity = validation.empirical_purity.unwrap();
            let (lower, upper) = validation.purity_interval.unwrap();
            assert!(0.0 <= lower && lower <= purity && purity <= upper && upper <= 1.0);
        }
    }
    let disabled = run_continuous_area_study(&ContinuousAreaStudyOptions {
        divisions: vec![1],
        sample_counts: vec![16],
        ..small_study(0)
    })
    .unwrap();
    assert!(
        disabled.runs[0]
            .methods
            .iter()
            .all(|search| search.validation.is_none())
    );
}

/// The progress callback receives each completed run in order, with the run count, and the iteration lines
/// of the selected log level. An error from the callback stops the study and is returned.
/// Regression: missing or reordered progress lines, or a callback failure that the study ignores.
#[test]
fn area_study_reports_progress_and_stops_on_callback_errors() {
    let options = ContinuousAreaStudyOptions {
        iteration_log: IterationLogLevel::Info,
        ..small_study(4)
    };
    let mut runs = Vec::new();
    let mut iteration_lines = 0;
    run_continuous_area_study_with_progress(&options, &mut |event| {
        match event {
            ContinuousAreaProgress::Iteration(line) => {
                assert!(line.contains("iteration") && line.contains("purity="));
                iteration_lines += 1;
            }
            ContinuousAreaProgress::Run { index, count, .. } => runs.push((index, count)),
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(runs, [(1, 4), (2, 4), (3, 4), (4, 4)]);
    // Four runs, three methods, and two iterations (one per phase) give 24 information lines.
    assert_eq!(iteration_lines, 24);
    let stopped = run_continuous_area_study_with_progress(&options, &mut |_| {
        Err(DesignOptError::Io("stop".into()))
    });
    assert!(matches!(stopped, Err(DesignOptError::Io(_))));
}

/// The summary and area figures exist for a two-division-count study, and an invalid setting is rejected.
/// Regression: a missing tendency figure, an area figure that cannot sample a returned region, or an
/// accepted method list with repeated methods.
#[test]
fn area_study_figures_and_settings_follow_their_contracts() {
    let study = run_continuous_area_study(&small_study(0)).unwrap();
    let figures = normalized_measure_plots(&study.runs).unwrap();
    assert_eq!(
        figures
            .measures
            .iter()
            .map(|(divisions, _)| *divisions)
            .collect::<Vec<_>>(),
        [1, 2]
    );
    assert!(figures.tendency.is_some());
    let area = area_distribution_plot(&study.runs[3], [0.001, 1.0], 5).unwrap();
    assert!(area.unwrap().svg.contains("<svg"));
    let repeated = ContinuousAreaStudyOptions {
        methods: vec![ContinuousAreaMethod::Box, ContinuousAreaMethod::Box],
        ..small_study(0)
    };
    assert!(matches!(
        run_continuous_area_study(&repeated),
        Err(DesignOptError::InvalidInput(_))
    ));
}

/// The case figures of a run hold the bar region figures (at most three divisions), the metric views
/// of each method, and the comparison views, under the case-folder names of DesignOptPy. Each region
/// figure has one panel per component method with its title and at least one drawn interval. Without
/// retained iterations, a run gives only its region figures. Every figure is a complete SVG document.
/// Fixture: one and four divisions, 16 samples, two iterations per phase, all three methods.
/// Regression: a lost view set, wrong or missing names, a region figure for four divisions, a region
/// figure without a method panel, or metric views drawn from a run without retained iterations.
#[test]
fn case_figures_hold_the_metric_comparison_and_region_views() {
    let options = ContinuousAreaStudyOptions {
        divisions: vec![1, 4],
        sample_counts: vec![16],
        iterations_per_phase: 2,
        ..small_study(0)
    };
    let study = run_continuous_area_study(&options).unwrap();
    let names = |figures: &[designopt_plotting::NamedPlot]| -> Vec<String> {
        figures.iter().map(|figure| figure.name.clone()).collect()
    };
    let is_document = |figure: &designopt_plotting::NamedPlot| {
        figure.plot.svg.starts_with("<svg ") && figure.plot.svg.ends_with("</svg>")
    };

    let one = case_figures(&study.runs[0]).unwrap();
    let one_names = names(&one);
    for expected in [
        "ComponentSolutionSpace1",
        "ComponentSolutionSpace2",
        "ResultsBox/TotalMeasure",
        "ResultsPlanarTrimming/ComponentMeasures",
        "ResultsCornerRemoval/ComponentMeasures",
        "ResultsComparison/Measure",
    ] {
        assert!(
            one_names.iter().any(|name| name == expected),
            "missing {expected} in {one_names:?}"
        );
    }
    assert!(one.iter().all(is_document));
    for (bar, figure) in one.iter().take(2).enumerate() {
        assert_eq!(figure.name, format!("ComponentSolutionSpace{}", bar + 1));
        // One interval per panel at least: the figure sums the panel counts.
        assert!(figure.plot.plotted >= 1);
        for method in ["Planar trimming", "Corner removal"] {
            let title = format!("Bar {}, {method}", bar + 1);
            assert!(figure.plot.svg.contains(&title), "missing panel {title}");
        }
    }

    let four = case_figures(&study.runs[1]).unwrap();
    let four_names = names(&four);
    assert_eq!(study.runs[1].divisions, 4);
    assert!(
        four_names
            .iter()
            .all(|name| !name.starts_with("ComponentSolutionSpace"))
    );
    assert!(four_names.contains(&"ResultsBox/TotalMeasure".to_string()));
    assert!(four.iter().all(is_document));

    let without_history = run_continuous_area_study(&ContinuousAreaStudyOptions {
        divisions: vec![1],
        keep_diagnostics: false,
        ..options
    })
    .unwrap();
    let regions_only = case_figures(&without_history.runs[0]).unwrap();
    assert_eq!(
        names(&regions_only),
        ["ComponentSolutionSpace1", "ComponentSolutionSpace2"]
    );
    assert!(regions_only.iter().all(is_document));
}

/// A component method keeps the complete library result of its search: the initial regions, the
/// requested options, the work counters, and every retained iteration record with its measures.
/// Regression: a study record that keeps only a summary of the component search, so that evidence of
/// the library result (initial regions, options, measures before trimming, trimming signals, sampler
/// proposals) is no longer available for inspection.
#[test]
fn area_study_keeps_the_complete_component_results() {
    let options = ContinuousAreaStudyOptions {
        divisions: vec![1],
        sample_counts: vec![16],
        methods: vec![ContinuousAreaMethod::Planar, ContinuousAreaMethod::Corner],
        ..small_study(0)
    };
    let study = run_continuous_area_study(&options).unwrap();
    for search in &study.runs[0].methods {
        let ContinuousAreaSearchResult::Components(result) = &search.result else {
            panic!("a component method returned a box result");
        };
        assert_eq!(result.initial_regions.len(), 2);
        assert_eq!(result.candidate_regions.len(), 2);
        assert_eq!(result.options.number_samples, 16);
        assert!(result.sampler_proposals > 0);
        assert_eq!(result.iterations.len(), result.n_iterations);
        for record in &result.iterations {
            assert_eq!(record.number_samples, 16);
            assert_eq!(record.measures_before.len(), 2);
            assert_eq!(record.measures_after.len(), 2);
        }
    }
}

/// Return the debug text of `value` without its wall-clock fields (`elapsed_seconds` and `timings`),
/// which differ between two runs of the same search.
fn without_times(value: &impl std::fmt::Debug) -> String {
    let text = format!("{value:?}");
    let mut output = String::with_capacity(text.len());
    let mut rest = text.as_str();
    while let Some(start) = ["elapsed_seconds: ", "timings: "]
        .iter()
        .filter_map(|field| rest.find(field).map(|index| (index, field.len())))
        .min()
    {
        output.push_str(&rest[..start.0 + start.1]);
        rest = &rest[start.0 + start.1..];
        // Skip the value: everything up to the next comma or closing bracket at its own depth.
        let mut depth = 0_usize;
        let end = rest
            .char_indices()
            .find(|&(_, character)| match character {
                '(' | '[' | '{' => {
                    depth += 1;
                    false
                }
                ')' | ']' | '}' if depth > 0 => {
                    depth -= 1;
                    false
                }
                ',' | ')' | ']' | '}' => depth == 0,
                _ => false,
            })
            .map_or(rest.len(), |(index, _)| index);
        output.push('_');
        rest = &rest[end..];
    }
    output.push_str(rest);
    output
}

/// Run the study with `workers` threads and return the progress events and the study.
fn run_with_workers(
    options: &ContinuousAreaStudyOptions,
    workers: usize,
) -> (Vec<String>, ContinuousAreaStudy) {
    let options = ContinuousAreaStudyOptions {
        workers: WorkerCount::new(workers).unwrap(),
        ..options.clone()
    };
    let mut events = Vec::new();
    let study = run_continuous_area_study_with_progress(&options, &mut |event| {
        events.push(match event {
            ContinuousAreaProgress::Iteration(line) => line.to_string(),
            ContinuousAreaProgress::Run {
                index, count, run, ..
            } => format!("run {index} of {count}: {:?}", run_summary_lines(run)),
        });
        Ok(())
    })
    .unwrap();
    (events, study)
}

/// With three workers, the progress events and the complete results of every method (the library
/// result with its regions, counters, and iteration records, the measure, and the validation) equal
/// those of one worker, apart from wall-clock times. A callback error stops the study at the same
/// event with the same error.
/// Regression: a method that shares a generator or an evaluator with another method, a parallel
/// study that keeps less evidence than the serial study, events in completion order, or a callback
/// error that the parallel study ignores or reports at another event.
#[test]
fn parallel_area_study_matches_the_serial_study() {
    let options = ContinuousAreaStudyOptions {
        iteration_log: IterationLogLevel::All,
        ..small_study(8)
    };
    let (serial_events, serial) = run_with_workers(&options, 1);
    let (parallel_events, parallel) = run_with_workers(&options, 3);
    assert_eq!(serial_events, parallel_events);
    assert_eq!(serial.runs.len(), 4);
    assert_eq!(without_times(&serial.runs), without_times(&parallel.runs));

    // Stop at the fifth line: the serial and the parallel study stop there with the callback error.
    let stopped = |workers: usize| {
        let mut seen = Vec::new();
        let result = run_continuous_area_study_with_progress(
            &ContinuousAreaStudyOptions {
                workers: WorkerCount::new(workers).unwrap(),
                ..options.clone()
            },
            &mut |event| {
                if let ContinuousAreaProgress::Iteration(line) = event {
                    seen.push(line.to_string());
                }
                if seen.len() == 5 {
                    return Err(DesignOptError::Io("stop at the fifth line".into()));
                }
                Ok(())
            },
        );
        (seen, result.unwrap_err().to_string())
    };
    assert_eq!(stopped(1), stopped(3));
}

/// Read one reference-vector file of this crate as a JSON value.
fn reference_vector(name: &str) -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reference-vectors")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap()
}

/// The `settings` object of the results file equals the DesignOptPy settings of both reference cases.
///
/// Fixture: `G348-continuous-area-results-settings.json`, cases `default-model` and `changed-model`. Each case
/// builds its options by hand from the case inputs with the Rust field names; the other fields keep their
/// defaults, as the DesignOptPy run keeps its other keywords at their defaults. `results_settings` runs nothing,
/// so the growth rate 0 of `changed-model`, which stops a component search, needs no run. Comparison: exact
/// `serde_json::Value` equality, so the integer and float kinds must agree.
///
/// Regression: a key spelled after a Rust field (`young_moduli`), a float written as an integer or the reverse,
/// or a one-language setting in the file.
#[test]
fn results_settings_match_the_reference_vector() {
    let vector = reference_vector("G348-continuous-area-results-settings.json");
    let default_model = ContinuousAreaStudyOptions {
        divisions: vec![1],
        sample_counts: vec![8],
        iterations_per_phase: 1,
        minimum_padding: 8,
        maximum_padding: 16,
        validation_samples: 0,
        random_truss_count: 0,
        ..ContinuousAreaStudyOptions::default()
    };
    let changed_model = ContinuousAreaStudyOptions {
        seeds: vec![7, 3],
        divisions: vec![2, 1],
        methods: vec![ContinuousAreaMethod::Corner, ContinuousAreaMethod::Box],
        bar_lengths: [2.0, 0.5],
        young_moduli: [70e9, 210e9],
        area_bounds: [0.01, 0.5],
        integration_points: 20,
        stiffness_lower_factor: 0.0,
        stiffness_upper_factor: 2.0,
        growth_rate: 0.0,
        ..default_model.clone()
    };
    let cases = vector["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 2);
    for (name, options) in [
        ("default-model", default_model),
        ("changed-model", changed_model),
    ] {
        let case = cases.iter().find(|case| case["name"] == name).unwrap();
        assert_eq!(case["inputs"]["case_figures"], false);
        assert_eq!(
            results_settings(&options, false),
            case["settings"],
            "{name}"
        );
    }
}

/// The `results` object of the results file holds every run and method of the study record, in record order,
/// with the values of the record, and the results-file format accepts the document.
///
/// Fixture: `small_study(4)`: divisions 1 and 2, sample counts 16 and 24, seed 4, the three methods, and 4
/// validation draws per region. Expected: 4 run objects with the `divisions`, `samples`, and `seed` integers of
/// the record; the methods `box`, `planar`, `corner`; per method, `normalized_measure` (exact), `iterations`
/// (`n_iterations`), and `validation_draws` (4) equal to the record; only the box object has `box`, equal to
/// `bounds_record` of its candidate box. `run_results_document` returns `Ok`, so the tree holds no `null`.
///
/// Regression: a lost or reordered run or method, a value that differs from the study record, or a `null` from
/// a nonfinite float.
#[test]
fn results_record_holds_every_run_and_method_of_the_study() {
    let study = run_continuous_area_study(&small_study(4)).unwrap();
    let results = results_record(&study);
    let runs = results["runs"].as_array().unwrap();
    assert_eq!(runs.len(), 4);
    for (entry, run) in runs.iter().zip(&study.runs) {
        assert_eq!(entry["divisions"], run.divisions);
        assert_eq!(entry["samples"], run.samples);
        assert_eq!(entry["seed"], run.seed);
        let methods = entry["methods"].as_array().unwrap();
        let names: Vec<&str> = methods
            .iter()
            .map(|method| method["method"].as_str().unwrap())
            .collect();
        assert_eq!(names, ["box", "planar", "corner"]);
        for (method, search) in methods.iter().zip(&run.methods) {
            assert_eq!(
                method["normalized_measure"].as_f64(),
                search.normalized_measure
            );
            let validation = search.validation.as_ref().unwrap();
            assert_eq!(method["validation_draws"], validation.draw_count);
            assert_eq!(method["validation_draws"], 4);
            match &search.result {
                ContinuousAreaSearchResult::Box(result) => {
                    assert_eq!(method["iterations"], result.n_iterations);
                    assert_eq!(method["box"], bounds_record(&result.candidate_box));
                }
                ContinuousAreaSearchResult::Components(result) => {
                    assert_eq!(method["iterations"], result.n_iterations);
                    assert!(method.get("box").is_none());
                }
            }
        }
    }
    run_results_document(
        "application_continuous_area_stiffness",
        0.0,
        results_settings(&small_study(4), false),
        results,
    )
    .unwrap();
}
