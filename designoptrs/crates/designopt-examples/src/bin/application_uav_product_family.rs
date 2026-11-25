//! Design a family of five quadrotor products with solution spaces, in seven steps.
//! From designoptrs, run
//! `cargo run --release -p designopt-examples --bin application_uav_product_family`.
//! The study uses the bundled quadrotor catalogue of `designopt-applications`. `--catalogue-folder DIRECTORY`
//! reads the five component facet files of DIRECTORY instead.
//! `--preview` evaluates the stored design of each product with the model, prints the responses, and runs no step.
//!
//! The steps follow the `uav_product_family` module of this crate:
//! 1. Seeds: check the stored start of each product and repair it when it fails.
//! 2. Solution spaces: grow a box space and a component space around each seed.
//! 3. Product-family design: search the assignments of each component inside the box spaces and
//!    inside the component spaces, and minimize the cost of each assignment.
//! 4. Solution-compensation spaces (only with `--compensation`): grow A-space regions of the shared
//!    components, in which each sample is evaluated by a propeller (B-space) search, search their
//!    family, then grow propeller regions with the shared family fixed and search their family.
//! 5. Commonality heuristic: estimate the smallest number of designs of each component.
//! 6. Metaheuristic: repeat a genetic algorithm (GA) family search of each component.
//! 7. Independent designs: minimize the cost of each product alone, from several valid starts.
//!
//! The cost summary then compares the cheapest family of each search with the independent designs.
//! A design is good when it meets all performance requirements of its product. It is physically
//! feasible when each component lies inside its catalogue hull. A valid design is good and physically feasible.
//!
//! A call without options runs the full study with the defaults of `UavStudyOptions`.
//! The full study is long; the component searches of step 2 take most of the time.
//! For a first look, add `--fast-first-run`. It runs every step with small budgets. Its regions are
//! much smaller, so fewer products share a design, and its costs differ from the full study.
//! Options replace single settings (see `print_usage`). `--fast-first-run` applies
//! first, so other options change its budgets.
//!
//! A plain run saves `Console Output.txt` and the SVG figures of each component into a new run folder
//! `RESULTS/application_uav_product_family/YYYY-MM-DD_HH-MM-SS` below the current folder, then opens
//! the figure index. `--no-show` saves without opening the index, `--no-save` writes no file, and
//! `--output DIRECTORY` replaces `RESULTS` as the parent of the run folder.
//!
//! `--threads N` runs the products of steps 2 and 7 and the GA runs of step 6 on up to N threads.
//! Each product and each GA run draws from its own random stream, so the results are the same with
//! any N. With one thread (the default), each progress line prints as it occurs. With more threads,
//! the lines of one product or run print together when it ends, in product and run order, and the
//! printed times include the wait for a processor.
//!
//! `--share-ga-assignments` lets the later GA runs of one component reuse the assignments that its
//! earlier runs solved. The GA choices and costs stay the same, but the later runs do less work, so
//! the step 6 run times no longer describe independent runs. It runs the GA runs in order on one thread,
//! so it cannot be combined with `--threads` above 1.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::PathBuf;
use std::time::Instant;

use designopt_applications::{
    QuadrotorComponent, bundled_quadrotor_catalogues, load_quadrotor_catalogues,
};
use designopt_core::DesignBox;
use designopt_core::parallel::WorkerCount;
use designopt_examples::uav_product_family::{
    ComponentFamilySearch, ComponentMetaheuristic, UavStudyOptions, box_family_design,
    cheapest_assignment, commonality_heuristic, compensation_study, component_columns,
    component_family_design, cost_summary, family_member_designs, independent_designs,
    metaheuristic_study, preview_stored_designs, qualify_seeds, solution_spaces, study_stream,
};
use designopt_examples::uav_seed_search::uav_problem;
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_plotting::style::{BLUE, CYAN, GOOD_COLOR, NEUTRAL_COLOR, PURPLE, YELLOW};
use designopt_plotting::{BoxOverlay, ColorCategory, PlotOptions, scatter_svg_colored_with_boxes};
use designopt_regions::{Region, RegionSamplingOptions, ShapeDefinition, sample_region};
use designopt_sso::family::{AssignmentScheme, FamilyOptimizationResult};
use ndarray::{Array1, Array2};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

type Error = Box<dyn std::error::Error>;

/// One color per product, in product order, for the figures: the four item colors and dark grey.
/// Green and red stay reserved for good and bad designs.
const PRODUCT_COLORS: [[u8; 3]; 5] = [BLUE, CYAN, YELLOW, PURPLE, NEUTRAL_COLOR];

/// Command-line inputs: the optional catalogue folder, the study settings, and the run options.
struct Arguments {
    /// Folder of caller catalogue files, or None for the bundled catalogue.
    catalogue_folder: Option<PathBuf>,
    options: UavStudyOptions,
    report_every: usize,
    run: RunOptions,
}

/// Print the options of this example. The usage text prints before a run starts, so no run folder records it.
fn print_usage() {
    println!(
        "Usage: application_uav_product_family [options]
  --catalogue-folder DIRECTORY   read the five component facet files of DIRECTORY (bundled catalogue)
  --preview                      evaluate the stored designs only; run no search and draw no figure
  --fast-first-run               small budgets for a first run of every step (applied first)
  --random-seed N                seed of the private random streams (4)
  --threads N                    threads of the products of steps 2 and 7 and the GA runs of step 6 (1)
  --max-iterations N             iterations of each SSO phase (300)
  --samples N                    designs sampled in each SSO iteration (300)
  --growth-rate X                initial SSO growth rate (0.01)
  --target-accepted-fraction X   accepted fraction that adaptive growth aims at (0.8)
  --minimum-padding N            fewest padding rows of each component iteration (1000)
  --maximum-padding N            most padding rows of each component iteration (10000)
  --check-redundancy-cadence N   cut-adding updates between redundancy proofs (5)
  --shape-definition NAME        none, extremes, or extremes-and-anchors (none)
  --seed-repair-iterations N     SQP iterations of each seed repair (60)
  --family-evaluations N|inf     allowance of each assignment cost search (inf)
  --commonality-evaluations N    allowance of each commonality check of steps 3 and 5 (3000)
  --individual-evaluations N|inf allowance of each independent-design search (100000)
  --constraint-tolerance X       tolerance of the cost searches and step 7 (0)
  --constraint-backoff X         back-off of the component cost refinement (1e-4)
  --metaheuristic-runs N         GA runs per component (5)
  --population-size N            GA population size (5)
  --generations N                GA generations (20)
  --share-ga-assignments         reuse solved assignments across the GA runs of a component (off; one thread)
  --compensation                run the solution-compensation study of step 4 (off)
  --compensation-seed-attempts N starts of each step 4 seed search (10 per searched coordinate)
  --compensation-evaluations N   allowance of each B-space search of step 4 (3000)
  --recovery-evaluations N       allowance of each full-design recovery of step 4 (1000)
  --no-commonality-heuristic     skip step 5
  --no-metaheuristic             skip step 6
  --no-history                   keep no SSO iteration records and no GA candidates
  --report-every N               SSO progress line interval in iterations, 0 for none (50)
  --no-show                      save the run folder, but do not open the figure index
  --no-save                      write no file (no run folder and no figures)
  --output DIRECTORY             create the run folder below DIRECTORY instead of RESULTS"
    );
}

/// Parse a value of one option, or return an error that names the option.
fn parse<T: std::str::FromStr>(flag: &str, value: Option<String>) -> Result<T, Error> {
    value
        .ok_or_else(|| format!("{flag} requires a value"))?
        .parse()
        .map_err(|_| format!("{flag} has an invalid value").into())
}

/// Parse a positive allowance, or `inf` for no allowance.
fn parse_allowance(flag: &str, value: Option<String>) -> Result<Option<usize>, Error> {
    match value.as_deref() {
        Some("inf") => Ok(None),
        _ => Ok(Some(parse(flag, value)?)),
    }
}

/// Read the options, including the run options `--no-show`, `--no-save`, and `--output DIRECTORY`.
/// Reading the options creates no file.
/// Return an error for an unknown option, a missing or repeated value, or an invalid value.
fn arguments() -> Result<Arguments, Error> {
    let inputs: Vec<String> = std::env::args().skip(1).collect();
    let mut parsed = Arguments {
        catalogue_folder: None,
        options: if inputs.iter().any(|input| input == "--fast-first-run") {
            UavStudyOptions::fast_first_run()
        } else {
            UavStudyOptions::default()
        },
        report_every: 50,
        run: RunOptions::new(
            env!("CARGO_BIN_NAME"),
            Capabilities {
                diagnostics: false,
                figures: true,
            },
        ),
    };
    let mut rest = inputs.into_iter();
    while let Some(flag) = rest.next() {
        if parsed.run.accept(&flag, &mut rest)? {
            continue;
        }
        let options = &mut parsed.options;
        match flag.as_str() {
            "--catalogue-folder" => {
                // A missing value must not consume the next option, as for --output.
                let folder = rest
                    .next()
                    .filter(|folder| !folder.starts_with("--"))
                    .ok_or("--catalogue-folder requires a directory")?;
                if parsed
                    .catalogue_folder
                    .replace(PathBuf::from(folder))
                    .is_some()
                {
                    return Err("give --catalogue-folder at most once".into());
                }
            }
            "--preview" => options.run_optimization = false,
            "--fast-first-run" => {}
            "--random-seed" => options.random_seed = parse(&flag, rest.next())?,
            "--threads" => {
                options.workers = WorkerCount::new(parse(&flag, rest.next())?)
                    .ok_or("--threads must be at least 1")?;
            }
            "--max-iterations" => options.maximum_iterations = parse(&flag, rest.next())?,
            "--samples" => options.number_samples = parse(&flag, rest.next())?,
            "--growth-rate" => options.growth_rate = parse(&flag, rest.next())?,
            "--target-accepted-fraction" => {
                options.target_accepted_fraction = parse(&flag, rest.next())?;
            }
            "--minimum-padding" => options.minimum_padding = parse(&flag, rest.next())?,
            "--maximum-padding" => options.maximum_padding = parse(&flag, rest.next())?,
            "--check-redundancy-cadence" => {
                options.check_redundancy_cadence = parse(&flag, rest.next())?;
            }
            "--shape-definition" => {
                let name: String = parse(&flag, rest.next())?;
                options.shape_definition = ShapeDefinition::parse(&name)?;
            }
            "--seed-repair-iterations" => {
                options.seed_repair.solver.common.max_iterations = parse(&flag, rest.next())?;
            }
            "--family-evaluations" => {
                options.family_maximum_evaluations = parse_allowance(&flag, rest.next())?;
            }
            "--commonality-evaluations" => {
                options.commonality_maximum_evaluations = parse(&flag, rest.next())?;
            }
            "--individual-evaluations" => {
                options.individual_maximum_evaluations = parse_allowance(&flag, rest.next())?;
            }
            "--constraint-tolerance" => options.constraint_tolerance = parse(&flag, rest.next())?,
            "--constraint-backoff" => options.constraint_backoff = parse(&flag, rest.next())?,
            "--metaheuristic-runs" => {
                options.number_metaheuristic_runs = parse(&flag, rest.next())?;
            }
            "--population-size" => {
                options.metaheuristic_population_size = parse(&flag, rest.next())?;
            }
            "--generations" => options.metaheuristic_generations = parse(&flag, rest.next())?,
            "--share-ga-assignments" => options.share_metaheuristic_assignments = true,
            "--compensation" => options.use_compensation = true,
            "--compensation-seed-attempts" => {
                options.compensation_seed_maximum_attempts = Some(parse(&flag, rest.next())?);
            }
            "--compensation-evaluations" => {
                options.compensation_maximum_evaluations = parse(&flag, rest.next())?;
            }
            "--recovery-evaluations" => {
                options.recovery_maximum_evaluations = parse(&flag, rest.next())?;
            }
            "--no-commonality-heuristic" => options.run_commonality_heuristic = false,
            "--no-metaheuristic" => options.run_metaheuristic = false,
            "--no-history" => options.retain_history = false,
            "--report-every" => parsed.report_every = parse(&flag, rest.next())?,
            "--help" => {
                print_usage();
                std::process::exit(0);
            }
            _ => {
                print_usage();
                return Err(format!("unknown option {flag}").into());
            }
        }
    }
    parsed.options.validate()?;
    Ok(parsed)
}

/// Format an optional cost, or `unavailable`.
fn cost_text(value: Option<f64>) -> String {
    value.map_or("unavailable".to_string(), |cost| format!("{cost:.0}"))
}

/// Format an assignment with one-based group labels, as `[1 2 1 3 4]`.
fn assignment_text(assignment: &AssignmentScheme) -> String {
    let labels: Vec<String> = assignment
        .groups()
        .iter()
        .map(|group| (group + 1).to_string())
        .collect();
    format!("[{}]", labels.join(" "))
}

/// Return the cheapest finite cost of each component of one family search.
fn component_minima(results: &[&FamilyOptimizationResult]) -> Vec<Option<f64>> {
    results
        .iter()
        .map(|result| cheapest_assignment(result, false).map(|(_, _, cost)| cost))
        .collect()
}

/// Return the member designs of the cheapest family (or the unshared family) of one search.
fn member_designs(
    results: &[&FamilyOptimizationResult],
    unshared_only: bool,
    products: usize,
) -> Vec<Option<Array1<f64>>> {
    let choices: Vec<_> = results
        .iter()
        .map(|result| {
            cheapest_assignment(result, unshared_only)
                .map(|(assignment, design, _)| (assignment, design))
        })
        .collect();
    family_member_designs(&choices, products).map_or_else(
        || vec![None; products],
        |designs| designs.into_iter().map(Some).collect(),
    )
}

/// Print the box family and the component family of one component (step 3) through `out`.
fn print_family(
    out: &RunOutput,
    component: QuadrotorComponent,
    box_family: &FamilyOptimizationResult,
    search: &ComponentFamilySearch,
) {
    let commonality = &search.commonality;
    say!(
        out,
        "  {component:?}: patterns feasible {}, failed {}, unresolved {}; commonality checks {}, pruned {}, complete {}",
        commonality.patterns.len(),
        commonality.failed_patterns.len(),
        commonality.unresolved_patterns.len(),
        commonality.number_evaluations,
        commonality.number_pruned,
        commonality.complete
    );
    for (name, result) in [("box", box_family), ("component", &search.family)] {
        let feasible = result
            .candidates
            .as_deref()
            .unwrap_or_default()
            .iter()
            .filter(|candidate| candidate.cost.is_some())
            .count();
        let best = cheapest_assignment(result, false);
        say!(
            out,
            "    {name} family: {feasible} assignments with a verified cost; cheapest {} cost {}; traversal complete {}",
            best.as_ref()
                .map_or("none".to_string(), |(assignment, _, _)| assignment_text(
                    assignment
                )),
            cost_text(best.map(|(_, _, cost)| cost)),
            result.traversal_complete
        );
    }
}

/// Print the GA report of one component (step 6) through `out`.
fn print_metaheuristic(
    out: &RunOutput,
    component: QuadrotorComponent,
    study: &ComponentMetaheuristic,
    exhaustive: Option<f64>,
) {
    let statistics = &study.statistics;
    let best = &study.runs[study.best_run];
    say!(
        out,
        "  {component:?}: best run {} of {}: {} cost {}; exhaustive cost {}",
        study.best_run + 1,
        study.runs.len(),
        best.assignment
            .as_ref()
            .map_or("none".to_string(), assignment_text),
        cost_text(best.cost),
        cost_text(exhaustive)
    );
    for (label, run) in [
        ("median-ranked", statistics.median_run),
        ("worst", statistics.worst_run),
    ] {
        let record = &study.runs[run];
        say!(
            out,
            "    {label} run {}: cost {}; finite-cost assignments {}; {:.1} s",
            run + 1,
            cost_text(record.cost),
            record.finite_cost_assignments,
            record.elapsed_seconds
        );
    }
    say!(
        out,
        "    finite runs {}/{}; best-cost hits {}; distinct assignments {}",
        statistics.finite_runs,
        study.runs.len(),
        statistics.best_cost_hits,
        statistics
            .distinct_assignments
            .map_or("unavailable".to_string(), |count| count.to_string())
    );
    if let Some(summary) = statistics.cost_summary {
        say!(
            out,
            "    cost: best {:.0}; median {:.0}; worst {:.0}; IQR {:.0}",
            summary.minimum,
            summary.median,
            summary.maximum,
            summary.interquartile_range
        );
    }
    if let Some(gap) = statistics.exhaustive_gap {
        say!(
            out,
            "    exhaustive-best hits {}; gap to exhaustive (%): median {:.3}; 95th percentile {:.3}; worst {:.3}",
            gap.hits,
            gap.median_gap_percent,
            gap.percentile95_gap_percent,
            gap.worst_gap_percent
        );
    }
}

/// Write the figures of each component into the run folder of `output`: solution spaces, family cost
/// against the number of designs, and the GA run costs. Region samples are drawn from a separate
/// stream, so the study is unchanged.
fn write_figures(
    output: &RunOutput,
    boxes: &[DesignBox],
    regions: &[Vec<Region>],
    box_families: &[FamilyOptimizationResult],
    component_families: &[ComponentFamilySearch],
    metaheuristic: Option<&[ComponentMetaheuristic]>,
) -> Result<(), Error> {
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    for component in QuadrotorComponent::all() {
        let index = component.output_column();
        let columns = component_columns(component);
        let names = component.property_names();
        let prefix = format!(
            "component-{}-{}",
            index + 1,
            format!("{component:?}").to_lowercase()
        );
        // Solution spaces: samples inside each component region and the box space of each product,
        // projected onto the first two component coordinates.
        let mut points = Vec::new();
        let mut colors = Vec::new();
        let mut overlays = Vec::new();
        for (product, product_regions) in regions.iter().enumerate() {
            if let Ok(sample) = sample_region(
                &product_regions[index],
                200,
                &mut rng,
                &RegionSamplingOptions::default(),
            ) {
                for row in sample.samples.rows() {
                    points.push([row[0], row[1]]);
                    colors.push(PRODUCT_COLORS[product]);
                }
            }
            overlays.push(BoxOverlay {
                lower: [
                    boxes[product].lower()[columns[0]],
                    boxes[product].lower()[columns[1]],
                ],
                upper: [
                    boxes[product].upper()[columns[0]],
                    boxes[product].upper()[columns[1]],
                ],
                color: PRODUCT_COLORS[product],
                label: String::new(),
                dashed: false,
            });
        }
        // One legend entry per product: its color marks its samples and its box.
        let categories: Vec<ColorCategory> = (0..regions.len())
            .map(|product| ColorCategory {
                color: PRODUCT_COLORS[product],
                label: format!("product {}", product + 1),
            })
            .collect();
        let matrix = Array2::from_shape_fn((points.len(), 2), |(row, column)| points[row][column]);
        output.write_svg(
            &format!("{prefix}-solution-spaces.svg"),
            &scatter_svg_colored_with_boxes(
                matrix.view(),
                &colors,
                &categories,
                &overlays,
                &PlotOptions {
                    title: format!(
                        "{component:?}: component spaces (points) and box spaces (rectangles)"
                    ),
                    x_label: names[0].into(),
                    y_label: names[1].into(),
                    ..Default::default()
                },
            )?,
        )?;
        // Family cost against the number of component designs: box assignments blue, component purple.
        let mut points = Vec::new();
        let mut colors = Vec::new();
        for (result, color) in [
            (&box_families[index], BLUE),
            (&component_families[index].family, PURPLE),
        ] {
            for candidate in result.candidates.as_deref().unwrap_or_default() {
                if let Some(cost) = candidate.cost {
                    points.push([candidate.assignment.number_of_groups() as f64, cost]);
                    colors.push(color);
                }
            }
        }
        let matrix = Array2::from_shape_fn((points.len(), 2), |(row, column)| points[row][column]);
        output.write_svg(
            &format!("{prefix}-cost-vs-designs.svg"),
            &scatter_svg_colored_with_boxes(
                matrix.view(),
                &colors,
                &[
                    ColorCategory {
                        color: BLUE,
                        label: "box assignment".into(),
                    },
                    ColorCategory {
                        color: PURPLE,
                        label: "component assignment".into(),
                    },
                ],
                &[],
                &PlotOptions {
                    title: format!("{component:?}: family cost per number of component designs"),
                    x_label: "Number of component designs".into(),
                    y_label: "Family cost".into(),
                    ..Default::default()
                },
            )?,
        )?;
        // GA run costs: the runs that reach the best cost green, the others blue.
        if let Some(study) = metaheuristic {
            let runs = &study[index].runs;
            let best = study[index].statistics.best_cost;
            let finite: Vec<(usize, f64)> = runs
                .iter()
                .enumerate()
                .filter_map(|(run, record)| {
                    record
                        .cost
                        .filter(|cost| cost.is_finite())
                        .map(|cost| (run, cost))
                })
                .collect();
            let matrix = Array2::from_shape_fn((finite.len(), 2), |(row, column)| {
                if column == 0 {
                    (finite[row].0 + 1) as f64
                } else {
                    finite[row].1
                }
            });
            let colors: Vec<[u8; 3]> = finite
                .iter()
                .map(|(_, cost)| {
                    if best.is_some_and(|value| (cost - value).abs() <= 1e-8 * value.abs().max(1.0))
                    {
                        GOOD_COLOR
                    } else {
                        BLUE
                    }
                })
                .collect();
            output.write_svg(
                &format!("{prefix}-metaheuristic-runs.svg"),
                &scatter_svg_colored_with_boxes(
                    matrix.view(),
                    &colors,
                    &[
                        ColorCategory {
                            color: GOOD_COLOR,
                            label: "run reaches the best cost".into(),
                        },
                        ColorCategory {
                            color: BLUE,
                            label: "other run".into(),
                        },
                    ],
                    &[],
                    &PlotOptions {
                        title: format!("{component:?}: GA run costs"),
                        x_label: "Run".into(),
                        y_label: "Family cost".into(),
                        ..Default::default()
                    },
                )?,
            )?;
        }
    }
    Ok(())
}

/// Run the seven steps for the five products and print the evidence of each step as it occurs.
/// The options and the catalogues are read before the run folder is created, so invalid input creates no folder.
/// `--preview` stops after the stored-design lines. A saved run writes the figures of each component at its end.
fn main() -> Result<(), Error> {
    let started = Instant::now();
    let arguments = arguments()?;
    let options = &arguments.options;
    let catalogues = &match &arguments.catalogue_folder {
        Some(folder) => load_quadrotor_catalogues(folder, &Default::default())?.catalogues,
        None => bundled_quadrotor_catalogues()?,
    };
    let problem = uav_problem()?;
    let products = problem.variant_names.len();
    let mut run = arguments.run;
    // The study prints its own ordered iteration lines, so INFO records would repeat them. Records from worker
    // threads would also break the item order of the progress blocks, so more workers show no record.
    if !options.workers.is_serial() {
        run.log_level = log::LevelFilter::Off;
    }
    let out = run.start()?;
    match &arguments.catalogue_folder {
        Some(folder) => say!(out, "Catalogue: files of {}.", folder.display()),
        None => say!(out, "Catalogue: bundled quadrotor catalogue."),
    }
    // The preview: the model responses of the stored start of each product, without any search.
    let preview = preview_stored_designs(&problem, catalogues)?;
    for (variant, name) in problem.variant_names.iter().enumerate() {
        let measure = preview.performance.row(variant);
        say!(
            out,
            "Stored design of {name}: thrust-to-weight {:.3}, hover {:.3} min, speed {:.3} m/s, clearance {:.3} m, package {:.3} inch; largest hull deficit {:.3}",
            measure[0],
            measure[1],
            measure[2],
            measure[3],
            measure[4],
            preview
                .physical_feasibility
                .row(variant)
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
        );
    }
    if !options.run_optimization {
        say!(
            out,
            "Preview only. Run without --preview to run steps 1 to 7."
        );
        say!(
            out,
            "Elapsed time: {:.1} s.",
            started.elapsed().as_secs_f64()
        );
        out.finish()?;
        return Ok(());
    }
    say!(
        out,
        "Steps 1 to 7 start for {products} products. Each box and component search runs {} exploration and {} consolidation iterations with {} samples per iteration.",
        options.maximum_iterations,
        options.maximum_iterations,
        options.number_samples
    );
    say!(
        out,
        "The full study is long. For a first look, stop the run and add --fast-first-run. {}",
        if out.folder().is_some() {
            "Figures and the console record go to the run folder."
        } else {
            "The run writes no file."
        }
    );
    // Each product of step 2 and each GA run of step 6 draws from its own stream.
    // Steps 3 to 5 and step 4 share the study stream.
    let mut rng = study_stream(options.random_seed);
    let mut progress = |line: &str| say!(out, "{line}");

    // Step 1: one qualified seed per product, before any search.
    let seeds = qualify_seeds(&problem, catalogues, &options.seed_repair)?;
    for (name, search) in problem.variant_names.iter().zip(&seeds.searches) {
        let repair = search.repairs.first().and_then(Option::as_ref);
        say!(
            out,
            "Step 1, {name}: seed qualified; repaired {}; largest original deficit {:.4}; repair model rows {}",
            repair.is_some(),
            search.residuals[0]
                .as_ref()
                .map_or(f64::NAN, |residual| residual
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max)),
            repair.map_or(0, |record| record.model_evaluations)
        );
    }
    say!(
        out,
        "Step 1: qualified the seeds of {products} products in {:.1} s.",
        seeds.elapsed_seconds
    );

    // Step 2: a box space and a component space around each seed, one product stream each.
    // With --threads N, the products run on N threads and each product prints its lines when it ends.
    let spaces = solution_spaces(
        &problem,
        catalogues,
        seeds.seeds.view(),
        options,
        arguments.report_every,
        &mut progress,
    )?;
    let boxes = spaces.boxes();
    let regions = spaces.regions();

    // Step 3: assignments inside the box spaces and inside the component spaces.
    let timer = Instant::now();
    let box_families = box_family_design(&problem, catalogues, &boxes, options, &mut rng)?;
    let component_families = component_family_design(
        &problem,
        catalogues,
        &regions,
        &QuadrotorComponent::all(),
        options,
        &mut rng,
    )?;
    say!(
        out,
        "Step 3: searched the box and component families in {:.1} s.",
        timer.elapsed().as_secs_f64()
    );
    for ((component, box_family), search) in QuadrotorComponent::all()
        .iter()
        .zip(&box_families)
        .zip(&component_families)
    {
        print_family(&out, *component, box_family, search);
    }
    let box_results: Vec<&FamilyOptimizationResult> = box_families.iter().collect();
    let component_results: Vec<&FamilyOptimizationResult> = component_families
        .iter()
        .map(|search| &search.family)
        .collect();
    let exhaustive_costs = component_minima(&component_results);

    // Step 4 (optional): solution-compensation spaces.
    let compensation = if options.use_compensation {
        let study = compensation_study(
            &problem,
            catalogues,
            seeds.seeds.view(),
            options,
            &mut rng,
            arguments.report_every,
            &mut progress,
        )?;
        say!(
            out,
            "Step 4: developed the solution-compensation spaces in {:.1} s.",
            study.elapsed_seconds
        );
        for (variant, name) in problem.variant_names.iter().enumerate() {
            say!(
                out,
                "  {name}: A-space search {:?}; B-space model rows {}; propeller start from {}; propeller search {:?}",
                study.shared_spaces[variant].termination_reason,
                study.b_space_rows[variant].last().copied().unwrap_or(0),
                if study.recoveries[variant].is_some() {
                    "a recovery"
                } else {
                    "the seed search"
                },
                study.propeller_spaces[variant].termination_reason
            );
        }
        for (component, result) in QuadrotorComponent::all().iter().zip(study.families()) {
            let best = cheapest_assignment(result, false);
            say!(
                out,
                "  {component:?}: compensation family cheapest {} cost {}",
                best.as_ref()
                    .map_or("none".to_string(), |(assignment, _, _)| assignment_text(
                        assignment
                    )),
                cost_text(best.map(|(_, _, cost)| cost))
            );
        }
        Some(study)
    } else {
        None
    };

    // Step 5: largest commonality by the clique heuristic.
    if options.run_commonality_heuristic {
        let timer = Instant::now();
        let heuristic = commonality_heuristic(&problem, catalogues, &regions, options, &mut rng)?;
        say!(
            out,
            "Step 5: estimated the largest commonality in {:.1} s.",
            timer.elapsed().as_secs_f64()
        );
        for ((component, grouping), search) in QuadrotorComponent::all()
            .iter()
            .zip(&heuristic)
            .zip(&component_families)
        {
            let fewest = search
                .assignments
                .iter()
                .map(AssignmentScheme::number_of_groups)
                .min();
            say!(
                out,
                "  {component:?}: heuristic {} ({} designs; unresolved products {:?}); exhaustive fewest designs {}",
                assignment_text(&grouping.assignment),
                grouping.assignment.number_of_groups(),
                grouping.unresolved_variants,
                fewest.map_or("unavailable".to_string(), |count| count.to_string())
            );
        }
    }

    // Step 6: repeated GA family searches.
    let metaheuristic = if options.run_metaheuristic {
        let timer = Instant::now();
        let study = metaheuristic_study(
            &problem,
            catalogues,
            &regions,
            &exhaustive_costs,
            options,
            &mut progress,
        )?;
        say!(
            out,
            "Step 6: ran the metaheuristic study in {:.1} s.",
            timer.elapsed().as_secs_f64()
        );
        if options.share_metaheuristic_assignments {
            say!(
                out,
                "  The GA runs of each component shared solved assignments, so later runs are faster than independent runs."
            );
        }
        for ((component, record), exhaustive) in QuadrotorComponent::all()
            .iter()
            .zip(&study)
            .zip(&exhaustive_costs)
        {
            print_metaheuristic(&out, *component, record, *exhaustive);
        }
        Some(study)
    } else {
        None
    };

    // Step 7: independent designs from the seed, the stored start, and the family member designs.
    let mut starts = vec![
        (
            "seed".to_string(),
            seeds
                .seeds
                .rows()
                .into_iter()
                .map(|row| Some(row.to_owned()))
                .collect::<Vec<_>>(),
        ),
        (
            "stored".to_string(),
            problem
                .initial_designs
                .rows()
                .into_iter()
                .map(|row| Some(row.to_owned()))
                .collect(),
        ),
        (
            "box".to_string(),
            member_designs(&box_results, false, products),
        ),
        (
            "box-unshared".to_string(),
            member_designs(&box_results, true, products),
        ),
        (
            "component".to_string(),
            member_designs(&component_results, false, products),
        ),
        (
            "component-unshared".to_string(),
            member_designs(&component_results, true, products),
        ),
    ];
    if let Some(study) = &metaheuristic {
        let choices: Vec<_> = study
            .iter()
            .map(|record| {
                let best = &record.runs[record.best_run];
                best.assignment.clone().zip(best.design.clone())
            })
            .collect();
        let designs = family_member_designs(&choices, products).map_or_else(
            || vec![None; products],
            |rows| rows.into_iter().map(Some).collect(),
        );
        starts.push(("metaheuristic".to_string(), designs));
    }
    if let Some(study) = &compensation {
        let families = study.families();
        starts.push((
            "compensation".to_string(),
            member_designs(&families, false, products),
        ));
        starts.push((
            "compensation-unshared".to_string(),
            member_designs(&families, true, products),
        ));
    }
    let independent = independent_designs(&problem, catalogues, &starts, options, &mut progress)?;
    say!(
        out,
        "Step 7: optimized the independent designs in {:.1} s.",
        independent.elapsed_seconds
    );

    // Cost summary: the cheapest family of each search against the independent designs.
    let mut searches = vec![
        ("box".to_string(), component_minima(&box_results)),
        ("component".to_string(), exhaustive_costs.clone()),
    ];
    if let Some(study) = &compensation {
        searches.push((
            "compensation".to_string(),
            component_minima(&study.families()),
        ));
    }
    if let Some(study) = &metaheuristic {
        searches.push((
            "metaheuristic".to_string(),
            study
                .iter()
                .map(|record| record.statistics.best_cost)
                .collect(),
        ));
    }
    let summary = cost_summary(&independent.component_total_cost, &searches);
    say!(
        out,
        "Independent designs: total cost {}",
        cost_text(summary.individual_total)
    );
    for search in &summary.searches {
        match search.relative_difference_percent {
            Some(difference) => say!(
                out,
                "Relative cost difference ({} family vs independent): {difference:.4} % (family cost {})",
                search.name,
                cost_text(search.total)
            ),
            None => say!(
                out,
                "Relative cost difference ({} family vs independent): unavailable (components without a finite cost: {:?})",
                search.name,
                search
                    .component_minimum
                    .iter()
                    .enumerate()
                    .filter(|(_, cost)| cost.is_none())
                    .map(|(index, _)| QuadrotorComponent::all()[index])
                    .collect::<Vec<_>>()
            ),
        }
    }
    if out.folder().is_some() {
        write_figures(
            &out,
            &boxes,
            &regions,
            &box_families,
            &component_families,
            metaheuristic.as_deref(),
        )?;
    }
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    out.finish()?;
    Ok(())
}
