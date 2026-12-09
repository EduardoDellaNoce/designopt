//! Compare labels and box searches under the four requirement-space rules.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_08_requirement_spaces`.
//! A plain run saves its console lines, `requirement_space_boxes.svg`, the convergence views of each search in
//! `metrics/<rule>/`, and `Results.json` in a new run folder below `RESULTS`, then opens the figure index.
//! Add `--no-show` to keep the viewer closed, or `--no-save` to write no file. Add `--fast-first-run` for 100
//! samples and 5 iterations per phase instead of 300 and 20. `--help` lists the options.
//!
//! Part 1 labels the rows good/feasible, good/infeasible, bad/feasible, and bad/infeasible under Omega0 to Omega3.
//! Acceptable rows count toward purity and survive acceptance trimming; useful rows support the retained geometry.
//! The rules return these labels, where `true` includes every row: Omega0 `(good, true)`; Omega1
//! `(good & feasible, true)`; Omega2 `(good, feasible)`; Omega3 `(good | !feasible, feasible)`. Omega3 accepts
//! physically infeasible rows, so their performance does not force trimming; they stay not useful. A rule changes
//! labels, not responses, and does not establish physical feasibility.
//!
//! Part 2: a design is good when its distance from `[-1, -1, -1]` is at most 2 and physically feasible when its
//! distance from `[1, 1, 1]` is at most 3; a valid design is both. The two requirement groups have separate measures
//! and limits, and the limits give a raw value its meaning (a Boolean channel uses the limits 1 and 1; a signed
//! constraint `g(x) <= 0` uses `-inf` and 0). Each rule searches a box from the valid design `[0, 0, 0]` in
//! `[-4, 4]^3` with 300 samples, 20 + 20 fixed iterations, and end-only leanness, which removes geometry without
//! useful sampled designs at the end of the search. Every search starts from the seed 6: the common random numbers
//! technique, so the differences between the boxes come from the rule, not from different draws.
//!
//! No closed-form box exists for this problem, so the checks are the sampled purity (the fraction of acceptable
//! validation designs) and the useful fraction (the fraction of useful validation designs) of 10000 new uniform
//! designs in each box, drawn from one separate generator (seed 912) in rule order. Both are Monte Carlo estimates;
//! a purity of one does not prove that every design of a box is acceptable. The table has no reference and no
//! ratio.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{
    DesignBox, DesignEvaluation, DesignOptError, Result, format_general, sample_box,
};
use designopt_examples::lesson_records::{
    ReferenceComparison, box_reason_text, box_search_record, comparison_record,
    reference_comparison, say_reference_comparisons,
};
use designopt_examples::sso_figures::box_run_history;
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::style::{GOOD_COLOR, NEUTRAL_COLOR, item_color};
use designopt_plotting::{
    AxesOptions, BoxSceneStyle, Camera3d, FieldLimits, FigureOptions, Point3d, PointRole, Scene3d,
    SceneLegendEntry, SceneMarker, SceneSymbol, SsoMetricOptions, SvgPlot, box_scene,
    ellipsoid_scene, scene3d_svg, sso_metric_views, svg_grid,
};
use designopt_sso::{
    BoxOptimizationResult, BoxSsoOptions, LeannessPolicy, RequirementSpace, label_evaluation,
    optimize_box_seeded,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Map, Value, json};

/// Seed of every box search.
const SEED: u64 = 6;
/// Seed of the independent validation generator.
const VALIDATION_SEED: u64 = 912;
/// Uniform validation designs of each box.
const VALIDATION_SAMPLES: usize = 10_000;
/// Center of the ball of good designs.
const PERFORMANCE_CENTER: [f64; 3] = [-1.0, -1.0, -1.0];
/// Radius of the ball of good designs.
const PERFORMANCE_RADIUS: f64 = 2.0;
/// Center of the ball of physically feasible designs.
const PHYSICAL_CENTER: [f64; 3] = [1.0, 1.0, 1.0];
/// Radius of the ball of physically feasible designs.
const PHYSICAL_RADIUS: f64 = 3.0;
/// The four rules, in the order of the searches.
const RULES: [RequirementSpace; 4] = [
    RequirementSpace::Omega0,
    RequirementSpace::Omega1,
    RequirementSpace::Omega2,
    RequirementSpace::Omega3,
];

/// Return the distance of a design row from a center.
fn distance(design: ArrayView1<'_, f64>, center: [f64; 3]) -> f64 {
    design
        .iter()
        .zip(center)
        .map(|(value, center)| (value - center).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// Return the performance and physical feasibility deficits of each finite three-column design row.
///
/// Performance: the distance from `[-1, -1, -1]` at most 2, deficit `(distance - 2) / 2`. Physical feasibility: the
/// distance from `[1, 1, 1]` at most 3, deficit `(distance - 3) / 3`. The division by the limit magnitude
/// normalizes the deficit. A deficit of at most zero meets its requirement.
fn two_spheres(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let performance = Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
        (distance(samples.row(row), PERFORMANCE_CENTER) - PERFORMANCE_RADIUS) / PERFORMANCE_RADIUS
    });
    let physical = Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
        (distance(samples.row(row), PHYSICAL_CENTER) - PHYSICAL_RADIUS) / PHYSICAL_RADIUS
    });
    DesignEvaluation::new(performance, physical)
}

/// Read the command words: `--fast-first-run`, `--help`, and the common options of [`RunOptions::accept`].
///
/// Output: the run options and the fast-first-run choice, or `None` after `--help`, which prints the options before
/// any run starts. Errors: an input error for an unknown word and the errors of `RunOptions::accept`.
fn arguments() -> Result<Option<(RunOptions, bool)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: true,
        },
    );
    let mut fast_first_run = false;
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let mut inputs = std::env::args_os().skip(1);
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = flag.to_string_lossy().into_owned();
        match flag.as_str() {
            "--fast-first-run" => fast_first_run = true,
            "--help" | "-h" => {
                println!(
                    "Tutorial 08: requirement spaces\n\n\
                     --fast-first-run   100 samples and 5 iterations per phase instead of 300 and 20\n\
                     --diagnostics      Print the iteration records of each search\n\
                     --no-show          Save the run folder, but do not open the figure index\n\
                     --no-save          Write no file\n\
                     --output DIRECTORY Create the run folder below DIRECTORY instead of RESULTS"
                );
                return Ok(None);
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown argument {flag:?}; this lesson accepts --fast-first-run, --help, {}",
                    run.accepted_options()
                )));
            }
        }
    }
    Ok(Some((run, fast_first_run)))
}

/// Label four controlled designs under every rule, then search a box under every rule in a two-sphere problem.
fn main() -> Result<()> {
    let started = Instant::now();
    let Some((mut run, fast_first_run)) = arguments()? else {
        return Ok(());
    };
    // Show INFO records, so the SSO iteration records appear live in the console.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;

    // Part 1: the four rules on four controlled designs.
    let evaluation = DesignEvaluation::new(
        array![[-1.0], [-1.0], [1.0], [1.0]],
        array![[-1.0], [1.0], [-1.0], [1.0]],
    )?;
    say!(
        out,
        "Rows: good/feasible, good/infeasible, bad/feasible, bad/infeasible"
    );
    let mut label_records = Map::new();
    for space in RULES {
        let labels = label_evaluation(&evaluation, space)?;
        say!(
            out,
            "{space:?}: acceptable {}; useful {}",
            labels.is_acceptable,
            labels.is_useful
        );
        label_records.insert(
            space.as_str().into(),
            json!({"acceptable": labels.is_acceptable.to_vec(), "useful": labels.is_useful.to_vec()}),
        );
    }
    say!(
        out,
        "Omega3 accepts physically infeasible rows so their performance does not force trimming."
    );
    say!(
        out,
        "Those rows remain not useful. The rule does not establish physical feasibility."
    );

    // Part 2: a box search under each rule.
    say!(out);
    say!(
        out,
        "Good: distance from [-1, -1, -1] at most 2. Physically feasible: distance from [1, 1, 1] at most 3."
    );
    say!(
        out,
        "Physical feasibility limits give the raw distance its meaning: here upper limit 3, no lower limit."
    );
    let (number_samples, iterations) = if fast_first_run { (100, 5) } else { (300, 20) };
    // The search records of `Results.json` and the convergence views need the history of every iteration, and the
    // `IntervalBounds` view needs the boxes before and after trimming. Retention never changes a search.
    let retain = out.diagnostics() || out.folder().is_some();
    let domain = DesignBox::new(Array1::from_elem(3, -4.0), Array1::from_elem(3, 4.0))?;
    let origin = DesignBox::new(Array1::zeros(3), Array1::zeros(3))?;
    let mut searches = Vec::new();
    for rule in RULES {
        let options = BoxSsoOptions {
            requirement_space: rule,
            apply_leanness: LeannessPolicy::EndOnly,
            number_samples,
            maximum_exploration_iterations: Some(iterations),
            maximum_consolidation_iterations: Some(iterations),
            fixed_exploration_iterations: true,
            fixed_consolidation_iterations: true,
            retain_history: retain,
            save_candidate_box_before_trim: retain,
            save_candidate_box_after_trim: retain,
            ..Default::default()
        };
        // Every rule starts from the same seed: common random numbers.
        let result = optimize_box_seeded(&mut two_spheres, &origin, &domain, &options, SEED)?;
        say!(
            out,
            "{} search: {}, {} iterations, {} evaluated designs, box volume {}",
            rule.as_str(),
            box_reason_text(result.termination_reason),
            result.n_iterations,
            result.evaluated_rows,
            format_general(result.candidate_box.volume(), 4)
        );
        if out.diagnostics() {
            for record in &result.iterations {
                say!(
                    out,
                    "  {} {}: purity {:.4}, measure {:.6}",
                    record.phase.as_str(),
                    record.iteration,
                    record.purity,
                    record.measure_after
                );
            }
        }
        searches.push((rule, result));
    }

    // Independent validation: new uniform designs in each box, from one generator in rule order.
    let mut validation = ChaCha8Rng::seed_from_u64(VALIDATION_SEED);
    let mut comparisons = Vec::new();
    for (rule, result) in &searches {
        let candidate = &result.candidate_box;
        let designs = sample_box(candidate, VALIDATION_SAMPLES, &mut validation)?;
        let labels = label_evaluation(&two_spheres(designs.view())?, *rule)?;
        comparisons.push(reference_comparison(
            &format!("{} box", rule.as_str()),
            Some(candidate.volume()),
            None,
            &labels.is_acceptable.to_vec(),
            VALIDATION_SAMPLES,
            Some(&labels.is_useful.to_vec()),
        )?);
    }
    say_reference_comparisons(&out, &comparisons)?;
    for ((rule, _), row) in searches.iter().zip(&comparisons) {
        let fraction = row
            .useful_fraction
            .map_or_else(|| "-".to_owned(), |value| format!("{value:.4}"));
        say!(
            out,
            "  Useful fraction of the {} box: {fraction}",
            rule.as_str()
        );
    }
    say!(
        out,
        "Omega0 ignores physical feasibility; Omega1 accepts only valid designs; Omega2 and Omega3 keep the performance search and use physical feasibility for usefulness and end-only leanness."
    );

    if out.folder().is_some() {
        // The convergence views of four searches are many diagnostic figures; the figure index lists them.
        for (rule, result) in &searches {
            let views = sso_metric_views(&box_run_history(result)?, &SsoMetricOptions::default())?;
            for view in &views {
                out.write_svg(
                    &format!("metrics/{}/{}.svg", rule.as_str(), view.name),
                    &view.plot,
                )?;
            }
        }
        out.write_svg(
            "requirement_space_boxes.svg",
            &requirement_space_boxes(&searches, &comparisons)?,
        )?;
    }
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    if out.folder().is_some() {
        let mut search_records = Map::new();
        for ((rule, result), row) in searches.iter().zip(&comparisons) {
            search_records.insert(
                rule.as_str().into(),
                json!({"search": box_search_record(result)?, "comparison": comparison_record(row)}),
            );
        }
        out.write_results(
            json!({
                "seed": SEED,
                "requirement_spaces": RULES.map(RequirementSpace::as_str),
                "validation_samples": VALIDATION_SAMPLES,
            }),
            json!({
                "labels": Value::Object(label_records),
                "searches": Value::Object(search_records),
            }),
        )?;
    }
    out.finish()
}

/// Draw one 3-D panel per rule: the ball of good designs, the ball of physically feasible designs, the returned box,
/// and the initial design.
///
/// Inputs: the searches and their comparison rows, in rule order. Output: the panels in a grid of two columns. Each
/// panel is titled `RULE: purity P, useful U` (two decimals, `-` when unavailable) and uses one scale on the three
/// axes with the limits `[-4, 4]`. The first panel carries the legend. Green is the limit of good designs, purple
/// the limit of physically feasible designs, blue the returned box, and the neutral dot the initial design (the
/// scene draws crosses only for bad designs). Errors: the input errors of the scene builders and of `svg_grid`.
fn requirement_space_boxes(
    searches: &[(RequirementSpace, BoxOptimizationResult)],
    comparisons: &[ReferenceComparison],
) -> Result<SvgPlot> {
    let sphere = |center: [f64; 3], radius: f64, color: [u8; 3]| -> Result<Scene3d> {
        let axes = [[radius, 0.0, 0.0], [0.0, radius, 0.0], [0.0, 0.0, radius]];
        let mut scene = ellipsoid_scene(center, axes, 12, 24, &FieldLimits::default())?;
        for triangle in &mut scene.triangles {
            triangle.color = color;
            triangle.opacity = 0.1;
        }
        Ok(scene)
    };
    let text = |value: Option<f64>| value.map_or_else(|| "-".to_owned(), |v| format!("{v:.2}"));
    let mut plots = Vec::new();
    for (index, ((rule, result), row)) in searches.iter().zip(comparisons).enumerate() {
        let mut scene = sphere(PERFORMANCE_CENTER, PERFORMANCE_RADIUS, GOOD_COLOR)?;
        scene
            .triangles
            .extend(sphere(PHYSICAL_CENTER, PHYSICAL_RADIUS, item_color(3))?.triangles);
        let candidate = &result.candidate_box;
        let returned = box_scene(
            &candidate.lower().to_vec(),
            &candidate.upper().to_vec(),
            None,
            &BoxSceneStyle {
                color: item_color(0),
                alpha: 0.3,
                line_width: 2.0,
            },
        )?;
        scene.lines.extend(returned.lines);
        scene.triangles.extend(returned.triangles);
        scene.points.push(Point3d {
            position: [0.0; 3],
            color: NEUTRAL_COLOR,
            radius: 4.0,
            opacity: 1.0,
            marker: SceneMarker::Disc,
            role: PointRole::Design,
        });
        scene.axis_limits = Some([[-4.0, 4.0]; 3]);
        scene.title = format!(
            "{}: purity {}, useful {}",
            rule.as_str(),
            text(row.purity),
            text(row.useful_fraction)
        );
        if index == 0 {
            scene.legend = vec![
                SceneLegendEntry {
                    label: "limit of good designs".into(),
                    color: GOOD_COLOR,
                    symbol: SceneSymbol::Surface,
                    count: false,
                },
                SceneLegendEntry {
                    label: "limit of physically feasible designs".into(),
                    color: item_color(3),
                    symbol: SceneSymbol::Surface,
                    count: false,
                },
                SceneLegendEntry {
                    label: "returned box".into(),
                    color: item_color(0),
                    symbol: SceneSymbol::Surface,
                    count: false,
                },
                SceneLegendEntry {
                    label: "initial design".into(),
                    color: NEUTRAL_COLOR,
                    symbol: SceneSymbol::Point,
                    count: false,
                },
            ];
        }
        plots.push(scene3d_svg(
            &scene,
            &Camera3d {
                axis_labels: ["x1".into(), "x2".into(), "x3".into()],
                ..Default::default()
            },
            // Square 3-D panels: the 2 x 2 grid of the four requirement spaces is a square figure.
            &FigureOptions {
                width: 560,
                height: 560,
                ..FigureOptions::default()
            },
            &AxesOptions::default(),
        )?);
    }
    svg_grid(&plots, 2)
}
