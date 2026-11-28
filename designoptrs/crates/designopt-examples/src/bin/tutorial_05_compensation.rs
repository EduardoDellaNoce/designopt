//! Compare a compensation box in the A-space with a full-design box inside a sphere of good designs.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_05_compensation`.
//! A plain run saves its console lines, `a_space_boxes.svg`, and `Results.json` in a new run folder below `RESULTS`,
//! then opens the figure index. Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//! Add `--fast-first-run` for 5 instead of 20 iterations per phase; most of the run goes to the witness searches.
//! `--help` lists the options.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{
    DesignBox, DesignEvaluation, DesignEvaluator, DesignOptError, Result, format_general,
};
use designopt_examples::lesson_records::{
    bounds_record, box_reason_text, box_search_record, comparison_record, reference_comparison,
    say_reference_comparisons,
};
use designopt_examples::run_results::{matrix, numbers, optional_count, optional_number};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_plotting::style::{
    FigureColumn, FigureShape, MarkerShape, NEUTRAL_COLOR, item_color,
};
use designopt_plotting::{
    LinePattern, OverlayGeometry, OverlayLayer, OverlayOptions, PlotOptions, overlay_svg,
};
use designopt_point::constrained::{ConstrainedOptions, SequentialOptions};
use designopt_sso::evaluation::{
    CompensationEvaluator, CompensationOptions, CompensationRetention, CompensationSpace,
    SequentialCompensationOptimizer,
};
use designopt_sso::{
    BoxOptimizationResult, BoxSsoOptions, PurityRegion, estimate_solution_space_purity,
    optimize_box_seeded,
};
use ndarray::{Array1, Array2, ArrayView2, Axis, array, concatenate};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::json;

/// Seed of both box searches. Native seeds do not reproduce NumPy samples.
const SEED: u64 = 7;
/// Seed of the independent validation generator.
const VALIDATION_SEED: u64 = 912;
/// Uniform validation designs of each box.
const VALIDATION_SAMPLES: usize = 10_000;
/// Designs per iteration of both searches.
const NUMBER_SAMPLES: usize = 100;
/// Iterations of each phase, exploration and consolidation.
const MAXIMUM_ITERATIONS: usize = 20;
/// Iterations of each phase of `--fast-first-run`. Less search work can give smaller or less pure boxes.
const FAST_FIRST_RUN_ITERATIONS: usize = 5;
/// Radius of the ball of good designs.
const SPHERE_RADIUS: f64 = 5.0;
/// Cap on the witness solver starts of each A-space design. `None` allows every start; zero evaluates the starts
/// without solving. Change it to see its effect; for this sphere every witness has `x3 = 0`.
const MAXIMUM_OPTIMIZATIONS: Option<usize> = None;
/// Number of nearby earlier witnesses of the same evaluation call that serve as starts. `None` uses all of them.
/// DesignOptPy calls it `maximum_closest_evaluated`.
const MAXIMUM_CLOSEST: Option<usize> = None;
/// Iteration limit of each witness search (`ConstrainedOptions::max_iterations` of the native SQP). `None` keeps
/// the solver default. Smaller limits reduce work and can miss witnesses, which can shrink the compensation box.
const WITNESS_MAXIMUM_ITERATIONS: Option<usize> = None;

/// Return the deficit `(distance - 5) / 5` of each finite three-column design row.
///
/// The distance is the Euclidean distance from the origin. A design is good when its deficit is at most zero. The
/// division by the limit magnitude 5 is the normalization of the DesignOptPy `MappingEvaluator`. There is no
/// physical feasibility requirement.
fn sphere_distance(samples: ArrayView2<'_, f64>) -> Result<DesignEvaluation> {
    let deficits = Array2::from_shape_fn((samples.nrows(), 1), |(row, _)| {
        (samples.row(row).dot(&samples.row(row)).sqrt() - SPHERE_RADIUS) / SPHERE_RADIUS
    });
    DesignEvaluation::new(deficits, Array2::zeros((samples.nrows(), 0)))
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
                    "Tutorial 05: compensation box versus full-design box\n\n\
                     --fast-first-run   {FAST_FIRST_RUN_ITERATIONS} instead of {MAXIMUM_ITERATIONS} iterations per phase\n\
                     --diagnostics      Print the witness-search work of the demonstration rows\n\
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

/// Compare a compensation box in the A-space `[x1, x2]` with a full-design box in the radius-5 sphere.
///
/// A design `[x1, x2, x3]` is good when its distance from the origin is at most 5. A full-design box treats every
/// variable as an early decision: each `x3` of the box must work with each `[x1, x2]`. Compensation splits the
/// variables. The A-space holds the early decisions `[x1, x2]`; the B-space holds the late decision `x3`, which is
/// chosen again for each A-space design. For each A-space design, a witness search (a bounded point optimization in
/// the B-space) looks for an `x3` in `[-6, 6]` that makes the full design good; such an `x3` is a witness. The
/// A-space design is good when a witness is found. A failed finite search is inconclusive: it does not prove that no
/// witness exists. Most of the run goes to the witness searches.
///
/// Steps: (1) the compensation evaluator evaluates `[0, 0]`, `[3, 3]`, and `[4.5, 4.5]` and prints the selected
/// `x3`, the deficit, and whether a witness was found; the row `[0, 0]` must have the witness `x3 = 0` and the
/// deficit -1 within 1e-12, or the binary returns an error. (2) A full-design box search from `[3, 0, 0]` in
/// `[-6, 6]^3`. (3) A compensation box search from `[3, 0]` in `[-6, 6]^2`. Both searches use 100 samples and 20 + 20
/// fixed iterations and start from the seed 7. (4) The comparison table. (5) A saved run draws `a_space_boxes.svg`
/// and writes `Results.json`.
///
/// Theory: `x3 = 0` minimizes the distance for every fixed `[x1, x2]`, so the A-space designs with a witness fill
/// the disk `x1^2 + x2^2 <= 25`. The largest centered square in that disk has `2 * h^2 = 25`, so `h = 5/sqrt(2)`
/// and the area is 50. The full-design reference is the largest cube in the ball, with the half-width `5/sqrt(3)`;
/// its projection onto `(x1, x2)` is narrower (2.8868 against 3.5355). Adaptive `x3` choices therefore permit a
/// wider A-space box.
///
/// Witness starts come from the closest earlier witnesses of the same evaluation call, then the B-space part of the
/// initial design (`x3 = 0`), then the B-space center (`x3 = 0`); identical starts are removed. Every witness of this
/// sphere has `x3 = 0`, so each search has one start, and [`MAXIMUM_OPTIMIZATIONS`], [`MAXIMUM_CLOSEST`], and
/// [`WITNESS_MAXIMUM_ITERATIONS`] do not change the boxes here. On other problems, smaller witness limits reduce work
/// and can miss witnesses, which can shrink the compensation box. The native witness solver is sequential quadratic
/// programming (SQP); DesignOptPy uses SciPy SLSQP, so their trajectories differ, but not the witnesses of this sphere.
///
/// Validation: 10000 new uniform designs in each box from one separate generator (seed 912), first the full-design
/// box, then the A-space box. The A-space box is checked with the exact witness: `[x1, x2]` has a witness exactly
/// when `[x1, x2, 0]` is good, so the check needs no witness search. Without physical feasibility requirements the
/// acceptable designs are the good designs, and box volumes are exact, so a ratio above one proves that a box holds
/// bad designs. Native seeds do not reproduce the NumPy samples of the DesignOptPy lesson, so the boxes differ.
fn main() -> Result<()> {
    let started = Instant::now();
    let Some((mut run, fast_first_run)) = arguments()? else {
        return Ok(());
    };
    // The DesignOptPy counterpart displays INFO records, so the SSO iteration records appear live here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let iterations = if fast_first_run {
        FAST_FIRST_RUN_ITERATIONS
    } else {
        MAXIMUM_ITERATIONS
    };
    // The search records of `Results.json` need the history of every iteration; retention never changes a search.
    let retain = out.diagnostics() || out.folder().is_some();
    let options = BoxSsoOptions {
        number_samples: NUMBER_SAMPLES,
        maximum_exploration_iterations: Some(iterations),
        maximum_consolidation_iterations: Some(iterations),
        fixed_exploration_iterations: true,
        fixed_consolidation_iterations: true,
        retain_history: retain,
        ..Default::default()
    };
    let domain = DesignBox::new(Array1::from_elem(3, -6.0), Array1::from_elem(3, 6.0))?;
    let initial_design = array![3.0, 0.0, 0.0];
    // Full-design bounds and a full-design initial design give the evaluator the A-space bounds and the A-space
    // part `[3, 0]` of the initial design.
    let space = CompensationSpace::new(
        vec![true, true, false],
        domain.lower().clone(),
        domain.upper().clone(),
    )?;
    let compensation_options = CompensationOptions {
        initial_design: Some(initial_design.clone()),
        maximum_optimizations: MAXIMUM_OPTIMIZATIONS,
        maximum_closest: MAXIMUM_CLOSEST,
        // The selected B-space values of the demonstration need the retained designs.
        retention: CompensationRetention {
            designs: true,
            ..Default::default()
        },
        ..Default::default()
    };
    let optimizer = match WITNESS_MAXIMUM_ITERATIONS {
        Some(max_iterations) => SequentialCompensationOptimizer::new(SequentialOptions {
            common: ConstrainedOptions {
                max_iterations,
                ..Default::default()
            },
            ..Default::default()
        })?,
        None => SequentialCompensationOptimizer::default(),
    };
    let mut evaluator = CompensationEvaluator::with_optimizer(
        sphere_distance,
        space,
        compensation_options,
        optimizer,
    )?;

    // Step 1: evaluate three A-space designs; the evaluator searches x3 for each.
    say!(
        out,
        "Step 1: compensation evaluator, A-space [x1, x2], B-space x3"
    );
    let designs = array![[0.0, 0.0], [3.0, 3.0], [4.5, 4.5]];
    let demonstration = evaluator.evaluate(designs.view())?;
    let deficits = demonstration.performance_deficit().column(0).to_vec();
    // A row has a witness exactly when its returned full design is good.
    let witness_found: Vec<bool> = deficits.iter().map(|deficit| *deficit <= 0.0).collect();
    // The diagnostics hold the latest evaluation call only, so they are read right after it.
    let selected_x3: Vec<Option<f64>> = (0..designs.nrows())
        .map(|row| {
            evaluator
                .diagnostics()
                .and_then(|diagnostics| diagnostics.samples.get(row))
                .and_then(|sample| sample.b_space_selected.as_ref())
                .and_then(|selected| selected.first().copied())
        })
        .collect();
    for (row, design) in designs.rows().into_iter().enumerate() {
        let x3 = selected_x3[row].map_or_else(|| "unavailable".to_owned(), |x3| format!("{x3:.4}"));
        let finding = if witness_found[row] {
            "witness found"
        } else {
            "no witness found (inconclusive search)"
        };
        say!(
            out,
            "  A-space design [{}, {}]: selected x3 {x3}, deficit {:+.4}, {finding}",
            format_general(design[0], 6),
            format_general(design[1], 6),
            deficits[row]
        );
    }
    let squared: Vec<String> = designs
        .rows()
        .into_iter()
        .map(|design| format_general(design.dot(&design), 6))
        .collect();
    say!(
        out,
        "Analytic check: x1^2 + x2^2 = {}; a witness exists exactly when this is at most 25.",
        squared.join(", ")
    );
    if out.diagnostics()
        && let Some(diagnostics) = evaluator.diagnostics()
    {
        for (row, sample) in diagnostics.samples.iter().enumerate() {
            say!(
                out,
                "  Row {row}: {:?}; {} starts, {} solver refinements, {} model rows",
                sample.status,
                sample.attempted_starts,
                sample.attempted_refinements,
                sample.number_of_evaluations
            );
        }
    }
    // The origin has the exact witness x3 = 0 with the distance 0, so its deficit is exactly -1.
    if !witness_found[0] || (deficits[0] + 1.0).abs() > 1e-12 {
        return Err(DesignOptError::Numerical(format!(
            "the A-space design [0, 0] must have a witness with the deficit -1; received {}",
            deficits[0]
        )));
    }

    // Steps 2 and 3: both searches start from the same seed.
    say!(out);
    say!(out, "Step 2: full-design box search over [x1, x2, x3]");
    let initial_box = DesignBox::new(initial_design.clone(), initial_design)?;
    let full_design =
        optimize_box_seeded(&mut sphere_distance, &initial_box, &domain, &options, SEED)?;
    say_search(&out, "Full-design search", &full_design);
    say!(
        out,
        "Step 3: compensation box search over the A-space [x1, x2]"
    );
    let unavailable_a_space = || {
        DesignOptError::Numerical(
            "the compensation evaluator must expose its A-space bounds".into(),
        )
    };
    let a_space = DesignBox::new(
        evaluator
            .space()
            .a_lower()
            .ok_or_else(unavailable_a_space)?,
        evaluator
            .space()
            .a_upper()
            .ok_or_else(unavailable_a_space)?,
    )?;
    let a_initial = evaluator
        .a_space_initial_design()
        .cloned()
        .ok_or_else(unavailable_a_space)?;
    let compensation = optimize_box_seeded(
        &mut evaluator,
        &DesignBox::new(a_initial.clone(), a_initial.clone())?,
        &a_space,
        &options,
        SEED,
    )?;
    say_search(&out, "Compensation search", &compensation);
    say!(out, "Adaptive x3 choices permit a wider A-space box.");

    // Step 4: analytic references and independent validation.
    let cube_half_width = SPHERE_RADIUS / 3.0_f64.sqrt();
    let square_half_width = SPHERE_RADIUS / 2.0_f64.sqrt();
    let cube = DesignBox::new(
        Array1::from_elem(3, -cube_half_width),
        Array1::from_elem(3, cube_half_width),
    )?;
    let square = DesignBox::new(
        Array1::from_elem(2, -square_half_width),
        Array1::from_elem(2, square_half_width),
    )?;
    let mut validation = ChaCha8Rng::seed_from_u64(VALIDATION_SEED);
    let no_estimate = || DesignOptError::Numerical("the validation drew no design".into());
    let full_box = &full_design.candidate_box;
    let full_estimate = estimate_solution_space_purity(
        &mut sphere_distance,
        PurityRegion::Box(full_box),
        VALIDATION_SAMPLES,
        &mut validation,
    )?
    .ok_or_else(no_estimate)?;
    // `x3 = 0` minimizes the distance, so `[x1, x2, 0]` is good exactly when `[x1, x2]` has a witness.
    let mut exact_witness = |a_space_designs: ArrayView2<'_, f64>| {
        let zeros = Array2::zeros((a_space_designs.nrows(), 1));
        sphere_distance(concatenate![Axis(1), a_space_designs, zeros].view())
    };
    let a_box = &compensation.candidate_box;
    let a_estimate = estimate_solution_space_purity(
        &mut exact_witness,
        PurityRegion::Box(a_box),
        VALIDATION_SAMPLES,
        &mut validation,
    )?
    .ok_or_else(no_estimate)?;
    let comparisons = [
        reference_comparison(
            "Full-design box",
            Some(full_box.volume()),
            Some((2.0 * cube_half_width).powi(3)),
            &full_estimate.labels.to_vec(),
            VALIDATION_SAMPLES,
            None,
        )?,
        // The exact area 2 * 5^2; the product of the widths of the constructed square can round below 50.
        reference_comparison(
            "Compensation box (A-space)",
            Some(a_box.volume()),
            Some(2.0 * SPHERE_RADIUS * SPHERE_RADIUS),
            &a_estimate.labels.to_vec(),
            VALIDATION_SAMPLES,
            None,
        )?,
    ];
    say_reference_comparisons(&out, &comparisons)?;

    // Step 5: the figure of a saved run.
    if out.folder().is_some() {
        out.write_svg(
            "a_space_boxes.svg",
            &a_space_figure(a_box, &square, full_box, &cube, &a_initial)?,
        )?;
    }
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    if out.folder().is_some() {
        out.write_results(
            json!({
                "seed": SEED,
                "maximum_optimizations": optional_count(MAXIMUM_OPTIMIZATIONS),
                "maximum_closest_evaluated": optional_count(MAXIMUM_CLOSEST),
                "witness_maximum_iterations": optional_count(WITNESS_MAXIMUM_ITERATIONS),
                "validation_samples": VALIDATION_SAMPLES,
            }),
            json!({
                "evaluator_demonstration": {
                    "a_space_designs": matrix(designs.view()),
                    "selected_b_space": selected_x3
                        .iter()
                        .map(|x3| json!([optional_number(*x3)]))
                        .collect::<Vec<_>>(),
                    "performance_deficit": numbers(deficits.iter().copied()),
                    "witness_found": witness_found,
                },
                "full_design": {
                    "search": box_search_record(&full_design)?,
                    "reference_box": bounds_record(&cube),
                    "comparison": comparison_record(&comparisons[0]),
                },
                "compensation": {
                    "search": box_search_record(&compensation)?,
                    "reference_box": bounds_record(&square),
                    "comparison": comparison_record(&comparisons[1]),
                },
            }),
        )?;
    }
    out.finish()
}

/// Print one summary line of a box search: the stopping reason, the iterations, the evaluated designs, and the box
/// bounds with three decimals, as `NAME: REASON, N iterations, M evaluated designs, box [l, u], [l, u]`.
fn say_search(out: &RunOutput, name: &str, result: &BoxOptimizationResult) {
    let bounds: Vec<String> = result
        .candidate_box
        .lower()
        .iter()
        .zip(result.candidate_box.upper())
        .map(|(lower, upper)| format!("[{lower:.3}, {upper:.3}]"))
        .collect();
    say!(
        out,
        "{name}: {}, {} iterations, {} evaluated designs, box {}",
        box_reason_text(result.termination_reason),
        result.n_iterations,
        result.evaluated_rows,
        bounds.join(", ")
    );
}

/// Return the four corners of the `(x1, x2)` projection of a box, in boundary order.
fn rectangle(design_box: &DesignBox) -> Vec<[f64; 2]> {
    let (lower, upper) = (design_box.lower(), design_box.upper());
    vec![
        [lower[0], lower[1]],
        [upper[0], lower[1]],
        [upper[0], upper[1]],
        [lower[0], upper[1]],
    ]
}

/// Draw the A-space figure: both boxes and both analytic references in the `(x1, x2)` plane, the disk of A-space
/// designs with a witness, and the initial design.
///
/// Inputs: the compensation box and the analytic square (A-space), the full-design box and the analytic cube (both
/// projected onto `(x1, x2)`), and the initial A-space design. Output: one overlay at one scale on both axes with
/// the limits `[-6, 6]`, 720 x 700 pixels, so the two-column legend fits. Blue marks the compensation box and its
/// reference, purple the full-design box and its reference; dashed outlines are analytic references, and the
/// dotted neutral circle of radius 5 shows where the analytic square comes from. The plot title is one line, so the
/// legend labels name the references. Errors: the input errors of `overlay_svg`.
fn a_space_figure(
    a_box: &DesignBox,
    square: &DesignBox,
    full_box: &DesignBox,
    cube: &DesignBox,
    a_initial: &Array1<f64>,
) -> Result<designopt_plotting::SvgPlot> {
    let outline = |label: &str, color, design_box: &DesignBox, pattern| OverlayLayer {
        label: label.into(),
        color,
        geometry: OverlayGeometry::Polygon {
            vertices: rectangle(design_box),
            fill_opacity: 0.0,
            outline: Some(pattern),
            line_width: 2.0,
        },
    };
    let disk: Vec<[f64; 2]> = (0..=360)
        .map(|degree| {
            let angle = f64::from(degree).to_radians();
            [SPHERE_RADIUS * angle.cos(), SPHERE_RADIUS * angle.sin()]
        })
        .collect();
    let layers = [
        outline(
            "computed compensation box",
            item_color(0),
            a_box,
            LinePattern::Solid,
        ),
        outline(
            "largest square in the A-space disk",
            item_color(0),
            square,
            LinePattern::Dashed,
        ),
        outline(
            "computed full-design box, projected",
            item_color(3),
            full_box,
            LinePattern::Solid,
        ),
        outline(
            "largest cube in the sphere, projected",
            item_color(3),
            cube,
            LinePattern::Dashed,
        ),
        OverlayLayer {
            label: "A-space designs with a witness (radius 5)".into(),
            color: NEUTRAL_COLOR,
            geometry: OverlayGeometry::Polyline {
                points: disk,
                pattern: LinePattern::Dotted,
                line_width: 1.5,
            },
        },
        OverlayLayer {
            label: "initial design".into(),
            color: NEUTRAL_COLOR,
            geometry: OverlayGeometry::Markers {
                points: vec![[a_initial[0], a_initial[1]]],
                shape: MarkerShape::Cross,
                size: 9.0,
            },
        },
    ];
    overlay_svg(
        &layers,
        &OverlayOptions::default(),
        &PlotOptions {
            title: "Radius-5 sphere: A-space boxes and projected full-design boxes".into(),
            x_label: "x1 (A-space)".into(),
            y_label: "x2 (A-space)".into(),
            equal_aspect: Some(true),
            x_limits: Some((-6.0, 6.0)),
            y_limits: Some((-6.0, 6.0)),
            ..PlotOptions::with_shape(FigureShape::Square, FigureColumn::Full)
        },
    )
}
