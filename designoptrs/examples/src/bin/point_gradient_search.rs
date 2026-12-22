//! Compare four gradient searches in the curved Rosenbrock valley from one bounded start.
//! From `designoptrs`: `cargo run -p designopt-examples --bin point_gradient_search`.
//! A plain run saves its console lines, `search_paths.svg` (every path on the objective contours),
//! `objective_error.svg` (`|f - f*|` of the best design over the iterations), and `Results.json` (the
//! settings and one checked-run record per method) in a new run folder below `RESULTS`, then opens the
//! figure index. Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//!
//! Problem: minimize the Rosenbrock function `f(x) = (1 - x1)^2 + 100 (x2 - x1^2)^2` on the box
//! `[0, 1.5]^2` from `[0.1, 0.5]`. The analytical minimum is `[1, 1]` with `f = 0`.
//!
//! Methods, in the order of the run:
//!
//! - Steepest descent moves along the negative gradient, the direction of the fastest local decrease,
//!   and selects the step length with a line search.
//! - The conjugate gradient method adds a multiple of the previous direction to the negative gradient.
//!   The conjugacy coefficient sets the multiple; the Fletcher-Reeves coefficient
//!   (`fletcher_reeves_coefficient`) is `|g_k|^2 / |g_(k-1)|^2`.
//! - The quasi-Newton method scales the gradient with an inverse-Hessian estimate that the
//!   Broyden-Fletcher-Goldfarb-Shanno (BFGS) update builds from gradient changes.
//! - The modified Newton method uses the finite-difference gradient and Hessian. Where the Hessian is
//!   not positive definite, it adds the smallest tried multiple of the identity matrix that makes it so
//!   (Nocedal and Wright, Algorithm 3.3).
//!
//! Theory:
//!
//! 1. The minimum lies at the end of a narrow curved valley along `x2 = x1^2`.
//! 2. At `[1, 1]` the Hessian has the eigenvalues about 0.3994 and 1001.6, so its condition number is
//!    about 2508: the valley is much narrower than it is long.
//! 3. Steepest descent zig-zags across the valley and stops at the iteration limit.
//! 4. Fletcher-Reeves directions are conjugate only on a quadratic with exact line searches. On this
//!    valley the search ends near `[1, 1]` with the status `stalled`: its objective change falls below
//!    the tolerance before the gradient test passes. A search reports `converged` only when its
//!    projected gradient is small, so a stalled design is not certified as a minimum.
//! 5. The curvature methods, quasi-Newton and modified Newton, converge near `[1, 1]` within the budget.
//!
//! Each run is checked with the shared lesson check of `designopt_examples::point_lessons`: the
//! original function is evaluated again at the returned design, and the design is compared with the
//! analytical minimum. The lesson prints the problem, one table row per method, the Hessian at the
//! minimum, a sentence on the conjugate-gradient status, and the elapsed time. It returns an error when
//! quasi-Newton or modified Newton does not converge within `1e-3` of `[1, 1]`, or when steepest
//! descent does not stop at its iteration limit, also with changed options.
//!
//! Options (each checked before the run folder opens): `--initial-design X1,X2` (two finite values
//! inside `[0, 1.5]^2`, default `0.1,0.5`) and `--max-iterations N` (a positive integer, default 30).
//! `--help` lists the options.
//! Experiment: `-- --initial-design 1.2,0.2 --max-iterations 60`; steepest descent then ends closer to
//! the minimum, and both curvature methods converge.
//!
//! Limits: a finite iteration limit can stop a search before the minimum. One start illustrates each
//! mechanism; it does not rank the methods in general. "Feasible" in this lesson refers to the bounds
//! of the optimization problem only. Read `tutorial_06_point_optimization` first; it runs one gradient
//! method on a bowl.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::time::Instant;

use designopt_core::{DesignOptError, Result, format_general};
use designopt_examples::point_lessons::{
    PointLesson, PointLessonResult, PointRun, lesson_figures, lesson_table_lines, point_run_record,
    rosenbrock_hessian, summarize_point_result, symmetric_eigenvalues,
};
use designopt_examples::run_results::{matrix, number, numbers};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_point::PointBounds;
use designopt_point::gradient_methods::{
    ConjugateGradientOptions, GradientCallbacks, LocalOptions, ModifiedNewtonOptions,
    QuasiNewtonOptions, conjugate_gradient, fletcher_reeves_coefficient, modified_newton,
    quasi_newton, steepest_descent,
};
use ndarray::{ArrayView1, array};
use serde_json::{Value, json};

/// Finite, nonnegative tolerance of the independent check, in objective units of the bounds.
const FEASIBILITY_TOLERANCE: f64 = 1e-6;

/// Return the Rosenbrock function `(1 - x1)^2 + 100 (x2 - x1^2)^2` at one design.
/// It is nonnegative, with the minimum zero at `[1, 1]`.
fn rosenbrock(x: ArrayView1<'_, f64>) -> Result<f64> {
    let valley = x[1] - x[0] * x[0];
    Ok((1.0 - x[0]) * (1.0 - x[0]) + 100.0 * valley * valley)
}

/// The command settings of the lesson.
struct Settings {
    /// Start of every search, inside `[0, 1.5]^2`.
    initial_design: [f64; 2],
    /// Positive iteration limit of every search (`LocalOptions::max_iterations`).
    max_iterations: usize,
}

/// Usage text of `--help`: the first sentence of the file header and the lesson options with their defaults.
const HELP_USAGE: &str = "Compare four gradient searches in the curved Rosenbrock valley from one bounded start.\n\n\
    --initial-design X1,X2        Start of every search, two finite values in [0, 1.5]^2 (default 0.1,0.5)\n\
    --max-iterations N            Iteration limit of every search, positive (default 30)";

/// Read the command words `arguments` (the process arguments without the program name).
///
/// The run options go to the returned [`RunOptions`]; `--initial-design X1,X2` and
/// `--max-iterations N` set the lesson. Output: the run options (no folder yet) and the checked
/// settings; `None` after `--help` or `-h`, which prints the options and starts no run. Errors: an input
/// error for an unknown option, a missing value, or a value outside its domain: two finite values inside
/// `[0, 1.5]^2`, and a positive integer.
fn parse_arguments(
    arguments: impl IntoIterator<Item = OsString>,
) -> Result<Option<(RunOptions, Settings)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut settings = Settings {
        initial_design: [0.1, 0.5],
        max_iterations: 30,
    };
    let mut inputs = arguments.into_iter();
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = flag.to_string_lossy().into_owned();
        if flag == "--help" || flag == "-h" {
            // The help text prints before a run starts, so no run folder records it.
            println!("{}", run.help_text(HELP_USAGE));
            return Ok(None);
        }
        let text = inputs
            .next()
            .map(|value| value.to_string_lossy().into_owned())
            .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?;
        match flag.as_str() {
            "--initial-design" => {
                let design: Vec<f64> = text
                    .split(',')
                    .map(|part| part.trim().parse::<f64>())
                    .collect::<std::result::Result<_, _>>()
                    .unwrap_or_default();
                settings.initial_design = match design.as_slice() {
                    &[x1, x2]
                        if [x1, x2]
                            .iter()
                            .all(|v| v.is_finite() && (0.0..=1.5).contains(v)) =>
                    {
                        [x1, x2]
                    }
                    _ => {
                        return Err(DesignOptError::InvalidInput(format!(
                            "--initial-design must hold two finite values inside [0, 1.5]^2, not {text}"
                        )));
                    }
                };
            }
            "--max-iterations" => {
                settings.max_iterations = text
                    .parse::<usize>()
                    .ok()
                    .filter(|n| *n >= 1)
                    .ok_or_else(|| {
                        DesignOptError::InvalidInput(format!(
                            "--max-iterations requires a positive integer, not {text}"
                        ))
                    })?;
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; the lesson options are --initial-design and --max-iterations, and the run options are {}",
                    run.accepted_options()
                )));
            }
        }
    }
    Ok(Some((run, settings)))
}

/// Run four gradient searches on the bounded Rosenbrock valley and compare their checked results.
///
/// The searches use no random numbers. The lesson returns a numerical error when quasi-Newton or
/// modified Newton does not converge within `1e-3` of `[1, 1]`, or when steepest descent does not
/// stop with `max_iterations`.
fn main() -> Result<()> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let Some((run, settings)) = parse_arguments(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    let out = run.start()?;
    let [x1, x2] = settings.initial_design;
    let start = array![x1, x2];
    let lesson = PointLesson {
        name: "Rosenbrock valley, bounds only".into(),
        lower: array![0.0, 0.0],
        upper: array![1.5, 1.5],
        reference_points: array![[1.0, 1.0]],
        reference_objective: 0.0,
    };
    let bounds = PointBounds::new(lesson.lower.clone(), lesson.upper.clone())?;
    // The paths of the figures need the retained records (the default).
    let options = LocalOptions {
        max_iterations: settings.max_iterations,
        retain_history: true,
        ..Default::default()
    };
    // Each method extends the shared options with its own controls.
    let quasi_newton_options = QuasiNewtonOptions {
        local: options.clone(),
        ..Default::default()
    };
    let modified_newton_options = ModifiedNewtonOptions {
        local: options.clone(),
        ..Default::default()
    };
    say!(
        out,
        "Minimize the Rosenbrock function (1 - x1)^2 + 100 (x2 - x1^2)^2 on [0, 1.5]^2 from [{x1:?}, {x2:?}]; analytical minimum [1, 1] with f = 0."
    );
    say!(
        out,
        "Steepest descent follows the negative gradient. Conjugate gradient adds a multiple of the previous direction. Quasi-Newton scales the gradient with a BFGS inverse-Hessian estimate. Modified Newton uses the finite-difference Hessian, shifted where it is not positive definite."
    );
    let started = Instant::now();
    let mut objective = rosenbrock;
    let steepest = steepest_descent(
        &mut objective,
        start.view(),
        &bounds,
        &options,
        GradientCallbacks::default(),
    )?;
    // The Fletcher-Reeves coefficient is the default; passing it keeps the choice visible.
    let mut coefficient = fletcher_reeves_coefficient;
    let conjugate = conjugate_gradient(
        &mut objective,
        start.view(),
        &bounds,
        &ConjugateGradientOptions {
            local: options,
            ..Default::default()
        },
        GradientCallbacks::default(),
        Some(&mut coefficient),
    )?;
    let curvature = quasi_newton(
        &mut objective,
        start.view(),
        &bounds,
        &quasi_newton_options,
        GradientCallbacks::default(),
    )?;
    let newton = modified_newton(
        &mut objective,
        start.view(),
        &bounds,
        &modified_newton_options,
        GradientCallbacks::default(),
        None,
    )?;
    let mut summaries = Vec::new();
    for (method, result) in [
        ("Steepest descent", &steepest),
        ("Conjugate gradient", &conjugate),
        ("Quasi-Newton", &curvature),
        ("Modified Newton", &newton),
    ] {
        summaries.push(summarize_point_result(
            &lesson,
            PointRun::from_gradient(method, result),
            &mut objective,
            None,
            FEASIBILITY_TOLERANCE,
        )?);
    }
    let result = PointLessonResult {
        lesson,
        summaries,
        elapsed_seconds: started.elapsed().as_secs_f64(),
    };
    for line in lesson_table_lines(&result.lesson, &result.summaries) {
        say!(out, "{line}");
    }
    let [low, high] = symmetric_eigenvalues(rosenbrock_hessian([1.0, 1.0]));
    say!(
        out,
        "Hessian at [1, 1]: eigenvalues {} and {}, condition number {}. The valley is much narrower than it is long, so the gradient points mostly across it.",
        format_general(low, 4),
        format_general(high, 5),
        format_general(high / low, 4)
    );
    say!(
        out,
        "Conjugate gradient: status {}. A stalled search ended by its objective-change stop before the stationarity test passed, so its design is not certified as a minimum.",
        result.summaries[1].termination_reason
    );
    say!(out, "Elapsed time: {:.1} s.", result.elapsed_seconds);

    let mut failures = Vec::new();
    for summary in &result.summaries[2..] {
        if summary.termination_reason != "converged"
            || summary.reference_distance.is_none_or(|d| d > 1e-3)
        {
            failures.push(format!(
                "{} did not converge within 1e-3 of [1, 1]",
                summary.run.method
            ));
        }
    }
    if result.summaries[0].termination_reason != "max_iterations" {
        failures.push("steepest descent did not stop at its iteration limit".into());
    }
    for failure in &failures {
        say!(out, "Check failed: {failure}.");
    }
    if out.folder().is_some() {
        let (paths, errors) =
            lesson_figures(&result.lesson, &result.summaries, &mut objective, None)?;
        out.write_svg("search_paths.svg", &paths)?;
        out.write_svg("objective_error.svg", &errors)?;
    }
    // The results file is the last result file. A `--no-save` run builds and checks it and writes nothing.
    // The library has one built-in conjugacy coefficient function, the Fletcher-Reeves default. The lesson
    // passes it, so the file names it.
    out.write_results(
        json!({
            "initial_design": numbers(settings.initial_design),
            "max_iterations": settings.max_iterations,
            "feasibility_tolerance": number(FEASIBILITY_TOLERANCE),
            "conjugacy_coefficient_function": "fletcher_reeves_coefficient",
        }),
        json!({
            "lesson": result.lesson.name,
            "reference_points": matrix(result.lesson.reference_points.view()),
            "reference_objective": number(result.lesson.reference_objective),
            "runs": result.summaries.iter().map(point_run_record).collect::<Vec<Value>>(),
        }),
    )?;
    out.finish()?;
    if failures.is_empty() {
        Ok(())
    } else {
        Err(DesignOptError::Numerical(format!(
            "the gradient lesson failed its documented checks: {}",
            failures.join("; ")
        )))
    }
}
