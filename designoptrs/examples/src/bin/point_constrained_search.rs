//! Compare five constrained searches on the Rosenbrock valley cut by `x1 <= 0.5`.
//! From `designoptrs`: `cargo run -p designopt-examples --bin point_constrained_search`.
//! A plain run saves its console lines, `search_paths.svg` (every path on the objective contours with
//! the constraint boundary), `objective_error.svg`, and `Results.json` (the settings, one checked-run
//! record per method, and the augmented-Lagrangian multiplier) in a new run folder below `RESULTS`, then
//! opens the figure index. Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//!
//! Problem: minimize the Rosenbrock function `f(x) = (1 - x1)^2 + 100 (x2 - x1^2)^2` subject to
//! `x1 - 0.5 <= 0` on the box `[0, 1.5]^2` from `[0.1, 0.5]`. The start lies strictly inside the
//! constraint, because the barrier search needs `x1 < 0.5`. The analytical minimum is `[0.5, 0.25]`
//! with `f = 0.25` and the inequality multiplier `lambda = 1`.
//!
//! Methods, in the order of the run:
//!
//! - Sequential linear programming (SLP) solves a linear model of the objective and the constraint
//!   inside a move box. The lesson uses the absolute move box: the move limit times the bound width
//!   per coordinate.
//! - Sequential quadratic programming (SQP) solves a quadratic model of the objective with a linear
//!   model of the constraint. It keeps the finite-difference Hessian and, by default, shifts its
//!   diagonal where it is not positive definite.
//! - The penalty method minimizes the objective plus a penalty on the violation, with a quasi-Newton
//!   inner search, and strengthens the penalty between inner searches.
//! - The augmented Lagrangian method adds a multiplier estimate to the penalty and updates it after each
//!   inner quasi-Newton search.
//! - The barrier method adds a natural-log barrier that grows without bound at the constraint, so its
//!   designs stay strictly inside; a quasi-Newton inner search minimizes it.
//!
//! Theory:
//!
//! 1. On `x1 = 0.5` the objective is `0.25 + 100 (x2 - 0.25)^2`, so the constrained minimum is
//!    `[0.5, 0.25]` with `f = 0.25`. There the objective gradient is `[-1, 0]` and the constraint
//!    gradient is `[1, 0]`, so the multiplier is `lambda = 1`.
//! 2. SLP: the absolute move box first allows `0.5 * 1.5 = 0.75` per coordinate. The move limit adapts
//!    to the ratio of actual to predicted merit decrease. Linear models need shrinking move limits to
//!    resolve the curvature, so SLP needs more iterations than SQP.
//! 3. SQP: at the start the finite-difference Hessian is indefinite (eigenvalues about -190.1 and
//!    204.1), so the default diagonal shift raises its smallest eigenvalue to `1e-8`. Near the optimum
//!    the Hessian is positive definite, so the last steps are unshifted Newton steps.
//! 4. Penalty: the minimizer of the quadratic penalty lies about `lambda / p` outside the boundary for
//!    the penalty factor `p`. Exact feasibility needs `p -> inf` and ill-conditioned inner searches.
//!    With the defaults the design violates `x1 <= 0.5` by about `9.5e-7`, close to the tolerance
//!    `1e-6`, so another budget or start can make it infeasible.
//! 5. Augmented Lagrangian: it minimizes `f + (max(0, m + p c)^2 - m^2) / (2 p)` with `c = x1 - 0.5`,
//!    then sets `m = max(0, m + p c)`. At `m = lambda = 1` the optimum is stationary for every `p > 0`,
//!    so `p` can stay finite. Convergence needs feasibility, projected stationarity of the Lagrangian,
//!    and complementarity `m c = 0`. The inner objective tolerance `1e-12` avoids an early inner stop
//!    that the outer stationarity check would reject.
//! 6. Barrier: the design stays inside, about `mu / lambda` from the boundary for the barrier factor
//!    `mu`. The inner finite-difference step `h` is absolute (`use_relative_step_size: false`), `1e-8`
//!    by default. A difference stencil around the design then stays inside the barrier domain while
//!    `mu / lambda > h`. The library default, the relative step `cbrt(eps) max(|x_i|, 1)` (about
//!    `6.1e-6`), would cross the boundary once the design is that close to it. The penalty search uses
//!    the same inner settings.
//!
//! Each run is checked with the shared lesson check of `designopt_examples::point_lessons`: the
//! original function and the constraint are evaluated again at the returned design, and the design is
//! compared with the analytical minimum. The lesson prints the problem, one table row per method, the
//! start Hessian, the augmented-Lagrangian multiplier beside its analytical value 1, and the elapsed
//! time. It returns an error, also with changed options, when SQP is not feasible within `1e-6` of the
//! minimum, the penalty design is not feasible with `x1 >= 0.5`, the barrier design does not have
//! `x1 < 0.5`, or the multiplier is not within `0.05` of 1.
//!
//! Options (each checked before the run folder opens): `--initial-design X1,X2` (two finite values in
//! `[0, 1.5]^2` with `x1 < 0.5`, default `0.1,0.5`), `--max-iterations N` (a positive integer, the limit
//! of every outer loop and every inner quasi-Newton search, default 30), `--move-limit M` (finite and
//! positive, the initial and largest SLP move limit, default 0.5), and `--relative-move-limit` (scale the
//! SLP move box by `max(|x_i|, 1)` instead of the bound width). `--help` lists the options. The simplex
//! tolerance `1e-6` of the SLP subproblems, the inner step `1e-8`, and the inner objective tolerance
//! `1e-12` are the named constants below. Experiment: `-- --move-limit 0.05`; the smaller move box makes
//! SLP take more iterations.
//!
//! Limits: a finite iteration limit can stop a search before the minimum. One start illustrates each
//! mechanism; it does not rank the methods in general. "Feasible" in this lesson refers to the
//! constraint and the bounds of the optimization problem only.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::time::Instant;

use designopt_core::{DesignOptError, Result, format_general};
use designopt_examples::point_lessons::{
    ConstrainedLessonResult, PointLesson, PointLessonResult, PointRun, lesson_figures,
    lesson_table_lines, point_run_record, rosenbrock_hessian, summarize_point_result,
    symmetric_eigenvalues,
};
use designopt_examples::run_results::{matrix, number, numbers, optional_number, unavailable};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_point::constrained::{
    AugmentedLagrangianOptions, ConstrainedInnerSolver, ConstrainedOptions, ConstraintResiduals,
    NonlinearConstraints, PenaltyMode, PenaltyOptions, SequentialOptions, augmented_lagrangian,
    penalty_barrier, sequential_linear_programming, sequential_quadratic_programming,
};
use designopt_point::gradient_methods::{LocalOptions, QuasiNewtonOptions};
use designopt_point::programming::SimplexOptions;
use designopt_point::{CoordinateControl, PointBounds};
use ndarray::{Array1, ArrayView1, array};
use serde_json::{Value, json};

/// Finite, nonnegative tolerance of the independent check, in residual units.
const FEASIBILITY_TOLERANCE: f64 = 1e-6;
/// Positive simplex tolerance of the SLP subproblems: the feasibility and optimality tolerances of
/// `SequentialOptions::simplex_options`.
const SIMPLEX_TOLERANCE: f64 = 1e-6;
/// Positive absolute finite-difference step of the inner quasi-Newton searches of the penalty and
/// barrier methods, with `use_relative_step_size: false`.
const INNER_GRADIENT_STEP: f64 = 1e-8;
/// Positive objective-change tolerance of the inner augmented-Lagrangian searches.
const INNER_OBJECTIVE_TOLERANCE: f64 = 1e-12;

/// Return the Rosenbrock function `(1 - x1)^2 + 100 (x2 - x1^2)^2` at one design.
fn rosenbrock(x: ArrayView1<'_, f64>) -> Result<f64> {
    let valley = x[1] - x[0] * x[0];
    Ok((1.0 - x[0]) * (1.0 - x[0]) + 100.0 * valley * valley)
}

/// Return the inequality residual `x1 - 0.5` of one design (feasible at or below zero).
fn x1_at_most_half(x: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(array![x[0] - 0.5], Array1::zeros(0))
}

/// The command settings of the lesson.
struct Settings {
    /// Start of every search, in `[0, 1.5]^2` with `x1 < 0.5`.
    initial_design: [f64; 2],
    /// Positive iteration limit of every outer loop and every inner quasi-Newton search.
    max_iterations: usize,
    /// Finite, positive initial and largest SLP move limit.
    move_limit: f64,
    /// Scale the SLP move box by `max(|x_i|, 1)` instead of the bound width.
    relative_move_limit: bool,
}

/// Usage text of `--help`: the first sentence of the file header and the lesson options with their defaults.
const HELP_USAGE: &str = "Compare five constrained searches on the Rosenbrock valley cut by `x1 <= 0.5`.\n\n\
    --initial-design X1,X2        Start in [0, 1.5]^2 with x1 < 0.5 (default 0.1,0.5)\n\
    --max-iterations N            Limit of every outer loop and inner search, positive (default 30)\n\
    --move-limit M                Initial and largest SLP move limit, finite and positive (default 0.5)\n\
    --relative-move-limit         Scale the SLP move box by max(|x_i|, 1) instead of the bound width";

/// Read the command words `arguments` (the process arguments without the program name).
///
/// The run options go to the returned [`RunOptions`]; `--initial-design X1,X2`, `--max-iterations N`,
/// `--move-limit M`, and the flag `--relative-move-limit` set the lesson. Output: the run options (no
/// folder yet) and the checked settings; `None` after `--help` or `-h`, which prints the options and
/// starts no run. Errors: an input error for an unknown option, a missing value, or a value outside its
/// domain.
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
        move_limit: 0.5,
        relative_move_limit: false,
    };
    let mut inputs = arguments.into_iter();
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = flag.to_string_lossy().into_owned();
        if flag == "--relative-move-limit" {
            settings.relative_move_limit = true;
            continue;
        }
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
                            .all(|v| v.is_finite() && (0.0..=1.5).contains(v))
                            && x1 < 0.5 =>
                    {
                        [x1, x2]
                    }
                    _ => {
                        return Err(DesignOptError::InvalidInput(format!(
                            "--initial-design must lie in [0, 1.5]^2 with x1 < 0.5, so that the barrier search starts strictly inside the constraint, not {text}"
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
            "--move-limit" => {
                settings.move_limit = text
                    .parse::<f64>()
                    .ok()
                    .filter(|m| m.is_finite() && *m > 0.0)
                    .ok_or_else(|| {
                        DesignOptError::InvalidInput(format!(
                            "--move-limit requires a finite positive number, not {text}"
                        ))
                    })?;
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; the lesson options are --initial-design, --max-iterations, --move-limit, and --relative-move-limit, and the run options are {}",
                    run.accepted_options()
                )));
            }
        }
    }
    Ok(Some((run, settings)))
}

/// Run five constrained searches on the cut Rosenbrock valley and compare their checked results.
///
/// The searches use no random numbers. The lesson returns a numerical error when one of the checks of the file header
/// fails.
fn main() -> Result<()> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let Some((run, settings)) = parse_arguments(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    let max_iterations = settings.max_iterations;
    // Every options record is built and checked before the run folder opens.
    let slp_options = SequentialOptions {
        common: ConstrainedOptions {
            max_iterations,
            ..SequentialOptions::default().common
        },
        move_limit: settings.move_limit,
        relative_move_limit: settings.relative_move_limit,
        simplex_options: SimplexOptions {
            feasibility_tolerance: SIMPLEX_TOLERANCE,
            optimality_tolerance: SIMPLEX_TOLERANCE,
            ..SequentialOptions::default().simplex_options
        },
        ..SequentialOptions::default()
    };
    let sqp_options = SequentialOptions {
        common: ConstrainedOptions {
            max_iterations,
            ..SequentialOptions::default().common
        },
        ..SequentialOptions::default()
    };
    // The absolute inner step keeps the barrier stencil inside the constraint (theory item 6).
    let inner = ConstrainedInnerSolver::QuasiNewton(QuasiNewtonOptions {
        local: LocalOptions {
            max_iterations,
            gradient_step: CoordinateControl::Scalar(INNER_GRADIENT_STEP),
            use_relative_step_size: false,
            ..Default::default()
        },
        ..Default::default()
    });
    let penalty_options = PenaltyOptions {
        common: ConstrainedOptions {
            max_iterations,
            inner_solver: Some(inner.clone()),
            ..PenaltyOptions::default().common
        },
        ..PenaltyOptions::default()
    };
    let barrier_options = PenaltyOptions {
        mode: PenaltyMode::Barrier,
        ..penalty_options.clone()
    };
    let augmented_options = AugmentedLagrangianOptions {
        common: ConstrainedOptions {
            max_iterations,
            inner_solver: Some(ConstrainedInnerSolver::QuasiNewton(QuasiNewtonOptions {
                local: LocalOptions {
                    max_iterations,
                    objective_tolerance: INNER_OBJECTIVE_TOLERANCE,
                    ..Default::default()
                },
                ..Default::default()
            })),
            ..AugmentedLagrangianOptions::default().common
        },
        ..AugmentedLagrangianOptions::default()
    };
    slp_options.validate()?;
    sqp_options.validate()?;
    penalty_options.validate()?;
    barrier_options.validate()?;
    augmented_options.validate()?;
    let out = run.start()?;
    let [x1, x2] = settings.initial_design;
    let start = array![x1, x2];
    let lesson = PointLesson {
        name: "Rosenbrock valley with x1 <= 0.5".into(),
        lower: array![0.0, 0.0],
        upper: array![1.5, 1.5],
        reference_points: array![[0.5, 0.25]],
        reference_objective: 0.25,
    };
    let bounds = PointBounds::new(lesson.lower.clone(), lesson.upper.clone())?;
    say!(
        out,
        "Minimize the Rosenbrock function (1 - x1)^2 + 100 (x2 - x1^2)^2 subject to x1 <= 0.5 on [0, 1.5]^2 from [{x1:?}, {x2:?}]; analytical minimum [0.5, 0.25] with f = 0.25 and multiplier 1."
    );
    say!(
        out,
        "SLP and SQP solve linear and quadratic models in each iteration. The penalty, augmented-Lagrangian, and barrier methods solve a sequence of bound-constrained quasi-Newton subproblems with a constraint term in the objective."
    );
    let started = Instant::now();
    let mut objective = rosenbrock;
    // Each search binds the residual callback with the default tolerance 1e-6.
    let mut residuals = x1_at_most_half;
    let slp = sequential_linear_programming(
        &mut objective,
        start.view(),
        &bounds,
        &mut NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?,
        &slp_options,
        None,
    )?;
    let sqp = sequential_quadratic_programming(
        &mut objective,
        start.view(),
        &bounds,
        &mut NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?,
        &sqp_options,
        None,
    )?;
    let penalty = penalty_barrier(
        &mut objective,
        start.view(),
        &bounds,
        &mut NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?,
        &penalty_options,
        None,
    )?;
    let augmented = augmented_lagrangian(
        &mut objective,
        start.view(),
        &bounds,
        &mut NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?,
        &augmented_options,
        None,
    )?;
    let barrier = penalty_barrier(
        &mut objective,
        start.view(),
        &bounds,
        &mut NonlinearConstraints::with_optional_tolerances(&mut residuals, None, None)?,
        &barrier_options,
        None,
    )?;
    let mut summaries = Vec::new();
    for (method, result) in [
        ("SLP", &slp),
        ("SQP", &sqp),
        ("Penalty", &penalty),
        ("Augmented Lagrangian", &augmented),
        ("Barrier", &barrier),
    ] {
        summaries.push(summarize_point_result(
            &lesson,
            PointRun::from_constrained(method, result, start.view())?,
            &mut objective,
            Some(&mut x1_at_most_half),
            FEASIBILITY_TOLERANCE,
        )?);
    }
    let result = ConstrainedLessonResult {
        lesson: PointLessonResult {
            lesson,
            summaries,
            elapsed_seconds: started.elapsed().as_secs_f64(),
        },
        augmented_lagrangian_multiplier: augmented.inequality_multipliers.first().copied(),
    };
    let checked = &result.lesson;
    for line in lesson_table_lines(&checked.lesson, &checked.summaries) {
        say!(out, "{line}");
    }
    let [low, high] = symmetric_eigenvalues(rosenbrock_hessian([x1, x2]));
    say!(
        out,
        "Hessian at the start: eigenvalues {} and {}. An indefinite Hessian has no minimum of its quadratic model, so the default diagonal shift of SQP raises the smallest eigenvalue to 1e-8.",
        format_general(low, 4),
        format_general(high, 4)
    );
    say!(
        out,
        "Augmented-Lagrangian multiplier of x1 <= 0.5: {} (analytical value 1)",
        result
            .augmented_lagrangian_multiplier
            .map_or_else(|| "unavailable".to_owned(), |m| format_general(m, 6))
    );
    say!(out, "Elapsed time: {:.1} s.", checked.elapsed_seconds);

    let [_, sqp_check, penalty_check, _, barrier_check] = checked.summaries.as_slice() else {
        unreachable!("the lesson checks five runs");
    };
    let mut failures = Vec::new();
    if sqp_check.feasible != Some(true) || sqp_check.reference_distance.is_none_or(|d| d > 1e-6) {
        failures.push("SQP is not feasible within 1e-6 of the minimum".to_owned());
    }
    if penalty_check.feasible != Some(true) || penalty_check.run.point[0] < 0.5 {
        failures.push("the penalty design is not feasible from the side x1 >= 0.5".into());
    }
    if barrier_check.run.point[0] >= 0.5 {
        failures.push("the barrier design does not lie strictly inside x1 < 0.5".into());
    }
    if result
        .augmented_lagrangian_multiplier
        .is_none_or(|m| (m - 1.0).abs() > 0.05)
    {
        failures.push("the augmented-Lagrangian multiplier is not within 0.05 of 1".into());
    }
    for failure in &failures {
        say!(out, "Check failed: {failure}.");
    }
    if out.folder().is_some() {
        let (paths, errors) = lesson_figures(
            &checked.lesson,
            &checked.summaries,
            &mut objective,
            Some(&mut x1_at_most_half),
        )?;
        out.write_svg("search_paths.svg", &paths)?;
        out.write_svg("objective_error.svg", &errors)?;
    }
    // The results file is the last result file. A `--no-save` run builds and checks it and writes nothing.
    // The lesson passes no custom move-limit callback (`ConstrainedCallbacks::move_limits`), so
    // `move_limit_function` is recorded as unavailable.
    out.write_results(
        json!({
            "initial_design": numbers(settings.initial_design),
            "max_iterations": settings.max_iterations,
            "feasibility_tolerance": number(FEASIBILITY_TOLERANCE),
            "simplex_tolerance": number(SIMPLEX_TOLERANCE),
            "move_limit": number(settings.move_limit),
            "relative_move_limit": settings.relative_move_limit,
            "move_limit_function": unavailable(),
            "inner_gradient_step": number(INNER_GRADIENT_STEP),
            "inner_objective_tolerance": number(INNER_OBJECTIVE_TOLERANCE),
        }),
        json!({
            "lesson": checked.lesson.name,
            "reference_points": matrix(checked.lesson.reference_points.view()),
            "reference_objective": number(checked.lesson.reference_objective),
            "runs": checked.summaries.iter().map(point_run_record).collect::<Vec<Value>>(),
            "augmented_lagrangian_multiplier":
                optional_number(result.augmented_lagrangian_multiplier),
        }),
    )?;
    out.finish()?;
    if failures.is_empty() {
        Ok(())
    } else {
        Err(DesignOptError::Numerical(format!(
            "the constrained lesson failed its documented checks: {}",
            failures.join("; ")
        )))
    }
}
