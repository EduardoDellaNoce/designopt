//! Solve five small programs with hand-derived solutions: LP, QP, SLP, SQP, and MMA.
//! From `designoptrs`: `cargo run -p designopt-examples --bin programming_solver_demos`.
//! A plain run saves its console lines, the result dashboards of the five default runs
//! (`linear_programming.svg`, `quadratic_programming.svg`, `sequential_linear_programming.svg`,
//! `sequential_quadratic_programming.svg`, and `moving_asymptotes.svg`), and `Results.json` (one
//! checked-run record per solve, `point_lessons::point_run_record`) in a new run folder below
//! `RESULTS`, then opens the figure index. Add `--no-show` to keep the viewer closed, or `--no-save` to
//! write no file. `--help` lists the options.
//!
//! The module `designopt_examples::programming_solver_demos` holds the five problems, their
//! derivations, and one demo function per solver. Each demo calls one solver and checks the returned
//! design independently with the shared lesson check: the original callbacks are evaluated again, and
//! the design is compared with its reference. The lesson prints each problem and one check line per run,
//! the multipliers and the dual lower bound of the linear program, the recovered quadratic-program
//! coefficients, the SQP work counts, one sentence per experiment, and the elapsed time.
//!
//! The experiments run in every run: one simplex pivot stops at a vertex before the optimum; a larger
//! SLP move limit (2 instead of 0.5) needs fewer iterations; the finite-difference SQP Hessian also
//! reaches the reference but evaluates Hessians; closer initial MMA asymptotes (the fraction 0.1
//! instead of 1) take a shorter first step. The lesson returns an error when a default run misses its
//! reference (distance above `1e-6` or no useful completion) or when an experiment sentence would be
//! false; a saved run still writes its figures and `Results.json` first.
//!
//! Interactive path: change one field of a demo options struct in `main`, for example
//! `SequentialLinearProgrammingDemoOptions { move_limit: 2.0, .. }`, and run the lesson again.
//! "Feasible" in these demos refers to the constraints and bounds of the optimization problem only.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{DesignOptError, Result, format_general};
use designopt_examples::point_lessons::{
    LessonConstraints, PointLesson, PointRunSummary, point_run_record,
};
use designopt_examples::programming_solver_demos::{
    LinearProgrammingDemoOptions, MovingAsymptotesDemoOptions, QuadraticProgrammingDemoOptions,
    SequentialLinearProgrammingDemoOptions, SequentialQuadraticProgrammingDemoOptions,
    asymptotes_objective, asymptotes_residuals, check_line, first_step_length, linear_inequalities,
    linear_objective, linear_programming_demo, moving_asymptotes_demo, quadratic_inequalities,
    quadratic_objective, quadratic_programming_demo, sequential_linear_programming_demo,
    sequential_quadratic_programming_demo,
};
use designopt_examples::{Capabilities, DASHBOARD_PANEL_SIZE, RunOptions, say};
use designopt_plotting::{
    FigureOptions, GradientArrow, LandscapeData, LandscapeOptions, PointHistoryData,
    PointResultData, PointResultPlotOptions, SvgPlot, design_limits, objective_landscape,
    point_optimization_results_svg,
};
use designopt_point::PointBounds;
use designopt_point::constrained::{ConstraintResiduals, SqpHessian};
use designopt_point::trajectory::{GradientPolicy, summary_gradient};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use serde_json::json;

/// Return the entries of `values` with four significant digits as `[v1, v2, ...]`.
fn vector_text(values: ArrayView1<'_, f64>) -> String {
    let entries: Vec<String> = values.iter().map(|&v| format_general(v, 4)).collect();
    format!("[{}]", entries.join(", "))
}

/// Return the rows of `matrix`, each entry rounded to ten decimals, as a nested list, for example
/// `[[1.0, -1.0], [-1.0, 2.0]]`.
fn rounded_rows(matrix: ArrayView2<'_, f64>) -> String {
    let rows: Vec<String> = matrix
        .rows()
        .into_iter()
        .map(|row| rounded_list(row))
        .collect();
    format!("[{}]", rows.join(", "))
}

/// Return the entries of `values` rounded to ten decimals as a list, `[-2.0, -6.0]`.
fn rounded_list(values: ArrayView1<'_, f64>) -> String {
    let entries: Vec<String> = values
        .iter()
        .map(|&v| format!("{:?}", (v * 1e10).round() / 1e10))
        .collect();
    format!("[{}]", entries.join(", "))
}

/// The default `feasibility_tolerance` of the experiment options; the dashboard marks a path row
/// feasible when its largest residual and bound excess is at most this value.
const FEASIBILITY_TOLERANCE: f64 = 1e-6;

/// Draw the result dashboard of one run with the contour and surface background of its problem.
///
/// Inputs: the check of the run, its lesson (the bounds), the scalar objective, and the residuals of
/// the original constraints. The background evaluates the objective on 100 by 100 grid nodes over the
/// display limits of each coordinate (the bounds, `design_limits` with design-space limits), the
/// residuals once at each node, and a finite-difference reference gradient at the start, all outside
/// the solver counts. Output: the dashboard SVG. Errors: those of the landscape, the gradient, and the
/// dashboard.
fn dashboard(
    summary: &PointRunSummary,
    lesson: &PointLesson,
    objective: fn(ArrayView1<'_, f64>) -> f64,
    residuals: &mut LessonConstraints<'_>,
) -> Result<SvgPlot> {
    let trajectory = &summary.run.trajectory;
    let limits = |k: usize| {
        design_limits(
            lesson.lower[k],
            lesson.upper[k],
            &trajectory.points.column(k).to_vec(),
            true,
        )
    };
    let (x_limits, y_limits) = (limits(0)?, limits(1)?);
    let grid = objective_landscape(
        summary.run.point.view(),
        0,
        1,
        x_limits,
        y_limits,
        lesson.lower.view(),
        lesson.upper.view(),
        &LandscapeOptions::default(),
        |rows: ArrayView2<'_, f64>| Ok(rows.rows().into_iter().map(objective).collect()),
    )?;
    // One residual matrix per inequality and equality column, indexed [y, x] as the grid.
    let mut inequality: Vec<Array2<f64>> = Vec::new();
    let mut equality: Vec<Array2<f64>> = Vec::new();
    for (j, &y) in grid.y.iter().enumerate() {
        for (i, &x) in grid.x.iter().enumerate() {
            let values = residuals(array![x, y].view())?;
            let shape = (grid.y.len(), grid.x.len());
            inequality.resize_with(values.inequality.len(), || Array2::zeros(shape));
            equality.resize_with(values.equality.len(), || Array2::zeros(shape));
            for (matrix, &value) in inequality.iter_mut().zip(&values.inequality) {
                matrix[[j, i]] = value;
            }
            for (matrix, &value) in equality.iter_mut().zip(&values.equality) {
                matrix[[j, i]] = value;
            }
        }
    }
    let region = PointBounds::new(
        array![x_limits.0, y_limits.0],
        array![x_limits.1, y_limits.1],
    )?;
    let mut scalar = |x: ArrayView1<'_, f64>| -> Result<f64> { Ok(objective(x)) };
    let gradient = summary_gradient(
        trajectory,
        GradientPolicy::Reference,
        &region,
        Some(&mut scalar),
        None,
    )?
    .map(|arrow| GradientArrow {
        origin: [arrow.origin[0], arrow.origin[1]],
        gradient: [arrow.gradient[0], arrow.gradient[1]],
        label: arrow.legend_label(),
    });
    // The verdict of each path row: the largest residual and bound excess within the default
    // `feasibility_tolerance` of the experiment options, the rule of the run check. The trajectory
    // of a program or constrained run carries no verdict of its own.
    let feasible: Vec<Option<bool>> = trajectory
        .points
        .rows()
        .into_iter()
        .map(|row| -> Result<Option<bool>> {
            let bound = row
                .iter()
                .zip(&lesson.lower)
                .zip(&lesson.upper)
                .fold(0.0_f64, |excess, ((&x, &low), &high)| {
                    excess.max(low - x).max(x - high)
                });
            let excess = residuals(row)?.violation().max(bound);
            Ok(excess
                .is_finite()
                .then_some(excess <= FEASIBILITY_TOLERANCE))
        })
        .collect::<Result<_>>()?;
    // An unavailable scalar is None in the trajectory and NaN (missing) in the figure.
    let objective_values: Vec<f64> = trajectory
        .objective_values
        .iter()
        .map(|value| value.unwrap_or(f64::NAN))
        .collect();
    let data = PointResultData {
        history: PointHistoryData {
            iterations: &trajectory.iterations,
            designs: trajectory.points.view(),
            objective_values: &objective_values,
            lower_bounds: lesson.lower.as_slice().expect("bounds are contiguous"),
            upper_bounds: lesson.upper.as_slice().expect("bounds are contiguous"),
            // Green circles mark feasible records.
            feasible: Some(&feasible),
        },
        landscape: Some(LandscapeData {
            inequality: inequality.iter().map(|matrix| matrix.view()).collect(),
            equality: equality.iter().map(|matrix| matrix.view()).collect(),
            ..grid.data()
        }),
        gradient,
    };
    let figure = point_optimization_results_svg(
        &data,
        &PointResultPlotOptions::default(),
        // The result dashboard keeps its panel size: the panel count sets the frame.
        &FigureOptions {
            width: DASHBOARD_PANEL_SIZE[0],
            height: DASHBOARD_PANEL_SIZE[1],
            ..FigureOptions::default()
        },
    )?;
    Ok(figure.figure)
}

/// Return the residuals of the linear-program inequalities at one design.
fn linear_residuals(x: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(linear_inequalities(x), Array1::zeros(0))
}

/// Return the residuals of the quadratic-program inequalities at one design.
fn quadratic_residuals(x: ArrayView1<'_, f64>) -> Result<ConstraintResiduals> {
    ConstraintResiduals::new(quadratic_inequalities(x), Array1::zeros(0))
}

/// Return the failure text when a default run misses its reference: a distance above `1e-6` or no
/// useful completion.
fn reference_failure(summary: &PointRunSummary) -> Option<String> {
    let reached = summary.reference_distance.is_some_and(|d| d <= 1e-6);
    (!reached || !summary.useful_completion).then(|| {
        format!(
            "{} missed its reference (distance {}, useful completion {})",
            summary.run.method,
            summary
                .reference_distance
                .map_or_else(|| "n/a".to_owned(), |d| format_general(d, 3)),
            summary.useful_completion
        )
    })
}

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str =
    "Solve five small programs with hand-derived solutions: LP, QP, SLP, SQP, and MMA.";

/// Run the five demos and their four experiments, print every check, and draw five dashboards.
///
/// Every default run must reach its hand-derived reference within `1e-6` as a useful completion, and
/// every experiment sentence must hold; otherwise the lesson prints the failed checks and returns a
/// numerical error after saving its figures and `Results.json`. The results file has no settings (the
/// run has no options; the method label of each record names its experiment knob) and one checked-run
/// record per solve.
fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let started = Instant::now();
    let mut failures: Vec<String> = Vec::new();

    // Linear program: the simplex method moves from vertex to vertex of the feasible polygon.
    let mut linear_runs = Vec::new();
    for options in [
        LinearProgrammingDemoOptions::default(),
        LinearProgrammingDemoOptions {
            max_iterations: 1,
            ..Default::default()
        },
    ] {
        let outcome = linear_programming_demo(&options)?;
        say!(out, "{}", outcome.problem_line);
        say!(out, "{}", check_line(&outcome.summary));
        let solve = outcome
            .result
            .solver_result
            .as_ref()
            .expect("the demo returns only solved programs");
        let bound = solve
            .evidence
            .dual_lower_bound
            .map_or_else(|| "unavailable".to_owned(), |b| format_general(b, 6));
        say!(
            out,
            "  multipliers of the three inequalities {}; analytical 0, 110/3 = 36.67, 20/3 = 6.667; dual lower bound {bound} (analytical -760)",
            vector_text(solve.inequality_multipliers.view())
        );
        linear_runs.push(outcome);
    }
    let one_pivot = linear_runs.pop().expect("two linear runs");
    let linear = linear_runs.pop().expect("two linear runs");
    say!(
        out,
        "One pivot ends the simplex at a vertex before the optimum: feasible, but not a useful completion."
    );
    if one_pivot.summary.termination_reason != "max_iterations"
        || one_pivot.summary.feasible != Some(true)
        || one_pivot.summary.useful_completion
    {
        failures.push("the one-pivot run is not a feasible stopped run".into());
    }

    // Quadratic program: the callback route recovers the coefficients itself; the coefficient route
    // recovers them explicitly and solves the native model.
    let (callback, coefficient) =
        quadratic_programming_demo(&QuadraticProgrammingDemoOptions::default())?;
    say!(out, "{}", callback.problem_line);
    say!(out, "{}", check_line(&callback.summary));
    let callback_solve = callback
        .result
        .solver_result
        .as_ref()
        .expect("the demo returns only solved programs");
    say!(
        out,
        "  multipliers of the three inequalities {}; analytical 28/9 = 3.111, 4/9 = 0.4444, 0",
        vector_text(callback_solve.inequality_multipliers.view())
    );
    say!(out, "{}", check_line(&coefficient.summary));
    let program = &coefficient.result.recovery.program;
    // The native form x^T Q x has no factor one half, so its Hessian is Q + Q^T.
    let hessian = &program.quadratic + &program.quadratic.t();
    say!(
        out,
        "  recovered coefficients: Hessian Q + Q^T {} (analytical [[1, -1], [-1, 2]]), linear {} (analytical [-2, -6]), constant {}",
        rounded_rows(hessian.view()),
        rounded_list(program.linear.view()),
        format_general(program.constant, 4)
    );
    say!(
        out,
        "  inequality_matrix {} (analytical [[1, 1], [-1, 2], [2, 1]]), inequality_rhs {} (analytical [2, 2, 3])",
        rounded_rows(program.constraints.inequality_matrix.view()),
        rounded_list(program.constraints.inequality_rhs.view())
    );

    // Sequential linear programming: the affine model is exact, so the move box sets the iterations.
    let slp =
        sequential_linear_programming_demo(&SequentialLinearProgrammingDemoOptions::default())?;
    say!(out, "{}", slp.problem_line);
    say!(out, "{}", check_line(&slp.summary));
    let slp_large = sequential_linear_programming_demo(&SequentialLinearProgrammingDemoOptions {
        move_limit: 2.0,
        ..Default::default()
    })?;
    say!(out, "{}", slp_large.problem_line);
    say!(out, "{}", check_line(&slp_large.summary));
    let (large, small) = (
        slp_large.summary.run.n_iterations,
        slp.summary.run.n_iterations,
    );
    say!(
        out,
        "An affine model is exact, so a larger move limit needs fewer iterations ({large} instead of {small})."
    );
    if large >= small {
        failures.push("the larger SLP move limit did not need fewer iterations".into());
    }

    // Sequential quadratic programming: BFGS updates against the finite-difference Hessian.
    let mut sqp_runs = Vec::new();
    for hessian in [SqpHessian::DampedBfgs, SqpHessian::default()] {
        let outcome =
            sequential_quadratic_programming_demo(&SequentialQuadraticProgrammingDemoOptions {
                hessian,
                ..Default::default()
            })?;
        say!(out, "{}", outcome.problem_line);
        say!(out, "{}", check_line(&outcome.summary));
        let counts = &outcome.result.counts;
        say!(
            out,
            "  work: {} objective rows, {} gradient evaluations, {} Hessian evaluations",
            counts.objective,
            counts.gradient,
            counts.hessian
        );
        sqp_runs.push(outcome);
    }
    let sqp_difference = sqp_runs.pop().expect("two SQP runs");
    let sqp = sqp_runs.pop().expect("two SQP runs");
    let (bfgs_hessians, difference_hessians) = (
        sqp.result.counts.hessian,
        sqp_difference.result.counts.hessian,
    );
    say!(
        out,
        "Both Hessian models reach the reference; BFGS needs no Hessian evaluations ({bfgs_hessians} instead of {difference_hessians})."
    );
    if bfgs_hessians != 0
        || difference_hessians == 0
        || reference_failure(&sqp_difference.summary).is_some()
    {
        failures.push("the two SQP Hessian models do not show the documented difference".into());
    }

    // Method of moving asymptotes: closer asymptotes give a larger model curvature.
    let mma = moving_asymptotes_demo(&MovingAsymptotesDemoOptions::default())?;
    say!(out, "{}", mma.problem_line);
    say!(out, "{}", check_line(&mma.summary));
    let mma_close = moving_asymptotes_demo(&MovingAsymptotesDemoOptions {
        initial_asymptote_fraction: 0.1,
        ..Default::default()
    })?;
    say!(out, "{}", mma_close.problem_line);
    say!(out, "{}", check_line(&mma_close.summary));
    let step = |summary: &PointRunSummary| {
        first_step_length(summary).map_or_else(|| "n/a".to_owned(), |v| format_general(v, 3))
    };
    say!(
        out,
        "Closer initial asymptotes give a larger model curvature and a shorter first step ({} instead of {}).",
        step(&mma_close.summary),
        step(&mma.summary)
    );
    match (
        first_step_length(&mma_close.summary),
        first_step_length(&mma.summary),
    ) {
        (Some(close), Some(far)) if close < far => {}
        _ => failures.push("closer MMA asymptotes did not take a shorter first step".into()),
    }
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );

    failures.extend(
        [
            &linear.summary,
            &callback.summary,
            &coefficient.summary,
            &slp.summary,
            &sqp.summary,
            &mma.summary,
        ]
        .into_iter()
        .filter_map(reference_failure),
    );
    for failure in &failures {
        say!(out, "Check failed: {failure}.");
    }

    if out.folder().is_some() {
        out.write_svg(
            "linear_programming.svg",
            &dashboard(
                &linear.summary,
                &linear.lesson,
                linear_objective,
                &mut linear_residuals,
            )?,
        )?;
        out.write_svg(
            "quadratic_programming.svg",
            &dashboard(
                &callback.summary,
                &callback.lesson,
                quadratic_objective,
                &mut quadratic_residuals,
            )?,
        )?;
        out.write_svg(
            "sequential_linear_programming.svg",
            &dashboard(
                &slp.summary,
                &slp.lesson,
                linear_objective,
                &mut linear_residuals,
            )?,
        )?;
        out.write_svg(
            "sequential_quadratic_programming.svg",
            &dashboard(
                &sqp.summary,
                &sqp.lesson,
                quadratic_objective,
                &mut quadratic_residuals,
            )?,
        )?;
        out.write_svg(
            "moving_asymptotes.svg",
            &dashboard(
                &mma.summary,
                &mma.lesson,
                asymptotes_objective,
                &mut asymptotes_residuals,
            )?,
        )?;
    }
    // The results file is the last result file. A `--no-save` run builds and checks it and writes nothing.
    out.write_results(
        json!({}),
        json!({
            "linear_programming": point_run_record(&linear.summary),
            "linear_programming_one_pivot": point_run_record(&one_pivot.summary),
            "quadratic_programming_callback": point_run_record(&callback.summary),
            "quadratic_programming_coefficients": point_run_record(&coefficient.summary),
            "sequential_linear_programming": point_run_record(&slp.summary),
            "sequential_linear_programming_large_move": point_run_record(&slp_large.summary),
            "sequential_quadratic_programming_bfgs": point_run_record(&sqp.summary),
            "sequential_quadratic_programming_finite_difference":
                point_run_record(&sqp_difference.summary),
            "moving_asymptotes": point_run_record(&mma.summary),
            "moving_asymptotes_close_asymptotes": point_run_record(&mma_close.summary),
        }),
    )?;
    out.finish()?;
    if failures.is_empty() {
        Ok(())
    } else {
        Err(DesignOptError::Numerical(format!(
            "programming demos failed their documented checks: {}",
            failures.join("; ")
        )))
    }
}
