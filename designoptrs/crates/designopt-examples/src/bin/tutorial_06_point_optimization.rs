//! Tutorial 06: minimize a distance, then a performance score, with one point solver, and check both.
//! From `designoptrs`: `cargo run -p designopt-examples --bin tutorial_06_point_optimization`.
//!
//! The problem: three design variables lie in `[-6, 6]`. The system function is the distance `d = |x|` of a
//! design from the origin, the system function idea of tutorial 01. A design is good when `2 <= d <= 5`, so the
//! good designs fill a hollow sphere. Two bounded point optimizations start at `[3, 1, 1]` with the same solver:
//! (1) distance minimization: the objective is `d`, and the inequality residuals `[d - 5, 2 - d]` must be at most
//! zero; the analytical answer is the inner radius `d = 2`; (2) performance-score minimization: the evaluator
//! converts `d` into the deficit of `2 <= d <= 5`, and the default scores rank the designs (a good design gets the
//! negative weighted geometric mean of its satisfied margins, a bad design the weighted norm of its violations);
//! the analytical answer is the balanced midpoint `d = 3.5`, with the score `-0.5`. An independent check then
//! measures the distance of each returned candidate and compares it with its analytical answer.
//!
//! A plain run prints one summary line per optimization, the comparison table, and the elapsed time. It saves
//! its console lines, `candidates.svg` (the two limit spheres, the initial design, and both candidates in 3-D), and
//! `Results.json` (the settings, both optimization results, and both checks) in a new run folder below `RESULTS`,
//! then opens the figure index `index.html`. `--no-show` keeps the viewer
//! closed, `--no-save` writes no file, and `--output DIRECTORY` replaces `RESULTS`.
//!
//! Options (`--help` lists them): `--solver NAME` (default `sqp`, sequential quadratic programming),
//! `--evaluation-budget N` (a row cap of each run; default no cap), `--performance-weight X` (100),
//! `--physical-feasibility-weight X` (1), and `--seed N` (4, the seed of the population, sampling, and Bayesian
//! solvers). `--diagnostics` keeps every response record and prints the record counts.
//!
//! Solver choice: every solver name of `PointSolver::from_name` is accepted, and the status and the check report
//! each run truthfully. The constrained and population methods respect the distance inequalities: `sqp`, `slp`,
//! `mma`, `augmented-lagrangian`, `pattern-search`, `covariance-matrix-adaptation`, `genetic-algorithm`,
//! `differential-evolution`, `particle-swarm`, `sampling`, and `bayesian`. A default `bayesian` run is long,
//! because each acquisition checks the distance constraints with true-model rows. The bound-only and unconstrained
//! methods ignore the inequalities, so their distance run returns a design at or near the origin: `trust-region`,
//! `limited-memory-bfgs`, `nelder-mead`, `steepest-descent`, `conjugate-gradient`, `quasi-newton`, and
//! `modified-newton`. A constrained method can also stop before the kinked score minimum at its iteration limit;
//! the status and the check table then report it.
//!
//! Theory: point optimization searches one design that minimizes `J(x)` subject to `g(x) <= 0` and the bounds.
//! For example, `minimize (x1 - 2)^2 + (x2 - 1)^2 subject to x1 + x2 <= 2` has the constrained minimum `(1.5, 0.5)`
//! with the objective 0.5, because the unconstrained minimum `(2, 1)` violates the constraint. The one requirement
//! `2 <= d <= 5` gives one deficit column, the larger of `(2 - d) / 3` and `(d - 5) / 3`, so inside the shell the
//! score is `-min(d - 2, 5 - d) / 3`: smallest at `d = 3.5`, with a kink there, so a gradient-based solver approaches
//! a nonsmooth minimum. The geometric score is invariant to a common positive weight, so the weight 100 changes
//! only the scores of bad designs. The check uses no tolerance: a returned design has no tolerance interval, so a
//! candidate on a limit can miss the exact check by rounding. Limits: iteration and evaluation limits bound the
//! work and do not establish global optimality. The same seed repeats a random solver. Native seeds do not
//! reproduce DesignOptPy (NumPy) draws.
//!
//! Measured with the default run (`sqp`) on one development computer: distance minimization returned the distance
//! 2 with the gap 4.24e-11 (status `converged`, 59 evaluations), so the exact requirement check reports it just outside
//! the inner sphere, and score minimization returned the distance 3.5 with the gap 2.7e-11 and the score -0.5
//! (164 evaluations). Other solvers with their default options (distance, then score run): `pattern-search` 2.000004
//! and 3.499999; `genetic-algorithm` 1.999999 and 3.5 within 1e-7; `sampling` 2.128 and 3.446 (status `max_evaluations`
//! after 481 rows each); `mma` 2.0000001, but its score run stops at its iteration limit after 7001 evaluations with
//! the distance 3.407; `trust-region` and `nelder-mead` return the origin for the distance run (status `infeasible`).
//!
//! The lesson that tutorial 06 taught before, steepest descent with a line search, is the binary `steepest_descent`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{
    DeficitConversionPolicy, DesignEvaluation, DesignOptError, MappingResponse, Result,
    format_general, measure_to_deficit,
};
use designopt_examples::run_results::{
    number, numbers, optional_count, optional_number, unavailable,
};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::style::{NEUTRAL_COLOR, item_color};
use designopt_plotting::{
    Camera3d, FieldLimits, PlotOptions, Point3d, Scene3d, SceneLegendEntry, SceneSymbol, SvgPlot,
    ellipsoid_scene, scene3d_svg,
};
use designopt_point::EvaluationBudget;
use designopt_point::workflow::{
    MappedOptimizationResult, MappedOptions, PerformanceScoreOptions, PerformanceScorers,
    PointSolver, QuantityMapper, QuantityMappers, QuantityOptions, ResponseRetention,
    SolverSelection, optimize_performance_score, optimize_quantities_of_interest,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, array};
use serde_json::{Value, json};

/// Half-width of the design space `[-6, 6]^3`.
const DESIGN_BOUND: f64 = 6.0;
/// Smallest good distance from the origin: the inner sphere.
const LOWER_LIMIT: f64 = 2.0;
/// Largest good distance from the origin: the outer sphere.
const UPPER_LIMIT: f64 = 5.0;
/// Starting design of both optimizations.
const INITIAL_DESIGN: [f64; 3] = [3.0, 1.0, 1.0];
/// Analytical answer of distance minimization: the inner radius.
const DISTANCE_REFERENCE: f64 = 2.0;
/// Analytical answer of score minimization: the balanced midpoint of the shell.
const SCORE_REFERENCE: f64 = 3.5;
/// Largest distance gap of the default `sqp` run that the analytic check accepts.
const SQP_GAP_TOLERANCE: f64 = 1e-4;

/// The solver names of `PointSolver::from_name`: first the constrained and population methods, then the
/// bound-only and unconstrained methods, which ignore the distance inequalities.
const SOLVER_NAMES: [&str; 18] = [
    "sqp",
    "slp",
    "mma",
    "augmented-lagrangian",
    "pattern-search",
    "covariance-matrix-adaptation",
    "genetic-algorithm",
    "differential-evolution",
    "particle-swarm",
    "sampling",
    "bayesian",
    "trust-region",
    "limited-memory-bfgs",
    "nelder-mead",
    "steepest-descent",
    "conjugate-gradient",
    "quasi-newton",
    "modified-newton",
];

/// The lesson settings after the command-line options.
#[derive(Clone, Debug)]
struct Settings {
    /// Solver name of both runs, one of [`SOLVER_NAMES`]. Default `sqp`.
    solver: String,
    /// Positive row cap of each run, or `None` for no cap. Default `None`.
    evaluation_budget: Option<usize>,
    /// Positive finite weight of the performance deficits in the score. Default 100.
    performance_weight: f64,
    /// Positive finite scale of the physical constraint residuals of the score run. Default 1.
    physical_feasibility_weight: f64,
    /// Seed of the population, sampling, and Bayesian solvers. Default 4.
    seed: u64,
}

/// Parse one value of a flag. Return an input error that names the flag when the value does not parse.
fn parse<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T> {
    value.parse().map_err(|_| {
        DesignOptError::InvalidInput(format!("{flag} cannot read the value {value:?}"))
    })
}

/// Parse a positive finite weight of a flag. Return an input error that names the flag otherwise.
fn weight(flag: &str, value: &str) -> Result<f64> {
    let weight: f64 = parse(flag, value)?;
    if !weight.is_finite() || weight <= 0.0 {
        return Err(DesignOptError::InvalidInput(format!(
            "{flag} must be positive and finite"
        )));
    }
    Ok(weight)
}

/// Read the options from the command line. The common options go to [`RunOptions`]. `--help` prints the options
/// and returns `None`. Return an input error for an unknown option, a missing value, an unknown solver name, or a
/// value outside its domain. Reading creates no file.
fn arguments() -> Result<Option<(Settings, RunOptions)>> {
    let mut settings = Settings {
        solver: "sqp".into(),
        evaluation_budget: None,
        performance_weight: 100.0,
        physical_feasibility_weight: 1.0,
        seed: 4,
    };
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: true,
        },
    );
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let mut inputs = std::env::args_os().skip(1);
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = flag.to_string_lossy().into_owned();
        if flag == "--help" || flag == "-h" {
            // The help text prints before a run starts, so no run folder records it.
            println!(
                "Tutorial 06: distance and performance-score minimization\n\n\
                 --solver NAME                     Point solver of both runs (default sqp)\n\
                 \x20                                 constrained and population: {}\n\
                 \x20                                 bound-only and unconstrained: {}\n\
                 --evaluation-budget N             Row cap of each run (default no cap)\n\
                 --performance-weight X            Weight of the performance deficits (default 100)\n\
                 --physical-feasibility-weight X   Scale of the physical residuals (default 1)\n\
                 --seed N                          Seed of the population, sampling, and Bayesian solvers (default 4)\n\
                 --diagnostics                     Keep every response record and print the record counts\n\
                 --no-show                         Save the run folder, but do not open the figure index\n\
                 --no-save                         Write no file\n\
                 --output DIRECTORY                Create the run folder below DIRECTORY instead of RESULTS",
                SOLVER_NAMES[..11].join(", "),
                SOLVER_NAMES[11..].join(", ")
            );
            return Ok(None);
        }
        let value = inputs
            .next()
            .map(|value| value.to_string_lossy().into_owned())
            .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?;
        match flag.as_str() {
            "--solver" => {
                if !SOLVER_NAMES.contains(&value.as_str()) {
                    return Err(DesignOptError::InvalidInput(format!(
                        "--solver must be one of: {}",
                        SOLVER_NAMES.join(", ")
                    )));
                }
                settings.solver = value;
            }
            "--evaluation-budget" => {
                let budget: usize = parse(&flag, &value)?;
                if budget == 0 {
                    return Err(DesignOptError::InvalidInput(
                        "--evaluation-budget must be at least 1".into(),
                    ));
                }
                settings.evaluation_budget = Some(budget);
            }
            "--performance-weight" => settings.performance_weight = weight(&flag, &value)?,
            "--physical-feasibility-weight" => {
                settings.physical_feasibility_weight = weight(&flag, &value)?;
            }
            "--seed" => settings.seed = parse(&flag, &value)?,
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; use --help to list the options"
                )));
            }
        }
    }
    Ok(Some((settings, run)))
}

/// Return the distance of one design from the origin: the square root of the left-to-right sum of squares.
///
/// Input: the coordinates of one design. Output: the distance, nonnegative, or `+inf` when the sum of squares
/// overflows. The mapping, the evaluator, and [`check_distance`] use this one calculation, so the check and the
/// solvers see one value, as in the DesignOptPy lesson (`numpy.linalg.norm`).
fn row_distance(design: ArrayView1<'_, f64>) -> f64 {
    design
        .iter()
        .fold(0.0, |sum, value| sum + value * value)
        .sqrt()
}

/// Return the distance of each design from the origin, the system function of the lesson.
/// Input: finite designs, one per row. Output: one column of distances, the single performance measure.
fn distance_from_center(designs: ArrayView2<'_, f64>) -> Array2<f64> {
    Array2::from_shape_fn((designs.nrows(), 1), |(row, _)| {
        row_distance(designs.row(row))
    })
}

/// The independent check of one returned candidate against its analytical reference distance.
#[derive(Clone, Copy, Debug, PartialEq)]
struct DistanceCheck {
    /// Distance of the candidate from the origin, nonnegative.
    distance: f64,
    /// True when every coordinate lies in `[-6, 6]` (inclusive).
    is_within_bounds: bool,
    /// True when `2 <= distance <= 5` holds exactly, without a tolerance.
    requirements_satisfied: bool,
    /// Analytical answer: 2 for distance minimization, 3.5 for score minimization.
    reference_distance: f64,
    /// `|distance - reference_distance|`, nonnegative.
    distance_gap: f64,
}

/// Measure the distance of a candidate and compare it with an analytical reference.
///
/// Inputs: a finite design of three coordinates and the reference distance. Output: the distance, the inclusive
/// bounds check, the exact requirement check `2 <= distance <= 5` without a tolerance, the reference, and the gap.
///
/// The distance is the square root of the left-to-right sum of squares ([`row_distance`]). The sum overflows to
/// infinity for coordinates above about `1e154`. Only then the check uses `x1.hypot(x2).hypot(x3)`, which scales
/// the coordinates before it squares them, so a finite design with a representable distance gets a finite
/// distance. The two calculations can differ in the last bit, and at a limit that bit decides the requirement
/// flag: `[-4.838667046891125, -1.002488839492492, -0.7630971995905388]` has the sum-of-squares distance 5.0, which
/// satisfies the requirement, and the scaled distance 5.000000000000001, which does not. The check therefore keeps
/// the sum of squares for every design whose sum does not overflow, as the DesignOptPy lesson does.
///
/// Errors: `InvalidInput("design must be a finite three-coordinate design")`, and
/// `Numerical("the distance of design exceeds the float64 range")` when the scaled distance overflows too
/// (coordinates of about `1.8e308` or more).
fn check_distance(design: ArrayView1<'_, f64>, reference_distance: f64) -> Result<DistanceCheck> {
    if design.len() != 3 || !design.iter().all(|value| value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "design must be a finite three-coordinate design".into(),
        ));
    }
    let mut distance = row_distance(design);
    if distance.is_infinite() {
        // The finite coordinates make only an overflowing sum of squares infinite.
        distance = design[0].hypot(design[1]).hypot(design[2]);
        if !distance.is_finite() {
            return Err(DesignOptError::Numerical(
                "the distance of design exceeds the float64 range".into(),
            ));
        }
    }
    Ok(DistanceCheck {
        distance,
        is_within_bounds: design
            .iter()
            .all(|value| (-DESIGN_BOUND..=DESIGN_BOUND).contains(value)),
        requirements_satisfied: (LOWER_LIMIT..=UPPER_LIMIT).contains(&distance),
        reference_distance,
        distance_gap: (distance - reference_distance).abs(),
    })
}

/// Return one optimization result as an object of the `results` part of `Results.json`.
///
/// Input: the result of one run. Output: the keys of DesignOptPy: `design` (floats), `status` (the status text),
/// `success` (Boolean), `feasible` (Boolean, or the unavailable tag when the solver reports none), `objective` (a
/// float, or the unavailable tag when no design was evaluated or the objective is NaN), `evaluations` (the counted
/// model rows), and `iterations` (integers).
fn optimization_record(result: &MappedOptimizationResult) -> Value {
    let solve = &result.optimization;
    json!({
        "design": numbers(result.design.iter().copied()),
        "status": solve.status.as_str(),
        "success": solve.success,
        "feasible": solve.feasible.map_or_else(unavailable, Value::from),
        "objective": optional_number(result.objective.filter(|value| !value.is_nan())),
        "evaluations": result.number_of_evaluations,
        "iterations": solve.n_iterations,
    })
}

/// Return one independent check as an object of the `results` part of `Results.json`: `distance`,
/// `is_within_bounds`, `requirements_satisfied`, `reference_distance`, and `distance_gap`, the keys of DesignOptPy.
fn check_record(check: &DistanceCheck) -> Value {
    json!({
        "distance": number(check.distance),
        "is_within_bounds": check.is_within_bounds,
        "requirements_satisfied": check.requirements_satisfied,
        "reference_distance": number(check.reference_distance),
        "distance_gap": number(check.distance_gap),
    })
}

/// Return `yes`, `no`, or `unavailable` for a printed flag. The words avoid the different Boolean spellings of
/// the two languages.
fn yes_no(value: Option<bool>) -> &'static str {
    match value {
        Some(true) => "yes",
        Some(false) => "no",
        None => "unavailable",
    }
}

/// Return the solver of `name` with the lesson seed in the population, sampling, and Bayesian variants, so a
/// random solver repeats its results with the seed. The other variants keep their default options.
/// Error: an input error for a name that `PointSolver::from_name` does not know.
fn seeded_solver(name: &str, seed: u64) -> Result<PointSolver> {
    let mut solver = PointSolver::from_name(name).ok_or_else(|| {
        DesignOptError::InvalidInput(format!(
            "--solver must be one of: {}",
            SOLVER_NAMES.join(", ")
        ))
    })?;
    match &mut solver {
        PointSolver::DifferentialEvolution(population) => population.seed = seed,
        PointSolver::ParticleSwarm(population) => population.seed = seed,
        PointSolver::GeneticAlgorithm(population) => population.seed = seed,
        PointSolver::CovarianceMatrixAdaptation(population) => population.seed = seed,
        PointSolver::Sampling(sampling) => sampling.seed = seed,
        PointSolver::Bayesian(bayesian) => bayesian.seed = seed,
        _ => {}
    }
    Ok(solver)
}

/// Draw the two limit spheres, the initial design, and both returned candidates in one 3-D scene.
///
/// Inputs: the returned candidates of distance and score minimization. Output: the scene with the spheres
/// `r = 5` and `r = 2` as translucent neutral surfaces (opacity 0.3), the initial design as a neutral point, the
/// distance candidate in `item_color(0)` (blue), and the score candidate in `item_color(3)` (purple), on axes that
/// span `[-6, 6]`. The spheres are requirement limits and the initial design a reference, so they are neutral; the
/// candidates have item colors without a good or bad meaning. The initial marker is larger than the candidate
/// markers, so it stays visible behind a candidate. Errors: the input errors of the scene builders.
fn candidates_figure(
    distance_design: ArrayView1<'_, f64>,
    score_design: ArrayView1<'_, f64>,
) -> Result<SvgPlot> {
    let mut scene = Scene3d {
        axis_limits: Some([[-DESIGN_BOUND, DESIGN_BOUND]; 3]),
        ..Default::default()
    };
    for (radius, label) in [
        (UPPER_LIMIT, "boundary r = 5 (good: distance <= 5)"),
        (LOWER_LIMIT, "boundary r = 2 (good: distance >= 2)"),
    ] {
        let sphere = ellipsoid_scene(
            [0.0; 3],
            [[radius, 0.0, 0.0], [0.0, radius, 0.0], [0.0, 0.0, radius]],
            24,
            48,
            &FieldLimits::default(),
        )?;
        scene
            .triangles
            .extend(sphere.triangles.into_iter().map(|mut triangle| {
                triangle.color = NEUTRAL_COLOR;
                triangle.opacity = 0.3;
                triangle
            }));
        scene.legend.push(SceneLegendEntry {
            label: label.into(),
            color: NEUTRAL_COLOR,
            symbol: SceneSymbol::Surface,
        });
    }
    // The score candidate lies on the ray from the origin through the initial design, a little farther out, so it
    // can cover the initial design. The larger initial marker stays visible as a ring around a candidate.
    for (design, color, label, radius) in [
        (
            ArrayView1::from(&INITIAL_DESIGN[..]),
            NEUTRAL_COLOR,
            "initial design",
            8.0,
        ),
        (
            distance_design,
            item_color(0),
            "returned candidate (distance)",
            5.5,
        ),
        (
            score_design,
            item_color(3),
            "returned candidate (score)",
            5.5,
        ),
    ] {
        scene.points.push(Point3d {
            position: [design[0], design[1], design[2]],
            color,
            radius,
        });
        scene.legend.push(SceneLegendEntry {
            label: label.into(),
            color,
            symbol: SceneSymbol::Point,
        });
    }
    scene3d_svg(
        &scene,
        &Camera3d {
            axis_labels: ["x1".into(), "x2".into(), "x3".into()],
            ..Default::default()
        },
        &PlotOptions {
            width: 760,
            height: 680,
            ..Default::default()
        },
    )
}

/// Minimize the distance and the performance score with one solver, check both candidates, and draw them.
///
/// Reference: distance minimization reaches the inner radius 2 and score minimization the midpoint 3.5 with the
/// score -0.5. The run fails with an error when the default `sqp` without an evaluation budget leaves either
/// distance more than `1e-4` from its reference; other solvers and budgets only print their gaps, because their
/// status and the check report them truthfully.
fn main() -> Result<()> {
    let Some((settings, mut run)) = arguments()? else {
        return Ok(());
    };
    let solver = seeded_solver(&settings.solver, settings.seed)?;
    // The DesignOptPy lesson displays INFO records, so the optimization records appear live here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let started = Instant::now();
    let initial = Array2::from_shape_vec((1, 3), INITIAL_DESIGN.to_vec())
        .map_err(|error| DesignOptError::Numerical(error.to_string()))?;
    let lower = Array1::from_elem(3, -DESIGN_BOUND);
    let upper = Array1::from_elem(3, DESIGN_BOUND);
    // Each run gets its own budget, so the first run cannot use up the second. No option keeps the unlimited
    // default budget.
    let mapped = MappedOptions {
        evaluation_budget: EvaluationBudget {
            total: settings.evaluation_budget,
        },
        response_retention: if out.diagnostics() {
            ResponseRetention::All
        } else {
            ResponseRetention::Metrics
        },
        ..Default::default()
    };

    // Optimization 1: the distance is the objective, and the shell limits are the inequality residuals
    // `[d - 5, 2 - d] <= 0`. The mapping returns the distance as its one performance measure and no physical
    // feasibility measure.
    let mut mapping = |designs: ArrayView2<'_, f64>| -> Result<MappingResponse> {
        MappingResponse::new(
            distance_from_center(designs),
            Array2::zeros((designs.nrows(), 0)),
        )
    };
    let mut objective = |performance: ArrayView2<'_, f64>,
                         _physical: ArrayView2<'_, f64>|
     -> Result<Array2<f64>> { Ok(performance.to_owned()) };
    let mut limits =
        |performance: ArrayView2<'_, f64>, _physical: ArrayView2<'_, f64>| -> Result<Array2<f64>> {
            Ok(Array2::from_shape_fn(
                (performance.nrows(), 2),
                |(row, column)| {
                    let distance = performance[[row, 0]];
                    if column == 0 {
                        distance - UPPER_LIMIT
                    } else {
                        LOWER_LIMIT - distance
                    }
                },
            ))
        };
    let distance = {
        let objective: &mut QuantityMapper<'_> = &mut objective;
        let limits: &mut QuantityMapper<'_> = &mut limits;
        optimize_quantities_of_interest(
            &mut mapping,
            initial.view(),
            lower.view(),
            upper.view(),
            &mut QuantityMappers {
                objective,
                inequality: Some(limits),
                equality: None,
                combined: None,
            },
            SolverSelection::Native(&solver),
            &QuantityOptions {
                mapped: mapped.clone(),
                ..Default::default()
            },
        )?
    };
    // Optimization 2: the evaluator converts the distance into the deficit of 2 <= d <= 5 (normalization factor
    // 3), and the default scores rank the designs. Every variable varies.
    let conversion = DeficitConversionPolicy {
        lower_limit: Some(array![LOWER_LIMIT]),
        upper_limit: Some(array![UPPER_LIMIT]),
        ..Default::default()
    };
    let mut evaluator = |designs: ArrayView2<'_, f64>| -> Result<DesignEvaluation> {
        let (performance_deficit, _) =
            measure_to_deficit(distance_from_center(designs).view(), &conversion)?;
        DesignEvaluation::new(performance_deficit, Array2::zeros((designs.nrows(), 0)))
    };
    let score = optimize_performance_score(
        &mut evaluator,
        initial.view(),
        lower.view(),
        upper.view(),
        SolverSelection::Native(&solver),
        &PerformanceScoreOptions {
            performance_weight: array![settings.performance_weight],
            physical_feasibility_weight: array![settings.physical_feasibility_weight],
            mapped: MappedOptions {
                fixed_variables: Some(vec![false; 3]),
                ..mapped
            },
            ..Default::default()
        },
        PerformanceScorers::default(),
    )?;
    let runs: [(&str, &MappedOptimizationResult); 2] = [
        ("Distance minimization", &distance),
        ("Score minimization", &score),
    ];
    for (label, result) in runs {
        let solve = &result.optimization;
        say!(
            out,
            "{label}: solver {}, status {}, success {}, feasible {}, objective {}, {} evaluations, {} iterations",
            settings.solver,
            solve.status.as_str(),
            yes_no(Some(solve.success)),
            yes_no(solve.feasible),
            result.objective.map_or_else(
                || "unavailable".to_string(),
                |value| format_general(value, 6)
            ),
            result.number_of_evaluations,
            solve.n_iterations
        );
        if out.diagnostics() {
            say!(
                out,
                "{label}: {} retained response records (truncated: {}), {} solver iterations",
                result.evaluations.len(),
                yes_no(Some(result.responses_truncated)),
                solve.n_iterations
            );
        }
    }

    // Independent checks of the returned candidates.
    let distance_check = check_distance(distance.design.view(), DISTANCE_REFERENCE)?;
    let score_check = check_distance(score.design.view(), SCORE_REFERENCE)?;
    say!(out, "Comparison with the analytical reference distances");
    say!(
        out,
        "  {:<22} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "Candidate",
        "Distance",
        "Reference",
        "Gap",
        "In bounds",
        "Satisfied"
    );
    for (label, check) in [
        ("Distance minimization", &distance_check),
        ("Score minimization", &score_check),
    ] {
        say!(
            out,
            "  {label:<22} {:>10.6} {:>10.6} {:>10} {:>10} {:>10}",
            check.distance,
            check.reference_distance,
            format_general(check.distance_gap, 3),
            yes_no(Some(check.is_within_bounds)),
            yes_no(Some(check.requirements_satisfied))
        );
    }
    say!(
        out,
        "  Satisfied is the exact check 2 <= distance <= 5 without a tolerance; a candidate on a limit can miss it by rounding."
    );
    // The analytic check of the default solver. The score has a kink at its minimum, and the default sqp still
    // reaches it; other solvers and budgets only print their gaps.
    if settings.solver == "sqp"
        && settings.evaluation_budget.is_none()
        && (distance_check.distance_gap > SQP_GAP_TOLERANCE
            || score_check.distance_gap > SQP_GAP_TOLERANCE)
    {
        return Err(DesignOptError::Numerical(format!(
            "sqp left a distance gap above {}: {} (distance) and {} (score); inspect the printed status",
            format_general(SQP_GAP_TOLERANCE, 6),
            format_general(distance_check.distance_gap, 6),
            format_general(score_check.distance_gap, 6)
        )));
    }

    if out.folder().is_some() {
        out.write_svg(
            "candidates.svg",
            &candidates_figure(distance.design.view(), score.design.view())?,
        )?;
    }
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );
    // The results file of a saved run. The solver options have no JSON form, so the file records the solver name
    // and the seed.
    if out.folder().is_some() {
        out.write_results(
            json!({
                "solver": settings.solver,
                "evaluation_budget": optional_count(settings.evaluation_budget),
                "performance_weight": number(settings.performance_weight),
                "physical_feasibility_weight": number(settings.physical_feasibility_weight),
                "seed": settings.seed,
            }),
            json!({
                "distance": optimization_record(&distance),
                "score": optimization_record(&score),
                "distance_check": check_record(&distance_check),
                "score_check": check_record(&score_check),
            }),
        )?;
    }
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The design `[-4.838667046891125, -1.002488839492492, -0.7630971995905388]` has the sum-of-squares distance
    /// 5.0 exactly, so it satisfies the outer limit `d <= 5`.
    ///
    /// Regression: a scaled distance for every design (`hypot`, 5.000000000000001 here) changes the requirement
    /// flag of a design on a limit.
    #[test]
    fn distance_check_keeps_the_sum_of_squares_flag_at_the_outer_limit() {
        let design = array![-4.838667046891125, -1.002488839492492, -0.7630971995905388];
        let check = check_distance(design.view(), 5.0).unwrap();
        assert_eq!(check.distance, 5.0);
        assert!(check.requirements_satisfied);
        assert_eq!(check.distance_gap, 0.0);
    }

    /// `[1e200, 0, 0]` overflows the sum of squares, so the check takes the scaled path: the distance and the gap
    /// to the reference 2 are `1e200` exactly, and the requirement fails. `[1.7e308, 1.7e308, 0]` has no
    /// representable distance, so the check returns a numerical error.
    ///
    /// Regression: an overflowing sum of squares reported as an infinite distance.
    #[test]
    fn distance_check_measures_large_coordinates_without_overflow() {
        let check = check_distance(array![1e200, 0.0, 0.0].view(), 2.0).unwrap();
        assert_eq!(check.distance, 1e200);
        assert_eq!(check.distance_gap, 1e200);
        assert!(!check.requirements_satisfied);
        assert!(!check.is_within_bounds);
        assert!(matches!(
            check_distance(array![1.7e308, 1.7e308, 0.0].view(), 2.0),
            Err(DesignOptError::Numerical(_))
        ));
    }
}
