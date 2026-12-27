//! Compare three population searches on the Himmelblau function with its four minima.
//! From `designoptrs`: `cargo run -p designopt-examples --bin point_population_search`.
//! A plain run saves its console lines, `search_paths.svg`, `objective_error.svg`, and `Results.json`
//! (the settings and one checked run per method) below `RESULTS`, then opens the figure index. Add `--no-show`
//! to keep the viewer closed, or `--no-save` to write no file.
//! The path figure compares the best designs on the objective contours.
//! Each detail panel scales the axes independently. Use the overview to compare distances and angles.
//! The start is the best initial member.
//! Arrows show the direction of long steps. The final marker shows the returned design.
//!
//! Problem: minimize the Himmelblau function `f(x) = (x1^2 + x2 - 11)^2 + (x1 + x2^2 - 7)^2` on the box
//! `[-4, 4]^2`. The initial design `[-3, 0]` is placed in the first population of each search. The
//! function has four minima with `f = 0`: `[3, 2]`, `[-2.805118, 3.131313]`, `[-3.779310, -3.283186]`,
//! and `[3.584428, -1.848127]`. The smallest distance between two minima is about 3.89, so each well has
//! a radius of more than 1.9.
//!
//! Methods, in the order of the run:
//!
//! - The genetic algorithm selects parents by fitness, recombines them (crossover), changes coordinates
//!   at random (mutation), and keeps the better designs. Lesson settings: 40 members, mutation rate 0.3,
//!   crossover rate 0.8.
//! - Differential evolution builds each trial from a donor `x_r1 + F (x_r2 - x_r3)` of three other
//!   members, mixes it with its target coordinate by coordinate (binomial recombination), and keeps the
//!   trial only when it is better. Lesson settings: 10 members, mutation factor `F = 0.85`, crossover
//!   probability 0.52.
//! - Particle swarm optimization moves each particle with a velocity that combines its previous
//!   velocity (inertia `w`), a pull toward its own best position (cognitive coefficient `c1`), and a pull
//!   toward the best position of the swarm (social coefficient `c2`). Lesson settings: 10 particles, the
//!   Clerc-Kennedy constriction values `w = 0.7298` and `c1 = c2 = 1.49618`, and a velocity limit of
//!   0.125 of the box width (1 design unit). The library clips each velocity coordinate to this limit and
//!   each position to the box.
//!
//! Theory:
//!
//! 1. The function has four minima of equal value.
//! 2. A population samples the whole box and can move between wells. It uses objective values only, no
//!    derivatives.
//! 3. The random draws decide the well that a search ends in, so one seed shows one outcome. Each search
//!    creates its own `ChaCha8Rng` from the same seed, so its result does not depend on the order of the
//!    searches.
//! 4. The work per iteration is at most the population size (40, 10, and 10). The genetic algorithm
//!    evaluates only new proposals and reuses exact copies, so equal iteration limits are not equal
//!    work; the lesson prints the objective rows of each search.
//! 5. The mutation rate, the constriction values, and the velocity limit illustrate the mechanisms. They
//!    were not tuned. The velocity limit bounds each jump between wells.
//! 6. Swarm stability. With the random attraction `phi = c1 R1 + c2 R2` for uniform draws `R1, R2` in
//!    `[0, 1]`, `E(phi) = (c1 + c2) / 2` and `Var(phi) = (c1^2 + c2^2) / 12`. Hold the personal best `p`
//!    and the swarm best `g` fixed and ignore the clipping (the stagnation assumption). For a fixed center
//!    `a`, the offset `y = x - a` follows `y[t+1] = (1 + w - phi[t]) y[t] - w y[t-1] + c1 R1 (p - a) +
//!    c2 R2 (g - a)`. The last term is a random forcing: only `p = g` lets the center `a = p` remove it,
//!    and the weighted attractor `a = (c1 p + c2 g) / (c1 + c2)` gives it a zero mean. The forcing does
//!    not change the eigenvalues of the moment recursions, so the same tests hold with it; the settled
//!    spread is then positive. The mean and the spread of a particle settle at one fixed point from every
//!    start exactly when `(1 + w)(1 - w^2) > (1 + w) Var(phi) + (1 - w)(1 + w - E(phi))^2` (order-2
//!    stability, Poli 2009). When the strict inequality fails, contraction is not guaranteed; the
//!    equality case `c1 = c2 = 0` leaves each particle at rest where it starts. For `c1 = c2 = c` the
//!    test reduces to `c < 12 (1 - w^2) / (7 - 5 w)`. The defaults satisfy it (`0.81 > 0.66`).
//!    `w = 0.95, c1 = 0.9, c2 = 1.9` violates it (`0.19 < 0.73`), so the spread stays large and only the
//!    velocity limit and the box bound the motion. `swarm_order_two_terms` of
//!    `designopt_examples::point_lessons` computes both sides; the lesson prints them before the swarm
//!    runs.
//!
//! Each run is checked with the shared lesson check: the original function is evaluated again at the
//! returned design, and the design is compared with the nearest of the four minima. The lesson prints the
//! problem, the swarm stability line, one table row per method, the objective rows of each search, and
//! the elapsed time. The wells that the searches reach are random outcomes, not checks; the lesson
//! returns an error only when a returned design lies outside the box.
//!
//! Options (each checked before the run folder opens): `--initial-design X1,X2` (two finite values in
//! `[-4, 4]^2`, default `-3,0`), `--seed N` (a nonnegative integer, default 4), `--max-iterations N` (a
//! positive integer, default 30), and for the swarm only `--inertia W`, `--cognitive C1`, `--social C2`
//! (finite and nonnegative; `C1` and `C2` at most `1e150`, so that the stability test can square them),
//! and `--velocity-bound FRACTION` (finite and positive, a fraction of the box width, default 0.125; the
//! library default is 0.2). The population sizes and the genetic and differential-evolution rates are
//! the named constants below. Experiments: `-- --seed 7` draws other numbers;
//! `-- --inertia 0.95 --cognitive 0.9 --social 1.9` runs the unstable swarm; `-- --velocity-bound 0.2`
//! uses the library velocity limit. `--help` lists the options.
//!
//! Limits: a finite iteration limit can stop a search before the minimum; one seed shows one outcome and
//! does not rank the methods in general. "Feasible" in this lesson refers to the bounds of the
//! optimization problem only.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::time::Instant;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::point_lessons::{
    PointLesson, PointLessonResult, PointRun, lesson_table_lines, point_run_record,
    population_lesson_figures, summarize_point_result, swarm_order_two_terms,
};
use designopt_examples::run_results::{self, matrix, numbers};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::style::{
    FigureColumn, FigureShape, MarkerShape, NEUTRAL_COLOR, darker_color, is_light_color, item_color,
};
use designopt_plotting::{
    AxesOptions, FigureOptions, LinePattern, OverlayGeometry, OverlayLayer, OverlayOptions,
    SvgPlot, overlay_svg, svg_grid_with_title,
};
use designopt_point::population::{
    DifferentialEvolutionOptions, GeneticAlgorithmOptions, ParticleSwarmOptions, PopulationOptions,
    VelocityBounds, differential_evolution, genetic_algorithm, particle_swarm,
};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::{Value, json};

/// Finite, nonnegative tolerance of the independent check, in design units of the bounds.
const FEASIBILITY_TOLERANCE: f64 = 1e-6;
/// Population size of the genetic algorithm.
const GENETIC_ALGORITHM_POPULATION_SIZE: usize = 40;
/// Genetic-algorithm mutation rate in `[0, 1]`.
const MUTATION_RATE: f64 = 0.3;
/// Genetic-algorithm crossover rate in `[0, 1]`.
const CROSSOVER_RATE: f64 = 0.8;
/// Population size of differential evolution, at least 4 (the target and three other members).
const DIFFERENTIAL_EVOLUTION_POPULATION_SIZE: usize = 10;
/// Differential-evolution mutation factor `F` in `(0, 2]`.
const MUTATION_FACTOR: f64 = 0.85;
/// Differential-evolution crossover probability in `[0, 1]`.
const CROSSOVER_PROBABILITY: f64 = 0.52;
/// Number of particles of the swarm.
const PARTICLE_SWARM_POPULATION_SIZE: usize = 10;

/// The four minima of the Himmelblau function, each with the value zero. Newton iteration on the
/// gradient gives the three irrational minima to full float64 precision.
const HIMMELBLAU_MINIMA: [[f64; 2]; 4] = [
    [3.0, 2.0],
    [-2.805_118_086_952_745, 3.131_312_518_250_573],
    [-3.779_310_253_377_747, -3.283_185_991_286_169_6],
    [3.584_428_340_330_491_7, -1.848_126_526_964_403_4],
];

/// Return the Himmelblau function `(x1^2 + x2 - 11)^2 + (x1 + x2^2 - 7)^2` at one design.
/// It is nonnegative, with four global minima of value zero.
fn himmelblau(x: ArrayView1<'_, f64>) -> Result<f64> {
    let (first, second) = (x[0] * x[0] + x[1] - 11.0, x[0] + x[1] * x[1] - 7.0);
    Ok(first * first + second * second)
}

/// The command settings of the lesson.
struct Settings {
    /// Design placed in the first population of every search, inside `[-4, 4]^2`.
    initial_design: [f64; 2],
    /// Seed of the private `ChaCha8Rng` of each search.
    seed: u64,
    /// Positive generation limit of every search.
    max_iterations: usize,
    /// Inertia, cognitive, social, and velocity-bound settings of the swarm.
    swarm: ParticleSwarmOptions,
}

/// Read one number option: a finite value accepted by `domain`.
///
/// Inputs: the option name for the message, its text, the domain test, and the domain text.
/// Output: the value. Errors: an input error that names the option and its domain.
fn number(flag: &str, text: &str, domain: impl Fn(f64) -> bool, rule: &str) -> Result<f64> {
    text.parse::<f64>()
        .ok()
        .filter(|value| value.is_finite() && domain(*value))
        .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires {rule}, not {text}")))
}

/// Usage text of `--help`: the first sentence of the file header and the lesson options with their defaults.
const HELP_USAGE: &str = "Compare three population searches on the Himmelblau function with its four minima.\n\n\
    --initial-design X1,X2        Design in the first population, two finite values in [-4, 4]^2 (default -3,0)\n\
    --seed N                      Seed of every search, a nonnegative integer (default 4)\n\
    --max-iterations N            Generation limit of every search, positive (default 30)\n\
    --inertia W                   Swarm inertia, finite and nonnegative (default 0.7298)\n\
    --cognitive C1                Swarm cognitive coefficient, finite, nonnegative, at most 1e150 (default 1.49618)\n\
    --social C2                   Swarm social coefficient, finite, nonnegative, at most 1e150 (default 1.49618)\n\
    --velocity-bound FRACTION     Swarm velocity limit as a fraction of the box width, positive (default 0.125)";

/// Read the command words `arguments` (the process arguments without the program name).
///
/// The run options go to the returned [`RunOptions`]; the lesson options of the file header set the settings. Output:
/// the run options (no folder yet) and the checked settings; `None` after `--help` or `-h`, which prints the options
/// and starts no run. Errors: an input error for an unknown option, a missing value, or a value outside its domain.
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
        initial_design: [-3.0, 0.0],
        seed: 4,
        max_iterations: 30,
        swarm: ParticleSwarmOptions {
            inertia: 0.7298,
            cognitive: 1.49618,
            social: 1.49618,
            velocity_bounds: VelocityBounds::Magnitude(0.125),
            ..Default::default()
        },
    };
    let nonnegative = |value: f64| value >= 0.0;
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
        let integer = |minimum: u64| {
            text.parse::<u64>()
                .ok()
                .filter(|n| *n >= minimum)
                .ok_or_else(|| {
                    DesignOptError::InvalidInput(format!(
                        "{flag} requires an integer of at least {minimum}, not {text}"
                    ))
                })
        };
        let rule = "a finite nonnegative number";
        match flag.as_str() {
            "--initial-design" => {
                let design: Vec<f64> = text
                    .split(',')
                    .map(|part| part.trim().parse::<f64>())
                    .collect::<std::result::Result<_, _>>()
                    .unwrap_or_default();
                settings.initial_design = match design.as_slice() {
                    &[x1, x2] if [x1, x2].iter().all(|v| v.is_finite() && v.abs() <= 4.0) => {
                        [x1, x2]
                    }
                    _ => {
                        return Err(DesignOptError::InvalidInput(format!(
                            "--initial-design must hold two finite values inside [-4, 4]^2, not {text}"
                        )));
                    }
                };
            }
            "--seed" => settings.seed = integer(0)?,
            "--max-iterations" => {
                settings.max_iterations = usize::try_from(integer(1)?)
                    .map_err(|_| DesignOptError::InvalidInput(format!("{flag} is too large")))?;
            }
            "--inertia" => settings.swarm.inertia = number(&flag, &text, nonnegative, rule)?,
            "--cognitive" => settings.swarm.cognitive = number(&flag, &text, nonnegative, rule)?,
            "--social" => settings.swarm.social = number(&flag, &text, nonnegative, rule)?,
            "--velocity-bound" => {
                settings.swarm.velocity_bounds = VelocityBounds::Magnitude(number(
                    &flag,
                    &text,
                    |value| value > 0.0,
                    "a finite positive fraction of the box width",
                )?);
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; the lesson options are --initial-design, --seed, --max-iterations, --inertia, --cognitive, --social, and --velocity-bound, and the run options are {}",
                    run.accepted_options()
                )));
            }
        }
    }
    Ok(Some((run, settings)))
}

/// Draw one path at its own scale so a second method cannot cover it.
fn path_detail(run: &PointRun, index: usize) -> Result<SvgPlot> {
    let color = item_color(index);
    let stroke = if is_light_color(color) {
        darker_color(color, 0.65)
    } else {
        color
    };
    let path: Vec<_> = run
        .trajectory
        .points
        .rows()
        .into_iter()
        .map(|row| [row[0], row[1]])
        .collect();
    let returned = [run.point[0], run.point[1]];
    // A long step in one coordinate can hide nearly all motion in the other.
    let mut lower = returned;
    let mut upper = returned;
    for point in &path {
        for i in 0..2 {
            lower[i] = lower[i].min(point[i]);
            upper[i] = upper[i].max(point[i]);
        }
    }
    let span = [0, 1].map(|i| (upper[i] - lower[i]).max(0.01));
    let limits = |i: usize| {
        let center = 0.5 * (lower[i] + upper[i]);
        Some((center - 0.6 * span[i], center + 0.6 * span[i]))
    };
    let mut layers = vec![OverlayLayer {
        color: stroke,
        label: String::new(),
        geometry: OverlayGeometry::Polyline {
            points: path.clone(),
            pattern: LinePattern::Solid,
            line_width: 2.0,
        },
    }];
    // Try alternate positions when two steps retrace the same route.
    let start = path[0];
    let mut occupied = vec![start, returned];
    for step in path.windows(2) {
        let [x, y] = step[0];
        let (dx, dy) = (step[1][0] - x, step[1][1] - y);
        let length = (dx / span[0]).hypot(dy / span[1]);
        if length < 0.15 {
            continue;
        }
        for fraction in [0.6, 0.35, 0.75] {
            let (cx, cy) = (x + fraction * dx, y + fraction * dy);
            if occupied
                .iter()
                .any(|[a, b]| ((cx - a) / span[0]).hypot((cy - b) / span[1]) < 0.065)
            {
                continue;
            }
            occupied.push([cx, cy]);
            let (ux, uy) = (0.035 * dx / span[0] / length, 0.035 * dy / span[1] / length);
            let tip = |along: f64, across: f64| {
                [
                    cx + span[0] * (along * ux - across * uy),
                    cy + span[1] * (along * uy + across * ux),
                ]
            };
            layers.push(OverlayLayer {
                color: stroke,
                label: String::new(),
                geometry: OverlayGeometry::Polygon {
                    vertices: vec![tip(0.5, 0.0), tip(-0.5, 0.4), tip(-0.5, -0.4)],
                    fill_opacity: 1.0,
                    outline: None,
                    line_width: 1.0,
                },
            });
            break;
        }
    }
    for (points, label, shape, size, color) in [
        (path, "", MarkerShape::Dot, 10.0, stroke),
        (vec![start], "start", MarkerShape::Square, 13.0, color),
        (vec![returned], "", MarkerShape::Diamond, 11.0, [255; 3]),
        (
            vec![returned],
            "final design",
            MarkerShape::Diamond,
            8.0,
            NEUTRAL_COLOR,
        ),
    ] {
        layers.push(OverlayLayer {
            color,
            label: label.into(),
            geometry: OverlayGeometry::Markers {
                points,
                shape,
                size,
            },
        });
    }
    overlay_svg(
        &layers,
        &OverlayOptions::default(),
        &FigureOptions {
            title: run.method.clone(),
            ..FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full)
        },
        &AxesOptions {
            x_label: "$x_{1}$".into(),
            y_label: "$x_{2}$".into(),
            x_limits: limits(0),
            y_limits: limits(1),
            equal_aspect: Some(false),
            ..AxesOptions::default()
        },
    )
}

/// Run three population searches on the Himmelblau function and compare their checked results.
///
/// The wells that the searches reach are random outcomes. The lesson returns a numerical error only
/// when a returned design lies outside the box.
fn main() -> Result<()> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let Some((run, settings)) = parse_arguments(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    let population = |population_size: usize| PopulationOptions {
        population_size,
        max_iterations: settings.max_iterations,
        ..Default::default()
    };
    let genetic_options = GeneticAlgorithmOptions {
        population: population(GENETIC_ALGORITHM_POPULATION_SIZE),
        mutation_rate: MUTATION_RATE,
        crossover_rate: CROSSOVER_RATE,
        ..Default::default()
    };
    let evolution_options = DifferentialEvolutionOptions {
        population: population(DIFFERENTIAL_EVOLUTION_POPULATION_SIZE),
        mutation_factor: MUTATION_FACTOR,
        crossover_probability: CROSSOVER_PROBABILITY,
        ..Default::default()
    };
    let swarm_options = ParticleSwarmOptions {
        population: population(PARTICLE_SWARM_POPULATION_SIZE),
        ..settings.swarm.clone()
    };
    genetic_options.validate()?;
    evolution_options.validate()?;
    swarm_options.validate()?;
    // The stability terms reject coefficients above 1e150 before the run folder opens.
    let (w, c1, c2) = (
        swarm_options.inertia,
        swarm_options.cognitive,
        swarm_options.social,
    );
    let terms = swarm_order_two_terms(w, c1, c2)?;
    let out = run.start()?;
    let [x1, x2] = settings.initial_design;
    let initial = array![[x1, x2]];
    let lesson = PointLesson {
        name: "Himmelblau function, bounds only".into(),
        lower: array![-4.0, -4.0],
        upper: array![4.0, 4.0],
        reference_points: ndarray::Array2::from(HIMMELBLAU_MINIMA.to_vec()),
        reference_objective: 0.0,
    };
    let bounds = DesignBox::new(lesson.lower.clone(), lesson.upper.clone())?;
    say!(
        out,
        "Minimize the Himmelblau function (x1^2 + x2 - 11)^2 + (x1 + x2^2 - 7)^2 on [-4, 4]^2 with [{x1:?}, {x2:?}] in each first population; four minima with f = 0 at [3, 2], [-2.805, 3.131], [-3.779, -3.283], and [3.584, -1.848]."
    );
    say!(
        out,
        "The genetic algorithm recombines and mutates selected parents. Differential evolution adds a scaled difference of two members to a third. Particle swarm optimization pulls each particle toward its own and the swarm's best positions. Each search draws from its own generator with the seed {}.",
        settings.seed
    );
    let started = Instant::now();
    let mut objective = himmelblau;
    let genetic = genetic_algorithm(
        &mut objective,
        &bounds,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(settings.seed),
        &genetic_options,
        None,
    )?;
    let evolution = differential_evolution(
        &mut objective,
        &bounds,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(settings.seed),
        &evolution_options,
        None,
    )?;
    let stability = match terms {
        None => "|inertia| >= 1 is outside every stability region".to_owned(),
        Some((left, right)) => format!(
            "order-2 terms (1 + w)(1 - w^2) = {left:.4} and (1 + w) Var(phi) + (1 - w)(1 + w - E(phi))^2 = {right:.4}: {}",
            if left > right {
                "the swarm contracts"
            } else {
                "outside the order-2 region; contraction is not guaranteed"
            }
        ),
    };
    say!(
        out,
        "Swarm settings: inertia {w:?}, cognitive {c1:?}, social {c2:?}; {stability}"
    );
    let swarm = particle_swarm(
        &mut objective,
        &bounds,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(settings.seed),
        &swarm_options,
        None,
    )?;
    let runs = [
        ("Genetic algorithm", &genetic),
        ("Differential evolution", &evolution),
        ("Particle swarm", &swarm),
    ];
    let mut summaries = Vec::new();
    for (method, result) in runs {
        summaries.push(summarize_point_result(
            &lesson,
            PointRun::from_population(method, result)?,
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
    for (method, run) in runs {
        say!(
            out,
            "{method}: {} objective rows in {} iterations",
            run.counts.objective,
            run.n_iterations
        );
    }
    say!(out, "Elapsed time: {:.1} s.", result.elapsed_seconds);
    let outside: Vec<&str> = result
        .summaries
        .iter()
        .filter(|summary| summary.feasible != Some(true))
        .map(|summary| summary.run.method.as_str())
        .collect();
    if !outside.is_empty() {
        say!(
            out,
            "Check failed: {} returned a design outside the box.",
            outside.join(", ")
        );
    }
    if out.folder().is_some() {
        let (paths, errors) =
            population_lesson_figures(&result.lesson, &result.summaries, &mut objective)?;
        let mut panels = vec![paths];
        for (index, summary) in result.summaries.iter().enumerate() {
            panels.push(path_detail(&summary.run, index)?);
        }
        // The seed determines which methods share the same initial best member.
        let mut note =
            "Detail axes scale independently to show short and overlapping paths.".to_owned();
        let shared: Vec<_> = result
            .summaries
            .iter()
            .filter(|s| {
                let start = s.run.trajectory.points.row(0);
                result
                    .summaries
                    .iter()
                    .filter(|other| other.run.trajectory.points.row(0) == start)
                    .count()
                    > 1
            })
            .map(|s| s.run.method.as_str())
            .collect();
        match shared.as_slice() {
            [first, second] => note.push_str(&format!(" {first} and {second} share a start.")),
            [_, _, _] => note.push_str(" All three methods share a start."),
            _ => {}
        }
        let grid =
            svg_grid_with_title(&panels, 2, &note, FigureOptions::default().legend_font_size)?;
        let paths = svg_grid_with_title(
            &[grid],
            1,
            "Best design at each iteration",
            FigureOptions::default().title_font_size,
        )?;
        out.write_svg("search_paths.svg", &paths)?;
        out.write_svg("objective_error.svg", &errors)?;
    }
    // The results file is the last result file. A `--no-save` run builds and checks it and writes nothing.
    // The parser sets only a magnitude bound, the `--velocity-bound` fraction of the box width. The float
    // helper is `run_results::number`, because `number` of this file reads a command option.
    let VelocityBounds::Magnitude(velocity_bound) = swarm_options.velocity_bounds else {
        unreachable!("the lesson sets only a magnitude velocity bound");
    };
    out.write_results(
        json!({
            "initial_design": numbers(settings.initial_design),
            "seed": settings.seed,
            "max_iterations": settings.max_iterations,
            "feasibility_tolerance": run_results::number(FEASIBILITY_TOLERANCE),
            "genetic_algorithm_population_size": GENETIC_ALGORITHM_POPULATION_SIZE,
            "mutation_rate": run_results::number(MUTATION_RATE),
            "crossover_rate": run_results::number(CROSSOVER_RATE),
            "differential_evolution_population_size": DIFFERENTIAL_EVOLUTION_POPULATION_SIZE,
            "mutation_factor": run_results::number(MUTATION_FACTOR),
            "crossover_probability": run_results::number(CROSSOVER_PROBABILITY),
            "particle_swarm_population_size": PARTICLE_SWARM_POPULATION_SIZE,
            "inertia": run_results::number(w),
            "cognitive": run_results::number(c1),
            "social": run_results::number(c2),
            "velocity_bounds": run_results::number(velocity_bound),
        }),
        json!({
            "lesson": result.lesson.name,
            "reference_points": matrix(result.lesson.reference_points.view()),
            "reference_objective": run_results::number(result.lesson.reference_objective),
            "runs": result.summaries.iter().map(point_run_record).collect::<Vec<Value>>(),
        }),
    )?;
    out.finish()?;
    if outside.is_empty() {
        Ok(())
    } else {
        Err(DesignOptError::Numerical(format!(
            "the population lesson returned designs outside the box: {}",
            outside.join(", ")
        )))
    }
}
