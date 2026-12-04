//! Search a box solution space of the two-force car crash and compare it with the exact analytic reference.
//! From `designoptrs`: `cargo run -p designopt-examples --bin application_crash`.
//!
//! Problem: a vehicle with two energy-absorbing structures hits a rigid wall. The design variables are the
//! constant collapse forces `F1` and `F2` of the two structures, in newtons. The system parameters are the mass
//! `m = 2000 kg`, the strokes `d1 = d2 = 0.3 m`, and the impact speed `v0 = 15.6 m/s`. The model
//! [`crash_measures`] returns three responses per design: the remaining energy
//! `m*v0^2/2 - (F1*d1 + F2*d2)` in joules, the peak acceleration `max(F1, F2)/m` in metres per second squared, and
//! the deformation order `F1 - F2` in newtons. A good design meets all performance requirements: remaining energy at
//! most 0, peak acceleration in `[0, 32*9.81] = [0, 313.92] m/s^2`, and order at most 0. The model has no physical
//! feasibility requirement, so every good design is also valid.
//!
//! Steps:
//!
//! 1. The analytic reference `car_crash_good_geometry` gives the closed polygon of good designs and the largest
//!    axis-aligned good box. With the defaults, that box is `F1 in [294480, 516720] N`, `F2 in [516720, 627840] N`.
//! 2. A mapped evaluator turns the three responses into normalized requirement deficits (limit-based normalization).
//! 3. The start `[405000, 405000] N` is evaluated once. It is the tip `E/(d1+d2) = 405600 N` of the good triangle
//!    rounded down, so it keeps a remaining energy of 360 J and is a bad design.
//! 4. Box Solution Space Optimization (SSO) grows the box from the zero-volume box at the start. An exploration phase
//!    grows and trims the box; a consolidation phase only trims it. Each phase runs `--iterations-per-phase`
//!    iterations of `--samples-per-iteration` designs with the fixed growth rate `--growth-rate` (adaptive growth off).
//! 5. `good_area_fraction` gives the exact good share of the box, without sampling.
//! 6. An independent sampled purity checks the box with new uniform designs and a 95 percent Wilson interval.
//!
//! Theory: each structure absorbs the work `F*d`, and the peak acceleration uses the larger force. The largest good box
//! touches all three limits. No box of good designs is larger, so a computed box above 100 percent of its area must
//! hold bad designs. The exact share proves this for this model only, because only this model has a known polygon of
//! good designs. A box that passes the largest good box at its lower right corner crosses the order line `F1 = F2`.
//! A sample can miss a thin bad part: in the default run the bad corner holds about 0.1 percent of the box, so 2000
//! uniform designs expect fewer than two bad designs and can hold none. The exact share shows that part.
//! Limits: the box comes from finite samples. It does not prove that every design inside it is good. Fewer iterations
//! or samples reduce work and can reduce the size and the purity of the box. For a general model, the purity is only
//! estimated from new samples.
//!
//! A plain run prints the analytic box, the start design, the box with its area ratio and exact good share, the
//! termination reason (in the shared kebab-case spelling, such as `consolidation-complete`) with the iterations and
//! evaluated designs, the independent purity, and the elapsed time. It shows the INFO record of each SSO iteration
//! (`box SSO <phase> iteration <i>: purity=<p> measure=<m>`) and the SSO warnings live.
//! It saves `Console Output.txt`, `solution_box.svg` (border of good designs, box, largest analytic good box, and
//! start), the SSO convergence views `metrics/<View>.svg`, and `Results.json` (the settings after the defaults and
//! the numerical outcomes, written after the figures and before the analytic checks) into a new run folder
//! `RESULTS/application_crash/YYYY-MM-DD_HH-MM-SS` below the current folder, then opens the figure index.
//! `--no-show` saves without opening the index, `--no-save` writes no file, and `--output DIRECTORY` replaces `RESULTS`
//! as the parent of the run folder.
//!
//! Options (lists are comma-separated without spaces):
//!
//! - `--system-parameters m,d1,d2,v0` (default `2000,0.3,0.3,15.6`): kg, m, m, m/s; mass and strokes positive,
//!   speed nonnegative, all finite.
//! - `--design-space-lower F1,F2` and `--design-space-upper F1,F2` (defaults `1e5,1e5` and `1e6,1e6`): N, finite,
//!   `0 <= lower < upper` in both coordinates, because the model rejects negative forces.
//! - `--initial-design F1,F2` (default `4.05e5,4.05e5`): N, inside the closed design space.
//! - `--maximum-acceleration A` (default `32*9.81 = 313.92`): m/s^2, positive and finite; it must permit a force that
//!   absorbs the kinetic energy, or the good region is empty.
//! - `--iterations-per-phase N` (default 20, at least 0); `--samples-per-iteration N` (default 100, at least 1).
//!   A default run evaluates `2 * 20 * 100 = 4000` designs in the search. `--iterations-per-phase 0` returns the
//!   zero-volume start box, whose share is unavailable.
//! - `--growth-rate R` (default 0.2, finite and at least 0).
//! - `--validation-samples N` (default 2000, at least 1): new uniform designs of the independent purity.
//! - `--seed S` (default 5): seed of the search; the independent purity uses a separate generator seeded with `S + 1`.
//!   Native seeds reproduce native draws. They do not reproduce DesignOptPy numbers.
//! - `--help` prints the options. Every input is checked before the run folder is created.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use designopt_core::{
    DeficitConversionPolicy, DesignBox, DesignEvaluator, DesignOptError, FixedVariableMapping,
    MappedDesignEvaluator, Result, format_general,
};
use designopt_examples::crash_xray::{
    CrashGoodGeometry, car_crash_good_geometry, good_area_fraction,
};
use designopt_examples::lesson_records::{bounds_record, box_reason_text};
use designopt_examples::run_results;
use designopt_examples::sso_figures::box_run_history;
use designopt_examples::{Capabilities, RunOptions, crash_measures, say};
use designopt_plotting::style::{
    BAD_COLOR, FigureColumn, FigureShape, GOOD_COLOR, MarkerShape, item_color,
};
use designopt_plotting::{
    LinePattern, OverlayGeometry, OverlayLayer, OverlayOptions, PlotOptions, SsoMetricOptions,
    SvgPlot, overlay_svg, sso_metric_views,
};
use designopt_sso::{
    BoxSsoOptions, PurityRegion, SsoTerminationReason, estimate_solution_space_purity,
    optimize_box_seeded,
};
use ndarray::{ArrayView2, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde_json::json;

/// Help text of the lesson options.
const HELP: &str = "Box solution space of the two-force car crash with its exact analytic reference

--system-parameters m,d1,d2,v0  Mass kg, strokes m, impact speed m/s (default 2000,0.3,0.3,15.6)
--design-space-lower F1,F2      Lower force bounds N, at least 0 (default 1e5,1e5)
--design-space-upper F1,F2      Upper force bounds N, above the lower bounds (default 1e6,1e6)
--initial-design F1,F2          Start design N inside the design space (default 4.05e5,4.05e5)
--maximum-acceleration A        Peak-acceleration limit m/s^2 (default 313.92 = 32*9.81)
--iterations-per-phase N        Iterations of exploration and of consolidation, at least 0 (default 20)
--samples-per-iteration N       Sampled designs per SSO iteration, at least 1 (default 100)
--growth-rate R                 Fixed exploration growth rate, finite and at least 0 (default 0.2)
--validation-samples N          New uniform designs of the independent purity, at least 1 (default 2000)
--seed S                        Native seed of the search; the purity uses S + 1 (default 5)
--no-show                       Save the run folder, but do not open the figure index
--no-save                       Write no file
--output DIRECTORY              Create the run folder below DIRECTORY instead of RESULTS

Lists are comma-separated without spaces. A plain run saves Console Output.txt, solution_box.svg,
metrics/<View>.svg, and Results.json into RESULTS/application_crash/YYYY-MM-DD_HH-MM-SS and opens the figure index.";

/// Lesson inputs after the defaults and the command-line options.
struct Settings {
    /// `[m kg, d1 m, d2 m, v0 m/s]`: mass, the two strokes, and the impact speed.
    system_parameters: [f64; 4],
    /// Lower force bounds `[F1, F2]` of the design space, in newtons.
    design_space_lower: [f64; 2],
    /// Upper force bounds `[F1, F2]` of the design space, in newtons.
    design_space_upper: [f64; 2],
    /// Start design `[F1, F2]` of the search, in newtons.
    initial_design: [f64; 2],
    /// Peak-acceleration limit, in metres per second squared.
    maximum_acceleration: f64,
    /// Iterations of each SSO phase, exploration and consolidation.
    iterations_per_phase: usize,
    /// Sampled designs of each SSO iteration.
    samples_per_iteration: usize,
    /// Fixed growth rate of the exploration phase.
    growth_rate: f64,
    /// New uniform designs of the independent purity check.
    validation_samples: usize,
    /// Seed of the search generator; the purity generator uses `seed + 1`.
    seed: u64,
}

impl Default for Settings {
    /// Return the reference lesson: the DesignOptPy defaults of `crash_box_solution_space.py`.
    fn default() -> Self {
        Self {
            system_parameters: [2000.0, 0.3, 0.3, 15.6],
            design_space_lower: [1e5, 1e5],
            design_space_upper: [1e6, 1e6],
            initial_design: [4.05e5, 4.05e5],
            // 32 g with g = 9.81 m/s^2; the product is the same double as 313.92.
            maximum_acceleration: 32.0 * 9.81,
            iterations_per_phase: 20,
            samples_per_iteration: 100,
            growth_rate: 0.2,
            validation_samples: 2_000,
            seed: 5,
        }
    }
}

/// Return an input error with `message`.
fn invalid(message: impl Into<String>) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}

/// Read `N` comma-separated numbers without spaces, such as `1e5,1e5`, for the option `flag`.
/// Output: the numbers in order. Errors: an input error that names the flag for a wrong count or a non-number.
/// Finiteness is checked later, with the domain of each option.
fn numbers<const N: usize>(flag: &str, text: &str) -> Result<[f64; N]> {
    let message = || {
        invalid(format!(
            "{flag} must be {N} comma-separated numbers without spaces"
        ))
    };
    let values = text
        .split(',')
        .map(|item| item.parse::<f64>().map_err(|_| message()))
        .collect::<Result<Vec<f64>>>()?;
    values.try_into().map_err(|_| message())
}

/// Read one number for the option `flag`. Errors: an input error that names the flag for a non-number.
fn number(flag: &str, text: &str) -> Result<f64> {
    text.parse()
        .map_err(|_| invalid(format!("{flag} must be a number")))
}

/// Read one nonnegative integer for the option `flag`. Errors: an input error that names the flag otherwise.
fn count(flag: &str, text: &str) -> Result<usize> {
    text.parse()
        .map_err(|_| invalid(format!("{flag} must be a nonnegative integer")))
}

/// Read the lesson options and the common run options, and return `None` after printing the help text.
///
/// Inputs: the process arguments. Output: the settings and the run options (`--no-show`, `--no-save`,
/// `--output DIRECTORY`). Errors: an input error for an unknown option, a missing value, or a value that is not a
/// number of the right kind. Reading the options creates no file; [`check`] tests the value domains.
fn arguments() -> Result<Option<(Settings, RunOptions)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut settings = Settings::default();
    let mut inputs = std::env::args_os().skip(1);
    while let Some(word) = inputs.next() {
        if run.accept(&word, &mut inputs)? {
            continue;
        }
        let flag = word.to_string_lossy().into_owned();
        if flag == "--help" || flag == "-h" {
            // The help text prints before a run starts, so no run folder records it.
            println!("{HELP}");
            return Ok(None);
        }
        let known = [
            "--system-parameters",
            "--design-space-lower",
            "--design-space-upper",
            "--initial-design",
            "--maximum-acceleration",
            "--iterations-per-phase",
            "--samples-per-iteration",
            "--growth-rate",
            "--validation-samples",
            "--seed",
        ];
        if !known.contains(&flag.as_str()) {
            return Err(invalid(format!(
                "unknown option {flag}; use {}, --help, {}",
                known.join(" VALUE, ") + " VALUE",
                run.accepted_options()
            )));
        }
        let value = inputs
            .next()
            .ok_or_else(|| invalid(format!("{flag} requires a value")))?
            .to_string_lossy()
            .into_owned();
        match flag.as_str() {
            "--system-parameters" => settings.system_parameters = numbers(&flag, &value)?,
            "--design-space-lower" => settings.design_space_lower = numbers(&flag, &value)?,
            "--design-space-upper" => settings.design_space_upper = numbers(&flag, &value)?,
            "--initial-design" => settings.initial_design = numbers(&flag, &value)?,
            "--maximum-acceleration" => settings.maximum_acceleration = number(&flag, &value)?,
            "--iterations-per-phase" => settings.iterations_per_phase = count(&flag, &value)?,
            "--samples-per-iteration" => settings.samples_per_iteration = count(&flag, &value)?,
            "--growth-rate" => settings.growth_rate = number(&flag, &value)?,
            "--validation-samples" => settings.validation_samples = count(&flag, &value)?,
            _ => {
                settings.seed = value
                    .parse()
                    .map_err(|_| invalid("--seed must be an unsigned integer"))?;
            }
        }
    }
    Ok(Some((settings, run)))
}

/// Check every setting before the run folder exists, and return the analytic reference.
///
/// Input: the settings. Output: the geometry of `car_crash_good_geometry`, which also checks the system parameters
/// and the acceleration limit. Errors (input errors that name the option): invalid system parameters or acceleration
/// limit, an empty good region, nonfinite or unordered force bounds (`0 <= lower < upper`), a start outside the closed
/// design space, a zero sample count, and a growth rate that is not finite or negative.
fn check(settings: &Settings) -> Result<CrashGoodGeometry> {
    // Step 1 (analytic reference): the geometry also checks the parameters and the limit.
    let geometry =
        car_crash_good_geometry(settings.system_parameters, settings.maximum_acceleration)?;
    let (lower, upper) = (settings.design_space_lower, settings.design_space_upper);
    if lower.iter().chain(&upper).any(|value| !value.is_finite())
        || (0..2).any(|axis| lower[axis] < 0.0 || lower[axis] >= upper[axis])
    {
        return Err(invalid(
            "--design-space-lower and --design-space-upper must be finite with 0 <= lower < upper",
        ));
    }
    let start = settings.initial_design;
    if start.iter().any(|value| !value.is_finite())
        || (0..2).any(|axis| start[axis] < lower[axis] || start[axis] > upper[axis])
    {
        return Err(invalid(
            "--initial-design must lie inside the closed design space",
        ));
    }
    if settings.samples_per_iteration == 0 {
        return Err(invalid(
            "--samples-per-iteration must be an integer of at least 1",
        ));
    }
    if !settings.growth_rate.is_finite() || settings.growth_rate < 0.0 {
        return Err(invalid(
            "--growth-rate must be a finite real number of at least 0",
        ));
    }
    if settings.validation_samples == 0 {
        return Err(invalid(
            "--validation-samples must be an integer of at least 1",
        ));
    }
    Ok(geometry)
}

/// Return the shared kebab-case spelling of a termination reason, such as `consolidation-complete`.
/// The reason derives kebab-case `Serialize`, so the text equals the DesignOptPy value.
fn reason_text(reason: SsoTerminationReason) -> Result<String> {
    match serde_json::to_value(reason) {
        Ok(serde_json::Value::String(text)) => Ok(text),
        _ => Err(DesignOptError::Numerical(
            "a termination reason has no text form".into(),
        )),
    }
}

/// Draw the analytic reference and the box solution space on the force plane.
///
/// Inputs: the analytic geometry, the box, the start `[F1, F2]` in newtons, and whether the start is good.
/// Output: one overlay figure with one screen scale on both force axes. Layers, in drawing order: the closed
/// polygon of good designs as a green line ("border of good designs"); the box outline in the first item color
/// ("box solution space"); the largest analytic good box as a dashed closed line ("largest analytic good box")
/// with circles at its corners; and the start as a red cross ("initial design (bad design)") or a green circle
/// ("initial design (good design)"). The marker shape repeats the color cue.
/// Errors: the errors of `overlay_svg`.
fn solution_box_figure(
    geometry: &CrashGoodGeometry,
    candidate: &DesignBox,
    start: [f64; 2],
    start_is_good: bool,
) -> Result<SvgPlot> {
    let corners = |bounds: &DesignBox| {
        let (lower, upper) = (bounds.lower(), bounds.upper());
        vec![
            [lower[0], lower[1]],
            [upper[0], lower[1]],
            [upper[0], upper[1]],
            [lower[0], upper[1]],
        ]
    };
    let mut reference = corners(&geometry.bounds);
    let reference_corners = reference.clone();
    reference.push(reference[0]);
    let (start_shape, start_color, start_label) = if start_is_good {
        (
            MarkerShape::Circle,
            GOOD_COLOR,
            "initial design (good design)",
        )
    } else {
        (MarkerShape::Cross, BAD_COLOR, "initial design (bad design)")
    };
    let layers = [
        // Green marks only the border of good designs.
        OverlayLayer {
            label: "border of good designs".into(),
            color: GOOD_COLOR,
            geometry: OverlayGeometry::Polyline {
                points: geometry
                    .polygon
                    .rows()
                    .into_iter()
                    .map(|row| [row[0], row[1]])
                    .collect(),
                pattern: LinePattern::Solid,
                line_width: 2.0,
            },
        },
        OverlayLayer {
            label: "box solution space".into(),
            color: item_color(0),
            geometry: OverlayGeometry::Polygon {
                vertices: corners(candidate),
                fill_opacity: 0.0,
                outline: Some(LinePattern::Solid),
                line_width: 2.0,
            },
        },
        OverlayLayer {
            label: "largest analytic good box".into(),
            color: item_color(3),
            geometry: OverlayGeometry::Polyline {
                points: reference,
                pattern: LinePattern::Dashed,
                line_width: 2.0,
            },
        },
        OverlayLayer {
            label: String::new(),
            color: item_color(3),
            geometry: OverlayGeometry::Markers {
                points: reference_corners,
                shape: MarkerShape::Circle,
                size: 8.0,
            },
        },
        OverlayLayer {
            label: start_label.into(),
            color: start_color,
            geometry: OverlayGeometry::Markers {
                points: vec![start],
                shape: start_shape,
                size: 12.0,
            },
        },
    ];
    overlay_svg(
        &layers,
        &OverlayOptions::default(),
        &PlotOptions {
            title: "Box solution space and analytic reference".into(),
            x_label: "F1 [N]".into(),
            y_label: "F2 [N]".into(),
            equal_aspect: Some(true),
            ..PlotOptions::with_shape(FigureShape::Square, FigureColumn::Full)
        },
    )
}

/// Search a crash box solution space from the bad start and compare it with the analytic reference.
///
/// Reference result (default inputs): the largest analytic good box is `F1 in [294480, 516720] N`,
/// `F2 in [516720, 627840] N`, with the area `2.46953088e10 N^2`. The start `[405000, 405000] N` is bad
/// (360 J remaining energy). The box grows from that corner. A box above 100 percent of the reference area holds
/// bad designs, and its exact good share is then below one.
///
/// Analytic checks (an `Err` when one fails): the box lies inside the design space; the exact share is unavailable
/// exactly when the box has no area, and in `[0, 1]` otherwise; a box more than `1e-6` above the reference area has
/// an exact share strictly below one. A strict test, not a margin such as `1 - 1e-12`: a box that passes the
/// largest good box at its order corner by `delta` newtons holds a bad triangle of area `delta^2 / 2`, so a small
/// area excess gives a bad share far below `1e-12`, while the shoelace rounding error is about `1e-15`.
/// A saved run writes `Results.json` before these checks, so the file stays for inspection when a check fails.
///
/// Limits: the box comes from finite samples, and the sampled purity is an estimate. Neither establishes the
/// time-resolved occupant or structural safety of a crash.
fn main() -> Result<()> {
    let started = Instant::now();
    let Some((settings, mut run)) = arguments()? else {
        return Ok(());
    };
    // Check every input before the run folder exists, so an invalid call creates no folder.
    let geometry = check(&settings)?;
    // The DesignOptPy lesson displays INFO records, so the SSO iteration records appear live here too.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let saved = out.folder().is_some();

    let reference = &geometry.bounds;
    let reference_area = reference.volume();
    say!(
        out,
        "Analytic largest good box: F1 in [{}, {}] N, F2 in [{}, {}] N; area {} N^2.",
        format_general(reference.lower()[0], 6),
        format_general(reference.upper()[0], 6),
        format_general(reference.lower()[1], 6),
        format_general(reference.upper()[1], 6),
        format_general(reference_area, 3)
    );

    // Step 2: the two forces are the design variables; the mass and the strokes are fixed model inputs.
    // Each signed margin is divided by a factor from its limits (limit-based normalization: [1, A, 1] here).
    let [mass, stroke_1, stroke_2, speed] = settings.system_parameters;
    let mapping = FixedVariableMapping::new(
        move |samples: ArrayView2<'_, f64>| crash_measures(samples, speed),
        vec![None, None, Some(mass), Some(stroke_1), Some(stroke_2)],
    )?;
    let mut evaluator = MappedDesignEvaluator::new(
        mapping,
        DeficitConversionPolicy {
            lower_limit: Some(array![f64::NEG_INFINITY, 0.0, f64::NEG_INFINITY]),
            upper_limit: Some(array![0.0, settings.maximum_acceleration, 0.0]),
            ..Default::default()
        },
        DeficitConversionPolicy::default(),
    )?;

    // Step 3: evaluate the start once; a deficit at most zero meets its requirement.
    let start = settings.initial_design;
    let initial_design_is_good = evaluator
        .evaluate(array![[start[0], start[1]]].view())?
        .performance_deficit()
        .iter()
        .all(|deficit| *deficit <= 0.0);
    let response = crash_measures(
        array![[start[0], start[1], mass, stroke_1, stroke_2]].view(),
        speed,
    )?;
    let measures = response.performance_measure();
    say!(
        out,
        "Start design [{}, {}] N: remaining energy {} J, peak acceleration {} m/s^2, order {} N; {} design.",
        format_general(start[0], 6),
        format_general(start[1], 6),
        format_general(measures[(0, 0)], 6),
        format_general(measures[(0, 1)], 6),
        format_general(measures[(0, 2)], 6),
        if initial_design_is_good {
            "good"
        } else {
            "bad"
        }
    );

    // Step 4: box SSO from the zero-volume box at the start, with fixed iteration counts and a fixed growth rate.
    let (lower, upper) = (settings.design_space_lower, settings.design_space_upper);
    let design_space = DesignBox::new(array![lower[0], lower[1]], array![upper[0], upper[1]])?;
    let initial = DesignBox::new(array![start[0], start[1]], array![start[0], start[1]])?;
    let options = BoxSsoOptions {
        number_samples: settings.samples_per_iteration,
        maximum_exploration_iterations: Some(settings.iterations_per_phase),
        maximum_consolidation_iterations: Some(settings.iterations_per_phase),
        growth_rate: settings.growth_rate,
        adaptive_growth: false,
        // Only the convergence views read the history. The two box snapshots feed their IntervalBounds view.
        retain_history: saved,
        save_candidate_box_before_trim: true,
        save_candidate_box_after_trim: true,
        ..Default::default()
    };
    let result = optimize_box_seeded(
        &mut evaluator,
        &initial,
        &design_space,
        &options,
        settings.seed,
    )?;
    let candidate = &result.candidate_box;

    // Step 5: area ratio and exact good share (`None` for a box without area).
    let area_ratio = candidate.volume() / reference_area;
    let share = good_area_fraction(&geometry, candidate)?;

    // Step 6: independent sampled purity with new uniform designs of the box, from a separate generator.
    let validation = match share {
        None => None,
        Some(_) => estimate_solution_space_purity(
            &mut evaluator,
            PurityRegion::Box(candidate),
            settings.validation_samples,
            &mut ChaCha8Rng::seed_from_u64(settings.seed.wrapping_add(1)),
        )?,
    };

    let share_text = match share {
        None => "unavailable, because the box has no area".to_string(),
        Some(value) => format!("{:.2}%", 100.0 * value),
    };
    say!(
        out,
        "Box solution space: F1 in [{}, {}] N, F2 in [{}, {}] N. Area: {:.1}% of the largest analytic good box. Good share of the box area: {share_text}.",
        format_general(candidate.lower()[0], 4),
        format_general(candidate.upper()[0], 4),
        format_general(candidate.lower()[1], 4),
        format_general(candidate.upper()[1], 4),
        100.0 * area_ratio
    );
    say!(
        out,
        "Termination: {} after {} iterations and {} evaluated designs.",
        reason_text(result.termination_reason)?,
        result.n_iterations,
        result.evaluated_rows
    );
    let estimate = validation.as_ref().and_then(|estimate| {
        Some((
            estimate,
            estimate.empirical_purity?,
            estimate.purity_interval?,
        ))
    });
    match estimate {
        Some((estimate, purity, (low, high))) => say!(
            out,
            "Independent sampled purity: {} of {} new uniform designs are good ({purity:.4}, 95 percent Wilson interval [{low:.4}, {high:.4}]).",
            estimate.accepted_count,
            estimate.draw_count
        ),
        None => say!(
            out,
            "Independent sampled purity: unavailable, because the box has no area."
        ),
    }
    say!(
        out,
        "Elapsed time: {:.1} s.",
        started.elapsed().as_secs_f64()
    );

    // The figures are built only for a saved run.
    if saved {
        out.write_svg(
            "solution_box.svg",
            &solution_box_figure(&geometry, candidate, start, initial_design_is_good)?,
        )?;
        // The measure view draws the analytic optimum as a reference line. A final measure above it shows that the
        // box holds bad designs. Growth adaptation is off, so the growth view draws no target.
        let history = box_run_history(&result)?;
        let metric_options = SsoMetricOptions {
            reference_measure: Some(reference_area),
            reference_label: "largest analytic good box".into(),
            ..Default::default()
        };
        for view in sso_metric_views(&history, &metric_options)? {
            out.write_svg(&format!("metrics/{}.svg", view.name), &view.plot)?;
        }
    }
    // The results file is the last result file of a saved run. It comes before the analytic checks, so a saved run
    // whose check fails keeps it for inspection. Without a run folder, the call checks the values and writes nothing.
    out.write_results(
        json!({
            "system_parameters": run_results::numbers(settings.system_parameters),
            "design_space_lower": run_results::numbers(lower),
            "design_space_upper": run_results::numbers(upper),
            "initial_design": run_results::numbers(start),
            "maximum_acceleration": run_results::number(settings.maximum_acceleration),
            "iterations_per_phase": settings.iterations_per_phase,
            "samples_per_iteration": settings.samples_per_iteration,
            "growth_rate": run_results::number(settings.growth_rate),
            "validation_samples": settings.validation_samples,
            "seed": settings.seed,
        }),
        json!({
            "reference_polygon": run_results::matrix(geometry.polygon.view()),
            "reference_box": bounds_record(reference),
            "initial_design_is_good": initial_design_is_good,
            "solution_box": bounds_record(candidate),
            "area_ratio": run_results::number(area_ratio),
            "good_area_fraction": run_results::optional_number(share),
            "termination_reason": box_reason_text(result.termination_reason),
            "termination_reasons": result
                .termination_reasons
                .iter()
                .map(|&reason| box_reason_text(reason))
                .collect::<Vec<_>>(),
            "iterations": result.n_iterations,
            "evaluated_rows": result.evaluated_rows,
            // A box without area has no independent purity.
            "validation": validation.as_ref().map_or_else(run_results::unavailable, |estimate| {
                json!({
                    "draw_count": estimate.draw_count,
                    "accepted_count": estimate.accepted_count,
                    "empirical_purity": run_results::optional_number(estimate.empirical_purity),
                    "purity_interval": estimate
                        .purity_interval
                        .map_or_else(run_results::unavailable, |(low, high)| {
                            run_results::numbers([low, high])
                        }),
                })
            }),
        }),
    )?;

    // Analytic checks: a failure is a defect of the search or of the exact share.
    let mut failures = Vec::new();
    if (0..2)
        .any(|axis| candidate.lower()[axis] < lower[axis] || candidate.upper()[axis] > upper[axis])
    {
        failures.push("the box leaves the design space");
    }
    let has_area = (0..2).all(|axis| candidate.upper()[axis] > candidate.lower()[axis]);
    match share {
        None if has_area => failures.push("a box with area has no exact share"),
        Some(_) if !has_area => failures.push("a box without area has an exact share"),
        Some(value) if !(0.0..=1.0).contains(&value) => {
            failures.push("the exact share lies outside [0, 1]");
        }
        _ => {}
    }
    if area_ratio > 1.0 + 1e-6 && share.is_some_and(|value| value >= 1.0) {
        failures.push("a box larger than the largest good box has no bad designs");
    }
    if !failures.is_empty() {
        return Err(DesignOptError::Numerical(format!(
            "application_crash analytic check failed: {}; inspect the printed evidence",
            failures.join("; ")
        )));
    }
    out.finish()
}
