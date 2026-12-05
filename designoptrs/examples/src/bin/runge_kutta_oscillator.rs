//! Integrate an undamped mass-spring oscillator with Runge-Kutta methods and compare the result.
//! From `designoptrs`: `cargo run -p designopt-examples --bin runge_kutta_oscillator`.
//! A plain run saves `Console Output.txt` and `oscillator_position.svg` in a new run folder below `RESULTS`,
//! then opens the figure index. Add `--no-show` to keep the viewer closed, or `--no-save` to write no file.
//!
//! Options: `--time-step H` (default 0.05) and `--end-time T` (default 1) set the grid; `--mass M` (default 1) and
//! `--spring-stiffness K` (default 1) set the model. Each is a positive finite number. `--methods A,B,...`
//! (default `4thOrder,ForwardEuler`) lists the methods by their names, under the choice-name rule of
//! `designopt_core::choice_names`: `ForwardEuler`, `HeunMethod`, `MidpointRule`, `3rdOrder`, `4thOrder`, `3/8Rule`,
//! or `DormandPrince5Fixed`. `--help` lists the options.
//!
//! Problem: the oscillator `mass * x'' + spring_stiffness * x = 0` starts at the position 1 with the velocity 0.
//! The lesson integrates it with fixed-step explicit Runge-Kutta methods and compares each numerical trajectory
//! with the analytic solution. The state is `[position, velocity]` and its derivative is
//! `[velocity, -omega^2 * position]` with `omega = sqrt(spring_stiffness / mass)`. The analytic solution is the
//! position `cos(omega * t)` and the velocity `-omega * sin(omega * t)`. The time grid holds `t_k = k * time_step`
//! for `k = 0, 1, ..., K` with `K = floor(end_time / time_step + 1e-9)`; the last time can be smaller than
//! `end_time`. The grid holds at least 2 and at most 1,000,000 times.
//!
//! The run prints for each method the largest position error on the grid, the final state, and the energy ratio
//! `E(t_K) / E(0)`. For Forward Euler, it also prints the analytic energy ratio. The figure shows the position of
//! every method and the analytic position over time.
//!
//! Theory: the difference between a numerical and the analytic trajectory is the accumulated integration error.
//! Truncation error comes from the terms of the exact solution that a method formula omits. The classical
//! fourth-order method (`4thOrder`) combines four coupled derivative evaluations (stages) per interval. On this
//! smooth trajectory its error falls much faster with the step than the error of Forward Euler, which uses one
//! stage. The oscillator energy is `E = (mass * v^2 + spring_stiffness * x^2) / 2`. The exact motion keeps it
//! constant. One Forward Euler step of length `h` multiplies `E` exactly by `1 + (omega * h)^2`: the cross terms
//! cancel because `spring_stiffness = mass * omega^2`. Forward Euler therefore adds energy at every step. A long
//! run such as `-- --end-time 10 --time-step 0.01` shows the growth (`E / E0 = 1.0001^1000`, about 1.105).
//!
//! Supported magnitudes: `omega = sqrt(spring_stiffness) / sqrt(mass)` avoids the quotient
//! `spring_stiffness / mass`, which can underflow or overflow although `omega` is representable. The energy ratio
//! uses the scaled energy `x^2 + (v / omega)^2`, the energy divided by `spring_stiffness / 2`, so it never forms
//! the products `mass * v^2` or `spring_stiffness * x^2`, which overflow or underflow near the float64 limits. A
//! common factor on both constants therefore leaves the motion and the ratio unchanged up to rounding. The
//! derivative evaluates the acceleration `-(omega * omega) * x` in float64, so `spring_stiffness / mass` must stay
//! below about `1.8e308`; above it, the integrator returns its error for a nonfinite derivative. Below about
//! `2.2e-308`, the acceleration loses precision and can become zero. This is harmless while `omega * end_time` is
//! tiny, because the motion then stays below the float64 resolution.
//!
//! Self-check: the run returns an error when a state is not finite, or when the Forward Euler energy ratio differs
//! from the analytic ratio `prod(1 + (omega h_k)^2)` by more than the relative `1e-9`. A ratio above about
//! `1.8e308` overflows to infinity. The comparison is then unavailable: the analytic line and the error message
//! print such a ratio as `unavailable`, and the run returns an error. A plain tolerance test would accept such a
//! run, because `|ratio - inf| <= 1e-9 * inf` holds for every ratio.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::str::FromStr;

use designopt_core::{
    DesignOptError, IntegrationOptions, Result, RungeKuttaMethod, format_general,
    integrate_ode_runge_kutta,
};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::style::{NEUTRAL_COLOR, item_color};
use designopt_plotting::{
    AxesOptions, CoordinateOrder, FigureOptions, Series2d, SeriesStyle, SvgPlot, diagnostic_svg,
};
use ndarray::{Array1, Array2, ArrayView1, array};

/// Largest number of grid times; a memory guard of the lesson (8 MB per float64 array).
const MAXIMUM_TIMES: f64 = 1_000_000.0;

/// Lesson options of this binary.
struct LessonOptions {
    /// Grid spacing; positive and finite. Default 0.05.
    time_step: f64,
    /// End of the grid; positive and finite. Default 1.
    end_time: f64,
    /// Oscillator mass; positive and finite. Default 1.
    mass: f64,
    /// Spring stiffness; positive and finite. Default 1.
    spring_stiffness: f64,
    /// Methods in the requested order, with their shared names. Default `4thOrder`, `ForwardEuler`.
    methods: Vec<(String, RungeKuttaMethod)>,
}

/// Return the method that a name selects under the choice-name rule of `designopt_core::choice_names`, or `None`.
fn method_from_name(name: &str) -> Option<RungeKuttaMethod> {
    match designopt_core::choice!(
        name,
        [
            "ForwardEuler",
            "HeunMethod",
            "MidpointRule",
            "3rdOrder",
            "4thOrder",
            "3/8Rule",
            "DormandPrince5Fixed"
        ]
    ) {
        Some("ForwardEuler") => Some(RungeKuttaMethod::ForwardEuler),
        Some("HeunMethod") => Some(RungeKuttaMethod::Heun),
        Some("MidpointRule") => Some(RungeKuttaMethod::Midpoint),
        Some("3rdOrder") => Some(RungeKuttaMethod::ThirdOrder),
        Some("4thOrder") => Some(RungeKuttaMethod::FourthOrder),
        Some("3/8Rule") => Some(RungeKuttaMethod::ThreeEighths),
        Some("DormandPrince5Fixed") => Some(RungeKuttaMethod::DormandPrince5),
        _ => None,
    }
}

/// Read the next word after `flag` as a value of type `T`.
/// Return an input error that names the flag when the value is missing or does not parse.
fn value_of<T: FromStr>(flag: &str, inputs: &mut impl Iterator<Item = OsString>) -> Result<T> {
    let text = inputs
        .next()
        .map(|value| value.to_string_lossy().into_owned())
        .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?;
    text.parse()
        .map_err(|_| DesignOptError::InvalidInput(format!("{flag} cannot read the value {text:?}")))
}

/// Read the command words `arguments` (the process arguments without the program name).
///
/// The run options `--no-show`, `--no-save`, and `--output DIRECTORY` go to the returned [`RunOptions`].
/// `--time-step`, `--end-time`, `--mass`, and `--spring-stiffness` take positive finite numbers; `--methods`
/// takes a comma-separated nonempty list of exact method names. `--help` prints the options and returns `None`.
/// The domain checks of the values and of the grid (see [`time_grid`]) run here, so invalid input creates no run
/// folder.
/// Output: the run options, which have not created a folder yet, and the lesson options.
/// Errors: an input error for an unknown option, a missing value, or a value outside its domain.
fn parse_arguments(
    arguments: impl IntoIterator<Item = OsString>,
) -> Result<Option<(RunOptions, LessonOptions)>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let mut lesson = LessonOptions {
        time_step: 0.05,
        end_time: 1.0,
        mass: 1.0,
        spring_stiffness: 1.0,
        methods: vec![
            ("4thOrder".into(), RungeKuttaMethod::FourthOrder),
            ("ForwardEuler".into(), RungeKuttaMethod::ForwardEuler),
        ],
    };
    let mut inputs = arguments.into_iter();
    while let Some(flag) = inputs.next() {
        if run.accept(&flag, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = flag.to_string_lossy().into_owned();
        match flag.as_str() {
            "--help" | "-h" => {
                // The help text prints before a run starts, so no run folder records it.
                println!(
                    "Integrate a mass-spring oscillator with Runge-Kutta methods.\n\n\
                     --time-step H         Grid spacing, positive and finite (default 0.05)\n\
                     --end-time T          End of the grid, positive and finite (default 1)\n\
                     --mass M              Oscillator mass, positive and finite (default 1)\n\
                     --spring-stiffness K  Spring stiffness, positive and finite (default 1)\n\
                     --methods A,B,...     ForwardEuler, HeunMethod, MidpointRule, 3rdOrder, 4thOrder,\n\
                     \x20                     3/8Rule, DormandPrince5Fixed (default 4thOrder,ForwardEuler)\n\
                     --no-show             Save the run folder, but do not open the figure index\n\
                     --no-save             Write no file\n\
                     --output DIRECTORY    Create the run folder below DIRECTORY instead of RESULTS"
                );
                return Ok(None);
            }
            "--time-step" => lesson.time_step = value_of(&flag, &mut inputs)?,
            "--end-time" => lesson.end_time = value_of(&flag, &mut inputs)?,
            "--mass" => lesson.mass = value_of(&flag, &mut inputs)?,
            "--spring-stiffness" => lesson.spring_stiffness = value_of(&flag, &mut inputs)?,
            "--methods" => {
                let text: String = value_of(&flag, &mut inputs)?;
                lesson.methods = text
                    .split(',')
                    .map(|name| {
                        let name = name.trim();
                        method_from_name(name)
                            .map(|method| (name.to_owned(), method))
                            .ok_or_else(|| {
                                DesignOptError::InvalidInput(format!(
                                    "unknown Runge-Kutta method {name:?}; use ForwardEuler, HeunMethod, MidpointRule, 3rdOrder, 4thOrder, 3/8Rule, or DormandPrince5Fixed"
                                ))
                            })
                    })
                    .collect::<Result<_>>()?;
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; the lesson options are --time-step, --end-time, --mass, --spring-stiffness, and --methods, and the run options are {}",
                    run.accepted_options()
                )));
            }
        }
    }
    for (name, value) in [
        ("--time-step", lesson.time_step),
        ("--end-time", lesson.end_time),
        ("--mass", lesson.mass),
        ("--spring-stiffness", lesson.spring_stiffness),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(DesignOptError::InvalidInput(format!(
                "{name} must be a positive finite number; received {value}"
            )));
        }
    }
    if lesson.methods.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "methods must hold at least one Runge-Kutta method".into(),
        ));
    }
    if time_grid(lesson.time_step, lesson.end_time)?.len() < 2 {
        return Err(DesignOptError::InvalidInput(
            "the time grid needs at least two times; decrease time_step or increase end_time"
                .into(),
        ));
    }
    Ok(Some((run, lesson)))
}

/// Return the grid `k * time_step` for `k = 0, ..., floor(end_time / time_step + 1e-9)`.
///
/// Inputs: a positive finite `time_step` and `end_time`. Output: the grid times; the last time is at most
/// `end_time` up to the `1e-9` allowance. The `1e-9` term absorbs the rounding of a quotient that is an integer in
/// exact arithmetic, such as `1 / 0.05`. The quotient is tested before the floor and the cast:
/// `floor(q + 1e-9) <= 999_999` holds exactly when `q + 1e-9 < 1_000_000`. This one comparison also rejects an
/// infinite quotient, for which the cast would saturate.
/// Errors: an input error when the grid would hold more than 1,000,000 times.
fn time_grid(time_step: f64, end_time: f64) -> Result<Array1<f64>> {
    let quotient = end_time / time_step;
    // The comparison is false for an infinite quotient, so that quotient is rejected too.
    let fits = quotient + 1e-9 < MAXIMUM_TIMES;
    if !fits {
        return Err(DesignOptError::InvalidInput(
            "the time grid holds at most 1,000,000 times; increase time_step or decrease end_time"
                .into(),
        ));
    }
    // The test above bounds the floor by 999_999, so the cast is exact.
    let last = (quotient + 1e-9).floor() as usize;
    Ok((0..=last).map(|k| k as f64 * time_step).collect())
}

/// Return the oscillator energy divided by `spring_stiffness / 2`: `x^2 + (v / omega)^2`.
///
/// Inputs: the position `x` and the velocity `v` of one state, and a positive finite `omega`.
/// Output: the nonnegative scaled energy. The initial state `[1, 0]` gives exactly 1, so the value of a later
/// state is also its energy ratio `E / E(0)`. A value above about `1.8e308` is infinity.
/// With `spring_stiffness = mass * omega^2`, the division of `E = (mass * v^2 + spring_stiffness * x^2) / 2` by
/// `spring_stiffness / 2` gives this form, which uses the two constants only through `omega`.
fn scaled_energy(state: ArrayView1<'_, f64>, omega: f64) -> f64 {
    let scaled_velocity = state[1] / omega;
    state[0] * state[0] + scaled_velocity * scaled_velocity
}

/// Return the text of one ratio of the Forward Euler self-check.
///
/// Input: an energy ratio. Output: the value with 12 significant digits, or `unavailable` for a nonfinite value.
/// Both ratios of the check are nonnegative sums or products, so a nonfinite value is an overflow to infinity: the
/// true ratio exceeds about `1.8e308` and has no float64 value.
fn checked_ratio_text(ratio: f64) -> String {
    if ratio.is_finite() {
        format_general(ratio, 12)
    } else {
        "unavailable".into()
    }
}

/// Integrate the oscillator with each method, print the errors, and draw the positions.
///
/// Reference result (defaults, 21 times): the largest position error is about `4.26e-08` for `4thOrder` and
/// `1.47e-02` for `ForwardEuler`; the analytic final state is `[cos 1, -sin 1]`. The run returns an error when a
/// state is not finite, when the Forward Euler energy ratio differs from `prod(1 + (omega h_k)^2)` by more than
/// the relative `1e-9`, or when one of these two ratios is not finite (the comparison is then unavailable).
/// The integrator returns its own error for a nonfinite derivative or state.
fn main() -> Result<()> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let Some((run, lesson)) = parse_arguments(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    let out = run.start()?;
    let times = time_grid(lesson.time_step, lesson.end_time)?;
    // sqrt(k) / sqrt(m) equals sqrt(k / m), but its intermediate values stay in the float64 range.
    // The quotient k / m can underflow to zero or overflow to infinity (k = 1e-200, m = 1e200)
    // although omega itself is representable (1e-200).
    let omega = lesson.spring_stiffness.sqrt() / lesson.mass.sqrt();
    say!(
        out,
        "Oscillator: mass {}, spring stiffness {}, omega {}; {} times from 0 to {}",
        format_general(lesson.mass, 6),
        format_general(lesson.spring_stiffness, 6),
        format_general(omega, 6),
        times.len(),
        format_general(times[times.len() - 1], 6)
    );
    // omega * omega is infinite when omega^2 overflows; the integrator then returns its error.
    let mut derivative = |state: ArrayView1<'_, f64>, _input: ArrayView1<'_, f64>, _time: f64| {
        Ok(array![state[1], -(omega * omega) * state[0]])
    };
    let exact_states = Array2::from_shape_fn((times.len(), 2), |(row, column)| {
        let phase = omega * times[row];
        if column == 0 {
            phase.cos()
        } else {
            -omega * phase.sin()
        }
    });
    // The scaled energy of the initial state [1, 0] is exactly 1.
    let initial_state = array![1.0, 0.0];
    let initial_energy = scaled_energy(initial_state.view(), omega);
    let mut trajectories = Vec::new();
    for (name, method) in &lesson.methods {
        let states = integrate_ode_runge_kutta(
            &mut derivative,
            times.view(),
            initial_state.view(),
            None,
            &IntegrationOptions {
                method: *method,
                ..Default::default()
            },
        )?
        .states;
        let error = states
            .column(0)
            .iter()
            .zip(exact_states.column(0))
            .map(|(numerical, exact)| (numerical - exact).abs())
            .fold(0.0, f64::max);
        let last = states.row(states.nrows() - 1);
        let ratio = scaled_energy(last, omega) / initial_energy;
        say!(
            out,
            "{name:>19}: largest position error {}, final state [{}, {}], energy ratio {}",
            format_general(error, 3),
            format_general(last[0], 16),
            format_general(last[1], 16),
            format_general(ratio, 12)
        );
        if states.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::Numerical(format!(
                "the {name} trajectory has a nonfinite state"
            )));
        }
        if *method == RungeKuttaMethod::ForwardEuler {
            // One Euler step multiplies the energy exactly by 1 + (omega h)^2.
            let analytic: f64 = times
                .windows(2)
                .into_iter()
                .map(|pair| {
                    let scaled_step = omega * (pair[1] - pair[0]);
                    1.0 + scaled_step * scaled_step
                })
                .product();
            say!(
                out,
                "{:>19}  analytic Euler energy ratio prod(1 + (omega h_k)^2) = {}: Euler adds energy at every step",
                "",
                checked_ratio_text(analytic)
            );
            // An infinite ratio makes the comparison unavailable, so the check fails:
            // |ratio - inf| <= 1e-9 * inf would hold for every ratio.
            if !(ratio.is_finite() && analytic.is_finite()) {
                return Err(DesignOptError::Numerical(format!(
                    "the Forward Euler energy-ratio self-check is unavailable: the energy ratio is {} and the analytic ratio prod(1 + (omega h_k)^2) is {}; both must stay below about 1.8e308, so decrease omega * time_step or the number of steps",
                    checked_ratio_text(ratio),
                    checked_ratio_text(analytic)
                )));
            }
            let agrees = (ratio - analytic).abs() <= 1e-9 * analytic.abs();
            if !agrees {
                return Err(DesignOptError::Numerical(format!(
                    "the Forward Euler energy ratio {ratio} differs from the analytic ratio {analytic} by more than the relative 1e-9"
                )));
            }
        }
        trajectories.push((name.clone(), states));
    }
    let last = exact_states.row(exact_states.nrows() - 1);
    say!(
        out,
        "{:>19}: final state [{}, {}], energy ratio 1",
        "analytic",
        format_general(last[0], 16),
        format_general(last[1], 16)
    );

    if out.folder().is_some() {
        out.write_svg(
            "oscillator_position.svg",
            &positions_svg(&times, &trajectories, &exact_states)?,
        )?;
    }
    out.finish()
}

/// Draw the position of every method and the analytic position over time.
///
/// Inputs: the grid times, the named trajectories (one row per time; position in column 0), and the analytic
/// states. Output: the SVG figure. Method `i` is a line with markers in `item_color(i)`; its series index gives
/// the marker shape circle, square, diamond, or triangle, so the methods stay apart also without color. The
/// analytic position is a grey dashed reference line, drawn last.
/// Errors: the input errors of `diagnostic_svg`.
fn positions_svg(
    times: &Array1<f64>,
    trajectories: &[(String, Array2<f64>)],
    exact_states: &Array2<f64>,
) -> Result<SvgPlot> {
    let curve = |states: &Array2<f64>| -> Vec<[f64; 2]> {
        times
            .iter()
            .zip(states.column(0))
            .map(|(time, position)| [*time, *position])
            .collect()
    };
    let mut series: Vec<Series2d> = trajectories
        .iter()
        .enumerate()
        .map(|(index, (name, states))| Series2d {
            label: name.clone(),
            points: curve(states),
            color: item_color(index),
            style: SeriesStyle::LineAndMarkers(CoordinateOrder::StrictlyIncreasing),
            dashed: false,
        })
        .collect();
    series.push(Series2d {
        label: "analytic".into(),
        points: curve(exact_states),
        color: NEUTRAL_COLOR,
        style: SeriesStyle::Line(CoordinateOrder::StrictlyIncreasing),
        dashed: true,
    });
    diagnostic_svg(
        &series,
        &[],
        &[],
        &FigureOptions {
            title: "Mass-spring oscillator: numerical and analytic position".into(),
            ..FigureOptions::default()
        },
        &AxesOptions {
            x_label: "time".into(),
            y_label: "position".into(),
            ..AxesOptions::default()
        },
    )
}
