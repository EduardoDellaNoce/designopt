//! Smooth, filter, and differentiate a noisy sine signal, and continue a filter chunk by chunk.
//! From `designoptrs`: `cargo run -p designopt-examples --bin signal_filtering`.
//! A plain run saves `Console Output.txt`, `signal_smoothing.svg`, and `signal_derivative.svg` in a new run folder
//! below `RESULTS`, then opens the figure index. Add `--no-show` to keep the viewer closed, or `--no-save` to write
//! no file.
//!
//! Options: `--seed N` (default 4) seeds the one `ChaCha8Rng` of the noise; `--time-step H` (default 0.01) and
//! `--end-time T` (default `2*pi`) set the grid; `--filter-time-constant TAU` (default 0.1) is the requested time
//! constant of both filters. These three are positive finite numbers. `--noise-standard-deviation S` (default
//! 0.01) is a nonnegative finite number; zero gives the noise-free signal. `--help` lists the options.
//! Native seeds do not reproduce the NumPy draws of DesignOptPy, so the noisy values and the RMS errors differ.
//!
//! Problem: a sampled signal `sin(t)` carries additive Gaussian noise. The lesson reduces the noise with Spencer
//! smoothing and with a first-order low-pass filter, estimates the derivative `cos(t)` with and without a filter,
//! and shows two filter details: a chunked run that equals the complete run, and the two policies for a time
//! constant below the sample interval. The time grid holds `t_k = k * time_step` for `k = 0, 1, ..., K` with
//! `K = floor(end_time / time_step + 1e-9)`, so the last time can be smaller than `end_time`; it holds at least 9
//! (for Spencer smoothing) and at most 1,000,000 times. The noise is `noise_standard_deviation` times standard
//! normal values (Box-Muller transform), one value per time.
//!
//! The run prints the root-mean-square (RMS) errors of the noisy, smoothed, and filtered signals against `sin(t)`
//! and of the raw and filtered derivatives against `cos(t)`. It prints whether the chunked filter equals the
//! complete run, the clamped time constant beside the largest sample interval, the error of the `Error` policy,
//! and the two final filter states. The figures show the signals and the derivatives; the grey dashed analytic
//! reference is drawn last, on top of the other lines.
//!
//! Theory: differentiation amplifies rapid noise, because a finite difference divides a noise difference by a
//! small time step. Near the ends of the signal, the seven-point stencil is one-sided; its weights are larger,
//! so the noise grows most there. A derivative filter limits this amplification. Spencer smoothing and a
//! first-order low-pass filter weight the samples differently. Spencer smoothing is a symmetric 15-point weighted
//! average: it reduces the noise with little delay. The low-pass filter solves `tau * y' + y = signal` from the
//! past samples only, so its output lags the signal by about its time constant `tau`. A filter state (the last
//! output, input, time, and effective time constant) continues the recurrence in a later chunk of the signal, so
//! a chunked run equals the complete run. The default `Clamp` policy raises a time constant below the largest
//! sample interval to that interval. This keeps the weight of the previous output in the recurrence at or above
//! 1/3, so the step response does not alternate in sign. The `Error` policy refuses such a time constant instead.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::ffi::OsString;
use std::str::FromStr;

use designopt_core::{
    DesignOptError, FilterKind, FilterOptions, FilterState, FilterTimeConstantPolicy, Result,
    SignalSpacing, filter_first_order, format_general, signal_derivative, spencer_smoothing,
};
use designopt_examples::{Capabilities, RunOptions, RunOutput, say};
use designopt_plotting::style::{NEUTRAL_COLOR, item_color};
use designopt_plotting::{
    CoordinateOrder, PlotOptions, Series2d, SeriesStyle, SvgPlot, diagnostic_svg,
};
use ndarray::{Array1, ArrayView1, Axis, Slice, concatenate};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Largest number of grid times; a memory guard of the lesson (8 MB per float64 array).
const MAXIMUM_TIMES: f64 = 1_000_000.0;

/// Lesson options of this binary.
struct LessonOptions {
    /// Seed of the noise generator. Default 4.
    seed: u64,
    /// Grid spacing; positive and finite. Default 0.01.
    time_step: f64,
    /// End of the grid; positive and finite. Default `2*pi`.
    end_time: f64,
    /// Requested time constant of both filters; positive and finite. Default 0.1.
    filter_time_constant: f64,
    /// Standard deviation of the additive noise; nonnegative and finite. Default 0.01.
    noise_standard_deviation: f64,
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
/// `--seed N` takes any `u64`; `--time-step`, `--end-time`, and `--filter-time-constant` positive finite numbers;
/// `--noise-standard-deviation` a nonnegative finite number. `--help` prints the options and returns `None`.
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
        seed: 4,
        time_step: 0.01,
        end_time: std::f64::consts::TAU,
        filter_time_constant: 0.1,
        noise_standard_deviation: 0.01,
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
                    "Smooth, filter, and differentiate a noisy sine signal.\n\n\
                     --seed N                     Seed of the ChaCha8Rng noise generator (default 4)\n\
                     --time-step H                Grid spacing, positive and finite (default 0.01)\n\
                     --end-time T                 End of the grid, positive and finite (default 2*pi)\n\
                     --filter-time-constant TAU   Requested filter time constant, positive and finite (default 0.1)\n\
                     --noise-standard-deviation S Noise standard deviation, nonnegative and finite (default 0.01)\n\
                     --no-show                    Save the run folder, but do not open the figure index\n\
                     --no-save                    Write no file\n\
                     --output DIRECTORY           Create the run folder below DIRECTORY instead of RESULTS"
                );
                return Ok(None);
            }
            "--seed" => lesson.seed = value_of(&flag, &mut inputs)?,
            "--time-step" => lesson.time_step = value_of(&flag, &mut inputs)?,
            "--end-time" => lesson.end_time = value_of(&flag, &mut inputs)?,
            "--filter-time-constant" => {
                lesson.filter_time_constant = value_of(&flag, &mut inputs)?;
            }
            "--noise-standard-deviation" => {
                lesson.noise_standard_deviation = value_of(&flag, &mut inputs)?;
            }
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; the lesson options are --seed, --time-step, --end-time, --filter-time-constant, and --noise-standard-deviation, and the run options are {}",
                    run.accepted_options()
                )));
            }
        }
    }
    for (name, value) in [
        ("--time-step", lesson.time_step),
        ("--end-time", lesson.end_time),
        ("--filter-time-constant", lesson.filter_time_constant),
    ] {
        if !(value.is_finite() && value > 0.0) {
            return Err(DesignOptError::InvalidInput(format!(
                "{name} must be a positive finite number; received {value}"
            )));
        }
    }
    let deviation = lesson.noise_standard_deviation;
    if !(deviation.is_finite() && deviation >= 0.0) {
        return Err(DesignOptError::InvalidInput(format!(
            "--noise-standard-deviation must be a nonnegative finite number; received {deviation}"
        )));
    }
    if time_grid(lesson.time_step, lesson.end_time)?.len() < 9 {
        return Err(DesignOptError::InvalidInput(
            "the time grid needs at least nine times for Spencer smoothing".into(),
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

/// Draw one standard normal value with the Box-Muller transform, which maps two uniform draws to a Gaussian one.
/// `u = 1 - random()` lies in `(0, 1]`, so `ln(u)` is finite.
fn standard_normal(rng: &mut ChaCha8Rng) -> f64 {
    let u: f64 = 1.0 - rng.random::<f64>();
    let v: f64 = rng.random();
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// Return the root mean square `sqrt(mean((values - reference)^2))` of the differences; nonnegative.
fn rms(values: &Array1<f64>, reference: &Array1<f64>) -> f64 {
    let sum: f64 = values
        .iter()
        .zip(reference)
        .map(|(value, exact)| (value - exact) * (value - exact))
        .sum();
    (sum / values.len() as f64).sqrt()
}

/// Print one final filter state with its library field names.
fn print_state(out: &RunOutput, name: &str, state: &FilterState) {
    say!(
        out,
        "{name} filter state: value {}, signal value {}, time {}, time constant {}",
        format_general(state.value, 6),
        format_general(state.signal_value, 6),
        format_general(state.time, 6),
        format_general(state.time_constant, 6)
    );
}

/// Filter and differentiate a noisy sine signal, print the comparison, and draw it.
///
/// Reference result: the chunked filter equals the complete run (largest difference 0), the `Clamp` policy
/// raises the request `time_step / 10` to the largest sample interval, and the `Error` policy refuses it. The run
/// returns an error when one of these three checks fails. With the DesignOptPy defaults, the RMS errors are about
/// 0.0101 (noisy), 0.0045 (smoothed), 0.0687 (filtered, mostly lag), 1.42 (raw derivative), and 0.188 (filtered
/// derivative); the native noise differs, so these values differ slightly.
fn main() -> Result<()> {
    // `args_os` keeps a word that is not valid Unicode as an `OsString`; `args` would panic on it.
    let Some((run, lesson)) = parse_arguments(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    let out = run.start()?;
    let times = time_grid(lesson.time_step, lesson.end_time)?;
    let n = times.len();
    say!(
        out,
        "{n} times from 0 to {}; noise standard deviation {}; filter time constant {}",
        format_general(times[n - 1], 6),
        format_general(lesson.noise_standard_deviation, 6),
        format_general(lesson.filter_time_constant, 6)
    );
    let signal = times.mapv(f64::sin);
    let derivative = times.mapv(f64::cos);
    let mut rng = ChaCha8Rng::seed_from_u64(lesson.seed);
    let noisy: Array1<f64> = signal
        .iter()
        .map(|value| value + lesson.noise_standard_deviation * standard_normal(&mut rng))
        .collect();
    let smoothed = spencer_smoothing(noisy.view())?;
    let low_pass =
        |values: ArrayView1<'_, f64>, at: ArrayView1<'_, f64>, options: FilterOptions| {
            filter_first_order(values, at, FilterKind::LowPass, &options)
        };
    let complete = low_pass(
        noisy.view(),
        times.view(),
        FilterOptions {
            time_constant: lesson.filter_time_constant,
            ..Default::default()
        },
    )?;
    let (filtered, filter_state) = (complete.values, complete.state);
    // Seven-point stencils: centered inside the signal, shifted at its ends.
    let raw_derivative = signal_derivative(
        noisy.view(),
        &SignalSpacing::Coordinates(times.clone()),
        1,
        7,
    )?
    .values;
    let derivative_filter = filter_first_order(
        noisy.view(),
        times.view(),
        FilterKind::Derivative,
        &FilterOptions {
            time_constant: lesson.filter_time_constant,
            ..Default::default()
        },
    )?;
    let (filtered_derivative, derivative_state) =
        (derivative_filter.values, derivative_filter.state);
    say!(out, "RMS error against sin(t):");
    for (name, values) in [
        ("noisy signal", &noisy),
        ("Spencer smoothing", &smoothed),
        ("low-pass filter", &filtered),
    ] {
        say!(
            out,
            "  {name:>28}: {}",
            format_general(rms(values, &signal), 4)
        );
    }
    say!(out, "RMS error against cos(t):");
    for (name, values) in [
        ("finite-difference derivative", &raw_derivative),
        ("filtered derivative", &filtered_derivative),
    ] {
        say!(
            out,
            "  {name:>28}: {}",
            format_general(rms(values, &derivative), 4)
        );
    }

    // Chunked run: the first chunk requests the effective constant of the complete run,
    // and the second chunk continues from the state of the first.
    let split = n / 2;
    let head = |values: &Array1<f64>| values.slice_axis(Axis(0), Slice::from(..split)).to_owned();
    let tail = |values: &Array1<f64>| values.slice_axis(Axis(0), Slice::from(split..)).to_owned();
    let first = low_pass(
        head(&noisy).view(),
        head(&times).view(),
        FilterOptions {
            time_constant: filter_state.time_constant,
            ..Default::default()
        },
    )?;
    let second = low_pass(
        tail(&noisy).view(),
        tail(&times).view(),
        FilterOptions {
            time_constant: filter_state.time_constant,
            continuation_state: Some(first.state),
            ..Default::default()
        },
    )?;
    let chunked = concatenate(Axis(0), &[first.values.view(), second.values.view()])
        .expect("the two chunks are one-dimensional");
    let difference = chunked
        .iter()
        .zip(&filtered)
        .map(|(chunk, whole)| (chunk - whole).abs())
        .fold(0.0, f64::max);
    say!(
        out,
        "Chunked filter ({split} + {} samples) equals the complete run: {} (largest difference {})",
        n - split,
        chunked == filtered,
        format_general(difference, 6)
    );

    // Both policies receive a request ten times smaller than the sample interval.
    let requested = lesson.time_step / 10.0;
    let clamped_time_constant = low_pass(
        noisy.view(),
        times.view(),
        FilterOptions {
            time_constant: requested,
            ..Default::default()
        },
    )?
    .state
    .time_constant;
    let largest_interval = times
        .windows(2)
        .into_iter()
        .map(|pair| pair[1] - pair[0])
        .fold(0.0, f64::max);
    say!(
        out,
        "Policy 'clamp': request {}, effective time constant {clamped_time_constant:?}, largest sample interval {largest_interval:?}",
        format_general(requested, 6)
    );
    let refused = low_pass(
        noisy.view(),
        times.view(),
        FilterOptions {
            time_constant: requested,
            time_constant_policy: FilterTimeConstantPolicy::Error,
            ..Default::default()
        },
    );
    let policy_error = match &refused {
        Err(error) => error.to_string(),
        Ok(_) => "no error".into(),
    };
    say!(out, "Policy 'error': {policy_error}");
    print_state(&out, "Low-pass", &filter_state);
    print_state(&out, "Derivative", &derivative_state);

    // Self-check of the three filter claims. Each value must pass the test, so a NaN value fails it.
    let chunk_agrees = chunked
        .iter()
        .zip(&filtered)
        .all(|(chunk, whole)| (chunk - whole).abs() <= 1e-12);
    if !chunk_agrees
        || clamped_time_constant != largest_interval
        || !matches!(refused, Err(DesignOptError::InvalidInput(_)))
    {
        return Err(DesignOptError::Numerical(
            "the chunked filter must equal the complete run, the clamp policy must use the largest sample interval, and the error policy must refuse the request".into(),
        ));
    }

    if out.folder().is_some() {
        out.write_svg(
            "signal_smoothing.svg",
            &lines_svg(
                &times,
                &[
                    ("noisy signal", &noisy),
                    ("Spencer smoothing", &smoothed),
                    ("low-pass filter", &filtered),
                ],
                ("signal sin(t)", &signal),
                "Smoothing and low-pass filtering of a noisy signal",
                "signal",
            )?,
        )?;
        out.write_svg(
            "signal_derivative.svg",
            &lines_svg(
                &times,
                &[
                    ("finite-difference derivative", &raw_derivative),
                    ("filtered derivative", &filtered_derivative),
                ],
                ("analytic derivative cos(t)", &derivative),
                "Derivative of a noisy signal with and without a filter",
                "derivative",
            )?,
        )?;
    }
    out.finish()
}

/// Draw named curves over time and a grey dashed analytic reference.
///
/// Inputs: the grid times, the named curves (one value per time), the named reference, the title, and the
/// vertical-axis label. Output: the SVG figure. Curve `i` takes `item_color(i)`. The reference is drawn last, so it
/// stays visible on top of the noisy curves.
/// Errors: the input errors of `diagnostic_svg`.
fn lines_svg(
    times: &Array1<f64>,
    curves: &[(&str, &Array1<f64>)],
    reference: (&str, &Array1<f64>),
    title: &str,
    y_label: &str,
) -> Result<SvgPlot> {
    let points = |values: &Array1<f64>| -> Vec<[f64; 2]> {
        times
            .iter()
            .zip(values)
            .map(|(time, value)| [*time, *value])
            .collect()
    };
    let mut series: Vec<Series2d> = curves
        .iter()
        .enumerate()
        .map(|(index, (label, values))| Series2d {
            label: (*label).into(),
            points: points(values),
            color: item_color(index),
            style: SeriesStyle::Line(CoordinateOrder::StrictlyIncreasing),
            dashed: false,
        })
        .collect();
    series.push(Series2d {
        label: reference.0.into(),
        points: points(reference.1),
        color: NEUTRAL_COLOR,
        style: SeriesStyle::Line(CoordinateOrder::StrictlyIncreasing),
        dashed: true,
    });
    diagnostic_svg(
        &series,
        &[],
        &[],
        &PlotOptions {
            title: title.into(),
            x_label: "time".into(),
            y_label: y_label.into(),
            ..Default::default()
        },
    )
}
