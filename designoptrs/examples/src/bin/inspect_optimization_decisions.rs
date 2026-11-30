//! Read the retained decision records of four optimizers on problems with known answers.
//! From `designoptrs`: `cargo run -p designopt-examples --bin inspect_optimization_decisions`.
//!
//! Each optimizer keeps a history when asked. A history record states what the method decided and why.
//! The bounded quadratic `(x - 0.25)^2 + (y + 0.5)^2` has its minimum at `[0.25, -0.5]`.
//! Limited-memory BFGS records whether a curvature pair joined its memory.
//! Nelder-Mead records which simplex operation it chose.
//! Box search records its exploration rate and the rule that set the next rate.
//!
//! Bayesian optimization minimizes the one-variable Forrester function `(6x - 2)^2 sin(12x - 4)` on `[0, 1]`.
//! Its global minimum lies near `x = 0.7572` with value `-6.0207`. A second, local minimum lies near `x = 0.14`
//! and can attract a purely local search. The method fits a Gaussian-process surrogate to the observed objective
//! values. The surrogate predicts the objective and its uncertainty. Each iteration decides which design to evaluate
//! next: the design where the expected improvement over the best observed value is largest. The expected improvement
//! averages the possible improvements under the surrogate prediction. It is large where the prediction is low or
//! uncertain, so the search balances the use of the current model against the exploration of unknown regions.
//! Each iteration searches the expected improvement from 100 random starts, one local acquisition search per start,
//! so the six iterations run 600 acquisition searches. Fewer starts cost less, but they draw other random starts
//! and can miss the best peak of the expected improvement, so the run can select other designs.
//! The search draws from its own seeded generator, so every run prints the same decisions. Native seeds do not
//! reproduce the NumPy draws of DesignOptPy, so the selected designs differ from those of the DesignOptPy lesson.
//! "Box feasible" in the printed result refers to the bounds of the optimization problem only; the Forrester
//! problem has no other constraint.
//!
//! A plain run records its console lines and saves the Bayesian progress frames `bayesian_frame_0.svg` to
//! `bayesian_frame_6.svg` in a new run folder below `RESULTS`, then opens the figure index. Frame 0 shows the
//! initial data. Frame `k` shows the surrogate after iteration `k` and, below it, the expected improvement that
//! chose the design of that iteration.
//!
//! Options: `--no-show` keeps the viewer closed. `--no-save` writes no file. `--output DIRECTORY` creates the run
//! folder below DIRECTORY instead of `RESULTS`. `--help` lists the options.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Display;

use designopt_core::{DesignBox, Result, format_general};
use designopt_examples::bayesian_progress::{BayesianProgressOptions, bayesian_progress_1d};
use designopt_examples::{Capabilities, PANEL_SIZE, RunOptions, say, unit_disk};
use designopt_plotting::PlotOptions;
use designopt_point::bayesian::{AcquisitionFunction, BayesianOptions, bayesian_optimization};
use designopt_point::nelder_mead::{NelderMeadOptions, nelder_mead};
use designopt_point::population::PopulationProblem;
use designopt_point::{LimitedMemoryBfgsOptions, PointBounds, limited_memory_bfgs};
use designopt_sso::{BoxSsoOptions, optimize_box_seeded};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Squared distance to `[0.25, -0.5]`. Its gradient is twice the offset from that point.
fn quadratic(point: ArrayView1<'_, f64>) -> Result<f64> {
    Ok((point[0] - 0.25).powi(2) + (point[1] + 0.5).powi(2))
}

/// Return the Forrester et al. (2008) function `(6x - 2)^2 sin(12x - 4)` of one design coordinate.
///
/// Input: a design with one finite coordinate `x`; the lesson searches `[0, 1]`. Output: the finite objective
/// value. On `[0, 1]`, a fine grid locates the global minimum near `x = 0.7572` with value `-6.0207`, and a local
/// minimum near `x = 0.14`. The oscillation of the sine creates these distinct minima.
fn forrester(point: ArrayView1<'_, f64>) -> Result<f64> {
    let x = point[0];
    Ok((6.0 * x - 2.0).powi(2) * (12.0 * x - 4.0).sin())
}

/// Return the text of `value`, or `unavailable` when the result holds no value.
fn or_unavailable(value: Option<impl Display>) -> String {
    value.map_or_else(|| "unavailable".to_owned(), |value| value.to_string())
}

/// Return `value` with six significant digits (the `%.6g` text of DesignOptPy), or `unavailable` for `None`.
///
/// Input: any `f64`, or `None` when the result holds no value. Output: the number text, for example `-6.02067`
/// or `1.21942e-15`. A very small value then keeps its exponent instead of a long run of zeros.
fn number_or_unavailable(value: Option<f64>) -> String {
    or_unavailable(value.map(|value| format_general(value, 6)))
}

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str =
    "Read the retained decision records of four optimizers on problems with known answers.";

/// Print selected decisions of each method. The numbers come from retained records, not from re-running a method.
///
/// The Bayesian result is random evidence, not an analytic check, so the lesson prints the known minima beside it
/// and returns no error when the search ends elsewhere. A saved run also draws the Bayesian frames from the
/// retained models. The objective curve of the frames evaluates the Forrester function on a grid of 1000 designs;
/// these calls lie outside the solver counts.
fn main() -> Result<()> {
    // The lesson always retains history, so it has no `--diagnostics` option.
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
    let bounds = PointBounds::new(array![-2.0, -2.0], array![2.0, 2.0])?;
    let start = array![1.5, 1.5];

    // Limited-memory BFGS: a pair of design and gradient changes enters memory only if its curvature is positive.
    let mut gradient =
        |point: ArrayView1<'_, f64>| Ok(array![2.0 * (point[0] - 0.25), 2.0 * (point[1] + 0.5)]);
    let bfgs = limited_memory_bfgs(
        &mut quadratic,
        start.view(),
        &bounds,
        &LimitedMemoryBfgsOptions {
            retain_history: true,
            ..Default::default()
        },
        Some(&mut gradient),
        None,
    )?;
    say!(
        out,
        "L-BFGS: {} at {}; success {}",
        bfgs.status.as_str(),
        bfgs.point,
        bfgs.success
    );
    for record in bfgs.history.iter().take(3) {
        say!(
            out,
            "  step {}: accepted multiplier {:.4}, curvature {:?}, pair kept {}, memory size {}",
            record.iteration,
            record.step_size,
            record.curvature,
            record.update_applied,
            record.next_memory_size
        );
    }

    // Nelder-Mead: each update reflects, expands, contracts, or shrinks the simplex, depending on trial values.
    let simplex = nelder_mead(
        &mut quadratic,
        start.view(),
        &bounds,
        None,
        &NelderMeadOptions {
            retain_history: true,
            ..Default::default()
        },
        None,
    )?;
    say!(
        out,
        "Nelder-Mead: {} at {}; success {}",
        simplex.status.as_str(),
        simplex.point,
        simplex.success
    );
    for record in simplex.history.iter().take(3) {
        say!(
            out,
            "  update {}: {:?}, simplex diameter {:.4}, objective spread {:.4}",
            record.iteration,
            record.operation,
            record.simplex_diameter,
            record.objective_spread
        );
    }

    // Box search: the growth rate update rule explains why the next exploration step is larger or smaller.
    let domain = DesignBox::new(array![-1.2, -1.2], array![1.2, 1.2])?;
    let initial = DesignBox::new(array![0.0, 0.0], array![0.0, 0.0])?;
    let options = BoxSsoOptions {
        number_samples: 100,
        maximum_iterations: Some(6),
        retain_history: true,
        ..Default::default()
    };
    let result = optimize_box_seeded(&mut unit_disk, &initial, &domain, &options, 3)?;
    say!(out, "Box search: {:?}", result.termination_reason);
    for record in &result.iterations {
        say!(
            out,
            "  {:?} {}: purity {:.3}, growth rate {:?}, next-rate decision {:?}, rolled back {}",
            record.phase,
            record.iteration,
            record.purity,
            record.growth_rate,
            record.growth_rate_update,
            record.rolled_back
        );
    }

    // Bayesian optimization: the next design maximizes the expected improvement of the surrogate.
    let interval = DesignBox::new(array![0.0], array![1.0])?;
    let mut objective = forrester;
    // Each iteration maximizes the expected improvement from `trial_batch_size` random starts, with one local
    // acquisition search (the native sequential quadratic programming method) per start: 6 * 100 = 600
    // acquisition searches here. The count trades search cost against the chance to miss the best peak of the
    // expected improvement. 100 is the library default; a smaller count is faster, but it draws other random
    // starts and can select other designs.
    // The defaults `retain_surrogates: true`, `retain_trial_points: true`, `history_stride: 1`, and
    // `history_limit: None` keep every record and every fitted model. The progress frames need them.
    let bayesian = bayesian_optimization(
        &mut PopulationProblem::new(&mut objective, &interval),
        Some(array![[0.5]].view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &BayesianOptions {
            max_iterations: 6,
            initial_evaluations: 4,
            trial_batch_size: 100,
            ..BayesianOptions::default()
        },
    )?;
    say!(
        out,
        "Bayesian optimization: {} at {}; objective {}; success {}; box feasible {}",
        bayesian.status.as_str(),
        bayesian.point,
        number_or_unavailable(bayesian.objective_value),
        bayesian.success,
        or_unavailable(bayesian.feasible)
    );
    say!(
        out,
        "Bayesian optimization: the next design maximizes the expected improvement."
    );
    // The first retained record holds the design that the first acquisition chose and the scores of its candidates.
    let first = bayesian.history.first();
    let first_design = first
        .filter(|record| record.evaluated_points.nrows() > 0)
        .map(|record| record.evaluated_points.row(0).to_string());
    let largest_improvement = first.and_then(|record| {
        record
            .predicted_improvement
            .iter()
            .copied()
            .reduce(f64::max)
    });
    say!(
        out,
        "Bayesian optimization: first evaluated design {} and the largest expected improvement {}",
        or_unavailable(first_design),
        number_or_unavailable(largest_improvement)
    );
    say!(
        out,
        "Known minima: global near x = 0.7572 (value -6.0207), local near x = 0.14"
    );
    if out.folder().is_some() {
        // Frame 0 shows the initial data; frame k shows iteration k. The file names use the zero-based frame index.
        let frames = bayesian_progress_1d(
            &bayesian,
            &interval,
            Some(&mut objective),
            &mut AcquisitionFunction::default(),
            &BayesianProgressOptions::default(),
            // The progress frames keep their panel size: the panel count sets the frame.
            &PlotOptions {
                width: PANEL_SIZE[0],
                height: PANEL_SIZE[1],
                ..PlotOptions::default()
            },
        )?;
        for (index, frame) in frames.iter().enumerate() {
            out.write_svg(&format!("bayesian_frame_{index}.svg"), &frame.plot)?;
        }
    }
    out.finish()
}
