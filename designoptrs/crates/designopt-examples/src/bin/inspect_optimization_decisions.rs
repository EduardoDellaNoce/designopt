//! Read the retained decision records of three optimizers on problems with known answers.
//! From `designoptrs`: `cargo run -p designopt-examples --bin inspect_optimization_decisions`.
//!
//! Each optimizer keeps a history when asked. A history record states what the method decided and why.
//! The bounded quadratic `(x - 0.25)^2 + (y + 0.5)^2` has its minimum at `[0.25, -0.5]`.
//! Limited-memory BFGS records whether a curvature pair joined its memory.
//! Nelder-Mead records which simplex operation it chose.
//! Box search records its exploration rate and the rule that set the next rate.
//!
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, Result};
use designopt_examples::{Capabilities, RunOptions, say, unit_disk};
use designopt_point::nelder_mead::{NelderMeadOptions, nelder_mead};
use designopt_point::{LimitedMemoryBfgsOptions, PointBounds, limited_memory_bfgs};
use designopt_sso::{BoxSsoOptions, optimize_box_seeded};
use ndarray::{ArrayView1, array};

/// Squared distance to `[0.25, -0.5]`. Its gradient is twice the offset from that point.
fn quadratic(point: ArrayView1<'_, f64>) -> Result<f64> {
    Ok((point[0] - 0.25).powi(2) + (point[1] + 0.5).powi(2))
}

/// Print selected decisions of each method. The numbers come from retained records, not from re-running a method.
fn main() -> Result<()> {
    // The lesson always retains history, so it has no `--diagnostics` option.
    let out = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: false,
        },
    )?
    .start()?;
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
    out.finish()
}
