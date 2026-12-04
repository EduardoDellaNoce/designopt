//! Minimize a bounded quadratic with projected limited-memory BFGS and an analytic gradient.
//!
//! The objective is `(x0 - 3)^2 + 3 (x1 + 0.5)^2` on the box `[-2, 1] x [-1, 2]`. Its
//! unconstrained minimum `(3, -0.5)` lies outside the box in `x0`, so the solution is
//! `(1, -0.5)`: `x0` stops at its upper bound and `x1` stays free. The example shows how a
//! projected method converges at a bound, where the gradient is not zero but the projected
//! gradient is. The objective closure counts its own calls, so it also shows that an objective
//! can hold mutable state.
//!
//! Run it from the `designoptrs` folder with
//! `cargo run -p designopt-point --example bounded_quadratic`.
//!
//! Each `step` line is one iteration: the objective value `f`, the number of stored curvature
//! pairs, and the objective calls so far. The last lines show the status and the `success` and
//! `feasibility` verdicts, the final point and objective, the projected gradient norm (near zero
//! at the solution), and the work and time. To experiment, move the box so that it holds
//! `(3, -0.5)`, or return `true` from the progress callback to stop early.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::{
    LimitedMemoryBfgsIteration, LimitedMemoryBfgsOptions, PointBounds, limited_memory_bfgs,
};
use ndarray::{ArrayView1, array};

/// Run the bounded solve and print its progress and result.
fn main() -> Result<()> {
    let bounds = PointBounds::new(array![-2.0, -1.0], array![1.0, 2.0])?;
    let mut calls = 0;
    let mut objective = |x: ArrayView1<'_, f64>| {
        calls += 1;
        Ok((x[0] - 3.0).powi(2) + 3.0 * (x[1] + 0.5).powi(2))
    };
    let mut gradient = |x: ArrayView1<'_, f64>| Ok(array![2.0 * (x[0] - 3.0), 6.0 * (x[1] + 0.5)]);
    let mut progress = |record: &LimitedMemoryBfgsIteration| {
        println!(
            "step {:2}: f={:.10}, pairs={}, objective calls={}",
            record.iteration,
            record.objective_value,
            record.next_memory_size,
            record.counts.objective
        );
        false
    };
    let result = limited_memory_bfgs(
        &mut objective,
        array![-1.0, 1.0].view(),
        &bounds,
        &LimitedMemoryBfgsOptions::default(),
        Some(&mut gradient),
        Some(&mut progress),
    )?;
    println!(
        "status={}, success={}, feasibility={:?}",
        result.status.as_str(),
        result.success,
        result.feasible
    );
    println!(
        "point={}, objective={:?}, projected gradient={:?}",
        result.point, result.objective_value, result.projected_gradient_norm
    );
    println!(
        "objective calls={}, gradient attempts={}, elapsed={:.6}s",
        calls, result.counts.gradient, result.elapsed_seconds
    );
    Ok(())
}
