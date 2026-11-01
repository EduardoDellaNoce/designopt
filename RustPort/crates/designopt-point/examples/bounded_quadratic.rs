//! Solve a bounded quadratic with a stateful native objective and analytic gradient.
//! Run this example interactively to inspect progress and termination evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use designopt_point::{
    LimitedMemoryBfgsIteration, LimitedMemoryBfgsOptions, PointBounds, limited_memory_bfgs,
};
use ndarray::{ArrayView1, array};

/// Minimize a two-variable quadratic and print its bounded stationary result.
///
/// The first unconstrained coordinate optimum lies outside the finite design box.
/// Projection permits convergence at the upper face while the second coordinate remains free.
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
