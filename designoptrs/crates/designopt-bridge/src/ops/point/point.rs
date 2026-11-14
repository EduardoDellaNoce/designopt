//! Projected limited-memory Broyden-Fletcher-Goldfarb-Shanno optimization.
//!
//! The native solver owns projection, curvature safeguards, budgets, and convergence.

use super::support::*;
use crate::{Args, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::*;
use ndarray::{Array1, ArrayView1};

option_record!(LimitedMemoryBfgsOptions, "point" { memory_size, max_iterations, max_evaluations,
    gradient_tolerance, gradient_step, typical_x, curvature_tolerance, sufficient_decrease_fraction,
    step_contraction_factor, max_line_search_iterations, retain_history, history_stride, history_limit });
value_record!(LimitedMemoryBfgsOptions {
    memory_size,
    max_iterations,
    max_evaluations,
    gradient_tolerance,
    gradient_step,
    typical_x,
    curvature_tolerance,
    sufficient_decrease_fraction,
    step_contraction_factor,
    max_line_search_iterations,
    retain_history,
    history_stride,
    history_limit
});
value_record!(LimitedMemoryBfgsIteration {
    iteration,
    starting_point,
    point,
    objective_value,
    gradient,
    search_direction,
    step_size,
    line_search,
    memory,
    initial_inverse_scale,
    memory_reset,
    descent_fallback,
    discarded_search_direction,
    discarded_line_search,
    curvature,
    update_applied,
    next_memory_size,
    projected_gradient_norm,
    counts,
    elapsed_seconds
});
value_record!(OptimizationResult {
    point,
    objective_value,
    initial_point,
    initial_objective_value,
    status,
    solver_status,
    success,
    feasible,
    message,
    n_iterations,
    counts,
    projected_gradient_norm,
    elapsed_seconds,
    history
});

/// Return native defaults, including unavailable budgets and scalar/vector derivative controls.
fn defaults(_: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(LimitedMemoryBfgsOptions::default().value())
}

/// Minimize a finite scalar over PointBounds with optional derivatives and progress.
/// Return native status, exact counts, stationarity, elapsed time, and retained history.
fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let domain = bounds(args.required("bounds")?)?;
    let initial = Array1::read(args.required("initial_point")?)?;
    let settings = options::<LimitedMemoryBfgsOptions>(args)?;
    let objective = args.callback("objective")?;
    let gradient = args
        .optional("gradient")
        .map(Value::as_callback)
        .transpose()?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let mut scalar = HostObjective {
        callbacks: &callbacks,
        callback: objective,
        vectorized: vectorized(args)?,
    };
    let mut derivative = ObjectiveGradient::new(
        |objective: &mut dyn Objective, point: ArrayView1<'_, f64>| {
            super::support::derivative::<Array1<f64>>(
                &callbacks,
                gradient.expect("supplied gradient"),
                objective,
                point,
                &domain,
            )
        },
    );
    let mut observer = |record: &LimitedMemoryBfgsIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    let result = limited_memory_bfgs(
        &mut scalar,
        initial.view(),
        &domain,
        &settings,
        gradient.map(|_| &mut derivative as &mut dyn Gradient),
        progress.map(|_| &mut observer as &mut ProgressCallback<'_>),
    );
    Ok(callbacks.finish(result)?.value())
}

/// Register native limited-memory BFGS and its default options without foundation duplicates.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "limited_memory_bfgs_defaults",
        &[],
        "Return native limited-memory BFGS defaults.",
        defaults,
    );
    add(
        registry,
        "limited_memory_bfgs",
        const {
            &[
                p("objective", K::Callback),
                p("initial_point", K::RealArray),
                p("bounds", K::Object),
                k("options", K::Any, "None"),
                k("gradient", K::Any, "None"),
                k("progress", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
            ]
        },
        "Minimize a finite scalar with projected limited-memory BFGS. Gradient scopes expose point.objective(vector)->real. Return native diagnostics; convergence establishes local box stationarity only. With vectorized=True the objective receives one matrix of design rows per call and returns one value per row; derivative stencils then form one call.",
        solve,
    );
}
