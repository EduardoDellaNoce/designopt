//! Projected limited-memory Broyden-Fletcher-Goldfarb-Shanno optimization.
//!
//! The native solver owns projection, curvature safeguards, budgets, and convergence.

use super::support::*;
use crate::{Args, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::*;
use ndarray::{Array1, ArrayView1};

option_record!(LimitedMemoryBfgsOptions, "point" { memory_size, max_iterations, max_evaluations,
    gradient_tolerance, gradient_step, typical_x, curvature_tolerance, sufficient_decrease_fraction,
    step_contraction_factor, max_line_search_iterations, retain_history, history_stride, history_limit,
    gradient_relative_points, use_relative_step_size, evaluation_batch_size, retain_derivative_records });
value_record!(LimitedMemoryBfgsOptions {
    memory_size,
    max_iterations,
    max_evaluations,
    gradient_tolerance,
    gradient_step,
    typical_x,
    gradient_relative_points,
    use_relative_step_size,
    evaluation_batch_size,
    retain_derivative_records,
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
    gradient_record,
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
    constraint_violation,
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
    let (record, evaluation) = super::merit::split_evaluation(args.optional("options"))?;
    super::merit::require_constraints(args, evaluation.as_ref())?;
    let settings = record
        .as_ref()
        .map(LimitedMemoryBfgsOptions::read)
        .transpose()?
        .unwrap_or_default();
    let objective = args.callback("objective")?;
    let gradient = args
        .optional("gradient")
        .map(Value::as_callback)
        .transpose()?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = std::rc::Rc::new(Callbacks::new(context));
    let policy = super::merit::evaluation_options(evaluation.as_ref(), &callbacks)?;
    let rows = vectorized(args)?;
    let mut scalar = HostObjective {
        callbacks: &callbacks,
        callback: objective,
        vectorized: rows,
    };
    let mut residual = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?
        .map(|callback| HostConstraints {
            callbacks: &callbacks,
            callback,
            vectorized: rows,
        });
    let mut nonlinear = residual
        .as_mut()
        .map(|residual| super::constrained::nonlinear_constraints(args, residual))
        .transpose()?;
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
    let gradient_hook = gradient.map(|_| &mut derivative as &mut dyn Gradient);
    let progress_hook = progress.map(|_| &mut observer as &mut ProgressCallback<'_>);
    // With constraints, the native solver minimizes the merit of the evaluation policy and qualifies the design.
    let result = match nonlinear.as_mut() {
        Some(nonlinear) => limited_memory_bfgs_with_constraints(
            &mut scalar,
            initial.view(),
            &domain,
            nonlinear,
            &settings,
            &policy,
            gradient_hook,
            progress_hook,
        ),
        None => limited_memory_bfgs(
            &mut scalar,
            initial.view(),
            &domain,
            &settings,
            gradient_hook,
            progress_hook,
        ),
    };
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
                k("constraints", K::Any, "None"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("nonfinite_policy", K::Text, "error"),
            ]
        },
        "Minimize a finite scalar with projected limited-memory BFGS. Gradient scopes expose point.objective(vector)->real. Return native diagnostics; convergence establishes local box stationarity only. With vectorized=True the objective receives one matrix of design rows per call and returns one value per row; derivative stencils then form one call. Options include gradient_relative_points, use_relative_step_size, evaluation_batch_size, and retain_derivative_records; iterations report gradient_record, and the result reports constraint_violation. With a constraints callback (ConstraintResiduals replies, physical tolerances, and nonfinite_policy as in optimize_constrained), the solver minimizes the merit of options.evaluation (an EvaluationOptions record; default: the raw objective) and qualifies the returned design with the residuals; a supplied gradient is then the merit gradient. options.evaluation and tolerances without constraints fail.",
        solve,
    );
}
