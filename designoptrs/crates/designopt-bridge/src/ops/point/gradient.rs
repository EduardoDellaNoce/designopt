//! Native gradient methods with distinct derivative, convergence, and progress controls.

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::differentiation::{Hessian, ObjectiveHessian};
use designopt_point::gradient_methods::*;
use designopt_point::{ConvergenceState, Gradient, Objective, ObjectiveGradient};
use ndarray::{Array1, Array2, ArrayView1};

option_record!(LocalOptions, "local gradient" { max_iterations, max_evaluations,
    objective_tolerance, gradient_tolerance, gradient_step, hessian_step, typical_x,
    curvature_tolerance, normalize_direction, line_search, retain_history, retain_derivatives,
    retain_line_search, history_stride, history_limit });
value_name!(GradientMethod);
value_record!(GradientIteration {
    iteration,
    starting_point,
    point,
    objective_value,
    gradient,
    search_direction,
    step_size,
    line_search,
    step_accepted,
    descent_fallback,
    conjugacy_coefficient,
    effective_coefficient,
    restarted,
    inverse_hessian,
    hessian,
    curvature,
    update_applied,
    hessian_shift,
    projected_gradient_norm,
    counts,
    elapsed_seconds
});
value_record!(GradientOptimizationResult {
    method,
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

/// Run the selected native method with optional derivative, line, conjugacy, and stop callbacks.
/// Return native stationarity and diagnostic records without inferring convergence from progress.
fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let method = args.text("method")?;
    if !matches!(
        method,
        "steepest-descent" | "conjugate-gradient" | "quasi-newton" | "modified-newton"
    ) {
        return Err(BridgeError::invalid("unknown native local gradient method"));
    }
    let gradient = args
        .optional("gradient")
        .map(Value::as_callback)
        .transpose()?;
    let hessian = args
        .optional("hessian")
        .map(Value::as_callback)
        .transpose()?;
    let convergence = args
        .optional("convergence")
        .map(Value::as_callback)
        .transpose()?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let conjugacy = args
        .optional("conjugacy_coefficient")
        .map(Value::as_callback)
        .transpose()?;
    let line = args
        .optional("line_search")
        .map(Value::as_callback)
        .transpose()?;
    if hessian.is_some() && method != "modified-newton" {
        return Err(BridgeError::invalid(
            "hessian requires method=modified-newton",
        ));
    }
    if conjugacy.is_some() && method != "conjugate-gradient" {
        return Err(BridgeError::invalid(
            "conjugacy_coefficient requires method=conjugate-gradient",
        ));
    }
    let domain = bounds(args.required("bounds")?)?;
    let initial = Array1::read(args.required("initial_point")?)?;
    let settings = options::<LocalOptions>(args)?;
    let callbacks = Callbacks::new(context);
    let objective = args.callback("objective")?;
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
    let mut second = ObjectiveHessian::new(
        |objective: &mut dyn Objective, point: ArrayView1<'_, f64>| {
            super::support::derivative::<Array2<f64>>(
                &callbacks,
                hessian.expect("supplied Hessian"),
                objective,
                point,
                &domain,
            )
        },
    );
    // The host callback keeps its arguments `(previous, next, iteration)` until the binding exposes the state.
    let mut stop = |state: &ConvergenceState<'_>| {
        callbacks
            .call::<bool>(
                convergence.expect("supplied convergence"),
                vec![
                    state.starting_objective_value.value(),
                    state.objective_value.value(),
                    state.iteration.value(),
                ],
                None,
            )
            .unwrap_or(true)
    };
    let mut observer = |record: &GradientIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    let mut coefficient = |current: ArrayView1<'_, f64>, previous: ArrayView1<'_, f64>| {
        callbacks.call::<f64>(
            conjugacy.expect("supplied conjugacy"),
            vec![current.value(), previous.value()],
            None,
        )
    };
    let mut custom_line = |objective: &mut dyn Objective,
                           point: ArrayView1<'_, f64>,
                           direction: ArrayView1<'_, f64>,
                           maximum: f64| {
        super::line_search::custom(
            &callbacks,
            line.expect("supplied line search"),
            objective,
            point,
            direction,
            maximum,
            &domain,
        )
    };
    let hooks = GradientCallbacks {
        gradient: gradient.map(|_| &mut derivative as &mut dyn Gradient),
        convergence: convergence.map(|_| &mut stop as &mut ConvergenceCallback<'_>),
        progress: progress.map(|_| &mut observer as &mut GradientProgressCallback<'_>),
    };
    let coefficient = conjugacy.map(|_| &mut coefficient as &mut ConjugacyCoefficientCallback<'_>);
    let second = hessian.map(|_| &mut second as &mut dyn Hessian);
    let result = if line.is_some() {
        match method {
            "steepest-descent" => steepest_descent_with_line_search(
                &mut scalar,
                initial.view(),
                &domain,
                &settings,
                hooks,
                &mut custom_line,
            ),
            "conjugate-gradient" => conjugate_gradient_with_line_search(
                &mut scalar,
                initial.view(),
                &domain,
                &settings,
                hooks,
                coefficient,
                &mut custom_line,
            ),
            "quasi-newton" => quasi_newton_with_line_search(
                &mut scalar,
                initial.view(),
                &domain,
                &settings,
                hooks,
                &mut custom_line,
            ),
            _ => modified_newton_with_line_search(
                &mut scalar,
                initial.view(),
                &domain,
                &settings,
                hooks,
                second,
                &mut custom_line,
            ),
        }
    } else {
        match method {
            "steepest-descent" => {
                steepest_descent(&mut scalar, initial.view(), &domain, &settings, hooks)
            }
            "conjugate-gradient" => conjugate_gradient(
                &mut scalar,
                initial.view(),
                &domain,
                &settings,
                hooks,
                coefficient,
            ),
            "quasi-newton" => quasi_newton(&mut scalar, initial.view(), &domain, &settings, hooks),
            _ => modified_newton(
                &mut scalar,
                initial.view(),
                &domain,
                &settings,
                hooks,
                second,
            ),
        }
    };
    Ok(callbacks.finish(result)?.value())
}

/// Register the complete native local gradient method dispatcher.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "optimize_gradient",
        const {
            &[
                p("method", K::Text),
                p("objective", K::Callback),
                p("initial_point", K::RealArray),
                p("bounds", K::Object),
                k("options", K::Any, "None"),
                k("gradient", K::Any, "None"),
                k("hessian", K::Any, "None"),
                k("convergence", K::Any, "None"),
                k("progress", K::Any, "None"),
                k("conjugacy_coefficient", K::Any, "None"),
                k("line_search", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
            ]
        },
        "Select steepest-descent, conjugate-gradient, quasi-newton, or modified-newton. Derivative and custom line scopes expose point.objective(vector)->real. Native verification owns stationarity and accepted observation reuse. With vectorized=True the objective receives one matrix of design rows per call and returns one value per row; derivative stencils then form one call.",
        solve,
    );
}
