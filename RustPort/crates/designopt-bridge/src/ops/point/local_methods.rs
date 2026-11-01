//! Native residual, trust-region, and bounded simplex workflows.
use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::constrained::{ConstraintResiduals, NonlinearConstraints};
use designopt_point::differentiation::{Hessian, ObjectiveHessian};
use designopt_point::least_squares::*;
use designopt_point::nelder_mead::*;
use designopt_point::trust_region::*;
use designopt_point::{Gradient, Objective, ObjectiveGradient};
use ndarray::{Array1, Array2, ArrayView1};
value_record!(TrustRegionIteration {
    iteration,
    starting_point,
    point,
    objective_value,
    gradient,
    hessian,
    trial_point,
    trial_objective_value,
    search_direction,
    trust_radius,
    next_trust_radius,
    predicted_reduction,
    actual_reduction,
    reduction_ratio,
    step_accepted,
    cg_iterations,
    cg_stop_reason,
    used_cauchy_step,
    projected_gradient_norm,
    counts,
    elapsed_seconds
});
value_record!(TrustRegionResult {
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
    final_radius,
    elapsed_seconds,
    history
});
value_record!(LeastSquaresTrial {
    point,
    objective_value,
    step_size
});
value_record!(LeastSquaresIteration {
    iteration,
    starting_point,
    point,
    objective_value,
    residuals,
    jacobian,
    gradient,
    search_direction,
    step_size,
    step_accepted,
    descent_fallback,
    jacobian_rank,
    damping,
    next_damping,
    predicted_reduction,
    actual_reduction,
    agreement_ratio,
    trials,
    counts,
    elapsed_seconds
});
value_record!(LeastSquaresResult {
    point,
    final_residuals,
    objective_value,
    initial_point,
    initial_objective_value,
    status,
    solver_status,
    feasible,
    success,
    message,
    n_iterations,
    counts,
    gradient_norm,
    jacobian_rank,
    elapsed_seconds,
    history
});
value_record!(NelderMeadTrial {
    point,
    objective_value
});
value_record!(NelderMeadIteration {
    iteration,
    point,
    objective_value,
    starting_simplex,
    simplex,
    simplex_objectives,
    trial_evaluations,
    operation,
    simplex_diameter,
    objective_spread,
    counts,
    elapsed_seconds
});
value_record!(NelderMeadResult {
    point,
    objective_value,
    initial_point,
    initial_objective_value,
    final_constraints,
    status,
    solver_status,
    success,
    feasible,
    message,
    n_iterations,
    counts,
    free_coordinates,
    simplex_diameter,
    objective_spread,
    simplex,
    simplex_objectives,
    elapsed_seconds,
    history
});
value_name!(CgStopReason, NelderMeadOperation);

option_record!(LeastSquaresOptions, "LeastSquaresOptions" { max_iterations, max_evaluations,
    gradient_tolerance, step_tolerance, jacobian_step, rank_tolerance, retain_history, history_stride, history_limit });
option_record!(GaussNewtonOptions, "gauss_newton" { common, max_backtracks, sufficient_decrease_fraction, step_contraction_factor });
option_record!(LevenbergMarquardtOptions, "levenberg_marquardt" { common, initial_damping,
    minimum_damping, maximum_damping, damping_increase, damping_decrease, acceptance_threshold });
option_record!(TrustRegionOptions, "TrustRegionOptions" { max_iterations, max_evaluations,
    gradient_tolerance, gradient_step, hessian_step, typical_x, initial_radius, maximum_radius,
    minimum_radius, acceptance_threshold, cg_tolerance, retain_history, retain_derivatives,
    history_stride, history_limit });
option_record!(NelderMeadOptions, "NelderMeadOptions" { max_iterations, max_evaluations,
    initial_step, point_tolerance, objective_tolerance, reflection, expansion, contraction,
    shrink, retain_history, retain_simplex, retain_trials, history_stride, history_limit });

/// Minimize half the squared residual norm with native Gauss-Newton or Levenberg-Marquardt.
/// Optional Jacobians are residual-by-variable matrices. Return stationarity, counts, and history.
fn least(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let method = args.text("method")?;
    if !matches!(method, "gauss_newton" | "levenberg_marquardt") {
        return Err(BridgeError::invalid(
            "method must be gauss_newton or levenberg_marquardt",
        ));
    }
    let domain = args.optional("bounds").map(bounds).transpose()?;
    let initial = Array1::read(args.required("initial_point")?)?;
    let function = args.callback("residuals")?;
    let jacobian = args
        .optional("jacobian")
        .map(Value::as_callback)
        .transpose()?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let mut residual = |point: ArrayView1<'_, f64>| {
        callbacks.call::<Array1<f64>>(function, vec![point.value()], None)
    };
    let mut derivative = |point: ArrayView1<'_, f64>| {
        callbacks.call::<Array2<f64>>(
            jacobian.expect("supplied Jacobian"),
            vec![point.value()],
            None,
        )
    };
    let mut observer = |record: &LeastSquaresIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    let derivative = jacobian.map(|_| &mut derivative as &mut dyn Jacobian);
    let observer = progress.map(|_| &mut observer as &mut LeastSquaresProgressCallback<'_>);
    let result = if method == "gauss_newton" {
        gauss_newton(
            &mut residual,
            initial.view(),
            domain.as_ref(),
            &options::<GaussNewtonOptions>(args)?,
            derivative,
            observer,
        )
    } else {
        levenberg_marquardt(
            &mut residual,
            initial.view(),
            domain.as_ref(),
            &options::<LevenbergMarquardtOptions>(args)?,
            derivative,
            observer,
        )
    };
    let Value::Record(mut record) = callbacks.finish(result)?.value() else {
        unreachable!("result record")
    };
    record.push(("method".into(), method.value()));
    Ok(Value::Record(record))
}

/// Minimize a finite scalar with the native truncated conjugate-gradient trust model.
/// Analytic derivatives may request counted scalars. Native negative-curvature safeguards remain active.
fn trust(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let domain = bounds(args.required("bounds")?)?;
    let initial = Array1::read(args.required("initial_point")?)?;
    let settings = options::<TrustRegionOptions>(args)?;
    let objective = args.callback("objective")?;
    let gradient = args
        .optional("gradient")
        .map(Value::as_callback)
        .transpose()?;
    let hessian = args
        .optional("hessian")
        .map(Value::as_callback)
        .transpose()?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let mut scalar =
        |point: ArrayView1<'_, f64>| callbacks.call(objective, vec![point.value()], None);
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
    let mut observer = |record: &TrustRegionIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    Ok(callbacks
        .finish(trust_region(
            &mut scalar,
            initial.view(),
            &domain,
            &settings,
            gradient.map(|_| &mut derivative as &mut dyn Gradient),
            hessian.map(|_| &mut second as &mut dyn Hessian),
            progress.map(|_| &mut observer as &mut TrustRegionProgressCallback<'_>),
        ))?
        .value())
}

/// Minimize a scalar with native bounded Nelder-Mead updates and optional physical constraints.
/// Native vertices keep accepted residual witnesses. Geometric contraction does not prove stationarity.
fn simplex(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let domain = bounds(args.required("bounds")?)?;
    let initial = Array1::read(args.required("initial_point")?)?;
    let settings = options::<NelderMeadOptions>(args)?;
    let tolerances = super::constrained::tolerances(args)?;
    let objective = args.callback("objective")?;
    let constraints = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?;
    if constraints.is_none()
        && (!tolerances.inequality.is_empty() || !tolerances.equality.is_empty())
    {
        return Err(BridgeError::invalid(
            "nonlinear tolerances require a constraints callback",
        ));
    }
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let mut scalar =
        |point: ArrayView1<'_, f64>| callbacks.call(objective, vec![point.value()], None);
    let mut residual = |point: ArrayView1<'_, f64>| {
        callbacks.call::<ConstraintResiduals>(
            constraints.expect("supplied constraints"),
            vec![point.value()],
            None,
        )
    };
    let mut nonlinear = constraints
        .map(|_| NonlinearConstraints::new(&mut residual, tolerances))
        .transpose()?;
    let mut observer = |record: &NelderMeadIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    Ok(callbacks
        .finish(nelder_mead(
            &mut scalar,
            initial.view(),
            &domain,
            nonlinear.as_mut(),
            &settings,
            progress.map(|_| &mut observer as &mut NelderMeadProgressCallback<'_>),
        ))?
        .value())
}

/// Register all residual, trust-region, and bounded-simplex workflows.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "optimize_least_squares",
        const {
            &[
                p("method", K::Text),
                p("residuals", K::Callback),
                p("initial_point", K::RealArray),
                k("bounds", K::Any, "None"),
                k("options", K::Any, "None"),
                k("jacobian", K::Any, "None"),
                k("progress", K::Any, "None"),
            ]
        },
        "Minimize half the squared finite residual norm. Select gauss_newton or levenberg_marquardt. Only verified projected J.T*r stationarity gives success. Return counts and optional diagnostics.",
        least,
    );
    add(
        registry,
        "trust_region",
        const {
            &[
                p("objective", K::Callback),
                p("initial_point", K::RealArray),
                p("bounds", K::Object),
                k("options", K::Any, "None"),
                k("gradient", K::Any, "None"),
                k("hessian", K::Any, "None"),
                k("progress", K::Any, "None"),
            ]
        },
        "Native truncated-CG trust-region optimization. Derivative scopes expose point.objective(vector)->real. Return actual counts, final radius, stationarity, and history.",
        trust,
    );
    add(
        registry,
        "nelder_mead",
        const {
            &[
                p("objective", K::Callback),
                p("initial_point", K::RealArray),
                p("bounds", K::Object),
                k("constraints", K::Any, "None"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("options", K::Any, "None"),
                k("progress", K::Any, "None"),
            ]
        },
        "Native bounded simplex optimization with optional combined residuals. Each retained vertex preserves its physical witness. Geometric convergence does not certify stationarity.",
        simplex,
    );
}
