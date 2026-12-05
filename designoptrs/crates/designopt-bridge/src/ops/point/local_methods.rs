//! Native residual, trust-region, and bounded simplex workflows.
use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::constrained::ConstraintResiduals;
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
    gradient_record,
    hessian_record,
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
    constraint_violation,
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
    jacobian_record,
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
    final_damping,
    elapsed_seconds,
    history
});
value_record!(NelderMeadTrial {
    point,
    objective_value,
    evaluation
});
value_record!(NelderMeadIteration {
    iteration,
    point,
    objective_value,
    evaluation,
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
    constraint_violation,
    message,
    n_iterations,
    counts,
    free_coordinates,
    simplex_diameter,
    objective_spread,
    simplex,
    simplex_objectives,
    initial_simplex,
    initial_simplex_objectives,
    initial_simplex_evaluations,
    elapsed_seconds,
    history
});
value_name!(CgStopReason, NelderMeadOperation);

option_record!(LeastSquaresOptions, "LeastSquaresOptions" { max_iterations, max_evaluations,
    gradient_tolerance, step_tolerance, jacobian_step, rank_tolerance, retain_history, retain_derivatives,
    history_stride, history_limit,
    jacobian_relative_points, typical_x, use_relative_step_size, evaluation_batch_size, retain_derivative_records });
option_record!(GaussNewtonOptions, "gauss-newton" { common, max_backtracks, sufficient_decrease_fraction, step_contraction_factor });
option_record!(LevenbergMarquardtOptions, "levenberg-marquardt" { common, initial_damping,
    minimum_damping, maximum_damping, damping_increase, damping_decrease, acceptance_threshold });
option_record!(TrustRegionOptions, "TrustRegionOptions" { max_iterations, max_evaluations,
    gradient_tolerance, gradient_step, hessian_step, typical_x, initial_radius, maximum_radius,
    minimum_radius, acceptance_threshold, cg_tolerance, retain_history, retain_derivatives,
    history_stride, history_limit,
    gradient_relative_points, hessian_relative_points, hessian_differences, use_relative_step_size,
    evaluation_batch_size, retain_derivative_records });
option_record!(NelderMeadOptions, "NelderMeadOptions" { max_iterations, max_evaluations,
    initial_step, point_tolerance, objective_tolerance, reflection, expansion, contraction,
    shrink, retain_history, retain_simplex, retain_trials, history_stride, history_limit,
    retain_evaluations });

/// Minimize half the squared residual norm with native Gauss-Newton or Levenberg-Marquardt.
/// Optional Jacobians are residual-by-variable matrices. Return stationarity, counts, and history.
fn least(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let method = args.text("method")?;
    let method =
        designopt_core::choice!(method, ["gauss-newton", "levenberg-marquardt"]).unwrap_or(method);
    if !matches!(method, "gauss-newton" | "levenberg-marquardt") {
        return Err(BridgeError::invalid(
            "method must be gauss-newton or levenberg-marquardt",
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
    let result = if method == "gauss-newton" {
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
    let (record, evaluation) = super::merit::split_evaluation(args.optional("options"))?;
    super::merit::require_constraints(args, evaluation.as_ref())?;
    let settings = record
        .as_ref()
        .map(TrustRegionOptions::read)
        .transpose()?
        .unwrap_or_default();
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
    let callbacks = std::rc::Rc::new(Callbacks::new(context));
    let policy = super::merit::evaluation_options(evaluation.as_ref(), &callbacks)?;
    let mut scalar =
        |point: ArrayView1<'_, f64>| callbacks.call(objective, vec![point.value()], None);
    let mut residual = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?
        .map(|callback| HostConstraints {
            callbacks: &callbacks,
            callback,
            vectorized: false,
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
    let gradient_hook = gradient.map(|_| &mut derivative as &mut dyn Gradient);
    let hessian_hook = hessian.map(|_| &mut second as &mut dyn Hessian);
    let progress_hook = progress.map(|_| &mut observer as &mut TrustRegionProgressCallback<'_>);
    // With constraints, the native method minimizes the merit of the evaluation policy and qualifies the design.
    let result = match nonlinear.as_mut() {
        Some(nonlinear) => trust_region_with_constraints(
            &mut scalar,
            initial.view(),
            &domain,
            nonlinear,
            &settings,
            &policy,
            gradient_hook,
            hessian_hook,
            progress_hook,
        ),
        None => trust_region(
            &mut scalar,
            initial.view(),
            &domain,
            &settings,
            gradient_hook,
            hessian_hook,
            progress_hook,
        ),
    };
    Ok(callbacks.finish(result)?.value())
}

/// Minimize a scalar with native bounded Nelder-Mead updates and optional physical constraints.
/// Native vertices keep accepted residual witnesses. Geometric contraction does not prove stationarity.
fn simplex(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let domain = bounds(args.required("bounds")?)?;
    let initial = Array1::read(args.required("initial_point")?)?;
    let settings = options::<NelderMeadOptions>(args)?;
    let objective = args.callback("objective")?;
    let constraints = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?;
    if constraints.is_none() {
        super::constrained::reject_unused_tolerances(args)?;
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
        .map(|_| super::constrained::nonlinear_constraints(args, &mut residual))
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
        "Minimize half the squared finite residual norm. Select gauss-newton or levenberg-marquardt. Only verified projected J.T*r stationarity gives success. Return counts and optional diagnostics.",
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
                k("constraints", K::Any, "None"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("nonfinite_policy", K::Text, "error"),
            ]
        },
        "Native truncated-CG trust-region optimization. Derivative scopes expose point.objective(vector)->real. Return actual counts, final radius, stationarity, and history. Options include gradient_relative_points, hessian_relative_points, hessian_differences (objective-four-probe, objective-two-probe, or gradient-differences; see the native HessianDifferences), use_relative_step_size, evaluation_batch_size, and retain_derivative_records; iterations report gradient_record and hessian_record, and the result reports constraint_violation. With a constraints callback (ConstraintResiduals replies, physical tolerances, and nonfinite_policy as in optimize_constrained), the method minimizes the merit of options.evaluation (an EvaluationOptions record; default: the raw objective) and qualifies the returned design with the residuals. options.evaluation and tolerances without constraints fail.",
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
                k("nonfinite_policy", K::Text, "error"),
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
