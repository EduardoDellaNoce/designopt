//! Native residual, trust-region, and bounded simplex workflows.
use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::constrained::ConstraintResiduals;
use designopt_point::differentiation::{
    Hessian, HessianVectorDifference, HessianVectorFunction, ObjectiveHessian,
    hessian_vector_product,
};
use designopt_point::dogbox::*;
use designopt_point::least_squares::*;
use designopt_point::nelder_mead::*;
use designopt_point::trust_region::*;
use designopt_point::trust_region_reflective::*;
use designopt_point::{Gradient, Objective, ObjectiveGradient};
use ndarray::{Array1, Array2, ArrayView1};
evidence_record!(TrustRegionIteration);
evidence_record!(TrustRegionResult);
evidence_record!(LeastSquaresTrial);
evidence_record!(LeastSquaresIteration);
evidence_record!(LeastSquaresResult);
evidence_record!(DogboxIteration);
evidence_record!(LeastSquaresResult<DogboxIteration>);
evidence_record!(TrustRegionReflectiveIteration);
evidence_record!(LeastSquaresResult<TrustRegionReflectiveIteration>);
evidence_record!(NelderMeadTrial, evaluation);
evidence_record!(NelderMeadIteration, evaluation, trial_evaluations);
evidence_record!(
    NelderMeadResult,
    final_constraints,
    initial_simplex_evaluations,
    history
);
value_name!(CgStopReason, NelderMeadOperation);

impl FromValue for TrustRegionHessian {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "hessian",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

impl FromValue for TrustRegionSubproblem {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "subproblem",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

impl FromValue for HessianVectorDifference {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "hessian_vector_difference",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

impl FromValue for LeastSquaresLoss {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "loss",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

named_enum!(ReflectiveSubproblem { "exact" => Exact, "two-dimensional" => TwoDimensional });
option_alias_record!(LeastSquaresOptions, "LeastSquaresOptions" {
    "loss" => loss, "loss_scale" => loss_scale, "max_iterations" => max_iterations,
    "max_evaluations" => max_evaluations, "gradient_tolerance" => gradient_tolerance,
    "step_tolerance" => step_tolerance, "jacobian_step" => jacobian_step,
    "first_derivative_stencil" => jacobian_stencil, "rank_tolerance" => rank_tolerance,
    "retain_history" => retain_history, "retain_derivatives" => retain_derivatives,
    "history_stride" => history_stride, "history_limit" => history_limit,
    "jacobian_relative_points" => jacobian_relative_points, "typical_x" => typical_x,
    "use_relative_step_size" => use_relative_step_size, "evaluation_batch_size" => evaluation_batch_size,
    "retain_derivative_records" => retain_derivative_records });
option_record!(DogboxOptions, "dogbox" { common, initial_radius, maximum_radius, acceptance_threshold });
option_record!(TrustRegionReflectiveOptions, "trust-region-reflective" { common, initial_radius, maximum_radius, acceptance_threshold, subproblem });
option_record!(GaussNewtonOptions, "gauss-newton" { common, max_backtracks, sufficient_decrease_fraction, step_contraction_factor });
option_record!(LevenbergMarquardtOptions, "levenberg-marquardt" { common, initial_damping,
    minimum_damping, maximum_damping, damping_increase, damping_decrease, acceptance_threshold });
option_record!(TrustRegionOptions, "TrustRegionOptions" { max_iterations, max_evaluations,
    gradient_tolerance, gradient_step, hessian, hessian_step, typical_x, initial_radius, maximum_radius,
    minimum_radius, acceptance_threshold, subproblem, cg_tolerance, gltr_tolerance, retain_history, retain_derivatives,
    history_stride, history_limit,
    gradient_relative_points, hessian_relative_points, hessian_differences, hessian_vector_difference, use_relative_step_size,
    evaluation_batch_size, retain_derivative_records });
option_record!(NelderMeadOptions, "NelderMeadOptions" { max_iterations, max_evaluations,
    initial_step, point_tolerance, objective_tolerance, reflection, expansion, contraction,
    shrink, rank_check_interval, defer_constraint_witness, retain_history, retain_simplex,
    retain_trials, history_stride, history_limit,
    retain_evaluations });

/// Minimize a residual cost with a native nonlinear least-squares method.
/// Optional Jacobians are residual-by-variable matrices. Return stationarity, counts, and history.
fn least(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let method = args.text("method")?;
    const METHODS: &[&str] = &[
        "gauss-newton",
        "levenberg-marquardt",
        "dogbox",
        "trust-region-reflective",
    ];
    let method = designopt_core::choice!(method, METHODS).ok_or_else(|| {
        BridgeError::invalid(designopt_core::choice_names::unknown_choice(
            "method", method, METHODS,
        ))
    })?;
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
    let derivative = jacobian.map(|_| &mut derivative as &mut dyn Jacobian);
    // A partial common record must preserve the method's own probe batch default.
    let common = args
        .optional("options")
        .map(|v| v.field("common"))
        .transpose()?
        .flatten();
    macro_rules! run {
        ($solve:ident, $options:ty, $iteration:ty) => {{
            let mut controls = options::<$options>(args)?;
            if let Some(fields) = common
                && fields.field("evaluation_batch_size")?.is_none()
            {
                controls.common.evaluation_batch_size =
                    <$options>::default().common.evaluation_batch_size;
            }
            let mut observer = |record: &$iteration| {
                callbacks.observe(progress.expect("supplied progress"), record.value())
            };
            let observer = progress.map(|_| &mut observer as &mut dyn FnMut(&$iteration) -> bool);
            callbacks
                .finish($solve(
                    &mut residual,
                    initial.view(),
                    domain.as_ref(),
                    &controls,
                    derivative,
                    observer,
                ))?
                .value()
        }};
    }
    let result = match method {
        "gauss-newton" => run!(gauss_newton, GaussNewtonOptions, LeastSquaresIteration),
        "levenberg-marquardt" => run!(
            levenberg_marquardt,
            LevenbergMarquardtOptions,
            LeastSquaresIteration
        ),
        "dogbox" => run!(dogbox, DogboxOptions, DogboxIteration),
        "trust-region-reflective" => run!(
            trust_region_reflective,
            TrustRegionReflectiveOptions,
            TrustRegionReflectiveIteration
        ),
        _ => unreachable!("checked least-squares method"),
    };
    let Value::Record(mut record) = result else {
        unreachable!("result record")
    };
    record.push(("method".into(), method.value()));
    Ok(Value::Record(record))
}

/// Apply an analytic Hessian product or difference the supplied gradient along a vector.
fn product(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let point = Array1::read(args.required("point")?)?;
    let vector = Array1::read(args.required("vector")?)?;
    let domain = args.optional("bounds").map(bounds).transpose()?;
    let base = args
        .optional("gradient_at_point")
        .map(Array1::read)
        .transpose()?;
    let difference = args
        .optional("difference")
        .map(HessianVectorDifference::read)
        .transpose()?
        .unwrap_or_default();
    let analytic = args
        .optional("hessian_vector_function")
        .map(Value::as_callback)
        .transpose()?;
    let gradient = args
        .optional("gradient")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let mut apply = |x: ArrayView1<'_, f64>, v: ArrayView1<'_, f64>| {
        callbacks.call(
            analytic.expect("supplied product"),
            vec![x.value(), v.value()],
            None,
        )
    };
    let mut probe = |x: ArrayView1<'_, f64>| {
        callbacks.call(gradient.expect("supplied gradient"), vec![x.value()], None)
    };
    let result = hessian_vector_product(
        point.view(),
        vector.view(),
        analytic.map(|_| &mut apply as &mut HessianVectorFunction<'_>),
        gradient.map(|_| &mut probe as &mut dyn Gradient),
        base.as_ref().map(|x| x.view()),
        domain.as_ref(),
        difference,
    );
    Ok(callbacks.finish(result)?.value())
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
    let product = args
        .optional("hessian_vector_function")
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
    let mut apply = |x: ArrayView1<'_, f64>, v: ArrayView1<'_, f64>| {
        callbacks.call(
            product.expect("supplied product"),
            vec![x.value(), v.value()],
            None,
        )
    };
    let product_hook = product.map(|_| &mut apply as &mut HessianVectorFunction<'_>);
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
            product_hook,
            progress_hook,
        ),
        None => trust_region(
            &mut scalar,
            initial.view(),
            &domain,
            &settings,
            gradient_hook,
            hessian_hook,
            product_hook,
            progress_hook,
        ),
    };
    Ok(callbacks.finish(result)?.value())
}

/// Minimize a scalar with native bounded Nelder-Mead updates and optional physical constraints.
/// Geometric contraction does not prove stationarity.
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
        "Minimize a residual cost with gauss-newton, levenberg-marquardt, dogbox or trust-region-reflective. In common, loss is linear (default), huber, soft-l1, cauchy or arctan. Positive finite loss_scale defaults to 1. The reflective method tests a scaled gradient inside the bounds. Other methods test the projected gradient. Dogbox and reflective trials take initial_radius, maximum_radius and acceptance_threshold. Reflective subproblem is exact (default) or two-dimensional.",
        least,
    );
    add(
        registry,
        "hessian_vector_product",
        const {
            &[
                p("point", K::RealArray),
                p("vector", K::RealArray),
                k("hessian_vector_function", K::Any, "None"),
                k("gradient", K::Any, "None"),
                k("gradient_at_point", K::Any, "None"),
                k("bounds", K::Any, "None"),
                k("difference", K::Text, "one-sided"),
            ]
        },
        "Apply the Hessian to a finite vector. Supply either hessian_vector_function(point, vector) or gradient(point). Gradient differences use one-sided or central probes inside bounds. A cached gradient_at_point saves a call.",
        product,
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
                k("hessian_vector_function", K::Any, "None"),
                k("progress", K::Any, "None"),
                k("constraints", K::Any, "None"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("nonfinite_policy", K::Text, "error"),
            ]
        },
        "Trust-region optimization. options.subproblem selects steihaug-cg (default), dogleg, more-sorensen or gltr. Dogleg and more-sorensen need a dense model. Dogleg reports subproblem_fallback when Cholesky fails. For more-sorensen, ball_optimal checks the actual step. For gltr, gltr_tolerance controls the Lanczos residual test and subspace_converged refers only to the reduced problem. Supply hessian_vector_function(point, vector) or set options.hessian_vector_difference to one-sided or central with a gradient callback for matrix-free trials. Gradient and dense Hessian scopes expose point.objective(vector)->real. Return actual counts, final radius, stationarity, and history. Options include gradient_relative_points, hessian_relative_points, hessian_differences (objective-four-probe, objective-two-probe, or gradient-differences; see the native HessianDifferences), use_relative_step_size, evaluation_batch_size, and retain_derivative_records; iterations report gradient_record and hessian_record, and the result reports constraint_violation. With a constraints callback (ConstraintResiduals replies, physical tolerances, and nonfinite_policy as in optimize_constrained), the method minimizes the merit of options.evaluation (an EvaluationOptions record; default: the raw objective) and qualifies the returned design with the residuals. options.evaluation and tolerances without constraints fail.",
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
        "Bounded simplex optimization of the raw objective. A positive options.rank_check_interval sets the spacing of rank checks. Longer intervals can delay a rebuild. Set options.defer_constraint_witness to true to reserve one constraint row and check only the returned vertex. Geometric convergence does not certify stationarity.",
        simplex,
    );
}
