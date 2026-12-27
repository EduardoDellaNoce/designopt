//! Native gradient methods with distinct derivative, convergence, and progress controls.

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::differentiation::{
    Hessian, HessianDifferences, InverseUpdateForm, ObjectiveHessian,
};
use designopt_point::gradient_methods::*;
use designopt_point::line_search::LineSearch;
use designopt_point::{ConvergenceState, Gradient, Objective, ObjectiveGradient};
use ndarray::{Array1, Array2, ArrayView1};
use std::rc::Rc;

option_record!(LocalOptions, "local gradient" { max_iterations, max_evaluations,
    objective_tolerance, gradient_tolerance, gradient_step, typical_x,
    normalize_direction, line_search, retain_history, retain_derivatives,
    retain_line_search, history_stride, history_limit,
    objective_relative_tolerance, gradient_relative_points, use_relative_step_size, evaluation_batch_size, retain_derivative_records });
value_name!(GradientMethod);
evidence_record!(GradientIteration, line_search);
evidence_record!(GradientOptimizationResult, history);

/// Canonical names of the local gradient methods, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const GRADIENT_METHOD_NAMES: &[&str] = &[
    "modified-newton",
    "conjugate-gradient",
    "steepest-descent",
    "quasi-newton",
];

/// Option keys that one method alone reads, each with the canonical name of that method.
const METHOD_KEYS: &[(&str, &str)] = &[
    ("beta", "conjugate-gradient"),
    ("restart", "conjugate-gradient"),
    ("hessian_step", "modified-newton"),
    ("hessian_relative_points", "modified-newton"),
    ("hessian_differences", "modified-newton"),
    ("curvature_tolerance", "quasi-newton"),
    ("update", "quasi-newton"),
    ("inverse_update_form", "quasi-newton"),
];

impl FromValue for ConjugateGradientBeta {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "beta",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

impl FromValue for ConjugateGradientRestart {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "restart",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

impl FromValue for QuasiNewtonUpdate {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "update",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

impl FromValue for InverseUpdateForm {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "inverse_update_form",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

impl FromValue for HessianDifferences {
    /// Read the `hessian_differences` name under the choice-name rule of `designopt_core::choice_names`.
    /// An unknown name fails with the canonical names.
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "hessian_differences",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

/// Read the options record of one local gradient method.
///
/// Input: the canonical method name and an optional record with the `LocalOptions` keys and the
/// keys of `METHOD_KEYS` that belong to that method. Output: the native options of the method.
/// Errors: a key of another method names the key and its method, so no key is silently unused;
/// an unknown key or an invalid value is an error as for every option record.
pub(super) fn method_options(
    method: &str,
    record: Option<&Value>,
) -> BridgeResult<GradientMethodOptions> {
    let entries = match record {
        Some(value) if !matches!(value, Value::None) => value.as_record()?,
        _ => &[],
    };
    let mut shared = Vec::new();
    let mut own = Vec::new();
    for (key, value) in entries {
        match METHOD_KEYS.iter().find(|(name, _)| name == key) {
            Some((_, owner)) if *owner == method => own.push((key.as_str(), value)),
            Some((_, owner)) => {
                return Err(BridgeError::invalid(format!(
                    "{key} requires method={owner}"
                )));
            }
            None => shared.push((key.clone(), value.clone())),
        }
    }
    let local = LocalOptions::read(&Value::Record(shared))?;
    Ok(match method {
        "steepest-descent" => GradientMethodOptions::SteepestDescent(local),
        "conjugate-gradient" => {
            let mut options = ConjugateGradientOptions {
                local,
                ..Default::default()
            };
            for (key, value) in own {
                match key {
                    "beta" => options.beta = FromValue::read(value)?,
                    "restart" => options.restart = FromValue::read(value)?,
                    _ => unreachable!("conjugate-gradient key of METHOD_KEYS"),
                }
            }
            GradientMethodOptions::ConjugateGradient(options)
        }
        "quasi-newton" => {
            let mut options = QuasiNewtonOptions {
                local,
                ..Default::default()
            };
            for (key, value) in own {
                match key {
                    "curvature_tolerance" => options.curvature_tolerance = FromValue::read(value)?,
                    "update" => options.update = FromValue::read(value)?,
                    "inverse_update_form" => {
                        options.inverse_update_form = Some(FromValue::read(value)?)
                    }
                    _ => unreachable!("quasi-Newton key of METHOD_KEYS"),
                }
            }
            GradientMethodOptions::QuasiNewton(options)
        }
        _ => {
            let mut options = ModifiedNewtonOptions {
                local,
                ..Default::default()
            };
            for (key, value) in own {
                match key {
                    "hessian_step" => options.hessian_step = FromValue::read(value)?,
                    "hessian_relative_points" => {
                        options.hessian_relative_points = FromValue::read(value)?
                    }
                    "hessian_differences" => options.hessian_differences = FromValue::read(value)?,
                    _ => unreachable!("modified-Newton key of METHOD_KEYS"),
                }
            }
            GradientMethodOptions::ModifiedNewton(options)
        }
    })
}

/// Run the selected native method with optional derivative, line, conjugacy, and stop callbacks.
/// Return native stationarity and diagnostic records without inferring convergence from progress.
fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let method = args.text("method")?;
    let method = designopt_core::choice!(method, GRADIENT_METHOD_NAMES).ok_or_else(|| {
        BridgeError::invalid(designopt_core::choice_names::unknown_choice(
            "local gradient method",
            method,
            GRADIENT_METHOD_NAMES,
        ))
    })?;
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
    let (record, evaluation) = super::merit::split_evaluation(args.optional("options"))?;
    super::merit::require_constraints(args, evaluation.as_ref())?;
    let settings = method_options(method, record.as_ref())?;
    let callbacks = Rc::new(Callbacks::new(context));
    let policy = super::merit::evaluation_options(evaluation.as_ref(), &callbacks)?;
    let constraint = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?;
    let rows = vectorized(args)?;
    let mut residual = constraint.map(|callback| HostConstraints {
        callbacks: &callbacks,
        callback,
        vectorized: rows,
    });
    let mut nonlinear = residual
        .as_mut()
        .map(|residual| super::constrained::nonlinear_constraints(args, residual))
        .transpose()?;
    let objective = args.callback("objective")?;
    let mut scalar = HostObjective {
        callbacks: &callbacks,
        callback: objective,
        vectorized: rows,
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
    // The host callback receives one state record with both designs and returns a Boolean stop request.
    let mut stop = |state: &ConvergenceState<'_>| {
        callbacks
            .call::<bool>(
                convergence.expect("supplied convergence"),
                vec![state.value()],
                None,
            )
            .unwrap_or(true)
    };
    let mut observer = |record: &GradientIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    let mut coefficient = |current: ArrayView1<'_, f64>,
                           previous: ArrayView1<'_, f64>,
                           direction: ArrayView1<'_, f64>| {
        callbacks.call::<f64>(
            conjugacy.expect("supplied conjugacy"),
            vec![current.value(), previous.value(), direction.value()],
            None,
        )
    };
    let mut custom_line = |objective: &mut dyn designopt_point::line_search::LineTrials,
                           point: ArrayView1<'_, f64>,
                           direction: ArrayView1<'_, f64>,
                           maximum: f64| {
        super::line_search::custom_smooth(
            &callbacks,
            line.expect("supplied line search"),
            objective,
            point,
            direction,
            maximum,
        )
    };
    let hooks = GradientCallbacks {
        gradient: gradient.map(|_| &mut derivative as &mut dyn Gradient),
        convergence: convergence.map(|_| &mut stop as &mut ConvergenceCallback<'_>),
        progress: progress.map(|_| &mut observer as &mut GradientProgressCallback<'_>),
    };
    let coefficient = conjugacy.map(|_| &mut coefficient as &mut ConjugacyCoefficientCallback<'_>);
    let second = hessian.map(|_| &mut second as &mut dyn Hessian);
    let result = if let Some(nonlinear) = nonlinear.as_mut() {
        // With constraints, the native method minimizes the merit of the evaluation policy and qualifies
        // the returned design with the residuals.
        gradient_method_with_constraints(
            &settings,
            &mut scalar,
            initial.view(),
            &domain,
            nonlinear,
            &policy,
            hooks,
            GradientMethodHooks {
                hessian: second,
                conjugacy_coefficient: coefficient,
                line_search: line.map(|_| &mut custom_line as &mut dyn LineSearch),
            },
        )
    } else if line.is_some() {
        match &settings {
            GradientMethodOptions::SteepestDescent(options) => steepest_descent_with_line_search(
                &mut scalar,
                initial.view(),
                &domain,
                options,
                hooks,
                &mut custom_line,
            ),
            GradientMethodOptions::ConjugateGradient(options) => {
                conjugate_gradient_with_line_search(
                    &mut scalar,
                    initial.view(),
                    &domain,
                    options,
                    hooks,
                    coefficient,
                    &mut custom_line,
                )
            }
            GradientMethodOptions::QuasiNewton(options) => quasi_newton_with_line_search(
                &mut scalar,
                initial.view(),
                &domain,
                options,
                hooks,
                &mut custom_line,
            ),
            GradientMethodOptions::ModifiedNewton(options) => modified_newton_with_line_search(
                &mut scalar,
                initial.view(),
                &domain,
                options,
                hooks,
                second,
                &mut custom_line,
            ),
        }
    } else {
        match &settings {
            GradientMethodOptions::SteepestDescent(options) => {
                steepest_descent(&mut scalar, initial.view(), &domain, options, hooks)
            }
            GradientMethodOptions::ConjugateGradient(options) => conjugate_gradient(
                &mut scalar,
                initial.view(),
                &domain,
                options,
                hooks,
                coefficient,
            ),
            GradientMethodOptions::QuasiNewton(options) => {
                quasi_newton(&mut scalar, initial.view(), &domain, options, hooks)
            }
            GradientMethodOptions::ModifiedNewton(options) => {
                modified_newton(&mut scalar, initial.view(), &domain, options, hooks, second)
            }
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
                k("constraints", K::Any, "None"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("nonfinite_policy", K::Text, "error"),
            ]
        },
        "Select steepest-descent, conjugate-gradient, quasi-newton, or modified-newton. Derivative and custom line scopes expose point.objective(vector)->real. Smooth searches also expose point.trial_gradient(vector), point.starting_value and point.directional_derivative. Options.line_search.kind accepts strong-wolfe-search or approximate-wolfe-search. Native verification owns stationarity and accepted observation reuse. With vectorized=True the objective receives one matrix of design rows per call and returns one value per row; derivative stencils then form one call. convergence receives one state record {iteration, point, starting_point, objective_value, starting_objective_value, tolerance, constraints=None} and returns a Boolean stop request. Only conjugate-gradient accepts beta (fletcher-reeves by default, polak-ribiere-plus, hestenes-stiefel, dai-yuan or hager-zhang) and restart (none by default or powell). A custom conjugacy_coefficient(current_gradient, previous_gradient, previous_direction) replaces the default beta. The previous direction is unnormalized. Its iterations report line_search_name even without a trace. Options include objective_relative_tolerance, gradient_relative_points, use_relative_step_size, evaluation_batch_size, and retain_derivative_records. hessian_step, hessian_relative_points, and hessian_differences (objective-four-probe, objective-two-probe, or gradient-differences; see the native HessianDifferences) require method=modified-newton, and curvature_tolerance, update (bfgs or dfp) and inverse_update_form (product or rank-two) require method=quasi-newton. An omitted form uses rank-two for bfgs and product for dfp. Iterations report gradient_record and hessian_record, and the result reports constraint_violation. With a constraints callback (ConstraintResiduals replies, physical tolerances, and nonfinite_policy as in optimize_constrained), the method minimizes the merit of options.evaluation (an EvaluationOptions record; default: the raw objective) and qualifies the returned design with the residuals: feasible, success, status, and constraint_violation come from that qualification, and objective values report the merit. options.evaluation and tolerances without constraints fail.",
        solve,
    );
}
