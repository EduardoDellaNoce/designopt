//! Native finite differences and fixed-grid explicit Runge-Kutta integration.

use super::*;
use designopt_core::{
    DerivativeOrder, DifferentiationOptions, IntegrationOptions, RungeKuttaMethod,
    RungeKuttaTableau,
};

/// Parse an explicit derivative order without inferring it from an output shape.
pub(super) fn derivative_order(value: &str) -> BridgeResult<DerivativeOrder> {
    match designopt_core::choice!(value, ["jacobian", "hessian"]) {
        Some("jacobian") => Ok(DerivativeOrder::Jacobian),
        Some("hessian") => Ok(DerivativeOrder::Hessian),
        _ => Err(BridgeError::invalid("order must be jacobian or hessian")),
    }
}

/// Read every differentiation override. Native defaults retain budget, batching, and diagnostic policy.
fn differentiation_options(value: Option<&Value>) -> BridgeResult<DifferentiationOptions> {
    let mut o = DifferentiationOptions::default();
    for (key, v) in options(
        value,
        "differentiation",
        &[
            "step_size",
            "typical_x",
            "use_relative_step_size",
            "bounds",
            "max_evaluations",
            "evaluation_batch_size",
            "retain_diagnostics",
        ],
    )? {
        match key.as_str() {
            "step_size" => o.step_size = scalar_vector(Some(v), key)?,
            "typical_x" => o.typical_x = scalar_vector(Some(v), key)?,
            "use_relative_step_size" => o.use_relative_step_size = v.as_bool()?,
            "bounds" => {
                o.bounds = if matches!(v, Value::None) {
                    None
                } else {
                    Some(native::<DesignBox>(v)?)
                }
            }
            "max_evaluations" => {
                o.max_evaluations = if matches!(v, Value::None) {
                    None
                } else {
                    Some(v.as_usize()?)
                }
            }
            "evaluation_batch_size" => o.evaluation_batch_size = v.as_usize()?,
            "retain_diagnostics" => o.retain_diagnostics = v.as_bool()?,
            _ => unreachable!("checked keys"),
        }
    }
    Ok(o)
}

/// Canonical names of `Runge-Kutta method`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const RUNGE_KUTTA_METHOD_NAMES: &[&str] = &[
    "ForwardEuler",
    "HeunMethod",
    "MidpointRule",
    "3rdOrder",
    "4thOrder",
    "3/8Rule",
    "DormandPrince5Fixed",
];

/// Read built-in/custom integration controls.
pub(super) fn integration_options(value: Option<&Value>) -> BridgeResult<IntegrationOptions> {
    let mut o = IntegrationOptions::default();
    for (key, v) in options(
        value,
        "integration",
        &["method", "tableau", "retain_stage_history"],
    )? {
        match key.as_str() {
            "method" => {
                o.method = match designopt_core::choice!(v.as_text()?, RUNGE_KUTTA_METHOD_NAMES) {
                    Some("ForwardEuler") => RungeKuttaMethod::ForwardEuler,
                    Some("HeunMethod") => RungeKuttaMethod::Heun,
                    Some("MidpointRule") => RungeKuttaMethod::Midpoint,
                    Some("3rdOrder") => RungeKuttaMethod::ThirdOrder,
                    Some("4thOrder") => RungeKuttaMethod::FourthOrder,
                    Some("3/8Rule") => RungeKuttaMethod::ThreeEighths,
                    Some("DormandPrince5Fixed") => RungeKuttaMethod::DormandPrince5,
                    _ => {
                        return Err(BridgeError::invalid(
                            designopt_core::choice_names::unknown_choice(
                                "Runge-Kutta method",
                                v.as_text()?,
                                RUNGE_KUTTA_METHOD_NAMES,
                            ),
                        ));
                    }
                }
            }
            "tableau" => {
                o.tableau = if matches!(v, Value::None) {
                    None
                } else {
                    Some(native::<RungeKuttaTableau>(v)?)
                }
            }
            "retain_stage_history" => o.retain_stage_history = v.as_bool()?,
            _ => unreachable!("checked keys"),
        }
    }
    Ok(o)
}

/// Register native stencil weights, differentiators, and finite increasing-time integrators.
pub(super) fn register(registry: &mut Registry) {
    add_class(
        registry,
        "RungeKuttaTableau",
        "Checked explicit Runge-Kutta coefficients. Lower-triangular consistency checks do not prove a higher convergence order.",
        const {
            &[
                req("coefficients", ParamKind::RealArray),
                req("weights", ParamKind::RealArray),
                req("nodes", ParamKind::RealArray),
            ]
        },
        |a, _| {
            Ok(Value::Object(ObjectCell::new(
                "RungeKuttaTableau",
                RungeKuttaTableau::new(
                    a2(a.required("coefficients")?)?,
                    a1(a.required("weights")?)?,
                    a1(a.required("nodes")?)?,
                )?,
            )))
        },
        &[],
        const {
            &[
                getter(
                    "stages",
                    "Positive derivative stage count per complete interval.",
                    |o, _| o.with::<RungeKuttaTableau, _>(|s| Ok(Value::UInt(s.stages() as u64))),
                ),
                getter(
                    "coefficients",
                    "Copied strictly lower-triangular coefficients.",
                    |o, _| o.with::<RungeKuttaTableau, _>(|s| Ok(real(s.coefficients()))),
                ),
                getter("weights", "Copied final stage weights.", |o, _| {
                    o.with::<RungeKuttaTableau, _>(|s| Ok(real(s.weights())))
                }),
                getter("nodes", "Copied stage time fractions.", |o, _| {
                    o.with::<RungeKuttaTableau, _>(|s| Ok(real(s.nodes())))
                }),
            ]
        },
    );
    add_op(
        registry,
        "finite_differences_coefficients",
        "Return native polynomial derivative weights for distinct finite offsets. Order must be smaller than node count. Physical derivatives divide by spacing raised to order.",
        const {
            &[
                req("offsets", ParamKind::RealArray),
                req("order", ParamKind::UInt),
            ]
        },
        |a, _| {
            Ok(real(&designopt_core::finite_differences_coefficients(
                v1(a.required("offsets")?)?,
                a.usize("order")?,
            )?))
        },
    );
    add_op(
        registry,
        "finite_differences_derivative",
        "Differentiate a finite uniformly spaced signal with native shifted endpoint stencils. Step is positive; stencil width exceeds order and fits the signal.",
        const {
            &[
                req("values", ParamKind::RealArray),
                req("step", ParamKind::Real),
                kw("order", ParamKind::UInt, "1"),
                kw("stencil_width", ParamKind::UInt, "3"),
            ]
        },
        |a, _| {
            Ok(real(&designopt_core::finite_differences_derivative(
                v1(a.required("values")?)?,
                a.real("step")?,
                size_or(a, "order", 1)?,
                size_or(a, "stencil_width", 3)?,
            )?))
        },
    );
    add_op(
        registry,
        "differentiate",
        "Estimate native sample/output/coordinate derivatives. Return values, Jacobian, optional Hessian, actual evaluations, termination, time, and optional diagnostics. Budget stops retain complete sample derivatives only. Options: step_size, typical_x, use_relative_step_size (default true), bounds, max_evaluations, evaluation_batch_size, retain_diagnostics.",
        const {
            &[
                req("samples", ParamKind::RealArray),
                req("model", ParamKind::Callback),
                kw("order", ParamKind::Text, "jacobian"),
                kw("options", ParamKind::Any, "None"),
            ]
        },
        |a, c| {
            let o = differentiation_options(a.optional("options"))?;
            let mut model = |x: ndarray::ArrayView2<'_, f64>| {
                invoke(
                    a.callback("model").expect("bound callback"),
                    vec![real(&x)],
                    c,
                    |v| a2(&v),
                )
            };
            evidence(&designopt_core::differentiate(
                v2(a.required("samples")?)?,
                &mut model,
                derivative_order(text_or(a, "order", "jacobian")?)?,
                &o,
            )?)
        },
    );
    add_op(
        registry,
        "integrate_ode_runge_kutta",
        "Integrate finite coupled state vectors at increasing fixed times. Callback receives [state,input,time]. Native interval-start inputs, budget stops, counts, and optional stage history remain unchanged.",
        const {
            &[
                req("ode", ParamKind::Callback),
                req("times", ParamKind::RealArray),
                req("initial_state", ParamKind::RealArray),
                kw("external_input", ParamKind::Any, "None"),
                kw("options", ParamKind::Any, "None"),
            ]
        },
        |a, c| {
            let o = integration_options(a.optional("options"))?;
            let input = a.optional("external_input").map(a2).transpose()?;
            let mut ode = |state: ndarray::ArrayView1<'_, f64>,
                           input: ndarray::ArrayView1<'_, f64>,
                           time: f64| {
                invoke(
                    a.callback("ode").expect("bound callback"),
                    vec![real(&state), real(&input), Value::Real(time)],
                    c,
                    |v| a1(&v),
                )
            };
            evidence(&designopt_core::integrate_ode_runge_kutta(
                &mut ode,
                v1(a.required("times")?)?,
                v1(a.required("initial_state")?)?,
                input.as_ref().map(|v| v.view()),
                &o,
            )?)
        },
    );
}
