//! Native custom finite-difference plans, grouped responses, and conditioning evidence.

use super::*;
use designopt_core::{
    StencilDifferentiationOptions, StencilDifferentiationPlan, StencilEvaluationAdapter,
    StencilFunction, StencilStepSize,
};

/// Parse native offsets, step selection, bounds, and retained traces before any model call.
fn settings(value: Option<&Value>) -> BridgeResult<StencilDifferentiationOptions> {
    let mut o = StencilDifferentiationOptions::default();
    for (key, v) in options(
        value,
        "stencil",
        &[
            "relative_points",
            "step_size",
            "relative_step",
            "typical_x",
            "lower_bound",
            "upper_bound",
            "retain_evaluation_trace",
        ],
    )? {
        match key.as_str() {
            "relative_points" => o.relative_points = a1(v)?,
            "step_size" => {
                o.step_size = match v {
                    Value::None => StencilStepSize::Default,
                    Value::Text(name) => match name.as_str() {
                        "default" => StencilStepSize::Default,
                        "automatic" => StencilStepSize::Automatic,
                        _ => {
                            return Err(BridgeError::invalid(
                                "step_size must be default, automatic, or positive real steps",
                            ));
                        }
                    },
                    _ => StencilStepSize::Fixed(
                        scalar_vector(Some(v), "step_size")?.expect("supplied steps"),
                    ),
                }
            }
            "relative_step" => o.relative_step = v.as_bool()?,
            "typical_x" => o.typical_x = scalar_vector(Some(v), key)?,
            "lower_bound" => o.lower_bound = scalar_vector(Some(v), key)?,
            "upper_bound" => o.upper_bound = scalar_vector(Some(v), key)?,
            "retain_evaluation_trace" => o.retain_evaluation_trace = v.as_bool()?,
            _ => unreachable!("checked keys"),
        }
    }
    Ok(o)
}

/// Dispatch a synchronous native model request. Raw input is a real sample matrix; output is a list of real response groups.
struct ModelService<'a> {
    model: &'a mut dyn StencilFunction,
}
impl crate::ScopeServices for ModelService<'_> {
    /// Evaluate the exact native model interface. Unknown service names fail before any model call.
    fn request(&mut self, service: &str, args: &Value) -> BridgeResult<Value> {
        if service != "model" {
            return Err(BridgeError::new(
                crate::ErrorKind::Unsupported,
                format!("unknown stencil service: {service}"),
            ));
        }
        let groups = self.model.evaluate(a2(args)?.view())?;
        Ok(Value::List(groups.iter().map(real).collect()))
    }
}

struct HostAdapter<'a> {
    host: &'a CallbackRef,
    original: &'a CallbackRef,
    context: &'a CallContext,
}
impl StencilEvaluationAdapter for HostAdapter<'_> {
    /// Pass [original_model, points] and permit scope.request("model", points) during this synchronous adapter call.
    fn evaluate(
        &mut self,
        model: &mut dyn StencilFunction,
        points: ndarray::ArrayView2<'_, f64>,
    ) -> designopt_core::Result<Vec<Array2<f64>>> {
        let mut services = ModelService { model };
        let mut scope = self.context.callback_scope(Some(&mut services));
        self.host
            .call(
                &Value::List(vec![Value::Callback(self.original.clone()), real(&points)]),
                &mut scope,
            )
            .and_then(|v| {
                v.as_list()?
                    .iter()
                    .map(a2)
                    .collect::<BridgeResult<Vec<_>>>()
            })
            .map_err(|e| {
                self.context
                    .failure_latch
                    .capture(HostFailure::new(e.message.clone()));
                DesignOptError::Evaluation(e.message)
            })
    }
}

/// Evaluate a native plan once. The optional adapter receives [original_callback, points] and the synchronous model scope service.
fn evaluate(plan: &StencilDifferentiationPlan, a: &Args, c: &CallContext) -> BridgeResult<Value> {
    let model = a.callback("model")?;
    let adapter = a.optional("adapter").map(Value::as_callback).transpose()?;
    let mut callback = |points: ndarray::ArrayView2<'_, f64>| {
        invoke(model, vec![real(&points)], c, |v| {
            v.as_list()?
                .iter()
                .map(a2)
                .collect::<BridgeResult<Vec<_>>>()
        })
    };
    let result = match adapter {
        Some(host) => plan.evaluate(
            &mut callback,
            Some(&mut HostAdapter {
                host,
                original: model,
                context: c,
            }),
        ),
        None => plan.evaluate(&mut callback, None),
    };
    evidence(&result?)
}

/// Register native plans, complete grouped evaluation, diagnostic weights, and stored-response reuse.
pub(super) fn register(registry: &mut Registry) {
    add_class(
        registry,
        "StencilDifferentiationPlan",
        "Checked finite sample rows and distinct integer offsets. Native planning shares base rows and fits independent optional bounds before model evaluation.",
        const {
            &[
                req("samples", ParamKind::RealArray),
                kw("order", ParamKind::Text, "jacobian"),
                kw("options", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            Ok(Value::Object(ObjectCell::new(
                "StencilDifferentiationPlan",
                StencilDifferentiationPlan::new(
                    a2(a.required("samples")?)?.view(),
                    super::numerics::derivative_order(text_or(a, "order", "jacobian")?)?,
                    &settings(a.optional("options"))?,
                )?,
            )))
        },
        const {
            &[
                method(
                    "from_function_values",
                    "Reconstruct one finite row-aligned response group. Return sample/output/coordinate derivatives and native plan diagnostics.",
                    const { &[req("values", ParamKind::RealArray)] },
                    |o, a, _| {
                        o.with::<StencilDifferentiationPlan, _>(|s| {
                            evidence(&s.from_function_values(a2(a.required("values")?)?.view())?)
                        })
                    },
                ),
                method(
                    "evaluate",
                    "Evaluate one nonempty list of finite matrix groups. Adapter receives [model, points]; callbacks and object borrowing remain synchronous.",
                    const {
                        &[
                            req("model", ParamKind::Callback),
                            kw("adapter", ParamKind::Any, "None"),
                        ]
                    },
                    |o, a, c| o.with::<StencilDifferentiationPlan, _>(|s| evaluate(s, a, c)),
                ),
            ]
        },
        const {
            &[
                getter(
                    "evaluation_points",
                    "Copied sample-first model evaluation rows.",
                    |o, _| {
                        o.with::<StencilDifferentiationPlan, _>(|s| Ok(real(s.evaluation_points())))
                    },
                ),
                getter(
                    "step_sizes",
                    "Requested physical steps before fitting, shaped samples by coordinates.",
                    |o, _| o.with::<StencilDifferentiationPlan, _>(|s| Ok(real(s.step_sizes()))),
                ),
                getter(
                    "relative_points",
                    "Copied original offsets, including pruned zero-weight entries.",
                    |o, _| {
                        o.with::<StencilDifferentiationPlan, _>(|s| Ok(real(s.relative_points())))
                    },
                ),
                getter(
                    "sample_layouts",
                    "Copied global response row indices and fitted coordinate records. Fixed coordinates remain None.",
                    |o, _| {
                        o.with::<StencilDifferentiationPlan, _>(|s| evidence(s.sample_layouts()))
                    },
                ),
                getter(
                    "reciprocal_condition",
                    "Minimum applied stencil reciprocal condition; one if no stencil applies.",
                    |o, _| {
                        o.with::<StencilDifferentiationPlan, _>(|s| {
                            Ok(Value::Real(s.reciprocal_condition()))
                        })
                    },
                ),
                getter(
                    "ill_conditioned",
                    "Whether native reciprocal condition is below 1e-12. No warning state changes.",
                    |o, _| {
                        o.with::<StencilDifferentiationPlan, _>(|s| {
                            Ok(Value::Bool(s.is_ill_conditioned()))
                        })
                    },
                ),
            ]
        },
    );
    add_op(
        registry,
        "differentiate_stencil",
        "Plan and synchronously evaluate grouped finite responses. Preserve optional Hessians, fitted stencils, conditioning, and copied traces.",
        const {
            &[
                req("samples", ParamKind::RealArray),
                req("model", ParamKind::Callback),
                kw("order", ParamKind::Text, "jacobian"),
                kw("options", ParamKind::Any, "None"),
                kw("adapter", ParamKind::Any, "None"),
            ]
        },
        |a, c| {
            let plan = StencilDifferentiationPlan::new(
                a2(a.required("samples")?)?.view(),
                super::numerics::derivative_order(text_or(a, "order", "jacobian")?)?,
                &settings(a.optional("options"))?,
            )?;
            evaluate(&plan, a, c)
        },
    );
    add_op(
        registry,
        "finite_differences_coefficients_with_diagnostics",
        "Return native derivative weights and conditioning for finite distinct offsets. Threshold is finite and lies in [0,1].",
        const {
            &[
                req("offsets", ParamKind::RealArray),
                req("order", ParamKind::UInt),
                kw("threshold", ParamKind::Real, "1e-12"),
            ]
        },
        |a, _| {
            evidence(
                &designopt_core::finite_differences_coefficients_with_diagnostics(
                    a1(a.required("offsets")?)?.view(),
                    a.usize("order")?,
                    real_or(a, "threshold", 1e-12)?,
                )?,
            )
        },
    );
    add_op(
        registry,
        "signal_derivative",
        "Differentiate a finite uniformly spaced signal and retain worst stencil conditioning. Spacing is omitted, a positive step, or a coordinate vector.",
        const {
            &[
                req("values", ParamKind::RealArray),
                opt("spacing", ParamKind::Any, "None"),
                kw("order", ParamKind::UInt, "1"),
                kw("stencil_width", ParamKind::UInt, "3"),
            ]
        },
        |a, _| {
            let spacing = match a.optional("spacing") {
                None => designopt_core::SignalSpacing::default(),
                Some(v) => {
                    let x = arr(v)?;
                    match x.ndim() {
                        0 => designopt_core::SignalSpacing::Step(
                            *x.iter().next().expect("rank zero"),
                        ),
                        1 => designopt_core::SignalSpacing::Coordinates(Array1::from_iter(
                            x.iter().copied(),
                        )),
                        _ => {
                            return Err(BridgeError::invalid(
                                "spacing must be a real scalar or one-dimensional coordinate vector",
                            ));
                        }
                    }
                }
            };
            evidence(&designopt_core::signal_derivative(
                a1(a.required("values")?)?.view(),
                &spacing,
                size_or(a, "order", 1)?,
                size_or(a, "stencil_width", 3)?,
            )?)
        },
    );
    add_op(
        registry,
        "gradient_from_function_values",
        "Reuse finite stored sample-first response blocks. Return sample/output/coordinate Jacobians with the native base-row convention.",
        const {
            &[
                req("values", ParamKind::RealArray),
                req("is_base_point_included", ParamKind::Bool),
                req("active_coefficients", ParamKind::RealArray),
                req("step_sizes", ParamKind::RealArray),
            ]
        },
        |a, _| {
            Ok(real(&designopt_core::gradient_from_function_values(
                a2(a.required("values")?)?.view(),
                a.boolean("is_base_point_included")?,
                a1(a.required("active_coefficients")?)?.view(),
                a2(a.required("step_sizes")?)?.view(),
            )?))
        },
    );
}
