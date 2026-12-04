//! Native custom finite-difference plans, grouped responses, and conditioning evidence.

use super::*;
use designopt_core::{
    FunctionEvaluation, StencilDifferentiationOptions, StencilDifferentiationPlan,
    StencilEvaluationAdapter, StencilFunction, StencilStepSize,
};
use std::collections::BTreeMap;

/// Read an optional nonnegative row count. None keeps the native "no limit" or "one call" meaning.
fn optional_count(value: &Value) -> BridgeResult<Option<usize>> {
    match value {
        Value::None => Ok(None),
        _ => value.as_usize().map(Some),
    }
}

/// Parse native offsets, step selection, bounds, evaluation controls, a known base value, and
/// retained traces before any model call.
///
/// `max_evaluations` and `evaluation_batch_size` are None or nonnegative integers; the native plan
/// rejects `evaluation_batch_size = 0`. `base_value` is None or a list of finite real vectors, one
/// per output group, at the single design sample. Unknown keys fail with `unknown stencil option`.
fn settings(value: Option<&Value>) -> BridgeResult<StencilDifferentiationOptions> {
    let mut o = StencilDifferentiationOptions::default();
    for (key, v) in options(
        value,
        "stencil",
        &[
            "relative_points",
            "step_size",
            "use_relative_step_size",
            "typical_x",
            "lower_bound",
            "upper_bound",
            "retain_evaluation_trace",
            "max_evaluations",
            "evaluation_batch_size",
            "base_value",
        ],
    )? {
        match key.as_str() {
            "relative_points" => o.relative_points = a1(v)?,
            "step_size" => {
                o.step_size = match v {
                    Value::None => StencilStepSize::Default,
                    Value::Text(name) => {
                        match designopt_core::choice!(name, ["default", "automatic"]) {
                            Some("default") => StencilStepSize::Default,
                            Some("automatic") => StencilStepSize::Automatic,
                            _ => {
                                return Err(BridgeError::invalid(
                                    "step_size must be default, automatic, or positive real steps",
                                ));
                            }
                        }
                    }
                    _ => StencilStepSize::Fixed(
                        scalar_vector(Some(v), "step_size")?.expect("supplied steps"),
                    ),
                }
            }
            "use_relative_step_size" => o.use_relative_step_size = v.as_bool()?,
            "typical_x" => o.typical_x = scalar_vector(Some(v), key)?,
            "lower_bound" => o.lower_bound = scalar_vector(Some(v), key)?,
            "upper_bound" => o.upper_bound = scalar_vector(Some(v), key)?,
            "retain_evaluation_trace" => o.retain_evaluation_trace = v.as_bool()?,
            "max_evaluations" => o.max_evaluations = optional_count(v)?,
            "evaluation_batch_size" => o.evaluation_batch_size = optional_count(v)?,
            "base_value" => {
                o.base_value = match v {
                    Value::None => None,
                    _ => Some(v.as_list()?.iter().map(a1).collect::<BridgeResult<_>>()?),
                }
            }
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
        let groups = self.model.evaluate(v2(args)?)?;
        Ok(Value::List(groups.iter().map(real).collect()))
    }
}

/// Read one host response of a model or adapter call.
///
/// Input: a list of finite sample-major response matrices, or a `FunctionEvaluation` object (point
/// family constructor) whose `values` are those matrices and whose string `metadata` the plan keeps
/// once per call in `batch_metadata`. Output: the native call record; a list has empty metadata.
fn response(value: Value) -> BridgeResult<FunctionEvaluation> {
    match value {
        Value::Object(object) => object.with::<FunctionEvaluation, _>(|state| Ok(state.clone())),
        other => Ok(FunctionEvaluation {
            values: other
                .as_list()?
                .iter()
                .map(a2)
                .collect::<BridgeResult<Vec<_>>>()?,
            metadata: BTreeMap::new(),
        }),
    }
}

/// Host model of one stencil evaluation: one host call per native model call, with metadata.
struct HostModel<'a> {
    model: &'a CallbackRef,
    context: &'a CallContext,
}
impl StencilFunction for HostModel<'_> {
    /// Return the response groups of one host call and drop its metadata.
    fn evaluate(
        &mut self,
        samples: ndarray::ArrayView2<'_, f64>,
    ) -> designopt_core::Result<Vec<Array2<f64>>> {
        Ok(self.evaluate_with_metadata(samples)?.values)
    }

    /// Pass [points] to the host. A host failure is latched and reaches native code as an evaluation error.
    fn evaluate_with_metadata(
        &mut self,
        samples: ndarray::ArrayView2<'_, f64>,
    ) -> designopt_core::Result<FunctionEvaluation> {
        invoke(self.model, vec![real(&samples)], self.context, response)
    }
}

struct HostAdapter<'a> {
    host: &'a CallbackRef,
    original: &'a CallbackRef,
    context: &'a CallContext,
}
impl StencilEvaluationAdapter for HostAdapter<'_> {
    /// Return the response groups of one adapter call and drop its metadata.
    fn evaluate(
        &mut self,
        model: &mut dyn StencilFunction,
        points: ndarray::ArrayView2<'_, f64>,
    ) -> designopt_core::Result<Vec<Array2<f64>>> {
        Ok(self.evaluate_with_metadata(model, points)?.values)
    }

    /// Pass [original_model, points] and permit scope.request("model", points) during this synchronous adapter call.
    fn evaluate_with_metadata(
        &mut self,
        model: &mut dyn StencilFunction,
        points: ndarray::ArrayView2<'_, f64>,
    ) -> designopt_core::Result<FunctionEvaluation> {
        let mut services = ModelService { model };
        let mut scope = self.context.callback_scope(Some(&mut services));
        self.host
            .call(
                Value::List(vec![Value::Callback(self.original.clone()), real(&points)]),
                &mut scope,
            )
            .and_then(response)
            .map_err(|e| {
                self.context
                    .failure_latch
                    .capture(HostFailure::new(e.message.clone()));
                DesignOptError::Evaluation(e.message)
            })
    }
}

/// Evaluate a native plan once. The optional adapter receives [original_callback, points] and the synchronous model scope service.
///
/// The model and the adapter return a list of response matrices or a `FunctionEvaluation`; the
/// result keeps the metadata of each call in `batch_metadata` when the plan retains its trace.
fn evaluate(plan: &StencilDifferentiationPlan, a: &Args, c: &CallContext) -> BridgeResult<Value> {
    let model = a.callback("model")?;
    let adapter = a.optional("adapter").map(Value::as_callback).transpose()?;
    let mut host = HostModel { model, context: c };
    let result = match adapter {
        Some(host_adapter) => plan.evaluate(
            &mut host,
            Some(&mut HostAdapter {
                host: host_adapter,
                original: model,
                context: c,
            }),
        ),
        None => plan.evaluate(&mut host, None),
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
                    v2(a.required("samples")?)?,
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
                            evidence(&s.from_function_values(v2(a.required("values")?)?)?)
                        })
                    },
                ),
                method(
                    "from_group_values",
                    "Reconstruct finite row-aligned responses of zero-based output group `group`. The group selects its known base_value row, which is checked and inserted as planned row 0 when the plan replaced that row. A plan without base_value raises; use from_function_values. Return the from_function_values record.",
                    const {
                        &[
                            req("group", ParamKind::UInt),
                            req("values", ParamKind::RealArray),
                        ]
                    },
                    |o, a, _| {
                        o.with::<StencilDifferentiationPlan, _>(|s| {
                            evidence(
                                &s.from_group_values(
                                    a.usize("group")?,
                                    v2(a.required("values")?)?,
                                )?,
                            )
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
                    "replaces_base_row",
                    "Whether the known base_value replaced planned row 0, so evaluation_points omits that row.",
                    |o, _| {
                        o.with::<StencilDifferentiationPlan, _>(|s| {
                            Ok(Value::Bool(s.replaces_base_row()))
                        })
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
        "Plan and synchronously evaluate grouped finite responses. Preserve optional Hessians, fitted stencils, conditioning, and copied traces. Options: relative_points, step_size, use_relative_step_size (default true), typical_x, lower_bound, upper_bound, retain_evaluation_trace, max_evaluations (None: no row cap), evaluation_batch_size (None: one call), and base_value (None, or one known row per output group). The model and the adapter return a list of matrices or a FunctionEvaluation, whose metadata reaches batch_metadata; the result also reports evaluations.",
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
                v2(a.required("samples")?)?,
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
                    v1(a.required("offsets")?)?,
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
                v1(a.required("values")?)?,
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
                v2(a.required("values")?)?,
                a.boolean("is_base_point_included")?,
                v1(a.required("active_coefficients")?)?,
                v2(a.required("step_sizes")?)?,
            )?))
        },
    );
}
