//! Native physical-response mapping, fixed-coordinate expansion, and checked deficit conversion.

use super::*;
use designopt_core::{
    BottomUpMapping, DesignEvaluator, FixedVariableMapping, MappedDesignEvaluator, MappingResponse,
};
use std::{cell::RefCell, rc::Rc};

/// A shared current-call latch for callbacks stored inside owner-thread-affine native adapters.
pub(super) type ContextSlot = Rc<RefCell<crate::FailureLatch>>;

/// Create an initially empty callback latch. Handlers replace it with the current outer call's latch.
pub(super) fn slot() -> ContextSlot {
    Rc::new(RefCell::new(crate::FailureLatch::new()))
}

/// Bind stored callbacks to the current outer call before native evaluation.
pub(super) fn activate(slot: &ContextSlot, context: &CallContext) -> ActiveContext {
    let previous = std::mem::replace(&mut *slot.borrow_mut(), context.failure_latch.clone());
    ActiveContext {
        slot: slot.clone(),
        previous,
    }
}

/// Restore the enclosing latch after nested synchronous mapping or curve calls.
pub(super) struct ActiveContext {
    slot: ContextSlot,
    previous: crate::FailureLatch,
}
impl Drop for ActiveContext {
    /// Restore callback context during normal return and panic unwinding.
    fn drop(&mut self) {
        *self.slot.borrow_mut() = self.previous.clone();
    }
}

/// Obtain a fresh callback context with the active outer latch and no invented numerical services.
pub(super) fn context(slot: &ContextSlot) -> CallContext {
    CallContext {
        failure_latch: slot.borrow().clone(),
        warnings: Vec::new(),
    }
}

/// Check a callback or a registered callable object before storing it. Return no new owner or thread requirement.
pub(super) fn callable(value: &Value, name: &str) -> BridgeResult<()> {
    match value {
        Value::Callback(_) => Ok(()),
        Value::Object(object) => {
            let description = Registry::standard().describe();
            let classes = description
                .field("classes")?
                .expect("registry schema")
                .as_list()?;
            for class in classes {
                if class.field("name")?.expect("class schema").as_text()? == object.class() {
                    let methods = class.field("methods")?.expect("class schema").as_list()?;
                    if methods.iter().any(|m| {
                        m.field("name")
                            .ok()
                            .flatten()
                            .and_then(|v| v.as_text().ok())
                            == Some("__call__")
                    }) {
                        return Ok(());
                    }
                }
            }
            Err(BridgeError::type_error(format!("{name} must be callable")))
        }
        _ => Err(BridgeError::type_error(format!("{name} must be callable"))),
    }
}

/// Invoke a host callback or a real registered object method synchronously. Latch extraction and nested-call failures.
pub(super) fn call<T>(
    host: &Value,
    args: Vec<Value>,
    context: &CallContext,
    convert: impl FnOnce(Value) -> BridgeResult<T>,
) -> designopt_core::Result<T> {
    match host {
        Value::Callback(callback) => invoke(callback, args, context, convert),
        Value::Object(object) => Registry::standard()
            .call_method(
                object,
                "__call__",
                &record([("positional", Value::List(args))]),
            )
            .and_then(|out| convert(out.value))
            .map_err(|e| {
                context
                    .failure_latch
                    .capture(HostFailure::new(e.message.clone()));
                DesignOptError::Evaluation(e.message)
            }),
        _ => Err(DesignOptError::InvalidInput(
            "mapping must be callable".into(),
        )),
    }
}

/// Copy a strict MappingResponse and check row alignment without changing signed-infinity signals.
pub(super) fn response(value: &Value, rows: usize) -> BridgeResult<MappingResponse> {
    let response = native::<MappingResponse>(value)?;
    if response.n_samples() != rows {
        return Err(DesignOptError::Evaluation(
            "mapping must return one MappingResponse row per input design".into(),
        )
        .into());
    }
    Ok(response)
}

struct HostMapping {
    host: Value,
    fixed: Option<FixedVariableMapping<()>>,
    slot: ContextSlot,
}
impl BottomUpMapping for HostMapping {
    /// Expand copied finite rows natively and require a strict native physical response from the host.
    fn map(
        &mut self,
        samples: ndarray::ArrayView2<'_, f64>,
    ) -> designopt_core::Result<MappingResponse> {
        let rows = match &self.fixed {
            Some(fixed) => fixed.expand(samples)?,
            None => samples.to_owned(),
        };
        call(
            &self.host,
            vec![real(&rows)],
            &context(&self.slot),
            |value| native::<MappingResponse>(&value),
        )
    }
}
struct EvaluatorState {
    inner: MappedDesignEvaluator<HostMapping>,
    slot: ContextSlot,
}

/// Register direct native MappingResponse objects and mutable native evaluator adapters.
pub(super) fn register(registry: &mut Registry) {
    add_class(
        registry,
        "MappingResponse",
        "Row-aligned physical response groups without NaN. Signed infinity preserves model rejection. Missing physical measures use zero columns.",
        const {
            &[
                req("performance_measure", ParamKind::RealArray),
                opt("physical_feasibility_measure", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            let p = a2(a.required("performance_measure")?)?;
            let f = a
                .optional("physical_feasibility_measure")
                .map(a2)
                .transpose()?
                .unwrap_or_else(|| Array2::zeros((p.nrows(), 0)));
            Ok(Value::Object(ObjectCell::new(
                "MappingResponse",
                MappingResponse::new(p, f)?,
            )))
        },
        &[],
        const {
            &[
                getter(
                    "performance_measure",
                    "Copied performance measures.",
                    |o, _| o.with::<MappingResponse, _>(|s| Ok(real(s.performance_measure()))),
                ),
                getter(
                    "physical_feasibility_measure",
                    "Copied physical feasibility measures.",
                    |o, _| {
                        o.with::<MappingResponse, _>(|s| Ok(real(s.physical_feasibility_measure())))
                    },
                ),
                getter("n_samples", "Shared actual row count.", |o, _| {
                    o.with::<MappingResponse, _>(|s| Ok(Value::UInt(s.n_samples() as u64)))
                }),
            ]
        },
    );
    add_class(
        registry,
        "MappedDesignEvaluator",
        "Native mapping-to-deficit adapter. Separate policies retain explicit infinity rejection. Observed-scale normalization is rejected because stochastic batch scales must remain fixed.",
        const {
            &[
                req("mapping", ParamKind::Any),
                kw("performance_policy", ParamKind::Any, "None"),
                kw("physical_policy", ParamKind::Any, "None"),
                kw("fixed_coordinates", ParamKind::Any, "None"),
                kw("retain_diagnostics", ParamKind::Bool, "false"),
            ]
        },
        |a, _| {
            let host = a.required("mapping")?.clone();
            callable(&host, "mapping")?;
            let fixed = a
                .optional("fixed_coordinates")
                .map(|v| Ok::<_, BridgeError>(FixedVariableMapping::new((), coordinates(v)?)?))
                .transpose()?;
            let slot = slot();
            let mut inner = MappedDesignEvaluator::new(
                HostMapping {
                    host,
                    fixed,
                    slot: slot.clone(),
                },
                super::conversion::policy(a.optional("performance_policy"))?,
                super::conversion::policy(a.optional("physical_policy"))?,
            )?;
            inner.set_diagnostics(bool_or(a, "retain_diagnostics", false)?);
            Ok(Value::Object(ObjectCell::new(
                "MappedDesignEvaluator",
                EvaluatorState { inner, slot },
            )))
        },
        const {
            &[
                method(
                    "__call__",
                    "Return a checked DesignEvaluation from finite sample rows. Retain the same object borrow during callbacks so reentry returns Busy.",
                    const { &[req("samples", ParamKind::RealArray)] },
                    |o, a, c| {
                        o.with_mut::<EvaluatorState, _>(|s| {
                            let _active = activate(&s.slot, c);
                            Ok(Value::Object(ObjectCell::new(
                                "DesignEvaluation",
                                s.inner.evaluate(a2(a.required("samples")?)?.view())?,
                            )))
                        })
                    },
                ),
                method(
                    "set_diagnostics",
                    "Enable fresh successful-call diagnostics or clear retained evidence when disabled.",
                    const { &[req("enabled", ParamKind::Bool)] },
                    |o, a, _| {
                        o.with_mut::<EvaluatorState, _>(|s| {
                            s.inner.set_diagnostics(a.boolean("enabled")?);
                            Ok(Value::None)
                        })
                    },
                ),
            ]
        },
        const {
            &[getter(
                "diagnostics",
                "Copied successful evaluation/sample counts, elapsed time, and latest MappingResponse, or None when disabled.",
                |o, _| {
                    o.with::<EvaluatorState, _>(|s| {
                        Ok(maybe(s.inner.diagnostics(), |d| {
                            record([
                                ("evaluations", Value::UInt(d.evaluations as u64)),
                                ("samples", Value::UInt(d.samples as u64)),
                                ("elapsed_seconds", Value::Real(d.elapsed_seconds)),
                                (
                                    "last_response",
                                    maybe(d.last_response.as_ref(), |r| {
                                        Value::Object(ObjectCell::new("MappingResponse", r.clone()))
                                    }),
                                ),
                            ])
                        }))
                    })
                },
            )]
        },
    );
    add_op(
        registry,
        "expand_fixed_variables",
        "Insert finite prescribed coordinates into finite reduced sample rows. Each None consumes one free column; all-fixed mappings accept zero columns.",
        const {
            &[
                req("samples", ParamKind::RealArray),
                req("coordinates", ParamKind::List),
            ]
        },
        |a, _| {
            Ok(real(
                &FixedVariableMapping::new((), coordinates(a.required("coordinates")?)?)?
                    .expand(a2(a.required("samples")?)?.view())?,
            ))
        },
    );
}
