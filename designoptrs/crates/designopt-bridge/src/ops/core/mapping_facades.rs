//! Native typed callable and surrogate mappings preserve source precedence, absent groups, and opaque typed outputs.

use super::mapping::{ContextSlot, activate, call, callable, context, slot};
use super::*;
use designopt_core::{
    BottomUpMapping, CallableMapping, CallableMappingResponseMetadata, MappingPrediction,
    MappingResult, MeasureOutput, SurrogateMapping, SurrogateMappingMetadata,
};
use designopt_surrogate::{Prediction, PredictionModel};

type System = Box<
    dyn for<'a> FnMut(ndarray::ArrayView2<'a, f64>) -> designopt_core::Result<MappingResult<Value>>,
>;
type Predictor = Box<
    dyn for<'a> FnMut(
        ndarray::ArrayView2<'a, f64>,
    ) -> designopt_core::Result<MappingPrediction<Value>>,
>;

enum CallableInner {
    System(CallableMapping<'static, System, Value>),
    Separate(CallableMapping<'static, System, Value, Value>),
}
struct CallableState {
    inner: CallableInner,
    slot: ContextSlot,
}
enum SurrogateInner {
    Neither(SurrogateMapping<'static>),
    Performance(SurrogateMapping<'static, Value>),
    Feasibility(SurrogateMapping<'static, (), Value>),
    Both(SurrogateMapping<'static, Value, Value>),
}
struct SurrogateState {
    inner: SurrogateInner,
    slot: ContextSlot,
}

/// Convert native absent-channel metadata without introducing numeric substitutes.
trait Opaque {
    /// Return copied typed metadata or None for a channel without a predictor.
    fn value(&self) -> Value;
}
impl Opaque for Value {
    /// Retain typed metadata and object/callback identity by cloning handles.
    fn value(&self) -> Value {
        self.clone()
    }
}
impl Opaque for () {
    /// The absent predictor has no output value.
    fn value(&self) -> Value {
        Value::None
    }
}

/// Preserve original system metadata or the native separate-source combined record.
fn callable_metadata<F: Opaque>(m: &CallableMappingResponseMetadata<Value, F>) -> Value {
    match m {
        CallableMappingResponseMetadata::System(v) => v.clone(),
        CallableMappingResponseMetadata::Combined(m) => record([
            (
                "system_function_metadata",
                maybe(m.system_function_metadata.as_ref(), Opaque::value),
            ),
            (
                "physical_feasibility_function_metadata",
                maybe(
                    m.physical_feasibility_function_metadata.as_ref(),
                    Opaque::value,
                ),
            ),
        ]),
    }
}

/// Copy every model-output and skipped-row field without converting missing groups to empty groups.
fn surrogate_metadata<P: Opaque, F: Opaque>(m: &SurrogateMappingMetadata<P, F>) -> Value {
    record([
        (
            "performance_prediction_metadata",
            maybe(m.performance_prediction_metadata.as_ref(), Opaque::value),
        ),
        (
            "physical_feasibility_prediction_metadata",
            maybe(
                m.physical_feasibility_prediction_metadata.as_ref(),
                Opaque::value,
            ),
        ),
        (
            "performance_prediction_skipped",
            maybe(m.performance_prediction_skipped.as_ref(), boolean),
        ),
        (
            "physical_feasibility_prediction_skipped",
            maybe(m.physical_feasibility_prediction_skipped.as_ref(), boolean),
        ),
    ])
}

/// Copy native optional measure groups and supply their explicit foreign metadata representation.
fn result<M>(r: &MappingResult<M>, metadata: Option<Value>) -> BridgeResult<Value> {
    Ok(Value::Object(ObjectCell::new(
        "MappingResult",
        MappingResult::new(
            r.n_samples(),
            r.performance().cloned(),
            r.physical_feasibility().cloned(),
            metadata,
        )?,
    )))
}

/// Adapt an explicit predictor or copied native model template. Retain the original native prediction output object.
/// With `mean_only`, a model predictor returns only its means, and the retained Prediction has no deviations.
/// A model that supports mean-only prediction then skips its deviation work, for example the Gaussian-process
/// variance solve. A callable predictor returns its own MappingPrediction, so `mean_only` rejects it.
fn predictor(value: Value, current: ContextSlot, mean_only: bool) -> BridgeResult<Predictor> {
    match &value {
        Value::Callback(_) if mean_only => {
            return Err(BridgeError::invalid(
                "mean_only requires Surrogate or CallbackSurrogate predictors; a callable returns its own MappingPrediction",
            ));
        }
        Value::Callback(_) => {}
        Value::Object(o) if matches!(o.class(), "Surrogate" | "CallbackSurrogate") => {}
        _ => {
            return Err(BridgeError::type_error(
                "mapping predictor must be Surrogate, CallbackSurrogate, or a callable returning MappingPrediction",
            ));
        }
    }
    let model = match &value {
        Value::Object(object) => Some(crate::ops::surrogate::model_template(
            object,
            &context(&current),
        )?),
        _ => None,
    };
    Ok(Box::new(move |samples| {
        let c = context(&current);
        match &value {
            Value::Callback(_) => call(&value, vec![real(&samples)], &c, |v| {
                native::<MappingPrediction<Value>>(&v)
            }),
            Value::Object(_) => {
                let model = model.as_ref().expect("checked native model template");
                model.activate(&c);
                let prediction = if mean_only {
                    Prediction::new(model.predict_mean(samples)?, None, None)?
                } else {
                    model.predict(samples)?
                };
                Ok(MappingPrediction {
                    values: prediction.mean.clone(),
                    output: Value::Object(ObjectCell::new("Prediction", prediction)),
                })
            }
            _ => unreachable!("checked predictor"),
        }
    }))
}

/// Run all four native surrogate channel combinations through the same explicit operation.
macro_rules! surrogate {
    ($state:expr, $inner:ident, $body:expr) => {
        match $state {
            SurrogateInner::Neither($inner) => $body,
            SurrogateInner::Performance($inner) => $body,
            SurrogateInner::Feasibility($inner) => $body,
            SurrogateInner::Both($inner) => $body,
        }
    };
}

/// Register checked typed records and complete native callable and surrogate facade classes.
pub(super) fn register(registry: &mut Registry) {
    add_class(
        registry,
        "MappingResult",
        "Declared sample count, optional measure groups without NaN, and opaque typed metadata. None differs from available zero-column matrices.",
        const {
            &[
                req("n_samples", ParamKind::UInt),
                opt("performance", ParamKind::Any, "None"),
                opt("physical_feasibility", ParamKind::Any, "None"),
                opt("metadata", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            Ok(Value::Object(ObjectCell::new(
                "MappingResult",
                MappingResult::new(
                    a.usize("n_samples")?,
                    a.optional("performance").map(a2).transpose()?,
                    a.optional("physical_feasibility").map(a2).transpose()?,
                    a.optional("metadata").cloned(),
                )?,
            )))
        },
        const {
            &[method(
                "to_response",
                "Explicitly convert unavailable groups to zero-column MappingResponse groups. Preserve this original record and metadata.",
                &[],
                |o, _, _| {
                    o.with::<MappingResult<Value>, _>(|s| {
                        Ok(Value::Object(ObjectCell::new(
                            "MappingResponse",
                            s.clone().into_response()?.0,
                        )))
                    })
                },
            )]
        },
        const {
            &[
                getter(
                    "n_samples",
                    "Declared row count, even with both groups absent.",
                    |o, _| {
                        o.with::<MappingResult<Value>, _>(|s| Ok(Value::UInt(s.n_samples() as u64)))
                    },
                ),
                getter(
                    "performance",
                    "Copied performance measures or None.",
                    |o, _| o.with::<MappingResult<Value>, _>(|s| Ok(maybe(s.performance(), real))),
                ),
                getter(
                    "physical_feasibility",
                    "Copied physical measures or None; empty groups stay available.",
                    |o, _| {
                        o.with::<MappingResult<Value>, _>(|s| {
                            Ok(maybe(s.physical_feasibility(), real))
                        })
                    },
                ),
                getter(
                    "metadata",
                    "Original typed metadata handle or None.",
                    |o, _| {
                        o.with::<MappingResult<Value>, _>(|s| {
                            Ok(s.metadata().cloned().unwrap_or(Value::None))
                        })
                    },
                ),
            ]
        },
    );
    add_class(
        registry,
        "MeasureOutput",
        "Real feasibility measure rows and opaque typed auxiliary output. The consuming native adapter validates numerical domain and row alignment.",
        const {
            &[
                req("values", ParamKind::RealArray),
                opt("metadata", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            Ok(Value::Object(ObjectCell::new(
                "MeasureOutput",
                MeasureOutput {
                    values: a2(a.required("values")?)?,
                    metadata: a.optional("metadata").cloned(),
                },
            )))
        },
        &[],
        const {
            &[
                getter("values", "Copied real measure rows.", |o, _| {
                    o.with::<MeasureOutput<Value>, _>(|s| Ok(real(&s.values)))
                }),
                getter(
                    "metadata",
                    "Original typed auxiliary output or None.",
                    |o, _| {
                        o.with::<MeasureOutput<Value>, _>(|s| {
                            Ok(s.metadata.clone().unwrap_or(Value::None))
                        })
                    },
                ),
            ]
        },
    );
    add_class(
        registry,
        "MappingPrediction",
        "Explicit predicted means and their original typed model output. Native consumption validates finite aligned rows.",
        const {
            &[
                req("values", ParamKind::RealArray),
                req("output", ParamKind::Any),
            ]
        },
        |a, _| {
            Ok(Value::Object(ObjectCell::new(
                "MappingPrediction",
                MappingPrediction {
                    values: a2(a.required("values")?)?,
                    output: a.required("output")?.clone(),
                },
            )))
        },
        &[],
        const {
            &[
                getter("values", "Copied predicted means.", |o, _| {
                    o.with::<MappingPrediction<Value>, _>(|s| Ok(real(&s.values)))
                }),
                getter("output", "Original typed model output.", |o, _| {
                    o.with::<MappingPrediction<Value>, _>(|s| Ok(s.output.clone()))
                }),
            ]
        },
    );
    add_class(
        registry,
        "CallableMapping",
        "Native source precedence: system feasibility overrides separate feasibility and defaults, including available zero-column groups. Preserve original metadata and absent groups.",
        const {
            &[
                req("system_function", ParamKind::Any),
                kw("feasibility_function", ParamKind::Any, "None"),
                kw("default_feasibility", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            let host = a.required("system_function")?.clone();
            callable(&host, "system_function")?;
            let current = slot();
            let system_slot = current.clone();
            let system: System = Box::new(move |x| {
                call(&host, vec![real(&x)], &context(&system_slot), |v| {
                    native::<MappingResult<Value>>(&v)
                })
            });
            let base = CallableMapping::new(system)
                .with_default_feasibility(a.optional("default_feasibility").map(a1).transpose()?);
            let inner = match a.optional("feasibility_function") {
                None => CallableInner::System(base),
                Some(host) => {
                    callable(host, "feasibility_function")?;
                    let host = host.clone();
                    let current = current.clone();
                    CallableInner::Separate(base.with_feasibility_function(
                        move |x: ndarray::ArrayView2<'_, f64>| {
                            call(&host, vec![real(&x)], &context(&current), |v| {
                                native::<MeasureOutput<Value>>(&v)
                            })
                        },
                    ))
                }
            };
            Ok(Value::Object(ObjectCell::new(
                "CallableMapping",
                CallableState {
                    inner,
                    slot: current,
                },
            )))
        },
        const {
            &[
                method(
                    "response",
                    "Return a MappingResult retaining unavailable-versus-empty groups and explicit source metadata. Leave bridge last_output unchanged.",
                    const { &[req("samples", ParamKind::RealArray)] },
                    |o, a, c| {
                        o.with_mut::<CallableState, _>(|s| {
                            let _active = activate(&s.slot, c);
                            let x = a2(a.required("samples")?)?;
                            match &mut s.inner {
                                CallableInner::System(inner) => {
                                    let r = inner.response(x.view())?;
                                    result(&r, r.metadata().map(callable_metadata))
                                }
                                CallableInner::Separate(inner) => {
                                    let r = inner.response(x.view())?;
                                    result(&r, r.metadata().map(callable_metadata))
                                }
                            }
                        })
                    },
                ),
                method(
                    "__call__",
                    "Bridge native response groups to MappingResponse and retain successful bridge metadata.",
                    const { &[req("samples", ParamKind::RealArray)] },
                    |o, a, c| {
                        o.with_mut::<CallableState, _>(|s| {
                            let _active = activate(&s.slot, c);
                            let x = a2(a.required("samples")?)?;
                            let r = match &mut s.inner {
                                CallableInner::System(inner) => inner.map(x.view())?,
                                CallableInner::Separate(inner) => inner.map(x.view())?,
                            };
                            Ok(Value::Object(ObjectCell::new("MappingResponse", r)))
                        })
                    },
                ),
                method(
                    "take_output",
                    "Move out and clear metadata from the last successful bridge call.",
                    &[],
                    |o, _, _| {
                        o.with_mut::<CallableState, _>(|s| {
                            Ok(match &mut s.inner {
                                CallableInner::System(inner) => {
                                    maybe(inner.take_output().as_ref(), callable_metadata)
                                }
                                CallableInner::Separate(inner) => {
                                    maybe(inner.take_output().as_ref(), callable_metadata)
                                }
                            })
                        })
                    },
                ),
            ]
        },
        const {
            &[getter(
                "last_output",
                "Metadata from the last successful bridge call, or None.",
                |o, _| {
                    o.with::<CallableState, _>(|s| {
                        Ok(match &s.inner {
                            CallableInner::System(inner) => {
                                maybe(inner.last_output(), callable_metadata)
                            }
                            CallableInner::Separate(inner) => {
                                maybe(inner.last_output(), callable_metadata)
                            }
                        })
                    })
                },
            )]
        },
    );
    add_class(
        registry,
        "SurrogateMapping",
        "Native prediction/default channels with independent trusted ranges. Present models override defaults; skipped rows get positive infinity and explicit skip masks. mean_only=True predicts model means only; the retained Predictions then have no deviations. performance_measure_index and feasibility_measure_index (None: every column; else a nonempty list of zero-based prediction columns, in order) select model columns. A trusted range or a measure index without the model of its group fails at construction.",
        const {
            &[
                kw("performance_model", ParamKind::Any, "None"),
                kw("feasibility_model", ParamKind::Any, "None"),
                kw("default_performance", ParamKind::Any, "None"),
                kw("default_feasibility", ParamKind::Any, "None"),
                kw("performance_trusted_range", ParamKind::Any, "None"),
                kw("feasibility_trusted_range", ParamKind::Any, "None"),
                kw("mean_only", ParamKind::Bool, "false"),
                kw("performance_measure_index", ParamKind::Any, "None"),
                kw("feasibility_measure_index", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            let current = slot();
            // The measure groups use only the means. The default keeps the full Prediction as metadata.
            let mean_only = match a.optional("mean_only") {
                Some(value) => value.as_bool()?,
                None => false,
            };
            let performance = a
                .optional("performance_model")
                .map(|v| predictor(v.clone(), current.clone(), mean_only))
                .transpose()?;
            let feasibility = a
                .optional("feasibility_model")
                .map(|v| predictor(v.clone(), current.clone(), mean_only))
                .transpose()?;
            let native = SurrogateMapping::new()
                .with_default_performance(a.optional("default_performance").map(a1).transpose()?)
                .with_default_feasibility(a.optional("default_feasibility").map(a1).transpose()?)
                .with_performance_trusted_range(
                    a.optional("performance_trusted_range")
                        .map(a2)
                        .transpose()?,
                )?
                .with_feasibility_trusted_range(
                    a.optional("feasibility_trusted_range")
                        .map(a2)
                        .transpose()?,
                )?
                .with_performance_measure_index(
                    a.optional("performance_measure_index")
                        .map(indices)
                        .transpose()?,
                )?
                .with_feasibility_measure_index(
                    a.optional("feasibility_measure_index")
                        .map(indices)
                        .transpose()?,
                )?;
            let inner = match (performance, feasibility) {
                (None, None) => SurrogateInner::Neither(native),
                (Some(p), None) => SurrogateInner::Performance(native.with_performance_model(p)),
                (None, Some(f)) => SurrogateInner::Feasibility(native.with_feasibility_model(f)),
                (Some(p), Some(f)) => {
                    SurrogateInner::Both(native.with_performance_model(p).with_feasibility_model(f))
                }
            };
            // The models attach after the ranges and indices, so check the group requirements now.
            surrogate!(&inner, mapping, mapping.validate())?;
            Ok(Value::Object(ObjectCell::new(
                "SurrogateMapping",
                SurrogateState {
                    inner,
                    slot: current,
                },
            )))
        },
        const {
            &[
                method(
                    "response",
                    "Return optional finite mean groups and complete native model metadata. All-skipped channels still query zero rows once for output width.",
                    const { &[req("samples", ParamKind::RealArray)] },
                    |o, a, c| {
                        o.with_mut::<SurrogateState, _>(|s| {
                            let _active = activate(&s.slot, c);
                            let x = a2(a.required("samples")?)?;
                            surrogate!(&mut s.inner, inner, {
                                let r = inner.response(x.view())?;
                                result(&r, r.metadata().map(surrogate_metadata))
                            })
                        })
                    },
                ),
                method(
                    "__call__",
                    "Bridge native optional means to MappingResponse and retain per-model bridge metadata.",
                    const { &[req("samples", ParamKind::RealArray)] },
                    |o, a, c| {
                        o.with_mut::<SurrogateState, _>(|s| {
                            let _active = activate(&s.slot, c);
                            let x = a2(a.required("samples")?)?;
                            let r = surrogate!(&mut s.inner, inner, inner.map(x.view())?);
                            Ok(Value::Object(ObjectCell::new("MappingResponse", r)))
                        })
                    },
                ),
                method(
                    "take_output",
                    "Move out and clear the latest successful model-output record.",
                    &[],
                    |o, _, _| {
                        o.with_mut::<SurrogateState, _>(|s| {
                            Ok(surrogate!(
                                &mut s.inner,
                                inner,
                                maybe(inner.take_output().as_ref(), surrogate_metadata)
                            ))
                        })
                    },
                ),
            ]
        },
        const {
            &[getter(
                "last_output",
                "Latest successful bridge model outputs and skip masks, or None.",
                |o, _| {
                    o.with::<SurrogateState, _>(|s| {
                        Ok(surrogate!(
                            &s.inner,
                            inner,
                            maybe(inner.last_output(), surrogate_metadata)
                        ))
                    })
                },
            )]
        },
    );
}
