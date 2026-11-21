//! Native fixed-coordinate data reduction and functional curves with synchronous caller-owned factories.

use super::mapping::{ContextSlot, activate, call, callable, context, response, slot};
use super::*;
use designopt_core::{
    ContinuousMappingOptions, ContinuousVariableMapping, ContinuousVariableMappingWithFactory,
    FixedVariableMapping, FunctionalCurve, FunctionalVariable,
};

struct FixedState {
    inner: FixedVariableMapping<()>,
    mapping: Option<Value>,
}
type Factory = Box<
    dyn for<'a, 'b> FnMut(
        ndarray::ArrayView1<'a, f64>,
        ndarray::ArrayView1<'b, f64>,
    ) -> designopt_core::Result<FunctionalCurve<'static>>,
>;
type CustomMapping = ContinuousVariableMappingWithFactory<(), Factory, FunctionalCurve<'static>>;
enum FunctionalMapping {
    Builtin(ContinuousVariableMapping<()>),
    Custom(CustomMapping),
}
struct ContinuousState {
    inner: FunctionalMapping,
    mapping: Option<Value>,
    slot: ContextSlot,
}
struct CurveState {
    inner: FunctionalCurve<'static>,
    slot: ContextSlot,
}

/// Validate optional callable values before storing them in affine adapters.
fn optional_callable(value: Option<&Value>, name: &str) -> BridgeResult<Option<Value>> {
    if let Some(value) = value {
        callable(value, name)?;
    }
    Ok(value.cloned())
}

/// Copy strict index groups. Group order, repeats, and empty groups stay unchanged.
fn groups(value: &Value) -> BridgeResult<Vec<Vec<usize>>> {
    value.as_list()?.iter().map(indices).collect()
}

/// Adapt an interpolation factory. It receives copied [locations, values] and returns a callable curve.
fn factory(host: Value, current: ContextSlot) -> Factory {
    Box::new(move |locations, values| {
        let curve = call(
            &host,
            vec![real(&locations), real(&values)],
            &context(&current),
            |v| {
                callable(&v, "interpolator_factory result")?;
                Ok(v)
            },
        )?;
        let current = current.clone();
        let rule: FunctionalCurve<'static> = Box::new(move |queries| {
            call(&curve, vec![real(&queries)], &context(&current), |v| {
                arr(&v)
            })
        });
        Ok(rule)
    })
}

/// Install the caller's factory without changing validated native support configuration.
fn from_native(
    inner: ContinuousVariableMapping<()>,
    mapping: Option<&Value>,
    custom: Option<&Value>,
) -> BridgeResult<Value> {
    let mapping = optional_callable(mapping, "mapping")?;
    let custom = optional_callable(custom, "interpolator_factory")?;
    let current = slot();
    let inner = match custom {
        Some(host) => FunctionalMapping::Custom(
            inner.with_interpolator_factory(factory(host, current.clone()))?,
        ),
        None => FunctionalMapping::Builtin(inner),
    };
    Ok(Value::Object(ObjectCell::new(
        "ContinuousVariableMapping",
        ContinuousState {
            inner,
            mapping,
            slot: current,
        },
    )))
}

/// Build independently owned native or custom curves from finite matching-width nodal rows.
fn curves(state: &mut ContinuousState, samples: &Array2<f64>) -> BridgeResult<Value> {
    Ok(Value::List(match &mut state.inner {
        FunctionalMapping::Builtin(mapping) => mapping
            .build_functions(samples.view())?
            .into_iter()
            .map(|row| {
                Value::List(
                    row.into_iter()
                        .map(|curve| Value::Object(ObjectCell::new("InterpolationCurve", curve)))
                        .collect(),
                )
            })
            .collect(),
        FunctionalMapping::Custom(mapping) => mapping
            .build_functions(samples.view())?
            .into_iter()
            .map(|row| {
                Value::List(
                    row.into_iter()
                        .map(|inner| {
                            Value::Object(ObjectCell::new(
                                "FunctionalCurve",
                                CurveState {
                                    inner,
                                    slot: state.slot.clone(),
                                },
                            ))
                        })
                        .collect(),
                )
            })
            .collect(),
    }))
}

/// Parse every native functional setup option, including absent fixed support matrices.
fn setup(value: Option<&Value>) -> BridgeResult<ContinuousMappingOptions> {
    let mut o = ContinuousMappingOptions::default();
    for (key, v) in options(
        value,
        "continuous mapping setup",
        &[
            "number_of_free_interpolation_nodes",
            "free_interpolation_nodes",
            "fixed_point_locations",
            "fixed_point_values",
            "component_indices",
            "interpolation_method",
            "extrapolate",
        ],
    )? {
        match key.as_str() {
            "number_of_free_interpolation_nodes" => {
                o.number_of_free_interpolation_nodes = indices(v)?
            }
            // None keeps the grid of the node counts; else one strictly increasing vector per variable.
            "free_interpolation_nodes" => {
                o.free_interpolation_nodes = if matches!(v, Value::None) {
                    None
                } else {
                    Some(v.as_list()?.iter().map(a1).collect::<BridgeResult<_>>()?)
                }
            }
            "fixed_point_locations" => {
                o.fixed_point_locations = if matches!(v, Value::None) {
                    None
                } else {
                    Some(a2(v)?)
                }
            }
            "fixed_point_values" => {
                o.fixed_point_values = if matches!(v, Value::None) {
                    None
                } else {
                    Some(a2(v)?)
                }
            }
            "component_indices" => o.component_indices = groups(v)?,
            "interpolation_method" => {
                o.interpolation_method = super::geometry::interpolation_method(v.as_text()?)?
            }
            "extrapolate" => o.extrapolate = v.as_bool()?,
            _ => unreachable!("checked keys"),
        }
    }
    Ok(o)
}

/// Register native fixed-variable and continuous-variable interfaces. Factory-only curves have no public constructor.
pub(super) fn register(registry: &mut Registry) {
    add_class(
        registry,
        "FixedVariableMapping",
        "Prescribed finite coordinates and free-column reduction. All-fixed mappings accept zero columns. Optional models return aligned MappingResponse objects.",
        const {
            &[
                req("coordinates", ParamKind::List),
                kw("mapping", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            Ok(Value::Object(ObjectCell::new(
                "FixedVariableMapping",
                FixedState {
                    inner: FixedVariableMapping::new((), coordinates(a.required("coordinates")?)?)?,
                    mapping: optional_callable(a.optional("mapping"), "mapping")?,
                },
            )))
        },
        const {
            &[
                method(
                    "expand",
                    "Expand finite reduced rows to copied finite full-coordinate rows.",
                    const { &[req("samples", ParamKind::RealArray)] },
                    |o, a, _| {
                        o.with::<FixedState, _>(|s| {
                            Ok(real(&s.inner.expand(v2(a.required("samples")?)?)?))
                        })
                    },
                ),
                method(
                    "reduce_bounds",
                    "Remove fixed coordinates from two finite full-width vectors. Callers own ordering and fixed-coordinate feasibility.",
                    const {
                        &[
                            req("lower", ParamKind::RealArray),
                            req("upper", ParamKind::RealArray),
                        ]
                    },
                    |o, a, _| {
                        o.with::<FixedState, _>(|s| {
                            let (l, u) = s.inner.reduce_bounds(
                                v1(a.required("lower")?)?,
                                v1(a.required("upper")?)?,
                            )?;
                            Ok(Value::List(vec![real(&l), real(&u)]))
                        })
                    },
                ),
                method(
                    "transform_design_data",
                    "Reduce optional full vectors and remap component groups. Absent or empty input vectors stay None; supplied all-fixed vectors become available empty vectors.",
                    const {
                        &[
                            kw("lower_bound", ParamKind::Any, "None"),
                            kw("upper_bound", ParamKind::Any, "None"),
                            kw("initial_design", ParamKind::Any, "None"),
                            kw("component_indices", ParamKind::Any, "None"),
                        ]
                    },
                    |o, a, _| {
                        o.with::<FixedState, _>(|s| {
                            let l = a.optional("lower_bound").map(a1).transpose()?;
                            let u = a.optional("upper_bound").map(a1).transpose()?;
                            let x = a.optional("initial_design").map(a1).transpose()?;
                            let groups = a
                                .optional("component_indices")
                                .map(groups)
                                .transpose()?
                                .unwrap_or_default();
                            evidence(&s.inner.transform_design_data(
                                l.as_ref().map(|v| v.view()),
                                u.as_ref().map(|v| v.view()),
                                x.as_ref().map(|v| v.view()),
                                &groups,
                            )?)
                        })
                    },
                ),
                method(
                    "__call__",
                    "Expand finite rows, call the optional model synchronously, and require one MappingResponse row per input design.",
                    const { &[req("samples", ParamKind::RealArray)] },
                    |o, a, c| {
                        o.with::<FixedState, _>(|s| {
                            let host = s.mapping.as_ref().ok_or_else(|| {
                                BridgeError::invalid(
                                    "calling this adapter requires a mapping callback",
                                )
                            })?;
                            let samples = a2(a.required("samples")?)?;
                            let full = s.inner.expand(samples.view())?;
                            Ok(Value::Object(ObjectCell::new(
                                "MappingResponse",
                                call(host, vec![real(&full)], c, |v| {
                                    response(&v, samples.nrows())
                                })?,
                            )))
                        })
                    },
                ),
            ]
        },
        const {
            &[
                getter(
                    "free_dimension",
                    "Required number of free input columns.",
                    |o, _| {
                        o.with::<FixedState, _>(|s| {
                            Ok(Value::UInt(s.inner.free_dimension() as u64))
                        })
                    },
                ),
                getter(
                    "free_indices",
                    "Original zero-based free indices in increasing order.",
                    |o, _| o.with::<FixedState, _>(|s| Ok(index_list(&s.inner.free_indices()))),
                ),
            ]
        },
    );
    add_op(
        registry,
        "FixedVariableMapping.from_mask",
        "Construct from an actual Boolean full-coordinate mask and one finite value per true entry.",
        const {
            &[
                req("is_fixed", ParamKind::BoolArray),
                req("fixed_values", ParamKind::RealArray),
                kw("mapping", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            Ok(Value::Object(ObjectCell::new(
                "FixedVariableMapping",
                FixedState {
                    inner: FixedVariableMapping::from_mask(
                        (),
                        b1(a.required("is_fixed")?)?.view(),
                        v1(a.required("fixed_values")?)?,
                    )?,
                    mapping: optional_callable(a.optional("mapping"), "mapping")?,
                },
            )))
        },
    );
    registry.register_class(Class { name: "FunctionalCurve", doc: "Caller-owned mutable interpolation rule. Query/output shape and nonfinite policies belong to that rule. Created only by custom factories.", constructor: None,
        methods: const { &[method("__call__", "Evaluate a copied real query array. Preserve real scalar or array output shape and the first callback failure.", const { &[req("queries", ParamKind::Any)] }, |o, a, c| o.with_mut::<CurveState, _>(|s| { let _active = activate(&s.slot, c); Ok(real(&(s.inner)(arr(a.required("queries")?)?.view())?)) }))] }, getters: &[] }).expect("unique factory-only FunctionalCurve");
    add_class(
        registry,
        "ContinuousVariableMapping",
        "Reconstruct native functional-variable curves from finite nodal design rows. Custom factories own interpolation and extrapolation policy.",
        const {
            &[
                req("variables", ParamKind::List),
                kw("mapping", ParamKind::Any, "None"),
                kw("method", ParamKind::Any, "None"),
                kw("extrapolate", ParamKind::Any, "None"),
                kw("interpolator_factory", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            if a.optional("interpolator_factory").is_some()
                && (a.optional("method").is_some() || a.optional("extrapolate").is_some())
            {
                return Err(BridgeError::invalid(
                    "custom factories own interpolation policy; omit method and extrapolate",
                ));
            }
            let variables = a
                .list("variables")?
                .iter()
                .map(native::<FunctionalVariable>)
                .collect::<BridgeResult<_>>()?;
            let mut inner = ContinuousVariableMapping::new((), variables)?;
            inner.set_method(super::geometry::interpolation_method(
                a.optional("method").map_or(Ok("pchip"), Value::as_text)?,
            )?);
            inner.set_extrapolate(a.optional("extrapolate").map_or(Ok(true), Value::as_bool)?);
            from_native(
                inner,
                a.optional("mapping"),
                a.optional("interpolator_factory"),
            )
        },
        const {
            &[
                method(
                    "set_method",
                    "Select pchip or linear for native curves. Custom factories reject policy changes.",
                    const { &[req("method", ParamKind::Text)] },
                    |o, a, _| {
                        o.with_mut::<ContinuousState, _>(|s| match &mut s.inner {
                            FunctionalMapping::Builtin(m) => {
                                m.set_method(super::geometry::interpolation_method(
                                    a.text("method")?,
                                )?);
                                Ok(Value::None)
                            }
                            FunctionalMapping::Custom(_) => Err(BridgeError::invalid(
                                "custom factories own interpolation policy",
                            )),
                        })
                    },
                ),
                method(
                    "set_extrapolate",
                    "Set native extrapolation. Single-support native curves remain constant everywhere; custom factories reject policy changes.",
                    const { &[req("enabled", ParamKind::Bool)] },
                    |o, a, _| {
                        o.with_mut::<ContinuousState, _>(|s| match &mut s.inner {
                            FunctionalMapping::Builtin(m) => {
                                m.set_extrapolate(a.boolean("enabled")?);
                                Ok(Value::None)
                            }
                            FunctionalMapping::Custom(_) => Err(BridgeError::invalid(
                                "custom factories own extrapolation policy",
                            )),
                        })
                    },
                ),
                method(
                    "build_functions",
                    "Return independently owned curve lists for finite matching-width sample rows. Empty batches make no factory calls.",
                    const { &[req("samples", ParamKind::RealArray)] },
                    |o, a, c| {
                        o.with_mut::<ContinuousState, _>(|s| {
                            let _active = activate(&s.slot, c);
                            curves(s, &a2(a.required("samples")?)?)
                        })
                    },
                ),
                method(
                    "__call__",
                    "Build curves natively, call the optional system mapping synchronously, and require an aligned MappingResponse.",
                    const { &[req("samples", ParamKind::RealArray)] },
                    |o, a, c| {
                        o.with_mut::<ContinuousState, _>(|s| {
                            let _active = activate(&s.slot, c);
                            let host = s.mapping.clone().ok_or_else(|| {
                                BridgeError::invalid(
                                    "calling this adapter requires a mapping callback",
                                )
                            })?;
                            let x = a2(a.required("samples")?)?;
                            let curves = curves(s, &x)?;
                            Ok(Value::Object(ObjectCell::new(
                                "MappingResponse",
                                call(&host, vec![curves], c, |v| response(&v, x.nrows()))?,
                            )))
                        })
                    },
                ),
            ]
        },
        const {
            &[getter(
                "n_discrete_values",
                "Finite row width after fixed support nodes remove coincident free nodes.",
                |o, _| {
                    o.with::<ContinuousState, _>(|s| {
                        Ok(Value::UInt(match &s.inner {
                            FunctionalMapping::Builtin(m) => m.n_discrete_values(),
                            FunctionalMapping::Custom(m) => m.n_discrete_values(),
                        } as u64))
                    })
                },
            )]
        },
    );
    add_op(
        registry,
        "ContinuousVariableMapping.from_design_spaces",
        "Expand location/value bounds, initial values, and component groups over native free nodes. Return mapping and copied expanded data. Preserve fixed-node replacement and absent support matrices. The option free_interpolation_nodes (None: the node-count grid) gives one strictly increasing node vector per functional variable inside its base bounds; a node count other than one together with it fails.",
        const {
            &[
                req("base_variable_bounds", ParamKind::RealArray),
                req("functional_bounds", ParamKind::RealArray),
                req("initial_design", ParamKind::RealArray),
                kw("mapping", ParamKind::Any, "None"),
                kw("options", ParamKind::Any, "None"),
                kw("interpolator_factory", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            if a.optional("interpolator_factory").is_some()
                && a.optional("options").is_some_and(|v| {
                    v.field("interpolation_method").ok().flatten().is_some()
                        || v.field("extrapolate").ok().flatten().is_some()
                })
            {
                return Err(BridgeError::invalid(
                    "custom factories own interpolation policy; omit interpolation_method and extrapolate",
                ));
            }
            let r = ContinuousVariableMapping::from_design_spaces(
                (),
                v2(a.required("base_variable_bounds")?)?,
                v2(a.required("functional_bounds")?)?,
                v1(a.required("initial_design")?)?,
                &setup(a.optional("options"))?,
            )?;
            let mapping = from_native(
                r.mapping,
                a.optional("mapping"),
                a.optional("interpolator_factory"),
            )?;
            Ok(record([
                ("mapping", mapping),
                ("functional_bounds", real(&r.functional_bounds)),
                ("initial_design", real(&r.initial_design)),
                (
                    "component_indices",
                    Value::List(r.component_indices.iter().map(|g| index_list(g)).collect()),
                ),
            ]))
        },
    );
}
