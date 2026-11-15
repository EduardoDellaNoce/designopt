//! Native interpolation, functional-variable support, ellipsoids, distances, and batch box volumes.

use super::*;
use designopt_core::{
    ContinuousVariableMapping, Ellipsoid, FunctionalVariable, InterpolationCurve,
    InterpolationMethod, PreparedDistanceMetric,
};

/// Parse the explicit native interpolation rule. Unknown rules never select another algorithm.
pub(super) fn interpolation_method(name: &str) -> BridgeResult<InterpolationMethod> {
    match name {
        "pchip" => Ok(InterpolationMethod::Pchip),
        "linear" => Ok(InterpolationMethod::Linear),
        _ => Err(BridgeError::invalid("method must be pchip or linear")),
    }
}

/// Register checked native geometry. Constructors copy inputs; all properties return independent values.
pub(super) fn register(registry: &mut Registry) {
    add_class(
        registry,
        "InterpolationCurve",
        "Finite aligned scalar supports with linear or shape-preserving cubic interpolation. Locations strictly increase.",
        const {
            &[
                req("locations", ParamKind::RealArray),
                req("values", ParamKind::RealArray),
                kw("method", ParamKind::Text, "pchip"),
                kw("extrapolate", ParamKind::Bool, "true"),
            ]
        },
        |a, _| {
            Ok(Value::Object(ObjectCell::new(
                "InterpolationCurve",
                InterpolationCurve::new(
                    a1(a.required("locations")?)?,
                    a1(a.required("values")?)?,
                    interpolation_method(text_or(a, "method", "pchip")?)?,
                    bool_or(a, "extrapolate", true)?,
                )?,
            )))
        },
        const {
            &[method(
                "__call__",
                "Evaluate finite queries. One support defines a constant. Disabled extrapolation rejects outside multi-point queries.",
                const { &[req("queries", ParamKind::RealArray)] },
                |o, a, _| {
                    o.with::<InterpolationCurve, _>(|s| {
                        Ok(real(&s.evaluate(a1(a.required("queries")?)?.view())?))
                    })
                },
            )]
        },
        const {
            &[
                getter(
                    "locations",
                    "Copied increasing support locations.",
                    |o, _| o.with::<InterpolationCurve, _>(|s| Ok(real(s.locations()))),
                ),
                getter("values", "Copied support values.", |o, _| {
                    o.with::<InterpolationCurve, _>(|s| Ok(real(s.values())))
                }),
            ]
        },
    );
    add_class(
        registry,
        "FunctionalVariable",
        "Free support nodes and prescribed fixed values. Fixed nodes replace coincident free nodes.",
        const {
            &[
                req("free_locations", ParamKind::RealArray),
                kw("fixed_locations", ParamKind::Any, "None"),
                kw("fixed_values", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            Ok(Value::Object(ObjectCell::new(
                "FunctionalVariable",
                FunctionalVariable::new(
                    a1(a.required("free_locations")?)?,
                    a.optional("fixed_locations")
                        .map(a1)
                        .transpose()?
                        .unwrap_or_default(),
                    a.optional("fixed_values")
                        .map(a1)
                        .transpose()?
                        .unwrap_or_default(),
                )?,
            )))
        },
        &[],
        const {
            &[
                getter("free_locations", "Copied remaining free nodes.", |o, _| {
                    o.with::<FunctionalVariable, _>(|s| Ok(real(s.free_locations())))
                }),
                getter("fixed_locations", "Copied sorted fixed nodes.", |o, _| {
                    o.with::<FunctionalVariable, _>(|s| Ok(real(s.fixed_locations())))
                }),
                getter("fixed_values", "Copied prescribed values.", |o, _| {
                    o.with::<FunctionalVariable, _>(|s| Ok(real(s.fixed_values())))
                }),
            ]
        },
    );
    add_op(
        registry,
        "build_functional_samples",
        "Build one curve list per finite sample row. Columns concatenate remaining free nodes in variable order.",
        const {
            &[
                req("samples", ParamKind::RealArray),
                req("variables", ParamKind::List),
                kw("method", ParamKind::Text, "pchip"),
                kw("extrapolate", ParamKind::Bool, "true"),
            ]
        },
        |a, _| {
            let variables = a
                .list("variables")?
                .iter()
                .map(native::<FunctionalVariable>)
                .collect::<BridgeResult<Vec<_>>>()?;
            let mut mapping = ContinuousVariableMapping::new((), variables)?;
            mapping.set_method(interpolation_method(text_or(a, "method", "pchip")?)?);
            mapping.set_extrapolate(bool_or(a, "extrapolate", true)?);
            Ok(Value::List(
                mapping
                    .build_functions(a2(a.required("samples")?)?.view())?
                    .into_iter()
                    .map(|row| {
                        Value::List(
                            row.into_iter()
                                .map(|s| Value::Object(ObjectCell::new("InterpolationCurve", s)))
                                .collect(),
                        )
                    })
                    .collect(),
            ))
        },
    );
    add_class(
        registry,
        "Ellipsoid",
        "Finite center, positive semi-axes, and orthonormal local-to-global rotation. Omitted rotation uses identity.",
        const {
            &[
                req("center", ParamKind::RealArray),
                req("semi_axes", ParamKind::RealArray),
                opt("rotation", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            let center = a1(a.required("center")?)?;
            let rotation = a
                .optional("rotation")
                .map(a2)
                .transpose()?
                .unwrap_or_else(|| Array2::eye(center.len()));
            Ok(Value::Object(ObjectCell::new(
                "Ellipsoid",
                Ellipsoid::new(center, a1(a.required("semi_axes")?)?, rotation)?,
            )))
        },
        const {
            &[
                method(
                    "classify",
                    "Return [membership, squared-radius-minus-one]. Finite tolerance changes membership only.",
                    const {
                        &[
                            req("samples", ParamKind::RealArray),
                            opt("tolerance", ParamKind::Real, "0.0"),
                        ]
                    },
                    |o, a, _| {
                        o.with::<Ellipsoid, _>(|s| {
                            let (b, r) = s.classify(
                                a2(a.required("samples")?)?.view(),
                                real_or(a, "tolerance", 0.0)?,
                            )?;
                            Ok(Value::List(vec![boolean(&b), real(&r)]))
                        })
                    },
                ),
                method(
                    "quadratic_form",
                    "Return positive-definite inverse-square geometry or a numerical error if unrepresentable.",
                    &[],
                    |o, _, _| o.with::<Ellipsoid, _>(|s| Ok(real(&s.quadratic_form()?))),
                ),
            ]
        },
        const {
            &[
                getter("center", "Copied center vector.", |o, _| {
                    o.with::<Ellipsoid, _>(|s| Ok(real(s.center())))
                }),
                getter("semi_axes", "Copied positive semi-axes.", |o, _| {
                    o.with::<Ellipsoid, _>(|s| Ok(real(s.semi_axes())))
                }),
                getter("rotation", "Copied orthonormal rotation.", |o, _| {
                    o.with::<Ellipsoid, _>(|s| Ok(real(s.rotation())))
                }),
                getter(
                    "volume",
                    "Positive native volume; unrepresentable results fail.",
                    |o, _| o.with::<Ellipsoid, _>(|s| Ok(Value::Real(s.volume()?))),
                ),
            ]
        },
    );
    add_op(
        registry,
        "pairwise_distances",
        "Compare finite sample rows with supplied geometry. Undefined cosine/correlation and singular covariance fail. workers fills blocks of output rows on several threads; the distances do not depend on it.",
        const {
            &[
                req("first", ParamKind::RealArray),
                req("second", ParamKind::RealArray),
                kw("metric", ParamKind::Text, "euclidean"),
                kw("power", ParamKind::Any, "None"),
                kw("variance", ParamKind::Any, "None"),
                kw("inverse_covariance", ParamKind::Any, "None"),
                kw("workers", ParamKind::UInt, "1"),
            ]
        },
        |a, _| {
            let name = text_or(a, "metric", "euclidean")?;
            if (a.optional("power").is_some() && name != "minkowski")
                || (a.optional("variance").is_some() && name != "seuclidean")
                || (a.optional("inverse_covariance").is_some() && name != "mahalanobis")
            {
                return Err(BridgeError::invalid(
                    "metric parameters must belong to the selected metric",
                ));
            }
            let mut fields = vec![("metric".into(), Value::Text(name.into()))];
            for key in ["power", "variance", "inverse_covariance"] {
                if let Some(value) = a.optional(key) {
                    fields.push((key.into(), value.clone()));
                }
            }
            let first = a2(a.required("first")?)?;
            let prepared = PreparedDistanceMetric::new(
                super::distance::metric(Some(&Value::Record(fields)))?,
                first.ncols(),
            )?;
            Ok(real(&designopt_core::pairwise_distances_with_workers(
                first.view(),
                a2(a.required("second")?)?.view(),
                &prepared,
                super::distance::workers(a)?,
            )?))
        },
    );
    add_op(
        registry,
        "box_volumes",
        "Return one native scalar-kernel volume per finite ordered bound row. Factors are nonnegative scalars or row vectors. Preserve native overflow and underflow.",
        const {
            &[
                req("lower", ParamKind::RealArray),
                req("upper", ParamKind::RealArray),
                opt("factors", ParamKind::Any, "1.0"),
            ]
        },
        |a, _| {
            let factors = match a.get("factors") {
                None => Array1::from_vec(vec![1.0]),
                Some(value) => scalar_vector(Some(value), "factors")?.ok_or_else(|| {
                    BridgeError::type_error("factors must be a real scalar or vector")
                })?,
            };
            Ok(real(&designopt_core::box_volumes(
                a2(a.required("lower")?)?.view(),
                a2(a.required("upper")?)?.view(),
                Some(factors.view()),
            )?))
        },
    );
}
