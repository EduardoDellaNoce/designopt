//! Native interpolation, functional-variable support, ellipsoids, distances, and batch box volumes.

use super::*;
use designopt_core::{
    ContinuousVariableMapping, Ellipsoid, FunctionalVariable, InterpolationCurve,
    InterpolationMethod, PreparedDistanceMetric,
};

/// Parse the explicit native interpolation rule. Unknown rules never select another algorithm.
pub(super) fn interpolation_method(name: &str) -> BridgeResult<InterpolationMethod> {
    match designopt_core::choice!(name, ["pchip", "linear"]) {
        Some("pchip") => Ok(InterpolationMethod::Pchip),
        Some("linear") => Ok(InterpolationMethod::Linear),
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
                        Ok(real(&s.evaluate(v1(a.required("queries")?)?)?))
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
                    .build_functions(v2(a.required("samples")?)?)?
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
                                v2(a.required("samples")?)?,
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
            let name = designopt_core::choice!(name, ["minkowski", "seuclidean", "mahalanobis"])
                .unwrap_or(name);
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
                v2(a.required("second")?)?,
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
                v2(a.required("lower")?)?,
                v2(a.required("upper")?)?,
                Some(factors.view()),
            )?))
        },
    );
    add_op(
        registry,
        "compute_affine_rank",
        "Return the affine rank of finite point rows: the dimension of the smallest affine subspace that holds every point, in [0, n_columns], or None when the singular values overflow and the rank is unavailable. Zero rows give 0. Zero columns or a nonfinite entry fail.",
        const { &[req("points", ParamKind::RealArray)] },
        |a, _| {
            Ok(maybe(
                designopt_core::compute_affine_rank(v2(a.required("points")?)?)?,
                |rank| Value::UInt(rank as u64),
            ))
        },
    );
    add_op(
        registry,
        "convert_index_base",
        "Translate zero-based positions between a full list and the subset that the nonempty Boolean vector is_in_subset selects. index_query holds positions (an index array) or a Boolean mask over the source list; a vector is one query and each matrix column is one query. direction is subset-to-full or full-to-subset. Return {positions, mask}: positions keep a position query's shape (a Boolean query gives the largest true count of one column as rows), with None for a full position outside the subset and for padding; mask is the Boolean destination mask.",
        const {
            &[
                req("is_in_subset", ParamKind::BoolArray),
                req("index_query", ParamKind::Any),
                req("direction", ParamKind::Text),
            ]
        },
        |a, _| index_base_conversion(a),
    );
}

/// Run `convert_index_base` and copy its result with unavailable positions as None.
///
/// Inputs: the Boolean subset vector, an index or Boolean query of rank one (one query) or two
/// (one query per column), and the exact direction name. Output: the record {positions, mask}.
/// A rank-one query returns a flat position list and a mask vector; a rank-two query returns one
/// list per row and a mask matrix. Errors: an unknown direction, a query of another kind or rank,
/// and every native input error.
fn index_base_conversion(a: &Args) -> BridgeResult<Value> {
    let is_in_subset = b1(a.required("is_in_subset")?)?;
    let name = a.text("direction")?;
    let direction = designopt_core::IndexBaseDirection::from_name(name).ok_or_else(|| {
        BridgeError::invalid("direction must be subset-to-full or full-to-subset")
    })?;
    let (shape, vector) = match a.required("index_query")? {
        Value::IndexArray { shape, .. } | Value::BoolArray { shape, .. } => {
            (shape.clone(), shape.len() == 1)
        }
        _ => {
            return Err(BridgeError::type_error(
                "index_query must be an index array or a Boolean array",
            ));
        }
    };
    if !matches!(shape.len(), 1 | 2) {
        return Err(BridgeError::invalid(
            "index_query must have one or two axes",
        ));
    }
    let columns = if vector {
        (shape[0], 1)
    } else {
        (shape[0], shape[1])
    };
    let conversion = match a.required("index_query")? {
        Value::IndexArray { data, .. } => {
            let positions = data
                .iter()
                .map(|v| {
                    usize::try_from(*v).map_err(|_| BridgeError::invalid("index exceeds usize"))
                })
                .collect::<BridgeResult<Vec<_>>>()?;
            let positions = Array2::from_shape_vec(columns, positions)
                .map_err(|error| BridgeError::invalid(error.to_string()))?;
            designopt_core::convert_index_base(
                is_in_subset.view(),
                designopt_core::IndexQuery::Positions(positions.view()),
                direction,
            )?
        }
        Value::BoolArray { data, .. } => {
            let mask = Array2::from_shape_vec(columns, data.clone())
                .map_err(|error| BridgeError::invalid(error.to_string()))?;
            designopt_core::convert_index_base(
                is_in_subset.view(),
                designopt_core::IndexQuery::Mask(mask.view()),
                direction,
            )?
        }
        _ => unreachable!("checked query kind"),
    };
    let position = |entry: &Option<usize>| maybe(*entry, |p| Value::UInt(p as u64));
    let (positions, mask) = if vector {
        (
            Value::List(
                conversion
                    .positions
                    .column(0)
                    .iter()
                    .map(position)
                    .collect(),
            ),
            boolean(&conversion.mask.column(0)),
        )
    } else {
        (
            Value::List(
                conversion
                    .positions
                    .rows()
                    .into_iter()
                    .map(|row| Value::List(row.iter().map(position).collect()))
                    .collect(),
            ),
            boolean(&conversion.mask),
        )
    };
    Ok(record([("positions", positions), ("mask", mask)]))
}
