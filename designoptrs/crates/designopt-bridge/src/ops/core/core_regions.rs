//! Native statistical geometry, opposite-label selection, farthest-first paths, and bounded rays.

use super::*;
use designopt_core::{
    BoundarySelectionOptions, BoundarySelectionResult, DistanceMetricSource, PointDistanceOptions,
    RegionDistanceOptions, RegionLineSearchOptions,
};

/// Parse supplied metric parameters or explicitly pooled statistical geometry. Unused arrays stay uninterpreted.
///
/// Input: a metric record with an optional source (supplied, the default, or pooled). A supplied record
/// holds metric and its parameters; a pooled record holds only metric (seuclidean or mahalanobis).
pub(super) fn source(value: &Value) -> BridgeResult<DistanceMetricSource> {
    let mut parameters: Vec<_> = value
        .as_record()?
        .iter()
        .filter(|(name, _)| name != "source")
        .cloned()
        .collect();
    let name = value
        .field("source")?
        .map_or(Ok("supplied"), Value::as_text)?;
    match designopt_core::choice!(name, ["supplied", "pooled"]) {
        Some("supplied") => Ok(DistanceMetricSource::Supplied(super::distance::metric(
            Some(&Value::Record(parameters)),
        )?)),
        Some("pooled") => {
            let metric = value
                .field("metric")?
                .ok_or_else(|| BridgeError::invalid("pooled metric requires metric"))?
                .as_text()?;
            let metric =
                designopt_core::choice!(metric, ["seuclidean", "mahalanobis"]).unwrap_or(metric);
            parameters.retain(|(key, _)| {
                !((key == "variance" && metric != "seuclidean")
                    || (key == "inverse_covariance" && metric != "mahalanobis"))
            });
            if parameters.len() != 1 || parameters[0].0 != "metric" {
                return Err(BridgeError::invalid(
                    "pooled metrics require only source and metric; supplied parameters remain authoritative",
                ));
            }
            Ok(DistanceMetricSource::Pooled(
                match designopt_core::choice!(metric, ["seuclidean", "mahalanobis"]) {
                    Some("seuclidean") => {
                        designopt_core::StatisticalDistance::StandardizedEuclidean
                    }
                    Some("mahalanobis") => designopt_core::StatisticalDistance::Mahalanobis,
                    _ => {
                        return Err(BridgeError::invalid(
                            "pooled metric must be seuclidean or mahalanobis",
                        ));
                    }
                },
            ))
        }
        _ => Err(BridgeError::invalid(
            "metric source must be supplied or pooled",
        )),
    }
}

/// Validate boundary metric metadata without reading statistical array values. Single-class inputs need no geometry.
fn boundary_schema(value: &Value) -> BridgeResult<()> {
    Args::options(
        value,
        "distance",
        &[
            "source",
            "metric",
            "power",
            "variance",
            "inverse_covariance",
        ],
    )?;
    let source = value
        .field("source")?
        .map_or(Ok("supplied"), Value::as_text)?;
    let metric = value.field("metric")?.map(Value::as_text).transpose()?;
    match designopt_core::choice!(source, ["supplied", "pooled"]) {
        Some("supplied") => {
            let given = metric.unwrap_or("euclidean");
            designopt_core::choice!(given, super::distance::METRIC_NAMES)
                .map(|_| ())
                .ok_or_else(|| {
                    BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                        "metric",
                        given,
                        super::distance::METRIC_NAMES,
                    ))
                })
        }
        Some("pooled") => {
            let metric =
                metric.ok_or_else(|| BridgeError::invalid("pooled metric requires metric"))?;
            let metric =
                designopt_core::choice!(metric, ["seuclidean", "mahalanobis"]).unwrap_or(metric);
            if !matches!(metric, "seuclidean" | "mahalanobis") {
                return Err(BridgeError::invalid(
                    "pooled metric must be seuclidean or mahalanobis",
                ));
            }
            if value.field("power")?.is_some()
                || (metric == "seuclidean" && value.field("variance")?.is_some())
                || (metric == "mahalanobis" && value.field("inverse_covariance")?.is_some())
            {
                return Err(BridgeError::invalid(
                    "pooled metrics require only source and metric; supplied parameters remain authoritative",
                ));
            }
            Ok(())
        }
        _ => Err(BridgeError::invalid(
            "metric source must be supplied or pooled",
        )),
    }
}

/// Parse fixed metric preparation for one operation.
fn distance(value: Option<&Value>) -> BridgeResult<RegionDistanceOptions> {
    let mut o = RegionDistanceOptions::default();
    for (_, v) in options(value, "region distance", &["metric"])? {
        o.metric = source(v)?;
    }
    Ok(o)
}

/// Host block distance function: one host call per distance block.
///
/// The callback receives `[first, second]`, two finite sample matrices of equal width, and returns
/// the `(first rows, second rows)` matrix of finite nonnegative distances. A host failure is latched
/// and reaches native code as an evaluation error; the native selector checks the returned matrix.
struct HostDistance<'a> {
    callback: &'a CallbackRef,
    context: &'a CallContext,
}
impl designopt_core::DistanceFunction for HostDistance<'_> {
    /// Ask the host for one block of distances.
    fn distances(
        &mut self,
        first: ArrayView2<'_, f64>,
        second: ArrayView2<'_, f64>,
    ) -> designopt_core::Result<Array2<f64>> {
        invoke(
            self.callback,
            vec![real(&first), real(&second)],
            self.context,
            |v| a2(&v),
        )
    }
}

/// Return the host distance function of a region-distance record, if its `metric` is a callback.
///
/// Input: the optional record `{metric}`. Output: the callback, or None for a metric record or no
/// record. Unknown keys fail with the `region distance` message.
fn metric_callback(value: Option<&Value>) -> BridgeResult<Option<&CallbackRef>> {
    for (_, v) in options(value, "region distance", &["metric"])? {
        if let Value::Callback(callback) = v {
            return Ok(Some(callback));
        }
    }
    Ok(None)
}

/// Return the host distance function inside point-distance options, if any.
///
/// Input: the optional record `{normalize_dimensions, distance}`. Output: the callback of
/// `distance.metric`, or None. The other keys are read by `point`.
fn point_callback(value: Option<&Value>) -> BridgeResult<Option<&CallbackRef>> {
    for (key, v) in options(
        value,
        "point distance",
        &["normalize_dimensions", "distance"],
    )? {
        if key == "distance" {
            return metric_callback(Some(v));
        }
    }
    Ok(None)
}

/// Validate only region-distance schema before native boundary preflight.
fn boundary_distance_schema(value: Option<&Value>) -> BridgeResult<()> {
    for (_, v) in options(value, "region distance", &["metric"])? {
        boundary_schema(v)?;
    }
    Ok(())
}

/// Parse coordinate normalization independently from supplied or pooled geometry.
fn point(value: Option<&Value>) -> BridgeResult<PointDistanceOptions> {
    let mut o = PointDistanceOptions::default();
    for (key, v) in options(
        value,
        "point distance",
        &["normalize_dimensions", "distance"],
    )? {
        match key.as_str() {
            "normalize_dimensions" => o.normalize_dimensions = v.as_bool()?,
            // A host distance function replaces the metric record; `point_callback` returns it.
            "distance" if metric_callback(Some(v))?.is_some() => {}
            "distance" => o.distance = distance(Some(v))?,
            _ => unreachable!("checked keys"),
        }
    }
    Ok(o)
}

/// Replace one derived record field while preserving the remaining native evidence.
fn replace(value: &mut Value, name: &str, field: Value) -> BridgeResult<()> {
    let Value::Record(fields) = value else {
        return Err(BridgeError::type_error("expected native evidence record"));
    };
    if let Some((_, old)) = fields.iter_mut().find(|(key, _)| key == name) {
        *old = field;
    } else {
        fields.push((name.into(), field));
    }
    Ok(())
}

/// Copy all boundary counts and use canonical flat records for each effective metric.
fn boundary_result(result: &BoundarySelectionResult) -> BridgeResult<Value> {
    let mut output = evidence(result)?;
    replace(
        &mut output,
        "effective_metrics",
        Value::List(
            result
                .effective_metrics
                .iter()
                .map(super::distance::metric_value)
                .collect(),
        ),
    )?;
    Ok(output)
}

/// Replace serialized point geometry with canonical metrics and direct native DesignBox objects.
fn point_geometry(
    output: &mut Value,
    metric: Option<&designopt_core::DistanceMetric>,
    normalization: Option<&DesignBox>,
) -> BridgeResult<()> {
    replace(
        output,
        "effective_metric",
        maybe(metric, super::distance::metric_value),
    )?;
    replace(
        output,
        "normalization",
        maybe(normalization, |v| {
            Value::Object(ObjectCell::new("DesignBox", v.clone()))
        }),
    )
}

/// Register complete native region helpers. Work counters never depend on history length.
pub(super) fn register(registry: &mut Registry) {
    add_op(
        registry,
        "prepare_distance_metric",
        "Prepare fixed supplied or unbiased pooled geometry from finite population rows. Supplied statistics are never re-estimated.",
        const {
            &[
                req("population", ParamKind::RealArray),
                kw("options", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            Ok(Value::Object(ObjectCell::new(
                "PreparedDistanceMetric",
                designopt_core::prepare_distance_metric(
                    v2(a.required("population")?)?,
                    &distance(a.optional("options"))?,
                )?,
            )))
        },
    );
    add_op(
        registry,
        "closest_points_with_different_labels",
        "Select native nearest opposite-label rows. Validate schema before native preflight; single-class inputs skip statistical conversion and all distance work. distance.metric may be a host callback [first, second] -> finite nonnegative distance matrix instead of a metric record; effective_metrics is then empty.",
        const {
            &[
                req("samples", ParamKind::RealArray),
                req("labels", ParamKind::BoolArray),
                kw("distance", ParamKind::Any, "None"),
                kw("maximum_pairwise_distances", ParamKind::Any, "1000000"),
            ]
        },
        |a, c| {
            let cap = match a.get("maximum_pairwise_distances") {
                None => Some(1_000_000),
                Some(Value::None) => None,
                Some(v) => Some(v.as_usize()?),
            };
            if let Some(callback) = metric_callback(a.optional("distance"))? {
                let x = a2(a.required("samples")?)?;
                let labels = b1(a.required("labels")?)?;
                let mut host = HostDistance {
                    callback,
                    context: c,
                };
                return boundary_result(
                    &designopt_core::closest_points_with_different_labels_with(
                        x.view(),
                        labels.view(),
                        &mut host,
                        cap,
                    )?,
                );
            }
            boundary_distance_schema(a.optional("distance"))?;
            let x = a2(a.required("samples")?)?;
            let labels = b1(a.required("labels")?)?;
            let required = designopt_core::validate_boundary_inputs(x.view(), labels.view(), cap)?;
            let settings = if required {
                distance(a.optional("distance"))?
            } else {
                RegionDistanceOptions::default()
            };
            boundary_result(&designopt_core::closest_points_with_different_labels(
                x.view(),
                labels.view(),
                &settings,
                cap,
            )?)
        },
    );
    add_op(
        registry,
        "boundary_samples",
        "Combine native opposite-label masks using explicit metrics. Empty metric lists do no distance work; single-class inputs retain schema validation without statistical conversion. An entry of metrics may be a host callback [first, second] -> finite nonnegative distance matrix; its mask joins the union, and effective_metrics lists only the metric records.",
        const {
            &[
                req("samples", ParamKind::RealArray),
                req("labels", ParamKind::BoolArray),
                kw("options", ParamKind::Any, "None"),
            ]
        },
        |a, c| {
            let mut o = BoundarySelectionOptions::default();
            let mut metrics: Option<&[Value]> = None;
            for (key, v) in options(
                a.optional("options"),
                "boundary selection",
                &["metrics", "maximum_pairwise_distances"],
            )? {
                match key.as_str() {
                    "metrics" => metrics = Some(v.as_list()?),
                    "maximum_pairwise_distances" => {
                        o.maximum_pairwise_distances = if matches!(v, Value::None) {
                            None
                        } else {
                            Some(v.as_usize()?)
                        }
                    }
                    _ => unreachable!("checked keys"),
                }
            }
            // Host distance functions join the union after the metric records.
            let callbacks: Vec<&CallbackRef> = metrics
                .unwrap_or_default()
                .iter()
                .filter_map(|entry| match entry {
                    Value::Callback(callback) => Some(callback),
                    _ => None,
                })
                .collect();
            let sources: Option<Vec<&Value>> = metrics.map(|entries| {
                entries
                    .iter()
                    .filter(|entry| !matches!(entry, Value::Callback(_)))
                    .collect()
            });
            if let Some(sources) = &sources {
                for s in sources {
                    boundary_schema(s)?;
                }
            }
            let cap = if metrics.is_some_and(<[Value]>::is_empty) {
                None
            } else {
                o.maximum_pairwise_distances
            };
            let x = a2(a.required("samples")?)?;
            let labels = b1(a.required("labels")?)?;
            if designopt_core::validate_boundary_inputs(x.view(), labels.view(), cap)? {
                if let Some(sources) = &sources {
                    o.metrics = sources
                        .iter()
                        .map(|s| source(s))
                        .collect::<BridgeResult<_>>()?;
                }
            } else {
                o.metrics.clear();
            }
            if callbacks.is_empty() {
                return boundary_result(&designopt_core::boundary_samples(
                    x.view(),
                    labels.view(),
                    &o,
                )?);
            }
            let mut hosts: Vec<HostDistance<'_>> = callbacks
                .into_iter()
                .map(|callback| HostDistance {
                    callback,
                    context: c,
                })
                .collect();
            let mut distances: Vec<&mut dyn designopt_core::DistanceFunction> = hosts
                .iter_mut()
                .map(|host| host as &mut dyn designopt_core::DistanceFunction)
                .collect();
            boundary_result(&designopt_core::boundary_samples_with(
                x.view(),
                labels.view(),
                &o,
                &mut distances,
            )?)
        },
    );
    add_op(
        registry,
        "select_max_distance",
        "Select distinct farthest-first native query indices. Preserve normalization, chosen distances, effective geometry, and actual comparison counts. options.distance.metric may be a host callback [first, second] -> finite nonnegative distance matrix; effective_metric is then None.",
        const {
            &[
                req("reference", ParamKind::RealArray),
                req("query", ParamKind::RealArray),
                opt("count", ParamKind::Any, "None"),
                kw("options", ParamKind::Any, "None"),
            ]
        },
        |a, c| {
            let settings = point(a.optional("options"))?;
            let count = a.optional("count").map(Value::as_usize).transpose()?;
            let r = match point_callback(a.optional("options"))? {
                Some(callback) => designopt_core::select_max_distance_with(
                    v2(a.required("reference")?)?,
                    v2(a.required("query")?)?,
                    count,
                    settings.normalize_dimensions,
                    &mut HostDistance {
                        callback,
                        context: c,
                    },
                )?,
                None => designopt_core::select_max_distance(
                    v2(a.required("reference")?)?,
                    v2(a.required("query")?)?,
                    count,
                    &settings,
                )?,
            };
            let mut v = evidence(&r)?;
            point_geometry(
                &mut v,
                r.effective_metric.as_ref(),
                r.normalization.as_ref(),
            )?;
            Ok(v)
        },
    );
    add_op(
        registry,
        "sort_min_distance",
        "Test native nearest-neighbor paths. Signed initial_starts is clipped to at least one. Preserve route work and effective geometry. options.distance.metric may be a host callback [first, second] -> finite nonnegative distance matrix; effective_metric is then None.",
        const {
            &[
                req("query", ParamKind::RealArray),
                opt("initial_starts", ParamKind::Any, "None"),
                kw("options", ParamKind::Any, "None"),
            ]
        },
        |a, c| {
            let starts = a
                .optional("initial_starts")
                .map(Value::as_int)
                .transpose()?
                .map(|v| v.max(1) as usize);
            let settings = point(a.optional("options"))?;
            let r = match point_callback(a.optional("options"))? {
                Some(callback) => designopt_core::sort_min_distance_with(
                    v2(a.required("query")?)?,
                    starts,
                    settings.normalize_dimensions,
                    &mut HostDistance {
                        callback,
                        context: c,
                    },
                )?,
                None => {
                    designopt_core::sort_min_distance(v2(a.required("query")?)?, starts, &settings)?
                }
            };
            let mut v = evidence(&r)?;
            point_geometry(
                &mut v,
                r.effective_metric.as_ref(),
                r.normalization.as_ref(),
            )?;
            Ok(v)
        },
    );
    add_op(
        registry,
        "region_limit_line_search",
        "Probe bounded native rays with a Boolean callback, CandidateRegion, or None. Preserve observed endpoints, actual work, per-ray termination, and optional full trace. The option batched_first_search (default false) evaluates the initial probes of all rays in one criterion call: fewer calls, more evaluated rows.",
        const {
            &[
                req("initial", ParamKind::RealArray),
                req("directions", ParamKind::RealArray),
                req("bounds", ParamKind::Object),
                kw("criterion", ParamKind::Any, "None"),
                kw("options", ParamKind::Any, "None"),
            ]
        },
        |a, c| {
            let mut o = RegionLineSearchOptions::default();
            for (key, v) in options(
                a.optional("options"),
                "region line-search",
                &[
                    "max_iterations",
                    "tolerance",
                    "retain_history",
                    "first_search",
                    "batched_first_search",
                ],
            )? {
                match key.as_str() {
                    "max_iterations" => o.max_iterations = v.as_usize()?,
                    "tolerance" => {
                        o.tolerance = if matches!(v, Value::None) {
                            None
                        } else {
                            Some(v.as_real()?)
                        }
                    }
                    "retain_history" => o.retain_history = v.as_bool()?,
                    "batched_first_search" => o.batched_first_search = v.as_bool()?,
                    "first_search" => {
                        o.first_search = super::core_sampling::ray(v.as_text()?, "first_search")?
                    }
                    _ => unreachable!("checked keys"),
                }
            }
            let criterion = a.optional("criterion");
            if let Some(value) = criterion {
                match value {
                    Value::Callback(_) => {}
                    Value::Object(o) if o.class() == "CandidateRegion" => {}
                    _ => {
                        return Err(BridgeError::type_error(
                            "criterion must be a Boolean callback, CandidateRegion, or None",
                        ));
                    }
                }
            }
            let mut callback = |x: ndarray::ArrayView2<'_, f64>| {
                let host = criterion.expect("criterion supplied");
                match host {
                    Value::Callback(host) => invoke(host, vec![real(&x)], c, |v| b1(&v)),
                    Value::Object(object) => {
                        let output = Registry::shared().call_method(
                            object,
                            "classify",
                            &record([("positional", Value::List(vec![real(&x)]))]),
                        );
                        let result = output.and_then(|output| {
                            let labels = output.value.field("is_inside")?.ok_or_else(|| {
                                BridgeError::type_error("region classification requires is_inside")
                            })?;
                            b1(labels)
                        });
                        result.map_err(|e| {
                            c.failure_latch.capture(HostFailure::new(e.message.clone()));
                            DesignOptError::Evaluation(e.message)
                        })
                    }
                    _ => unreachable!("checked criterion"),
                }
            };
            let callback = if criterion.is_some() {
                Some(&mut callback as &mut designopt_core::BoxRegionCriterion<'_>)
            } else {
                None
            };
            evidence(&designopt_core::region_limit_line_search(
                callback,
                v2(a.required("initial")?)?,
                v2(a.required("directions")?)?,
                &native::<DesignBox>(a.required("bounds")?)?,
                &o,
            )?)
        },
    );
}
