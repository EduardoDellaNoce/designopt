//! Supplied and population-estimated native statistical distances.

use super::*;
use designopt_core::parallel::WorkerCount;
use designopt_core::{DistanceMetric, PreparedDistanceMetric, StatisticalDistance};

/// Read the optional positive thread count `workers` of a pairwise distance operation.
/// Default: one, the serial fill. Zero is an input error. The distances do not depend on it.
pub(super) fn workers(a: &Args) -> BridgeResult<WorkerCount> {
    match a.optional("workers") {
        None => Ok(WorkerCount::ONE),
        Some(value) => WorkerCount::new(value.as_usize()?)
            .ok_or_else(|| BridgeError::invalid("workers must be at least one")),
    }
}

/// Parse the canonical metric record. Unused statistical arrays remain uninterpreted, matching Python.
pub(super) fn metric(value: Option<&Value>) -> BridgeResult<DistanceMetric> {
    let fields = options(
        value,
        "distance",
        &["metric", "power", "variance", "inverse_covariance"],
    )?;
    let get = |key: &str| {
        fields
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    };
    let name = get("metric").map_or(Ok("euclidean"), Value::as_text)?;
    let name = designopt_core::choice!(
        name,
        [
            "minkowski",
            "euclidean",
            "sqeuclidean",
            "cityblock",
            "chebyshev",
            "cosine",
            "correlation",
            "seuclidean",
            "mahalanobis"
        ]
    )
    .unwrap_or(name);
    let power = get("power")
        .filter(|v| !matches!(v, Value::None))
        .map(Value::as_real)
        .transpose()?;
    if power.is_some() && name != "minkowski" {
        return Err(BridgeError::invalid(
            "metric parameters must belong to the selected metric",
        ));
    }
    Ok(
        match designopt_core::choice!(
            name,
            [
                "euclidean",
                "sqeuclidean",
                "cityblock",
                "chebyshev",
                "cosine",
                "correlation",
                "minkowski",
                "seuclidean",
                "mahalanobis"
            ]
        ) {
            Some("euclidean") => DistanceMetric::Euclidean,
            Some("sqeuclidean") => DistanceMetric::SquaredEuclidean,
            Some("cityblock") => DistanceMetric::Manhattan,
            Some("chebyshev") => DistanceMetric::Chebyshev,
            Some("cosine") => DistanceMetric::Cosine,
            Some("correlation") => DistanceMetric::Correlation,
            Some("minkowski") => DistanceMetric::Minkowski {
                power: power.ok_or_else(|| BridgeError::invalid("minkowski requires power"))?,
            },
            Some("seuclidean") => DistanceMetric::StandardizedEuclidean {
                variance: a1(get("variance")
                    .filter(|v| !matches!(v, Value::None))
                    .ok_or_else(|| BridgeError::invalid("seuclidean requires variance"))?)?,
            },
            Some("mahalanobis") => DistanceMetric::Mahalanobis {
                inverse_covariance: a2(get("inverse_covariance")
                    .filter(|v| !matches!(v, Value::None))
                    .ok_or_else(|| {
                        BridgeError::invalid("mahalanobis requires inverse_covariance")
                    })?)?,
            },
            _ => return Err(BridgeError::invalid("unsupported native distance metric")),
        },
    )
}

/// Copy effective supplied or pooled parameters into the canonical flat metric record.
pub(super) fn metric_value(metric: &DistanceMetric) -> Value {
    let (name, mut fields) = match metric {
        DistanceMetric::Euclidean => ("euclidean", vec![]),
        DistanceMetric::SquaredEuclidean => ("sqeuclidean", vec![]),
        DistanceMetric::Manhattan => ("cityblock", vec![]),
        DistanceMetric::Chebyshev => ("chebyshev", vec![]),
        DistanceMetric::Cosine => ("cosine", vec![]),
        DistanceMetric::Correlation => ("correlation", vec![]),
        DistanceMetric::Minkowski { power } => {
            ("minkowski", vec![("power".into(), Value::Real(*power))])
        }
        DistanceMetric::StandardizedEuclidean { variance } => {
            ("seuclidean", vec![("variance".into(), real(variance))])
        }
        DistanceMetric::Mahalanobis { inverse_covariance } => (
            "mahalanobis",
            vec![("inverse_covariance".into(), real(inverse_covariance))],
        ),
    };
    fields.push(("metric".into(), Value::Text(name.into())));
    Value::Record(fields)
}

/// Resolve pooled statistical geometry names without silently estimating another metric.
pub(super) fn statistical(name: &str) -> BridgeResult<StatisticalDistance> {
    match designopt_core::choice!(name, ["mahalanobis", "seuclidean"]) {
        Some("mahalanobis") => Ok(StatisticalDistance::Mahalanobis),
        Some("seuclidean") => Ok(StatisticalDistance::StandardizedEuclidean),
        _ => Err(BridgeError::invalid(
            "pooled metric must be mahalanobis or seuclidean",
        )),
    }
}

/// Register direct native prepared geometry and its copied metadata.
pub(super) fn register(registry: &mut Registry) {
    add_class(
        registry,
        "PreparedDistanceMetric",
        "Immutable supplied or pooled distance geometry. Population statistics stay fixed across comparisons.",
        const {
            &[
                req("dimension", ParamKind::UInt),
                kw("options", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            Ok(Value::Object(ObjectCell::new(
                "PreparedDistanceMetric",
                PreparedDistanceMetric::new(metric(a.optional("options"))?, a.usize("dimension")?)?,
            )))
        },
        const {
            &[
                method(
                    "pairwise",
                    "Return finite nonnegative pairwise distances between equal-width finite sample matrices. workers fills blocks of output rows on several threads; the distances do not depend on it.",
                    const {
                        &[
                            req("first", ParamKind::RealArray),
                            req("second", ParamKind::RealArray),
                            kw("workers", ParamKind::UInt, "1"),
                        ]
                    },
                    |o, a, _| {
                        let workers = workers(a)?;
                        o.with::<PreparedDistanceMetric, _>(|s| {
                            Ok(real(&designopt_core::pairwise_distances_with_workers(
                                v2(a.required("first")?)?,
                                v2(a.required("second")?)?,
                                s,
                                workers,
                            )?))
                        })
                    },
                ),
                method(
                    "distance",
                    "Compare two finite coordinate vectors with stored geometry.",
                    const {
                        &[
                            req("first", ParamKind::RealArray),
                            req("second", ParamKind::RealArray),
                        ]
                    },
                    |o, a, _| {
                        o.with::<PreparedDistanceMetric, _>(|s| {
                            Ok(Value::Real(s.distance(
                                v1(a.required("first")?)?,
                                v1(a.required("second")?)?,
                            )?))
                        })
                    },
                ),
            ]
        },
        const {
            &[
                getter(
                    "dimension",
                    "Checked coordinate width, including permitted zero-width geometry.",
                    |o, _| {
                        o.with::<PreparedDistanceMetric, _>(|s| {
                            Ok(Value::UInt(s.dimension() as u64))
                        })
                    },
                ),
                getter(
                    "metric",
                    "Copied effective supplied or pooled parameters.",
                    |o, _| o.with::<PreparedDistanceMetric, _>(|s| Ok(metric_value(s.metric()))),
                ),
            ]
        },
    );
    add_op(
        registry,
        "PreparedDistanceMetric.from_population",
        "Return new unbiased pooled geometry from finite population rows. Singular or ill-conditioned statistics fail.",
        const {
            &[
                req("samples", ParamKind::RealArray),
                kw("metric", ParamKind::Text, "mahalanobis"),
            ]
        },
        |a, _| {
            Ok(Value::Object(ObjectCell::new(
                "PreparedDistanceMetric",
                PreparedDistanceMetric::from_population(
                    v2(a.required("samples")?)?,
                    statistical(text_or(a, "metric", "mahalanobis")?)?,
                )?,
            )))
        },
    );
}
