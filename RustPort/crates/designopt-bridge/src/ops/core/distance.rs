//! Supplied and population-estimated native statistical distances.

use super::*;
use designopt_core::{DistanceMetric, PreparedDistanceMetric, StatisticalDistance};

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
    let power = get("power")
        .filter(|v| !matches!(v, Value::None))
        .map(Value::as_real)
        .transpose()?;
    if power.is_some() && name != "minkowski" {
        return Err(BridgeError::invalid(
            "metric parameters must belong to the selected metric",
        ));
    }
    Ok(match name {
        "euclidean" => DistanceMetric::Euclidean,
        "squared-euclidean" => DistanceMetric::SquaredEuclidean,
        "manhattan" => DistanceMetric::Manhattan,
        "chebyshev" => DistanceMetric::Chebyshev,
        "cosine" => DistanceMetric::Cosine,
        "correlation" => DistanceMetric::Correlation,
        "minkowski" => DistanceMetric::Minkowski {
            power: power.ok_or_else(|| BridgeError::invalid("minkowski requires power"))?,
        },
        "standardized-euclidean" => DistanceMetric::StandardizedEuclidean {
            variance: a1(get("variance")
                .filter(|v| !matches!(v, Value::None))
                .ok_or_else(|| {
                    BridgeError::invalid("standardized_euclidean requires variance")
                })?)?,
        },
        "mahalanobis" => DistanceMetric::Mahalanobis {
            inverse_covariance: a2(get("inverse_covariance")
                .filter(|v| !matches!(v, Value::None))
                .ok_or_else(|| BridgeError::invalid("mahalanobis requires inverse_covariance"))?)?,
        },
        _ => return Err(BridgeError::invalid("unsupported native distance metric")),
    })
}

/// Copy effective supplied or pooled parameters into the canonical flat metric record.
pub(super) fn metric_value(metric: &DistanceMetric) -> Value {
    let (name, mut fields) = match metric {
        DistanceMetric::Euclidean => ("euclidean", vec![]),
        DistanceMetric::SquaredEuclidean => ("squared-euclidean", vec![]),
        DistanceMetric::Manhattan => ("manhattan", vec![]),
        DistanceMetric::Chebyshev => ("chebyshev", vec![]),
        DistanceMetric::Cosine => ("cosine", vec![]),
        DistanceMetric::Correlation => ("correlation", vec![]),
        DistanceMetric::Minkowski { power } => {
            ("minkowski", vec![("power".into(), Value::Real(*power))])
        }
        DistanceMetric::StandardizedEuclidean { variance } => (
            "standardized-euclidean",
            vec![("variance".into(), real(variance))],
        ),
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
    match name {
        "mahalanobis" => Ok(StatisticalDistance::Mahalanobis),
        "standardized-euclidean" => Ok(StatisticalDistance::StandardizedEuclidean),
        _ => Err(BridgeError::invalid(
            "pooled metric must be mahalanobis or standardized_euclidean",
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
                    "Return finite nonnegative pairwise distances between equal-width finite sample matrices.",
                    const {
                        &[
                            req("first", ParamKind::RealArray),
                            req("second", ParamKind::RealArray),
                        ]
                    },
                    |o, a, _| {
                        o.with::<PreparedDistanceMetric, _>(|s| {
                            Ok(real(&designopt_core::pairwise_distances(
                                a2(a.required("first")?)?.view(),
                                a2(a.required("second")?)?.view(),
                                s,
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
                                a1(a.required("first")?)?.view(),
                                a1(a.required("second")?)?.view(),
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
                    a2(a.required("samples")?)?.view(),
                    statistical(text_or(a, "metric", "mahalanobis")?)?,
                )?,
            )))
        },
    );
}
