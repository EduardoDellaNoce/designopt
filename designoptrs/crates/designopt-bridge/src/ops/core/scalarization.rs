//! Native response aggregation with copied term evidence and unchanged target markers.

use super::*;
use designopt_point::scalarization::{self, Aggregation, ScalarizationOptions};

/// Copy a sample-major matrix. A vector means sample rows of one response column.
fn responses(value: &Value) -> BridgeResult<Array2<f64>> {
    let values = arr(value)?;
    match values.ndim() {
        1 => Ok(values
            .into_dimensionality::<ndarray::Ix1>()
            .expect("checked rank")
            .insert_axis(ndarray::Axis(1))),
        2 => Ok(values.into_dimensionality().expect("checked rank")),
        _ => Err(BridgeError::invalid(
            "values must be a sample-major matrix or a one-response vector",
        )),
    }
}

/// Parse every scalarization vector. None keeps native defaults; scalar values do not replace required vectors.
fn settings(value: Option<&Value>) -> BridgeResult<ScalarizationOptions> {
    let mut o = ScalarizationOptions::default();
    for (name, v) in options(
        value,
        "scalarization",
        &["weights", "normalization", "nominal", "lower", "upper"],
    )? {
        let target = match name.as_str() {
            "weights" => &mut o.weights,
            "normalization" => &mut o.normalization,
            "nominal" => &mut o.nominal,
            "lower" => &mut o.lower,
            "upper" => &mut o.upper,
            _ => unreachable!("checked keys"),
        };
        *target = if matches!(v, Value::None) {
            None
        } else {
            Some(a1(v)?)
        };
    }
    o.validate()?;
    Ok(o)
}

/// Register unchanged native scalarization algorithms and their diagnostic outputs.
pub(super) fn register(registry: &mut Registry) {
    add_op(
        registry,
        "objective_base_terms",
        "Return the record {raw, nominal, lower, upper, has_nominal, has_lower, has_upper}: four weighted term matrices and three Boolean masks with one entry per response column. A mask is true where its target is defined (not NaN); a term of an undefined target is NaN, and outward limits retain zero violations. The masks exist also for a zero-row batch.",
        const {
            &[
                req("values", ParamKind::RealArray),
                opt("options", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            let t = scalarization::objective_base_terms(
                responses(a.required("values")?)?.view(),
                Some(&settings(a.optional("options"))?),
            )?;
            Ok(record([
                ("raw", real(&t.raw)),
                ("nominal", real(&t.nominal)),
                ("lower", real(&t.lower)),
                ("upper", real(&t.upper)),
                ("has_nominal", boolean(&t.has_nominal)),
                ("has_lower", boolean(&t.has_lower)),
                ("has_upper", boolean(&t.has_upper)),
            ]))
        },
    );
    add_op(
        registry,
        "select_objective_terms",
        "Select native weighted terms. Limits replace nominal and raw terms. Paired violations add before aggregation.",
        const {
            &[
                req("values", ParamKind::RealArray),
                opt("options", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            Ok(real(&scalarization::select_objective_terms(
                responses(a.required("values")?)?.view(),
                Some(&settings(a.optional("options"))?),
            )?))
        },
    );
    add_op(
        registry,
        "scalarize",
        "Aggregate finite sample rows using linear, quadratic, or worst_case. Return values and optional selected_terms. Signed weights and target markers retain native meaning.",
        const {
            &[
                req("values", ParamKind::RealArray),
                kw("options", ParamKind::Any, "None"),
                kw("aggregation", ParamKind::Text, "linear"),
                kw("retain_terms", ParamKind::Bool, "false"),
            ]
        },
        |a, _| {
            let aggregation = match designopt_core::choice!(
                text_or(a, "aggregation", "linear")?,
                ["linear", "quadratic", "worst-case"]
            ) {
                Some("linear") => Aggregation::Linear,
                Some("quadratic") => Aggregation::Quadratic,
                Some("worst-case") => Aggregation::WorstCase,
                _ => {
                    return Err(BridgeError::invalid(
                        "aggregation must be linear, quadratic, or worst_case",
                    ));
                }
            };
            let r = scalarization::scalarize(
                responses(a.required("values")?)?.view(),
                Some(&settings(a.optional("options"))?),
                aggregation,
                bool_or(a, "retain_terms", false)?,
            )?;
            Ok(record([
                ("values", real(&r.values)),
                ("selected_terms", maybe(r.selected_terms.as_ref(), real)),
            ]))
        },
    );
    add_op(
        registry,
        "scalarize_linear",
        "Sum selected signed terms per row using native arithmetic.",
        const {
            &[
                req("values", ParamKind::RealArray),
                opt("options", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            Ok(real(&scalarization::scalarize_linear(
                responses(a.required("values")?)?.view(),
                Some(&settings(a.optional("options"))?),
            )?))
        },
    );
    add_op(
        registry,
        "scalarize_quadratic",
        "Sum squared weighted selected terms per row using native arithmetic.",
        const {
            &[
                req("values", ParamKind::RealArray),
                opt("options", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            Ok(real(&scalarization::scalarize_quadratic(
                responses(a.required("values")?)?.view(),
                Some(&settings(a.optional("options"))?),
            )?))
        },
    );
    add_op(
        registry,
        "scalarize_worst_case",
        "Take the signed maximum selected term per row using native arithmetic.",
        const {
            &[
                req("values", ParamKind::RealArray),
                opt("options", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            Ok(real(&scalarization::scalarize_worst_case(
                responses(a.required("values")?)?.view(),
                Some(&settings(a.optional("options"))?),
            )?))
        },
    );
}
