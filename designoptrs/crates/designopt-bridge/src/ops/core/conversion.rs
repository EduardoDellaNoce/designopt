//! Native checked measure conversion. No scalar arithmetic or scale selection is changed.

use super::*;
use designopt_core::{DeficitConversionPolicy, PreparedDeficitConversion};

/// Copy scalar/vector policy overrides. Unknown keys and invalid Boolean controls fail before numerical work.
pub(crate) fn policy(value: Option<&Value>) -> BridgeResult<DeficitConversionPolicy> {
    let mut p = DeficitConversionPolicy::default();
    for (name, v) in options(
        value,
        "deficit conversion",
        &[
            "lower_limit",
            "upper_limit",
            "normalization_factor",
            "weight",
            "weight_lower_limit",
            "weight_upper_limit",
            "normalize_with_measure",
        ],
    )? {
        match name.as_str() {
            "lower_limit" => p.lower_limit = scalar_vector(Some(v), name)?,
            "upper_limit" => p.upper_limit = scalar_vector(Some(v), name)?,
            "normalization_factor" => p.normalization_factor = scalar_vector(Some(v), name)?,
            "weight" => p.weight = scalar_vector(Some(v), name)?,
            "weight_lower_limit" => p.weight_lower_limit = scalar_vector(Some(v), name)?,
            "weight_upper_limit" => p.weight_upper_limit = scalar_vector(Some(v), name)?,
            "normalize_with_measure" => p.normalize_with_measure = v.as_bool()?,
            _ => unreachable!("checked keys"),
        }
    }
    Ok(p)
}

/// Register batch and reusable conversions. Outputs retain deficits and the actual normalization factors.
pub(super) fn register(registry: &mut Registry) {
    add_op(
        registry,
        "measure_to_deficit",
        "Return [deficits, normalization_factors] for sample-major measures. Scalars broadcast; NaN limits disable sides. Native signed-infinity signals remain intact.",
        const {
            &[
                req("measure", ParamKind::RealArray),
                kw("lower_limit", ParamKind::Any, "None"),
                kw("upper_limit", ParamKind::Any, "None"),
                kw("normalization_factor", ParamKind::Any, "None"),
                kw("weight", ParamKind::Any, "None"),
                kw("weight_lower_limit", ParamKind::Any, "None"),
                kw("weight_upper_limit", ParamKind::Any, "None"),
                kw("normalize_with_measure", ParamKind::Bool, "false"),
            ]
        },
        |a, _| {
            let mut fields = vec![];
            for key in [
                "lower_limit",
                "upper_limit",
                "normalization_factor",
                "weight",
                "weight_lower_limit",
                "weight_upper_limit",
                "normalize_with_measure",
            ] {
                if let Some(v) = a.get(key) {
                    fields.push((key.into(), v.clone()));
                }
            }
            let (deficits, factors) = designopt_core::measure_to_deficit(
                a2(a.required("measure")?)?.view(),
                &policy(Some(&Value::Record(fields)))?,
            )?;
            Ok(Value::List(vec![real(&deficits), real(&factors)]))
        },
    );
    add_class(
        registry,
        "PreparedDeficitConversion",
        "Owned checked conversion policy for repeated batches. Used vectors fix response width; observed scaling stays batch-dependent.",
        const { &[opt("options", ParamKind::Any, "None")] },
        |a, _| {
            Ok(Value::Object(ObjectCell::new(
                "PreparedDeficitConversion",
                PreparedDeficitConversion::new(&policy(a.optional("options"))?)?,
            )))
        },
        const {
            &[method(
                "convert",
                "Return [deficits, actual_factors] for signed-infinite or finite measure rows without NaN. Preserve zero-column and empty-row shapes.",
                const { &[req("measure", ParamKind::RealArray)] },
                |o, a, _| {
                    o.with::<PreparedDeficitConversion, _>(|s| {
                        let (d, f) = s.convert(a2(a.required("measure")?)?.view())?;
                        Ok(Value::List(vec![real(&d), real(&f)]))
                    })
                },
            )]
        },
        &[],
    );
}
