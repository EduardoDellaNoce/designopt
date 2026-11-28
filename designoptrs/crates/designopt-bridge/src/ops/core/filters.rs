//! Native signal filtering with copied continuation evidence.

use super::*;
use designopt_core::{FilterKind, FilterOptions, FilterState, FilterTimeConstantPolicy};

/// Select a native filter recurrence without changing its defaults.
fn kind(name: &str) -> BridgeResult<FilterKind> {
    match designopt_core::choice!(name, ["low-pass", "derivative"]) {
        Some("low-pass") => Ok(FilterKind::LowPass),
        Some("derivative") => Ok(FilterKind::Derivative),
        _ => Err(BridgeError::invalid("kind must be low_pass or derivative")),
    }
}

/// Read every startup, time-constant, and saved-state control.
fn settings(value: Option<&Value>) -> BridgeResult<FilterOptions> {
    let mut o = FilterOptions::default();
    for (key, v) in options(
        value,
        "filter",
        &[
            "time_constant",
            "initial_value",
            "startup_polynomial_degree",
            "time_constant_policy",
            "continuation_state",
        ],
    )? {
        match key.as_str() {
            "time_constant" => o.time_constant = v.as_real()?,
            "initial_value" => {
                o.initial_value = if matches!(v, Value::None) {
                    None
                } else {
                    Some(v.as_real()?)
                }
            }
            "startup_polynomial_degree" => o.startup_polynomial_degree = v.as_usize()?,
            "time_constant_policy" => {
                o.time_constant_policy =
                    match designopt_core::choice!(v.as_text()?, ["clamp", "error"]) {
                        Some("clamp") => FilterTimeConstantPolicy::Clamp,
                        Some("error") => FilterTimeConstantPolicy::Error,
                        _ => {
                            return Err(BridgeError::invalid(
                                "time_constant_policy must be clamp or error",
                            ));
                        }
                    }
            }
            "continuation_state" => {
                o.continuation_state = if matches!(v, Value::None) {
                    None
                } else {
                    Some(native::<FilterState>(v)?)
                }
            }
            _ => unreachable!("checked keys"),
        }
    }
    Ok(o)
}

/// Register native filters. Fresh runs and continuation retain their distinct sample requirements.
pub(super) fn register(registry: &mut Registry) {
    add_class(
        registry,
        "FilterState",
        "Finite saved filter values and time with a positive finite effective time constant. Continuation separately checks advancing times.",
        const {
            &[
                req("value", ParamKind::Real),
                req("signal_value", ParamKind::Real),
                req("time", ParamKind::Real),
                req("time_constant", ParamKind::Real),
                kw("kind", ParamKind::Text, "low-pass"),
            ]
        },
        |a, _| {
            let values = [
                a.real("value")?,
                a.real("signal_value")?,
                a.real("time")?,
                a.real("time_constant")?,
            ];
            if values.iter().any(|v| !v.is_finite()) || values[3] <= 0.0 {
                return Err(BridgeError::invalid(
                    "filter state requires finite values and a positive finite time constant",
                ));
            }
            Ok(Value::Object(ObjectCell::new(
                "FilterState",
                FilterState {
                    value: values[0],
                    signal_value: values[1],
                    time: values[2],
                    time_constant: values[3],
                    kind: kind(text_or(a, "kind", "low-pass")?)?,
                },
            )))
        },
        &[],
        const {
            &[
                getter("value", "Last native output or derivative.", |o, _| {
                    o.with::<FilterState, _>(|s| Ok(Value::Real(s.value)))
                }),
                getter(
                    "signal_value",
                    "Last unfiltered signal observation.",
                    |o, _| o.with::<FilterState, _>(|s| Ok(Value::Real(s.signal_value))),
                ),
                getter("time", "Last processed time.", |o, _| {
                    o.with::<FilterState, _>(|s| Ok(Value::Real(s.time)))
                }),
                getter(
                    "time_constant",
                    "Effective native time constant.",
                    |o, _| o.with::<FilterState, _>(|s| Ok(Value::Real(s.time_constant))),
                ),
                getter("kind", "low_pass or derivative.", |o, _| {
                    o.with::<FilterState, _>(|s| {
                        Ok(Value::Text(
                            match s.kind {
                                FilterKind::LowPass => "low-pass",
                                FilterKind::Derivative => "derivative",
                            }
                            .into(),
                        ))
                    })
                }),
            ]
        },
    );
    add_op(
        registry,
        "filter_first_order",
        "Filter finite samples at increasing times. Fresh runs require two samples; continuation permits one later sample. Return values and native FilterState.",
        const {
            &[
                req("signal", ParamKind::RealArray),
                req("times", ParamKind::RealArray),
                kw("kind", ParamKind::Text, "low-pass"),
                kw("options", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            let r = designopt_core::filter_first_order(
                v1(a.required("signal")?)?,
                v1(a.required("times")?)?,
                kind(text_or(a, "kind", "low-pass")?)?,
                &settings(a.optional("options"))?,
            )?;
            Ok(record([
                ("values", real(&r.values)),
                (
                    "state",
                    Value::Object(ObjectCell::new("FilterState", r.state)),
                ),
            ]))
        },
    );
    add_op(
        registry,
        "low_pass_filter_first_order",
        "Smooth finite samples at increasing times. Native filtering clamps the positive time constant to the largest interval and preserves the initial observation.",
        const {
            &[
                req("signal", ParamKind::RealArray),
                req("times", ParamKind::RealArray),
                opt("time_constant", ParamKind::Real, "0.01"),
            ]
        },
        |a, _| {
            Ok(real(&designopt_core::low_pass_filter_first_order(
                v1(a.required("signal")?)?,
                v1(a.required("times")?)?,
                real_or(a, "time_constant", 0.01)?,
            )?))
        },
    );
    add_op(
        registry,
        "derivative_with_low_pass_filter",
        "Return one filtered derivative per finite signal sample. Native polynomial startup preserves affine slopes.",
        const {
            &[
                req("signal", ParamKind::RealArray),
                req("times", ParamKind::RealArray),
                opt("time_constant", ParamKind::Real, "0.01"),
                kw("startup_polynomial_degree", ParamKind::UInt, "3"),
            ]
        },
        |a, _| {
            Ok(real(&designopt_core::derivative_with_low_pass_filter(
                v1(a.required("signal")?)?,
                v1(a.required("times")?)?,
                real_or(a, "time_constant", 0.01)?,
                size_or(a, "startup_polynomial_degree", 3)?,
            )?))
        },
    );
    add_op(
        registry,
        "spencer_smoothing",
        "Smooth at least nine finite samples with native Spencer interior and polynomial edges. Preserve the first and last three observations.",
        const { &[req("signal", ParamKind::RealArray)] },
        |a, _| {
            Ok(real(&designopt_core::spencer_smoothing(v1(
                a.required("signal")?
            )?)?))
        },
    );
}
