//! Native ordinary differential equations with separate derivative and auxiliary-output work counts.

use super::*;
use designopt_core::{AuxiliaryOutputPolicy, OdeEvaluation};

/// Register checked model records and the complete native auxiliary-output integrator.
pub(super) fn register(registry: &mut Registry) {
    add_class(
        registry,
        "OdeEvaluation",
        "Finite derivative vector and optional finite output vector. The integrator checks derivative width and consistent output presence.",
        const {
            &[
                req("derivative", ParamKind::RealArray),
                opt("output", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            Ok(Value::Object(ObjectCell::new(
                "OdeEvaluation",
                OdeEvaluation::new(
                    a1(a.required("derivative")?)?,
                    a.optional("output").map(a1).transpose()?,
                )?,
            )))
        },
        &[],
        const {
            &[
                getter("derivative", "Copied finite derivative vector.", |o, _| {
                    o.with::<OdeEvaluation, _>(|s| Ok(real(s.derivative())))
                }),
                getter(
                    "output",
                    "Copied finite auxiliary outputs or None.",
                    |o, _| o.with::<OdeEvaluation, _>(|s| Ok(maybe(s.output(), real))),
                ),
            ]
        },
    );
    add_op(
        registry,
        "integrate_ode_runge_kutta_with_outputs",
        "Integrate increasing fixed times using callbacks that return an OdeEvaluation or a record {derivative, output}. auto, required, and disabled select native auxiliary sampling. Preserve derivative/output counts and only complete reached intervals.",
        const {
            &[
                req("ode", ParamKind::Callback),
                req("times", ParamKind::RealArray),
                req("initial_state", ParamKind::RealArray),
                kw("external_input", ParamKind::Any, "None"),
                kw("options", ParamKind::Any, "None"),
                kw("output_policy", ParamKind::Text, "auto"),
            ]
        },
        |a, c| {
            let policy = match designopt_core::choice!(
                text_or(a, "output_policy", "auto")?,
                ["auto", "required", "disabled"]
            ) {
                Some("auto") => AuxiliaryOutputPolicy::Auto,
                Some("required") => AuxiliaryOutputPolicy::Required,
                Some("disabled") => AuxiliaryOutputPolicy::Disabled,
                _ => {
                    return Err(BridgeError::invalid(
                        "output_policy must be auto, required, or disabled",
                    ));
                }
            };
            let o = super::numerics::integration_options(a.optional("options"))?;
            let input = a.optional("external_input").map(a2).transpose()?;
            let mut ode = |state: ndarray::ArrayView1<'_, f64>,
                           input: ndarray::ArrayView1<'_, f64>,
                           time: f64| {
                invoke(
                    a.callback("ode").expect("bound callback"),
                    vec![real(&state), real(&input), Value::Real(time)],
                    c,
                    ode_evaluation,
                )
            };
            evidence(&designopt_core::integrate_ode_runge_kutta_with_outputs(
                &mut ode,
                v1(a.required("times")?)?,
                v1(a.required("initial_state")?)?,
                input.as_ref().map(|v| v.view()),
                &o,
                policy,
            )?)
        },
    );
}

/// Read one ODE callback reply as an `OdeEvaluation` object or as an equivalent plain record.
///
/// Input: an `OdeEvaluation` object, or a record with a required rank-one real `derivative` and an
/// optional rank-one real `output` (None or an omitted key means no output).
/// Output: the native evaluation. Both forms pass through `OdeEvaluation::new`, and the integrator
/// checks derivative width and output presence for both in the same way.
/// The record form lets a host skip one nested constructor call per Runge-Kutta stage.
/// Its arrays move out of the owned reply without a copy. Every other value fails with the object error.
fn ode_evaluation(value: Value) -> BridgeResult<OdeEvaluation> {
    if !matches!(value, Value::Record(_)) {
        return native::<OdeEvaluation>(&value);
    }
    Args::options(&value, "ode evaluation", &["derivative", "output"])?;
    let Value::Record(entries) = value else {
        unreachable!("checked record")
    };
    let (mut derivative, mut output) = (None, None);
    for (key, item) in entries {
        if key == "derivative" {
            derivative = Some(item);
        } else {
            output = Some(item);
        }
    }
    let derivative =
        derivative.ok_or_else(|| BridgeError::invalid("missing required argument: derivative"))?;
    ParamKind::RealArray.check(&derivative)?;
    let output = output
        .filter(|item| !matches!(item, Value::None))
        .map(owned_vector)
        .transpose()?;
    Ok(OdeEvaluation::new(owned_vector(derivative)?, output)?)
}

/// Move a rank-one real array out of an owned value. Other values use the copying reader `a1`.
fn owned_vector(value: Value) -> BridgeResult<Array1<f64>> {
    match value {
        Value::RealArray { shape, data } if shape.len() == 1 && shape[0] == data.len() => {
            Ok(Array1::from_vec(data))
        }
        other => a1(&other),
    }
}
