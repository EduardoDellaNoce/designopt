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
        "Integrate increasing fixed times using OdeEvaluation callbacks. auto, required, and disabled select native auxiliary sampling. Preserve derivative/output counts and only complete reached intervals.",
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
            let policy = match text_or(a, "output_policy", "auto")? {
                "auto" => AuxiliaryOutputPolicy::Auto,
                "required" => AuxiliaryOutputPolicy::Required,
                "disabled" => AuxiliaryOutputPolicy::Disabled,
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
                    |v| native::<OdeEvaluation>(&v),
                )
            };
            evidence(&designopt_core::integrate_ode_runge_kutta_with_outputs(
                &mut ode,
                a1(a.required("times")?)?.view(),
                a1(a.required("initial_state")?)?.view(),
                input.as_ref().map(|v| v.view()),
                &o,
                policy,
            )?)
        },
    );
}
