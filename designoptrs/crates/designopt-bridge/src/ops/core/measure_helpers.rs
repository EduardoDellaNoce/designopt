//! Native box-measure policies and explicit finite solver residuals.

use super::*;

/// Register native measures. Minimum length intentionally ignores useful_fraction, including nonfinite values.
pub(super) fn register(registry: &mut Registry) {
    add_op(
        registry,
        "box_measure_volume",
        "Return weighted native box volume times useful_fraction in [0,1]. Positive scalar/vector weights are length exponents. Unrepresentable nonzero results fail.",
        const {
            &[
                req("bounds", ParamKind::Object),
                opt("useful_fraction", ParamKind::Real, "1.0"),
                kw("weights", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            let bounds = native::<DesignBox>(a.required("bounds")?)?;
            let w = scalar_vector(a.optional("weights"), "weights")?
                .unwrap_or_else(|| Array1::from_vec(vec![1.0]));
            Ok(Value::Real(designopt_sso::box_measure_volume_with_weights(
                &bounds,
                real_or(a, "useful_fraction", 1.0)?,
                w.view(),
            )?))
        },
    );
    add_op(
        registry,
        "box_measure_minimum_length",
        "Return the native minimum length divided by a positive weight. One weight broadcasts. useful_fraction is intentionally ignored.",
        const {
            &[
                req("bounds", ParamKind::Object),
                opt("useful_fraction", ParamKind::Real, "1.0"),
                kw("weights", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            let bounds = native::<DesignBox>(a.required("bounds")?)?;
            let w = scalar_vector(a.optional("weights"), "weights")?
                .unwrap_or_else(|| Array1::from_vec(vec![1.0]));
            Ok(Value::Real(
                designopt_sso::box_measure_minimum_length_with_weights(
                    &bounds,
                    real_or(a, "useful_fraction", 1.0)?,
                    w.view(),
                )?,
            ))
        },
    );
    add_op(
        registry,
        "finite_solver_residuals",
        "Return finite native residuals. Map signed infinities to signed one before positive column weights. Retain raw rejection evidence separately.",
        const {
            &[
                req("deficits", ParamKind::RealArray),
                opt("weights", ParamKind::Any, "None"),
            ]
        },
        |a, _| {
            let w = scalar_vector(a.optional("weights"), "weights")?;
            Ok(real(&designopt_core::finite_solver_residuals(
                a2(a.required("deficits")?)?.view(),
                w.as_ref().map(|v| v.view()),
            )?))
        },
    );
}
