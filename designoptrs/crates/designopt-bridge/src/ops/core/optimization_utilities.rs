//! Native bounded derivatives, projected stationarity, and guarded curvature updates.

use super::*;
use d::{CoordinateControl, DEFAULT_GRADIENT_STEP, DEFAULT_HESSIAN_STEP};
use designopt_point::{PointBounds, differentiation as d, gradient_methods};

/// Copy point bounds or convert finite DesignBox bounds. Both exact native object states remain usable.
fn bounds(value: &Value) -> BridgeResult<PointBounds> {
    let o = value.as_object()?;
    match o.class() {
        "DesignBox" => o.with::<DesignBox, _>(|s| Ok(PointBounds::from(s))),
        "PointBounds" => o.with::<PointBounds, _>(|s| Ok(s.clone())),
        _ => Err(BridgeError::type_error(
            "bounds must be PointBounds or DesignBox",
        )),
    }
}

/// Copy and validate a positive finite scalar/vector coordinate control. None selects the documented default.
fn control(value: Option<&Value>, default: f64, name: &str) -> BridgeResult<CoordinateControl> {
    let Some(value) = value else {
        return Ok(CoordinateControl::Scalar(default));
    };
    let values = arr(value)?;
    let result = match values.ndim() {
        0 => CoordinateControl::Scalar(*values.iter().next().expect("rank zero")),
        1 => CoordinateControl::PerCoordinate(Array1::from_iter(values.iter().copied())),
        _ => {
            return Err(BridgeError::invalid(format!(
                "{name} must be a real scalar or vector"
            )));
        }
    };
    result.validate(name)?;
    Ok(result)
}

/// Run the selected native scalar derivative routine. The selector changes no stencil or evaluation policy.
fn scalar_derivative(a: &Args, c: &CallContext, kind: u8) -> BridgeResult<Value> {
    let domain = a.optional("bounds").map(bounds).transpose()?;
    let step = control(
        a.optional("relative_step"),
        if kind == 0 {
            DEFAULT_GRADIENT_STEP
        } else {
            DEFAULT_HESSIAN_STEP
        },
        "relative_step",
    )?;
    let typical = control(a.optional("typical_x"), 1.0, "typical_x")?;
    let center = a
        .optional("value_at_point")
        .map(Value::as_real)
        .transpose()?;
    let point = a1(a.required("point")?)?;
    let callback = a.callback("objective")?;
    let mut function =
        |x: ndarray::ArrayView1<'_, f64>| invoke(callback, vec![real(&x)], c, |v| v.as_real());
    match kind {
        0 => Ok(real(&d::finite_difference_gradient(
            &mut function,
            point.view(),
            domain.as_ref(),
            &step,
            &typical,
            center,
        )?)),
        1 => Ok(real(&d::finite_difference_hessian(
            &mut function,
            point.view(),
            domain.as_ref(),
            &step,
            &typical,
            center,
        )?)),
        _ => {
            let (g, h) = d::finite_difference_gradient_and_hessian(
                &mut function,
                point.view(),
                domain.as_ref(),
                &step,
                &typical,
                center,
            )?;
            Ok(Value::List(vec![real(&g), real(&h)]))
        }
    }
}

/// Register scalar/vector derivative callbacks and unchanged native curvature utilities.
pub(super) fn register(registry: &mut Registry) {
    add_op(
        registry,
        "finite_difference_gradient",
        "Return native bounded three-point scalar derivatives. Defaults use cbrt(epsilon) and unit typical_x. Reuse optional finite center value; fixed coordinates give zero.",
        const {
            &[
                req("objective", ParamKind::Callback),
                req("point", ParamKind::RealArray),
                opt("bounds", ParamKind::Any, "None"),
                kw("relative_step", ParamKind::Any, "None"),
                kw("typical_x", ParamKind::Any, "None"),
                kw("value_at_point", ParamKind::Any, "None"),
            ]
        },
        |a, c| scalar_derivative(a, c, 0),
    );
    add_op(
        registry,
        "finite_difference_hessian",
        "Return native bounded tensor-product scalar Hessian. Native defaults and reused probes preserve fixed zero rows and columns.",
        const {
            &[
                req("objective", ParamKind::Callback),
                req("point", ParamKind::RealArray),
                opt("bounds", ParamKind::Any, "None"),
                kw("relative_step", ParamKind::Any, "None"),
                kw("typical_x", ParamKind::Any, "None"),
                kw("value_at_point", ParamKind::Any, "None"),
            ]
        },
        |a, c| scalar_derivative(a, c, 1),
    );
    add_op(
        registry,
        "finite_difference_gradient_and_hessian",
        "Return [gradient, Hessian] from the same native second-order probes. Bounds and positive controls follow finite_difference_gradient.",
        const {
            &[
                req("objective", ParamKind::Callback),
                req("point", ParamKind::RealArray),
                opt("bounds", ParamKind::Any, "None"),
                kw("relative_step", ParamKind::Any, "None"),
                kw("typical_x", ParamKind::Any, "None"),
                kw("value_at_point", ParamKind::Any, "None"),
            ]
        },
        |a, c| scalar_derivative(a, c, 2),
    );
    add_op(
        registry,
        "finite_difference_jacobian",
        "Return native bounded response-by-variable Jacobian. Callback returns a fixed finite vector, including zero responses. Fixed variables give zero columns.",
        const {
            &[
                req("function", ParamKind::Callback),
                req("point", ParamKind::RealArray),
                opt("bounds", ParamKind::Any, "None"),
                kw("relative_step", ParamKind::Any, "None"),
                kw("typical_x", ParamKind::Any, "None"),
                kw("value_at_point", ParamKind::Any, "None"),
            ]
        },
        |a, c| {
            let domain = a.optional("bounds").map(bounds).transpose()?;
            let step = control(
                a.optional("relative_step"),
                DEFAULT_GRADIENT_STEP,
                "relative_step",
            )?;
            let typical = control(a.optional("typical_x"), 1.0, "typical_x")?;
            let center = a.optional("value_at_point").map(a1).transpose()?;
            let mut function = |x: ndarray::ArrayView1<'_, f64>| {
                invoke(
                    a.callback("function").expect("bound callback"),
                    vec![real(&x)],
                    c,
                    |v| a1(&v),
                )
            };
            Ok(real(&d::finite_difference_jacobian(
                &mut function,
                v1(a.required("point")?)?,
                domain.as_ref(),
                &step,
                &typical,
                center.as_ref().map(|v| v.view()),
            )?))
        },
    );
    add_op(
        registry,
        "projected_gradient_norm",
        "Return native infinity norm after zeroing only outward components at exact active faces. Preserve interior gradient units.",
        const {
            &[
                req("point", ParamKind::RealArray),
                req("gradient", ParamKind::RealArray),
                req("bounds", ParamKind::Object),
            ]
        },
        |a, _| {
            Ok(Value::Real(d::projected_gradient_norm(
                v1(a.required("point")?)?,
                v1(a.required("gradient")?)?,
                &bounds(a.required("bounds")?)?,
            )?))
        },
    );
    add_op(
        registry,
        "bfgs_inverse_update",
        "Return [matrix, applied] for the native Broyden-Fletcher-Goldfarb-Shanno inverse update. Rejected curvature returns an unchanged copy and false.",
        const {
            &[
                req("inverse_hessian", ParamKind::RealArray),
                req("step", ParamKind::RealArray),
                req("gradient_change", ParamKind::RealArray),
                kw("curvature_tolerance", ParamKind::Real, "1e-12"),
            ]
        },
        |a, _| {
            let (m, applied) = d::bfgs_inverse_update(
                &a2(a.required("inverse_hessian")?)?,
                v1(a.required("step")?)?,
                v1(a.required("gradient_change")?)?,
                real_or(a, "curvature_tolerance", 1e-12)?,
            )?;
            Ok(Value::List(vec![real(&m), Value::Bool(applied)]))
        },
    );
    add_op(
        registry,
        "dfp_inverse_update",
        "Return [matrix, applied] for a Davidon-Fletcher-Powell inverse Hessian update. A failed curvature or finiteness guard returns a copy and false. The product form uses dense matrix products. The rank-two form reduces cubic work to quadratic work but is more sensitive to rounding.",
        const {
            &[
                req("inverse_hessian", ParamKind::RealArray),
                req("step", ParamKind::RealArray),
                req("gradient_change", ParamKind::RealArray),
                kw("curvature_tolerance", ParamKind::Real, "1e-12"),
                kw("form", ParamKind::Text, "product"),
            ]
        },
        |a, _| {
            let name = text_or(a, "form", "product")?;
            let form = d::InverseUpdateForm::from_name(name).ok_or_else(|| {
                BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                    "form",
                    name,
                    &d::InverseUpdateForm::ALL.map(d::InverseUpdateForm::as_str),
                ))
            })?;
            let (matrix, applied) = d::dfp_inverse_update(
                &a2(a.required("inverse_hessian")?)?,
                v1(a.required("step")?)?,
                v1(a.required("gradient_change")?)?,
                real_or(a, "curvature_tolerance", 1e-12)?,
                form,
            )?;
            Ok(Value::List(vec![real(&matrix), Value::Bool(applied)]))
        },
    );
    add_op(
        registry,
        "bfgs_inverse_update_with_record",
        "Return [matrix, record] for the native BFGS inverse update. The record holds applied, skip_reason (None when applied; else no-change, curvature, or nonfinite), curvature s^T y, curvature_threshold, and first_term, second_term, third_term (None unless include_terms is true and the update arithmetic ran). The matrix equals that of bfgs_inverse_update.",
        const {
            &[
                req("inverse_hessian", ParamKind::RealArray),
                req("step", ParamKind::RealArray),
                req("gradient_change", ParamKind::RealArray),
                kw("curvature_tolerance", ParamKind::Real, "1e-12"),
                kw("include_terms", ParamKind::Bool, "false"),
            ]
        },
        |a, _| {
            let (m, r) = d::bfgs_inverse_update_with_record(
                &a2(a.required("inverse_hessian")?)?,
                v1(a.required("step")?)?,
                v1(a.required("gradient_change")?)?,
                real_or(a, "curvature_tolerance", 1e-12)?,
                bool_or(a, "include_terms", false)?,
            )?;
            let term = |value: &Option<Array2<f64>>| maybe(value.as_ref(), real);
            Ok(Value::List(vec![
                real(&m),
                record([
                    ("applied", Value::Bool(r.applied)),
                    (
                        "skip_reason",
                        maybe(r.skip_reason, |reason| Value::Text(reason.as_str().into())),
                    ),
                    ("curvature", Value::Real(r.curvature)),
                    ("curvature_threshold", Value::Real(r.curvature_threshold)),
                    ("first_term", term(&r.first_term)),
                    ("second_term", term(&r.second_term)),
                    ("third_term", term(&r.third_term)),
                ]),
            ]))
        },
    );
    add_op(
        registry,
        "objective_change_within_tolerance",
        "Return whether two successive objective values differ by at most absolute_tolerance + relative_tolerance * max(|previous|, |current|), evaluated in scaled form so that it cannot overflow. With relative_tolerance = 0 the test is |current - previous| <= absolute_tolerance. A nonfinite value gives false. Tolerances are finite and nonnegative; a small change shows stagnation, not stationarity.",
        const {
            &[
                req("previous_value", ParamKind::Real),
                req("current_value", ParamKind::Real),
                kw("absolute_tolerance", ParamKind::Real, "1e-6"),
                kw("relative_tolerance", ParamKind::Real, "0.0"),
            ]
        },
        |a, _| {
            Ok(Value::Bool(
                gradient_methods::objective_change_within_tolerance(
                    a.real("previous_value")?,
                    a.real("current_value")?,
                    real_or(a, "absolute_tolerance", 1e-6)?,
                    real_or(a, "relative_tolerance", 0.0)?,
                )?,
            ))
        },
    );
    add_op(
        registry,
        "damped_bfgs_hessian_update",
        "Return [matrix, diagnostics] for the native Powell-damped direct Hessian update. Preserve skipped, damping, curvature, and model_curvature.",
        const {
            &[
                req("hessian", ParamKind::RealArray),
                req("step", ParamKind::RealArray),
                req("gradient_change", ParamKind::RealArray),
            ]
        },
        |a, _| {
            let (m, r) = d::damped_bfgs_hessian_update(
                &a2(a.required("hessian")?)?,
                v1(a.required("step")?)?,
                v1(a.required("gradient_change")?)?,
            )?;
            Ok(Value::List(vec![
                real(&m),
                record([
                    ("skipped", Value::Bool(r.skipped)),
                    ("damping", Value::Real(r.damping)),
                    ("curvature", Value::Real(r.curvature)),
                    ("model_curvature", Value::Real(r.model_curvature)),
                ]),
            ]))
        },
    );
    add_op(
        registry,
        "is_negligible_step",
        "Return [decision, norm, coordinate_tolerances] from native float64 spacing tests. Reference is a design vector or design rows; empty rows use spacing at zero.",
        const {
            &[
                req("step", ParamKind::RealArray),
                req("reference", ParamKind::RealArray),
            ]
        },
        |a, _| {
            let step = a1(a.required("step")?)?;
            let r = arr(a.required("reference")?)?;
            let rows = if r.is_empty() {
                Array2::zeros((0, step.len()))
            } else if r.ndim() == 1 && r.len() == step.len() {
                Array2::from_shape_vec((1, step.len()), r.iter().copied().collect())
                    .expect("checked shape")
            } else {
                r.into_dimensionality::<ndarray::Ix2>().map_err(|_| {
                    BridgeError::invalid("reference must be a design vector or rows of designs")
                })?
            };
            let (b, n, t) = d::is_negligible_step(step.view(), rows.view())?;
            Ok(Value::List(vec![Value::Bool(b), Value::Real(n), real(&t)]))
        },
    );
    const COEFFICIENT_INPUTS: &[Param] = &[
        req("current_gradient", ParamKind::RealArray),
        req("previous_gradient", ParamKind::RealArray),
        req("previous_direction", ParamKind::RealArray),
    ];
    add_op(
        registry,
        "fletcher_reeves_coefficient",
        "Return the Fletcher-Reeves coefficient (norm(g) / norm(p))^2 with g = current_gradient, p = previous_gradient. The direction is unused by this formula. A zero denominator or nonfinite result gives zero.",
        COEFFICIENT_INPUTS,
        |a, _| {
            Ok(Value::Real(gradient_methods::fletcher_reeves_coefficient(
                v1(a.required("current_gradient")?)?,
                v1(a.required("previous_gradient")?)?,
                v1(a.required("previous_direction")?)?,
            )?))
        },
    );
    add_op(
        registry,
        "polak_ribiere_plus_coefficient",
        "Return the Polak-Ribiere-Plus coefficient max(0, (g @ y) / (p @ p)) with g = current_gradient, p = previous_gradient, y = g - p. The direction is unused by this formula. A zero denominator or nonfinite result gives zero.",
        COEFFICIENT_INPUTS,
        |a, _| {
            Ok(Value::Real(
                gradient_methods::polak_ribiere_plus_coefficient(
                    v1(a.required("current_gradient")?)?,
                    v1(a.required("previous_gradient")?)?,
                    v1(a.required("previous_direction")?)?,
                )?,
            ))
        },
    );
    add_op(
        registry,
        "hestenes_stiefel_coefficient",
        "Return the Hestenes-Stiefel coefficient (g @ y) / (d @ y) with g = current_gradient, p = previous_gradient, y = g - p, d = previous_direction before normalization. A zero denominator or nonfinite result gives zero.",
        COEFFICIENT_INPUTS,
        |a, _| {
            Ok(Value::Real(gradient_methods::hestenes_stiefel_coefficient(
                v1(a.required("current_gradient")?)?,
                v1(a.required("previous_gradient")?)?,
                v1(a.required("previous_direction")?)?,
            )?))
        },
    );
    add_op(
        registry,
        "dai_yuan_coefficient",
        "Return the Dai-Yuan coefficient (g @ g) / (d @ y) with g = current_gradient, p = previous_gradient, y = g - p, d = previous_direction before normalization. A zero denominator or nonfinite result gives zero.",
        COEFFICIENT_INPUTS,
        |a, _| {
            Ok(Value::Real(gradient_methods::dai_yuan_coefficient(
                v1(a.required("current_gradient")?)?,
                v1(a.required("previous_gradient")?)?,
                v1(a.required("previous_direction")?)?,
            )?))
        },
    );
    add_op(
        registry,
        "hager_zhang_coefficient",
        "Return the Hager-Zhang coefficient (y - 2*d*(y @ y)/(d @ y)) @ g / (d @ y) with g = current_gradient, p = previous_gradient, y = g - p, d = previous_direction before normalization. A zero denominator or nonfinite result gives zero.",
        COEFFICIENT_INPUTS,
        |a, _| {
            Ok(Value::Real(gradient_methods::hager_zhang_coefficient(
                v1(a.required("current_gradient")?)?,
                v1(a.required("previous_gradient")?)?,
                v1(a.required("previous_direction")?)?,
            )?))
        },
    );
}
