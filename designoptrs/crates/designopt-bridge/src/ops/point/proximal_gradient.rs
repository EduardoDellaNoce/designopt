//! Composite optimization and proximal operators on design rows.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_core::DesignOptError;
use designopt_point::EvaluationBudget;
use designopt_point::composite::{self, CompositeProblem};
use designopt_point::proximal_gradient::*;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

evidence_record!(ProximalGradientIteration);
evidence_record!(ProximalGradientResult);
named_enum!(ProximalGradientAcceleration { "none" => None, "fista" => Fista });
named_enum!(ProximalGradientRestart { "none" => None, "function" => Function, "gradient" => Gradient });
option_record!(ProximalGradientOptions, "proximal_gradient" {
    acceleration, restart, initial_lipschitz, backtracking_factor, max_backtracking_trials,
    mapping_tolerance, max_iterations, max_evaluations, retain_derivatives, history_stride, history_limit
});

fn rows(value: &Value) -> BridgeResult<Array2<f64>> {
    if value.as_real_array()?.0.len() == 1 {
        Ok(Array1::read(value)?.insert_axis(Axis(0)))
    } else {
        Array2::read(value)
    }
}

fn l1(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let domain = args.optional("bounds").map(bounds).transpose()?;
    let result = composite::prox_l1(
        rows(args.required("v")?)?.view(),
        args.real("step")?,
        optional(args, "weight")?.unwrap_or(1.0),
        domain.as_ref(),
    );
    Ok(result.map_err(DesignOptError::from)?.value())
}

fn project_box(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let result = composite::prox_box(
        rows(args.required("v")?)?.view(),
        args.real("step")?,
        &bounds(args.required("bounds")?)?,
    );
    Ok(result.map_err(DesignOptError::from)?.value())
}

fn nonnegative(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let result = composite::prox_nonnegative(rows(args.required("v")?)?.view(), args.real("step")?);
    Ok(result.map_err(DesignOptError::from)?.value())
}

fn l2_ball(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let result = composite::prox_l2_ball(
        rows(args.required("v")?)?.view(),
        args.real("step")?,
        optional(args, "radius")?.unwrap_or(1.0),
    );
    Ok(result.map_err(DesignOptError::from)?.value())
}

fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let settings = options::<ProximalGradientOptions>(args)?;
    let start = rows(args.required("initial_design")?)?;
    if start.nrows() != 1 {
        return Err(BridgeError::invalid(
            "initial_design must contain one design.",
        ));
    }
    let callbacks = Callbacks::new(context);
    let mut smooth = HostObjective {
        callbacks: &callbacks,
        callback: args.callback("smooth")?,
        vectorized: true,
    };
    let mut term = HostObjective {
        callbacks: &callbacks,
        callback: args.callback("nonsmooth_value")?,
        vectorized: true,
    };
    let derivative = args.callback("smooth_gradient")?;
    let mut gradient = |x: ArrayView1<'_, f64>| {
        let reply: Array2<f64> =
            callbacks.call(derivative, vec![x.insert_axis(Axis(0)).value()], None)?;
        if reply.nrows() != 1 {
            return Err(DesignOptError::Evaluation(
                "smooth_gradient must return one row per design.".into(),
            ));
        }
        Ok(reply.remove_axis(Axis(0)))
    };
    let operator = args.callback("prox")?;
    let mut prox = |v: ArrayView2<'_, f64>, step: f64| {
        Ok(callbacks.call(operator, vec![v.value(), step.value()], None)?)
    };
    let mut problem = CompositeProblem::new(
        &mut smooth,
        &mut gradient,
        &mut prox,
        &mut term,
        start.remove_axis(Axis(0)),
        args.optional("bounds").map(bounds).transpose()?,
        EvaluationBudget {
            total: optional(args, "evaluation_budget")?,
        },
    )?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let mut observer = |record: &ProximalGradientIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    let result = proximal_gradient(
        &mut problem,
        &settings,
        progress.map(|_| &mut observer as &mut ProximalGradientProgressCallback<'_>),
    );
    Ok(callbacks.finish(result)?.value())
}

/// Register the row operators and solver for a smooth term plus a convex term.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "prox_l1",
        const {
            &[
                p("v", K::RealArray),
                p("step", K::Real),
                k("weight", K::Real, "1.0"),
                k("bounds", K::Any, "None"),
            ]
        },
        "Soft threshold a finite design vector or matrix by step times weight. Return one row per design inside any supplied bounds. The step must be positive and the weight nonnegative.",
        l1,
    );
    add(
        registry,
        "prox_box",
        const {
            &[
                p("v", K::RealArray),
                p("step", K::Real),
                crate::Param {
                    keyword_only: true,
                    ..p("bounds", K::Object)
                },
            ]
        },
        "Project a finite design vector or matrix onto PointBounds or DesignBox. Require a positive step and return one row per design.",
        project_box,
    );
    add(
        registry,
        "prox_nonnegative",
        const { &[p("v", K::RealArray), p("step", K::Real)] },
        "Set negative coordinates to zero for a finite design vector or matrix. Require a positive step and return one row per design.",
        nonnegative,
    );
    add(
        registry,
        "prox_l2_ball",
        const {
            &[
                p("v", K::RealArray),
                p("step", K::Real),
                k("radius", K::Real, "1.0"),
            ]
        },
        "Project a finite design vector or matrix onto a Euclidean ball about zero. Require a positive step and nonnegative radius. Return one row per design.",
        l2_ball,
    );
    add(
        registry,
        "proximal_gradient",
        const {
            &[
                p("smooth", K::Callback),
                p("smooth_gradient", K::Callback),
                p("prox", K::Callback),
                p("nonsmooth_value", K::Callback),
                p("initial_design", K::RealArray),
                k("bounds", K::Any, "None"),
                k("evaluation_budget", K::Any, "None"),
                k("options", K::Any, "None"),
                k("progress", K::Any, "None"),
            ]
        },
        "Minimize smooth plus nonsmooth_value from one design. All model callbacks receive design rows. Each term returns a vector. smooth_gradient(rows) and prox(rows, step) return matrices of the input shape. The proximal operator must include the box indicator. The tighter of evaluation_budget and options.max_evaluations caps paired objective rows. Options select acceleration (fista or none), restart (function, gradient or none), initial_lipschitz, backtracking_factor, max_backtracking_trials, mapping_tolerance, max_iterations, retain_derivatives, history_stride and history_limit. A true progress reply stops after an accepted step. Return the last design, gradient mapping evidence, counts and history.",
        solve,
    );
}
