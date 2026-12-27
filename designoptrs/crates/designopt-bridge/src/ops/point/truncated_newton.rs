//! Expose bounded line-search Newton steps and their inner solve evidence.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::line_search::{LineSearch, LineTrials};
use designopt_point::truncated_newton::*;
use designopt_point::{
    FirstDerivativeStencil, Gradient, HessianVectorFunction, Objective, ObjectiveGradient,
};
use ndarray::{Array1, ArrayView1};
use std::rc::Rc;

evidence_record!(TruncatedNewtonIteration, evaluation, line_search);
evidence_record!(TruncatedNewtonResult, history);
named_enum!(FirstDerivativeStencil {
    "three-point" => Central,
    "two-point" => Forward
});

impl FromValue for TruncatedNewtonForcing {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "forcing",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

impl FromValue for TruncatedNewtonPreconditioner {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "preconditioner",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

option_record!(TruncatedNewtonOptions, "TruncatedNewtonOptions" {
    max_iterations, max_evaluations, gradient_tolerance, forcing, max_inner_iterations,
    preconditioner, hessian_vector_difference, gradient_step, typical_x, use_relative_step_size,
    first_derivative_stencil, gradient_relative_points, evaluation_batch_size, line_search,
    retain_derivatives, retain_derivative_records, retain_line_search, retain_evaluations,
    history_stride, history_limit
});

fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let domain = bounds(args.required("bounds")?)?;
    let initial = Array1::read(args.required("initial_point")?)?;
    let (record, evaluation) = super::merit::split_evaluation(args.optional("options"))?;
    super::merit::require_constraints(args, evaluation.as_ref())?;
    let settings = record
        .as_ref()
        .map(TruncatedNewtonOptions::read)
        .transpose()?
        .unwrap_or_default();
    let gradient = args
        .optional("gradient")
        .map(Value::as_callback)
        .transpose()?;
    let product = args
        .optional("hessian_vector_function")
        .map(Value::as_callback)
        .transpose()?;
    let line = args
        .optional("line_search")
        .map(Value::as_callback)
        .transpose()?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;

    let callbacks = Rc::new(Callbacks::new(context));
    let policy = super::merit::evaluation_options(evaluation.as_ref(), &callbacks)?;
    let rows = vectorized(args)?;
    let mut scalar = HostObjective {
        callbacks: &callbacks,
        callback: args.callback("objective")?,
        vectorized: rows,
    };
    let mut residual = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?
        .map(|callback| HostConstraints {
            callbacks: &callbacks,
            callback,
            vectorized: rows,
        });
    let mut nonlinear = residual
        .as_mut()
        .map(|residual| super::constrained::nonlinear_constraints(args, residual))
        .transpose()?;

    let mut derivative = ObjectiveGradient::new(
        |objective: &mut dyn Objective, point: ArrayView1<'_, f64>| {
            super::support::derivative::<Array1<f64>>(
                &callbacks,
                gradient.expect("supplied gradient"),
                objective,
                point,
                &domain,
            )
        },
    );
    let mut apply = |x: ArrayView1<'_, f64>, v: ArrayView1<'_, f64>| {
        callbacks.call(
            product.expect("supplied product"),
            vec![x.value(), v.value()],
            None,
        )
    };
    let mut search = |trials: &mut dyn LineTrials,
                      point: ArrayView1<'_, f64>,
                      direction: ArrayView1<'_, f64>,
                      maximum: f64| {
        super::line_search::custom_smooth(
            &callbacks,
            line.expect("supplied search"),
            trials,
            point,
            direction,
            maximum,
        )
    };
    let mut observer = |step: &TruncatedNewtonIteration| {
        callbacks.observe(progress.expect("supplied progress"), step.value())
    };
    let derivative = gradient.map(|_| &mut derivative as &mut dyn Gradient);
    let apply = product.map(|_| &mut apply as &mut HessianVectorFunction<'_>);
    let search = line.map(|_| &mut search as &mut dyn LineSearch);
    let observer = progress.map(|_| &mut observer as &mut TruncatedNewtonProgressCallback<'_>);
    let result = match nonlinear.as_mut() {
        Some(constraints) => truncated_newton_with_constraints(
            &mut scalar,
            initial.view(),
            &domain,
            constraints,
            &settings,
            &policy,
            derivative,
            apply,
            search,
            observer,
        ),
        None => truncated_newton(
            &mut scalar,
            initial.view(),
            &domain,
            &settings,
            derivative,
            apply,
            search,
            observer,
        ),
    };
    Ok(callbacks.finish(result)?.value())
}

pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "truncated_newton",
        const {
            &[
                p("objective", K::Callback),
                p("initial_point", K::RealArray),
                p("bounds", K::Object),
                k("options", K::Any, "None"),
                k("gradient", K::Any, "None"),
                k("hessian_vector_function", K::Any, "None"),
                k("line_search", K::Any, "None"),
                k("progress", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
                k("constraints", K::Any, "None"),
                k("nonfinite_policy", K::Text, "error"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
            ]
        },
        "Minimize a smooth bounded merit with truncated Newton steps. Supply hessian_vector_function(point, vector) or difference gradients. Options include forcing (superlinear, quadratic or constant), max_inner_iterations, preconditioner (none or diagonal), first_derivative_stencil (three-point or two-point) and line_search (Armijo by default). A custom line_search uses the same probes as optimize_gradient. With vectorized=True the objective and constraints receive design rows. With constraints, derivatives apply to the merit of options.evaluation. Return the projected-gradient norm, work counts and retained inner exits. A true progress reply stops after a completed search.",
        solve,
    );
}
