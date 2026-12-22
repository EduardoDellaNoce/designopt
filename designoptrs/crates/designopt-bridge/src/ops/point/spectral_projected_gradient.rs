//! Spectral projection and nonmonotone Armijo trials through the point bridge.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::spectral_projected_gradient::*;
use designopt_point::{Gradient, Objective, ObjectiveGradient};
use ndarray::{Array1, ArrayView1};
use std::rc::Rc;

evidence_record!(SpectralProjectedGradientIteration, evaluation, line_search);
evidence_record!(SpectralProjectedGradientResult, history);

impl FromValue for SpectralStep {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "spectral_step",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

option_record!(SpectralProjectedGradientOptions, "SpectralProjectedGradientOptions" {
    memory, spectral_step, initial_spectral_step, min_spectral_step, max_spectral_step,
    sufficient_decrease_fraction, step_contraction_factor, max_line_search_iterations,
    max_iterations, max_evaluations, gradient_tolerance, gradient_step, typical_x,
    use_relative_step_size, first_derivative_stencil, gradient_relative_points,
    evaluation_batch_size, retain_derivatives, retain_derivative_records, retain_line_search,
    retain_evaluations, history_stride, history_limit
});

/// Run the native solver with counted derivative probes and optional constraint qualification.
fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let domain = bounds(args.required("bounds")?)?;
    let initial = Array1::read(args.required("initial_point")?)?;
    let (record, evaluation) = super::merit::split_evaluation(args.optional("options"))?;
    super::merit::require_constraints(args, evaluation.as_ref())?;
    let settings = record
        .as_ref()
        .map(SpectralProjectedGradientOptions::read)
        .transpose()?
        .unwrap_or_default();
    let gradient = args
        .optional("gradient")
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
    let mut observer = |record: &SpectralProjectedGradientIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    let gradient = gradient.map(|_| &mut derivative as &mut dyn Gradient);
    let progress =
        progress.map(|_| &mut observer as &mut SpectralProjectedGradientProgressCallback<'_>);
    let result = match nonlinear.as_mut() {
        Some(nonlinear) => spectral_projected_gradient_with_constraints(
            &mut scalar,
            initial.view(),
            &domain,
            nonlinear,
            &settings,
            &policy,
            gradient,
            progress,
        ),
        None => spectral_projected_gradient(
            &mut scalar,
            initial.view(),
            &domain,
            &settings,
            gradient,
            progress,
        ),
    };
    Ok(callbacks.finish(result)?.value())
}

/// Register the direct scalar and constraint merit entry point.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "spectral_projected_gradient",
        const {
            &[
                p("objective", K::Callback),
                p("initial_point", K::RealArray),
                p("bounds", K::Object),
                k("options", K::Any, "None"),
                k("gradient", K::Any, "None"),
                k("progress", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
                k("constraints", K::Any, "None"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("nonfinite_policy", K::Text, "error"),
            ]
        },
        "Minimize a smooth box merit. spectral_step selects bb1 (default), bb2 or alternating. The Armijo reference spans the latest memory accepted merits (default 10). Use 1 for monotone search. With vectorized=True the objective and constraints receive design rows. The gradient scope exposes point.objective(vector) for counted probes of the full merit. Without a gradient, first_derivative_stencil selects three-point (default) or two-point differences. With constraints, options.evaluation sets the merit and the residuals qualify the result. Return the final projected gradient norm when checked and optional search evidence.",
        solve,
    );
}
