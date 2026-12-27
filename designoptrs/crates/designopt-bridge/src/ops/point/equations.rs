//! Square systems with one design per residual and Jacobian callback.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{Args, BridgeResult, CallContext, Param, ParamKind as K, Registry, Value};
use designopt_point::least_squares::Jacobian;
use designopt_point::powell_hybrid::{PowellHybridIteration, PowellHybridOptions, powell_hybrid};
use designopt_point::{EquationOptions, EquationProblem, EquationResult, EvaluationBudget};
use ndarray::{Array1, Array2, ArrayView1};

evidence_record!(PowellHybridIteration);
evidence_record!(EquationResult<PowellHybridIteration>);
option_record!(EquationOptions, "equation" {
    max_iterations, max_evaluations, residual_tolerance, gradient_tolerance, step_tolerance,
    jacobian_step, evaluation_batch_size, history_stride, history_limit, retain_derivatives
});
option_record!(PowellHybridOptions, "powell_hybrid" {
    common, initial_radius, maximum_radius, acceptance_threshold, restart_after
});

pub(super) const PARAMETERS: &[Param] = &[
    p("residual", K::Callback),
    p("initial_design", K::RealArray),
    k("bounds", K::Any, "None"),
    k("jacobian", K::Any, "None"),
    k("evaluation_budget", K::Any, "None"),
    k("options", K::Any, "None"),
    k("progress", K::Any, "None"),
];

type Solver<O, I> = fn(
    &mut EquationProblem<'_>,
    &O,
    Option<&mut (dyn FnMut(&I) -> bool + '_)>,
) -> designopt_core::Result<EquationResult<I>>;

/// Map host callbacks to the shared problem and propagate the first host error.
pub(super) fn run<O, I: ToValue>(
    args: &Args,
    context: &mut CallContext,
    controls: &O,
    solver: Solver<O, I>,
) -> BridgeResult<Value>
where
    EquationResult<I>: ToValue,
{
    let function = args.callback("residual")?;
    let jacobian = args
        .optional("jacobian")
        .map(Value::as_callback)
        .transpose()?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let mut residual = |point: ArrayView1<'_, f64>| {
        callbacks.call::<Array1<f64>>(function, vec![point.value()], None)
    };
    let mut derivative = |point: ArrayView1<'_, f64>| {
        callbacks.call::<Array2<f64>>(
            jacobian.expect("supplied Jacobian"),
            vec![point.value()],
            None,
        )
    };
    let mut problem = EquationProblem::new(
        &mut residual,
        Array1::read(args.required("initial_design")?)?,
        jacobian.map(|_| &mut derivative as &mut dyn Jacobian),
        args.optional("bounds").map(bounds).transpose()?,
        EvaluationBudget {
            total: optional(args, "evaluation_budget")?,
        },
    )?;
    let mut observer =
        |trial: &I| callbacks.observe(progress.expect("supplied progress"), trial.value());
    let result = solver(
        &mut problem,
        controls,
        progress.map(|_| &mut observer as &mut dyn FnMut(&I) -> bool),
    );
    Ok(callbacks.finish(result)?.value())
}

pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "powell_hybrid",
        PARAMETERS,
        "Solve a square system with scaled dogleg steps. residual maps a design vector to a vector of equal length. An optional jacobian returns a square matrix. Otherwise bounded differences consume residual rows. The smaller of evaluation_budget and options.common.max_evaluations applies. Set initial_radius, maximum_radius, acceptance_threshold and restart_after in options. progress(trial) can stop after each trial. Only a checked root succeeds. A stationary non-root requires a fresh Jacobian.",
        |args, context| {
            run(
                args,
                context,
                &options::<PowellHybridOptions>(args)?,
                powell_hybrid,
            )
        },
    );
}
