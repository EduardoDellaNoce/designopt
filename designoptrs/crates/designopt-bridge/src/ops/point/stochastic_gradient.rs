//! Finite-sample losses and gradients for projected stochastic optimization.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::stochastic_gradient::*;
use designopt_point::{EvaluationBudget, StochasticProblem};
use ndarray::{Array1, Array2, ArrayView2};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

evidence_record!(StochasticGradientIteration);
evidence_record!(StochasticGradientResult);

impl FromValue for StochasticGradientUpdate {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "update",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

impl FromValue for LearningRateSchedule {
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "schedule",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}

option_record!(StochasticGradientOptions, "StochasticGradientOptions" {
    update, learning_rate, schedule, batch_size, momentum, beta1, beta2, epsilon,
    max_iterations, max_evaluations, gradient_tolerance, final_stationarity_check,
    record_full_objective, history_stride, history_limit
});

/// A single loss column has the same row order as the corresponding vector.
struct LossRows(Array1<f64>);

impl FromValue for LossRows {
    fn read(value: &Value) -> BridgeResult<Self> {
        let (shape, data) = value.as_real_array()?;
        if !matches!(shape, [_] | [_, 1]) {
            return Err(BridgeError::invalid(
                "objective must return a vector or a single column of losses",
            ));
        }
        Ok(Self(Array1::from_vec(data.to_vec())))
    }
}

/// Preserve indices as integers even for sample counts above the exact range of f64.
fn sample_arguments(points: ArrayView2<'_, f64>, indices: &[usize]) -> Vec<Value> {
    vec![
        points.value(),
        Value::IndexArray {
            shape: vec![indices.len()],
            data: indices.iter().map(|&i| i as u64).collect(),
        },
    ]
}

/// Minimize the sample mean under both row limits.
fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let objective = args.callback("objective")?;
    let gradient = args.callback("gradient")?;
    let n_samples = usize::read(args.required("n_samples")?)?;
    let (shape, data) = args.required("initial_design")?.as_real_array()?;
    if !matches!(shape, [_] | [1, _]) {
        return Err(BridgeError::invalid(
            "initial_design must be a vector or a single row",
        ));
    }
    let initial = Array1::from_vec(data.to_vec());
    let domain = args.optional("bounds").map(bounds).transpose()?;
    let budget = EvaluationBudget {
        total: optional(args, "evaluation_budget")?,
    };
    let mut rng = ChaCha8Rng::seed_from_u64(optional(args, "seed")?.unwrap_or(0));
    let settings = options::<StochasticGradientOptions>(args)?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let mut losses = |x: ArrayView2<'_, f64>, indices: &[usize]| {
        callbacks
            .call::<LossRows>(objective, sample_arguments(x, indices), None)
            .map(|rows| rows.0)
    };
    let mut slopes = |x: ArrayView2<'_, f64>, indices: &[usize]| {
        callbacks.call::<Array2<f64>>(gradient, sample_arguments(x, indices), None)
    };
    let mut observer = |record: &StochasticGradientIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    let mut problem =
        StochasticProblem::new(&mut losses, &mut slopes, n_samples, initial, domain, budget)?;
    let result = stochastic_gradient(
        &mut problem,
        &mut rng,
        &settings,
        progress.map(|_| &mut observer as &mut StochasticGradientProgressCallback<'_>),
    );
    Ok(callbacks.finish(result)?.value())
}

/// Register the stochastic solver outside the scalar solve workflow.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "stochastic_gradient",
        const {
            &[
                p("objective", K::Callback),
                p("gradient", K::Callback),
                p("n_samples", K::UInt),
                p("initial_design", K::RealArray),
                k("bounds", K::Any, "None"),
                k("evaluation_budget", K::Any, "None"),
                k("seed", K::UInt, "0"),
                k("options", K::Any, "None"),
                k("progress", K::Any, "None"),
            ]
        },
        "Minimize a finite mean loss. Each callback receives repeated design rows and a vector of zero-based sample indices. Return one loss per row as a vector or single column, and gradients with the input matrix shape. The tighter of evaluation_budget and options.max_evaluations limits loss and gradient rows together. options.update selects sgd (default), momentum, nesterov, adagrad, rmsprop, adam or amsgrad. options.schedule selects constant (default), inverse-time or cosine. progress receives each completed epoch and can stop the run. Only a fresh full-gradient check can give success.",
        solve,
    );
}
