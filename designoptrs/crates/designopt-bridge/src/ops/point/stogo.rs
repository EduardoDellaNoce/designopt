//! Expose stochastic global optimization (StoGO) and the evidence from each box.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{Args, BridgeResult, CallContext, ParamKind as K, Registry, Value};
use designopt_point::stogo::{
    StogoIteration, StogoOptions, StogoProgressCallback, StogoResult, stogo,
};
use designopt_point::workflow::PointProblem;
use designopt_point::{Gradient, Objective, ObjectiveGradient};
use ndarray::{Array1, ArrayView1};

option_record!(StogoOptions, "StogoOptions" {
    max_iterations, max_evaluations, starts_per_box, local_max_iterations,
    gradient_tolerance, gradient_step, seed, retain_history, history_stride, history_limit
});
evidence_record!(StogoIteration, bounds);
value_record!(StogoResult {
    point,
    objective_value,
    initial_point,
    initial_objective_value,
    final_constraints,
    status,
    solver_status,
    success,
    budget_exhausted,
    feasible,
    constraint_violation,
    message,
    n_iterations,
    counts,
    elapsed_seconds,
    initial_rng_state,
    history,
    local_runs,
    local_bounds
});

/// Read the same box and local search controls for a direct call or a workflow phase.
pub(super) fn options_from_value(record: Option<&Value>) -> BridgeResult<StogoOptions> {
    Ok(record
        .map(StogoOptions::read)
        .transpose()?
        .unwrap_or_default())
}

fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let domain = bounds(args.required("bounds")?)?;
    let initial = Array1::read(args.required("initial_point")?)?;
    let callbacks = Callbacks::new(context);
    let options = options_from_value(args.optional("options"))?;
    let gradient = args
        .optional("gradient")
        .map(Value::as_callback)
        .transpose()?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let mut objective = HostObjective {
        callbacks: &callbacks,
        callback: args.callback("objective")?,
        vectorized: vectorized(args)?,
    };
    let mut problem = PointProblem::new(&mut objective, domain.clone(), initial.view());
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
    let mut observe = |step: &StogoIteration| {
        callbacks.observe(progress.expect("supplied progress"), step.value())
    };
    let gradient = gradient.map(|_| &mut derivative as &mut dyn Gradient);
    let progress = progress.map(|_| &mut observe as &mut StogoProgressCallback<'_>);
    let result = stogo(&mut problem, &options, gradient, progress);
    Ok(callbacks.finish(result)?.value())
}

/// Register the direct box search with counted gradient probes.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "stogo",
        const {
            &[
                p("objective", K::Callback),
                p("initial_point", K::RealArray),
                p("bounds", K::Object),
                k("options", K::Any, "None"),
                k("gradient", K::Any, "None"),
                k("progress", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
            ]
        },
        "Search a finite continuous box from one design with stochastic global optimization (StoGO). The smooth objective returns one scalar per design. With vectorized=True it receives design rows and returns a vector. gradient(point) returns one derivative per coordinate and can use point.objective for counted probes. Omit it for bound-aware differences. options.starts_per_box sets the number of random local starts. Fewer starts can miss a basin. max_iterations counts boxes and max_evaluations limits all objective rows. Return true from progress(visit) to stop. Each local_runs entry keeps its own result. Sampled gradients rank boxes but cannot certify a global optimum.",
        solve,
    );
}
