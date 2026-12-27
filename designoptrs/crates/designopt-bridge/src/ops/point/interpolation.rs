//! Host callbacks for searches with linear and quadratic interpolation models.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{Args, BridgeError, BridgeResult, CallContext, Param, ParamKind as K, Registry, Value};
use designopt_point::EvaluationOptions;
use designopt_point::bobyqa::{BobyqaIteration, BobyqaOptions, BobyqaResult, bobyqa};
use designopt_point::cobyla::{CobylaIteration, CobylaOptions, CobylaResult, cobyla};
use designopt_point::constrained::{DEFAULT_CONSTRAINT_TOLERANCE, NonlinearConstraints};
use designopt_point::lincoa::{LincoaIteration, LincoaOptions, LincoaResult, lincoa};
use designopt_point::newuoa::{NewuoaIteration, NewuoaOptions, NewuoaResult, newuoa};
use designopt_point::programming::LinearConstraints;
use designopt_point::uobyqa::{UobyqaIteration, UobyqaOptions, UobyqaResult, uobyqa};
use designopt_point::workflow::PointProblem;
use ndarray::Array1;
use std::rc::Rc;

evidence_record!(CobylaIteration, constraints);
evidence_record!(CobylaResult, final_constraints, history);
option_record!(CobylaOptions, "CobylaOptions" {
    initial_radius, final_radius, max_iterations, max_evaluations, retain_history,
    history_stride, history_limit, retain_simplex
});

evidence_record!(UobyqaIteration);
evidence_record!(UobyqaResult, final_constraints, history);
option_record!(UobyqaOptions, "UobyqaOptions" {
    initial_radius, final_radius, max_iterations, max_evaluations, retain_history,
    history_stride, history_limit, retain_model
});

evidence_record!(NewuoaIteration);
evidence_record!(NewuoaResult, final_constraints, history);
option_record!(NewuoaOptions, "NewuoaOptions" {
    initial_radius, final_radius, n_interpolation_points, max_iterations, max_evaluations,
    retain_history, history_stride, history_limit, retain_model
});

evidence_record!(BobyqaIteration);
evidence_record!(BobyqaResult, final_constraints, history);
option_record!(BobyqaOptions, "BobyqaOptions" {
    initial_radius, final_radius, n_interpolation_points, max_iterations, max_evaluations,
    retain_history, history_stride, history_limit, retain_model
});

evidence_record!(LincoaIteration, constraints);
evidence_record!(LincoaResult, final_constraints, history);
option_record!(LincoaOptions, "LincoaOptions" {
    initial_radius, final_radius, n_interpolation_points, max_iterations, max_evaluations,
    retain_history, history_stride, history_limit, retain_model
});

/// Bind known rows once so a logged or tightened workflow can still inspect the coefficients.
pub(super) fn linear_rows(
    args: &Args,
    dimension: usize,
) -> BridgeResult<Option<LinearConstraints>> {
    let Some(rows) = args.optional("linear_constraints") else {
        if args.optional("linear_tolerance").is_some() {
            return Err(BridgeError::invalid(
                "linear_tolerance requires linear_constraints",
            ));
        }
        return Ok(None);
    };
    if args.optional("constraints").is_some() {
        return Err(BridgeError::invalid(
            "supply linear_constraints or a constraints callback",
        ));
    }
    super::constrained::reject_unused_tolerances(args)?;
    super::programming::constraints(Some(rows), dimension).map(Some)
}

pub(super) fn bind_linear<'a>(
    args: &Args,
    rows: &'a mut LinearConstraints,
) -> BridgeResult<NonlinearConstraints<'a>> {
    let tolerance =
        optional::<f64>(args, "linear_tolerance")?.unwrap_or(DEFAULT_CONSTRAINT_TOLERANCE);
    Ok(NonlinearConstraints::from_linear(rows, tolerance)?)
}

type Solver<O, I, R> = fn(
    &mut PointProblem<'_, '_>,
    &O,
    Option<&mut (dyn FnMut(&I) -> bool + '_)>,
) -> designopt_core::Result<R>;

fn solve<O: Default + FromValue, I: ToValue, R: ToValue>(
    args: &Args,
    context: &mut CallContext,
    solver: Solver<O, I, R>,
    set_evaluation: fn(&mut O, EvaluationOptions),
) -> BridgeResult<Value> {
    let domain = bounds(args.required("bounds")?)?;
    let initial = Array1::read(args.required("initial_point")?)?;
    let callbacks = Rc::new(Callbacks::new(context));
    let options =
        super::subplex::options_from_value(args.optional("options"), &callbacks, set_evaluation)?;
    let vectorized = vectorized(args)?;
    let mut objective = HostObjective {
        callbacks: &callbacks,
        callback: args.callback("objective")?,
        vectorized,
    };
    let mut linear = linear_rows(args, domain.dimension())?;
    let mut residuals = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?
        .map(|callback| HostConstraints {
            callbacks: &callbacks,
            callback,
            vectorized,
        });
    let mut constraints = if let Some(rows) = &mut linear {
        Some(bind_linear(args, rows)?)
    } else if let Some(residual) = &mut residuals {
        Some(super::constrained::nonlinear_constraints(args, residual)?)
    } else {
        super::constrained::reject_unused_tolerances(args)?;
        None
    };
    let mut problem = PointProblem::new(&mut objective, domain, initial.view());
    problem.constraints = constraints.as_mut();
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let mut observer =
        |iteration: &I| callbacks.observe(progress.expect("supplied progress"), iteration.value());
    let result = solver(
        &mut problem,
        &options,
        if progress.is_some() {
            Some(&mut observer)
        } else {
            None
        },
    );
    Ok(callbacks.finish(result)?.value())
}

const PARAMETERS: &[Param] = &[
    p("objective", K::Callback),
    p("initial_point", K::RealArray),
    p("bounds", K::Object),
    k("options", K::Any, "None"),
    k("progress", K::Any, "None"),
    k("vectorized", K::Bool, "False"),
];

const LINEAR_PARAMETERS: &[Param] = &[
    p("objective", K::Callback),
    p("initial_point", K::RealArray),
    p("bounds", K::Object),
    k("linear_constraints", K::Any, "None"),
    k("linear_tolerance", K::Any, "None"),
    k("options", K::Any, "None"),
    k("progress", K::Any, "None"),
    k("vectorized", K::Bool, "False"),
];

pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "cobyla",
        super::subplex::PARAMETERS,
        "Reduce the maximum constraint violation and then improve the cost using linear models. The objective must accept samples outside the feasible region. Set retain_simplex to keep the vertices. Use options for radii, limits, evaluation policy and history. With vectorized=True callbacks receive design rows. Return true from progress to stop. The final radius measures search resolution and does not prove stationarity.",
        |args, context| {
            solve(args, context, cobyla, |options, evaluation| {
                options.evaluation = evaluation
            })
        },
    );
    add(
        registry,
        "uobyqa",
        PARAMETERS,
        "Fit a full quadratic model from unbounded samples. Set retain_model to keep the samples, gradient and Hessian. Use options for radii, limits, evaluation policy and history. With vectorized=True callbacks receive design rows. Return true from progress to stop. The final radius measures search resolution and does not prove stationarity.",
        |args, context| {
            solve(args, context, uobyqa, |options, evaluation| {
                options.evaluation = evaluation
            })
        },
    );
    add(
        registry,
        "newuoa",
        PARAMETERS,
        "Minimize an unconstrained objective with minimum-change curvature updates. Use unbounded coordinates. Set n_interpolation_points to choose the sample count and retain_model to keep each fit. Use options for radii, limits, evaluation policy and history. With vectorized=True callbacks receive design rows. Return true from progress to stop. The final radius measures search resolution and does not prove stationarity.",
        |args, context| {
            solve(args, context, newuoa, |options, evaluation| {
                options.evaluation = evaluation
            })
        },
    );
    add(
        registry,
        "bobyqa",
        PARAMETERS,
        "Minimize inside a finite box. Each free width must span at least twice initial_radius. Set n_interpolation_points to choose the sample count and retain_model to keep each fit. Use options for radii, limits, evaluation policy and history. With vectorized=True callbacks receive design rows. Return true from progress to stop. The final radius measures search resolution and does not prove stationarity.",
        |args, context| {
            solve(args, context, bobyqa, |options, evaluation| {
                options.evaluation = evaluation
            })
        },
    );
    add(
        registry,
        "lincoa",
        LINEAR_PARAMETERS,
        "Minimize from a feasible point with optional linear_constraints (Ax <= b and Ex = d). linear_tolerance is the absolute tolerance on all rows. The objective must accept samples outside these rows during initialization and geometry repair. Set n_interpolation_points to choose the sample count and retain_model to keep each fit. Use options for radii, limits, evaluation policy and history. With vectorized=True callbacks receive design rows. Return true from progress to stop. The final radius measures search resolution and does not prove stationarity.",
        |args, context| {
            solve(args, context, lincoa, |options, evaluation| {
                options.evaluation = evaluation
            })
        },
    );
}
