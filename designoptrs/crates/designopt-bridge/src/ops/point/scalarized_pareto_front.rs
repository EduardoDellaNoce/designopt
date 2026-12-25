//! Expose scalar transformations and the archive of local payoff and tradeoff runs.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::support::*;
use crate::{
    Args, BridgeError, BridgeResult, CallContext, Class, Method, ObjectCell, ObjectRef,
    ParamKind as K, Registry, Value,
};
use designopt_core::DesignOptError;
use designopt_point::scalarized_pareto_front::{
    self as native, ScalarizationMethod, ScalarizedParetoFrontOptions, ScalarizedParetoFrontResult,
    ScalarizedParetoIteration, ScalarizedProblem, ScalarizedSubproblem, VectorProblem,
};
use designopt_point::workflow::{PointProblem, SolverSelection, WorkflowOptions, solve};
use ndarray::{Array1, Array2};
use std::rc::Rc;

const CLASS: &str = "ScalarizedProblem";

value_name!(ScalarizationMethod);
evidence_record!(ScalarizedParetoIteration);
value_record!(ScalarizedSubproblem {
    method,
    parameters,
    result,
    local_counts_complete,
    objectives,
    constraints,
    dominated_by_archive,
    gap
});

impl ToValue for ScalarizedParetoFrontResult {
    fn value(&self) -> Value {
        Value::Record(vec![
            ("pareto_designs".into(), self.pareto_designs.value()),
            ("pareto_objectives".into(), self.pareto_objectives.value()),
            (
                "final_population_constraints".into(),
                self.final_population_constraints.value(),
            ),
            (
                "constraint_violation".into(),
                self.constraint_violation.value(),
            ),
            (
                "qualification_available".into(),
                self.qualification_available.value(),
            ),
            ("feasible".into(), self.feasible.value()),
            ("status".into(), self.status.value()),
            ("solver_status".into(), self.solver_status.value()),
            ("success".into(), self.success.value()),
            ("budget_exhausted".into(), self.budget_exhausted().value()),
            ("message".into(), self.message.value()),
            ("n_iterations".into(), self.n_iterations.value()),
            ("counts".into(), self.counts.value()),
            (
                "local_counts_complete".into(),
                self.local_counts_complete.value(),
            ),
            ("elapsed_seconds".into(), self.elapsed_seconds.value()),
            ("history".into(), self.history.value()),
            (
                "initial_feasible_design".into(),
                self.initial_feasible_design.value(),
            ),
            ("payoff_table".into(), self.payoff_table.value()),
            ("ideal".into(), self.ideal.value()),
            ("nadir".into(), self.nadir.value()),
            ("subproblems".into(), self.subproblems.value()),
            ("archive_indices".into(), self.archive_indices.value()),
        ])
    }
}

fn read_options(
    record: Option<&Value>,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<ScalarizedParetoFrontOptions> {
    let mut options = ScalarizedParetoFrontOptions::default();
    let Some(record) = record else {
        return Ok(options);
    };
    for (name, value) in Args::options(
        record,
        "scalarized_pareto_front",
        &[
            "method",
            "local_solver",
            "local_options",
            "partitions",
            "primary",
            "reference",
            "weight_floor",
            "augmentation",
            "max_iterations",
            "max_evaluations",
            "history_stride",
            "history_limit",
        ],
    )? {
        match name.as_str() {
            "method" => {
                options.method = ScalarizationMethod::from_name(value.as_text()?)
                    .ok_or_else(|| BridgeError::invalid("unknown scalarization method"))?
            }
            "partitions" => options.partitions = usize::read(value)?,
            "primary" => options.primary = usize::read(value)?,
            "reference" => options.reference = Option::read(value)?,
            "weight_floor" => options.weight_floor = f64::read(value)?,
            "augmentation" => options.augmentation = f64::read(value)?,
            "max_iterations" => options.max_iterations = Option::read(value)?,
            "max_evaluations" => options.max_evaluations = Option::read(value)?,
            "history_stride" => options.history_stride = usize::read(value)?,
            "history_limit" => options.history_limit = Option::read(value)?,
            "local_solver" | "local_options" => {}
            _ => unreachable!("checked option name"),
        }
    }
    options.local_solver = super::local_run::solver_from_value(Some(record), "sqp", callbacks)?;
    Ok(options)
}

fn with_vector_problem<R>(
    args: &Args,
    callbacks: &Rc<Callbacks>,
    run: impl FnOnce(&mut VectorProblem<'_, '_>) -> designopt_core::Result<R>,
) -> BridgeResult<R> {
    let vectorized = vectorized(args)?;
    let mut objective = HostMultiObjective {
        callbacks,
        callback: args.callback("objective")?,
        vectorized,
    };
    let mut residuals = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?
        .map(|callback| HostConstraints {
            callback,
            callbacks,
            vectorized,
        });
    let mut source = if let Some(callback) = residuals.as_mut() {
        Some(super::constrained::nonlinear_constraints(args, callback)?)
    } else {
        super::constrained::reject_unused_tolerances(args)?;
        None
    };
    let initial = Array1::read(args.required("initial_point")?)?;
    let mut problem = VectorProblem::new(
        &mut objective,
        bounds(args.required("bounds")?)?,
        initial.view(),
    );
    problem.constraints = source.as_mut();
    problem.evaluation_budget.total = optional(args, "evaluation_budget")?;
    callbacks.finish(run(&mut problem))
}

fn front(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let callbacks = Rc::new(Callbacks::new(context));
    let options = read_options(args.optional("options"), &callbacks)?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let mut observe = |iteration: &ScalarizedParetoIteration| {
        callbacks.observe(progress.expect("supplied callback"), iteration.value())
    };
    let result = with_vector_problem(args, &callbacks, |problem| {
        native::scalarized_pareto_front(problem, &options, progress.map(|_| &mut observe as _))
    })?;
    Ok(result.value())
}

fn epsilon(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let limits = Array1::read(args.required("epsilon")?)?;
    Ok(Value::Object(ObjectCell::new(
        CLASS,
        native::epsilon_constraint_problem(limits.view(), optional(args, "primary")?.unwrap_or(0))?,
    )))
}

fn chebyshev(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let ideal = Array1::read(args.required("ideal")?)?;
    let weights = Array1::read(args.required("weights")?)?;
    Ok(Value::Object(ObjectCell::new(
        CLASS,
        native::chebyshev_problem(
            ideal.view(),
            weights.view(),
            optional(args, "augmentation")?.unwrap_or(1e-4),
        )?,
    )))
}

fn achievement(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let reference = Array1::read(args.required("reference")?)?;
    let weights = Array1::read(args.required("weights")?)?;
    Ok(Value::Object(ObjectCell::new(
        CLASS,
        native::achievement_problem(
            reference.view(),
            weights.view(),
            optional(args, "augmentation")?.unwrap_or(1e-4),
        )?,
    )))
}

fn evaluate_rows(
    problem: &mut PointProblem<'_, '_>,
    points: &Array2<f64>,
) -> designopt_core::Result<(Array1<f64>, Array2<f64>, Array2<f64>)> {
    if points.nrows() == 0
        || points.ncols() != problem.bounds.dimension()
        || points.iter().any(|v| !v.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "points must contain finite transformed design rows with the expected width".into(),
        ));
    }
    let scores = problem.objective.evaluate_rows(points.view())?;
    let rows = problem
        .constraints
        .as_mut()
        .expect("public transformations add residuals")
        .evaluate_rows(points.view())?;
    let inequality = Array2::from_shape_fn((rows.len(), rows[0].inequality.len()), |(i, j)| {
        rows[i].inequality[j]
    });
    let equality = Array2::from_shape_fn((rows.len(), rows[0].equality.len()), |(i, j)| {
        rows[i].equality[j]
    });
    Ok((scores, inequality, equality))
}

fn evaluate(object: &ObjectRef, args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let callbacks = Rc::new(Callbacks::new(context));
    let points = Array2::read(args.required("points")?)?;
    let transform = object.with::<ScalarizedProblem, _>(|t| Ok(t.clone()))?;
    with_vector_problem(args, &callbacks, |problem| {
        transform.with_problem(problem, |local| {
            let (scores, inequality, equality) = evaluate_rows(local, &points)?;
            Ok(Value::Record(vec![
                ("initial_point".into(), local.initial_design.row(0).value()),
                ("lower".into(), local.bounds.lower().value()),
                ("upper".into(), local.bounds.upper().value()),
                ("objective".into(), scores.value()),
                ("inequality".into(), inequality.value()),
                ("equality".into(), equality.value()),
            ]))
        })
    })
}

fn solve_transformed(
    object: &ObjectRef,
    args: &Args,
    context: &mut CallContext,
) -> BridgeResult<Value> {
    let callbacks = Rc::new(Callbacks::new(context));
    let name = args
        .optional("solver")
        .map(Value::as_text)
        .transpose()?
        .unwrap_or("sqp");
    let solver = super::workflow::point_solver(name, args.optional("options"), &callbacks)?;
    let transform = object.with::<ScalarizedProblem, _>(|t| Ok(t.clone()))?;
    let result = with_vector_problem(args, &callbacks, |problem| {
        transform.with_problem(problem, |local| {
            solve(
                local,
                SolverSelection::Native(&solver),
                &WorkflowOptions::default(),
            )
        })
    })?;
    Ok(result.value())
}

pub(super) fn register(registry: &mut Registry) {
    registry.register_class(Class {
        name: CLASS, constructor: None,
        doc: "A validated scalarization. Supply the original objective, initial point and bounds to evaluate or solve it.",
        getters: &[],
        methods: const { &[
            Method {
                name: "evaluate",
                doc: "Evaluate a nonempty matrix of transformed points. Return the transformed initial_point, lower and upper bounds, scalar objective values and both residual matrices. Only points include any auxiliary coordinate.",
                params: const { &[
                    p("objective",K::Callback), p("initial_point",K::RealArray), p("bounds",K::Object), p("points",K::RealArray),
                    k("constraints",K::Any,"None"), k("inequality_tolerances",K::Any,"None"), k("equality_tolerances",K::Any,"None"), k("vectorized",K::Bool,"False"),
                ] },
                run: evaluate,
            },
            Method {
                name: "solve",
                doc: "Solve this scalar problem from the original start. A free auxiliary variable starts at zero. The result and evaluation budget use transformed callback rows.",
                params: const { &[
                    p("objective",K::Callback), p("initial_point",K::RealArray), p("bounds",K::Object),
                    k("solver",K::Text,"sqp"), k("options",K::Any,"None"), k("constraints",K::Any,"None"),
                    k("inequality_tolerances",K::Any,"None"), k("equality_tolerances",K::Any,"None"), k("evaluation_budget",K::Any,"None"), k("vectorized",K::Bool,"False"),
                ] },
                run: solve_transformed,
            },
        ] },
    }).expect("unique ScalarizedProblem class");
    add(
        registry,
        "epsilon_constraint_problem",
        const { &[p("epsilon", K::RealArray), k("primary", K::UInt, "0")] },
        "Return a ScalarizedProblem minimizing the primary objective subject to epsilon limits in column order, omitting the primary column.",
        epsilon,
    );
    add(
        registry,
        "chebyshev_problem",
        const {
            &[
                p("ideal", K::RealArray),
                p("weights", K::RealArray),
                k("augmentation", K::Real, "0.0001"),
            ]
        },
        "Return a ScalarizedProblem bounding positive weighted deviations from the ideal by a free last coordinate.",
        chebyshev,
    );
    add(
        registry,
        "achievement_problem",
        const {
            &[
                p("reference", K::RealArray),
                p("weights", K::RealArray),
                k("augmentation", K::Real, "0.0001"),
            ]
        },
        "Return a ScalarizedProblem dividing deviations from the reference by positive weights and bounding them by a free last coordinate.",
        achievement,
    );
    add(
        registry,
        "scalarized_pareto_front",
        const {
            &[
                p("objective", K::Callback),
                p("initial_point", K::RealArray),
                p("bounds", K::Object),
                k("options", K::Any, "None"),
                k("constraints", K::Any, "None"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("evaluation_budget", K::Any, "None"),
                k("progress", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
            ]
        },
        "Build a payoff table and a tradeoff grid using options.method and options.local_solver. Return a nondominated archive with every local result. Model rows inside transformed constraints count against the budget. Vectorized callbacks take a matrix of design rows.",
        front,
    );
}
