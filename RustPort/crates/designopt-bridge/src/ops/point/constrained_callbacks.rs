//! Constrained callback protocols with copied data and native counted scope services.

use super::support::*;
use crate::{
    Args, BridgeError, BridgeResult, CallContext, CallScope, CallbackCell, CallbackRef, Class,
    Getter, HostCallback, HostFailure, Method, ObjectCell, ObjectRef, Operation, ParamKind as K,
    Registry, ScopeServices, Value,
};
use designopt_point::constrained::*;
use designopt_point::differentiation::{Hessian, ObjectiveHessian};
use designopt_point::programming::*;
use designopt_point::{Gradient, Objective, ObjectiveGradient, PointBounds};
use ndarray::{Array1, Array2, ArrayView1};

option_record!(MmaSubproblemOptions, "MMA subproblem" { artificial_linear_cost,
    artificial_quadratic_cost, tolerance, max_iterations });
value_record!(MmaSubproblemResult {
    point,
    artificial_variables,
    objective_value,
    success,
    message,
    iterations,
    residual_norm,
    barrier_parameter,
    multipliers
});

/// Reject unknown or method-inapplicable hooks before any objective or constraint work.
pub(super) fn validate(method: &str, value: Option<&Value>) -> BridgeResult<()> {
    let Some(value) = value else {
        return Ok(());
    };
    for (name, value) in value.as_record()? {
        if matches!(value, Value::None) {
            continue;
        }
        let used = match name.as_str() {
            "gradient" | "jacobian" | "convergence" | "convergence_tolerance" => {
                method != "feasible_start"
            }
            "hessian" | "hessian_model" | "quadratic_solver" | "line_search" => {
                method == "sequential_quadratic_programming"
            }
            "linear_solver" | "move_limits" => method == "sequential_linear_programming",
            "inner_optimizer" => matches!(
                method,
                "penalty"
                    | "log_barrier"
                    | "inverse_barrier"
                    | "augmented_lagrangian"
                    | "feasible_start"
            ),
            "penalty_update" => matches!(method, "penalty" | "log_barrier" | "inverse_barrier"),
            "mma_solver" => method == "moving_asymptotes",
            _ => {
                return Err(BridgeError::invalid(format!(
                    "unknown constrained callback control: {name}"
                )));
            }
        };
        if !used {
            return Err(BridgeError::invalid(format!(
                "callback {name} is not used by method {method}"
            )));
        }
    }
    Ok(())
}

/// Borrow the counted physical residual channel during a constraint-Jacobian callback only.
struct ResidualServices<'a> {
    constraints: &'a mut dyn ConstraintCallback,
    bounds: &'a PointBounds,
    failure: Option<designopt_core::DesignOptError>,
}
impl ScopeServices for ResidualServices<'_> {
    /// `point.constraints` accepts a finite feasible rank-one vector and returns ConstraintResiduals.
    fn request(&mut self, service: &str, args: &Value) -> BridgeResult<Value> {
        if service != "point.constraints" {
            return Err(BridgeError::invalid(format!(
                "unknown point residual service: {service}"
            )));
        }
        if self.failure.is_some() {
            return Ok(Value::None);
        }
        let point = Array1::read(args)?;
        if !self.bounds.contains(point.view()) {
            return Err(BridgeError::invalid(
                "counted residual probes must be finite box-feasible vectors",
            ));
        }
        match self.constraints.evaluate(point.view()) {
            Ok(values) => Ok(values.value()),
            Err(error) => {
                self.failure = Some(error);
                Ok(Value::None)
            }
        }
    }
}

/// Load one optional callback field without treating explicit None as an available hook.
fn callback(value: Option<&Value>, name: &str) -> BridgeResult<Option<CallbackRef>> {
    value
        .map(|value| value.field(name))
        .transpose()?
        .flatten()
        .filter(|value| !matches!(value, Value::None))
        .map(|value| value.as_callback().cloned())
        .transpose()
}

/// Keep all owner-thread callbacks alive during one synchronous native constrained call.
/// Every probe uses the native scalar or residual channel supplied to that callback.
pub(super) fn with_callbacks<T>(
    value: Option<&Value>,
    domain: &PointBounds,
    callbacks: &Callbacks,
    run: impl FnOnce(&mut ConstrainedCallbacks<'_>) -> designopt_core::Result<T>,
) -> designopt_core::Result<T> {
    let loaded = (|| -> BridgeResult<_> {
        if let Some(value) = value {
            Args::options(
                value,
                "constrained callback control",
                &[
                    "gradient",
                    "jacobian",
                    "hessian",
                    "hessian_model",
                    "linear_solver",
                    "quadratic_solver",
                    "line_search",
                    "move_limits",
                    "convergence",
                    "convergence_tolerance",
                    "inner_optimizer",
                    "penalty_update",
                    "mma_solver",
                ],
            )?;
        }
        let get = |name| callback(value, name);
        let model = value
            .map(|value| value.field("hessian_model"))
            .transpose()?
            .flatten()
            .filter(|value| !matches!(value, Value::None));
        let model = match model
            .map(Value::as_text)
            .transpose()?
            .unwrap_or("lagrangian")
        {
            "lagrangian" => ConstrainedHessianModel::Lagrangian,
            "objective" => ConstrainedHessianModel::Objective,
            _ => {
                return Err(BridgeError::invalid(
                    "hessian_model must be lagrangian or objective",
                ));
            }
        };
        let tolerance = value
            .map(|value| value.field("convergence_tolerance"))
            .transpose()?
            .flatten()
            .map(Option::<f64>::read)
            .transpose()?
            .flatten();
        Ok((
            get("gradient")?,
            get("jacobian")?,
            get("hessian")?,
            get("linear_solver")?,
            get("quadratic_solver")?,
            get("line_search")?,
            get("move_limits")?,
            get("convergence")?,
            get("inner_optimizer")?,
            get("penalty_update")?,
            get("mma_solver")?,
            model,
            tolerance,
        ))
    })();
    let (
        gradient,
        jacobian,
        hessian,
        linear,
        quadratic,
        line,
        moves,
        convergence,
        inner,
        penalty,
        mma,
        hessian_model,
        convergence_tolerance,
    ) = match loaded {
        Ok(value) => value,
        Err(error) => return callbacks.fail(error),
    };
    let mut derivative = ObjectiveGradient::new(
        |objective: &mut dyn Objective, point: ArrayView1<'_, f64>| {
            super::support::derivative::<Array1<f64>>(
                callbacks,
                gradient.as_ref().expect("supplied gradient"),
                objective,
                point,
                domain,
            )
        },
    );
    let mut second = ObjectiveHessian::new(
        |objective: &mut dyn Objective, point: ArrayView1<'_, f64>| {
            super::support::derivative::<Array2<f64>>(
                callbacks,
                hessian.as_ref().expect("supplied Hessian"),
                objective,
                point,
                domain,
            )
        },
    );
    let mut constraint_derivative = ContextConstraintJacobian::new(
        |constraints: &mut dyn ConstraintCallback, point: ArrayView1<'_, f64>| {
            let mut services = ResidualServices {
                constraints,
                bounds: domain,
                failure: None,
            };
            let output = callbacks.call::<Value>(
                jacobian.as_ref().expect("supplied Jacobian"),
                vec![point.value()],
                Some(&mut services),
            )?;
            if let Some(error) = services.failure {
                return Err(error);
            }
            let (inequality, equality) = match <(Array2<f64>, Array2<f64>)>::read(&output) {
                Ok(value) => value,
                Err(error) => return callbacks.fail(error),
            };
            Ok(ConstraintJacobians {
                inequality,
                equality,
            })
        },
    );
    let mut linear_solver = |program: &LinearProgram, options: &SimplexOptions| {
        callbacks.call::<ProgramResult>(
            linear.as_ref().expect("supplied linear solver"),
            vec![program.value(), options.value()],
            None,
        )
    };
    let mut quadratic_solver =
        |program: &QuadraticProgram, point: ArrayView1<'_, f64>, options: &ActiveSetOptions| {
            callbacks.call::<ProgramResult>(
                quadratic.as_ref().expect("supplied quadratic solver"),
                vec![program.value(), point.value(), options.value()],
                None,
            )
        };
    let mut line_search = |objective: &mut dyn Objective,
                           point: ArrayView1<'_, f64>,
                           direction: ArrayView1<'_, f64>,
                           maximum: f64| {
        super::line_search::custom(
            callbacks,
            line.as_ref().expect("supplied line search"),
            objective,
            point,
            direction,
            maximum,
            domain,
        )
    };
    let mut move_limits = |point: ArrayView1<'_, f64>, allowance: f64, domain: &PointBounds| {
        let value = callbacks.call::<Value>(
            moves.as_ref().expect("supplied move limits"),
            vec![point.value(), allowance.value(), domain.value()],
            None,
        )?;
        match bounds(&value).and_then(|bounds| Ok(bounds.finite_box()?)) {
            Ok(bounds) => Ok(bounds),
            Err(error) => callbacks.fail(error),
        }
    };
    let mut stop =
        |old: f64, new: f64, residuals: &ConstraintResiduals, iteration: usize, tolerance: f64| {
            callbacks
                .call::<bool>(
                    convergence.as_ref().expect("supplied convergence"),
                    vec![
                        old.value(),
                        new.value(),
                        residuals.value(),
                        iteration.value(),
                        tolerance.value(),
                    ],
                    None,
                )
                .unwrap_or(true)
        };
    let mut inner_optimizer = |objective: &mut dyn Objective,
                               point: ArrayView1<'_, f64>,
                               bounds: &PointBounds,
                               budget: Option<usize>| {
        let mut services = ScalarServices {
            objective,
            bounds,
            successful: 0,
            failure: None,
        };
        let output = callbacks.call::<Value>(
            inner.as_ref().expect("supplied inner optimizer"),
            vec![point.value(), bounds.value(), budget.value()],
            Some(&mut services),
        )?;
        if let Some(error) = services.failure {
            return Err(error);
        }
        match CustomInnerResult::read(&output) {
            Ok(value) => Ok(value),
            Err(error) => callbacks.fail(error),
        }
    };
    let mut penalty_update = |initial: f64, current: f64, iteration: usize| {
        callbacks.call::<f64>(
            penalty.as_ref().expect("supplied penalty update"),
            vec![initial.value(), current.value(), iteration.value()],
            None,
        )
    };
    let mut mma_solver = |context: &MmaSubproblemContext| {
        invoke_mma(
            callbacks,
            mma.as_ref().expect("supplied MMA solver"),
            context,
        )
    };
    let mut hooks = ConstrainedCallbacks {
        gradient: gradient
            .as_ref()
            .map(|_| &mut derivative as &mut dyn Gradient),
        jacobian: jacobian
            .as_ref()
            .map(|_| &mut constraint_derivative as &mut dyn ConstraintJacobian),
        hessian: hessian.as_ref().map(|_| &mut second as &mut dyn Hessian),
        hessian_model,
        linear_solver: linear
            .as_ref()
            .map(|_| &mut linear_solver as &mut dyn LinearSubproblemSolver),
        quadratic_solver: quadratic
            .as_ref()
            .map(|_| &mut quadratic_solver as &mut dyn QuadraticSubproblemSolver),
        line_search: line
            .as_ref()
            .map(|_| &mut line_search as &mut dyn designopt_point::line_search::LineSearch),
        move_limits: moves
            .as_ref()
            .map(|_| &mut move_limits as &mut MoveLimitCallback<'_>),
        convergence: convergence
            .as_ref()
            .map(|_| &mut stop as &mut ConstraintConvergenceCallback<'_>),
        convergence_tolerance,
        inner_optimizer: inner
            .as_ref()
            .map(|_| &mut inner_optimizer as &mut dyn ConstrainedInnerOptimizer),
        penalty_update: penalty
            .as_ref()
            .map(|_| &mut penalty_update as &mut PenaltyFactorCallback<'_>),
        mma_solver: mma
            .as_ref()
            .map(|_| &mut mma_solver as &mut dyn MmaSubproblemSolver),
    };
    run(&mut hooks)
}

/// Own a native MMA model callback. Its copied context can outlive the solver invocation safely.
struct MmaFunction {
    context: MmaSubproblemContext,
    constraints: bool,
}
impl HostCallback for MmaFunction {
    /// Accept one variable vector or sample-major matrix and return native objective or constraint rows.
    fn call(&self, args: &Value, _: &mut CallScope<'_>) -> Result<Value, HostFailure> {
        let result = (|| -> BridgeResult<Value> {
            let list = args.as_list()?;
            if list.len() != 1 {
                return Err(BridgeError::invalid(
                    "MMA model callback requires one variable array",
                ));
            }
            mma_evaluate(&self.context, &list[0], self.constraints)
        })();
        result.map_err(|error| HostFailure::new(error.message))
    }
    /// Report owner-thread execution. No callback is sent to a worker thread.
    fn thread_safe(&self) -> bool {
        false
    }
}

/// Invoke opaque native callback Values through the frozen scope-request ABI.
struct NativeCallbackServices {
    context: MmaSubproblemContext,
    objective: CallbackRef,
    constraints: CallbackRef,
}
impl ScopeServices for NativeCallbackServices {
    /// `bridge.callback` accepts `{callback: CALLBACK, arguments: LIST}` and returns the native callback output.
    fn request(&mut self, service: &str, args: &Value) -> BridgeResult<Value> {
        if service != "bridge.callback" {
            return Err(BridgeError::invalid(format!(
                "unknown native callback service: {service}"
            )));
        }
        Args::options(
            args,
            "native callback service field",
            &["callback", "arguments"],
        )?;
        let callback = field(args, "callback")?.as_callback()?;
        callback.check_thread()?;
        let arguments = field(args, "arguments")?.as_list()?;
        if arguments.len() != 1 {
            return Err(BridgeError::invalid(
                "MMA model callback requires one variable array",
            ));
        }
        if std::sync::Arc::ptr_eq(callback, &self.objective) {
            mma_evaluate(&self.context, &arguments[0], false)
        } else if std::sync::Arc::ptr_eq(callback, &self.constraints) {
            mma_evaluate(&self.context, &arguments[0], true)
        } else {
            Err(BridgeError::invalid(
                "callback is not available in this MMA solver scope",
            ))
        }
    }
}

/// Evaluate native MMA callbacks over vectors or matrix rows without changing their pole-interior domain.
fn mma_evaluate(
    context: &MmaSubproblemContext,
    variables: &Value,
    constraints: bool,
) -> BridgeResult<Value> {
    let (shape, _) = variables.as_real_array()?;
    let rows = if shape.len() == 1 {
        let vector = Array1::read(variables)?;
        Array2::from_shape_vec((1, vector.len()), vector.to_vec())
            .map_err(|error| BridgeError::invalid(error.to_string()))?
    } else {
        Array2::read(variables)?
    };
    if constraints {
        let width = context.constraints(context.initial_point.view())?.len();
        let mut result = Array2::zeros((rows.nrows(), width));
        for (index, row) in rows.rows().into_iter().enumerate() {
            result.row_mut(index).assign(&context.constraints(row)?);
        }
        Ok(result.value())
    } else {
        let values: designopt_core::Result<Vec<f64>> = rows
            .rows()
            .into_iter()
            .map(|row| context.objective(row))
            .collect();
        Ok(Array1::from_vec(values?).value())
    }
}

/// Call the exact four-argument solver protocol: objective, initial variables, bounds, constraints.
/// Require `(variables, success)` with success Boolean or None. Native code validates selection bounds.
fn invoke_mma(
    callbacks: &Callbacks,
    callback: &CallbackRef,
    context: &MmaSubproblemContext,
) -> designopt_core::Result<MmaSubproblemSelection> {
    let objective = CallbackCell::new(MmaFunction {
        context: context.clone(),
        constraints: false,
    });
    let constraints = CallbackCell::new(MmaFunction {
        context: context.clone(),
        constraints: true,
    });
    let bounds = PointBounds::new(context.bounds.lower.clone(), context.bounds.upper.clone())?;
    let mut services = NativeCallbackServices {
        context: context.clone(),
        objective: objective.clone(),
        constraints: constraints.clone(),
    };
    let (variables, success) = callbacks.call::<(Array1<f64>, Option<bool>)>(
        callback,
        vec![
            Value::Callback(objective),
            context.initial_point.value(),
            bounds.value(),
            Value::Callback(constraints),
        ],
        Some(&mut services),
    )?;
    Ok(MmaSubproblemSelection { variables, success })
}

/// Own finite reciprocal model coefficients and validate native pole separation and dimensions.
fn mma_new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let bounds = design_box(args.required("bounds")?)?;
    let problem = MmaSubproblem {
        initial_point: Array1::read(args.required("initial_point")?)?,
        positive_coefficients: Array2::read(args.required("positive_coefficients")?)?,
        negative_coefficients: Array2::read(args.required("negative_coefficients")?)?,
        constants: Array1::read(args.required("constants")?)?,
        lower_asymptote: Array1::read(args.required("lower_asymptote")?)?,
        upper_asymptote: Array1::read(args.required("upper_asymptote")?)?,
        equality_initial_values: optional::<Array1<f64>>(args, "equality_initial_values")?
            .unwrap_or_else(|| Array1::zeros(0)),
        equality_gradients: optional::<Array2<f64>>(args, "equality_gradients")?
            .unwrap_or_else(|| Array2::zeros((0, bounds.dimension()))),
        bounds,
    };
    problem.validate()?;
    Ok(Value::Object(ObjectCell::new("MmaSubproblem", problem)))
}
object_getter!(mma_initial, MmaSubproblem, initial_point);
object_getter!(mma_positive, MmaSubproblem, positive_coefficients);
object_getter!(mma_negative, MmaSubproblem, negative_coefficients);
object_getter!(mma_constants, MmaSubproblem, constants);
object_getter!(mma_lower, MmaSubproblem, lower_asymptote);
object_getter!(mma_upper, MmaSubproblem, upper_asymptote);
object_getter!(mma_equality, MmaSubproblem, equality_initial_values);
object_getter!(mma_jacobian, MmaSubproblem, equality_gradients);
object_getter!(mma_bounds, MmaSubproblem, bounds);

/// Evaluate copied MMA context objective rows using the exact native model.
fn context_objective(object: &ObjectRef, args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<MmaSubproblemContext, _>(|context| {
        mma_evaluate(context, args.required("variables")?, false)
    })
}
/// Evaluate copied MMA context constraint rows using the exact native model.
fn context_constraints(
    object: &ObjectRef,
    args: &Args,
    _: &mut CallContext,
) -> BridgeResult<Value> {
    object.with::<MmaSubproblemContext, _>(|context| {
        mma_evaluate(context, args.required("variables")?, true)
    })
}
/// Solve a native reciprocal subproblem with optional four-argument custom selection.
fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let problem = args.object("problem")?;
    let settings = options::<MmaSubproblemOptions>(args)?;
    let solver = args
        .optional("solver")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let mut custom = |context: &MmaSubproblemContext| {
        invoke_mma(&callbacks, solver.expect("supplied solver"), context)
    };
    problem.with::<MmaSubproblem, _>(|problem| {
        Ok(callbacks
            .finish(mma_subproblem(
                problem,
                &settings,
                solver.map(|_| &mut custom as &mut dyn MmaSubproblemSolver),
            ))?
            .value())
    })
}

/// Register reciprocal coefficient inputs, factory-only owned contexts, and the native subproblem solve.
pub(super) fn register(registry: &mut Registry) {
    registry.register_class(Class { name: "MmaSubproblem", doc: "Finite reciprocal coefficients. Row zero is objective; other rows are inequalities. Fixed coordinates must be removed.",
        constructor: Some(Operation { name: "MmaSubproblem", family: "point", doc: "Own coefficients, strict finite move bounds, poles, and optional affine equalities.",
            params: const { &[p("initial_point", K::RealArray), p("positive_coefficients", K::RealArray), p("negative_coefficients", K::RealArray), p("constants", K::RealArray), p("lower_asymptote", K::RealArray), p("upper_asymptote", K::RealArray), p("bounds", K::Object), k("equality_initial_values", K::Any, "None"), k("equality_gradients", K::Any, "None")] }, run: mma_new }), methods: &[], getters: &[
            Getter { name: "initial_point", doc: "Copied matching point.", get: mma_initial }, Getter { name: "positive_coefficients", doc: "Copied positive coefficients.", get: mma_positive },
            Getter { name: "negative_coefficients", doc: "Copied negative coefficients.", get: mma_negative }, Getter { name: "constants", doc: "Copied constants.", get: mma_constants },
            Getter { name: "lower_asymptote", doc: "Copied lower poles.", get: mma_lower }, Getter { name: "upper_asymptote", doc: "Copied upper poles.", get: mma_upper },
            Getter { name: "equality_initial_values", doc: "Copied equality values.", get: mma_equality }, Getter { name: "equality_gradients", doc: "Copied equality gradients.", get: mma_jacobian },
            Getter { name: "bounds", doc: "Independent finite move box.", get: mma_bounds },
        ] }).expect("unique MmaSubproblem");
    registry
        .register_class(Class {
            name: "MmaSubproblemContext",
            doc: "Owned native artificial-variable model context. No public constructor.",
            constructor: None,
            getters: &[],
            methods: const {
                &[
                    Method {
                        name: "objective",
                        doc: "Return native objective scalars for variable vectors or rows.",
                        params: const { &[p("variables", K::RealArray)] },
                        run: context_objective,
                    },
                    Method {
                        name: "constraints",
                        doc: "Return native approximation-minus-artificial-variable residual rows.",
                        params: const { &[p("variables", K::RealArray)] },
                        run: context_constraints,
                    },
                ]
            },
        })
        .expect("unique MmaSubproblemContext");
    add(
        registry,
        "mma_subproblem",
        const {
            &[
                p("problem", K::Object),
                k("options", K::Any, "None"),
                k("solver", K::Any, "None"),
            ]
        },
        "Solve the native reciprocal artificial-variable model. Custom solver receives (objective_callback, initial_variables, PointBounds, constraints_callback), returning [variables, Bool|None]. Invoke opaque native callbacks with scope service bridge.callback({callback: CALLBACK, arguments: LIST}). Keep unavailable custom iteration/KKT evidence as None.",
        solve,
    );
}
