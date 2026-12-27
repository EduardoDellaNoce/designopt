//! Dense native linear and convex quadratic programs with independent numerical certificates.

use super::support::*;
use crate::{
    Args, BridgeError, BridgeResult, CallContext, Class, Getter, ObjectCell, Operation,
    ParamKind as K, Registry, Value,
};
use designopt_point::programming::*;
use ndarray::{Array1, Array2};

evidence_record!(SimplexBasis);
read_record!(SimplexBasis {
    columns,
    at_upper,
    inequality_count
});
option_record!(SimplexOptions, "simplex" { warm_start, pivot_rule, max_iterations, feasibility_tolerance, optimality_tolerance, retain_history,
    retain_tableau, history_limit });
option_record!(ActiveSetOptions, "active-set" { max_iterations, feasibility_max_iterations,
    feasibility_tolerance, optimality_tolerance, rank_tolerance, tangent_basis, retain_history,
    lagrange_tolerance });
named_enum!(TangentBasis { "gram-schmidt" => GramSchmidt, "householder" => Householder });
evidence_record!(InfeasibilityCandidate);
read_record!(InfeasibilityCandidate {
    separation,
    inequality_multipliers,
    equality_multipliers,
    contradiction,
    stationarity_residual
});
value_record!(SimplexOptions {
    warm_start,
    max_iterations,
    pivot_rule,
    feasibility_tolerance,
    optimality_tolerance,
    retain_history,
    retain_tableau,
    history_limit
});
value_record!(ActiveSetOptions {
    max_iterations,
    feasibility_max_iterations,
    feasibility_tolerance,
    optimality_tolerance,
    rank_tolerance,
    tangent_basis,
    lagrange_tolerance,
    retain_history
});
evidence_record!(LinearConstraints);
evidence_record!(KktEvidence);
read_record!(KktEvidence {
    primal_residual,
    stationarity_residual,
    dual_residual,
    complementarity_residual,
    dual_lower_bound,
    duality_gap
});
option_record!(QuadraticInteriorPointOptions, "interior-point" { max_iterations, tolerance, step_fraction, history_stride, history_limit, retain_history, print_progress });
option_record!(AdmmOptions, "admm" { max_iterations, rho, adaptive_rho, sigma, relaxation, absolute_tolerance, relative_tolerance, polish, tolerance, retain_history, history_stride, history_limit, print_progress });
read_record!(QuadraticInteriorPointIteration {
    primal_residual,
    dual_residual,
    tau,
    kappa,
    complementarity,
    centering,
    step_length,
    subproblems,
    elapsed_seconds
});
read_record!(AdmmIteration {
    rho,
    primal_residual,
    dual_residual,
    primal_limit,
    dual_limit,
    subproblems,
    elapsed_seconds
});
read_record!(QuadraticOptimalityCertificate {
    primal_feasible,
    minimum_change_bound,
    duality_gap,
    dual_lower_bound,
    certified
});
evidence_record!(QuadraticOptimalityCertificate);
evidence_record!(ProgramIteration);
impl FromValue for ProgramIteration {
    /// Read the listed keys of a host pivot record exactly as `read_record!` does.
    ///
    /// `tableau` is optional: an omitted key or None gives `None`, and a real matrix is kept unchanged,
    /// so a forwarded native record keeps its tableau. Native code does not interpret a host tableau.
    fn read(value: &Value) -> BridgeResult<Self> {
        Ok(Self {
            interior_point: value
                .field("interior_point")?
                .map(FromValue::read)
                .transpose()?
                .flatten(),
            admm: value
                .field("admm")?
                .map(FromValue::read)
                .transpose()?
                .flatten(),
            iteration: FromValue::read(field(value, "iteration")?)?,
            phase: FromValue::read(field(value, "phase")?)?,
            point: FromValue::read(field(value, "point")?)?,
            objective_value: FromValue::read(field(value, "objective_value")?)?,
            active_inequalities: FromValue::read(field(value, "active_inequalities")?)?,
            basis: FromValue::read(field(value, "basis")?)?,
            at_upper: value
                .field("at_upper")?
                .map(FromValue::read)
                .transpose()?
                .flatten(),
            step_size: FromValue::read(field(value, "step_size")?)?,
            tableau: value
                .field("tableau")?
                .map(FromValue::read)
                .transpose()?
                .flatten(),
        })
    }
}
evidence_record!(InfeasibilityCertificate);
read_record!(InfeasibilityCertificate {
    inequality_multipliers,
    equality_multipliers,
    contradiction
});
impl FromValue for ProgramResult {
    /// Read the listed keys of a host program result exactly as `read_record!` does.
    ///
    /// `infeasibility_candidates` is optional: an omitted key gives an empty list, and a list of
    /// `InfeasibilityCandidate` records is kept unchanged, so a forwarded native result keeps its
    /// Phase-I candidates. Native code does not interpret host candidates.
    fn read(value: &Value) -> BridgeResult<Self> {
        Ok(Self {
            point: FromValue::read(field(value, "point")?)?,
            basis: value
                .field("basis")?
                .map(FromValue::read)
                .transpose()?
                .flatten(),
            tableau: value
                .field("tableau")?
                .map(FromValue::read)
                .transpose()?
                .flatten(),
            initial_point: FromValue::read(field(value, "initial_point")?)?,
            preparation_result: FromValue::read(field(value, "preparation_result")?)?,
            preparation_program: FromValue::read(field(value, "preparation_program")?)?,
            objective_value: FromValue::read(field(value, "objective_value")?)?,
            status: FromValue::read(field(value, "status")?)?,
            success: FromValue::read(field(value, "success")?)?,
            feasible: FromValue::read(field(value, "feasible")?)?,
            message: FromValue::read(field(value, "message")?)?,
            n_iterations: FromValue::read(field(value, "n_iterations")?)?,
            phase_one_iterations: FromValue::read(field(value, "phase_one_iterations")?)?,
            phase_one_objective: FromValue::read(field(value, "phase_one_objective")?)?,
            inequality_multipliers: FromValue::read(field(value, "inequality_multipliers")?)?,
            equality_multipliers: FromValue::read(field(value, "equality_multipliers")?)?,
            lower_bound_multipliers: FromValue::read(field(value, "lower_bound_multipliers")?)?,
            upper_bound_multipliers: FromValue::read(field(value, "upper_bound_multipliers")?)?,
            active_inequalities: FromValue::read(field(value, "active_inequalities")?)?,
            evidence: FromValue::read(field(value, "evidence")?)?,
            subproblems: value
                .field("subproblems")?
                .map(usize::read)
                .transpose()?
                .unwrap_or_default(),
            primal_residual: value
                .field("primal_residual")?
                .map(FromValue::read)
                .transpose()?
                .flatten(),
            dual_residual: value
                .field("dual_residual")?
                .map(FromValue::read)
                .transpose()?
                .flatten(),
            dual_infeasibility_ray: value
                .field("dual_infeasibility_ray")?
                .map(FromValue::read)
                .transpose()?
                .flatten(),
            optimality_certificate: value
                .field("optimality_certificate")?
                .map(FromValue::read)
                .transpose()?
                .flatten(),
            unbounded_ray: FromValue::read(field(value, "unbounded_ray")?)?,
            infeasibility_certificate: FromValue::read(field(value, "infeasibility_certificate")?)?,
            minimum_scaled_eigenvalue: FromValue::read(field(value, "minimum_scaled_eigenvalue")?)?,
            elapsed_seconds: FromValue::read(field(value, "elapsed_seconds")?)?,
            history: FromValue::read(field(value, "history")?)?,
            infeasibility_candidates: value
                .field("infeasibility_candidates")?
                .map(FromValue::read)
                .transpose()?
                .unwrap_or_default(),
        })
    }
}

impl ToValue for PivotRule {
    fn value(&self) -> Value {
        match self {
            Self::Dantzig => "dantzig".value(),
            Self::Bland => "bland".value(),
        }
    }
}
impl FromValue for PivotRule {
    fn read(value: &Value) -> BridgeResult<Self> {
        match designopt_core::choice!(value.as_text()?, ["dantzig", "bland"]) {
            Some("dantzig") => Ok(Self::Dantzig),
            Some("bland") => Ok(Self::Bland),
            _ => Err(BridgeError::invalid(
                "pivot_rule must be 'dantzig' or 'bland'",
            )),
        }
    }
}
impl ToValue for LinearProgram {
    fn value(&self) -> Value {
        Value::Object(ObjectCell::new("LinearProgram", self.clone()))
    }
}
impl FromValue for LinearProgram {
    fn read(value: &Value) -> BridgeResult<Self> {
        value
            .as_object()?
            .with::<Self, _>(|state| Ok(state.clone()))
    }
}
impl ToValue for QuadraticProgram {
    fn value(&self) -> Value {
        Value::Object(ObjectCell::new("QuadraticProgram", self.clone()))
    }
}
impl FromValue for QuadraticProgram {
    fn read(value: &Value) -> BridgeResult<Self> {
        value
            .as_object()?
            .with::<Self, _>(|state| Ok(state.clone()))
    }
}
impl ToValue for ProgramResult {
    /// Keep every supplied native certificate and recursive preparation result. Alias status as solver_status.
    fn value(&self) -> Value {
        let mut record = vec![];
        macro_rules! fields { ($($field:ident),*) => {$(record.push((stringify!($field).into(), self.$field.value()));)*}; }
        fields!(
            point,
            initial_point,
            preparation_program,
            preparation_result,
            basis,
            tableau,
            objective_value,
            status,
            success,
            feasible,
            message,
            n_iterations,
            phase_one_iterations,
            phase_one_objective,
            inequality_multipliers,
            equality_multipliers,
            lower_bound_multipliers,
            upper_bound_multipliers,
            active_inequalities,
            evidence,
            subproblems,
            primal_residual,
            dual_residual,
            dual_infeasibility_ray,
            optimality_certificate,
            unbounded_ray,
            infeasibility_certificate,
            infeasibility_candidates,
            minimum_scaled_eigenvalue,
            elapsed_seconds,
            history
        );
        record.push(("solver_status".into(), self.status.value()));
        Value::Record(record)
    }
}

/// Read optional finite affine rows. Empty families retain dimension-correct native matrices.
pub(super) fn constraints(
    value: Option<&Value>,
    dimension: usize,
) -> BridgeResult<LinearConstraints> {
    let mut result = LinearConstraints::empty(dimension);
    if let Some(value) = value {
        for (name, value) in Args::options(
            value,
            "affine constraint field",
            &[
                "inequality_matrix",
                "inequality_rhs",
                "equality_matrix",
                "equality_rhs",
            ],
        )? {
            match name.as_str() {
                "inequality_matrix" => result.inequality_matrix = Array2::read(value)?,
                "inequality_rhs" => result.inequality_rhs = Array1::read(value)?,
                "equality_matrix" => result.equality_matrix = Array2::read(value)?,
                "equality_rhs" => result.equality_rhs = Array1::read(value)?,
                _ => unreachable!("validated affine field"),
            }
        }
    }
    result.validate(dimension)?;
    Ok(result)
}

/// Own finite linear coefficients, outward-infinite bounds, and optional finite affine constraints.
fn linear_new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let linear = Array1::read(args.required("linear")?)?;
    let constraints = constraints(args.optional("constraints"), linear.len())?;
    let mut program = LinearProgram::new(
        linear,
        ProgramBounds::new(
            Array1::read(args.required("lower")?)?,
            Array1::read(args.required("upper")?)?,
        )?,
    )?;
    program.constraints = constraints;
    program.constant = optional::<f64>(args, "constant")?.unwrap_or(0.0);
    program.integer_variables = optional(args, "integer_variables")?.unwrap_or_default();
    program.validate()?;
    Ok(program.value())
}
/// Own a finite quadratic objective with native coefficient and convexity validation.
fn quadratic_new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let linear = Array1::read(args.required("linear")?)?;
    let constraints = constraints(args.optional("constraints"), linear.len())?;
    let mut program = QuadraticProgram::new(
        Array2::read(args.required("quadratic")?)?,
        linear,
        ProgramBounds::new(
            Array1::read(args.required("lower")?)?,
            Array1::read(args.required("upper")?)?,
        )?,
    )?;
    program.constraints = constraints;
    program.constant = optional::<f64>(args, "constant")?.unwrap_or(0.0);
    program.validate()?;
    Ok(program.value())
}

object_getter!(linear_coefficients, LinearProgram, linear);
object_getter!(linear_lower, LinearProgram, bounds.lower);
object_getter!(linear_upper, LinearProgram, bounds.upper);
object_getter!(linear_constant, LinearProgram, constant);
object_getter!(linear_constraints, LinearProgram, constraints);
object_getter!(linear_integers, LinearProgram, integer_variables);
object_getter!(quadratic_coefficients, QuadraticProgram, quadratic);
object_getter!(quadratic_linear, QuadraticProgram, linear);
object_getter!(quadratic_lower, QuadraticProgram, bounds.lower);
object_getter!(quadratic_upper, QuadraticProgram, bounds.upper);
object_getter!(quadratic_constant, QuadraticProgram, constant);
object_getter!(quadratic_constraints, QuadraticProgram, constraints);

/// Select simplex or solve the linear model with zero curvature.
fn linear_solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let program = LinearProgram::read(args.required("program")?)?;
    let method = optional::<String>(args, "method")?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let mut observer = |step: &ProgramIteration| {
        progress.is_some_and(|host| callbacks.observe(host, step.value()))
    };
    let result = match designopt_core::choice!(
        method.as_deref().unwrap_or("simplex"),
        ["simplex", "interior-point"]
    ) {
        Some("simplex") if progress.is_some() => {
            return Err(BridgeError::invalid(
                "linear program progress requires method='interior-point'",
            ));
        }
        Some("simplex") => solve_linear_program(&program, &options::<SimplexOptions>(args)?),
        Some("interior-point") => solve_linear_interior_point_with_progress(
            &program,
            &options::<QuadraticInteriorPointOptions>(args)?,
            &mut observer,
        ),
        _ => {
            return Err(BridgeError::invalid(
                "method must be simplex or interior-point",
            ));
        }
    };
    Ok(callbacks.finish(result)?.value())
}
/// Select a convex program solver and return the evidence in original units.
fn quadratic_solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let program = QuadraticProgram::read(args.required("program")?)?;
    let initial = Array1::read(args.required("initial_point")?)?;
    let method = optional::<String>(args, "method")?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let callbacks = Callbacks::new(context);
    let mut observer = |step: &ProgramIteration| {
        progress.is_some_and(|host| callbacks.observe(host, step.value()))
    };
    let result = match designopt_core::choice!(
        method.as_deref().unwrap_or("active-set"),
        ["active-set", "interior-point", "admm"]
    ) {
        Some("active-set") => solve_quadratic_program_with_progress(
            &program,
            initial.view(),
            &options::<ActiveSetOptions>(args)?,
            &mut observer,
        ),
        Some("interior-point") => solve_quadratic_program_with_progress(
            &program,
            initial.view(),
            &options::<QuadraticInteriorPointOptions>(args)?,
            &mut observer,
        ),
        Some("admm") => solve_quadratic_program_with_progress(
            &program,
            initial.view(),
            &options::<AdmmOptions>(args)?,
            &mut observer,
        ),
        _ => {
            return Err(BridgeError::invalid(
                "method must be active-set, interior-point or admm",
            ));
        }
    };
    Ok(callbacks.finish(result)?.value())
}

/// Evaluate the native parameterized Ackley function on finite sample-major rows.
fn ackley(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    use designopt_point::benchmarks::{AckleyParameters, ackley_with_parameters};
    let points = Array2::read(args.required("points")?)?;
    let mut settings = AckleyParameters::default();
    if let Some(value) = optional(args, "a")? {
        settings.a = value;
    }
    if let Some(value) = optional(args, "b")? {
        settings.b = value;
    }
    if let Some(value) = optional(args, "c")? {
        settings.c = value;
    }
    Ok(ackley_with_parameters(points.view(), &settings)?.value())
}
/// Evaluate the native parameterized Branin function on finite two-coordinate rows.
fn branin(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    use designopt_point::benchmarks::{BraninParameters, branin_with_parameters};
    let points = Array2::read(args.required("points")?)?;
    let mut settings = BraninParameters::default();
    if let Some(value) = optional(args, "a")? {
        settings.a = value;
    }
    if let Some(value) = optional(args, "b")? {
        settings.b = value;
    }
    if let Some(value) = optional(args, "c")? {
        settings.c = value;
    }
    if let Some(value) = optional(args, "r")? {
        settings.r = value;
    }
    if let Some(value) = optional(args, "s")? {
        settings.s = value;
    }
    if let Some(value) = optional(args, "t")? {
        settings.t = value;
    }
    Ok(branin_with_parameters(points.view(), &settings)?.value())
}

/// Register owned coefficient objects and native solver and benchmark operations.
pub(super) fn register(registry: &mut Registry) {
    registry
        .register_class(Class {
            name: "LinearProgram",
            doc: "Minimize linear dot x + constant with A*x<=b and E*x=d.",
            constructor: Some(Operation {
                name: "LinearProgram",
                family: "point",
                doc: "Own coefficients and bounds. integer_variables lists distinct zero-based integer coordinates.",
                params: const {
                    &[
                        p("linear", K::RealArray),
                        p("lower", K::RealArray),
                        p("upper", K::RealArray),
                        k("constraints", K::Any, "None"),
                        k("constant", K::Real, "0.0"),
                        k("integer_variables", K::Any, "None"),
                    ]
                },
                run: linear_new,
            }),
            methods: &[],
            getters: &[
                Getter {
                    name: "linear",
                    doc: "Copied linear coefficients.",
                    get: linear_coefficients,
                },
                Getter {
                    name: "lower",
                    doc: "Copied lower endpoints.",
                    get: linear_lower,
                },
                Getter {
                    name: "upper",
                    doc: "Copied upper endpoints.",
                    get: linear_upper,
                },
                Getter {
                    name: "constant",
                    doc: "Objective constant.",
                    get: linear_constant,
                },
                Getter {
                    name: "constraints",
                    doc: "Original affine matrices and right sides.",
                    get: linear_constraints,
                },
                Getter {
                    name: "integer_variables",
                    doc: "Zero-based indices of integer variables.",
                    get: linear_integers,
                },
            ],
        })
        .expect("unique LinearProgram");
    registry.register_class(Class { name: "QuadraticProgram", doc: "Minimize x.T*Q*x + linear dot x + constant. Native convexity qualification applies.",
        constructor: Some(Operation { name: "QuadraticProgram", family: "point", doc: "Own finite quadratic coefficients and affine domain.",
            params: const { &[p("quadratic", K::RealArray), p("linear", K::RealArray), p("lower", K::RealArray), p("upper", K::RealArray), k("constraints", K::Any, "None"), k("constant", K::Real, "0.0")] }, run: quadratic_new }),
        methods: &[], getters: &[
            Getter { name: "quadratic", doc: "Copied quadratic coefficients.", get: quadratic_coefficients },
            Getter { name: "linear", doc: "Copied linear coefficients.", get: quadratic_linear },
            Getter { name: "lower", doc: "Copied lower endpoints.", get: quadratic_lower },
            Getter { name: "upper", doc: "Copied upper endpoints.", get: quadratic_upper },
            Getter { name: "constant", doc: "Objective constant.", get: quadratic_constant },
            Getter { name: "constraints", doc: "Original affine matrices and right sides.", get: quadratic_constraints },
        ] }).expect("unique QuadraticProgram");
    add(
        registry,
        "solve_linear_program",
        const {
            &[
                p("program", K::Object),
                k("options", K::Any, "None"),
                k("method", K::Text, "simplex"),
                k("progress", K::Any, "None"),
            ]
        },
        "Use method=simplex (default) or interior-point with a zero Hessian. For interior-point, progress(record) observes all steps and returns true to stop. Return numerical primal/dual evidence, preparation, infeasibility certificate or unbounded ray, time, and history.",
        linear_solve,
    );
    add(
        registry,
        "solve_quadratic_program",
        const {
            &[
                p("program", K::Object),
                p("initial_point", K::RealArray),
                k("options", K::Any, "None"),
                k("method", K::Text, "active-set"),
                k("progress", K::Any, "None"),
            ]
        },
        "Use method=active-set (default), interior-point or admm. progress(record) observes all quadratic steps and returns true to stop. ADMM residual convergence alone does not certify optimality. Return original-model Karush-Kuhn-Tucker evidence. Feasibility alone is not success.",
        quadratic_solve,
    );
    add(
        registry,
        "ackley",
        const {
            &[
                p("points", K::RealArray),
                k("a", K::Real, "20.0"),
                k("b", K::Real, "0.2"),
                k("c", K::Real, "6.283185307179586"),
            ]
        },
        "Evaluate native parameterized Ackley scalars for finite sample-major points.",
        ackley,
    );
    add(
        registry,
        "branin",
        const {
            &[
                p("points", K::RealArray),
                k("a", K::Real, "1.0"),
                k("b", K::Real, "0.12918450914398066"),
                k("c", K::Real, "1.5915494309189535"),
                k("r", K::Real, "6.0"),
                k("s", K::Real, "10.0"),
                k("t", K::Real, "0.039788735772973836"),
            ]
        },
        "Evaluate native parameterized Branin scalars for finite two-coordinate rows.",
        branin,
    );
}
