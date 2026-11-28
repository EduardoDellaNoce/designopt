//! Native constrained methods with original-model qualification and retained observations.
use super::merit::transform;
use super::support::*;
use crate::{
    Args, BridgeError, BridgeResult, CallContext, Class, Getter, ObjectCell, ObjectRef, Operation,
    Param, ParamKind as K, Registry, Value,
};
use designopt_point::PatternSearchOptions;
use designopt_point::constrained::*;
use designopt_point::differentiation::CoordinateControl;
use designopt_point::gradient_methods::LocalOptions;
use ndarray::{Array1, ArrayView1};
use std::rc::Rc;
value_record!(CustomInnerResult {
    point,
    status,
    n_iterations,
    message
});
value_record!(ConstrainedIteration {
    stationarity_threshold,
    duality_gap,
    slp,
    sqp,
    iteration,
    point,
    objective_value,
    constraints,
    constraint_violation,
    stationarity,
    complementarity,
    inequality_multipliers,
    equality_multipliers,
    penalty_parameter,
    inner_result,
    program_result,
    approximation_result,
    moving_asymptotes,
    augmented_lagrangian,
    linearization,
    gradient_record,
    constraint_jacobian_record,
    hessian_record,
    counts,
    elapsed_seconds
});
value_record!(ConstrainedOptimizationResult {
    solver_status,
    observation_witness,
    initial_objective_value,
    stationarity_threshold,
    curvature_modification_count,
    maximum_curvature_shift,
    subproblem_failure,
    mma_subproblem_failure,
    budget_exhausted,
    point,
    objective_value,
    final_constraints,
    status,
    success,
    feasible,
    constraint_violation,
    final_checked,
    converged,
    message,
    n_iterations,
    counts,
    rejected_evaluations,
    finite_view_clips,
    stationarity,
    stationarity_evidence,
    complementarity,
    inequality_multipliers,
    equality_multipliers,
    elapsed_seconds,
    history
});
value_record!(FeasibleStartResult {
    point,
    constraints,
    success,
    feasible,
    constraint_violation,
    final_checked,
    status,
    solver_status,
    counts,
    inner_results,
    elapsed_seconds
});
value_record!(SlpDiagnostics {
    move_limit,
    penalty_weight,
    merit_value,
    predicted_merit_reduction,
    actual_merit_reduction,
    rejected_trials,
    step
});
value_record!(SqpDiagnostics {
    starting_point,
    search_direction,
    step_size,
    line_search,
    curvature_shift,
    bfgs_update,
    inequality_weights,
    equality_weights,
    curvature_matrix
});
value_record!(AugmentedLagrangianDiagnostics {
    starting_point,
    starting_inequality_multipliers,
    starting_equality_multipliers,
    progress_measure
});
value_record!(ConstraintLinearization {
    point,
    objective_gradient,
    inequality_jacobian,
    equality_jacobian
});
value_record!(StationarityEvidence {
    stationary,
    measure,
    threshold,
    direction,
    directional_derivative,
    linearization,
    active_inequalities,
    active_lower_bounds,
    active_upper_bounds,
    linear_program,
    gradient_evaluations,
    jacobian_evaluations
});
value_record!(MovingAsymptotesDiagnostics {
    free_coordinates,
    matching_point,
    lower_poles,
    upper_poles,
    move_lower,
    move_upper,
    positive_coefficients,
    negative_coefficients,
    constant
});
value_record!(designopt_point::ObservationWitness {
    point,
    objective_value,
    feasible,
    constraint_violation
});
value_record!(designopt_point::BfgsUpdateRecord {
    skipped,
    damping,
    curvature,
    model_curvature
});

read_record!(CustomInnerResult {
    point,
    status,
    n_iterations,
    message
});
impl FromValue for StationarityOptions {
    /// Read the stationarity controls `verify`, `tolerance`, `active_set_tolerance`, `radius`, and `simplex_options`.
    ///
    /// A supplied `simplex_options` record starts from the stationarity default, which keeps no pivot records:
    /// `retain_history` stays false unless the record sets it. The other simplex keys start from their defaults.
    /// In general, an omitted key of a nested record keeps the native default of the record that holds it.
    fn read(value: &Value) -> BridgeResult<Self> {
        let mut options = Self::default();
        for (name, value) in Args::options(
            value,
            "stationarity",
            &[
                "verify",
                "tolerance",
                "active_set_tolerance",
                "radius",
                "simplex_options",
            ],
        )? {
            match name.as_str() {
                "verify" => options.verify = bool::read(value)?,
                "tolerance" => options.tolerance = FromValue::read(value)?,
                "active_set_tolerance" => options.active_set_tolerance = FromValue::read(value)?,
                "radius" => options.radius = f64::read(value)?,
                "simplex_options" => {
                    options.simplex_options = overlay(&options.simplex_options, value)?
                }
                _ => unreachable!("validated stationarity control"),
            }
        }
        Ok(options)
    }
}
option_record!(AugmentedLagrangianOptions, "augmented-lagrangian" { common, initial_penalty, maximum_penalty, penalty_growth, required_progress, reuse_observations });
impl FromValue for SequentialOptions {
    /// Read the SLP and SQP controls over `SequentialOptions::default()`.
    ///
    /// A supplied `simplex_options` record starts from the sequential simplex default (feasibility and
    /// optimality tolerances 1e-6), not from the generic `SimplexOptions::default()` (1e-10), so an
    /// omitted simplex key keeps the method default. The `common` record starts from the generic
    /// constrained defaults here; `solve` and `point_solver` read it again with `method_common`.
    fn read(value: &Value) -> BridgeResult<Self> {
        let mut options = Self::default();
        for (name, value) in Args::options(
            value,
            "sequential",
            &[
                "common",
                "hessian_step",
                "move_limit",
                "relative_move_limit",
                "move_limit_update",
                "minimum_move_limit",
                "initial_penalty_weight",
                "optimality_tolerance",
                "simplex_options",
                "use_bfgs",
                "curvature_policy",
                "minimum_subproblem_curvature",
                "normalize_direction",
                "initial_inequality_multipliers",
                "initial_equality_multipliers",
                "quadratic_program_options",
                "line_search_options",
                "hessian_relative_points",
            ],
        )? {
            match name.as_str() {
                "common" => options.common = FromValue::read(value)?,
                "hessian_step" => options.hessian_step = FromValue::read(value)?,
                "move_limit" => options.move_limit = FromValue::read(value)?,
                "relative_move_limit" => options.relative_move_limit = FromValue::read(value)?,
                "move_limit_update" => options.move_limit_update = FromValue::read(value)?,
                "minimum_move_limit" => options.minimum_move_limit = FromValue::read(value)?,
                "initial_penalty_weight" => {
                    options.initial_penalty_weight = FromValue::read(value)?
                }
                "optimality_tolerance" => options.optimality_tolerance = FromValue::read(value)?,
                "simplex_options" => {
                    options.simplex_options = overlay(&options.simplex_options, value)?
                }
                "use_bfgs" => options.use_bfgs = FromValue::read(value)?,
                "curvature_policy" => options.curvature_policy = FromValue::read(value)?,
                "minimum_subproblem_curvature" => {
                    options.minimum_subproblem_curvature = FromValue::read(value)?
                }
                "normalize_direction" => options.normalize_direction = FromValue::read(value)?,
                "initial_inequality_multipliers" => {
                    options.initial_inequality_multipliers = FromValue::read(value)?
                }
                "initial_equality_multipliers" => {
                    options.initial_equality_multipliers = FromValue::read(value)?
                }
                "quadratic_program_options" => {
                    options.quadratic_program_options = FromValue::read(value)?
                }
                "line_search_options" => options.line_search_options = FromValue::read(value)?,
                "hessian_relative_points" => {
                    options.hessian_relative_points = FromValue::read(value)?
                }
                _ => unreachable!("validated sequential option"),
            }
        }
        Ok(options)
    }
}
option_record!(MovingAsymptotesOptions, "mma" { common, initial_asymptote_fraction,
    asymptote_update, asymptote_relaxation_exponent, move_limit_fraction, asymptote_distance_bounds,
    raa0, artificial_linear_cost, artificial_quadratic_cost, subproblem_tolerance, subproblem_max_iterations });

impl ToValue for ConstraintResiduals {
    /// Own native signed physical residual vectors as a checked-class object.
    fn value(&self) -> Value {
        Value::Object(ObjectCell::new("ConstraintResiduals", self.clone()))
    }
}
impl FromValue for ConstraintResiduals {
    /// Read a constraints callback reply in one of three equivalent forms.
    ///
    /// Input: a `ConstraintResiduals` object, a list `[inequality, equality]`, or a record whose keys
    /// are a subset of `inequality` and `equality`. Each plain family is a rank-one real array.
    /// None or an omitted record key means an empty family, as in the constructor.
    /// Output: the native residuals. The plain forms pass through `ConstraintResiduals::new`,
    /// so NaN and other invalid values fail with the constructor's errors.
    /// The plain forms let a host skip one nested constructor call per constraint evaluation.
    /// Every other value fails with the object error, as before.
    fn read(value: &Value) -> BridgeResult<Self> {
        let family = |value: Option<&Value>| -> BridgeResult<Array1<f64>> {
            match value.filter(|value| !matches!(value, Value::None)) {
                Some(value) => Array1::read(value),
                None => Ok(Array1::zeros(0)),
            }
        };
        match value {
            Value::List(items) => {
                let [inequality, equality] = items.as_slice() else {
                    return Err(BridgeError::invalid(
                        "constraint residual list needs [inequality, equality]",
                    ));
                };
                Ok(Self::new(
                    family(Some(inequality))?,
                    family(Some(equality))?,
                )?)
            }
            Value::Record(entries) => {
                for (key, _) in value.as_record()? {
                    if key != "inequality" && key != "equality" {
                        return Err(BridgeError::invalid(format!(
                            "unknown constraint residual field: {key}"
                        )));
                    }
                }
                let field = |name: &str| entries.iter().find(|(key, _)| key == name);
                Ok(Self::new(
                    family(field("inequality").map(|(_, value)| value))?,
                    family(field("equality").map(|(_, value)| value))?,
                )?)
            }
            _ => value
                .as_object()?
                .with::<Self, _>(|state| Ok(state.clone())),
        }
    }
}
impl FromValue for ConstrainedOptions {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn read(value: &Value) -> BridgeResult<Self> {
        common(value, Self::default())
    }
}
impl FromValue for SqpCurvaturePolicy {
    /// Convert between an owned typed boundary value and its exact native field domain.
    fn read(value: &Value) -> BridgeResult<Self> {
        match designopt_core::choice!(value.as_text()?, ["diagonal-shift", "strict"]) {
            Some("diagonal-shift") => Ok(Self::DiagonalShift),
            Some("strict") => Ok(Self::Strict),
            _ => Err(BridgeError::invalid(
                "curvature_policy must be diagonal-shift or strict",
            )),
        }
    }
}
impl ToValue for ConstrainedInnerResult {
    /// Copy the actual inner result and tag its native method. Inner counts keep their own scope.
    ///
    /// Output: the inner record with one `method` key, the `inner_solver` name of the inner method.
    /// The quasi-Newton record already has `method` (its direction method, always `quasi-newton`),
    /// so the tag replaces that entry. A second key would make the record invalid.
    fn value(&self) -> Value {
        let (method, value) = match self {
            Self::DifferentialEvolution(result) => ("differential-evolution", result.value()),
            Self::QuasiNewton(result) => ("quasi-newton", result.value()),
            Self::LimitedMemoryBfgs(result) => ("limited-memory-bfgs", result.value()),
            Self::PatternSearch(result) => ("pattern-search", result.value()),
            Self::Custom(result) => ("custom", result.value()),
        };
        let Value::Record(mut entries) = value else {
            unreachable!("inner result record")
        };
        match entries.iter_mut().find(|(key, _)| key == "method") {
            Some((_, current)) => *current = method.value(),
            None => entries.push(("method".into(), method.value())),
        }
        Value::Record(entries)
    }
}

/// Bind `residual` to the host's physical tolerance vectors.
///
/// A supplied family fixes both row counts, and an omitted sibling family is empty. When a host omits both
/// families, `DEFAULT_CONSTRAINT_TOLERANCE` applies to every row of the first counted residual evaluation.
pub(super) fn nonlinear_constraints<'a>(
    args: &Args,
    residual: &'a mut dyn ConstraintCallback,
) -> BridgeResult<NonlinearConstraints<'a>> {
    let constraints = NonlinearConstraints::with_optional_tolerances(
        residual,
        optional::<Array1<f64>>(args, "inequality_tolerances")?,
        optional::<Array1<f64>>(args, "equality_tolerances")?,
    )?;
    match args
        .optional("nonfinite_policy")
        .map(Value::as_text)
        .transpose()?
    {
        None | Some("error") => Ok(constraints),
        Some("reject") => Ok(constraints.with_rejection()),
        Some(_) => Err(BridgeError::invalid(
            "nonfinite_policy must be error or reject",
        )),
    }
}

/// Reject tolerances that have no constraints callback, so an unused input cannot hide a mistake.
pub(super) fn reject_unused_tolerances(args: &Args) -> BridgeResult<()> {
    if optional::<Array1<f64>>(args, "inequality_tolerances")?.is_some()
        || optional::<Array1<f64>>(args, "equality_tolerances")?.is_some()
    {
        return Err(BridgeError::invalid(
            "nonlinear tolerances require a constraints callback",
        ));
    }
    Ok(())
}

/// Overlay named controls onto existing native defaults, retaining tightened constrained inner settings.
fn overlay<T: ToValue + FromValue>(base: &T, value: &Value) -> BridgeResult<T> {
    let Value::Record(mut entries) = base.value() else {
        unreachable!("options record")
    };
    for (name, value) in value.as_record()? {
        if let Some((_, current)) = entries.iter_mut().find(|(key, _)| key == name) {
            *current = value.clone();
        } else {
            entries.push((name.clone(), value.clone()));
        }
    }
    T::read(&Value::Record(entries))
}

/// Overlay differential-evolution controls and the base seed onto the inner defaults.
fn differential_evolution_inner(
    mut settings: InnerDifferentialEvolution,
    value: &Value,
) -> BridgeResult<InnerDifferentialEvolution> {
    for (name, value) in Args::options(
        value,
        "inner differential evolution",
        &[
            "seed",
            "population",
            "mutation_factor",
            "crossover_probability",
            "crossover",
        ],
    )? {
        match name.as_str() {
            "seed" => settings.seed = u64::read(value)?,
            "population" => {
                super::population::population_options(value, &mut settings.options.population)?
            }
            "mutation_factor" => settings.options.mutation_factor = f64::read(value)?,
            "crossover_probability" => settings.options.crossover_probability = f64::read(value)?,
            "crossover" => {
                settings.options.crossover =
                    designopt_point::population::DifferentialCrossover::read(value)?
            }
            _ => unreachable!("validated differential-evolution control"),
        }
    }
    Ok(settings)
}

/// Overlay local gradient controls onto the quasi-Newton inner defaults of 300 iterations and tolerance 1e-12.
///
/// Input: the method default and a record with the `LocalOptions` keys of the standalone
/// `optimize_gradient` options (without its `evaluation` key).
/// Output: the native inner settings. An omitted key keeps the method default, so the inner solve
/// keeps its tighter limits and its disabled records unless the record sets them.
fn quasi_newton_inner(mut settings: LocalOptions, value: &Value) -> BridgeResult<LocalOptions> {
    for (name, value) in Args::options(
        value,
        "inner quasi-Newton",
        &[
            "max_iterations",
            "max_evaluations",
            "objective_tolerance",
            "objective_relative_tolerance",
            "gradient_tolerance",
            "gradient_step",
            "hessian_step",
            "typical_x",
            "gradient_relative_points",
            "hessian_relative_points",
            "use_relative_step_size",
            "evaluation_batch_size",
            "retain_derivative_records",
            "curvature_tolerance",
            "normalize_direction",
            "line_search",
            "retain_history",
            "retain_derivatives",
            "retain_line_search",
            "history_stride",
            "history_limit",
        ],
    )? {
        match name.as_str() {
            "max_iterations" => settings.max_iterations = FromValue::read(value)?,
            "max_evaluations" => settings.max_evaluations = FromValue::read(value)?,
            "objective_tolerance" => settings.objective_tolerance = FromValue::read(value)?,
            "objective_relative_tolerance" => {
                settings.objective_relative_tolerance = FromValue::read(value)?
            }
            "gradient_tolerance" => settings.gradient_tolerance = FromValue::read(value)?,
            "gradient_step" => settings.gradient_step = FromValue::read(value)?,
            "hessian_step" => settings.hessian_step = FromValue::read(value)?,
            "typical_x" => settings.typical_x = FromValue::read(value)?,
            "gradient_relative_points" => {
                settings.gradient_relative_points = FromValue::read(value)?
            }
            "hessian_relative_points" => settings.hessian_relative_points = FromValue::read(value)?,
            "use_relative_step_size" => settings.use_relative_step_size = FromValue::read(value)?,
            "evaluation_batch_size" => settings.evaluation_batch_size = FromValue::read(value)?,
            "retain_derivative_records" => {
                settings.retain_derivative_records = FromValue::read(value)?
            }
            "curvature_tolerance" => settings.curvature_tolerance = FromValue::read(value)?,
            "normalize_direction" => settings.normalize_direction = FromValue::read(value)?,
            "line_search" => settings.line_search = FromValue::read(value)?,
            "retain_history" => settings.retain_history = FromValue::read(value)?,
            "retain_derivatives" => settings.retain_derivatives = FromValue::read(value)?,
            "retain_line_search" => settings.retain_line_search = FromValue::read(value)?,
            "history_stride" => settings.history_stride = FromValue::read(value)?,
            "history_limit" => settings.history_limit = FromValue::read(value)?,
            _ => unreachable!("validated quasi-Newton control"),
        }
    }
    Ok(settings)
}

/// Read inner solver selection before its overrides, regardless of record field order.
/// `current` is the method default. `None` lets the native method select its own solver.
/// Differential evolution reads `seed` from `inner_options`. Other options need a named solver.
fn inner(
    value: &Value,
    mut solver: Option<ConstrainedInnerSolver>,
) -> BridgeResult<Option<ConstrainedInnerSolver>> {
    if let Some(kind) = value.field("inner_solver")?
        && !matches!(kind, Value::None)
    {
        solver = Some(
            match designopt_core::choice!(
                kind.as_text()?,
                [
                    "differential-evolution",
                    "quasi-newton",
                    "limited-memory-bfgs",
                    "pattern-search"
                ]
            ) {
                Some("differential-evolution") => ConstrainedInnerSolver::default(),
                Some("quasi-newton") => ConstrainedInnerSolver::augmented_lagrangian_default(),
                Some("limited-memory-bfgs") => FeasibleStartOptions::default().inner_solver,
                Some("pattern-search") => {
                    ConstrainedInnerSolver::PatternSearch(PatternSearchOptions::default())
                }
                _ => {
                    return Err(BridgeError::invalid(
                        "inner_solver must be differential-evolution, quasi-newton, limited-memory-bfgs, or pattern-search",
                    ));
                }
            },
        );
    }
    if let Some(value) = value.field("inner_options")? {
        let Some(selected) = solver else {
            return Err(BridgeError::invalid(
                "inner_options needs a named inner_solver",
            ));
        };
        solver = Some(match selected {
            ConstrainedInnerSolver::DifferentialEvolution(settings) => {
                ConstrainedInnerSolver::DifferentialEvolution(differential_evolution_inner(
                    settings, value,
                )?)
            }
            ConstrainedInnerSolver::QuasiNewton(settings) => {
                ConstrainedInnerSolver::QuasiNewton(quasi_newton_inner(settings, value)?)
            }
            ConstrainedInnerSolver::LimitedMemoryBfgs(settings) => {
                ConstrainedInnerSolver::LimitedMemoryBfgs(overlay(&settings, value)?)
            }
            ConstrainedInnerSolver::PatternSearch(settings) => {
                ConstrainedInnerSolver::PatternSearch(overlay(&settings, value)?)
            }
        });
    }
    Ok(solver)
}

/// Override common controls while retaining the selected method's native defaults.
fn common(value: &Value, mut options: ConstrainedOptions) -> BridgeResult<ConstrainedOptions> {
    options.inner_solver = inner(value, options.inner_solver)?;
    for (name, value) in Args::options(
        value,
        "constrained common",
        &[
            "inner_solver",
            "inner_options",
            "max_iterations",
            "max_evaluations",
            "objective_tolerance",
            "stationarity",
            "gradient_step",
            "jacobian_step",
            "stationarity_tolerance",
            "complementarity_tolerance",
            "retain_history",
            "history_stride",
            "history_limit",
            "objective_relative_tolerance",
            "gradient_relative_points",
            "jacobian_relative_points",
            "typical_x",
            "use_relative_step_size",
            "evaluation_batch_size",
            "retain_derivative_records",
            "retain_derivatives",
            "retain_inner_results",
        ],
    )? {
        match name.as_str() {
            "inner_solver" | "inner_options" => {}
            "max_iterations" => options.max_iterations = usize::read(value)?,
            "max_evaluations" => options.max_evaluations = Option::<usize>::read(value)?,
            "objective_tolerance" => options.objective_tolerance = f64::read(value)?,
            "objective_relative_tolerance" => {
                options.objective_relative_tolerance = f64::read(value)?
            }
            "gradient_relative_points" => {
                options.gradient_relative_points = Option::<Array1<f64>>::read(value)?
            }
            "jacobian_relative_points" => {
                options.jacobian_relative_points = Option::<Array1<f64>>::read(value)?
            }
            "typical_x" => options.typical_x = CoordinateControl::read(value)?,
            "use_relative_step_size" => options.use_relative_step_size = bool::read(value)?,
            "evaluation_batch_size" => {
                options.evaluation_batch_size = Option::<usize>::read(value)?
            }
            "retain_derivative_records" => options.retain_derivative_records = bool::read(value)?,
            "retain_derivatives" => options.retain_derivatives = bool::read(value)?,
            "retain_inner_results" => options.retain_inner_results = bool::read(value)?,
            "stationarity" => options.stationarity = StationarityOptions::read(value)?,
            "gradient_step" => options.gradient_step = f64::read(value)?,
            "jacobian_step" => options.jacobian_step = f64::read(value)?,
            "stationarity_tolerance" => options.stationarity_tolerance = f64::read(value)?,
            "complementarity_tolerance" => options.complementarity_tolerance = f64::read(value)?,
            "retain_history" => options.retain_history = bool::read(value)?,
            "history_stride" => options.history_stride = usize::read(value)?,
            "history_limit" => options.history_limit = Option::<usize>::read(value)?,
            _ => unreachable!("validated common control"),
        }
    }
    Ok(options)
}

/// Read the `common` record of a constrained method's options over that method's own common defaults.
///
/// Inputs: the method options record (None when omitted) and `base`, the `common` field of the
/// method's native default. Output: `base` with the supplied common keys. An omitted key keeps the
/// method default, for example 100 outer iterations for penalty, barrier, SQP, and SLP, 1000 for
/// MMA, and the 1e-6 gradient and Jacobian steps of the augmented Lagrangian method. The plain
/// `ConstrainedOptions` reader starts from the generic defaults instead (50 iterations and the
/// default steps).
pub(super) fn method_common(
    record: Option<&Value>,
    base: ConstrainedOptions,
) -> BridgeResult<ConstrainedOptions> {
    match record
        .map(|record| record.field("common"))
        .transpose()?
        .flatten()
    {
        Some(value) => common(value, base),
        None => Ok(base),
    }
}

/// Validate physical residual families and own them as one combined callback result.
fn residual_new(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    Ok(ConstraintResiduals::new(
        optional::<Array1<f64>>(args, "inequality")?.unwrap_or_else(|| Array1::zeros(0)),
        optional::<Array1<f64>>(args, "equality")?.unwrap_or_else(|| Array1::zeros(0)),
    )?
    .value())
}
object_getter!(residual_inequality, ConstraintResiduals, inequality);
object_getter!(residual_equality, ConstraintResiduals, equality);
/// Return the native maximum raw violation before physical tolerance subtraction.
fn residual_violation(object: &ObjectRef, _: &mut CallContext) -> BridgeResult<Value> {
    object.with::<ConstraintResiduals, _>(|values| Ok(values.violation().value()))
}

/// Canonical names of the constrained methods, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const CONSTRAINED_METHOD_NAMES: &[&str] = &[
    "slp",
    "sqp",
    "mma",
    "augmented-lagrangian",
    "penalty",
    "barrier",
];

/// Run the selected native constrained method with original-model callbacks and diagnostics.
/// Native code owns transformed merit, row admission, qualification, and retained witnesses.
fn solve(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    let method = args.text("method")?;
    let method = designopt_core::choice!(method, CONSTRAINED_METHOD_NAMES).ok_or_else(|| {
        BridgeError::invalid(designopt_core::choice_names::unknown_choice(
            "constrained method",
            method,
            CONSTRAINED_METHOD_NAMES,
        ))
    })?;
    super::constrained_callbacks::validate(method, args.optional("callbacks"))?;
    let domain = bounds(args.required("bounds")?)?;
    let initial = Array1::read(args.required("initial_point")?)?;
    let settings_value = args
        .optional("options")
        .cloned()
        .unwrap_or_else(|| Value::Record(vec![]));
    // Omitted common keys keep the native default of the selected method, for example 100 outer
    // iterations for penalty and barrier, not the 50 of the generic `ConstrainedOptions`.
    let common_base = match designopt_core::choice!(
        method,
        [
            "slp",
            "sqp",
            "mma",
            "augmented-lagrangian",
            "penalty",
            "barrier"
        ]
    ) {
        Some("slp" | "sqp") => SequentialOptions::default().common,
        Some("mma") => MovingAsymptotesOptions::default().common,
        Some("augmented-lagrangian") => AugmentedLagrangianOptions::default().common,
        Some("penalty" | "barrier") => PenaltyOptions::default().common,
        _ => unreachable!("validated constrained method"),
    };
    let common = method_common(Some(&settings_value), common_base)?;
    let callbacks = Rc::new(Callbacks::new(context));
    let mut augmented = if method == "augmented-lagrangian" {
        AugmentedLagrangianOptions::read(&settings_value)?
    } else {
        AugmentedLagrangianOptions::default()
    };
    augmented.common = common.clone();
    let mut sequential = if matches!(method, "slp" | "sqp") {
        SequentialOptions::read(&settings_value)?
    } else {
        SequentialOptions::default()
    };
    sequential.common = common.clone();
    let mut moving = if method == "mma" {
        MovingAsymptotesOptions::read(&settings_value)?
    } else {
        MovingAsymptotesOptions::default()
    };
    moving.common = common.clone();
    let mut penalty = PenaltyOptions {
        common,
        mode: match designopt_core::choice!(method, ["barrier"]) {
            Some("barrier") => PenaltyMode::Barrier,
            _ => PenaltyMode::Exterior,
        },
        ..Default::default()
    };
    if matches!(method, "penalty" | "barrier") {
        // A host callback replaces the native formula. None keeps the native default: the squared
        // exterior penalty, the natural-log barrier `-log(-c)`, and the squared equality penalty.
        let host_function = |value: &Value| {
            (!matches!(value, Value::None))
                .then(|| transform(value, &callbacks))
                .transpose()
        };
        for (name, value) in settings_value.as_record()? {
            match name.as_str() {
                "common" => {}
                "duality_gap_tolerance" => penalty.duality_gap_tolerance = f64::read(value)?,
                "initial_penalty_factor" => penalty.initial_penalty_factor = f64::read(value)?,
                "factor_reduction" => penalty.factor_reduction = f64::read(value)?,
                "reuse_observations" => penalty.reuse_observations = bool::read(value)?,
                "penalty_function" if method == "penalty" => {
                    penalty.penalty_function = host_function(value)?
                }
                "barrier_function" if method != "penalty" => {
                    penalty.barrier_function = host_function(value)?
                }
                // Both methods transform the equality residual row.
                "equality_penalty_function" => {
                    penalty.equality_penalty_function = host_function(value)?
                }
                _ => {
                    return Err(BridgeError::invalid(format!(
                        "unknown {method} option: {name}"
                    )));
                }
            }
        }
    }
    let objective = args.callback("objective")?;
    let constraint = args.callback("constraints")?;
    let progress = args
        .optional("progress")
        .map(Value::as_callback)
        .transpose()?;
    let rows = vectorized(args)?;
    let mut scalar = HostObjective {
        callbacks: &callbacks,
        callback: objective,
        vectorized: rows,
    };
    let mut residual = HostConstraints {
        callbacks: &callbacks,
        callback: constraint,
        vectorized: rows,
    };
    let mut nonlinear = nonlinear_constraints(args, &mut residual)?;
    let mut observer = |record: &ConstrainedIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    let progress = progress.map(|_| &mut observer as &mut ConstrainedProgressCallback<'_>);
    let result = super::constrained_callbacks::with_callbacks(
        args.optional("callbacks"),
        &domain,
        &callbacks,
        |hooks| match designopt_core::choice!(method, ["augmented-lagrangian", "slp", "sqp", "mma"])
        {
            Some("augmented-lagrangian") => augmented_lagrangian_with_callbacks(
                &mut scalar,
                initial.view(),
                &domain,
                &mut nonlinear,
                &augmented,
                hooks,
                progress,
            ),
            Some("slp" | "sqp") => {
                if method == "slp" {
                    sequential_linear_programming_with_callbacks(
                        &mut scalar,
                        initial.view(),
                        &domain,
                        &mut nonlinear,
                        &sequential,
                        hooks,
                        progress,
                    )
                } else {
                    sequential_quadratic_programming_with_callbacks(
                        &mut scalar,
                        initial.view(),
                        &domain,
                        &mut nonlinear,
                        &sequential,
                        hooks,
                        progress,
                    )
                }
            }
            Some("mma") => method_of_moving_asymptotes_with_callbacks(
                &mut scalar,
                initial.view(),
                &domain,
                &mut nonlinear,
                &moving,
                hooks,
                progress,
            ),
            _ => penalty_barrier_with_callbacks(
                &mut scalar,
                initial.view(),
                &domain,
                &mut nonlinear,
                &penalty,
                hooks,
                progress,
            ),
        },
    );
    Ok(callbacks.finish(result)?.value())
}

/// Seek a physically feasible start with native residual work, restarts, and optional inner callbacks.
fn feasible(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    super::constrained_callbacks::validate("feasible-start", args.optional("callbacks"))?;
    let domain = bounds(args.required("bounds")?)?;
    let initial = Array1::read(args.required("initial_point")?)?;
    let settings = feasible_start_options(args.optional("options"))?;
    let callback = args.callback("constraints")?;
    let callbacks = Callbacks::new(context);
    let mut residual = |point: ArrayView1<'_, f64>| {
        callbacks.call::<ConstraintResiduals>(callback, vec![point.value()], None)
    };
    let mut nonlinear = nonlinear_constraints(args, &mut residual)?;
    let result = super::constrained_callbacks::with_callbacks(
        args.optional("callbacks"),
        &domain,
        &callbacks,
        |hooks| {
            feasible_start_with_callbacks(initial.view(), &domain, &mut nonlinear, &settings, hooks)
        },
    );
    Ok(callbacks.finish(result)?.value())
}

/// Read a feasible-start options record over the native defaults.
///
/// Input: None (the defaults) or a record with `inner_solver`, `inner_options`, `random_restarts`,
/// `random_seed`, `max_evaluations`, `strict_margin`, `retain_history`, and
/// `equality_residual_weight`. Output: the native options; `validate` runs in the native call.
/// Errors: an unknown key (`unknown feasible-start option: <name>`) and a wrong kind.
pub(super) fn feasible_start_options(value: Option<&Value>) -> BridgeResult<FeasibleStartOptions> {
    let mut settings = FeasibleStartOptions::default();
    if let Some(value) = value {
        settings.inner_solver = inner(value, Some(settings.inner_solver))?
            .expect("the feasible-start default names a solver");
        for (name, value) in Args::options(
            value,
            "feasible-start",
            &[
                "inner_solver",
                "inner_options",
                "random_restarts",
                "random_seed",
                "max_evaluations",
                "strict_margin",
                "retain_history",
                "equality_residual_weight",
            ],
        )? {
            match name.as_str() {
                "inner_solver" | "inner_options" => {}
                "random_restarts" => settings.random_restarts = usize::read(value)?,
                "random_seed" => settings.random_seed = u64::read(value)?,
                "max_evaluations" => settings.max_evaluations = Option::<usize>::read(value)?,
                "strict_margin" => settings.strict_margin = f64::read(value)?,
                "retain_history" => settings.retain_history = bool::read(value)?,
                "equality_residual_weight" => settings.equality_residual_weight = f64::read(value)?,
                _ => unreachable!("validated feasible control"),
            }
        }
    }
    Ok(settings)
}

/// Check first-order constrained stationarity at one design with the native linear-program test.
///
/// Inputs: the host objective and constraints, one finite design inside the bounds, the optional
/// `StationarityOptions` record, the check controls (`scale`, known `objective_value` and
/// `constraint_values`, `inequality_multipliers`, the steps, the step mode, `typical_x`, and the row
/// cap `evaluation_batch_size`), and optional analytic `gradient` and `jacobian` callbacks. Output: the
/// native `StationarityEvidence` record. Native validation runs before any callback.
fn stationarity(args: &Args, context: &mut CallContext) -> BridgeResult<Value> {
    if let Some(value) = args.optional("callbacks") {
        Args::options(value, "stationarity callback", &["gradient", "jacobian"])?;
    }
    let domain = bounds(args.required("bounds")?)?;
    let point = Array1::read(args.required("point")?)?;
    let settings = options::<StationarityOptions>(args)?;
    let constraint_values = optional::<ConstraintResiduals>(args, "constraint_values")?;
    let multipliers = optional::<Array1<f64>>(args, "inequality_multipliers")?;
    let check = StationarityCheck {
        scale: optional::<f64>(args, "scale")?.unwrap_or(1.0),
        objective_value: optional::<f64>(args, "objective_value")?,
        constraint_values: constraint_values.as_ref(),
        inequality_multipliers: multipliers.as_ref().map(|values| values.view()),
        gradient_step: optional::<f64>(args, "gradient_step")?
            .unwrap_or(designopt_point::differentiation::DEFAULT_GRADIENT_STEP),
        jacobian_step: optional::<f64>(args, "jacobian_step")?
            .unwrap_or(designopt_point::differentiation::DEFAULT_GRADIENT_STEP),
        use_relative_step_size: optional::<bool>(args, "use_relative_step_size")?.unwrap_or(true),
        typical_x: optional::<CoordinateControl>(args, "typical_x")?.unwrap_or(1.0.into()),
        evaluation_batch_size: optional::<usize>(args, "evaluation_batch_size")?,
    };
    let callbacks = Callbacks::new(context);
    let rows = vectorized(args)?;
    let mut scalar = HostObjective {
        callbacks: &callbacks,
        callback: args.callback("objective")?,
        vectorized: rows,
    };
    let mut residual = HostConstraints {
        callbacks: &callbacks,
        callback: args.callback("constraints")?,
        vectorized: rows,
    };
    let mut nonlinear = nonlinear_constraints(args, &mut residual)?;
    let result = super::constrained_callbacks::with_callbacks(
        args.optional("callbacks"),
        &domain,
        &callbacks,
        |hooks| {
            verify_constrained_stationarity_with(
                &mut scalar,
                point.view(),
                &domain,
                &mut nonlinear,
                &settings,
                &check,
                hooks,
            )
        },
    );
    Ok(callbacks.finish(result)?.value())
}

/// Return the scalar violation measure `sum(max(c, 0)) + w * sum(h^2)` of one residual record.
fn violation_measure(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let residuals = ConstraintResiduals::read(args.required("residuals")?)?;
    let weight = optional::<f64>(args, "equality_residual_weight")?.unwrap_or(1.0);
    Ok(nonlinear_constraint_violation(&residuals, weight)?.value())
}

/// Return the tightened bounds of a constraint back-off as `[lower, upper, smallest_backoff]`.
fn backoff_bounds(args: &Args, _: &mut CallContext) -> BridgeResult<Value> {
    let (lower, upper, smallest) = designopt_point::workflow::backed_off_bounds(
        Array1::read(args.required("lower")?)?.view(),
        Array1::read(args.required("upper")?)?.view(),
        f64::read(args.required("backoff")?)?,
    )?;
    Ok(Value::List(vec![
        lower.value(),
        upper.value(),
        smallest.value(),
    ]))
}

/// Register physical residuals, constrained optimization, and residual-only feasible-start recovery.
pub(super) fn register(registry: &mut Registry) {
    add(
        registry,
        "nonlinear_constraint_violation",
        const {
            &[
                p("residuals", K::Any),
                k("equality_residual_weight", K::Real, "1.0"),
            ]
        },
        "Return sum(max(c, 0)) + w * sum(h^2) of one residual record (a ConstraintResiduals object, [inequality, equality], or a record with these keys) without a model call. w is finite and nonnegative; w = 0 ignores the finite equalities. A +inf inequality or an infinite equality gives +inf, overflow saturates to +inf, and NaN gives NaN.",
        violation_measure,
    );
    add(
        registry,
        "backed_off_bounds",
        const {
            &[
                p("lower", K::RealArray),
                p("upper", K::RealArray),
                p("backoff", K::Real),
            ]
        },
        "Return [lower, upper, smallest_backoff] of the bounds tightened by the finite nonnegative back-off d: lb + s <= x <= ub - s with s = min(d, 1/2) * (ub - lb) for two finite bounds, lb + d or ub - d for one finite bound, and unchanged fixed or unbounded coordinates. Crossing bounds become the midpoint. The bounds follow the PointBounds rules.",
        backoff_bounds,
    );
    add(
        registry,
        "verify_constrained_stationarity",
        const {
            &[
                p("objective", K::Callback),
                p("constraints", K::Callback),
                p("point", K::RealArray),
                p("bounds", K::Object),
                k("options", K::Any, "None"),
                k("scale", K::Real, "1.0"),
                k("objective_value", K::Any, "None"),
                k("constraint_values", K::Any, "None"),
                k("inequality_multipliers", K::Any, "None"),
                k("gradient_step", K::Real, "6.055454452393339e-6"),
                k("jacobian_step", K::Real, "6.055454452393339e-6"),
                k("use_relative_step_size", K::Bool, "True"),
                k("typical_x", K::Any, "1.0"),
                k("evaluation_batch_size", K::Any, "None"),
                k("callbacks", K::Any, "None"),
                k("nonfinite_policy", K::Text, "error"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
            ]
        },
        "Check tolerance-limited first-order KKT stationarity at one finite box-feasible design with the native feasible-direction linear program. The threshold is tolerance * scale (positive finite scale). objective_value and constraint_values are known base values (None evaluates them once); inequality_multipliers (finite, nonnegative, one per inequality) also mark active rows. gradient_step and jacobian_step are positive finite steps: relative h = step * max(|x|, typical_x) when use_relative_step_size is true, else absolute. evaluation_batch_size (None: one call per sweep; else positive) caps the rows of one call. callbacks.gradient and callbacks.jacobian are optional analytic derivatives with the point.objective and point.constraints probes. Return the StationarityEvidence record: stationary, measure (None when unavailable), threshold, direction, directional_derivative, linearization, the active masks, linear_program, and the derivative counts. Evidence is local first-order only; it does not prove a minimum.",
        stationarity,
    );
    registry.register_class(Class { name: "ConstraintResiduals", doc: "Physical signed inequalities and equalities. NaN is invalid; native signed-infinity rules remain. Constraints callbacks may also return [inequality, equality] or a record with these keys.",
        constructor: Some(Operation { name: "ConstraintResiduals", family: "point", doc: "Own optional rank-one residual families; omission means an empty family.",
            params: &[Param { name: "inequality", kind: K::Any, required: false, keyword_only: false, default_doc: Some("None") },
                Param { name: "equality", kind: K::Any, required: false, keyword_only: false, default_doc: Some("None") }], run: residual_new }), methods: &[],
        getters: &[Getter { name: "inequality", doc: "Copied physical inequalities.", get: residual_inequality },
            Getter { name: "equality", doc: "Copied physical equalities.", get: residual_equality },
            Getter { name: "violation", doc: "Maximum positive inequality or absolute equality before tolerances.", get: residual_violation }] }).expect("unique ConstraintResiduals");
    add(
        registry,
        "optimize_constrained",
        const {
            &[
                p("method", K::Text),
                p("objective", K::Callback),
                p("constraints", K::Callback),
                p("initial_point", K::RealArray),
                p("bounds", K::Object),
                k("nonfinite_policy", K::Text, "error"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("options", K::Any, "None"),
                k("progress", K::Any, "None"),
                k("callbacks", K::Any, "None"),
                k("vectorized", K::Bool, "False"),
            ]
        },
        "Select native penalty, barrier, augmented Lagrangian, SLP, SQP, or moving asymptotes. Preserve original physical callbacks, shared budgets, separate inner merit counts, solver_status, feasible=None, retained witnesses, and diagnostics. Scalar derivative/inner scopes expose point.objective; Jacobian scopes expose point.constraints. With vectorized=True the objective and constraints receive one matrix of design rows per call; the objective returns one value per row and the constraints return one residual reply per row. Derivative stencils and inner generations then form one call per channel. callbacks.convergence receives one state record {iteration, point, starting_point, objective_value, starting_objective_value, tolerance, constraints} and returns a Boolean stop request. The common options accept objective_relative_tolerance, gradient_relative_points, jacobian_relative_points, typical_x, use_relative_step_size, evaluation_batch_size, retain_derivative_records, retain_derivatives, and retain_inner_results; penalty and barrier accept equality_penalty_function (a host transform of the equality residual row); None for penalty_function, barrier_function, or equality_penalty_function keeps the native formula (squared penalty, natural-log barrier, squared equality penalty). The quasi-newton inner_options accept the LocalOptions keys of the optimize_gradient options (not evaluation) over the inner defaults. Results report constraint_violation and stationarity_evidence; iterations report augmented_lagrangian, linearization, and the optional derivative records.",
        solve,
    );
    add(
        registry,
        "find_feasible_start",
        const {
            &[
                p("constraints", K::Callback),
                p("initial_point", K::RealArray),
                p("bounds", K::Object),
                k("nonfinite_policy", K::Text, "error"),
                k("inequality_tolerances", K::Any, "None"),
                k("equality_tolerances", K::Any, "None"),
                k("options", K::Any, "None"),
                k("callbacks", K::Any, "None"),
            ]
        },
        "Seek a feasible native start with residual-only work and optional counted custom inner optimization. Failed local recovery does not prove infeasibility. The result reports constraint_violation.",
        feasible,
    );
}
