//! Native constrained methods with original-model qualification and retained observations.
use super::merit::transform;
use super::support::*;
use crate::{
    Args, BridgeError, BridgeResult, CallContext, Class, Getter, ObjectCell, ObjectRef, Operation,
    Param, ParamKind as K, Registry, Value,
};
use designopt_point::PatternSearchOptions;
use designopt_point::cobyqa::{CobyqaOptions, cobyqa};
use designopt_point::constrained::barrier::MuStrategy;
use designopt_point::constrained::feasible_directions::{
    FeasibleDirectionsDiagnostics, FeasibleDirectionsOptions, FeasibleDirectionsVariant,
    feasible_directions_with_callbacks,
};
use designopt_point::constrained::gradient_projection::{
    GradientProjectionDiagnostics, GradientProjectionKkt, GradientProjectionOptions,
    gradient_projection_with_callbacks,
};
use designopt_point::constrained::*;
use designopt_point::differentiation::CoordinateControl;
use designopt_point::filter_sqp::{FilterSqpOptions, filter_sqp_with_callbacks};
use designopt_point::generalized_reduced_gradient::{
    GeneralizedReducedGradientOptions, generalized_reduced_gradient_with_callbacks,
};
use designopt_point::gradient_methods::QuasiNewtonOptions;
use designopt_point::interior_point::{InteriorPointOptions, interior_point_with_callbacks};
use designopt_point::reduced_hessian_sqp::{
    ReducedHessianSqpOptions, reduced_hessian_sqp_with_callbacks,
};
use designopt_point::trust_region_sqp::{TrustRegionSqpOptions, trust_region_sqp_with_callbacks};
use ndarray::{Array1, ArrayView1};
use std::rc::Rc;
evidence_record!(CustomInnerResult);
evidence_record!(barrier::BarrierKkt);
evidence_record!(filter_sqp::FilterEntry);
evidence_record!(filter_sqp::FilterSqpKkt);
evidence_record!(interior_point::InteriorPointDiagnostics, evaluation);
evidence_record!(trust_region_sqp::TrustRegionSqpDiagnostics, evaluation);
evidence_record!(filter_sqp::FilterSqpDiagnostics, evaluation);
evidence_record!(
    reduced_hessian_sqp::ReducedHessianSqpDiagnostics,
    evaluation
);
evidence_record!(
    generalized_reduced_gradient::GeneralizedReducedGradientDiagnostics,
    evaluation
);
evidence_record!(cobyqa::CobyqaDiagnostics);
impl ToValue for ConstrainedDiagnostics {
    fn value(&self) -> Value {
        match self {
            Self::InteriorPoint(step) => step.value(),
            Self::TrustRegionSqp(step) => step.value(),
            Self::FilterSqp(step) => step.value(),
            Self::ReducedHessianSqp(step) => step.value(),
            Self::GeneralizedReducedGradient(step) => step.value(),
            Self::Cobyqa(step) => step.value(),
        }
    }
}
value_record!(ConstrainedIteration {
    diagnostics,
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
    feasible_directions,
    gradient_projection,
    augmented_lagrangian,
    linearization,
    gradient_record,
    constraint_jacobian_record,
    hessian_record,
    counts,
    elapsed_seconds
});
value_record!(ConstrainedOptimizationResult {
    barrier_kkt,
    filter_sqp_kkt,
    filter_entries,
    restoration_count,
    radius,
    reduction_ratio,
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
    kkt,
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
evidence_record!(SlpDiagnostics);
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
evidence_record!(AugmentedLagrangianDiagnostics);
evidence_record!(ConstraintLinearization);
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
evidence_record!(MovingAsymptotesDiagnostics);
evidence_record!(FeasibleDirectionsDiagnostics, evaluation);
evidence_record!(GradientProjectionDiagnostics, evaluation);
evidence_record!(GradientProjectionKkt);
evidence_record!(designopt_point::ObservationWitness);
evidence_record!(designopt_point::BfgsUpdateRecord);

read_record!(CustomInnerResult {
    point,
    status,
    n_iterations,
    message
});
impl FromValue for StationarityOptions {
    /// Read the stationarity controls `tolerance`, `active_set_tolerance`, `radius`, and `simplex_options`.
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
                "tolerance",
                "active_set_tolerance",
                "radius",
                "simplex_options",
            ],
        )? {
            match name.as_str() {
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
/// Final-check keys of the penalty, barrier, SLP, SQP, and MMA records.
const CHECK_KEYS: &[&str] = &[
    "objective_tolerance",
    "objective_relative_tolerance",
    "stationarity",
    "typical_x",
    "use_relative_step_size",
    "evaluation_batch_size",
];
/// Derivative-sweep keys of the SLP, SQP, and MMA records.
const SWEEP_KEYS: &[&str] = &[
    "gradient_relative_points",
    "jacobian_relative_points",
    "retain_derivative_records",
    "retain_derivatives",
];

/// Return the allowed keys of one method record: `common`, the method keys, and the shared key groups.
fn method_keys(own: &[&'static str], groups: &[&[&'static str]]) -> Vec<&'static str> {
    let mut keys = vec!["common"];
    keys.extend_from_slice(own);
    for group in groups {
        keys.extend_from_slice(group);
    }
    keys
}

impl FromValue for SqpHessian {
    /// Read the SQP Hessian choice. An omitted `kind` selects finite differences.
    ///
    /// Input: `{"kind": "finite-differences", "step": ..., "relative_points": ...}` or
    /// `{"kind": "damped-bfgs"}`. An omitted `step` or `relative_points` keeps the native default.
    /// Errors: an unknown kind and a key that the selected kind does not read.
    fn read(value: &Value) -> BridgeResult<Self> {
        let kind = value
            .field("kind")?
            .map(Value::as_text)
            .transpose()?
            .unwrap_or("finite-differences");
        match designopt_core::choice!(kind, ["finite-differences", "damped-bfgs"]) {
            Some("finite-differences") => {
                let mut hessian = Self::default();
                let Self::FiniteDifferences {
                    step,
                    relative_points,
                } = &mut hessian
                else {
                    unreachable!("the default SQP Hessian uses finite differences")
                };
                for (name, value) in Args::options(
                    value,
                    "finite-difference Hessian",
                    &["kind", "step", "relative_points"],
                )? {
                    match name.as_str() {
                        "kind" => {}
                        "step" => *step = f64::read(value)?,
                        "relative_points" => *relative_points = FromValue::read(value)?,
                        _ => unreachable!("validated Hessian control"),
                    }
                }
                Ok(hessian)
            }
            Some("damped-bfgs") => {
                Args::options(value, "damped-BFGS Hessian", &["kind"])?;
                Ok(Self::DampedBfgs)
            }
            _ => Err(BridgeError::invalid(
                "hessian.kind must be finite-differences or damped-bfgs",
            )),
        }
    }
}

impl FromValue for AugmentedLagrangianOptions {
    /// Read the augmented Lagrangian controls over `AugmentedLagrangianOptions::default()`.
    ///
    /// `common` starts from the common defaults of the method (gradient and Jacobian steps 1e-6).
    /// `inner_solver` and `inner_options` follow the inner-solver rule of `inner`.
    fn read(value: &Value) -> BridgeResult<Self> {
        let mut options = Self::default();
        options.inner_solver = inner(value, options.inner_solver)?;
        for (name, value) in Args::options(
            value,
            "augmented-lagrangian",
            &method_keys(
                &[
                    "initial_penalty",
                    "maximum_penalty",
                    "penalty_growth",
                    "required_progress",
                    "stationarity_tolerance",
                    "complementarity_tolerance",
                    "convergence_callback_tolerance",
                    "inner_solver",
                    "inner_options",
                    "reuse_observations",
                    "retain_inner_results",
                ],
                &[],
            ),
        )? {
            match name.as_str() {
                "common" => options.common = common(value, options.common)?,
                "initial_penalty" => options.initial_penalty = FromValue::read(value)?,
                "maximum_penalty" => options.maximum_penalty = FromValue::read(value)?,
                "penalty_growth" => options.penalty_growth = FromValue::read(value)?,
                "required_progress" => options.required_progress = FromValue::read(value)?,
                "stationarity_tolerance" => {
                    options.stationarity_tolerance = FromValue::read(value)?
                }
                "complementarity_tolerance" => {
                    options.complementarity_tolerance = FromValue::read(value)?
                }
                "convergence_callback_tolerance" => {
                    options.convergence_callback_tolerance = FromValue::read(value)?
                }
                "inner_solver" | "inner_options" => {}
                "reuse_observations" => options.reuse_observations = FromValue::read(value)?,
                "retain_inner_results" => options.retain_inner_results = FromValue::read(value)?,
                _ => unreachable!("validated augmented Lagrangian option"),
            }
        }
        Ok(options)
    }
}

impl FromValue for SlpOptions {
    /// Read the SLP controls over `SlpOptions::default()`.
    ///
    /// `common` starts from the common defaults of the method (100 outer iterations). A supplied
    /// `simplex_options` record starts from the SLP simplex default (feasibility and optimality
    /// tolerances 1e-6), not from the generic `SimplexOptions::default()` (1e-10).
    fn read(value: &Value) -> BridgeResult<Self> {
        let mut options = Self::default();
        for (name, value) in Args::options(
            value,
            "slp",
            &method_keys(
                &[
                    "move_limit",
                    "relative_move_limit",
                    "move_limit_update",
                    "minimum_move_limit",
                    "initial_penalty_weight",
                    "optimality_tolerance",
                    "simplex_options",
                ],
                &[CHECK_KEYS, SWEEP_KEYS],
            ),
        )? {
            match name.as_str() {
                "common" => options.common = common(value, options.common)?,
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
                "objective_tolerance" => options.objective_tolerance = FromValue::read(value)?,
                "objective_relative_tolerance" => {
                    options.objective_relative_tolerance = FromValue::read(value)?
                }
                "stationarity" => options.stationarity = FromValue::read(value)?,
                "typical_x" => options.typical_x = FromValue::read(value)?,
                "use_relative_step_size" => {
                    options.use_relative_step_size = FromValue::read(value)?
                }
                "evaluation_batch_size" => options.evaluation_batch_size = FromValue::read(value)?,
                "gradient_relative_points" => {
                    options.gradient_relative_points = FromValue::read(value)?
                }
                "jacobian_relative_points" => {
                    options.jacobian_relative_points = FromValue::read(value)?
                }
                "retain_derivative_records" => {
                    options.retain_derivative_records = FromValue::read(value)?
                }
                "retain_derivatives" => options.retain_derivatives = FromValue::read(value)?,
                _ => unreachable!("validated SLP option"),
            }
        }
        Ok(options)
    }
}

impl FromValue for SqpOptions {
    /// Read the SQP controls over `SqpOptions::default()`.
    ///
    /// `common` starts from the common defaults of the method (100 outer iterations). `hessian` is
    /// one record; the `SqpHessian` reader states its keys.
    fn read(value: &Value) -> BridgeResult<Self> {
        let mut options = Self::default();
        for (name, value) in Args::options(
            value,
            "sqp",
            &method_keys(
                &[
                    "hessian",
                    "curvature_policy",
                    "minimum_subproblem_curvature",
                    "normalize_direction",
                    "initial_inequality_multipliers",
                    "initial_equality_multipliers",
                    "quadratic_program_options",
                    "line_search_options",
                ],
                &[CHECK_KEYS, SWEEP_KEYS],
            ),
        )? {
            match name.as_str() {
                "common" => options.common = common(value, options.common)?,
                "hessian" => options.hessian = FromValue::read(value)?,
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
                "objective_tolerance" => options.objective_tolerance = FromValue::read(value)?,
                "objective_relative_tolerance" => {
                    options.objective_relative_tolerance = FromValue::read(value)?
                }
                "stationarity" => options.stationarity = FromValue::read(value)?,
                "typical_x" => options.typical_x = FromValue::read(value)?,
                "use_relative_step_size" => {
                    options.use_relative_step_size = FromValue::read(value)?
                }
                "evaluation_batch_size" => options.evaluation_batch_size = FromValue::read(value)?,
                "gradient_relative_points" => {
                    options.gradient_relative_points = FromValue::read(value)?
                }
                "jacobian_relative_points" => {
                    options.jacobian_relative_points = FromValue::read(value)?
                }
                "retain_derivative_records" => {
                    options.retain_derivative_records = FromValue::read(value)?
                }
                "retain_derivatives" => options.retain_derivatives = FromValue::read(value)?,
                _ => unreachable!("validated SQP option"),
            }
        }
        Ok(options)
    }
}

/// Direct feasible-step methods share the derivative controls and require a final check.
const FEASIBLE_STEP_KEYS: &[&str] = &[
    "tolerance",
    "stationarity",
    "typical_x",
    "use_relative_step_size",
    "evaluation_batch_size",
    "gradient_relative_points",
    "jacobian_relative_points",
    "retain_derivatives",
    "retain_evaluations",
];

named_enum!(MuStrategy { "monotone" => Monotone, "adaptive" => Adaptive });
named_enum!(interior_point::InteriorPointHessian {"exact"=>Exact,"bfgs"=>Bfgs,"lbfgs"=>Lbfgs});
named_enum!(trust_region_sqp::TrustRegionSqpHessian {"exact"=>Exact,"bfgs"=>Bfgs,"sr1"=>Sr1});

/// Read controls common to smooth constrained methods over each solver's native defaults.
macro_rules! smooth_options {
    ($ty:ident, $name:literal, $($field:ident),+ $(,)?) => {
        impl FromValue for $ty {
            fn read(value:&Value)->BridgeResult<Self>{
                let mut options=Self::default();
                for (name,value) in Args::options(value,$name,&method_keys(&[$(stringify!($field)),+],&[FEASIBLE_STEP_KEYS]))? {
                    match name.as_str(){
                        "common" => options.common=common(value,options.common)?,
                        $(stringify!($field)=>options.$field=FromValue::read(value)?,)+
                        "tolerance"=>options.tolerance=FromValue::read(value)?,
                        "stationarity"=>options.stationarity=FromValue::read(value)?,
                        "typical_x"=>options.typical_x=FromValue::read(value)?,
                        "use_relative_step_size"=>options.use_relative_step_size=FromValue::read(value)?,
                        "evaluation_batch_size"=>options.evaluation_batch_size=FromValue::read(value)?,
                        "gradient_relative_points"=>options.gradient_relative_points=FromValue::read(value)?,
                        "jacobian_relative_points"=>options.jacobian_relative_points=FromValue::read(value)?,
                        "retain_derivatives"=>options.retain_derivatives=FromValue::read(value)?,
                        "retain_evaluations"=>options.retain_evaluations=FromValue::read(value)?,
                        _=>unreachable!("validated smooth solver option"),
                    }
                }
                Ok(options)
            }
        }
    };
}

smooth_options!(
    InteriorPointOptions,
    "interior-point",
    mu_strategy,
    initial_mu,
    hessian,
    memory,
    bound_push,
    constraint_tolerance,
    complementarity_tolerance,
    hessian_step,
    hessian_relative_points,
    two_probe_mixed_derivatives
);
smooth_options!(
    TrustRegionSqpOptions,
    "trust-region-sqp",
    mu_strategy,
    initial_mu,
    hessian,
    initial_radius,
    minimum_radius,
    maximum_radius,
    bound_push,
    constraint_tolerance,
    complementarity_tolerance,
    hessian_step,
    hessian_relative_points,
    two_probe_mixed_derivatives
);
smooth_options!(
    FilterSqpOptions,
    "filter-sqp",
    initial_radius,
    minimum_radius,
    maximum_radius,
    violation_reduction,
    objective_margin,
    sigma,
    quadratic_program_options
);
smooth_options!(
    ReducedHessianSqpOptions,
    "reduced-hessian-sqp",
    memory,
    elastic_weight,
    max_qp_iterations,
    max_backtracks
);
smooth_options!(
    GeneralizedReducedGradientOptions,
    "generalized-reduced-gradient",
    newton_tolerance,
    initial_step,
    max_backtracks,
    max_restorations
);
option_record!(CobyqaOptions,"cobyqa" {initial_radius,final_radius,n_interpolation_points,max_iterations,max_evaluations,retain_history,history_stride,history_limit,retain_model});

impl FromValue for FeasibleDirectionsOptions {
    fn read(value: &Value) -> BridgeResult<Self> {
        let mut options = Self::default();
        for (name, value) in Args::options(
            value,
            "feasible-directions",
            &method_keys(
                &[
                    "variant",
                    "push_off_factors",
                    "initial_epsilon",
                    "simplex_options",
                    "initial_step_size",
                    "max_line_search_iterations",
                    "retain_derivative_records",
                ],
                &[FEASIBLE_STEP_KEYS],
            ),
        )? {
            match name.as_str() {
                "common" => options.common = common(value, options.common)?,
                "variant" => {
                    let name = value.as_text()?;
                    options.variant =
                        FeasibleDirectionsVariant::from_name(name).ok_or_else(|| {
                            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                                "variant",
                                name,
                                &FeasibleDirectionsVariant::ALL
                                    .map(FeasibleDirectionsVariant::as_str),
                            ))
                        })?;
                }
                "push_off_factors" => options.push_off_factors = FromValue::read(value)?,
                "initial_epsilon" => options.initial_epsilon = FromValue::read(value)?,
                "simplex_options" => {
                    options.simplex_options = overlay(&options.simplex_options, value)?
                }
                "initial_step_size" => options.initial_step_size = FromValue::read(value)?,
                "max_line_search_iterations" => {
                    options.max_line_search_iterations = FromValue::read(value)?
                }
                "retain_derivative_records" => {
                    options.retain_derivative_records = FromValue::read(value)?
                }
                "tolerance" => options.tolerance = FromValue::read(value)?,
                "stationarity" => options.stationarity = FromValue::read(value)?,
                "typical_x" => options.typical_x = FromValue::read(value)?,
                "use_relative_step_size" => {
                    options.use_relative_step_size = FromValue::read(value)?
                }
                "evaluation_batch_size" => options.evaluation_batch_size = FromValue::read(value)?,
                "gradient_relative_points" => {
                    options.gradient_relative_points = FromValue::read(value)?
                }
                "jacobian_relative_points" => {
                    options.jacobian_relative_points = FromValue::read(value)?
                }
                "retain_derivatives" => options.retain_derivatives = FromValue::read(value)?,
                "retain_evaluations" => options.retain_evaluations = FromValue::read(value)?,
                _ => unreachable!("validated feasible-directions option"),
            }
        }
        Ok(options)
    }
}

impl FromValue for GradientProjectionOptions {
    fn read(value: &Value) -> BridgeResult<Self> {
        let mut options = Self::default();
        for (name, value) in Args::options(
            value,
            "gradient-projection",
            &method_keys(
                &[
                    "active_tolerance",
                    "initial_step",
                    "max_backtracks",
                    "max_restorations",
                ],
                &[FEASIBLE_STEP_KEYS],
            ),
        )? {
            match name.as_str() {
                "common" => options.common = common(value, options.common)?,
                "active_tolerance" => options.active_tolerance = FromValue::read(value)?,
                "initial_step" => options.initial_step = FromValue::read(value)?,
                "max_backtracks" => options.max_backtracks = FromValue::read(value)?,
                "max_restorations" => options.max_restorations = FromValue::read(value)?,
                "tolerance" => options.tolerance = FromValue::read(value)?,
                "stationarity" => options.stationarity = FromValue::read(value)?,
                "typical_x" => options.typical_x = FromValue::read(value)?,
                "use_relative_step_size" => {
                    options.use_relative_step_size = FromValue::read(value)?
                }
                "evaluation_batch_size" => options.evaluation_batch_size = FromValue::read(value)?,
                "gradient_relative_points" => {
                    options.gradient_relative_points = FromValue::read(value)?
                }
                "jacobian_relative_points" => {
                    options.jacobian_relative_points = FromValue::read(value)?
                }
                "retain_derivatives" => options.retain_derivatives = FromValue::read(value)?,
                "retain_evaluations" => options.retain_evaluations = FromValue::read(value)?,
                _ => unreachable!("validated gradient-projection option"),
            }
        }
        Ok(options)
    }
}

impl FromValue for MovingAsymptotesOptions {
    /// Read the MMA controls over `MovingAsymptotesOptions::default()`.
    ///
    /// `common` starts from the common defaults of the method (1000 outer iterations).
    fn read(value: &Value) -> BridgeResult<Self> {
        let mut options = Self::default();
        for (name, value) in Args::options(
            value,
            "mma",
            &method_keys(
                &[
                    "initial_asymptote_fraction",
                    "asymptote_update",
                    "asymptote_relaxation_exponent",
                    "move_limit_fraction",
                    "asymptote_distance_bounds",
                    "raa0",
                    "globalization",
                    "approximation",
                    "max_inner_iterations",
                    "artificial_linear_cost",
                    "artificial_quadratic_cost",
                    "subproblem_tolerance",
                    "subproblem_max_iterations",
                ],
                &[CHECK_KEYS, SWEEP_KEYS],
            ),
        )? {
            match name.as_str() {
                "common" => options.common = common(value, options.common)?,
                "initial_asymptote_fraction" => {
                    options.initial_asymptote_fraction = FromValue::read(value)?
                }
                "asymptote_update" => options.asymptote_update = FromValue::read(value)?,
                "asymptote_relaxation_exponent" => {
                    options.asymptote_relaxation_exponent = FromValue::read(value)?
                }
                "move_limit_fraction" => options.move_limit_fraction = FromValue::read(value)?,
                "asymptote_distance_bounds" => {
                    options.asymptote_distance_bounds = FromValue::read(value)?
                }
                "raa0" => options.raa0 = FromValue::read(value)?,
                "globalization" => options.globalization = MmaGlobalization::read(value)?,
                "approximation" => {
                    let name = value.as_text()?;
                    options.approximation = MmaApproximation::from_name(name).ok_or_else(|| {
                        BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                            "approximation",
                            name,
                            &MmaApproximation::ALL.map(MmaApproximation::as_str),
                        ))
                    })?;
                }
                "max_inner_iterations" => options.max_inner_iterations = FromValue::read(value)?,
                "artificial_linear_cost" => {
                    options.artificial_linear_cost = FromValue::read(value)?
                }
                "artificial_quadratic_cost" => {
                    options.artificial_quadratic_cost = FromValue::read(value)?
                }
                "subproblem_tolerance" => options.subproblem_tolerance = FromValue::read(value)?,
                "subproblem_max_iterations" => {
                    options.subproblem_max_iterations = FromValue::read(value)?
                }
                "objective_tolerance" => options.objective_tolerance = FromValue::read(value)?,
                "objective_relative_tolerance" => {
                    options.objective_relative_tolerance = FromValue::read(value)?
                }
                "stationarity" => options.stationarity = FromValue::read(value)?,
                "typical_x" => options.typical_x = FromValue::read(value)?,
                "use_relative_step_size" => {
                    options.use_relative_step_size = FromValue::read(value)?
                }
                "evaluation_batch_size" => options.evaluation_batch_size = FromValue::read(value)?,
                "gradient_relative_points" => {
                    options.gradient_relative_points = FromValue::read(value)?
                }
                "jacobian_relative_points" => {
                    options.jacobian_relative_points = FromValue::read(value)?
                }
                "retain_derivative_records" => {
                    options.retain_derivative_records = FromValue::read(value)?
                }
                "retain_derivatives" => options.retain_derivatives = FromValue::read(value)?,
                _ => unreachable!("validated MMA option"),
            }
        }
        Ok(options)
    }
}

/// Read the penalty or barrier controls over `PenaltyOptions::default()`.
///
/// Input: `barrier` selects the mode, and `value` is the method record. `common` starts from the
/// common defaults of the method (100 outer iterations). A host callback in `penalty_function`
/// (penalty only), `barrier_function` (barrier only), or `equality_penalty_function` replaces the
/// native formula; None keeps the native squared penalty, natural-log barrier `-log(-c)`, and
/// squared equality penalty. Errors: a key that the selected mode does not read.
fn penalty_options(
    barrier: bool,
    value: &Value,
    callbacks: &Rc<Callbacks>,
) -> BridgeResult<PenaltyOptions> {
    let mut options = PenaltyOptions {
        mode: if barrier {
            PenaltyMode::Barrier
        } else {
            PenaltyMode::Exterior
        },
        ..Default::default()
    };
    options.inner_solver = inner(value, options.inner_solver)?;
    let host_function = |value: &Value| {
        (!matches!(value, Value::None))
            .then(|| transform(value, callbacks))
            .transpose()
    };
    let mode_function = if barrier {
        "barrier_function"
    } else {
        "penalty_function"
    };
    for (name, value) in Args::options(
        value,
        if barrier { "barrier" } else { "penalty" },
        &method_keys(
            &[
                "initial_penalty_factor",
                "factor_reduction",
                "duality_gap_tolerance",
                mode_function,
                "equality_penalty_function",
                "inner_solver",
                "inner_options",
                "reuse_observations",
                "retain_inner_results",
            ],
            &[CHECK_KEYS],
        ),
    )? {
        match name.as_str() {
            "common" => options.common = common(value, options.common)?,
            "initial_penalty_factor" => options.initial_penalty_factor = f64::read(value)?,
            "factor_reduction" => options.factor_reduction = f64::read(value)?,
            "duality_gap_tolerance" => options.duality_gap_tolerance = f64::read(value)?,
            "penalty_function" => options.penalty_function = host_function(value)?,
            "barrier_function" => options.barrier_function = host_function(value)?,
            "equality_penalty_function" => {
                options.equality_penalty_function = host_function(value)?
            }
            "inner_solver" | "inner_options" => {}
            "reuse_observations" => options.reuse_observations = bool::read(value)?,
            "retain_inner_results" => options.retain_inner_results = bool::read(value)?,
            "objective_tolerance" => options.objective_tolerance = f64::read(value)?,
            "objective_relative_tolerance" => {
                options.objective_relative_tolerance = f64::read(value)?
            }
            "stationarity" => options.stationarity = FromValue::read(value)?,
            "typical_x" => options.typical_x = CoordinateControl::read(value)?,
            "use_relative_step_size" => options.use_relative_step_size = bool::read(value)?,
            "evaluation_batch_size" => {
                options.evaluation_batch_size = Option::<usize>::read(value)?
            }
            _ => unreachable!("validated penalty option"),
        }
    }
    Ok(options)
}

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
    /// Every other value fails with the object error.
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
impl FromValue for MmaGlobalization {
    /// Read the shared trial acceptance rule.
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "globalization",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}
impl FromValue for DifferenceScheme {
    /// Read the `difference_scheme` name under the choice-name rule of `designopt_core::choice_names`.
    /// An unknown name fails with the canonical names.
    fn read(value: &Value) -> BridgeResult<Self> {
        let name = value.as_text()?;
        Self::from_name(name).ok_or_else(|| {
            BridgeError::invalid(designopt_core::choice_names::unknown_choice(
                "difference_scheme",
                name,
                &Self::ALL.map(Self::as_str),
            ))
        })
    }
}
impl FromValue for SqpCurvaturePolicy {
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
    apply_nonfinite_policy(args, constraints)
}

fn apply_nonfinite_policy<'a>(
    args: &Args,
    constraints: NonlinearConstraints<'a>,
) -> BridgeResult<NonlinearConstraints<'a>> {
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
            "control",
            "learning_period",
            "retain_adaptation",
            "crossover",
        ],
    )? {
        match name.as_str() {
            "seed" => settings.seed = u64::read(value)?,
            "population" => {
                super::population::population_options(value, &mut settings.options.population)?
            }
            "mutation_factor" => settings.options.mutation_factor = f64::read(value)?,
            "control" => settings.options.control = FromValue::read(value)?,
            "learning_period" => settings.options.learning_period = usize::read(value)?,
            "retain_adaptation" => settings.options.retain_adaptation = bool::read(value)?,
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
/// Input: the method default and a record with the quasi-Newton keys of the standalone
/// `optimize_gradient` options (without its `evaluation` key).
/// Output: the native inner settings. An omitted key keeps the method default, so the inner solve
/// keeps its tighter limits and its disabled records unless the record sets them.
fn quasi_newton_inner(
    mut settings: QuasiNewtonOptions,
    value: &Value,
) -> BridgeResult<QuasiNewtonOptions> {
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
            "typical_x",
            "gradient_relative_points",
            "use_relative_step_size",
            "evaluation_batch_size",
            "retain_derivative_records",
            "curvature_tolerance",
            "update",
            "inverse_update_form",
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
            "max_iterations" => settings.local.max_iterations = FromValue::read(value)?,
            "max_evaluations" => settings.local.max_evaluations = FromValue::read(value)?,
            "objective_tolerance" => settings.local.objective_tolerance = FromValue::read(value)?,
            "objective_relative_tolerance" => {
                settings.local.objective_relative_tolerance = FromValue::read(value)?
            }
            "gradient_tolerance" => settings.local.gradient_tolerance = FromValue::read(value)?,
            "gradient_step" => settings.local.gradient_step = FromValue::read(value)?,
            "typical_x" => settings.local.typical_x = FromValue::read(value)?,
            "gradient_relative_points" => {
                settings.local.gradient_relative_points = FromValue::read(value)?
            }
            "use_relative_step_size" => {
                settings.local.use_relative_step_size = FromValue::read(value)?
            }
            "evaluation_batch_size" => {
                settings.local.evaluation_batch_size = FromValue::read(value)?
            }
            "retain_derivative_records" => {
                settings.local.retain_derivative_records = FromValue::read(value)?
            }
            "curvature_tolerance" => settings.curvature_tolerance = FromValue::read(value)?,
            "update" => settings.update = FromValue::read(value)?,
            "inverse_update_form" => settings.inverse_update_form = Some(FromValue::read(value)?),
            "normalize_direction" => settings.local.normalize_direction = FromValue::read(value)?,
            "line_search" => settings.local.line_search = FromValue::read(value)?,
            "retain_history" => settings.local.retain_history = FromValue::read(value)?,
            "retain_derivatives" => settings.local.retain_derivatives = FromValue::read(value)?,
            "retain_line_search" => settings.local.retain_line_search = FromValue::read(value)?,
            "history_stride" => settings.local.history_stride = FromValue::read(value)?,
            "history_limit" => settings.local.history_limit = FromValue::read(value)?,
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

/// Read a `common` record over `options`, the common defaults of the selected method.
///
/// Input: a record with a subset of `max_iterations`, `max_evaluations`, `gradient_step`,
/// `jacobian_step`, `difference_scheme` (`central` or `one-sided`), `retain_history`,
/// `history_stride`, and `history_limit`. An omitted key keeps the method default. Errors: an
/// unknown key, a wrong kind, and an unknown `difference_scheme` name.
fn common(value: &Value, mut options: ConstrainedOptions) -> BridgeResult<ConstrainedOptions> {
    for (name, value) in Args::options(
        value,
        "constrained common",
        &[
            "max_iterations",
            "max_evaluations",
            "gradient_step",
            "jacobian_step",
            "difference_scheme",
            "retain_history",
            "history_stride",
            "history_limit",
        ],
    )? {
        match name.as_str() {
            "max_iterations" => options.max_iterations = usize::read(value)?,
            "max_evaluations" => options.max_evaluations = Option::<usize>::read(value)?,
            "gradient_step" => options.gradient_step = f64::read(value)?,
            "jacobian_step" => options.jacobian_step = f64::read(value)?,
            "difference_scheme" => options.difference_scheme = DifferenceScheme::read(value)?,
            "retain_history" => options.retain_history = bool::read(value)?,
            "history_stride" => options.history_stride = usize::read(value)?,
            "history_limit" => options.history_limit = Option::<usize>::read(value)?,
            _ => unreachable!("validated common control"),
        }
    }
    Ok(options)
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
    "feasible-directions",
    "interior-point",
    "trust-region-sqp",
    "filter-sqp",
    "reduced-hessian-sqp",
    "generalized-reduced-gradient",
    "cobyqa",
    "gradient-projection",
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
    let callbacks = Rc::new(Callbacks::new(context));
    // Each reader starts from the native default of the selected method and rejects a key that
    // the method does not read.
    enum MethodOptions {
        FeasibleDirections(FeasibleDirectionsOptions),
        InteriorPoint(InteriorPointOptions),
        TrustRegionSqp(TrustRegionSqpOptions),
        FilterSqp(FilterSqpOptions),
        ReducedHessianSqp(ReducedHessianSqpOptions),
        GeneralizedReducedGradient(GeneralizedReducedGradientOptions),
        Cobyqa(CobyqaOptions),
        GradientProjection(GradientProjectionOptions),
        AugmentedLagrangian(AugmentedLagrangianOptions),
        Slp(SlpOptions),
        Sqp(SqpOptions),
        MovingAsymptotes(MovingAsymptotesOptions),
        Penalty(PenaltyOptions),
    }
    let settings = match method {
        "feasible-directions" => {
            MethodOptions::FeasibleDirections(FeasibleDirectionsOptions::read(&settings_value)?)
        }
        "interior-point" => {
            MethodOptions::InteriorPoint(InteriorPointOptions::read(&settings_value)?)
        }
        "trust-region-sqp" => {
            MethodOptions::TrustRegionSqp(TrustRegionSqpOptions::read(&settings_value)?)
        }
        "filter-sqp" => MethodOptions::FilterSqp(FilterSqpOptions::read(&settings_value)?),
        "reduced-hessian-sqp" => {
            MethodOptions::ReducedHessianSqp(ReducedHessianSqpOptions::read(&settings_value)?)
        }
        "generalized-reduced-gradient" => MethodOptions::GeneralizedReducedGradient(
            GeneralizedReducedGradientOptions::read(&settings_value)?,
        ),
        "cobyqa" => MethodOptions::Cobyqa(super::subplex::options_from_value(
            Some(&settings_value),
            &callbacks,
            |o: &mut CobyqaOptions, evaluation| o.evaluation = evaluation,
        )?),
        "gradient-projection" => {
            MethodOptions::GradientProjection(GradientProjectionOptions::read(&settings_value)?)
        }
        "augmented-lagrangian" => {
            MethodOptions::AugmentedLagrangian(AugmentedLagrangianOptions::read(&settings_value)?)
        }
        "slp" => MethodOptions::Slp(SlpOptions::read(&settings_value)?),
        "sqp" => MethodOptions::Sqp(SqpOptions::read(&settings_value)?),
        "mma" => MethodOptions::MovingAsymptotes(MovingAsymptotesOptions::read(&settings_value)?),
        _ => MethodOptions::Penalty(penalty_options(
            method == "barrier",
            &settings_value,
            &callbacks,
        )?),
    };
    let objective = args.callback("objective")?;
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
    let mut residual = args
        .optional("constraints")
        .map(Value::as_callback)
        .transpose()?
        .map(|callback| HostConstraints {
            callbacks: &callbacks,
            callback,
            vectorized: rows,
        });
    let mut empty =
        |_: ArrayView1<'_, f64>| ConstraintResiduals::new(Array1::zeros(0), Array1::zeros(0));
    let mut nonlinear = match residual.as_mut() {
        Some(residual) => nonlinear_constraints(args, residual)?,
        None if matches!(
            method,
            "feasible-directions"
                | "gradient-projection"
                | "interior-point"
                | "trust-region-sqp"
                | "filter-sqp"
                | "reduced-hessian-sqp"
                | "generalized-reduced-gradient"
                | "cobyqa"
        ) =>
        {
            reject_unused_tolerances(args)?;
            apply_nonfinite_policy(args, NonlinearConstraints::bound_only(&mut empty))?
        }
        None => {
            return Err(BridgeError::invalid(format!(
                "{method} requires a constraints callback"
            )));
        }
    };
    let mut observer = |record: &ConstrainedIteration| {
        callbacks.observe(progress.expect("supplied progress"), record.value())
    };
    let progress = progress.map(|_| &mut observer as &mut ConstrainedProgressCallback<'_>);
    let result = super::constrained_callbacks::with_callbacks(
        args.optional("callbacks"),
        &domain,
        &callbacks,
        |hooks| match &settings {
            MethodOptions::FeasibleDirections(options) => feasible_directions_with_callbacks(
                &mut scalar,
                initial.view(),
                &domain,
                &mut nonlinear,
                options,
                hooks,
                progress,
            ),
            MethodOptions::InteriorPoint(options) => interior_point_with_callbacks(
                &mut scalar,
                initial.view(),
                &domain,
                &mut nonlinear,
                options,
                hooks,
                progress,
            ),
            MethodOptions::TrustRegionSqp(options) => trust_region_sqp_with_callbacks(
                &mut scalar,
                initial.view(),
                &domain,
                &mut nonlinear,
                options,
                hooks,
                progress,
            ),
            MethodOptions::FilterSqp(options) => filter_sqp_with_callbacks(
                &mut scalar,
                initial.view(),
                &domain,
                &mut nonlinear,
                options,
                hooks,
                progress,
            ),
            MethodOptions::ReducedHessianSqp(options) => reduced_hessian_sqp_with_callbacks(
                &mut scalar,
                initial.view(),
                &domain,
                &mut nonlinear,
                options,
                hooks,
                progress,
            ),
            MethodOptions::GeneralizedReducedGradient(options) => {
                generalized_reduced_gradient_with_callbacks(
                    &mut scalar,
                    initial.view(),
                    &domain,
                    &mut nonlinear,
                    options,
                    hooks,
                    progress,
                )
            }
            MethodOptions::Cobyqa(options) => cobyqa(
                &mut scalar,
                initial.view(),
                &domain,
                &mut nonlinear,
                options,
                progress,
            ),
            MethodOptions::GradientProjection(options) => gradient_projection_with_callbacks(
                &mut scalar,
                initial.view(),
                &domain,
                &mut nonlinear,
                options,
                hooks,
                progress,
            ),
            MethodOptions::AugmentedLagrangian(options) => augmented_lagrangian_with_callbacks(
                &mut scalar,
                initial.view(),
                &domain,
                &mut nonlinear,
                options,
                hooks,
                progress,
            ),
            MethodOptions::Slp(options) => sequential_linear_programming_with_callbacks(
                &mut scalar,
                initial.view(),
                &domain,
                &mut nonlinear,
                options,
                hooks,
                progress,
            ),
            MethodOptions::Sqp(options) => sequential_quadratic_programming_with_callbacks(
                &mut scalar,
                initial.view(),
                &domain,
                &mut nonlinear,
                options,
                hooks,
                progress,
            ),
            MethodOptions::MovingAsymptotes(options) => method_of_moving_asymptotes_with_callbacks(
                &mut scalar,
                initial.view(),
                &domain,
                &mut nonlinear,
                options,
                hooks,
                progress,
            ),
            MethodOptions::Penalty(options) => penalty_barrier_with_callbacks(
                &mut scalar,
                initial.view(),
                &domain,
                &mut nonlinear,
                options,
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
                p("constraints", K::Any),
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
        "Select native penalty, barrier, augmented Lagrangian, SLP, SQP, moving asymptotes, feasible-directions, gradient-projection, interior-point, trust-region-sqp, filter-sqp, reduced-hessian-sqp, generalized-reduced-gradient or cobyqa. The last eight methods accept constraints=None for bounds alone. With hessian='exact', interior-point and trust-region-sqp accept callbacks.lagrangian_hessian(x, inequality_multipliers, equality_multipliers) for the dense Hessian of the Lagrangian. Feasible directions and gradient projection accept gradient and jacobian callbacks. Feasible directions accepts only inequalities. Their steps report feasible_directions or gradient_projection diagnostics. Projection returns kkt residuals and multipliers when available. Preserve original physical callbacks, shared budgets, separate inner merit counts, solver_status, feasible=None, retained witnesses, and diagnostics. Scalar derivative/inner scopes expose point.objective; Jacobian scopes expose point.constraints. With vectorized=True the objective and constraints receive one matrix of design rows per call; the objective returns one value per row and the constraints return one residual reply per row. Derivative stencils and inner generations then form one call per channel. callbacks.convergence receives one state record {iteration, point, starting_point, objective_value, starting_objective_value, tolerance, constraints} and returns a Boolean stop request. The common options accept objective_relative_tolerance, gradient_relative_points, jacobian_relative_points, typical_x, use_relative_step_size, evaluation_batch_size, retain_derivative_records, retain_derivatives, and retain_inner_results; penalty and barrier accept equality_penalty_function (a host transform of the equality residual row); None for penalty_function, barrier_function, or equality_penalty_function keeps the native formula (squared penalty, natural-log barrier, squared equality penalty). The quasi-newton inner_options accept the quasi-newton keys of the optimize_gradient options (not evaluation) over the inner defaults. common.difference_scheme selects the iteration stencil: central (default) or one-sided, which halves the probe rows with O(h) error and keeps the steps, so iterates and statuses can change (see the native DifferenceScheme). For MMA, globalization='conservative' retries underestimated rows up to max_inner_iterations times (default 30). The default 'none' solves one subproblem. Use approximation='quadratic' with conservative globalization for the coupled dual solve. The default 'mma' keeps reciprocal terms. The moving_asymptotes record reports objective_change, feasible, inner_iterations, rho, and monotonicity_verified. Results report constraint_violation and stationarity_evidence; iterations report augmented_lagrangian, linearization, and the optional derivative records.",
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
