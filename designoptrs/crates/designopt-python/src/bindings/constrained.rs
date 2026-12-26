//! Constrained optimization, feasible-start recovery, and constrained stationarity checks.

use super::{
    RealArray1, RealArray2, callback_failure, counts_to_python, extract_point_bounds, native_error,
};
use designopt_core::{DesignOptError, Result};
use designopt_point::PatternSearchOptions;
use designopt_point::cobyqa::{CobyqaOptions, cobyqa};
use designopt_point::constrained::barrier::MuStrategy;
use designopt_point::constrained::feasible_directions::{
    FeasibleDirectionsOptions, FeasibleDirectionsVariant, feasible_directions_with_callbacks,
};
use designopt_point::constrained::gradient_projection::{
    GradientProjectionOptions, gradient_projection_with_callbacks,
};
use designopt_point::constrained::{
    AugmentedLagrangianOptions, ConstrainedInnerResult, ConstrainedInnerSolver,
    ConstrainedIteration, ConstrainedOptimizationResult, ConstrainedOptions, ConstraintResiduals,
    DifferenceScheme, FeasibleStartOptions, FeasibleStartResult, InnerDifferentialEvolution,
    MmaApproximation, MmaGlobalization, MovingAsymptotesOptions, NonlinearConstraints,
    PenaltyFunction, PenaltyMode, PenaltyOptions, SlpOptions, SqpCurvaturePolicy, SqpHessian,
    SqpOptions, StationarityOptions,
};
use designopt_point::filter_sqp::{FilterSqpOptions, filter_sqp_with_callbacks};
use designopt_point::generalized_reduced_gradient::{
    GeneralizedReducedGradientOptions, generalized_reduced_gradient_with_callbacks,
};
use designopt_point::gradient_methods::GradientMethodOptions;
use designopt_point::interior_point::{
    InteriorPointHessian, InteriorPointOptions, interior_point_with_callbacks,
};
use designopt_point::merit::EvaluationOptions;
use designopt_point::reduced_hessian_sqp::{
    ReducedHessianSqpOptions, reduced_hessian_sqp_with_callbacks,
};
use designopt_point::trust_region_sqp::{
    TrustRegionSqpHessian, TrustRegionSqpOptions, trust_region_sqp_with_callbacks,
};
use ndarray::{Array1, ArrayView1};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::{cell::RefCell, rc::Rc};

/// Constraint residuals of one design.
///
/// An inequality residual c holds when c <= tolerance, and an equality residual h when |h| <= tolerance.
///
/// NaN is invalid. A positive-infinity inequality residual rejects the design; negative infinity marks the
/// inequality inactive. An infinite equality residual of either sign rejects the design.
#[pyclass(name = "ConstraintResiduals", frozen, module = "designoptrs")]
pub(super) struct PyConstraintResiduals {
    pub(super) inner: ConstraintResiduals,
}

#[pymethods]
impl PyConstraintResiduals {
    /// Copy the optional one-dimensional residual groups; an absent group is empty. NaN raises `RuntimeError`.
    #[new]
    #[pyo3(signature = (inequality=None, equality=None))]
    fn new(inequality: Option<RealArray1>, equality: Option<RealArray1>) -> PyResult<Self> {
        Ok(Self {
            inner: ConstraintResiduals::new(
                inequality
                    .map(|array| array.0)
                    .unwrap_or_else(|| Array1::zeros(0)),
                equality
                    .map(|array| array.0)
                    .unwrap_or_else(|| Array1::zeros(0)),
            )
            .map_err(native_error)?,
        })
    }
    /// Return a copy of the inequality residuals.
    #[getter]
    fn inequality<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.inequality.to_owned().into_pyarray(py)
    }
    /// Return a copy of the equality residuals.
    #[getter]
    fn equality<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.equality.to_owned().into_pyarray(py)
    }
    /// Return the maximum positive inequality or absolute equality residual before tolerances.
    #[getter]
    fn violation(&self) -> f64 {
        self.inner.violation()
    }
}

/// Copy one inner differential-evolution result.
///
/// A subproblem draws from a stream of the base seed, so the result holds no seed.
fn inner_population_to_python<'py>(
    py: Python<'py>,
    result: &designopt_point::population::PopulationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let data = super::population::result_to_python(py, result, "differential-evolution", 0)?;
    data.del_item("seed")?;
    Ok(data)
}

/// Overlay differential-evolution controls and the base seed onto the inner defaults.
fn differential_evolution_inner(
    mut settings: InnerDifferentialEvolution,
    dictionary: &Bound<'_, PyDict>,
) -> PyResult<InnerDifferentialEvolution> {
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "seed" => settings.seed = super::scalars::checked_extract(&value)?,
            "population" => super::population::population_options(
                value.cast::<PyDict>()?,
                &mut settings.options.population,
            )?,
            "control" => {
                settings.options.control = super::population::differential_control(&value)?
            }
            "learning_period" => {
                settings.options.learning_period = super::scalars::checked_extract(&value)?
            }
            "retain_adaptation" => {
                settings.options.retain_adaptation = super::scalars::checked_extract(&value)?
            }
            "mutation_factor" => {
                settings.options.mutation_factor = super::scalars::checked_extract(&value)?
            }
            "crossover_probability" => {
                settings.options.crossover_probability = super::scalars::checked_extract(&value)?
            }
            "crossover" => {
                settings.options.crossover = match designopt_core::choice!(
                    value.extract::<String>()?.as_str(),
                    ["whole-vector", "binomial"]
                ) {
                    Some("whole-vector") => {
                        designopt_point::population::DifferentialCrossover::WholeVector
                    }
                    Some("binomial") => {
                        designopt_point::population::DifferentialCrossover::Binomial
                    }
                    _ => {
                        return Err(PyValueError::new_err(
                            "differential crossover must be whole-vector or binomial",
                        ));
                    }
                }
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown inner differential evolution option: {name}"
                )));
            }
        }
    }
    Ok(settings)
}

/// Read the inner solver selection before its overrides, whatever the dictionary order.
///
/// `current` is the method default; None lets the native method select its own solver. Differential
/// evolution reads `seed` from `inner_options`. Other inner options need a named solver.
fn inner_solver(
    dictionary: &Bound<'_, PyDict>,
    mut solver: Option<ConstrainedInnerSolver>,
) -> PyResult<Option<ConstrainedInnerSolver>> {
    if let Some(kind) = dictionary.get_item("inner_solver")?
        && !kind.is_none()
    {
        solver = Some(
            match designopt_core::choice!(
                kind.extract::<String>()?.as_str(),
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
                    return Err(PyValueError::new_err(
                        "inner_solver must be differential-evolution, quasi-newton, limited-memory-bfgs, or pattern-search",
                    ));
                }
            },
        );
    }
    if let Some(inner) = dictionary.get_item("inner_options")? {
        let inner = inner.cast::<PyDict>()?;
        let Some(selected) = solver else {
            return Err(PyValueError::new_err(
                "inner_options needs a named inner_solver",
            ));
        };
        solver = Some(match selected {
            ConstrainedInnerSolver::DifferentialEvolution(settings) => {
                ConstrainedInnerSolver::DifferentialEvolution(differential_evolution_inner(
                    settings, inner,
                )?)
            }
            ConstrainedInnerSolver::QuasiNewton(settings) => {
                let options = super::gradient::method_options_onto(
                    Some(inner),
                    GradientMethodOptions::QuasiNewton(settings),
                )?;
                let GradientMethodOptions::QuasiNewton(settings) = options else {
                    unreachable!("the quasi-Newton options keep their variant")
                };
                ConstrainedInnerSolver::QuasiNewton(settings)
            }
            ConstrainedInnerSolver::LimitedMemoryBfgs(settings) => {
                ConstrainedInnerSolver::LimitedMemoryBfgs(super::point::options_from_python(
                    Some(inner),
                    settings,
                )?)
            }
            ConstrainedInnerSolver::PatternSearch(settings) => {
                ConstrainedInnerSolver::PatternSearch(super::pattern::options_from_python(
                    Some(inner),
                    settings,
                )?)
            }
        });
    }
    Ok(solver)
}

/// Apply the `nonfinite_policy` name: "error" (default) or "reject"; another name raises `ValueError`.
pub(super) fn apply_nonfinite_policy<'a>(
    constraints: NonlinearConstraints<'a>,
    policy: &str,
) -> PyResult<NonlinearConstraints<'a>> {
    match designopt_core::choice!(policy, ["error", "reject"]) {
        Some("error") => Ok(constraints),
        Some("reject") => Ok(constraints.with_rejection()),
        _ => Err(PyValueError::new_err(
            "nonfinite_policy must be error or reject",
        )),
    }
}

/// Read the `common` dictionary over `options`, the common defaults of the selected method.
///
/// Keys: `max_iterations`, `max_evaluations`, `gradient_step`, `jacobian_step`, `difference_scheme`
/// (`central` or `one-sided`), `retain_history`, `history_stride`, and `history_limit`. An omitted key
/// keeps the method default. An unknown key or `difference_scheme` name raises `ValueError`.
fn common_options(
    dictionary: &Bound<'_, PyDict>,
    mut options: ConstrainedOptions,
) -> PyResult<ConstrainedOptions> {
    let Some(dictionary) = dictionary.get_item("common")? else {
        return Ok(options);
    };
    for (key, value) in dictionary.cast::<PyDict>()? {
        let name: String = key.extract()?;
        match name.as_str() {
            "max_iterations" => options.max_iterations = super::scalars::checked_extract(&value)?,
            "max_evaluations" => options.max_evaluations = super::scalars::checked_extract(&value)?,
            "gradient_step" => options.gradient_step = super::scalars::checked_extract(&value)?,
            "jacobian_step" => options.jacobian_step = super::scalars::checked_extract(&value)?,
            "difference_scheme" => {
                let name: String = value.extract()?;
                options.difference_scheme =
                    DifferenceScheme::from_name(&name).ok_or_else(|| {
                        PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                            "difference_scheme",
                            &name,
                            &DifferenceScheme::ALL.map(DifferenceScheme::as_str),
                        ))
                    })?;
            }
            "retain_history" => options.retain_history = super::scalars::checked_extract(&value)?,
            "history_stride" => options.history_stride = super::scalars::checked_extract(&value)?,
            "history_limit" => options.history_limit = super::scalars::checked_extract(&value)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown constrained common option: {name}"
                )));
            }
        }
    }
    Ok(options)
}

/// Read one final-check key into `$options`, a method options record with the check fields.
///
/// The penalty, barrier, SLP, SQP, and MMA records hold these fields. The expression is `false` for another
/// key.
macro_rules! check_option {
    ($options:expr, $name:expr, $value:expr) => {
        match $name {
            "objective_tolerance" => {
                $options.objective_tolerance = super::scalars::checked_extract($value)?;
                true
            }
            "objective_relative_tolerance" => {
                $options.objective_relative_tolerance = super::scalars::checked_extract($value)?;
                true
            }
            "stationarity" => {
                $options.stationarity = if $value.is_none() {
                    None
                } else {
                    Some(stationarity_options($value.cast::<PyDict>()?)?)
                };
                true
            }
            "typical_x" => {
                $options.typical_x =
                    super::optimization_utilities::coordinate_control($value, "typical_x")?;
                true
            }
            "use_relative_step_size" => {
                $options.use_relative_step_size = super::scalars::checked_extract($value)?;
                true
            }
            "evaluation_batch_size" => {
                $options.evaluation_batch_size = super::scalars::checked_extract($value)?;
                true
            }
            _ => false,
        }
    };
}

/// Read one derivative-sweep key into `$options`, a method options record with the sweep fields.
///
/// The SLP, SQP, and MMA records hold these fields. The expression is `false` for another key.
macro_rules! sweep_option {
    ($options:expr, $name:expr, $value:expr) => {
        match $name {
            "gradient_relative_points" => {
                $options.gradient_relative_points =
                    super::optimization_utilities::relative_points($value)?;
                true
            }
            "jacobian_relative_points" => {
                $options.jacobian_relative_points =
                    super::optimization_utilities::relative_points($value)?;
                true
            }
            "retain_derivative_records" => {
                $options.retain_derivative_records = super::scalars::checked_extract($value)?;
                true
            }
            "retain_derivatives" => {
                $options.retain_derivatives = super::scalars::checked_extract($value)?;
                true
            }
            _ => false,
        }
    };
}

/// Both feasible-step methods require a stationarity check and use one absolute tolerance.
macro_rules! feasible_step_option {
    ($options:expr, $method:literal, $name:expr, $value:expr) => {
        match $name {
            "common" => {}
            "tolerance" => $options.tolerance = super::scalars::checked_extract($value)?,
            "stationarity" => {
                if $value.is_none() {
                    return Err(PyValueError::new_err(
                        "stationarity must be a settings dictionary",
                    ));
                }
                $options.stationarity = stationarity_options($value.cast::<PyDict>()?)?;
            }
            "typical_x" => {
                $options.typical_x =
                    super::optimization_utilities::coordinate_control($value, "typical_x")?
            }
            "use_relative_step_size" => {
                $options.use_relative_step_size = super::scalars::checked_extract($value)?
            }
            "evaluation_batch_size" => {
                $options.evaluation_batch_size = super::scalars::checked_extract($value)?
            }
            "gradient_relative_points" => {
                $options.gradient_relative_points =
                    super::optimization_utilities::relative_points($value)?
            }
            "jacobian_relative_points" => {
                $options.jacobian_relative_points =
                    super::optimization_utilities::relative_points($value)?
            }
            "retain_derivatives" => {
                $options.retain_derivatives = super::scalars::checked_extract($value)?
            }
            "retain_evaluations" => {
                $options.retain_evaluations = super::scalars::checked_extract($value)?
            }
            other => return Err(unknown_option($method, other)),
        }
    };
}

/// Read direction-search controls and preserve the solver's simplex history default.
pub(super) fn feasible_directions_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<FeasibleDirectionsOptions> {
    let mut options = FeasibleDirectionsOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    options.common = common_options(dictionary, options.common)?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        let value = &value;
        match name.as_str() {
            "variant" => {
                let name: String = value.extract()?;
                options.variant = FeasibleDirectionsVariant::from_name(&name).ok_or_else(|| {
                    PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                        "variant",
                        &name,
                        &FeasibleDirectionsVariant::ALL.map(FeasibleDirectionsVariant::as_str),
                    ))
                })?;
            }
            "push_off_factors" => {
                options.push_off_factors = if value.is_none() {
                    None
                } else {
                    Some(super::optimization_utilities::coordinate_control(
                        value,
                        "push_off_factors",
                    )?)
                };
            }
            "initial_epsilon" => options.initial_epsilon = super::scalars::checked_extract(value)?,
            "simplex_options" => {
                options.simplex_options = super::programming::simplex_options(
                    Some(value.cast::<PyDict>()?),
                    options.simplex_options,
                )?
            }
            "initial_step_size" => {
                options.initial_step_size = super::scalars::checked_extract(value)?
            }
            "max_line_search_iterations" => {
                options.max_line_search_iterations = super::scalars::checked_extract(value)?
            }
            "retain_derivative_records" => {
                options.retain_derivative_records = super::scalars::checked_extract(value)?
            }
            other => feasible_step_option!(options, "feasible-directions", other, value),
        }
    }
    Ok(options)
}

/// Read projection, backtracking and restoration limits over the native defaults.
pub(super) fn gradient_projection_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<GradientProjectionOptions> {
    let mut options = GradientProjectionOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    options.common = common_options(dictionary, options.common)?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        let value = &value;
        match name.as_str() {
            "active_tolerance" => {
                options.active_tolerance = super::scalars::checked_extract(value)?
            }
            "initial_step" => options.initial_step = super::scalars::checked_extract(value)?,
            "max_backtracks" => options.max_backtracks = super::scalars::checked_extract(value)?,
            "max_restorations" => {
                options.max_restorations = super::scalars::checked_extract(value)?
            }
            other => feasible_step_option!(options, "gradient-projection", other, value),
        }
    }
    Ok(options)
}

/// Primal-dual interior point with a logarithmic barrier.
pub(super) fn interior_point_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<InteriorPointOptions> {
    let mut options = InteriorPointOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    options.common = common_options(dictionary, options.common)?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        let value = &value;
        match name.as_str() {
            "mu_strategy" => {
                options.mu_strategy = MuStrategy::from_name(&value.extract::<String>()?)
                    .ok_or_else(|| PyValueError::new_err("invalid interior-point mu_strategy"))?
            }
            "initial_mu" => options.initial_mu = super::scalars::checked_extract(value)?,
            "hessian" => {
                options.hessian = InteriorPointHessian::from_name(&value.extract::<String>()?)
                    .ok_or_else(|| PyValueError::new_err("invalid interior-point hessian"))?
            }
            "memory" => options.memory = super::scalars::checked_extract(value)?,
            "bound_push" => options.bound_push = super::scalars::checked_extract(value)?,
            "constraint_tolerance" => {
                options.constraint_tolerance = super::scalars::checked_extract(value)?
            }
            "complementarity_tolerance" => {
                options.complementarity_tolerance = super::scalars::checked_extract(value)?
            }
            "hessian_step" => options.hessian_step = super::scalars::checked_extract(value)?,
            "hessian_relative_points" => {
                options.hessian_relative_points =
                    super::optimization_utilities::relative_points(value)?
            }
            "two_probe_mixed_derivatives" => {
                options.two_probe_mixed_derivatives = super::scalars::checked_extract(value)?
            }
            other => feasible_step_option!(options, "interior-point", other, value),
        }
    }
    Ok(options)
}

/// Trust-region sequential quadratic programming with normal and tangential steps.
pub(super) fn trust_region_sqp_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<TrustRegionSqpOptions> {
    let mut options = TrustRegionSqpOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    options.common = common_options(dictionary, options.common)?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        let value = &value;
        match name.as_str() {
            "mu_strategy" => {
                options.mu_strategy = MuStrategy::from_name(&value.extract::<String>()?)
                    .ok_or_else(|| PyValueError::new_err("invalid trust-region-sqp mu_strategy"))?
            }
            "initial_mu" => options.initial_mu = super::scalars::checked_extract(value)?,
            "hessian" => {
                options.hessian = TrustRegionSqpHessian::from_name(&value.extract::<String>()?)
                    .ok_or_else(|| PyValueError::new_err("invalid trust-region-sqp hessian"))?
            }
            "initial_radius" => options.initial_radius = super::scalars::checked_extract(value)?,
            "minimum_radius" => options.minimum_radius = super::scalars::checked_extract(value)?,
            "maximum_radius" => options.maximum_radius = super::scalars::checked_extract(value)?,
            "bound_push" => options.bound_push = super::scalars::checked_extract(value)?,
            "constraint_tolerance" => {
                options.constraint_tolerance = super::scalars::checked_extract(value)?
            }
            "complementarity_tolerance" => {
                options.complementarity_tolerance = super::scalars::checked_extract(value)?
            }
            "hessian_step" => options.hessian_step = super::scalars::checked_extract(value)?,
            "hessian_relative_points" => {
                options.hessian_relative_points =
                    super::optimization_utilities::relative_points(value)?
            }
            "two_probe_mixed_derivatives" => {
                options.two_probe_mixed_derivatives = super::scalars::checked_extract(value)?
            }
            other => feasible_step_option!(options, "trust-region-sqp", other, value),
        }
    }
    Ok(options)
}

/// Filter acceptance by constraint violation or objective improvement.
pub(super) fn filter_sqp_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<FilterSqpOptions> {
    let mut options = FilterSqpOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    options.common = common_options(dictionary, options.common)?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        let value = &value;
        match name.as_str() {
            "initial_radius" => options.initial_radius = super::scalars::checked_extract(value)?,
            "minimum_radius" => options.minimum_radius = super::scalars::checked_extract(value)?,
            "maximum_radius" => options.maximum_radius = super::scalars::checked_extract(value)?,
            "violation_reduction" => {
                options.violation_reduction = super::scalars::checked_extract(value)?
            }
            "objective_margin" => {
                options.objective_margin = super::scalars::checked_extract(value)?
            }
            "sigma" => options.sigma = super::scalars::checked_extract(value)?,
            "quadratic_program_options" => {
                options.quadratic_program_options =
                    super::programming::active_set_options(Some(value.cast::<PyDict>()?))?
            }
            other => feasible_step_option!(options, "filter-sqp", other, value),
        }
    }
    Ok(options)
}

/// Reduced-Hessian sequential quadratic programming with a dense working basis.
pub(super) fn reduced_hessian_sqp_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<ReducedHessianSqpOptions> {
    let mut options = ReducedHessianSqpOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    options.common = common_options(dictionary, options.common)?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        let value = &value;
        match name.as_str() {
            "memory" => options.memory = super::scalars::checked_extract(value)?,
            "elastic_weight" => options.elastic_weight = super::scalars::checked_extract(value)?,
            "max_qp_iterations" => {
                options.max_qp_iterations = super::scalars::checked_extract(value)?
            }
            "max_backtracks" => options.max_backtracks = super::scalars::checked_extract(value)?,
            other => feasible_step_option!(options, "reduced-hessian-sqp", other, value),
        }
    }
    Ok(options)
}

/// Generalized reduced gradient with Newton restoration.
pub(super) fn generalized_reduced_gradient_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<GeneralizedReducedGradientOptions> {
    let mut options = GeneralizedReducedGradientOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    options.common = common_options(dictionary, options.common)?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        let value = &value;
        match name.as_str() {
            "newton_tolerance" => {
                options.newton_tolerance = super::scalars::checked_extract(value)?
            }
            "initial_step" => options.initial_step = super::scalars::checked_extract(value)?,
            "max_backtracks" => options.max_backtracks = super::scalars::checked_extract(value)?,
            "max_restorations" => {
                options.max_restorations = super::scalars::checked_extract(value)?
            }
            other => feasible_step_option!(options, "generalized-reduced-gradient", other, value),
        }
    }
    Ok(options)
}

/// Return the `ValueError` of a key that the selected constrained method does not read.
fn unknown_option(method: &str, name: &str) -> PyErr {
    PyValueError::new_err(format!("unknown {method} option: {name}"))
}

/// Parse the options of the final stationarity check, a feasible-direction linear program (LP).
fn stationarity_options(dictionary: &Bound<'_, PyDict>) -> PyResult<StationarityOptions> {
    let mut options = StationarityOptions::default();
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "tolerance" => options.tolerance = super::scalars::checked_extract(&value)?,
            "active_set_tolerance" => {
                options.active_set_tolerance = super::scalars::checked_extract(&value)?
            }
            "radius" => options.radius = super::scalars::checked_extract(&value)?,
            // An omitted simplex key keeps the stationarity default, which keeps no pivot records.
            "simplex_options" => {
                options.simplex_options = super::programming::simplex_options(
                    Some(value.cast::<PyDict>()?),
                    options.simplex_options.clone(),
                )?
            }
            _ => {
                return Err(PyValueError::new_err(format!(
                    "Unknown stationarity option: {name}"
                )));
            }
        }
    }
    Ok(options)
}

/// Read the SQP Hessian choice: a dictionary with `kind` "finite-differences" (the default when omitted) or
/// "damped-bfgs".
///
/// The finite-difference choice also takes `step` and `relative_points`; an omitted key keeps the native
/// default. A key that the selected kind does not read raises `ValueError`.
fn sqp_hessian(dictionary: &Bound<'_, PyDict>) -> PyResult<SqpHessian> {
    let kind = match dictionary.get_item("kind")? {
        Some(kind) => kind.extract::<String>()?,
        None => "finite-differences".into(),
    };
    match designopt_core::choice!(kind.as_str(), ["finite-differences", "damped-bfgs"]) {
        Some("finite-differences") => {
            let mut hessian = SqpHessian::default();
            let SqpHessian::FiniteDifferences {
                step,
                relative_points,
            } = &mut hessian
            else {
                unreachable!("the default SQP Hessian uses finite differences")
            };
            for (key, value) in dictionary {
                let name: String = key.extract()?;
                match name.as_str() {
                    "kind" => {}
                    "step" => *step = super::scalars::checked_extract(&value)?,
                    "relative_points" => {
                        *relative_points = super::optimization_utilities::relative_points(&value)?
                    }
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "unknown finite-difference Hessian option: {name}"
                        )));
                    }
                }
            }
            Ok(hessian)
        }
        Some("damped-bfgs") => {
            for (key, _) in dictionary {
                let name: String = key.extract()?;
                if name != "kind" {
                    return Err(PyValueError::new_err(format!(
                        "unknown damped-BFGS Hessian option: {name}"
                    )));
                }
            }
            Ok(SqpHessian::DampedBfgs)
        }
        _ => Err(PyValueError::new_err(
            "hessian kind must be finite-differences or damped-bfgs",
        )),
    }
}

/// Read the options of sequential linear programming (SLP) over `SlpOptions::default()`.
///
/// The dictionary has an optional `common` dictionary, the SLP keys, the final-check keys, and the
/// derivative-sweep keys. An omitted key keeps the native default. An unknown key raises `ValueError`; the
/// native method checks the values before any model call.
pub(super) fn slp_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<SlpOptions> {
    let mut options = SlpOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    options.common = common_options(dictionary, options.common)?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        let value = &value;
        match name.as_str() {
            "common" => {}
            "move_limit" => options.move_limit = super::scalars::checked_extract(value)?,
            "relative_move_limit" => {
                options.relative_move_limit = super::scalars::checked_extract(value)?
            }
            "move_limit_update" => {
                options.move_limit_update = super::scalars::checked_extract(value)?
            }
            "minimum_move_limit" => {
                options.minimum_move_limit = super::scalars::checked_extract(value)?
            }
            "initial_penalty_weight" => {
                options.initial_penalty_weight = super::scalars::checked_extract(value)?
            }
            "optimality_tolerance" => {
                options.optimality_tolerance = super::scalars::checked_extract(value)?
            }
            // An omitted simplex key keeps the SLP default (tolerances 1e-6).
            "simplex_options" => {
                options.simplex_options = super::programming::simplex_options(
                    Some(value.cast::<PyDict>()?),
                    options.simplex_options.clone(),
                )?
            }
            other => {
                if !(check_option!(options, other, value) || sweep_option!(options, other, value)) {
                    return Err(unknown_option("slp", other));
                }
            }
        }
    }
    Ok(options)
}

/// Read the options of sequential quadratic programming (SQP) over `SqpOptions::default()`.
///
/// The dictionary has an optional `common` dictionary, the SQP keys, the final-check keys, and the
/// derivative-sweep keys. `hessian` is one dictionary (see `sqp_hessian`). An omitted key keeps the native
/// default. An unknown key raises `ValueError`; the native method checks the values before any model call.
pub(super) fn sqp_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<SqpOptions> {
    let mut options = SqpOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    options.common = common_options(dictionary, options.common)?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        let value = &value;
        match name.as_str() {
            "common" => {}
            "hessian" => options.hessian = sqp_hessian(value.cast::<PyDict>()?)?,
            "curvature_policy" => {
                options.curvature_policy = match designopt_core::choice!(
                    value.extract::<String>()?.as_str(),
                    ["diagonal-shift", "strict"]
                ) {
                    Some("diagonal-shift") => SqpCurvaturePolicy::DiagonalShift,
                    Some("strict") => SqpCurvaturePolicy::Strict,
                    _ => {
                        return Err(PyValueError::new_err(
                            "curvature_policy must be diagonal-shift or strict",
                        ));
                    }
                }
            }
            "minimum_subproblem_curvature" => {
                options.minimum_subproblem_curvature = super::scalars::checked_extract(value)?
            }
            "normalize_direction" => {
                options.normalize_direction = super::scalars::checked_extract(value)?
            }
            "initial_inequality_multipliers" => {
                options.initial_inequality_multipliers = if value.is_none() {
                    None
                } else {
                    Some(value.extract::<RealArray1>()?.0)
                }
            }
            "initial_equality_multipliers" => {
                options.initial_equality_multipliers = if value.is_none() {
                    None
                } else {
                    Some(value.extract::<RealArray1>()?.0)
                }
            }
            "quadratic_program_options" => {
                options.quadratic_program_options =
                    super::programming::active_set_options(Some(value.cast::<PyDict>()?))?
            }
            // The SQP merit search policy: `kind` "golden-section" (the default when omitted) or
            // "backtracking-search" for Armijo, with the controls of that policy.
            "line_search_options" => {
                options.line_search_options =
                    super::gradient::line_options(value.cast::<PyDict>()?)?
            }
            other => {
                if !(check_option!(options, other, value) || sweep_option!(options, other, value)) {
                    return Err(unknown_option("sqp", other));
                }
            }
        }
    }
    Ok(options)
}

/// Read the options of the method of moving asymptotes (MMA) over `MovingAsymptotesOptions::default()`.
///
/// The dictionary has an optional `common` dictionary, the asymptote and subproblem keys, the final-check
/// keys, and the derivative-sweep keys. An unknown key raises `ValueError`.
pub(super) fn moving_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<MovingAsymptotesOptions> {
    let mut options = MovingAsymptotesOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    options.common = common_options(dictionary, options.common)?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        let value = &value;
        match name.as_str() {
            "common" => {}
            "initial_asymptote_fraction" => {
                options.initial_asymptote_fraction = super::scalars::checked_extract(value)?
            }
            "asymptote_update" => {
                options.asymptote_update = super::scalars::checked_extract(value)?
            }
            "asymptote_relaxation_exponent" => {
                options.asymptote_relaxation_exponent = super::scalars::checked_extract(value)?
            }
            "move_limit_fraction" => {
                options.move_limit_fraction = super::scalars::checked_extract(value)?
            }
            "asymptote_distance_bounds" => {
                options.asymptote_distance_bounds = super::scalars::checked_extract(value)?
            }
            "raa0" => options.raa0 = super::scalars::checked_extract(value)?,
            "approximation" => {
                let name: String = value.extract()?;
                options.approximation = MmaApproximation::from_name(&name).ok_or_else(|| {
                    PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                        "approximation",
                        &name,
                        &MmaApproximation::ALL.map(MmaApproximation::as_str),
                    ))
                })?;
            }
            "globalization" => {
                let name: String = value.extract()?;
                options.globalization = MmaGlobalization::from_name(&name).ok_or_else(|| {
                    PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                        "globalization",
                        &name,
                        &MmaGlobalization::ALL.map(MmaGlobalization::as_str),
                    ))
                })?;
            }
            "max_inner_iterations" => {
                options.max_inner_iterations = super::scalars::checked_extract(value)?
            }
            "artificial_linear_cost" => {
                options.artificial_linear_cost = super::scalars::checked_extract(value)?
            }
            "artificial_quadratic_cost" => {
                options.artificial_quadratic_cost = super::scalars::checked_extract(value)?
            }
            "subproblem_tolerance" => {
                options.subproblem_tolerance = super::scalars::checked_extract(value)?
            }
            "subproblem_max_iterations" => {
                options.subproblem_max_iterations = super::scalars::checked_extract(value)?
            }
            other => {
                if !(check_option!(options, other, value) || sweep_option!(options, other, value)) {
                    return Err(unknown_option("mma", other));
                }
            }
        }
    }
    Ok(options)
}

/// Read the options of the augmented Lagrangian method over `AugmentedLagrangianOptions::default()`.
///
/// The dictionary has an optional `common` dictionary, the penalty and multiplier keys, the tolerances,
/// `inner_solver` with `inner_options`, and the reuse and retention switches. An unknown key raises
/// `ValueError`.
pub(super) fn augmented_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<AugmentedLagrangianOptions> {
    let mut options = AugmentedLagrangianOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    options.common = common_options(dictionary, options.common)?;
    options.inner_solver = inner_solver(dictionary, options.inner_solver)?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        let value = &value;
        match name.as_str() {
            "common" | "inner_solver" | "inner_options" => {}
            "initial_penalty" => options.initial_penalty = super::scalars::checked_extract(value)?,
            "maximum_penalty" => options.maximum_penalty = super::scalars::checked_extract(value)?,
            "penalty_growth" => options.penalty_growth = super::scalars::checked_extract(value)?,
            "required_progress" => {
                options.required_progress = super::scalars::checked_extract(value)?
            }
            "stationarity_tolerance" => {
                options.stationarity_tolerance = super::scalars::checked_extract(value)?
            }
            "complementarity_tolerance" => {
                options.complementarity_tolerance = super::scalars::checked_extract(value)?
            }
            "convergence_callback_tolerance" => {
                options.convergence_callback_tolerance = super::scalars::checked_extract(value)?
            }
            "reuse_observations" => {
                options.reuse_observations = super::scalars::checked_extract(value)?
            }
            "retain_inner_results" => {
                options.retain_inner_results = super::scalars::checked_extract(value)?
            }
            other => return Err(unknown_option("augmented-lagrangian", other)),
        }
    }
    Ok(options)
}

/// Read the options of the exterior penalty method or the barrier method over `PenaltyOptions::default()`.
///
/// `barrier` selects the mode. The dictionary has an optional `common` dictionary, the penalty-factor and
/// gap keys, the transform of the selected mode, `equality_penalty_function`, `inner_solver` with
/// `inner_options`, the reuse and retention switches, and the final-check keys. None for a transform keeps
/// its native formula. An unknown key raises `ValueError`. A transform failure keeps its Python exception in
/// `errors`.
fn penalty_options(
    barrier: bool,
    dictionary: Option<&Bound<'_, PyDict>>,
    errors: &Rc<RefCell<Option<PyErr>>>,
) -> PyResult<PenaltyOptions> {
    let mut options = PenaltyOptions {
        mode: if barrier {
            PenaltyMode::Barrier
        } else {
            PenaltyMode::Exterior
        },
        ..Default::default()
    };
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    let method = if barrier { "barrier" } else { "penalty" };
    options.common = common_options(dictionary, options.common)?;
    options.inner_solver = inner_solver(dictionary, options.inner_solver)?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        let value = &value;
        match name.as_str() {
            "common" | "inner_solver" | "inner_options" => {}
            "initial_penalty_factor" => {
                options.initial_penalty_factor = super::scalars::checked_extract(value)?
            }
            "factor_reduction" => {
                options.factor_reduction = super::scalars::checked_extract(value)?
            }
            "duality_gap_tolerance" => {
                options.duality_gap_tolerance = super::scalars::checked_extract(value)?
            }
            "penalty_function" if !barrier => {
                options.penalty_function = optional_penalty_function(value, errors)?
            }
            "barrier_function" if barrier => {
                options.barrier_function = optional_penalty_function(value, errors)?
            }
            // The equality term of both modes; None keeps the squared residual.
            "equality_penalty_function" => {
                options.equality_penalty_function = optional_penalty_function(value, errors)?
            }
            "reuse_observations" => {
                options.reuse_observations = super::scalars::checked_extract(value)?
            }
            "retain_inner_results" => {
                options.retain_inner_results = super::scalars::checked_extract(value)?
            }
            other => {
                if !check_option!(options, other, value) {
                    return Err(unknown_option(method, other));
                }
            }
        }
    }
    Ok(options)
}

/// Adapt a Python elementwise transform; each design passes one residual row.
fn penalty_function(
    value: &Bound<'_, PyAny>,
    errors: Rc<RefCell<Option<PyErr>>>,
) -> PyResult<PenaltyFunction> {
    if !value.is_callable() {
        return Err(PyValueError::new_err(
            "Constraint transform must be callable",
        ));
    }
    let function = value.clone().unbind();
    Ok(PenaltyFunction::new(move |residuals| {
        Python::attach(|py| {
            let row = ndarray::Array2::from_shape_vec((1, residuals.len()), residuals.to_vec())
                .map_err(|e| DesignOptError::InvalidInput(e.to_string()))?;
            let result = match function
                .bind(py)
                .call1((row.into_pyarray(py),))
                .and_then(|value| value.extract::<RealArray2>())
            {
                Ok(value) => value,
                Err(error) => {
                    *errors.borrow_mut() = Some(error);
                    return Err(DesignOptError::Evaluation(
                        "Python constraint transform failed".into(),
                    ));
                }
            };
            if result.0.dim() != (1, residuals.len()) {
                return Err(DesignOptError::Evaluation(
                    "Constraint transform must retain the residual row shape".into(),
                ));
            }
            Ok(result.0.row(0).to_owned())
        })
    }))
}

/// Read an optional penalty or barrier transform; None keeps the native formula of that option.
///
/// A value that is neither None nor callable raises `ValueError`.
fn optional_penalty_function(
    value: &Bound<'_, PyAny>,
    errors: &Rc<RefCell<Option<PyErr>>>,
) -> PyResult<Option<PenaltyFunction>> {
    if value.is_none() {
        Ok(None)
    } else {
        penalty_function(value, errors.clone()).map(Some)
    }
}

/// Read the `evaluation` option: the constraint-merit policy of a gradient method with constraints.
///
/// Keys, all optional: `penalty_constant` (finite nonnegative r, default 0); `inequality_penalty`,
/// `equality_penalty`, and `inequality_barrier` (callables that map one residual row of shape (1, m) to the
/// same shape; None keeps the squared penalty and no barrier); `inequality_lagrange`, `equality_lagrange`,
/// `inequality_merit_weight`, and `equality_merit_weight` (one real value for the group, or one per residual;
/// default 0). An unknown key raises `ValueError`. A transform failure keeps its Python exception in `errors`.
pub(super) fn evaluation_options(
    value: &Bound<'_, PyAny>,
    errors: Rc<RefCell<Option<PyErr>>>,
) -> PyResult<EvaluationOptions> {
    let mut options = EvaluationOptions::default();
    let dictionary = value.cast::<PyDict>()?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        let transform = |value: &Bound<'_, PyAny>| -> PyResult<Option<PenaltyFunction>> {
            if value.is_none() {
                Ok(None)
            } else {
                penalty_function(value, errors.clone()).map(Some)
            }
        };
        let vector = |value: &Bound<'_, PyAny>| -> PyResult<Array1<f64>> {
            Ok(super::scalar_or_vector(Some(value.extract()?), &name)?
                .expect("a supplied value gives a vector"))
        };
        match name.as_str() {
            "penalty_constant" => {
                options.penalty_constant = super::scalars::checked_extract(&value)?
            }
            "inequality_penalty" => options.inequality_penalty = transform(&value)?,
            "equality_penalty" => options.equality_penalty = transform(&value)?,
            "inequality_barrier" => options.inequality_barrier = transform(&value)?,
            "inequality_lagrange" => options.inequality_lagrange = vector(&value)?,
            "equality_lagrange" => options.equality_lagrange = vector(&value)?,
            "inequality_merit_weight" => options.inequality_merit_weight = vector(&value)?,
            "equality_merit_weight" => options.equality_merit_weight = vector(&value)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown evaluation option: {name}"
                )));
            }
        }
    }
    Ok(options)
}

/// The method options without the `evaluation` key, and the `evaluation` value, of a method that accepts
/// constraints.
type SplitEvaluation<'py> = (Option<Bound<'py, PyDict>>, Option<Bound<'py, PyAny>>);

/// Split the `evaluation` key from the options dictionary of a method that accepts constraints.
///
/// Returns a copy of the dictionary without `evaluation` (None without a dictionary) and the `evaluation`
/// value (None when absent or None).
pub(super) fn split_evaluation<'py>(
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<SplitEvaluation<'py>> {
    let Some(options) = options else {
        return Ok((None, None));
    };
    let copy = options.copy()?;
    let evaluation = copy
        .get_item("evaluation")?
        .filter(|value| !value.is_none());
    if copy.contains("evaluation")? {
        copy.del_item("evaluation")?;
    }
    Ok((Some(copy), evaluation))
}

/// Build the optional constraints of a gradient method and its merit policy.
///
/// Returns the native constraints (None without a constraints callback) and the merit policy (the native
/// default without `evaluation`). Tolerances or `evaluation` without a constraints callback raise
/// `ValueError`, because no residual would use them.
pub(super) fn gradient_constraints<'a>(
    residuals: Option<&'a mut dyn designopt_point::constrained::ConstraintCallback>,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    nonfinite_policy: &str,
    evaluation: Option<&Bound<'_, PyAny>>,
    errors: Rc<RefCell<Option<PyErr>>>,
) -> PyResult<(Option<NonlinearConstraints<'a>>, EvaluationOptions)> {
    let Some(residuals) = residuals else {
        if inequality_tolerances.is_some() || equality_tolerances.is_some() {
            return Err(PyValueError::new_err(
                "nonlinear tolerances require a constraints callback",
            ));
        }
        if evaluation.is_some() {
            return Err(PyValueError::new_err(
                "evaluation requires a constraints callback",
            ));
        }
        return Ok((None, EvaluationOptions::default()));
    };
    let evaluation = evaluation
        .map(|value| evaluation_options(value, errors))
        .transpose()?
        .unwrap_or_default();
    let constraints = apply_nonfinite_policy(
        NonlinearConstraints::with_optional_tolerances(
            residuals,
            inequality_tolerances.map(|array| array.0),
            equality_tolerances.map(|array| array.0),
        )
        .map_err(native_error)?,
        nonfinite_policy,
    )?;
    Ok((Some(constraints), evaluation))
}

/// Copy one outer iteration record, with the nested method record when it is available.
fn iteration_to_python<'py>(
    py: Python<'py>,
    record: &ConstrainedIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("iteration", record.iteration)?;
    item.set_item("point", record.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", record.objective_value)?;
    item.set_item(
        "constraints",
        PyConstraintResiduals {
            inner: record.constraints.clone(),
        },
    )?;
    item.set_item("constraint_violation", record.constraint_violation)?;
    item.set_item("stationarity", record.stationarity)?;
    item.set_item("stationarity_threshold", record.stationarity_threshold)?;
    item.set_item("duality_gap", record.duality_gap)?;
    let slp = record
        .slp
        .as_ref()
        .map(|r| -> PyResult<_> {
            let d = PyDict::new(py);
            d.set_item("move_limit", r.move_limit)?;
            d.set_item("penalty_weight", r.penalty_weight)?;
            d.set_item("merit_value", r.merit_value)?;
            d.set_item("predicted_merit_reduction", r.predicted_merit_reduction)?;
            d.set_item("actual_merit_reduction", r.actual_merit_reduction)?;
            d.set_item("rejected_trials", r.rejected_trials)?;
            d.set_item("step", r.step.clone().into_pyarray(py))?;
            Ok(d)
        })
        .transpose()?;
    item.set_item("slp", slp)?;
    let sqp = record
        .sqp
        .as_ref()
        .map(|r| -> PyResult<_> {
            let d = PyDict::new(py);
            d.set_item("starting_point", r.starting_point.clone().into_pyarray(py))?;
            d.set_item(
                "search_direction",
                r.search_direction.clone().into_pyarray(py),
            )?;
            d.set_item("step_size", r.step_size)?;
            d.set_item("curvature_shift", r.curvature_shift)?;
            d.set_item(
                "inequality_weights",
                r.inequality_weights.clone().into_pyarray(py),
            )?;
            d.set_item(
                "equality_weights",
                r.equality_weights.clone().into_pyarray(py),
            )?;
            let update = r
                .bfgs_update
                .as_ref()
                .map(|u| -> PyResult<_> {
                    let x = PyDict::new(py);
                    x.set_item("skipped", u.skipped)?;
                    x.set_item("damping", u.damping)?;
                    x.set_item("curvature", u.curvature)?;
                    x.set_item("model_curvature", u.model_curvature)?;
                    Ok(x)
                })
                .transpose()?;
            d.set_item("bfgs_update", update)?;
            d.set_item(
                "line_search",
                r.line_search
                    .as_ref()
                    .map(|search| super::point::line_search_to_python(py, search))
                    .transpose()?,
            )?;
            d.set_item(
                "curvature_matrix",
                r.curvature_matrix
                    .as_ref()
                    .map(|matrix| matrix.to_owned().into_pyarray(py)),
            )?;
            Ok(d)
        })
        .transpose()?;
    item.set_item("sqp", sqp)?;
    item.set_item("complementarity", record.complementarity)?;
    item.set_item(
        "inequality_multipliers",
        record.inequality_multipliers.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "equality_multipliers",
        record.equality_multipliers.to_owned().into_pyarray(py),
    )?;
    item.set_item("penalty_parameter", record.penalty_parameter)?;
    let inner = record
        .inner_result
        .as_ref()
        .map(|inner| -> PyResult<Bound<'py, PyDict>> {
            match inner {
                ConstrainedInnerResult::DifferentialEvolution(result) => {
                    inner_population_to_python(py, result)
                }
                ConstrainedInnerResult::QuasiNewton(result) => {
                    let data = super::gradient::result_to_python(py, (**result).clone())?;
                    data.set_item("method", "quasi-newton")?;
                    Ok(data)
                }
                ConstrainedInnerResult::LimitedMemoryBfgs(result) => {
                    let data = super::point::result_to_python(py, result)?;
                    data.set_item("method", "limited-memory-bfgs")?;
                    Ok(data)
                }
                ConstrainedInnerResult::PatternSearch(result) => {
                    let data = super::pattern::result_to_python(py, result)?;
                    data.set_item("method", "pattern-search")?;
                    Ok(data)
                }
                ConstrainedInnerResult::Custom(result) => {
                    let data = PyDict::new(py);
                    data.set_item("method", "custom")?;
                    data.set_item("point", result.point.to_owned().into_pyarray(py))?;
                    data.set_item("status", result.status.as_str())?;
                    data.set_item("n_iterations", result.n_iterations)?;
                    data.set_item("message", &result.message)?;
                    Ok(data)
                }
            }
        })
        .transpose()?;
    item.set_item("inner_result", inner)?;
    item.set_item(
        "program_result",
        record
            .program_result
            .as_ref()
            .map(|result| super::programming::result_to_python(py, result.clone()))
            .transpose()?,
    )?;
    item.set_item(
        "approximation_result",
        record
            .approximation_result
            .as_ref()
            .map(|result| super::constrained_callbacks::mma_result_to_python(py, result))
            .transpose()?,
    )?;
    let moving = record
        .moving_asymptotes
        .as_ref()
        .map(|record| -> PyResult<_> {
            let data = PyDict::new(py);
            data.set_item("free_coordinates", &record.free_coordinates)?;
            data.set_item("objective_change", record.objective_change)?;
            data.set_item("feasible", record.feasible)?;
            data.set_item("inner_iterations", record.inner_iterations)?;
            data.set_item("monotonicity_verified", record.monotonicity_verified)?;
            data.set_item(
                "rho",
                record
                    .rho
                    .as_ref()
                    .map(|matrix| matrix.to_owned().into_pyarray(py)),
            )?;
            data.set_item(
                "matching_point",
                record.matching_point.to_owned().into_pyarray(py),
            )?;
            data.set_item(
                "lower_poles",
                record.lower_poles.to_owned().into_pyarray(py),
            )?;
            data.set_item(
                "upper_poles",
                record.upper_poles.to_owned().into_pyarray(py),
            )?;
            data.set_item("move_lower", record.move_lower.to_owned().into_pyarray(py))?;
            data.set_item("move_upper", record.move_upper.to_owned().into_pyarray(py))?;
            // A coefficient matrix that the record does not keep is Python None.
            data.set_item(
                "positive_coefficients",
                record
                    .positive_coefficients
                    .as_ref()
                    .map(|matrix| matrix.to_owned().into_pyarray(py)),
            )?;
            data.set_item(
                "negative_coefficients",
                record
                    .negative_coefficients
                    .as_ref()
                    .map(|matrix| matrix.to_owned().into_pyarray(py)),
            )?;
            data.set_item("constant", record.constant.to_owned().into_pyarray(py))?;
            Ok(data)
        })
        .transpose()?;
    item.set_item("moving_asymptotes", moving)?;
    let directions = record
        .feasible_directions
        .as_ref()
        .map(|step| -> PyResult<_> {
            let data = super::point_records::record(py, step, &["evaluation"])?;
            data.set_item(
                "evaluation",
                super::point_records::optional_evaluation(py, step.evaluation.as_ref())?,
            )?;
            Ok(data)
        })
        .transpose()?;
    item.set_item("feasible_directions", directions)?;
    let projection = record
        .gradient_projection
        .as_ref()
        .map(|step| -> PyResult<_> {
            let data = super::point_records::record(py, step, &["evaluation"])?;
            data.set_item(
                "evaluation",
                super::point_records::optional_evaluation(py, step.evaluation.as_ref())?,
            )?;
            Ok(data)
        })
        .transpose()?;
    item.set_item("gradient_projection", projection)?;
    let diagnostics = record
        .diagnostics
        .as_deref()
        .map(|step| -> PyResult<_> {
            use designopt_point::constrained::ConstrainedDiagnostics;
            let evaluation = match step {
                ConstrainedDiagnostics::InteriorPoint(step) => step.evaluation.as_ref(),
                ConstrainedDiagnostics::TrustRegionSqp(step) => step.evaluation.as_ref(),
                ConstrainedDiagnostics::FilterSqp(step) => step.evaluation.as_ref(),
                ConstrainedDiagnostics::ReducedHessianSqp(step) => step.evaluation.as_ref(),
                ConstrainedDiagnostics::GeneralizedReducedGradient(step) => {
                    step.evaluation.as_ref()
                }
                ConstrainedDiagnostics::Cobyqa(step) => {
                    return super::point_records::record(py, step, &[]);
                }
            };
            let data = super::point_records::record(py, step, &["evaluation"])?;
            data.set_item(
                "evaluation",
                super::point_records::optional_evaluation(py, evaluation)?,
            )?;
            Ok(data)
        })
        .transpose()?;
    item.set_item("diagnostics", diagnostics)?;
    item.set_item(
        "augmented_lagrangian",
        record
            .augmented_lagrangian
            .as_ref()
            .map(|value| super::point_records::augmented_lagrangian(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "linearization",
        record
            .linearization
            .as_ref()
            .map(|value| super::point_records::linearization(py, value))
            .transpose()?,
    )?;
    item.set_item(
        "gradient_record",
        super::point_records::derivative_record(py, record.gradient_record.as_ref())?,
    )?;
    item.set_item(
        "constraint_jacobian_record",
        super::point_records::derivative_record(py, record.constraint_jacobian_record.as_ref())?,
    )?;
    item.set_item(
        "hessian_record",
        super::point_records::derivative_record(py, record.hessian_record.as_ref())?,
    )?;
    item.set_item("counts", counts_to_python(py, &record.counts)?)?;
    item.set_item("elapsed_seconds", record.elapsed_seconds)?;
    Ok(item)
}

/// Copy a constrained result.
///
/// The status comes from the original objective and residuals, not from the inner solver.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: &ConstrainedOptimizationResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", result.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", result.objective_value)?;
    item.set_item(
        "final_constraints",
        result
            .final_constraints
            .as_ref()
            .map(|inner| PyConstraintResiduals {
                inner: inner.clone(),
            }),
    )?;
    item.set_item("status", result.status.as_str())?;
    item.set_item("solver_status", result.solver_status.as_str())?;
    let witness = result
        .observation_witness
        .as_ref()
        .map(|w| -> PyResult<_> {
            let d = PyDict::new(py);
            d.set_item("point", w.point.clone().into_pyarray(py))?;
            d.set_item("objective_value", w.objective_value)?;
            d.set_item("feasible", w.feasible)?;
            d.set_item("constraint_violation", w.constraint_violation)?;
            Ok(d)
        })
        .transpose()?;
    item.set_item("observation_witness", witness)?;
    item.set_item("initial_objective_value", result.initial_objective_value)?;
    item.set_item(
        "barrier_kkt",
        result
            .barrier_kkt
            .as_ref()
            .map(|kkt| super::point_records::record(py, kkt, &[]))
            .transpose()?,
    )?;
    item.set_item(
        "filter_sqp_kkt",
        result
            .filter_sqp_kkt
            .as_ref()
            .map(|kkt| super::point_records::record(py, kkt, &[]))
            .transpose()?,
    )?;
    let entries = PyList::empty(py);
    for entry in &result.filter_entries {
        entries.append(super::point_records::record(py, entry, &[])?)?;
    }
    item.set_item("filter_entries", entries)?;
    item.set_item("restoration_count", result.restoration_count)?;
    item.set_item("radius", result.radius)?;
    item.set_item("reduction_ratio", result.reduction_ratio)?;
    item.set_item("stationarity_threshold", result.stationarity_threshold)?;
    item.set_item(
        "kkt",
        result
            .kkt
            .as_ref()
            .map(|kkt| super::point_records::record(py, kkt, &[]))
            .transpose()?,
    )?;
    item.set_item(
        "curvature_modification_count",
        result.curvature_modification_count,
    )?;
    item.set_item("maximum_curvature_shift", result.maximum_curvature_shift)?;
    item.set_item(
        "subproblem_failure",
        result
            .subproblem_failure
            .as_ref()
            .map(|r| super::programming::result_to_python(py, r.clone()))
            .transpose()?,
    )?;
    item.set_item("success", result.success)?;
    item.set_item("budget_exhausted", result.budget_exhausted)?;
    item.set_item(
        "mma_subproblem_failure",
        result
            .mma_subproblem_failure
            .as_ref()
            .map(|r| super::constrained_callbacks::mma_result_to_python(py, r))
            .transpose()?,
    )?;
    item.set_item("feasible", result.feasible)?;
    item.set_item("constraint_violation", result.constraint_violation)?;
    item.set_item(
        "stationarity_evidence",
        result
            .stationarity_evidence
            .as_ref()
            .map(|value| super::point_records::stationarity_evidence(py, value))
            .transpose()?,
    )?;
    item.set_item("final_checked", result.final_checked)?;
    item.set_item("converged", result.converged)?;
    item.set_item("message", &result.message)?;
    item.set_item("n_iterations", result.n_iterations)?;
    item.set_item("counts", counts_to_python(py, &result.counts)?)?;
    item.set_item("rejected_evaluations", result.rejected_evaluations)?;
    item.set_item("finite_view_clips", result.finite_view_clips)?;
    item.set_item("stationarity", result.stationarity)?;
    item.set_item("complementarity", result.complementarity)?;
    item.set_item(
        "inequality_multipliers",
        result.inequality_multipliers.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "equality_multipliers",
        result.equality_multipliers.to_owned().into_pyarray(py),
    )?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let history = PyList::empty(py);
    for record in &result.history {
        history.append(iteration_to_python(py, record)?)?;
    }
    item.set_item("history", history)?;
    Ok(item)
}

/// The constrained method names, matched under the rule of `designopt_core::choice_names`.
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

/// Minimize a scalar objective subject to nonlinear constraints and bounds.
///
/// Parameters:
/// - `method`: "slp", "sqp", "mma", "augmented-lagrangian", "penalty", "barrier",
///   "feasible-directions", "gradient-projection", "interior-point", "trust-region-sqp",
///   "filter-sqp", "reduced-hessian-sqp", "generalized-reduced-gradient" or "cobyqa".
/// - `objective(x)` returns a scalar; `constraints(x)` returns `ConstraintResiduals`. Each receives a copy of
///   the point. With `vectorized=True`, both receive a 2-D array of design rows: the objective returns one
///   value per row, and the constraints return one `ConstraintResiduals` per row.
///   The last eight methods accept None for bounds alone. Feasible directions accepts only inequalities.
///   Feasible directions and gradient projection accept only gradient and Jacobian providers.
///   Their iteration records include `feasible_directions`
///   or `gradient_projection`. Projection also returns final multiplier evidence in `kkt` when available.
/// - `initial_point` and `bounds`: the start and the box of allowed designs.
/// - `inequality_tolerances` and `equality_tolerances` fix the residual counts. Without both, every residual
///   of the first counted evaluation gets the tolerance 1e-6.
/// - `nonfinite_policy`: "error" (default) or "reject". A positive-infinity objective or residual always
///   rejects the design.
/// - `options`: a `common` dictionary of the controls that every method reads, plus the keys of the method.
///   An omitted key keeps the default of the method. A key that the method does not read raises
///   `ValueError`. For MMA, `globalization="conservative"` retries underestimated rows up to
///   `max_inner_iterations` times (default 30). The default `"none"` solves one subproblem.
///   MMA uses reciprocal terms by default. `approximation="quadratic"` requires
///   `globalization="conservative"` and uses a projected Newton solve of the dual.
///   The iteration's `moving_asymptotes` record contains the original objective change, feasibility,
///   retry count, curvature parameters (`rho`) and cumulative monotonicity evidence.
/// - `progress(record)` receives each outer iteration; True stops the run.
/// - `callbacks`: optional `gradient`, `jacobian`, `hessian`, `hessian_model` ("lagrangian" or "objective"),
///   `lagrangian_hessian`, `linear_solver`, `quadratic_solver`, `line_search`, `move_limits`, `convergence`,
///   `convergence_tolerance`, `inner_optimizer`, `penalty_update`, and `mma_solver`. A derivative provider
///   returns its array, or is a generator that yields points and receives their counted values. A hook that
///   the method does not use raises `ValueError`. For interior-point and trust-region-sqp,
///   `lagrangian_hessian(x, inequality_multipliers, equality_multipliers)` returns the dense
///   Hessian of the Lagrangian when `hessian="exact"`.
///
/// Returns the original objective and residuals at the end point, the stationarity and complementarity
/// checks, the counts, and the optional history. Success of the inner solver alone never makes the
/// constrained run a success, and no result proves global optimality.
#[pyfunction(signature = (method, objective, constraints, initial_point, bounds, *, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, progress=None, callbacks=None, vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python inputs separate physical residual families, budgets, and model callbacks."
)]
fn optimize_constrained<'py>(
    py: Python<'py>,
    method: &str,
    objective: Bound<'py, PyAny>,
    constraints: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    callbacks: Option<&Bound<'py, PyDict>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let method = designopt_core::choice!(method, CONSTRAINED_METHOD_NAMES).ok_or_else(|| {
        PyValueError::new_err(designopt_core::choice_names::unknown_choice(
            "constrained method",
            method,
            CONSTRAINED_METHOD_NAMES,
        ))
    })?;
    let bounds = extract_point_bounds(bounds)?;
    let errors = Rc::new(RefCell::new(None));
    super::constrained_callbacks::validate_method_callbacks(method, callbacks)?;
    // Each reader starts from the native default of the selected method and rejects a key that the method
    // does not read.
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
            MethodOptions::FeasibleDirections(feasible_directions_options(options)?)
        }
        "interior-point" => MethodOptions::InteriorPoint(interior_point_options(options)?),
        "trust-region-sqp" => MethodOptions::TrustRegionSqp(trust_region_sqp_options(options)?),
        "filter-sqp" => MethodOptions::FilterSqp(filter_sqp_options(options)?),
        "reduced-hessian-sqp" => {
            MethodOptions::ReducedHessianSqp(reduced_hessian_sqp_options(options)?)
        }
        "generalized-reduced-gradient" => MethodOptions::GeneralizedReducedGradient(
            generalized_reduced_gradient_options(options)?,
        ),
        "cobyqa" => MethodOptions::Cobyqa(super::subplex::options_from_python(
            options,
            errors.clone(),
            super::interpolation::cobyqa_options,
        )?),
        "gradient-projection" => {
            MethodOptions::GradientProjection(gradient_projection_options(options)?)
        }
        "augmented-lagrangian" => MethodOptions::AugmentedLagrangian(augmented_options(options)?),
        "slp" => MethodOptions::Slp(slp_options(options)?),
        "sqp" => MethodOptions::Sqp(sqp_options(options)?),
        "mma" => MethodOptions::MovingAsymptotes(moving_options(options)?),
        _ => MethodOptions::Penalty(penalty_options(method == "barrier", options, &errors)?),
    };
    let mut scalar = super::point::PythonObjective {
        py,
        callable: &objective,
        errors: errors.as_ref(),
        vectorized,
    };
    let mut residuals = super::point::PythonConstraints {
        py,
        callable: &constraints,
        errors: errors.as_ref(),
        vectorized,
    };
    let mut observer = |record: &ConstrainedIteration| {
        if errors.borrow().is_some() {
            return true;
        }
        let result = iteration_to_python(py, record)
            .and_then(|record| {
                progress
                    .as_ref()
                    .expect("progress adapter is used only when supplied")
                    .call1((record,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match result {
            Ok(stop) => stop,
            Err(error) => {
                let _: Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let mut empty =
        |_: ArrayView1<'_, f64>| ConstraintResiduals::new(Array1::zeros(0), Array1::zeros(0));
    let nonlinear = if constraints.is_none() {
        if !matches!(
            method,
            "feasible-directions"
                | "gradient-projection"
                | "interior-point"
                | "trust-region-sqp"
                | "filter-sqp"
                | "reduced-hessian-sqp"
                | "generalized-reduced-gradient"
                | "cobyqa"
        ) {
            return Err(PyValueError::new_err(format!(
                "{method} requires a constraints callback"
            )));
        }
        if inequality_tolerances.is_some() || equality_tolerances.is_some() {
            return Err(PyValueError::new_err(
                "nonlinear tolerances require a constraints callback",
            ));
        }
        NonlinearConstraints::bound_only(&mut empty)
    } else {
        NonlinearConstraints::with_optional_tolerances(
            &mut residuals,
            inequality_tolerances.map(|array| array.0),
            equality_tolerances.map(|array| array.0),
        )
        .map_err(native_error)?
    };
    let mut constraints = apply_nonfinite_policy(nonlinear, nonfinite_policy)?;
    let progress = if progress.is_some() {
        Some(&mut observer as &mut designopt_point::constrained::ConstrainedProgressCallback<'_>)
    } else {
        None
    };
    let result = super::constrained_callbacks::with_callbacks(
        py,
        callbacks,
        &bounds,
        &errors,
        |callbacks| match &settings {
            MethodOptions::FeasibleDirections(options) => feasible_directions_with_callbacks(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                &mut constraints,
                options,
                callbacks,
                progress,
            ),
            MethodOptions::InteriorPoint(options) => interior_point_with_callbacks(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                &mut constraints,
                options,
                callbacks,
                progress,
            ),
            MethodOptions::TrustRegionSqp(options) => trust_region_sqp_with_callbacks(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                &mut constraints,
                options,
                callbacks,
                progress,
            ),
            MethodOptions::FilterSqp(options) => filter_sqp_with_callbacks(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                &mut constraints,
                options,
                callbacks,
                progress,
            ),
            MethodOptions::ReducedHessianSqp(options) => reduced_hessian_sqp_with_callbacks(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                &mut constraints,
                options,
                callbacks,
                progress,
            ),
            MethodOptions::GeneralizedReducedGradient(options) => {
                generalized_reduced_gradient_with_callbacks(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds,
                    &mut constraints,
                    options,
                    callbacks,
                    progress,
                )
            }
            MethodOptions::Cobyqa(options) => cobyqa(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                &mut constraints,
                options,
                progress,
            ),
            MethodOptions::GradientProjection(options) => gradient_projection_with_callbacks(
                &mut scalar,
                initial_point.as_array(),
                &bounds,
                &mut constraints,
                options,
                callbacks,
                progress,
            ),
            MethodOptions::AugmentedLagrangian(options) => {
                designopt_point::constrained::augmented_lagrangian_with_callbacks(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds,
                    &mut constraints,
                    options,
                    callbacks,
                    progress,
                )
            }
            MethodOptions::Slp(options) => {
                designopt_point::constrained::sequential_linear_programming_with_callbacks(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds,
                    &mut constraints,
                    options,
                    callbacks,
                    progress,
                )
            }
            MethodOptions::Sqp(options) => {
                designopt_point::constrained::sequential_quadratic_programming_with_callbacks(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds,
                    &mut constraints,
                    options,
                    callbacks,
                    progress,
                )
            }
            MethodOptions::MovingAsymptotes(options) => {
                designopt_point::constrained::method_of_moving_asymptotes_with_callbacks(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds,
                    &mut constraints,
                    options,
                    callbacks,
                    progress,
                )
            }
            MethodOptions::Penalty(options) => {
                designopt_point::constrained::penalty_barrier_with_callbacks(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds,
                    &mut constraints,
                    options,
                    callbacks,
                    progress,
                )
            }
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result_to_python(py, &result.map_err(native_error)?)
}

/// Find a start point inside the bounds that satisfies the constraints, with residual evaluations only.
///
/// `constraints(x)` returns `ConstraintResiduals` for a copy of a finite point. The tolerances and
/// `nonfinite_policy` are those of `optimize_constrained`. `options` keys: `inner_solver`, `inner_options`,
/// `random_restarts`, `random_seed`, `max_evaluations`, `strict_margin` (a positive margin seeks an interior
/// start for a barrier method), `equality_residual_weight`, and `retain_history`. `callbacks` can replace the
/// inner optimizer through counted point requests.
///
/// Returns the best point, its residuals, the feasibility flags, the status, the counts, the optional inner
/// results, and the elapsed seconds. Success certifies only the requested start criterion. A failed local
/// recovery does not prove that the constraints are infeasible.
#[pyfunction(signature = (constraints, initial_point, bounds, *, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, callbacks=None))]
#[expect(
    clippy::too_many_arguments,
    reason = "Seven public parameters preserve the Python keyword interface; the Python token is internal."
)]
fn find_feasible_start<'py>(
    py: Python<'py>,
    constraints: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    options: Option<&Bound<'py, PyDict>>,
    callbacks: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let bounds = extract_point_bounds(bounds)?;
    super::constrained_callbacks::validate_method_callbacks("feasible-start", callbacks)?;
    let settings = feasible_start_options(py, options)?;
    let errors = RefCell::new(None);
    let mut residuals = |point: ArrayView1<'_, f64>| {
        let result = constraints
            .call1((point.to_owned().into_pyarray(py),))
            .and_then(|value| {
                let result = value.extract::<PyRef<'_, PyConstraintResiduals>>()?;
                Ok(result.inner.clone())
            });
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut nonlinear = super::constrained::apply_nonfinite_policy(
        NonlinearConstraints::with_optional_tolerances(
            &mut residuals,
            inequality_tolerances.map(|array| array.0),
            equality_tolerances.map(|array| array.0),
        )
        .map_err(native_error)?,
        nonfinite_policy,
    )?;
    let result = super::constrained_callbacks::with_callbacks(
        py,
        callbacks,
        &bounds,
        &errors,
        |callbacks| {
            designopt_point::constrained::feasible_start_with_callbacks(
                initial_point.as_array(),
                &bounds,
                &mut nonlinear,
                &settings,
                callbacks,
            )
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    feasible_start_result_to_python(py, result.map_err(native_error)?)
}

/// Read the options of `find_feasible_start`; an omitted key keeps the native default.
///
/// `equality_residual_weight` is the positive finite weight of the squared equality excess in the recovery
/// objective (default 1). An unknown key raises `ValueError`; the native recovery checks the values.
pub(super) fn feasible_start_options(
    py: Python<'_>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<FeasibleStartOptions> {
    let mut settings = FeasibleStartOptions::default();
    if let Some(dictionary) = options {
        let inner = PyDict::new(py);
        for name in ["inner_solver", "inner_options"] {
            if let Some(value) = dictionary.get_item(name)? {
                inner.set_item(name, value)?;
            }
        }
        settings.inner_solver = inner_solver(&inner, Some(settings.inner_solver))?
            .expect("the feasible-start default names a solver");
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "inner_solver" | "inner_options" => {}
                "random_restarts" => {
                    settings.random_restarts = super::scalars::checked_extract(&value)?
                }
                "random_seed" => settings.random_seed = super::scalars::checked_extract(&value)?,
                "max_evaluations" => {
                    settings.max_evaluations = super::scalars::checked_extract(&value)?
                }
                "strict_margin" => {
                    settings.strict_margin = super::scalars::checked_extract(&value)?
                }
                "equality_residual_weight" => {
                    settings.equality_residual_weight = super::scalars::checked_extract(&value)?
                }
                "retain_history" => {
                    settings.retain_history = super::scalars::checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown feasible-start option: {name}"
                    )));
                }
            }
        }
    }
    Ok(settings)
}

/// Copy a feasible-start record to the `FeasibleStartResult` dictionary.
pub(super) fn feasible_start_result_to_python(
    py: Python<'_>,
    result: FeasibleStartResult,
) -> PyResult<Bound<'_, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", result.point.into_pyarray(py))?;
    item.set_item(
        "constraints",
        result
            .constraints
            .map(|inner| PyConstraintResiduals { inner }),
    )?;
    item.set_item("success", result.success)?;
    item.set_item("feasible", result.feasible)?;
    item.set_item("constraint_violation", result.constraint_violation)?;
    item.set_item("final_checked", result.final_checked)?;
    item.set_item("status", result.status.as_str())?;
    item.set_item("solver_status", result.solver_status.as_str())?;
    item.set_item("counts", counts_to_python(py, &result.counts)?)?;
    item.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let inner = PyList::empty(py);
    for result in result.inner_results {
        let data = match result {
            ConstrainedInnerResult::DifferentialEvolution(result) => {
                inner_population_to_python(py, &result)?
            }
            ConstrainedInnerResult::QuasiNewton(result) => {
                let data = super::gradient::result_to_python(py, *result)?;
                data.set_item("method", "quasi-newton")?;
                data
            }
            ConstrainedInnerResult::LimitedMemoryBfgs(result) => {
                let data = super::point::result_to_python(py, &result)?;
                data.set_item("method", "limited-memory-bfgs")?;
                data
            }
            ConstrainedInnerResult::PatternSearch(result) => {
                let data = super::pattern::result_to_python(py, &result)?;
                data.set_item("method", "pattern-search")?;
                data
            }
            ConstrainedInnerResult::Custom(result) => {
                let data = PyDict::new(py);
                data.set_item("method", "custom")?;
                data.set_item("point", result.point.into_pyarray(py))?;
                data.set_item("status", result.status.as_str())?;
                data.set_item("n_iterations", result.n_iterations)?;
                data.set_item("message", result.message)?;
                data
            }
        };
        inner.append(data)?;
    }
    item.set_item("inner_results", inner)?;
    Ok(item)
}

/// Return the violation sum(max(c, 0)) + w * sum(h^2) of one `ConstraintResiduals` record.
///
/// c are the inequality residuals and h the equality residuals. `equality_residual_weight` w is finite and
/// nonnegative (default 1). An inactive -inf inequality and an empty group add zero; a +inf inequality or an
/// infinite equality gives +inf, and an overflow saturates to +inf. For w > 0 the
/// value is zero exactly when every residual holds with zero tolerance; w = 0 ignores the equalities.
#[pyfunction(name = "nonlinear_constraint_violation", signature = (residuals, *, equality_residual_weight=1.0))]
fn py_nonlinear_constraint_violation(
    residuals: PyRef<'_, PyConstraintResiduals>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] equality_residual_weight: f64,
) -> PyResult<f64> {
    designopt_point::constrained::nonlinear_constraint_violation(
        &residuals.inner,
        equality_residual_weight,
    )
    .map_err(native_error)
}

/// Test first-order stationarity of one constrained design and return the `StationarityEvidence` record.
///
/// `objective(x)` returns a finite scalar; the optional `constraints`, the tolerances, and
/// `nonfinite_policy` are those of `optimize_constrained`. Without constraints the check is the
/// projected-gradient test of the bounds. The check computes the gradient and Jacobians (analytic `gradient`
/// and `jacobian` providers, or central differences with `gradient_step`, `jacobian_step`,
/// `use_relative_step_size`, `typical_x`, and the row cap `evaluation_batch_size`), finds the active
/// inequalities and bounds, and solves a linear program for the steepest first-order descent direction d in
/// the linearized feasible cone. The design is stationary when that program ends optimal and
/// max(0, -g'd) / radius is at most tolerance * scale. A known `objective_value` and `constraint_values` are
/// reused as stencil base values; `inequality_multipliers` also activate rows with a large multiplier. No
/// budget applies. The result is first-order evidence within a tolerance; it does not prove a local minimum.
#[pyfunction(name = "verify_constrained_stationarity", signature = (objective, point, bounds, *, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, scale=1.0, objective_value=None, constraint_values=None, inequality_multipliers=None, gradient_step=designopt_point::differentiation::DEFAULT_GRADIENT_STEP, jacobian_step=designopt_point::differentiation::DEFAULT_GRADIENT_STEP, use_relative_step_size=true, typical_x=None, evaluation_batch_size=None, gradient=None, jacobian=None), text_signature = "(objective, point, bounds, *, constraints=None, nonfinite_policy='error', inequality_tolerances=None, equality_tolerances=None, options=None, scale=1.0, objective_value=None, constraint_values=None, inequality_multipliers=None, gradient_step=6.055454452393339e-06, jacobian_step=6.055454452393339e-06, use_relative_step_size=True, typical_x=1.0, evaluation_batch_size=None, gradient=None, jacobian=None)")]
#[allow(
    clippy::too_many_arguments,
    reason = "Python keywords name each independent input of the native stationarity check."
)]
fn py_verify_constrained_stationarity<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    point: RealArray1,
    bounds: &Bound<'py, PyAny>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    options: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] scale: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] objective_value: Option<f64>,
    constraint_values: Option<PyRef<'py, PyConstraintResiduals>>,
    inequality_multipliers: Option<RealArray1>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] gradient_step: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] jacobian_step: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] use_relative_step_size: bool,
    typical_x: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] evaluation_batch_size: Option<usize>,
    gradient: Option<Bound<'py, PyAny>>,
    jacobian: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let bounds = extract_point_bounds(bounds)?;
    let settings = options
        .map(stationarity_options)
        .transpose()?
        .unwrap_or_default();
    let typical_x = typical_x
        .map(|value| super::optimization_utilities::coordinate_control(value, "typical_x"))
        .transpose()?
        .unwrap_or(designopt_point::differentiation::CoordinateControl::Scalar(
            1.0,
        ));
    let check = designopt_point::constrained::StationarityCheck {
        scale,
        objective_value,
        constraint_values: constraint_values.as_ref().map(|values| &values.inner),
        inequality_multipliers: inequality_multipliers
            .as_ref()
            .map(|values| values.as_array()),
        gradient_step,
        jacobian_step,
        use_relative_step_size,
        typical_x,
        evaluation_batch_size,
    };
    let errors = RefCell::new(None);
    let mut scalar = super::point::PythonObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized: false,
    };
    let mut residuals = constraints
        .as_ref()
        .map(|callable| super::point::PythonConstraints {
            py,
            callable,
            errors: &errors,
            vectorized: false,
        });
    let mut no_residuals = |_: ArrayView1<'_, f64>| {
        Ok(ConstraintResiduals {
            inequality: Array1::zeros(0),
            equality: Array1::zeros(0),
        })
    };
    let mut nonlinear = match residuals.as_mut() {
        Some(residuals) => apply_nonfinite_policy(
            NonlinearConstraints::with_optional_tolerances(
                residuals,
                inequality_tolerances.map(|array| array.0),
                equality_tolerances.map(|array| array.0),
            )
            .map_err(native_error)?,
            nonfinite_policy,
        )?,
        None => {
            if inequality_tolerances.is_some() || equality_tolerances.is_some() {
                return Err(PyValueError::new_err(
                    "nonlinear tolerances require a constraints callback",
                ));
            }
            NonlinearConstraints::bound_only(&mut no_residuals)
        }
    };
    let providers = PyDict::new(py);
    if let Some(gradient) = gradient {
        providers.set_item("gradient", gradient)?;
    }
    if let Some(jacobian) = jacobian {
        providers.set_item("jacobian", jacobian)?;
    }
    let result = super::constrained_callbacks::with_callbacks(
        py,
        Some(&providers),
        &bounds,
        &errors,
        |callbacks| {
            designopt_point::constrained::verify_constrained_stationarity_with(
                &mut scalar,
                point.as_array(),
                &bounds,
                &mut nonlinear,
                &settings,
                &check,
                callbacks,
            )
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    super::point_records::stationarity_evidence(py, &result.map_err(native_error)?)
}

/// Register the constrained optimization bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyConstraintResiduals>()?;
    module.add_function(wrap_pyfunction!(optimize_constrained, module)?)?;
    module.add_function(wrap_pyfunction!(find_feasible_start, module)?)?;
    module.add_function(wrap_pyfunction!(py_nonlinear_constraint_violation, module)?)?;
    module.add_function(wrap_pyfunction!(
        py_verify_constrained_stationarity,
        module
    )?)?;
    Ok(())
}
