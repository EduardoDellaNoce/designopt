//! Keep original constrained-model evidence separate from transformed inner objectives.

use super::{
    RealArray1, RealArray2, callback_failure, counts_to_python, extract_point_bounds, native_error,
};
use designopt_core::{DesignOptError, Result};
use designopt_point::PatternSearchOptions;
use designopt_point::constrained::{
    AugmentedLagrangianOptions, ConstrainedInnerResult, ConstrainedInnerSolver,
    ConstrainedIteration, ConstrainedOptimizationResult, ConstrainedOptions, ConstraintResiduals,
    FeasibleStartOptions, FeasibleStartResult, InnerDifferentialEvolution, MovingAsymptotesOptions,
    NonlinearConstraints, PenaltyFunction, PenaltyMode, PenaltyOptions, SequentialOptions,
    SqpCurvaturePolicy, StationarityOptions,
};
use designopt_point::merit::EvaluationOptions;
use ndarray::{Array1, ArrayView1};
use numpy::{IntoPyArray, PyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::{cell::RefCell, rc::Rc};

/// Physical residual vectors: inequalities satisfy c<=tolerance, equalities satisfy abs(h)<=tolerance.
///
/// NaN is invalid. Positive infinity rejects an inequality; negative infinity
/// marks it inactive. Either equality infinity rejects the design.
#[pyclass(name = "ConstraintResiduals", frozen, module = "designoptrs")]
pub(super) struct PyConstraintResiduals {
    pub(super) inner: ConstraintResiduals,
}

#[pymethods]
impl PyConstraintResiduals {
    /// Copy optional one-dimensional residual families; absent families are empty.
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
    /// Return copied physical inequality residuals.
    #[getter]
    fn inequality<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.inequality.to_owned().into_pyarray(py)
    }
    /// Return copied physical equality residuals.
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

/// Copy one inner differential-evolution result. A subproblem draws from a stream of the base seed, and the result holds no seed.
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

/// Read inner solver selection before its overrides, regardless of dictionary order.
/// `current` is the method default. `None` lets the native method select its own solver.
/// Differential evolution reads `seed` from `inner_options`. Other options need a named solver.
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
            ConstrainedInnerSolver::QuasiNewton(settings) => ConstrainedInnerSolver::QuasiNewton(
                super::gradient::local_options_onto(Some(inner), settings)?,
            ),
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

/// Read common controls while preserving the native default of each constrained method.
/// Apply the host name of the nonfinite policy: `error` by default, and `reject` for explicit rejection.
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

pub(super) fn common_options(
    dictionary: Option<&Bound<'_, PyDict>>,
    mut options: ConstrainedOptions,
) -> PyResult<ConstrainedOptions> {
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    options.inner_solver = inner_solver(dictionary, options.inner_solver)?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "inner_solver" | "inner_options" => {}
            "max_iterations" => options.max_iterations = super::scalars::checked_extract(&value)?,
            "max_evaluations" => options.max_evaluations = super::scalars::checked_extract(&value)?,
            "objective_tolerance" => {
                options.objective_tolerance = super::scalars::checked_extract(&value)?
            }
            "stationarity" => options.stationarity = stationarity_options(value.cast::<PyDict>()?)?,
            "objective_relative_tolerance" => {
                options.objective_relative_tolerance = super::scalars::checked_extract(&value)?
            }
            "gradient_step" => options.gradient_step = super::scalars::checked_extract(&value)?,
            "jacobian_step" => options.jacobian_step = super::scalars::checked_extract(&value)?,
            "gradient_relative_points" => {
                options.gradient_relative_points =
                    super::optimization_utilities::relative_points(&value)?
            }
            "jacobian_relative_points" => {
                options.jacobian_relative_points =
                    super::optimization_utilities::relative_points(&value)?
            }
            "typical_x" => {
                options.typical_x =
                    super::optimization_utilities::coordinate_control(&value, "typical_x")?
            }
            "use_relative_step_size" => {
                options.use_relative_step_size = super::scalars::checked_extract(&value)?
            }
            "evaluation_batch_size" => {
                options.evaluation_batch_size = super::scalars::checked_extract(&value)?
            }
            "retain_derivative_records" => {
                options.retain_derivative_records = super::scalars::checked_extract(&value)?
            }
            "retain_derivatives" => {
                options.retain_derivatives = super::scalars::checked_extract(&value)?
            }
            "retain_inner_results" => {
                options.retain_inner_results = super::scalars::checked_extract(&value)?
            }
            "stationarity_tolerance" => {
                options.stationarity_tolerance = super::scalars::checked_extract(&value)?
            }
            "complementarity_tolerance" => {
                options.complementarity_tolerance = super::scalars::checked_extract(&value)?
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

/// Parse the final feasible-direction LP controls without accepting removed backend aliases.
fn stationarity_options(dictionary: &Bound<'_, PyDict>) -> PyResult<StationarityOptions> {
    let mut options = StationarityOptions::default();
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "verify" => options.verify = super::scalars::checked_extract(&value)?,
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

/// Read target SLP/SQP controls while preserving independent native coefficient solvers.
fn sequential_option(
    options: &mut SequentialOptions,
    name: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<()> {
    match name {
        "hessian_step" => options.hessian_step = super::scalars::checked_extract(value)?,
        "hessian_relative_points" => {
            options.hessian_relative_points = super::optimization_utilities::relative_points(value)?
        }
        "move_limit" => options.move_limit = super::scalars::checked_extract(value)?,
        "relative_move_limit" => {
            options.relative_move_limit = super::scalars::checked_extract(value)?
        }
        "move_limit_update" => options.move_limit_update = super::scalars::checked_extract(value)?,
        "minimum_move_limit" => {
            options.minimum_move_limit = super::scalars::checked_extract(value)?
        }
        "initial_penalty_weight" => {
            options.initial_penalty_weight = super::scalars::checked_extract(value)?
        }
        "optimality_tolerance" => {
            options.optimality_tolerance = super::scalars::checked_extract(value)?
        }
        // An omitted simplex key keeps the sequential default (tolerances 1e-6).
        "simplex_options" => {
            options.simplex_options = super::programming::simplex_options(
                Some(value.cast::<PyDict>()?),
                options.simplex_options.clone(),
            )?
        }
        "use_bfgs" => options.use_bfgs = super::scalars::checked_extract(value)?,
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
        // "backtracking_search" for Armijo, with the controls of that policy.
        "line_search_options" => {
            options.line_search_options = super::gradient::line_options(value.cast::<PyDict>()?)?
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "Unknown sequential option: {name}"
            )));
        }
    }
    Ok(())
}

/// Read reciprocal curvature, artificial-variable, and asymptote controls.
fn moving_option(
    options: &mut MovingAsymptotesOptions,
    name: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<()> {
    match name {
        "initial_asymptote_fraction" => {
            options.initial_asymptote_fraction = super::scalars::checked_extract(value)?
        }
        "asymptote_update" => options.asymptote_update = super::scalars::checked_extract(value)?,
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
        _ => {
            return Err(PyValueError::new_err(format!(
                "Unknown moving-asymptotes option: {name}"
            )));
        }
    }
    Ok(())
}

/// Read the multiplier-method penalty and reuse controls.
fn augmented_option(
    options: &mut AugmentedLagrangianOptions,
    name: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<()> {
    match name {
        "reuse_observations" => {
            options.reuse_observations = super::scalars::checked_extract(value)?
        }
        "initial_penalty" => options.initial_penalty = super::scalars::checked_extract(value)?,
        "maximum_penalty" => options.maximum_penalty = super::scalars::checked_extract(value)?,
        "penalty_growth" => options.penalty_growth = super::scalars::checked_extract(value)?,
        "required_progress" => options.required_progress = super::scalars::checked_extract(value)?,
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown augmented-lagrangian option: {name}"
            )));
        }
    }
    Ok(())
}

/// Return the optional `common` dictionary of a constrained options record.
fn common_dictionary<'py>(dictionary: &Bound<'py, PyDict>) -> PyResult<Option<Bound<'py, PyDict>>> {
    Ok(dictionary
        .get_item("common")?
        .map(|value| value.cast_into::<PyDict>())
        .transpose()?)
}

/// Read the options record of `sqp` or `slp` for `solve`, in the layout of `optimize_constrained`.
///
/// Input: None, or a dictionary with an optional `common` dictionary (the shared constrained controls)
/// and the sequential keys. Output: `SequentialOptions` with the native defaults for omitted keys.
/// Unknown keys raise ValueError; the native method validates the values before any model call.
pub(super) fn sequential_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<SequentialOptions> {
    let mut options = SequentialOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    options.common = common_options(common_dictionary(dictionary)?.as_ref(), options.common)?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        if name != "common" {
            sequential_option(&mut options, &name, &value)?;
        }
    }
    Ok(options)
}

/// Read the options record of `augmented-lagrangian` for `solve`, in the layout of `optimize_constrained`.
///
/// Input: None, or a dictionary with an optional `common` dictionary and the multiplier-method keys
/// `reuse_observations`, `initial_penalty`, `maximum_penalty`, `penalty_growth`, and `required_progress`.
/// Output: `AugmentedLagrangianOptions` with the native defaults for omitted keys. Unknown keys raise ValueError.
pub(super) fn augmented_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<AugmentedLagrangianOptions> {
    let mut options = AugmentedLagrangianOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    options.common = common_options(common_dictionary(dictionary)?.as_ref(), options.common)?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        if name != "common" {
            augmented_option(&mut options, &name, &value)?;
        }
    }
    Ok(options)
}

/// Read the options record of `mma` for `solve`, in the layout of `optimize_constrained`.
///
/// Input: None, or a dictionary with an optional `common` dictionary and the moving-asymptotes keys.
/// Output: `MovingAsymptotesOptions` with the native defaults for omitted keys. Unknown keys raise ValueError.
pub(super) fn moving_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<MovingAsymptotesOptions> {
    let mut options = MovingAsymptotesOptions::default();
    let Some(dictionary) = dictionary else {
        return Ok(options);
    };
    options.common = common_options(common_dictionary(dictionary)?.as_ref(), options.common)?;
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        if name != "common" {
            moving_option(&mut options, &name, &value)?;
        }
    }
    Ok(options)
}

/// Own a Python elementwise transform. Each physical design passes one residual row.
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

/// Read an optional penalty or barrier transform: None keeps the native formula of that option.
///
/// Input: None or a callable of the `penalty_function` form. Output: None, or the native transform.
/// Error: ValueError for a value that is neither None nor callable.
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

/// Read the `evaluation` options key: the constraint-merit policy of a gradient method with constraints.
///
/// Input: a dictionary with the optional keys `penalty_constant` (finite nonnegative `r`, default 0),
/// `inequality_penalty`, `equality_penalty`, and `inequality_barrier` (callables that receive one residual
/// row of shape `(1, m)` and return the same shape; None keeps the native squared penalty and no barrier),
/// and `inequality_lagrange`, `equality_lagrange`, `inequality_merit_weight`, and `equality_merit_weight`
/// (one real value for every residual of the group, or one value per residual; default 0).
/// Output: the native `EvaluationOptions`. Unknown keys raise ValueError; the native entry point validates
/// the values before any model call. A transform failure keeps its Python exception in `errors`.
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

/// The method options without the `evaluation` key, and the `evaluation` value, of a method that accepts constraints.
type SplitEvaluation<'py> = (Option<Bound<'py, PyDict>>, Option<Bound<'py, PyAny>>);

/// Split the `evaluation` key from the options dictionary of a method that accepts constraints.
///
/// Output: a copy of the dictionary without `evaluation` (None when no dictionary was given) and the
/// `evaluation` value (None when absent or None). The copy then goes to the reader of the method options.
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

/// Build the optional constraint source of a gradient method and its merit policy.
///
/// Inputs: the residual adapter (None without a constraints callback), the optional tolerance vectors, the
/// nonfinite policy name (`error` or `reject`), and the optional `evaluation` options value. Output: the native
/// constraints (None without a callback) and the merit policy (the native default without `evaluation`).
/// Tolerances or `evaluation` without a constraints callback raise ValueError, because no residual would read them.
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

/// Copy selected scalar-search evidence and every retained trial.
fn line_search_to_python<'py>(
    py: Python<'py>,
    search: &designopt_point::LineSearchResult,
) -> PyResult<Bound<'py, PyDict>> {
    let data = PyDict::new(py);
    data.set_item("step_size", search.step_size)?;
    data.set_item("converged", search.converged)?;
    data.set_item("n_trials", search.n_trials)?;
    let history = PyList::empty(py);
    for row in &search.iterations {
        let entry = PyDict::new(py);
        entry.set_item("iteration", row.iteration)?;
        entry.set_item("phase", row.phase.as_str())?;
        entry.set_item("step_size", row.step_size)?;
        entry.set_item("point", row.point.clone().into_pyarray(py))?;
        entry.set_item("objective_value", row.objective_value)?;
        entry.set_item("working_interval", row.working_interval)?;
        history.append(entry)?;
    }
    data.set_item("iterations", history)?;
    Ok(data)
}

/// Copy one constrained outer record, retaining nested native method evidence when available.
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
                    .map(|search| line_search_to_python(py, search))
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

/// Copy fresh physical endpoint evidence without substituting transformed inner success.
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
    item.set_item("stationarity_threshold", result.stationarity_threshold)?;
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

/// Minimize a scalar with native penalty, barrier, multiplier, sequential, or reciprocal models.
///
/// Constraint callback returns ConstraintResiduals. Tolerance vectors define the
/// exact inequality/equality dimensions. Omitting both gives 1e-6 on every row that
/// the first counted residual evaluation returns. No uncounted callback runs.
/// Callbacks receive owned points. Positive-infinity objective/residual rejection
/// remains physical rejection after finite solver views. Options contain common
/// controls plus method-specific penalty parameters. Progress observes copied
/// outer records and True stops. Return fresh original objective and residuals,
/// independent stationarity/complementarity, counts, and optional nested history.
/// Inner success alone never establishes constrained success or global optimality.
/// Optional callbacks select original derivative providers and native policy hooks.
/// Derivative and inner generators use counted owned-point request protocols.
/// Native code independently verifies custom endpoints and physical first-order evidence.
/// With vectorized=True the objective and constraints receive one 2-D array of design rows per
/// call; the objective returns one value per row and the constraints return a sequence with one
/// ConstraintResiduals per row. Complete batches then form one call per channel.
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
    let common_dictionary = options
        .map(|dictionary| dictionary.get_item("common"))
        .transpose()?
        .flatten();
    // Omitted common keys keep the native default of the selected method, for example 100 outer
    // iterations for penalty and barrier, not the 50 of the generic `ConstrainedOptions`.
    let common = common_options(
        common_dictionary
            .as_ref()
            .map(|value| value.cast::<PyDict>())
            .transpose()?,
        match designopt_core::choice!(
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
        },
    )?;
    let mut penalty = PenaltyOptions {
        common: common.clone(),
        mode: if method == "barrier" {
            PenaltyMode::Barrier
        } else {
            PenaltyMode::Exterior
        },
        ..Default::default()
    };
    let mut augmented = AugmentedLagrangianOptions {
        common: common.clone(),
        ..Default::default()
    };
    let mut sequential = SequentialOptions {
        common: common.clone(),
        ..Default::default()
    };
    let mut moving = MovingAsymptotesOptions {
        common,
        ..Default::default()
    };
    if let Some(options) = options {
        for (key, value) in options {
            let name: String = key.extract()?;
            match name.as_str() {
                "common" => {}
                "duality_gap_tolerance" if matches!(method, "penalty" | "barrier") => {
                    penalty.duality_gap_tolerance = super::scalars::checked_extract(&value)?
                }
                // None keeps the native formula of each transform.
                "penalty_function" if method == "penalty" => {
                    penalty.penalty_function = optional_penalty_function(&value, &errors)?
                }
                "barrier_function" if method == "barrier" => {
                    penalty.barrier_function = optional_penalty_function(&value, &errors)?
                }
                // The equality term of both methods; None keeps the squared residual.
                "equality_penalty_function" if matches!(method, "penalty" | "barrier") => {
                    penalty.equality_penalty_function = optional_penalty_function(&value, &errors)?
                }
                "initial_penalty_factor" if matches!(method, "penalty" | "barrier") => {
                    penalty.initial_penalty_factor = super::scalars::checked_extract(&value)?
                }
                "factor_reduction" if matches!(method, "penalty" | "barrier") => {
                    penalty.factor_reduction = super::scalars::checked_extract(&value)?
                }
                "reuse_observations" if matches!(method, "penalty" | "barrier") => {
                    penalty.reuse_observations = super::scalars::checked_extract(&value)?
                }
                _ if method == "augmented-lagrangian" => {
                    augmented_option(&mut augmented, &name, &value)?
                }
                _ if matches!(method, "slp" | "sqp") => {
                    sequential_option(&mut sequential, &name, &value)?
                }
                _ if method == "mma" => moving_option(&mut moving, &name, &value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown {method} option: {name}"
                    )));
                }
            }
        }
    }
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
    let mut constraints = super::constrained::apply_nonfinite_policy(
        NonlinearConstraints::with_optional_tolerances(
            &mut residuals,
            inequality_tolerances.map(|array| array.0),
            equality_tolerances.map(|array| array.0),
        )
        .map_err(native_error)?,
        nonfinite_policy,
    )?;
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
        |callbacks| {
            if method == "augmented-lagrangian" {
                designopt_point::constrained::augmented_lagrangian_with_callbacks(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds,
                    &mut constraints,
                    &augmented,
                    callbacks,
                    progress,
                )
            } else if method == "slp" {
                designopt_point::constrained::sequential_linear_programming_with_callbacks(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds,
                    &mut constraints,
                    &sequential,
                    callbacks,
                    progress,
                )
            } else if method == "sqp" {
                designopt_point::constrained::sequential_quadratic_programming_with_callbacks(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds,
                    &mut constraints,
                    &sequential,
                    callbacks,
                    progress,
                )
            } else if method == "mma" {
                designopt_point::constrained::method_of_moving_asymptotes_with_callbacks(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds,
                    &mut constraints,
                    &moving,
                    callbacks,
                    progress,
                )
            } else {
                designopt_point::constrained::penalty_barrier_with_callbacks(
                    &mut scalar,
                    initial_point.as_array(),
                    &bounds,
                    &mut constraints,
                    &penalty,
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

/// Find a physically feasible bounded start using only native residual evaluations.
///
/// Constraints returns ConstraintResiduals from each owned finite point. Tolerance
/// vectors define residual lengths. Options select a native inner solver, seeded
/// restarts, an independent residual budget, strict inequality margin, and history.
/// Return the best recovery point, fresh optional residuals, physical flags, native
/// status, exact counts, optional inner results, and elapsed seconds. Success
/// certifies the requested start criterion only. Failed local recovery does not
/// prove infeasibility. A positive strict_margin seeks an interior barrier start.
/// Optional callbacks can replace its inner optimizer through counted point requests.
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

/// Read feasible-start recovery controls, keeping the native default of each omitted key.
///
/// Input: None or a dictionary with `inner_solver`, `inner_options`, `random_restarts`, `random_seed`,
/// `max_evaluations`, `strict_margin`, `equality_residual_weight` (positive finite weight of the squared
/// equality excess in the recovery objective; default 1), and `retain_history`. Output: the native
/// `FeasibleStartOptions`. Unknown keys raise ValueError; the native recovery validates the values.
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

/// Copy one feasible-start recovery record: the recovered point, its fresh residuals, the flags, and inner results.
///
/// Input: the native record. Output: the `FeasibleStartResult` dictionary. `success` certifies only the
/// requested start criterion; a failed local recovery does not prove infeasibility.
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

/// Return the positive inequality violation plus the weighted squared equality violation of one residual record.
///
/// Input: one ConstraintResiduals record (inequalities c feasible when c <= 0, equalities h feasible when h = 0)
/// and a finite nonnegative equality_residual_weight w (default 1). Output: sum(max(c, 0)) + w * sum(h^2).
/// An inactive -inf inequality and an empty group add zero; a +inf inequality or an infinite equality gives
/// +inf, an overflow saturates to +inf, and a NaN residual gives NaN. For w > 0 the value is zero exactly when
/// every residual holds with zero tolerance; w = 0 ignores the equalities. No model call is made.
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

/// Test first-order stationarity of one constrained design and return the evidence.
///
/// The objective receives owned points and returns a finite scalar; optional constraints return
/// ConstraintResiduals with the optional tolerances and nonfinite_policy of optimize_constrained.
/// Without constraints the check is the projected-gradient test of the bounds. The check computes the
/// gradient and Jacobians (analytic gradient and jacobian providers, or central differences with
/// gradient_step, jacobian_step, use_relative_step_size, typical_x, and the row cap evaluation_batch_size),
/// finds the active inequalities and bounds, and solves a linear program for the steepest first-order
/// descent direction in the linearized feasible cone. It is stationary when that program ends optimal and
/// the measure max(0, -g'd)/radius is at most tolerance*scale. Known objective_value and constraint_values
/// serve as stencil base values; inequality_multipliers also activate rows with a large multiplier.
/// Return the StationarityEvidence record. No budget applies. The check is tolerance-limited first-order
/// evidence at one design; it does not prove a local minimum.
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

/// Register native physical residual records, constrained optimization, and residual-only recovery.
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
