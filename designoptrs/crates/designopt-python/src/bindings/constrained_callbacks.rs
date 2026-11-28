//! Adapt constrained policy callbacks through owned diagnostics and counted request generators.

use super::constrained::PyConstraintResiduals;
use super::programming::{PyLinearProgram, PyQuadraticProgram};
use super::{
    PyDesignBox, PyPointBounds, RealArray1, RealArray2, callback_failure, extract_point_bounds,
    native_error,
};
use designopt_core::{DesignOptError, Result};
use designopt_point::constrained::*;
use designopt_point::differentiation::ObjectiveHessian;
use designopt_point::programming::*;
use designopt_point::*;
use ndarray::{Array1, Array2, ArrayView1};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyStopIteration, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::cell::RefCell;

/// Own a validated convex reciprocal approximation in physical coordinates.
///
/// Row zero contains the objective. Remaining rows contain nonpositive inequality
/// residuals. The model uses p/(upper_pole-x)+q/(x-lower_pole)+constant on free
/// coordinates. The caller removes fixed coordinates. Equality rows are affine.
#[pyclass(name = "MmaSubproblem", frozen, module = "designoptrs")]
struct PyMmaSubproblem {
    inner: MmaSubproblem,
}

#[pymethods]
impl PyMmaSubproblem {
    /// Copy finite reciprocal coefficients, positive-width move bounds, and optional affine equalities.
    #[new]
    #[pyo3(signature = (initial_point, positive_coefficients, negative_coefficients, constants, lower_asymptote, upper_asymptote, bounds, *, equality_initial_values=None, equality_gradients=None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "A reciprocal coefficient model owns distinct objective, equality, pole, and move-bound arrays."
    )]
    fn new(
        initial_point: RealArray1,
        positive_coefficients: RealArray2,
        negative_coefficients: RealArray2,
        constants: RealArray1,
        lower_asymptote: RealArray1,
        upper_asymptote: RealArray1,
        bounds: &PyDesignBox,
        equality_initial_values: Option<RealArray1>,
        equality_gradients: Option<RealArray2>,
    ) -> PyResult<Self> {
        let inner = MmaSubproblem {
            initial_point: initial_point.0,
            positive_coefficients: positive_coefficients.0,
            negative_coefficients: negative_coefficients.0,
            constants: constants.0,
            lower_asymptote: lower_asymptote.0,
            upper_asymptote: upper_asymptote.0,
            bounds: bounds.inner.clone(),
            equality_initial_values: equality_initial_values
                .map(|array| array.0)
                .unwrap_or_else(|| Array1::zeros(0)),
            equality_gradients: equality_gradients
                .map(|array| array.0)
                .unwrap_or_else(|| Array2::zeros((0, bounds.inner.dimension()))),
        };
        inner.validate().map_err(native_error)?;
        Ok(Self { inner })
    }
    /// Return an owned copy of the native initial_point coefficient data.
    #[getter]
    fn initial_point<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner.initial_point.to_owned().into_pyarray(py)
    }
    /// Return an owned copy of the native positive_coefficients coefficient data.
    #[getter]
    fn positive_coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        self.inner.positive_coefficients.to_owned().into_pyarray(py)
    }
    /// Return an owned copy of the native negative_coefficients coefficient data.
    #[getter]
    fn negative_coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        self.inner.negative_coefficients.to_owned().into_pyarray(py)
    }
    /// Return an owned copy of the native constants coefficient data.
    #[getter]
    fn constants<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner.constants.to_owned().into_pyarray(py)
    }
    /// Return an owned copy of the native lower_asymptote coefficient data.
    #[getter]
    fn lower_asymptote<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner.lower_asymptote.to_owned().into_pyarray(py)
    }
    /// Return an owned copy of the native upper_asymptote coefficient data.
    #[getter]
    fn upper_asymptote<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner.upper_asymptote.to_owned().into_pyarray(py)
    }
    /// Return an owned copy of the native equality_initial_values coefficient data.
    #[getter]
    fn equality_initial_values<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner
            .equality_initial_values
            .to_owned()
            .into_pyarray(py)
    }
    /// Return an owned copy of the native equality_gradients coefficient data.
    #[getter]
    fn equality_gradients<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        self.inner.equality_gradients.to_owned().into_pyarray(py)
    }
    /// Return an independent copy of the finite approximation move box.
    #[getter]
    fn bounds(&self) -> PyDesignBox {
        PyDesignBox {
            inner: self.inner.bounds.clone(),
        }
    }
}

/// Keep Python hooks alive for one synchronous native solve without storing native borrows in Python.
///
/// Derivative providers may return arrays directly or use counted request
/// generators. Custom solvers return complete native result dictionaries.
/// Every scalar control uses the strict shared boundary. Native code independently
/// checks selected candidates and retains its own callback counts.
pub(super) fn with_callbacks<T>(
    py: Python<'_>,
    dictionary: Option<&Bound<'_, PyDict>>,
    bounds: &PointBounds,
    errors: &RefCell<Option<PyErr>>,
    run: impl FnOnce(&mut ConstrainedCallbacks<'_>) -> Result<T>,
) -> Result<T> {
    let loaded = (|| -> PyResult<_> {
        if let Some(dictionary) = dictionary {
            for (key, _) in dictionary {
                if !matches!(
                    key.extract::<String>()?.as_str(),
                    "gradient"
                        | "jacobian"
                        | "hessian"
                        | "hessian_model"
                        | "linear_solver"
                        | "quadratic_solver"
                        | "line_search"
                        | "move_limits"
                        | "convergence"
                        | "convergence_tolerance"
                        | "inner_optimizer"
                        | "penalty_update"
                        | "mma_solver"
                ) {
                    return Err(PyValueError::new_err(
                        "unknown constrained callback control",
                    ));
                }
            }
        }
        let get = |name: &str| {
            dictionary
                .map(|dictionary| dictionary.get_item(name))
                .transpose()
                .map(Option::flatten)
                .map(|value| value.filter(|value| !value.is_none()))
        };
        let model = match get("hessian_model")?
            .map(|value| value.extract::<String>())
            .transpose()?
            .as_deref()
            .unwrap_or("lagrangian")
        {
            "lagrangian" => ConstrainedHessianModel::Lagrangian,
            "objective" => ConstrainedHessianModel::Objective,
            _ => {
                return Err(PyValueError::new_err(
                    "hessian_model must be lagrangian or objective",
                ));
            }
        };
        let tolerance = get("convergence_tolerance")?
            .map(|value| super::scalars::checked_extract::<Option<f64>>(&value))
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
        Err(error) => return callback_failure(errors, error),
    };
    let mut gradient_provider = ObjectiveGradient::new(
        |objective: &mut dyn Objective, point: ArrayView1<'_, f64>| {
            let value = derivative_request(
                py,
                gradient.as_ref().expect("gradient supplied"),
                objective,
                point,
                bounds,
                errors,
            )?;
            match value.extract::<RealArray1>() {
                Ok(value) => Ok(value.0),
                Err(error) => callback_failure(errors, error),
            }
        },
    );
    let mut hessian_provider = ObjectiveHessian::new(
        |objective: &mut dyn Objective, point: ArrayView1<'_, f64>| {
            let value = derivative_request(
                py,
                hessian.as_ref().expect("Hessian supplied"),
                objective,
                point,
                bounds,
                errors,
            )?;
            match value.extract::<RealArray2>() {
                Ok(value) => Ok(value.0),
                Err(error) => callback_failure(errors, error),
            }
        },
    );
    let mut jacobian_provider = ContextConstraintJacobian::new(
        |constraints: &mut dyn ConstraintCallback, point: ArrayView1<'_, f64>| {
            if errors.borrow().is_some() {
                return Err(DesignOptError::Evaluation(
                    "Python callback already failed".into(),
                ));
            }
            let request = match jacobian
                .as_ref()
                .expect("Jacobian supplied")
                .call1((point.to_owned().into_pyarray(py),))
            {
                Ok(value) => value,
                Err(error) => return callback_failure(errors, error),
            };
            let value = residual_requests(py, request, constraints, bounds, errors)?;
            match value.extract::<(RealArray2, RealArray2)>() {
                Ok((inequality, equality)) => Ok(ConstraintJacobians {
                    inequality: inequality.0,
                    equality: equality.0,
                }),
                Err(error) => callback_failure(errors, error),
            }
        },
    );
    let mut linear_solver = |program: &LinearProgram, options: &SimplexOptions| {
        let result = simplex_options_to_python(py, options)
            .and_then(|options| {
                linear.as_ref().expect("linear solver supplied").call1((
                    PyLinearProgram {
                        inner: program.clone(),
                    },
                    options,
                ))
            })
            .and_then(|value| program_result_from_python(&value));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(errors, error),
        }
    };
    let mut quadratic_solver =
        |program: &QuadraticProgram, point: ArrayView1<'_, f64>, options: &ActiveSetOptions| {
            let result = active_options_to_python(py, options)
                .and_then(|options| {
                    quadratic
                        .as_ref()
                        .expect("quadratic solver supplied")
                        .call1((
                            PyQuadraticProgram {
                                inner: program.clone(),
                            },
                            point.to_owned().into_pyarray(py),
                            options,
                        ))
                })
                .and_then(|value| program_result_from_python(&value));
            match result {
                Ok(value) => Ok(value),
                Err(error) => callback_failure(errors, error),
            }
        };
    let mut line_search = |objective: &mut dyn Objective,
                           point: ArrayView1<'_, f64>,
                           direction: ArrayView1<'_, f64>,
                           maximum: f64| {
        super::line_search::custom_search(
            py,
            line.as_ref().expect("line search supplied"),
            objective,
            point,
            direction,
            maximum,
            bounds,
            errors,
        )
    };
    let mut move_limits = |point: ArrayView1<'_, f64>, allowance: f64, domain: &PointBounds| {
        let result = moves
            .as_ref()
            .expect("move callback supplied")
            .call1((
                point.to_owned().into_pyarray(py),
                allowance,
                PyPointBounds {
                    inner: domain.clone(),
                },
            ))
            .and_then(|value| {
                let bounds = extract_point_bounds(&value)?;
                bounds.finite_box().map_err(native_error)
            });
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(errors, error),
        }
    };
    // The host callback receives one copied `ConvergenceState` record. Constrained methods always pass the
    // endpoint residuals in its `constraints` field.
    let mut convergence_rule = |state: &ConvergenceState<'_>| {
        let result = super::point_records::convergence_state(py, state)
            .and_then(|record| {
                convergence
                    .as_ref()
                    .expect("convergence supplied")
                    .call1((record,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match result {
            Ok(value) => value,
            Err(error) => {
                let _: Result<()> = callback_failure(errors, error);
                true
            }
        }
    };
    let mut inner_optimizer = |objective: &mut dyn Objective,
                               point: ArrayView1<'_, f64>,
                               domain: &PointBounds,
                               budget: Option<usize>| {
        let request = match inner.as_ref().expect("inner optimizer supplied").call1((
            point.to_owned().into_pyarray(py),
            PyPointBounds {
                inner: domain.clone(),
            },
            budget,
        )) {
            Ok(value) => value,
            Err(error) => return callback_failure(errors, error),
        };
        let value = scalar_requests(py, request, objective, domain, errors)?;
        match custom_inner_result_from_python(&value) {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(errors, error),
        }
    };
    let mut penalty_update = |initial: f64, current: f64, iteration: usize| {
        let result = penalty
            .as_ref()
            .expect("penalty update supplied")
            .call1((initial, current, iteration))
            .and_then(|value| super::scalars::checked_extract::<f64>(&value));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(errors, error),
        }
    };
    let mut mma_solver = |context: &MmaSubproblemContext| match invoke_mma_solver(
        py,
        mma.as_ref().expect("MMA solver supplied"),
        context,
    ) {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(errors, error),
    };
    let mut callbacks = ConstrainedCallbacks {
        gradient: if gradient.is_some() {
            Some(&mut gradient_provider)
        } else {
            None
        },
        jacobian: if jacobian.is_some() {
            Some(&mut jacobian_provider)
        } else {
            None
        },
        hessian: if hessian.is_some() {
            Some(&mut hessian_provider)
        } else {
            None
        },
        hessian_model,
        linear_solver: if linear.is_some() {
            Some(&mut linear_solver)
        } else {
            None
        },
        quadratic_solver: if quadratic.is_some() {
            Some(&mut quadratic_solver)
        } else {
            None
        },
        line_search: if line.is_some() {
            Some(&mut line_search)
        } else {
            None
        },
        move_limits: if moves.is_some() {
            Some(&mut move_limits)
        } else {
            None
        },
        convergence: if convergence.is_some() {
            Some(&mut convergence_rule)
        } else {
            None
        },
        convergence_tolerance,
        inner_optimizer: if inner.is_some() {
            Some(&mut inner_optimizer)
        } else {
            None
        },
        penalty_update: if penalty.is_some() {
            Some(&mut penalty_update)
        } else {
            None
        },
        mma_solver: if mma.is_some() {
            Some(&mut mma_solver)
        } else {
            None
        },
    };
    run(&mut callbacks)
}

/// Reject method-specific hooks that the selected native method cannot use before model work.
pub(super) fn validate_method_callbacks(
    method: &str,
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let Some(dictionary) = dictionary else {
        return Ok(());
    };
    for (key, value) in dictionary {
        if value.is_none() {
            continue;
        }
        let name: String = key.extract()?;
        let supported = ConstrainedCallbacks::supports_control(method, &name).ok_or_else(|| {
            PyValueError::new_err(format!("unknown constrained callback control: {name}"))
        })?;
        if !supported {
            return Err(PyValueError::new_err(format!(
                "callback {name} is not used by method {method}"
            )));
        }
    }
    Ok(())
}

/// Invoke a derivative provider with an owned point and service its actual counted scalar requests.
///
/// A provider returns an owned derivative array directly, or a generator yielding
/// finite box-feasible point copies and returning its derivative array. Rust sends
/// actual scalar values. No borrowed native scalar escapes into Python. The caller
/// parses the array and the native algorithm validates its shape and finite values.
pub(super) fn derivative_request<'py>(
    py: Python<'py>,
    callback: &Bound<'py, PyAny>,
    objective: &mut dyn Objective,
    point: ArrayView1<'_, f64>,
    bounds: &PointBounds,
    errors: &RefCell<Option<PyErr>>,
) -> Result<Bound<'py, PyAny>> {
    if errors.borrow().is_some() {
        return Err(DesignOptError::Evaluation(
            "Python callback already failed".into(),
        ));
    }
    let request = match callback.call1((point.to_owned().into_pyarray(py),)) {
        Ok(value) => value,
        Err(error) => return callback_failure(errors, error),
    };
    scalar_requests(py, request, objective, bounds, errors)
}

/// Drive a request generator with owned finite box probes of the actual counted native scalar.
///
/// A direct return is accepted when no send method exists. Generator yields are
/// copied design vectors. Rust sends each actual scalar back and returns the
/// StopIteration value. Native budget failures close suspended generators and
/// remain native termination. Original Python errors retain their identity.
fn scalar_requests<'py>(
    py: Python<'py>,
    request: Bound<'py, PyAny>,
    objective: &mut dyn Objective,
    bounds: &PointBounds,
    errors: &RefCell<Option<PyErr>>,
) -> Result<Bound<'py, PyAny>> {
    let is_generator = match request.hasattr("send") {
        Ok(value) => value,
        Err(error) => return callback_failure(errors, error),
    };
    if !is_generator {
        return Ok(request);
    }
    let mut next = request.call_method1("send", (py.None(),));
    loop {
        let value = match next {
            Ok(value) => value,
            Err(error) if error.is_instance_of::<PyStopIteration>(py) => {
                return match error.value(py).getattr("value") {
                    Ok(value) => Ok(value),
                    Err(error) => callback_failure(errors, error),
                };
            }
            Err(error) => return callback_failure(errors, error),
        };
        let point =
            value.extract::<RealArray1>().and_then(|point| {
                if point.0.len() != bounds.dimension()
                    || point.0.iter().enumerate().any(|(i, &x)| {
                        !x.is_finite() || x < bounds.lower()[i] || x > bounds.upper()[i]
                    })
                {
                    Err(PyValueError::new_err(
                        "counted callback probes must be finite box-feasible vectors",
                    ))
                } else {
                    Ok(point.0)
                }
            });
        let point = match point {
            Ok(point) => point,
            Err(error) => {
                let _: Result<()> = callback_failure(errors, error);
                let _ = request.call_method0("close");
                return Err(DesignOptError::Evaluation(
                    "invalid counted callback probe".into(),
                ));
            }
        };
        let scalar = match objective.evaluate(point.view()) {
            Ok(value) => value,
            Err(error) => {
                if let Err(cleanup) = request.call_method0("close") {
                    let _: Result<()> = callback_failure(errors, cleanup);
                }
                return Err(error);
            }
        };
        next = request.call_method1("send", (scalar,));
    }
}

/// Drive an owned-point request generator through the actual counted physical residual callback.
fn residual_requests<'py>(
    py: Python<'py>,
    request: Bound<'py, PyAny>,
    constraints: &mut dyn ConstraintCallback,
    bounds: &PointBounds,
    errors: &RefCell<Option<PyErr>>,
) -> Result<Bound<'py, PyAny>> {
    let is_generator = match request.hasattr("send") {
        Ok(value) => value,
        Err(error) => return callback_failure(errors, error),
    };
    if !is_generator {
        return Ok(request);
    }
    let mut next = request.call_method1("send", (py.None(),));
    loop {
        let value = match next {
            Ok(value) => value,
            Err(error) if error.is_instance_of::<PyStopIteration>(py) => {
                return match error.value(py).getattr("value") {
                    Ok(value) => Ok(value),
                    Err(error) => callback_failure(errors, error),
                };
            }
            Err(error) => return callback_failure(errors, error),
        };
        let point =
            value.extract::<RealArray1>().and_then(|point| {
                if point.0.len() != bounds.dimension()
                    || point.0.iter().enumerate().any(|(i, &x)| {
                        !x.is_finite() || x < bounds.lower()[i] || x > bounds.upper()[i]
                    })
                {
                    Err(PyValueError::new_err(
                        "counted residual probes must be finite box-feasible vectors",
                    ))
                } else {
                    Ok(point.0)
                }
            });
        let point = match point {
            Ok(point) => point,
            Err(error) => {
                let _: Result<()> = callback_failure(errors, error);
                let _ = request.call_method0("close");
                return Err(DesignOptError::Evaluation(
                    "invalid counted residual probe".into(),
                ));
            }
        };
        let residuals = match constraints.evaluate(point.view()) {
            Ok(value) => value,
            Err(error) => {
                if let Err(cleanup) = request.call_method0("close") {
                    let _: Result<()> = callback_failure(errors, cleanup);
                }
                return Err(error);
            }
        };
        let sent = Py::new(py, PyConstraintResiduals { inner: residuals });
        next = sent.and_then(|value| request.call_method1("send", (value,)));
    }
}

/// Construct copied native simplex controls for a custom affine model solver.
fn simplex_options_to_python<'py>(
    py: Python<'py>,
    options: &SimplexOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("max_iterations", options.max_iterations)?;
    item.set_item("feasibility_tolerance", options.feasibility_tolerance)?;
    item.set_item("optimality_tolerance", options.optimality_tolerance)?;
    item.set_item("retain_history", options.retain_history)?;
    item.set_item("retain_tableau", options.retain_tableau)?;
    item.set_item("history_limit", options.history_limit)?;
    Ok(item)
}

/// Construct copied native active-set controls for a custom quadratic model solver.
fn active_options_to_python<'py>(
    py: Python<'py>,
    options: &ActiveSetOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("max_iterations", options.max_iterations)?;
    item.set_item(
        "feasibility_max_iterations",
        options.feasibility_max_iterations,
    )?;
    item.set_item("feasibility_tolerance", options.feasibility_tolerance)?;
    item.set_item("optimality_tolerance", options.optimality_tolerance)?;
    item.set_item("rank_tolerance", options.rank_tolerance)?;
    item.set_item("lagrange_tolerance", options.lagrange_tolerance)?;
    item.set_item(
        "tangent_basis",
        match options.tangent_basis {
            TangentBasis::GramSchmidt => "gram-schmidt",
            TangentBasis::Householder => "householder",
        },
    )?;
    item.set_item("retain_history", options.retain_history)?;
    Ok(item)
}

/// Require one supplied diagnostic field; unavailable fields must explicitly contain None.
fn required<'py>(dictionary: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    dictionary
        .get_item(name)?
        .ok_or_else(|| PyValueError::new_err(format!("native callback result requires {name}")))
}

/// Read an evidence key that older callback replies can omit: a missing key or None gives None.
///
/// The optional evidence of newer native records (a simplex `tableau`, `infeasibility_candidates`) uses
/// this reader, so a custom solver reply keeps the evidence that it supplies and stays valid without it.
fn omissible<'py>(
    dictionary: &Bound<'py, PyDict>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(dictionary.get_item(name)?.filter(|value| !value.is_none()))
}

/// Preserve None as unavailable or parse one fully supplied native evidence value.
fn optional<T>(
    value: &Bound<'_, PyAny>,
    parse: impl FnOnce(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Option<T>> {
    if value.is_none() {
        Ok(None)
    } else {
        parse(value).map(Some)
    }
}

/// Parse every supplied sequence item without deriving counts from retained history.
fn sequence<T>(
    value: &Bound<'_, PyAny>,
    mut parse: impl FnMut(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    value
        .try_iter()?
        .map(|value| value.and_then(|value| parse(&value)))
        .collect()
}

/// Canonical names of `optimization status`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const OPTIMIZATION_STATUS_NAMES: &[&str] = &[
    "converged",
    "optimal",
    "objective_threshold",
    "max_iterations",
    "max_evaluations",
    "evaluations_completed",
    "no_finite_candidate",
    "final_objective_threshold_failed",
    "rejected_design",
    "final_feasibility_failed",
    "best_feasible_selected",
    "infeasible",
    "unbounded",
    "no_feasible_step",
    "no_representable_progress",
    "stalled",
    "stopped",
    "numerical_error",
    "max_model_fits",
    "max_acquisition_rows",
];

/// Preserve the exact declared native termination category supplied by a custom solver.
fn optimization_status_from_python(value: &Bound<'_, PyAny>) -> PyResult<OptimizationStatus> {
    match designopt_core::choice!(
        value.extract::<String>()?.as_str(),
        OPTIMIZATION_STATUS_NAMES
    ) {
        Some("converged") => Ok(OptimizationStatus::Converged),
        Some("optimal") => Ok(OptimizationStatus::Optimal),
        Some("objective_threshold") => Ok(OptimizationStatus::ObjectiveThreshold),
        Some("max_iterations") => Ok(OptimizationStatus::MaxIterations),
        Some("max_evaluations") => Ok(OptimizationStatus::MaxEvaluations),
        Some("evaluations_completed") => Ok(OptimizationStatus::EvaluationsCompleted),
        Some("no_finite_candidate") => Ok(OptimizationStatus::NoFiniteCandidate),
        Some("final_objective_threshold_failed") => {
            Ok(OptimizationStatus::FinalObjectiveThresholdFailed)
        }
        Some("rejected_design") => Ok(OptimizationStatus::RejectedDesign),
        Some("final_feasibility_failed") => Ok(OptimizationStatus::FinalFeasibilityFailed),
        Some("best_feasible_selected") => Ok(OptimizationStatus::BestFeasibleSelected),
        Some("infeasible") => Ok(OptimizationStatus::Infeasible),
        Some("unbounded") => Ok(OptimizationStatus::Unbounded),
        Some("no_feasible_step") => Ok(OptimizationStatus::NoFeasibleStep),
        Some("no_representable_progress") => Ok(OptimizationStatus::NoRepresentableProgress),
        Some("stalled") => Ok(OptimizationStatus::Stalled),
        Some("stopped") => Ok(OptimizationStatus::Stopped),
        Some("numerical_error") => Ok(OptimizationStatus::NumericalError),
        Some("max_model_fits") => Ok(OptimizationStatus::MaxModelFits),
        Some("max_acquisition_rows") => Ok(OptimizationStatus::MaxAcquisitionRows),
        _ => Err(PyValueError::new_err(
            designopt_core::choice_names::unknown_choice(
                "optimization status",
                &value.to_string(),
                OPTIMIZATION_STATUS_NAMES,
            ),
        )),
    }
}

/// Parse complete KktEvidence evidence with strict scalar controls and owned numerical arrays.
fn kkt_evidence_from_python(value: &Bound<'_, PyAny>) -> PyResult<KktEvidence> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(KktEvidence {
        primal_residual: super::scalars::checked_extract(&required(
            dictionary,
            "primal_residual",
        )?)?,
        stationarity_residual: super::scalars::checked_extract(&required(
            dictionary,
            "stationarity_residual",
        )?)?,
        dual_residual: super::scalars::checked_extract(&required(dictionary, "dual_residual")?)?,
        complementarity_residual: super::scalars::checked_extract(&required(
            dictionary,
            "complementarity_residual",
        )?)?,
        dual_lower_bound: super::scalars::checked_extract(&required(
            dictionary,
            "dual_lower_bound",
        )?)?,
        duality_gap: super::scalars::checked_extract(&required(dictionary, "duality_gap")?)?,
    })
}

/// Parse complete ProgramIteration evidence with strict scalar controls and owned numerical arrays.
fn program_iteration_from_python(value: &Bound<'_, PyAny>) -> PyResult<ProgramIteration> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(ProgramIteration {
        iteration: super::scalars::checked_extract(&required(dictionary, "iteration")?)?,
        phase: u8::try_from(super::scalars::checked_extract::<usize>(&required(
            dictionary, "phase",
        )?)?)
        .map_err(|_| PyValueError::new_err("phase must fit an unsigned byte"))?,
        point: required(dictionary, "point")?.extract::<RealArray1>()?.0,
        objective_value: super::scalars::checked_extract(&required(
            dictionary,
            "objective_value",
        )?)?,
        active_inequalities: super::scalars::checked_extract(&required(
            dictionary,
            "active_inequalities",
        )?)?,
        basis: super::scalars::checked_extract(&required(dictionary, "basis")?)?,
        step_size: super::scalars::checked_extract(&required(dictionary, "step_size")?)?,
        // A supplied tableau (for example from `solve_linear_program` with `retain_tableau`) is kept.
        tableau: omissible(dictionary, "tableau")?
            .map(|value| Ok::<_, PyErr>(value.extract::<RealArray2>()?.0))
            .transpose()?,
    })
}

/// Parse one tested Phase-I dual candidate; `contradiction` and `stationarity_residual` may be None.
fn infeasibility_candidate_from_python(
    value: &Bound<'_, PyAny>,
) -> PyResult<InfeasibilityCandidate> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(InfeasibilityCandidate {
        separation: super::scalars::checked_extract(&required(dictionary, "separation")?)?,
        inequality_multipliers: required(dictionary, "inequality_multipliers")?
            .extract::<RealArray1>()?
            .0,
        equality_multipliers: required(dictionary, "equality_multipliers")?
            .extract::<RealArray1>()?
            .0,
        contradiction: super::scalars::checked_extract(&required(dictionary, "contradiction")?)?,
        stationarity_residual: super::scalars::checked_extract(&required(
            dictionary,
            "stationarity_residual",
        )?)?,
    })
}

/// Parse complete InfeasibilityCertificate evidence with strict scalar controls and owned numerical arrays.
fn infeasibility_certificate_from_python(
    value: &Bound<'_, PyAny>,
) -> PyResult<InfeasibilityCertificate> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(InfeasibilityCertificate {
        inequality_multipliers: required(dictionary, "inequality_multipliers")?
            .extract::<RealArray1>()?
            .0,
        equality_multipliers: required(dictionary, "equality_multipliers")?
            .extract::<RealArray1>()?
            .0,
        contradiction: super::scalars::checked_extract(&required(dictionary, "contradiction")?)?,
    })
}

/// Parse complete ProgramResult evidence with strict scalar controls and owned numerical arrays.
fn program_result_from_python(value: &Bound<'_, PyAny>) -> PyResult<ProgramResult> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(ProgramResult {
        point: required(dictionary, "point")?.extract::<RealArray1>()?.0,
        initial_point: required(dictionary, "initial_point")?
            .extract::<RealArray1>()?
            .0,
        preparation_program: optional(&required(dictionary, "preparation_program")?, |value| {
            let program = value.extract::<PyRef<'_, PyLinearProgram>>()?;
            Ok(Box::new(program.inner.clone()))
        })?,
        preparation_result: optional(&required(dictionary, "preparation_result")?, |value| {
            program_result_from_python(value).map(Box::new)
        })?,
        objective_value: super::scalars::checked_extract(&required(
            dictionary,
            "objective_value",
        )?)?,
        status: optimization_status_from_python(&required(dictionary, "status")?)?,
        success: super::scalars::checked_extract(&required(dictionary, "success")?)?,
        feasible: super::scalars::checked_extract(&required(dictionary, "feasible")?)?,
        message: super::scalars::checked_extract(&required(dictionary, "message")?)?,
        n_iterations: super::scalars::checked_extract(&required(dictionary, "n_iterations")?)?,
        phase_one_iterations: super::scalars::checked_extract(&required(
            dictionary,
            "phase_one_iterations",
        )?)?,
        phase_one_objective: super::scalars::checked_extract(&required(
            dictionary,
            "phase_one_objective",
        )?)?,
        inequality_multipliers: required(dictionary, "inequality_multipliers")?
            .extract::<RealArray1>()?
            .0,
        equality_multipliers: required(dictionary, "equality_multipliers")?
            .extract::<RealArray1>()?
            .0,
        lower_bound_multipliers: required(dictionary, "lower_bound_multipliers")?
            .extract::<RealArray1>()?
            .0,
        upper_bound_multipliers: required(dictionary, "upper_bound_multipliers")?
            .extract::<RealArray1>()?
            .0,
        active_inequalities: required(dictionary, "active_inequalities")?
            .extract::<super::BooleanArray1>()?
            .0,
        evidence: kkt_evidence_from_python(&required(dictionary, "evidence")?)?,
        unbounded_ray: optional(&required(dictionary, "unbounded_ray")?, |value| {
            Ok(value.extract::<RealArray1>()?.0)
        })?,
        infeasibility_certificate: optional(
            &required(dictionary, "infeasibility_certificate")?,
            infeasibility_certificate_from_python,
        )?,
        // Supplied Phase-I candidates are kept; a reply without the key has none.
        infeasibility_candidates: omissible(dictionary, "infeasibility_candidates")?
            .map(|value| sequence(&value, infeasibility_candidate_from_python))
            .transpose()?
            .unwrap_or_default(),
        minimum_scaled_eigenvalue: super::scalars::checked_extract(&required(
            dictionary,
            "minimum_scaled_eigenvalue",
        )?)?,
        elapsed_seconds: super::scalars::checked_extract(&required(
            dictionary,
            "elapsed_seconds",
        )?)?,
        history: sequence(
            &required(dictionary, "history")?,
            program_iteration_from_python,
        )?,
    })
}

/// Parse complete CustomInnerResult evidence with strict scalar controls and owned numerical arrays.
fn custom_inner_result_from_python(value: &Bound<'_, PyAny>) -> PyResult<CustomInnerResult> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(CustomInnerResult {
        point: required(dictionary, "point")?.extract::<RealArray1>()?.0,
        status: optimization_status_from_python(&required(dictionary, "status")?)?,
        n_iterations: super::scalars::checked_extract(&required(dictionary, "n_iterations")?)?,
        message: super::scalars::checked_extract(&required(dictionary, "message")?)?,
    })
}

/// Own the artificial-variable model so Python callables cannot outlive native borrows.
#[pyclass(name = "MmaSubproblemContext", frozen, module = "designoptrs")]
struct PyMmaCallbackContext {
    inner: MmaSubproblemContext,
}

/// Accept a single variable vector or a matrix of variable rows.
fn variable_rows(value: &Bound<'_, PyAny>) -> PyResult<Array2<f64>> {
    if let Ok(vector) = value.extract::<RealArray1>() {
        return Array2::from_shape_vec((1, vector.0.len()), vector.0.to_vec())
            .map_err(|e| PyValueError::new_err(e.to_string()));
    }
    Ok(value.extract::<RealArray2>()?.0)
}

#[pymethods]
impl PyMmaCallbackContext {
    /// Return the complete subproblem objective for each supplied [x,y] row.
    fn objective<'py>(
        &self,
        py: Python<'py>,
        variables: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
        let rows = variable_rows(variables)?;
        let mut values = Array1::zeros(rows.nrows());
        for (i, row) in rows.rows().into_iter().enumerate() {
            values[i] = self.inner.objective(row).map_err(native_error)?;
        }
        Ok(values.into_pyarray(py))
    }
    /// Return approximation(x)-y for each supplied variable row.
    fn constraints<'py>(
        &self,
        py: Python<'py>,
        variables: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
        let rows = variable_rows(variables)?;
        let width = self
            .inner
            .constraints(self.inner.initial_point.view())
            .map_err(native_error)?
            .len();
        let mut values = Vec::new();
        let mut residual_width = None;
        for row in rows.rows() {
            let residual = self.inner.constraints(row).map_err(native_error)?;
            residual_width = Some(residual.len());
            values.extend(residual);
        }
        let columns = residual_width.unwrap_or(width);
        Ok(Array2::from_shape_vec((rows.nrows(), columns), values)
            .map_err(|e| PyValueError::new_err(e.to_string()))?
            .into_pyarray(py))
    }
}

/// Invoke the target four-argument solver with owned callbacks and strict tri-state success.
fn invoke_mma_solver(
    py: Python<'_>,
    solver: &Bound<'_, PyAny>,
    context: &MmaSubproblemContext,
) -> PyResult<MmaSubproblemSelection> {
    let model = Py::new(
        py,
        PyMmaCallbackContext {
            inner: context.clone(),
        },
    )?;
    let model = model.bind(py);
    let bounds = PointBounds::new(context.bounds.lower.clone(), context.bounds.upper.clone())
        .map_err(native_error)?;
    let result = solver.call1((
        model.getattr("objective")?,
        context.initial_point.clone().into_pyarray(py),
        PyPointBounds { inner: bounds },
        model.getattr("constraints")?,
    ))?;
    let pair = result.cast::<PyTuple>()?;
    if pair.len() != 2 {
        return Err(PyValueError::new_err(
            "MMA solver must return (variables, success)",
        ));
    }
    Ok(MmaSubproblemSelection {
        variables: pair.get_item(0)?.extract::<RealArray1>()?.0,
        success: super::scalars::checked_extract(&pair.get_item(1)?)?,
    })
}

/// Copy all available final perturbed-KKT evidence without filling unavailable custom fields.
pub(super) fn mma_result_to_python<'py>(
    py: Python<'py>,
    result: &MmaSubproblemResult,
) -> PyResult<Bound<'py, PyDict>> {
    let data = PyDict::new(py);
    data.set_item("point", result.point.clone().into_pyarray(py))?;
    data.set_item(
        "artificial_variables",
        result.artificial_variables.clone().into_pyarray(py),
    )?;
    data.set_item("objective_value", result.objective_value)?;
    data.set_item("success", result.success)?;
    data.set_item("message", &result.message)?;
    data.set_item("iterations", result.iterations)?;
    data.set_item("residual_norm", result.residual_norm)?;
    data.set_item("barrier_parameter", result.barrier_parameter)?;
    data.set_item(
        "multipliers",
        result
            .multipliers
            .as_ref()
            .map(|a| a.clone().into_pyarray(py)),
    )?;
    Ok(data)
}

/// Read positive artificial costs and the final subproblem tolerance/per-level iteration limit.
fn mma_options_from_python(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<MmaSubproblemOptions> {
    let mut options = MmaSubproblemOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let key: String = key.extract()?;
            match key.as_str() {
                "artificial_linear_cost" => {
                    options.artificial_linear_cost = super::scalars::checked_extract(&value)?
                }
                "artificial_quadratic_cost" => {
                    options.artificial_quadratic_cost = super::scalars::checked_extract(&value)?
                }
                "tolerance" => options.tolerance = super::scalars::checked_extract(&value)?,
                "max_iterations" => {
                    options.max_iterations = super::scalars::checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "Unknown MMA subproblem option: {key}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Solve a finite free-coordinate reciprocal model and return artificial-variable/KKT evidence.
#[pyfunction(name="mma_subproblem",signature=(problem,*,options=None,solver=None))]
fn py_mma_subproblem<'py>(
    py: Python<'py>,
    problem: &PyMmaSubproblem,
    options: Option<&Bound<'py, PyDict>>,
    solver: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = mma_options_from_python(options)?;
    let errors = RefCell::new(None);
    let mut callback = |context: &MmaSubproblemContext| match invoke_mma_solver(
        py,
        solver.as_ref().expect("solver supplied"),
        context,
    ) {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(&errors, error),
    };
    let result = mma_subproblem(
        &problem.inner,
        &options,
        if solver.is_some() {
            Some(&mut callback as &mut dyn MmaSubproblemSolver)
        } else {
            None
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    mma_result_to_python(py, &result.map_err(native_error)?)
}

/// Register complete finite coefficient inputs and owned callback contexts.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMmaSubproblem>()?;
    module.add_class::<PyMmaCallbackContext>()?;
    module.add_function(wrap_pyfunction!(py_mma_subproblem, module)?)?;
    Ok(())
}
