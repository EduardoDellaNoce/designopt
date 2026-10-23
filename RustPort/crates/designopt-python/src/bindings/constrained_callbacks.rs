//! Adapt constrained policy callbacks through owned diagnostics and counted request generators.

use super::constrained::PyConstraintResiduals;
use super::programming::{PyLinearProgram, PyQuadraticProgram};
use super::{PyDesignBox, RealArray1, RealArray2, callback_failure, native_error};
use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_point::constrained::*;
use designopt_point::differentiation::ObjectiveHessian;
use designopt_point::line_search::LineSearchPhase;
use designopt_point::programming::*;
use designopt_point::*;
use ndarray::{Array1, Array2, ArrayView1};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyStopIteration, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cell::RefCell;

/// Own a validated convex reciprocal approximation in physical coordinates.
///
/// Row zero contains the objective. Remaining rows contain nonpositive inequality
/// residuals. The model uses p/(upper_pole-x)+q/(x-lower_pole)+constant on free
/// coordinates. Fixed coefficient columns must be zero. Equality rows are affine.
#[pyclass(name = "MmaSubproblem", frozen, module = "designopt_rust")]
struct PyMmaSubproblem {
    inner: MmaSubproblem,
}

#[pymethods]
impl PyMmaSubproblem {
    /// Copy reciprocal coefficients, finite move bounds, matching point, and optional affine residual families.
    #[new]
    #[pyo3(signature = (initial_point, positive_coefficients, negative_coefficients, constants, lower_asymptote, upper_asymptote, bounds, *, equality_initial_values=None, equality_gradients=None, inequality_tolerances=None, equality_tolerances=None))]
    #[allow(
        clippy::too_many_arguments,
        reason = "A reciprocal coefficient model owns distinct objective, equality, pole, and tolerance arrays."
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
        inequality_tolerances: Option<RealArray1>,
        equality_tolerances: Option<RealArray1>,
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
            tolerances: ConstraintTolerances::new(
                inequality_tolerances
                    .map(|array| array.0)
                    .unwrap_or_else(|| Array1::zeros(0)),
                equality_tolerances
                    .map(|array| array.0)
                    .unwrap_or_else(|| Array1::zeros(0)),
            )
            .map_err(native_error)?,
        };
        inner.validate().map_err(native_error)?;
        Ok(Self { inner })
    }
    /// Evaluate the finite native reciprocal objective at one point inside its move box.
    fn objective(&self, point: RealArray1) -> PyResult<f64> {
        self.inner.objective(point.as_array()).map_err(native_error)
    }
    /// Evaluate native reciprocal inequalities and affine equalities at one bounded point.
    fn constraints(&self, point: RealArray1) -> PyResult<PyConstraintResiduals> {
        Ok(PyConstraintResiduals {
            inner: self
                .inner
                .evaluate_constraints(point.as_array())
                .map_err(native_error)?,
        })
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
    /// Return copied physical inequality approximation tolerances.
    #[getter]
    fn inequality_tolerances<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner.tolerances.inequality.to_owned().into_pyarray(py)
    }
    /// Return copied physical equality approximation tolerances.
    #[getter]
    fn equality_tolerances<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner.tolerances.equality.to_owned().into_pyarray(py)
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
    bounds: &DesignBox,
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
    let mut move_limits = |point: ArrayView1<'_, f64>, allowance: f64, domain: &DesignBox| {
        let result = moves
            .as_ref()
            .expect("move callback supplied")
            .call1((
                point.to_owned().into_pyarray(py),
                allowance,
                PyDesignBox {
                    inner: domain.clone(),
                },
            ))
            .and_then(|value| {
                let bounds = value.extract::<PyRef<'_, PyDesignBox>>()?;
                Ok(bounds.inner.clone())
            });
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(errors, error),
        }
    };
    let mut convergence_rule =
        |old: f64, new: f64, residuals: &ConstraintResiduals, iteration: usize, tolerance: f64| {
            let result = convergence
                .as_ref()
                .expect("convergence supplied")
                .call1((
                    old,
                    new,
                    PyConstraintResiduals {
                        inner: residuals.clone(),
                    },
                    iteration,
                    tolerance,
                ))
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
                               domain: &DesignBox,
                               budget: Option<usize>| {
        let request = match inner.as_ref().expect("inner optimizer supplied").call1((
            point.to_owned().into_pyarray(py),
            PyDesignBox {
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
    let mut mma_solver = |problem: &MmaSubproblem, options: &AugmentedLagrangianOptions| {
        let result = augmented_options_to_python(py, options)
            .and_then(|options| {
                mma.as_ref().expect("MMA solver supplied").call1((
                    PyMmaSubproblem {
                        inner: problem.clone(),
                    },
                    options,
                ))
            })
            .and_then(|value| constrained_optimization_result_from_python(&value));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(errors, error),
        }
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
        let supported = match name.as_str() {
            "gradient" | "jacobian" | "convergence" | "convergence_tolerance" => {
                method != "feasible_start"
            }
            "hessian" | "hessian_model" | "quadratic_solver" => {
                method == "sequential_quadratic_programming"
            }
            "linear_solver" => method == "sequential_linear_programming",
            "line_search" => matches!(
                method,
                "sequential_linear_programming"
                    | "sequential_quadratic_programming"
                    | "moving_asymptotes"
            ),
            "move_limits" => matches!(
                method,
                "sequential_linear_programming" | "sequential_quadratic_programming"
            ),
            "inner_optimizer" => matches!(
                method,
                "penalty" | "log_barrier" | "augmented_lagrangian" | "feasible_start"
            ),
            "penalty_update" => matches!(method, "penalty" | "log_barrier"),
            "mma_solver" => method == "moving_asymptotes",
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown constrained callback control: {name}"
                )));
            }
        };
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
    bounds: &DesignBox,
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
    bounds: &DesignBox,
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
    bounds: &DesignBox,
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
    item.set_item("retain_history", options.retain_history)?;
    Ok(item)
}

/// Require one supplied diagnostic field; unavailable fields must explicitly contain None.
fn required<'py>(dictionary: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    dictionary
        .get_item(name)?
        .ok_or_else(|| PyValueError::new_err(format!("native callback result requires {name}")))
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

/// Preserve the exact declared native termination category supplied by a custom solver.
fn optimization_status_from_python(value: &Bound<'_, PyAny>) -> PyResult<OptimizationStatus> {
    match value.extract::<String>()?.as_str() {
        "converged" => Ok(OptimizationStatus::Converged),
        "optimal" => Ok(OptimizationStatus::Optimal),
        "objective_threshold" => Ok(OptimizationStatus::ObjectiveThreshold),
        "max_iterations" => Ok(OptimizationStatus::MaxIterations),
        "max_evaluations" => Ok(OptimizationStatus::MaxEvaluations),
        "infeasible" => Ok(OptimizationStatus::Infeasible),
        "unbounded" => Ok(OptimizationStatus::Unbounded),
        "no_feasible_step" => Ok(OptimizationStatus::NoFeasibleStep),
        "no_representable_progress" => Ok(OptimizationStatus::NoRepresentableProgress),
        "stalled" => Ok(OptimizationStatus::Stalled),
        "stopped" => Ok(OptimizationStatus::Stopped),
        "numerical_error" => Ok(OptimizationStatus::NumericalError),
        _ => Err(PyValueError::new_err("unknown native optimization status")),
    }
}

/// Preserve a checked custom phase label without inferring its numerical mechanism.
fn line_search_phase_from_python(value: &Bound<'_, PyAny>) -> PyResult<LineSearchPhase> {
    let label: String = value.extract()?;
    if label.trim().is_empty() {
        return Err(PyValueError::new_err("line-search phase must be nonempty"));
    }
    Ok(LineSearchPhase::Custom(label))
}

/// Copy original residual values from the dedicated immutable Python residual record.
fn constraint_residuals_from_python(value: &Bound<'_, PyAny>) -> PyResult<ConstraintResiduals> {
    let value = value.extract::<PyRef<'_, PyConstraintResiduals>>()?;
    Ok(value.inner.clone())
}

/// Read a native inner-result discriminator and retain its complete typed numerical evidence.
fn constrained_inner_result_from_python(
    value: &Bound<'_, PyAny>,
) -> PyResult<ConstrainedInnerResult> {
    let dictionary = value.cast::<PyDict>()?;
    match required(dictionary, "method")?
        .extract::<String>()?
        .as_str()
    {
        "limited_memory_bfgs" => Ok(ConstrainedInnerResult::LimitedMemoryBfgs(Box::new(
            optimization_result_from_python(value)?,
        ))),
        "pattern_search" => Ok(ConstrainedInnerResult::PatternSearch(Box::new(
            pattern_search_result_from_python(value)?,
        ))),
        "custom" => Ok(ConstrainedInnerResult::Custom(
            custom_inner_result_from_python(value)?,
        )),
        _ => Err(PyValueError::new_err(
            "unknown constrained inner-result method",
        )),
    }
}

/// Parse complete EvaluationCounts evidence with strict scalar controls and owned numerical arrays.
fn evaluation_counts_from_python(value: &Bound<'_, PyAny>) -> PyResult<EvaluationCounts> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(EvaluationCounts {
        objective: super::scalars::checked_extract(&required(dictionary, "objective")?)?,
        gradient: super::scalars::checked_extract(&required(dictionary, "gradient")?)?,
        constraints: super::scalars::checked_extract(&required(dictionary, "constraints")?)?,
        hessian: super::scalars::checked_extract(&required(dictionary, "hessian")?)?,
        subproblems: super::scalars::checked_extract(&required(dictionary, "subproblems")?)?,
    })
}

/// Parse complete CurvaturePair evidence with strict scalar controls and owned numerical arrays.
fn curvature_pair_from_python(value: &Bound<'_, PyAny>) -> PyResult<CurvaturePair> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(CurvaturePair {
        step: required(dictionary, "step")?.extract::<RealArray1>()?.0,
        gradient_change: required(dictionary, "gradient_change")?
            .extract::<RealArray1>()?
            .0,
    })
}

/// Parse complete LineSearchResult evidence with strict scalar controls and owned numerical arrays.
fn line_search_result_from_python(value: &Bound<'_, PyAny>) -> PyResult<LineSearchResult> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(LineSearchResult {
        step_size: super::scalars::checked_extract(&required(dictionary, "step_size")?)?,
        converged: super::scalars::checked_extract(&required(dictionary, "converged")?)?,
        n_trials: super::scalars::checked_extract(&required(dictionary, "n_trials")?)?,
        iterations: sequence(
            &required(dictionary, "iterations")?,
            line_search_iteration_from_python,
        )?,
    })
}

/// Parse complete LineSearchIteration evidence with strict scalar controls and owned numerical arrays.
fn line_search_iteration_from_python(value: &Bound<'_, PyAny>) -> PyResult<LineSearchIteration> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(LineSearchIteration {
        iteration: super::scalars::checked_extract(&required(dictionary, "iteration")?)?,
        phase: line_search_phase_from_python(&required(dictionary, "phase")?)?,
        step_size: super::scalars::checked_extract(&required(dictionary, "step_size")?)?,
        point: required(dictionary, "point")?.extract::<RealArray1>()?.0,
        objective_value: super::scalars::checked_extract(&required(
            dictionary,
            "objective_value",
        )?)?,
        working_interval: super::scalars::checked_extract(&required(
            dictionary,
            "working_interval",
        )?)?,
    })
}

/// Parse complete LimitedMemoryBfgsIteration evidence with strict scalar controls and owned numerical arrays.
fn limited_memory_bfgs_iteration_from_python(
    value: &Bound<'_, PyAny>,
) -> PyResult<LimitedMemoryBfgsIteration> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(LimitedMemoryBfgsIteration {
        iteration: super::scalars::checked_extract(&required(dictionary, "iteration")?)?,
        starting_point: required(dictionary, "starting_point")?
            .extract::<RealArray1>()?
            .0,
        point: required(dictionary, "point")?.extract::<RealArray1>()?.0,
        objective_value: super::scalars::checked_extract(&required(
            dictionary,
            "objective_value",
        )?)?,
        gradient: required(dictionary, "gradient")?.extract::<RealArray1>()?.0,
        search_direction: required(dictionary, "search_direction")?
            .extract::<RealArray1>()?
            .0,
        step_size: super::scalars::checked_extract(&required(dictionary, "step_size")?)?,
        line_search: line_search_result_from_python(&required(dictionary, "line_search")?)?,
        memory: sequence(&required(dictionary, "memory")?, curvature_pair_from_python)?,
        initial_inverse_scale: super::scalars::checked_extract(&required(
            dictionary,
            "initial_inverse_scale",
        )?)?,
        memory_reset: super::scalars::checked_extract(&required(dictionary, "memory_reset")?)?,
        discarded_search_direction: optional(
            &required(dictionary, "discarded_search_direction")?,
            |value| Ok(value.extract::<RealArray1>()?.0),
        )?,
        discarded_line_search: optional(
            &required(dictionary, "discarded_line_search")?,
            line_search_result_from_python,
        )?,
        curvature: super::scalars::checked_extract(&required(dictionary, "curvature")?)?,
        update_applied: super::scalars::checked_extract(&required(dictionary, "update_applied")?)?,
        next_memory_size: super::scalars::checked_extract(&required(
            dictionary,
            "next_memory_size",
        )?)?,
        projected_gradient_norm: super::scalars::checked_extract(&required(
            dictionary,
            "projected_gradient_norm",
        )?)?,
        counts: evaluation_counts_from_python(&required(dictionary, "counts")?)?,
        elapsed_seconds: super::scalars::checked_extract(&required(
            dictionary,
            "elapsed_seconds",
        )?)?,
    })
}

/// Parse complete OptimizationResult evidence with strict scalar controls and owned numerical arrays.
fn optimization_result_from_python(value: &Bound<'_, PyAny>) -> PyResult<OptimizationResult> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(OptimizationResult {
        point: required(dictionary, "point")?.extract::<RealArray1>()?.0,
        objective_value: super::scalars::checked_extract(&required(
            dictionary,
            "objective_value",
        )?)?,
        initial_point: required(dictionary, "initial_point")?
            .extract::<RealArray1>()?
            .0,
        initial_objective_value: super::scalars::checked_extract(&required(
            dictionary,
            "initial_objective_value",
        )?)?,
        status: optimization_status_from_python(&required(dictionary, "status")?)?,
        success: super::scalars::checked_extract(&required(dictionary, "success")?)?,
        feasible: super::scalars::checked_extract(&required(dictionary, "feasible")?)?,
        message: super::scalars::checked_extract(&required(dictionary, "message")?)?,
        n_iterations: super::scalars::checked_extract(&required(dictionary, "n_iterations")?)?,
        counts: evaluation_counts_from_python(&required(dictionary, "counts")?)?,
        projected_gradient_norm: super::scalars::checked_extract(&required(
            dictionary,
            "projected_gradient_norm",
        )?)?,
        elapsed_seconds: super::scalars::checked_extract(&required(
            dictionary,
            "elapsed_seconds",
        )?)?,
        history: sequence(
            &required(dictionary, "history")?,
            limited_memory_bfgs_iteration_from_python,
        )?,
    })
}

/// Parse complete PollEvaluation evidence with strict scalar controls and owned numerical arrays.
fn poll_evaluation_from_python(value: &Bound<'_, PyAny>) -> PyResult<PollEvaluation> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(PollEvaluation {
        point: required(dictionary, "point")?.extract::<RealArray1>()?.0,
        objective_value: super::scalars::checked_extract(&required(
            dictionary,
            "objective_value",
        )?)?,
        accepted: super::scalars::checked_extract(&required(dictionary, "accepted")?)?,
    })
}

/// Parse complete PatternSearchIteration evidence with strict scalar controls and owned numerical arrays.
fn pattern_search_iteration_from_python(
    value: &Bound<'_, PyAny>,
) -> PyResult<PatternSearchIteration> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(PatternSearchIteration {
        iteration: super::scalars::checked_extract(&required(dictionary, "iteration")?)?,
        starting_point: required(dictionary, "starting_point")?
            .extract::<RealArray1>()?
            .0,
        point: required(dictionary, "point")?.extract::<RealArray1>()?.0,
        objective_value: super::scalars::checked_extract(&required(
            dictionary,
            "objective_value",
        )?)?,
        mesh_size: super::scalars::checked_extract(&required(dictionary, "mesh_size")?)?,
        next_mesh_size: super::scalars::checked_extract(&required(dictionary, "next_mesh_size")?)?,
        poll_complete: super::scalars::checked_extract(&required(dictionary, "poll_complete")?)?,
        n_poll_evaluations: super::scalars::checked_extract(&required(
            dictionary,
            "n_poll_evaluations",
        )?)?,
        poll_evaluations: sequence(
            &required(dictionary, "poll_evaluations")?,
            poll_evaluation_from_python,
        )?,
        accepted: super::scalars::checked_extract(&required(dictionary, "accepted")?)?,
        counts: evaluation_counts_from_python(&required(dictionary, "counts")?)?,
        elapsed_seconds: super::scalars::checked_extract(&required(
            dictionary,
            "elapsed_seconds",
        )?)?,
    })
}

/// Parse complete PatternSearchResult evidence with strict scalar controls and owned numerical arrays.
fn pattern_search_result_from_python(value: &Bound<'_, PyAny>) -> PyResult<PatternSearchResult> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(PatternSearchResult {
        point: required(dictionary, "point")?.extract::<RealArray1>()?.0,
        objective_value: super::scalars::checked_extract(&required(
            dictionary,
            "objective_value",
        )?)?,
        initial_point: required(dictionary, "initial_point")?
            .extract::<RealArray1>()?
            .0,
        initial_objective_value: super::scalars::checked_extract(&required(
            dictionary,
            "initial_objective_value",
        )?)?,
        status: optimization_status_from_python(&required(dictionary, "status")?)?,
        success: super::scalars::checked_extract(&required(dictionary, "success")?)?,
        feasible: super::scalars::checked_extract(&required(dictionary, "feasible")?)?,
        message: super::scalars::checked_extract(&required(dictionary, "message")?)?,
        n_iterations: super::scalars::checked_extract(&required(dictionary, "n_iterations")?)?,
        counts: evaluation_counts_from_python(&required(dictionary, "counts")?)?,
        final_mesh_size: super::scalars::checked_extract(&required(
            dictionary,
            "final_mesh_size",
        )?)?,
        elapsed_seconds: super::scalars::checked_extract(&required(
            dictionary,
            "elapsed_seconds",
        )?)?,
        history: sequence(
            &required(dictionary, "history")?,
            pattern_search_iteration_from_python,
        )?,
    })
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
        stationarity_residual: super::scalars::checked_extract(&required(
            dictionary,
            "stationarity_residual",
        )?)?,
    })
}

/// Parse complete ProgramResult evidence with strict scalar controls and owned numerical arrays.
fn program_result_from_python(value: &Bound<'_, PyAny>) -> PyResult<ProgramResult> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(ProgramResult {
        point: required(dictionary, "point")?.extract::<RealArray1>()?.0,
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

/// Parse complete MovingAsymptotesDiagnostics evidence with strict scalar controls and owned numerical arrays.
fn moving_asymptotes_diagnostics_from_python(
    value: &Bound<'_, PyAny>,
) -> PyResult<MovingAsymptotesDiagnostics> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(MovingAsymptotesDiagnostics {
        free_coordinates: super::scalars::checked_extract(&required(
            dictionary,
            "free_coordinates",
        )?)?,
        matching_point: required(dictionary, "matching_point")?
            .extract::<RealArray1>()?
            .0,
        lower_poles: required(dictionary, "lower_poles")?
            .extract::<RealArray1>()?
            .0,
        upper_poles: required(dictionary, "upper_poles")?
            .extract::<RealArray1>()?
            .0,
        move_lower: required(dictionary, "move_lower")?
            .extract::<RealArray1>()?
            .0,
        move_upper: required(dictionary, "move_upper")?
            .extract::<RealArray1>()?
            .0,
        positive_coefficients: required(dictionary, "positive_coefficients")?
            .extract::<RealArray2>()?
            .0,
        negative_coefficients: required(dictionary, "negative_coefficients")?
            .extract::<RealArray2>()?
            .0,
        constant: required(dictionary, "constant")?.extract::<RealArray1>()?.0,
    })
}

/// Parse complete ConstrainedIteration evidence with strict scalar controls and owned numerical arrays.
fn constrained_iteration_from_python(value: &Bound<'_, PyAny>) -> PyResult<ConstrainedIteration> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(ConstrainedIteration {
        iteration: super::scalars::checked_extract(&required(dictionary, "iteration")?)?,
        point: required(dictionary, "point")?.extract::<RealArray1>()?.0,
        objective_value: super::scalars::checked_extract(&required(
            dictionary,
            "objective_value",
        )?)?,
        constraints: constraint_residuals_from_python(&required(dictionary, "constraints")?)?,
        constraint_violation: super::scalars::checked_extract(&required(
            dictionary,
            "constraint_violation",
        )?)?,
        stationarity: super::scalars::checked_extract(&required(dictionary, "stationarity")?)?,
        complementarity: super::scalars::checked_extract(&required(
            dictionary,
            "complementarity",
        )?)?,
        inequality_multipliers: required(dictionary, "inequality_multipliers")?
            .extract::<RealArray1>()?
            .0,
        equality_multipliers: required(dictionary, "equality_multipliers")?
            .extract::<RealArray1>()?
            .0,
        penalty_parameter: super::scalars::checked_extract(&required(
            dictionary,
            "penalty_parameter",
        )?)?,
        inner_result: optional(
            &required(dictionary, "inner_result")?,
            constrained_inner_result_from_python,
        )?,
        program_result: optional(
            &required(dictionary, "program_result")?,
            program_result_from_python,
        )?,
        approximation_result: optional(&required(dictionary, "approximation_result")?, |value| {
            Ok(Box::new(constrained_optimization_result_from_python(
                value,
            )?))
        })?,
        moving_asymptotes: optional(
            &required(dictionary, "moving_asymptotes")?,
            moving_asymptotes_diagnostics_from_python,
        )?,
        counts: evaluation_counts_from_python(&required(dictionary, "counts")?)?,
        elapsed_seconds: super::scalars::checked_extract(&required(
            dictionary,
            "elapsed_seconds",
        )?)?,
    })
}

/// Parse complete ConstrainedOptimizationResult evidence with strict scalar controls and owned numerical arrays.
fn constrained_optimization_result_from_python(
    value: &Bound<'_, PyAny>,
) -> PyResult<ConstrainedOptimizationResult> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(ConstrainedOptimizationResult {
        point: required(dictionary, "point")?.extract::<RealArray1>()?.0,
        objective_value: super::scalars::checked_extract(&required(
            dictionary,
            "objective_value",
        )?)?,
        final_constraints: optional(
            &required(dictionary, "final_constraints")?,
            constraint_residuals_from_python,
        )?,
        status: optimization_status_from_python(&required(dictionary, "status")?)?,
        success: super::scalars::checked_extract(&required(dictionary, "success")?)?,
        feasible: super::scalars::checked_extract(&required(dictionary, "feasible")?)?,
        final_checked: super::scalars::checked_extract(&required(dictionary, "final_checked")?)?,
        converged: super::scalars::checked_extract(&required(dictionary, "converged")?)?,
        message: super::scalars::checked_extract(&required(dictionary, "message")?)?,
        n_iterations: super::scalars::checked_extract(&required(dictionary, "n_iterations")?)?,
        counts: evaluation_counts_from_python(&required(dictionary, "counts")?)?,
        rejected_evaluations: super::scalars::checked_extract(&required(
            dictionary,
            "rejected_evaluations",
        )?)?,
        finite_view_clips: super::scalars::checked_extract(&required(
            dictionary,
            "finite_view_clips",
        )?)?,
        stationarity: super::scalars::checked_extract(&required(dictionary, "stationarity")?)?,
        complementarity: super::scalars::checked_extract(&required(
            dictionary,
            "complementarity",
        )?)?,
        inequality_multipliers: required(dictionary, "inequality_multipliers")?
            .extract::<RealArray1>()?
            .0,
        equality_multipliers: required(dictionary, "equality_multipliers")?
            .extract::<RealArray1>()?
            .0,
        elapsed_seconds: super::scalars::checked_extract(&required(
            dictionary,
            "elapsed_seconds",
        )?)?,
        history: sequence(
            &required(dictionary, "history")?,
            constrained_iteration_from_python,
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

/// Copy every native LimitedMemoryBfgsOptions control into an independent callback options dictionary.
fn point_options_to_python<'py>(
    py: Python<'py>,
    options: &LimitedMemoryBfgsOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("memory_size", options.memory_size)?;
    item.set_item("max_iterations", options.max_iterations)?;
    item.set_item("max_evaluations", options.max_evaluations)?;
    item.set_item("gradient_tolerance", options.gradient_tolerance)?;
    item.set_item("gradient_step", options.gradient_step)?;
    item.set_item("curvature_tolerance", options.curvature_tolerance)?;
    item.set_item(
        "sufficient_decrease_fraction",
        options.sufficient_decrease_fraction,
    )?;
    item.set_item("step_contraction_factor", options.step_contraction_factor)?;
    item.set_item(
        "max_line_search_iterations",
        options.max_line_search_iterations,
    )?;
    item.set_item("retain_history", options.retain_history)?;
    item.set_item("history_stride", options.history_stride)?;
    item.set_item("history_limit", options.history_limit)?;
    Ok(item)
}

/// Copy every native PatternSearchOptions control into an independent callback options dictionary.
fn pattern_options_to_python<'py>(
    py: Python<'py>,
    options: &PatternSearchOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("max_iterations", options.max_iterations)?;
    item.set_item("max_evaluations", options.max_evaluations)?;
    item.set_item("initial_mesh_size", options.initial_mesh_size)?;
    item.set_item("mesh_expansion", options.mesh_expansion)?;
    item.set_item("mesh_contraction", options.mesh_contraction)?;
    item.set_item("mesh_tolerance", options.mesh_tolerance)?;
    item.set_item("objective_tolerance", options.objective_tolerance)?;
    item.set_item("complete_poll", options.complete_poll)?;
    item.set_item("randomize_poll", options.randomize_poll)?;
    item.set_item("random_seed", options.random_seed)?;
    item.set_item("retain_history", options.retain_history)?;
    item.set_item("history_stride", options.history_stride)?;
    item.set_item("history_limit", options.history_limit)?;
    Ok(item)
}

/// Copy all common physical budgets, checks, history, and real inner-solver controls.
fn common_options_to_python<'py>(
    py: Python<'py>,
    options: &ConstrainedOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("max_iterations", options.max_iterations)?;
    item.set_item("max_evaluations", options.max_evaluations)?;
    item.set_item(
        "max_constraint_evaluations",
        options.max_constraint_evaluations,
    )?;
    item.set_item("gradient_step", options.gradient_step)?;
    item.set_item("stationarity_tolerance", options.stationarity_tolerance)?;
    item.set_item(
        "complementarity_tolerance",
        options.complementarity_tolerance,
    )?;
    item.set_item("retain_history", options.retain_history)?;
    item.set_item("history_stride", options.history_stride)?;
    item.set_item("history_limit", options.history_limit)?;
    match &options.inner_solver {
        ConstrainedInnerSolver::LimitedMemoryBfgs(options) => {
            item.set_item("inner_solver", "limited_memory_bfgs")?;
            item.set_item("inner_options", point_options_to_python(py, options)?)?;
        }
        ConstrainedInnerSolver::PatternSearch(options) => {
            item.set_item("inner_solver", "pattern_search")?;
            item.set_item("inner_options", pattern_options_to_python(py, options)?)?;
        }
    }
    Ok(item)
}

/// Copy actual reciprocal-subproblem options for a custom solver without changing its default policy.
fn augmented_options_to_python<'py>(
    py: Python<'py>,
    options: &AugmentedLagrangianOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("common", common_options_to_python(py, &options.common)?)?;
    item.set_item("initial_penalty", options.initial_penalty)?;
    item.set_item("maximum_penalty", options.maximum_penalty)?;
    item.set_item("penalty_growth", options.penalty_growth)?;
    item.set_item("required_progress", options.required_progress)?;
    Ok(item)
}

/// Read complete standalone reciprocal-subproblem settings, preserving omitted native defaults.
fn augmented_options_from_python(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<AugmentedLagrangianOptions> {
    let mut options = AugmentedLagrangianOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "common" => {
                    options.common = super::constrained::common_options(
                        Some(value.cast::<PyDict>()?),
                        options.common,
                    )?
                }
                "initial_penalty" => {
                    options.initial_penalty = super::scalars::checked_extract(&value)?
                }
                "maximum_penalty" => {
                    options.maximum_penalty = super::scalars::checked_extract(&value)?
                }
                "penalty_growth" => {
                    options.penalty_growth = super::scalars::checked_extract(&value)?
                }
                "required_progress" => {
                    options.required_progress = super::scalars::checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown augmented-Lagrangian option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Solve a validated native convex reciprocal approximation and independently verify custom endpoints.
///
/// Problem owns reciprocal coefficients, affine equalities, finite move bounds,
/// and physical tolerances. Options override the native augmented-Lagrangian
/// controls. Optional solver receives an owned problem and copied controls and
/// returns a complete constrained result dictionary. Native code independently
/// checks that endpoint against the actual approximation. Return approximation
/// objective/residuals, optional stationarity/complementarity, exact model counts,
/// native status, and optional history. This does not check an external original
/// physical model or establish global optimality.
#[pyfunction(name = "mma_subproblem", signature = (problem, *, options=None, solver=None))]
fn py_mma_subproblem<'py>(
    py: Python<'py>,
    problem: &PyMmaSubproblem,
    options: Option<&Bound<'py, PyDict>>,
    solver: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let options = augmented_options_from_python(options)?;
    let errors = RefCell::new(None);
    let mut callback = |problem: &MmaSubproblem, options: &AugmentedLagrangianOptions| {
        let result = augmented_options_to_python(py, options)
            .and_then(|options| {
                solver.as_ref().expect("custom solver supplied").call1((
                    PyMmaSubproblem {
                        inner: problem.clone(),
                    },
                    options,
                ))
            })
            .and_then(|value| constrained_optimization_result_from_python(&value));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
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
    super::constrained::result_to_python(py, &result.map_err(native_error)?)
}

/// Register the complete native reciprocal-subproblem model and standalone workflow.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMmaSubproblem>()?;
    module.add_function(wrap_pyfunction!(py_mma_subproblem, module)?)?;
    Ok(())
}
