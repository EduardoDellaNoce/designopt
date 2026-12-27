//! Python hooks of the constrained methods, driven by copied records and counted request generators.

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

/// A convex reciprocal approximation of the method of moving asymptotes (MMA), in physical coordinates.
///
/// Row zero is the objective; the other rows are inequality residuals that hold when nonpositive. Each row
/// is p / (upper_asymptote - x) + q / (x - lower_asymptote) + constant on free coordinates; remove fixed
/// coordinates first. Equality rows are affine.
#[pyclass(name = "MmaSubproblem", frozen, module = "designoptrs")]
struct PyMmaSubproblem {
    inner: MmaSubproblem,
}

#[pymethods]
impl PyMmaSubproblem {
    /// Copy finite coefficients, a move box of positive width, and optional affine equalities.
    ///
    /// Raises `ValueError` for invalid data.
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
    /// Return a copy of the expansion point.
    #[getter]
    fn initial_point<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner.initial_point.to_owned().into_pyarray(py)
    }
    /// Return a copy of the coefficients p of the upper asymptote terms, one row per response.
    #[getter]
    fn positive_coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        self.inner.positive_coefficients.to_owned().into_pyarray(py)
    }
    /// Return a copy of the coefficients q of the lower asymptote terms, one row per response.
    #[getter]
    fn negative_coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        self.inner.negative_coefficients.to_owned().into_pyarray(py)
    }
    /// Return a copy of the constant of each response.
    #[getter]
    fn constants<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner.constants.to_owned().into_pyarray(py)
    }
    /// Return a copy of the lower asymptotes.
    #[getter]
    fn lower_asymptote<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner.lower_asymptote.to_owned().into_pyarray(py)
    }
    /// Return a copy of the upper asymptotes.
    #[getter]
    fn upper_asymptote<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner.upper_asymptote.to_owned().into_pyarray(py)
    }
    /// Return a copy of the equality values at the expansion point.
    #[getter]
    fn equality_initial_values<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray1<f64>> {
        self.inner
            .equality_initial_values
            .to_owned()
            .into_pyarray(py)
    }
    /// Return a copy of the equality gradients, one row per equality.
    #[getter]
    fn equality_gradients<'py>(&self, py: Python<'py>) -> Bound<'py, numpy::PyArray2<f64>> {
        self.inner.equality_gradients.to_owned().into_pyarray(py)
    }
    /// Return a copy of the move box.
    #[getter]
    fn bounds(&self) -> PyDesignBox {
        PyDesignBox {
            inner: self.inner.bounds.clone(),
        }
    }
}

/// Run one native solve with the Python hooks of the `callbacks` dictionary installed.
///
/// Derivative providers return arrays directly or use counted request generators. Custom solvers return
/// complete result dictionaries. The native code checks the selected candidates and keeps its own counts.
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
                        | "lagrangian_hessian"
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
        const HESSIAN_MODELS: &[&str] = &["lagrangian", "objective"];
        let given = get("hessian_model")?
            .map(|value| value.extract::<String>())
            .transpose()?
            .unwrap_or_else(|| "lagrangian".into());
        let model = match designopt_core::choice!(given.as_str(), HESSIAN_MODELS) {
            Some("lagrangian") => ConstrainedHessianModel::Lagrangian,
            Some("objective") => ConstrainedHessianModel::Objective,
            _ => {
                return Err(PyValueError::new_err(
                    designopt_core::choice_names::unknown_choice(
                        "hessian_model",
                        &given,
                        HESSIAN_MODELS,
                    ),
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
            get("lagrangian_hessian")?,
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
        lagrangian,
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
    let mut lagrangian_provider =
        |point: ArrayView1<'_, f64>,
         inequality: ArrayView1<'_, f64>,
         equality: ArrayView1<'_, f64>| {
            let callback = lagrangian.as_ref().expect("Lagrangian Hessian supplied");
            match callback
                .call1((
                    point.to_owned().into_pyarray(py),
                    inequality.to_owned().into_pyarray(py),
                    equality.to_owned().into_pyarray(py),
                ))
                .and_then(|v| v.extract::<RealArray2>())
            {
                Ok(matrix) => Ok(matrix.0),
                Err(error) => callback_failure(errors, error),
            }
        };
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
            super::line_search::Probes::Merit(objective),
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
        lagrangian_hessian: lagrangian
            .as_ref()
            .map(|_| &mut lagrangian_provider as &mut barrier::LagrangianHessian<'_>),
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

/// Raise `ValueError`, before any model call, for an unknown hook or a hook that the method does not use.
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

/// Call a derivative provider with a copy of the point and serve its counted scalar requests.
///
/// The provider returns its derivative array directly, or is a generator that yields finite points inside the
/// box, receives their counted scalar values, and returns the array. The native algorithm checks the shape
/// and the finite values.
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

/// Drive a request generator: the counted native scalar evaluates each yielded point, and the value goes back.
///
/// A value without a `send` method is a direct return. The `StopIteration` value is the result. A native
/// budget stop closes the generator and stays a native termination. Python errors keep their identity.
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

/// Drive a request generator whose points are evaluated by the counted residual callback.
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

/// Copy the simplex options for a custom linear model solver.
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
    item.set_item(
        "pivot_rule",
        match options.pivot_rule {
            PivotRule::Bland => "bland",
            PivotRule::Dantzig => "dantzig",
        },
    )?;
    item.set_item(
        "warm_start",
        options
            .warm_start
            .as_ref()
            .map(|basis| super::point_records::record(py, basis, &[]))
            .transpose()?,
    )?;
    item.set_item("history_limit", options.history_limit)?;
    Ok(item)
}

/// Copy the active-set options for a custom quadratic model solver.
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

/// Return one required field of a reply; an unavailable value must be None, not a missing key.
fn required<'py>(dictionary: &Bound<'py, PyDict>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    dictionary
        .get_item(name)?
        .ok_or_else(|| PyValueError::new_err(format!("native callback result requires {name}")))
}

/// Read an optional reply key: a missing key or None gives None.
///
/// The optional records `tableau` and `infeasibility_candidates` use this reader, so a custom solver reply
/// is valid without them.
fn omissible<'py>(
    dictionary: &Bound<'py, PyDict>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(dictionary.get_item(name)?.filter(|value| !value.is_none()))
}

/// Parse a value, or keep None as unavailable.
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

/// Parse each item of a sequence.
fn sequence<T>(
    value: &Bound<'_, PyAny>,
    mut parse: impl FnMut(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<Vec<T>> {
    value
        .try_iter()?
        .map(|value| value.and_then(|value| parse(&value)))
        .collect()
}

/// The optimization status names, matched under the rule of `designopt_core::choice_names`.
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
    "dual_infeasible",
    "no_feasible_step",
    "no_representable_progress",
    "stalled",
    "residual_stationary",
    "pool_size_stable",
    "stopped",
    "numerical_error",
    "max_model_fits",
    "max_acquisition_rows",
];

/// Parse the status name that a custom solver reports.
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
        Some("dual_infeasible") => Ok(OptimizationStatus::DualInfeasible),
        Some("unbounded") => Ok(OptimizationStatus::Unbounded),
        Some("no_feasible_step") => Ok(OptimizationStatus::NoFeasibleStep),
        Some("no_representable_progress") => Ok(OptimizationStatus::NoRepresentableProgress),
        Some("stalled") => Ok(OptimizationStatus::Stalled),
        Some("pool_size_stable") => Ok(OptimizationStatus::PoolSizeStable),
        Some("residual_stationary") => Ok(OptimizationStatus::ResidualStationary),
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

/// Parse a `KktEvidence` dictionary of a custom solver.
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

/// Parse a `ProgramIteration` dictionary of a custom solver.
fn program_iteration_from_python(value: &Bound<'_, PyAny>) -> PyResult<ProgramIteration> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(ProgramIteration {
        interior_point: omissible(dictionary, "interior_point")?
            .map(|record| -> PyResult<_> {
                let values = record.cast::<PyDict>()?;
                Ok(QuadraticInteriorPointIteration {
                    primal_residual: super::scalars::checked_extract(&required(
                        values,
                        "primal_residual",
                    )?)?,
                    dual_residual: super::scalars::checked_extract(&required(
                        values,
                        "dual_residual",
                    )?)?,
                    tau: super::scalars::checked_extract(&required(values, "tau")?)?,
                    kappa: super::scalars::checked_extract(&required(values, "kappa")?)?,
                    complementarity: super::scalars::checked_extract(&required(
                        values,
                        "complementarity",
                    )?)?,
                    centering: super::scalars::checked_extract(&required(values, "centering")?)?,
                    step_length: super::scalars::checked_extract(&required(
                        values,
                        "step_length",
                    )?)?,
                    subproblems: super::scalars::checked_extract(&required(
                        values,
                        "subproblems",
                    )?)?,
                    elapsed_seconds: super::scalars::checked_extract(&required(
                        values,
                        "elapsed_seconds",
                    )?)?,
                })
            })
            .transpose()?,
        admm: omissible(dictionary, "admm")?
            .map(|record| -> PyResult<_> {
                let values = record.cast::<PyDict>()?;
                Ok(AdmmIteration {
                    rho: super::scalars::checked_extract(&required(values, "rho")?)?,
                    primal_residual: super::scalars::checked_extract(&required(
                        values,
                        "primal_residual",
                    )?)?,
                    dual_residual: super::scalars::checked_extract(&required(
                        values,
                        "dual_residual",
                    )?)?,
                    primal_limit: super::scalars::checked_extract(&required(
                        values,
                        "primal_limit",
                    )?)?,
                    dual_limit: super::scalars::checked_extract(&required(values, "dual_limit")?)?,
                    subproblems: super::scalars::checked_extract(&required(
                        values,
                        "subproblems",
                    )?)?,
                    elapsed_seconds: super::scalars::checked_extract(&required(
                        values,
                        "elapsed_seconds",
                    )?)?,
                })
            })
            .transpose()?,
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
        at_upper: omissible(dictionary, "at_upper")?
            .as_ref()
            .map(super::scalars::checked_extract)
            .transpose()?,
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

/// Parse an `InfeasibilityCertificate` dictionary of a custom solver.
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

/// Parse a `ProgramResult` dictionary of a custom solver.
fn program_result_from_python(value: &Bound<'_, PyAny>) -> PyResult<ProgramResult> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(ProgramResult {
        optimality_certificate: omissible(dictionary, "optimality_certificate")?
            .map(|record| -> PyResult<_> {
                let values = record.cast::<PyDict>()?;
                Ok(QuadraticOptimalityCertificate {
                    primal_feasible: super::scalars::checked_extract(&required(
                        values,
                        "primal_feasible",
                    )?)?,
                    minimum_change_bound: super::scalars::checked_extract(&required(
                        values,
                        "minimum_change_bound",
                    )?)?,
                    duality_gap: super::scalars::checked_extract(&required(
                        values,
                        "duality_gap",
                    )?)?,
                    dual_lower_bound: super::scalars::checked_extract(&required(
                        values,
                        "dual_lower_bound",
                    )?)?,
                    certified: super::scalars::checked_extract(&required(values, "certified")?)?,
                })
            })
            .transpose()?,
        subproblems: omissible(dictionary, "subproblems")?
            .map(|v| super::scalars::checked_extract(&v))
            .transpose()?
            .unwrap_or_default(),
        primal_residual: omissible(dictionary, "primal_residual")?
            .map(|v| super::scalars::checked_extract(&v))
            .transpose()?,
        dual_residual: omissible(dictionary, "dual_residual")?
            .map(|v| super::scalars::checked_extract(&v))
            .transpose()?,
        dual_infeasibility_ray: omissible(dictionary, "dual_infeasibility_ray")?
            .map(|v| v.extract::<RealArray1>().map(|a| a.0))
            .transpose()?,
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
        basis: omissible(dictionary, "basis")?
            .as_ref()
            .map(super::programming::simplex_basis)
            .transpose()?,
        tableau: omissible(dictionary, "tableau")?
            .map(|value| Ok::<_, PyErr>(value.extract::<RealArray2>()?.0))
            .transpose()?,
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

/// Parse a `CustomInnerResult` dictionary of a custom inner optimizer.
fn custom_inner_result_from_python(value: &Bound<'_, PyAny>) -> PyResult<CustomInnerResult> {
    let dictionary = value.cast::<PyDict>()?;
    Ok(CustomInnerResult {
        point: required(dictionary, "point")?.extract::<RealArray1>()?.0,
        status: optimization_status_from_python(&required(dictionary, "status")?)?,
        n_iterations: super::scalars::checked_extract(&required(dictionary, "n_iterations")?)?,
        message: super::scalars::checked_extract(&required(dictionary, "message")?)?,
    })
}

/// The reciprocal or quadratic model with artificial variables supplied to a custom `mma_solver`.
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
    /// Return the subproblem objective for each [x, y] row.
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
    /// Return `approximation(x) - y` for each supplied variable row.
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
        let mut values = Array2::zeros((rows.nrows(), width));
        for (i, row) in rows.rows().into_iter().enumerate() {
            values
                .row_mut(i)
                .assign(&self.inner.constraints(row).map_err(native_error)?);
        }
        Ok(values.into_pyarray(py))
    }
}

/// Call a custom four-argument MMA subproblem solver and read its result.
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

/// Copy the subproblem result with its Karush-Kuhn-Tucker (KKT) evidence.
///
/// Unavailable fields stay None.
pub(super) fn mma_result_to_python<'py>(
    py: Python<'py>,
    result: &MmaSubproblemResult,
) -> PyResult<Bound<'py, PyDict>> {
    super::point_records::record(py, result, &[])
}

/// Read the MMA subproblem options: positive artificial costs, the final tolerance, and the iteration limit
/// per level.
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

/// Solve a reciprocal `MmaSubproblem` and return its artificial variables and KKT evidence.
///
/// `options` keys: `artificial_linear_cost` (default 1000.0) and `artificial_quadratic_cost` (default 1.0),
/// both positive; `tolerance` (default 1e-7), the final barrier bound; and `max_iterations` (default 200)
/// per barrier level. `solver` is an optional custom four-argument solver.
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

/// Register the MMA subproblem bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyMmaSubproblem>()?;
    module.add_class::<PyMmaCallbackContext>()?;
    module.add_function(wrap_pyfunction!(py_mma_subproblem, module)?)?;
    Ok(())
}
