//! Expose native linear and convex quadratic programs with independent endpoint evidence.

use super::{RealArray1, RealArray2, native_error};
use designopt_point::programming::{
    ActiveSetOptions, LinearConstraints, LinearProgram, PivotRule, ProgramBounds, ProgramResult,
    QuadraticProgram, SimplexOptions, TangentBasis, solve_linear_program, solve_quadratic_program,
};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Read finite affine rows, preserving zero-row matrices for omitted constraint families.
fn constraints_from_python(
    dimension: usize,
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<LinearConstraints> {
    let mut constraints = LinearConstraints::empty(dimension);
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "inequality_matrix" => {
                    constraints.inequality_matrix = value.extract::<RealArray2>()?.0
                }
                "inequality_rhs" => constraints.inequality_rhs = value.extract::<RealArray1>()?.0,
                "equality_matrix" => constraints.equality_matrix = value.extract::<RealArray2>()?.0,
                "equality_rhs" => constraints.equality_rhs = value.extract::<RealArray1>()?.0,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown affine constraint field: {name}"
                    )));
                }
            }
        }
    }
    constraints.validate(dimension).map_err(native_error)?;
    Ok(constraints)
}

/// Copy original affine coefficient rows and right sides for independent custom model solvers.
fn constraints_to_python<'py>(
    py: Python<'py>,
    constraints: &LinearConstraints,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item(
        "inequality_matrix",
        constraints.inequality_matrix.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "inequality_rhs",
        constraints.inequality_rhs.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "equality_matrix",
        constraints.equality_matrix.to_owned().into_pyarray(py),
    )?;
    item.set_item(
        "equality_rhs",
        constraints.equality_rhs.to_owned().into_pyarray(py),
    )?;
    Ok(item)
}

/// A finite linear coefficient objective over affine constraints and possibly unbounded intervals.
///
/// Minimize linear dot x + constant. Inequality rows use A*x <= b; equality rows
/// use E*x = d. Bounds permit outward infinities. Coefficients and right sides
/// must be finite. Numerical methods target small and moderate dense models.
#[pyclass(name = "LinearProgram", frozen, module = "designoptrs")]
pub(super) struct PyLinearProgram {
    pub(super) inner: LinearProgram,
}

#[pymethods]
impl PyLinearProgram {
    /// Copy coefficients, outward-infinite ordered bounds, and optional finite affine rows.
    #[new]
    #[pyo3(signature = (linear, lower, upper, *, constraints=None, constant=0.0))]
    fn new(
        linear: RealArray1,
        lower: RealArray1,
        upper: RealArray1,
        constraints: Option<&Bound<'_, PyDict>>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] constant: f64,
    ) -> PyResult<Self> {
        let constraints = constraints_from_python(linear.0.len(), constraints)?;
        let mut inner = LinearProgram::new(
            linear.0,
            ProgramBounds::new(lower.0, upper.0).map_err(native_error)?,
        )
        .map_err(native_error)?;
        inner.constraints = constraints;
        inner.constant = constant;
        inner.validate().map_err(native_error)?;
        Ok(Self { inner })
    }
    /// Return copied linear coefficients.
    #[getter]
    fn linear<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.linear.to_owned().into_pyarray(py)
    }
    /// Return copied lower endpoints; negative infinity means no lower bound.
    #[getter]
    fn lower<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.bounds.lower.to_owned().into_pyarray(py)
    }
    /// Return copied upper endpoints; positive infinity means no upper bound.
    #[getter]
    fn upper<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.bounds.upper.to_owned().into_pyarray(py)
    }
    /// Return the finite additive scalar constant.
    #[getter]
    fn constant(&self) -> f64 {
        self.inner.constant
    }
    /// Return owned original affine matrices and right sides, including empty constraint families.
    #[getter]
    fn constraints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        constraints_to_python(py, &self.inner.constraints)
    }
}

/// A numerically convex quadratic objective x.T*Q*x + linear dot x + constant.
///
/// The Hessian is Q + Q.T. Only the symmetric part affects the scalar. Affine
/// rows and outward-infinite bounds follow LinearProgram. Negative curvature
/// beyond the native numerical tolerance is rejected before optimization.
#[pyclass(name = "QuadraticProgram", frozen, module = "designoptrs")]
pub(super) struct PyQuadraticProgram {
    pub(super) inner: QuadraticProgram,
}

#[pymethods]
impl PyQuadraticProgram {
    /// Copy finite square quadratic coefficients, linear coefficients, bounds, and optional affine rows.
    #[new]
    #[pyo3(signature = (quadratic, linear, lower, upper, *, constraints=None, constant=0.0))]
    fn new(
        quadratic: RealArray2,
        linear: RealArray1,
        lower: RealArray1,
        upper: RealArray1,
        constraints: Option<&Bound<'_, PyDict>>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] constant: f64,
    ) -> PyResult<Self> {
        let constraints = constraints_from_python(linear.0.len(), constraints)?;
        let mut inner = QuadraticProgram::new(
            quadratic.0,
            linear.0,
            ProgramBounds::new(lower.0, upper.0).map_err(native_error)?,
        )
        .map_err(native_error)?;
        inner.constraints = constraints;
        inner.constant = constant;
        inner.validate().map_err(native_error)?;
        Ok(Self { inner })
    }
    /// Return copied quadratic coefficients; their symmetric part defines the objective.
    #[getter]
    fn quadratic<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.quadratic.to_owned().into_pyarray(py)
    }
    /// Return copied linear coefficients.
    #[getter]
    fn linear<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.linear.to_owned().into_pyarray(py)
    }
    /// Return copied lower variable endpoints.
    #[getter]
    fn lower<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.bounds.lower.to_owned().into_pyarray(py)
    }
    /// Return copied upper variable endpoints.
    #[getter]
    fn upper<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.bounds.upper.to_owned().into_pyarray(py)
    }
    /// Return the finite additive scalar constant.
    #[getter]
    fn constant(&self) -> f64 {
        self.inner.constant
    }
    /// Return owned original affine matrices and right sides, including empty constraint families.
    #[getter]
    fn constraints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        constraints_to_python(py, &self.inner.constraints)
    }
}

/// Copy numerical certificates, candidate feasibility, and selected native program history.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: ProgramResult,
) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    dictionary.set_item("point", result.point.into_pyarray(py))?;
    dictionary.set_item("initial_point", result.initial_point.into_pyarray(py))?;
    dictionary.set_item(
        "preparation_program",
        result
            .preparation_program
            .map(|program| Py::new(py, PyLinearProgram { inner: *program }))
            .transpose()?,
    )?;
    dictionary.set_item(
        "preparation_result",
        result
            .preparation_result
            .map(|value| result_to_python(py, *value))
            .transpose()?,
    )?;
    dictionary.set_item("objective_value", result.objective_value)?;
    dictionary.set_item("status", result.status.as_str())?;
    dictionary.set_item("solver_status", result.status.as_str())?;
    dictionary.set_item("success", result.success)?;
    dictionary.set_item("feasible", result.feasible)?;
    dictionary.set_item("message", result.message)?;
    dictionary.set_item("n_iterations", result.n_iterations)?;
    dictionary.set_item("phase_one_iterations", result.phase_one_iterations)?;
    dictionary.set_item("phase_one_objective", result.phase_one_objective)?;
    dictionary.set_item(
        "inequality_multipliers",
        result.inequality_multipliers.into_pyarray(py),
    )?;
    dictionary.set_item(
        "equality_multipliers",
        result.equality_multipliers.into_pyarray(py),
    )?;
    dictionary.set_item(
        "lower_bound_multipliers",
        result.lower_bound_multipliers.into_pyarray(py),
    )?;
    dictionary.set_item(
        "upper_bound_multipliers",
        result.upper_bound_multipliers.into_pyarray(py),
    )?;
    dictionary.set_item(
        "active_inequalities",
        result.active_inequalities.into_pyarray(py),
    )?;
    let evidence = PyDict::new(py);
    evidence.set_item("primal_residual", result.evidence.primal_residual)?;
    evidence.set_item(
        "stationarity_residual",
        result.evidence.stationarity_residual,
    )?;
    evidence.set_item("dual_residual", result.evidence.dual_residual)?;
    evidence.set_item(
        "complementarity_residual",
        result.evidence.complementarity_residual,
    )?;
    evidence.set_item("dual_lower_bound", result.evidence.dual_lower_bound)?;
    evidence.set_item("duality_gap", result.evidence.duality_gap)?;
    dictionary.set_item("evidence", evidence)?;
    dictionary.set_item(
        "unbounded_ray",
        result.unbounded_ray.map(|array| array.into_pyarray(py)),
    )?;
    let certificate = result
        .infeasibility_certificate
        .map(|record| -> PyResult<_> {
            let item = PyDict::new(py);
            item.set_item(
                "inequality_multipliers",
                record.inequality_multipliers.into_pyarray(py),
            )?;
            item.set_item(
                "equality_multipliers",
                record.equality_multipliers.into_pyarray(py),
            )?;
            item.set_item("contradiction", record.contradiction)?;
            Ok(item)
        })
        .transpose()?;
    dictionary.set_item("infeasibility_certificate", certificate)?;
    let candidates = PyList::empty(py);
    for candidate in &result.infeasibility_candidates {
        candidates.append(super::point_records::infeasibility_candidate(
            py, candidate,
        )?)?;
    }
    dictionary.set_item("infeasibility_candidates", candidates)?;
    dictionary.set_item(
        "minimum_scaled_eigenvalue",
        result.minimum_scaled_eigenvalue,
    )?;
    dictionary.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let history = PyList::empty(py);
    for record in result.history {
        let item = PyDict::new(py);
        item.set_item("iteration", record.iteration)?;
        item.set_item("phase", record.phase)?;
        item.set_item("point", record.point.into_pyarray(py))?;
        item.set_item("objective_value", record.objective_value)?;
        item.set_item("active_inequalities", record.active_inequalities)?;
        item.set_item("basis", record.basis)?;
        item.set_item("step_size", record.step_size)?;
        item.set_item(
            "tableau",
            record.tableau.map(|tableau| tableau.into_pyarray(py)),
        )?;
        history.append(item)?;
    }
    dictionary.set_item("history", history)?;
    Ok(dictionary)
}

/// Solve a finite linear coefficient model with native two-phase simplex.
///
/// Options control pivot budget, feasibility and optimality tolerances, and
/// history. Return a candidate, explicit status, multipliers, independent
/// residuals, optional infeasibility certificate or unbounded ray, time, and
/// history. Success requires numerical primal and dual qualification. Limits,
/// infeasibility, unboundedness, and arithmetic uncertainty remain distinct.
#[pyfunction(name = "solve_linear_program", signature = (program, *, options=None))]
fn py_linear<'py>(
    py: Python<'py>,
    program: &PyLinearProgram,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let settings = simplex_options(options, SimplexOptions::default())?;
    result_to_python(
        py,
        solve_linear_program(&program.inner, &settings).map_err(native_error)?,
    )
}

/// Solve a convex quadratic coefficient model through native active-set steps.
///
/// Supply a matching finite starting point. The native solver can repair its
/// feasibility with simplex. Options control working-set and repair budgets,
/// numerical tolerances, and history. Return original-model KKT residuals and
/// optional dual lower-bound evidence. A feasible point alone is not success.
#[pyfunction(name = "solve_quadratic_program", signature = (program, initial_point, *, options=None))]
fn py_quadratic<'py>(
    py: Python<'py>,
    program: &PyQuadraticProgram,
    initial_point: RealArray1,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let settings = active_set_options(options)?;
    result_to_python(
        py,
        solve_quadratic_program(&program.inner, initial_point.as_array(), &settings)
            .map_err(native_error)?,
    )
}

/// Read strict native SimplexOptions controls over `base` without changing omitted defaults.
///
/// Inputs: the optional host dictionary and `base`, the native default of the record that holds the
/// simplex controls: `SimplexOptions::default()` for a standalone solve, or the simplex field of a
/// method default, for example the 1e-6 tolerances of `SequentialOptions::default()`. Output: `base`
/// with the supplied keys. Unknown keys and invalid pivot rules raise ValueError.
pub(super) fn simplex_options(
    options: Option<&Bound<'_, PyDict>>,
    base: SimplexOptions,
) -> PyResult<SimplexOptions> {
    let mut settings = base;
    if let Some(options) = options {
        for (key, value) in options {
            let name: String = key.extract()?;
            match name.as_str() {
                "pivot_rule" => {
                    let rule: String = value.extract()?;
                    settings.pivot_rule =
                        match designopt_core::choice!(rule.as_str(), ["dantzig", "bland"]) {
                            Some("dantzig") => PivotRule::Dantzig,
                            Some("bland") => PivotRule::Bland,
                            _ => {
                                return Err(PyValueError::new_err(
                                    "pivot_rule must be 'dantzig' or 'bland'",
                                ));
                            }
                        };
                }
                "max_iterations" => {
                    settings.max_iterations = super::scalars::checked_extract(&value)?
                }
                "feasibility_tolerance" => {
                    settings.feasibility_tolerance = super::scalars::checked_extract(&value)?
                }
                "optimality_tolerance" => {
                    settings.optimality_tolerance = super::scalars::checked_extract(&value)?
                }
                "retain_history" => {
                    settings.retain_history = super::scalars::checked_extract(&value)?
                }
                // Copy the tableau into each retained iteration record; costs memory per pivot.
                "retain_tableau" => {
                    settings.retain_tableau = super::scalars::checked_extract(&value)?
                }
                "history_limit" => {
                    settings.history_limit = super::scalars::checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown simplex option: {name}"
                    )));
                }
            }
        }
    }
    Ok(settings)
}

/// Read strict native ActiveSetOptions controls without changing omitted defaults.
pub(super) fn active_set_options(
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<ActiveSetOptions> {
    let mut settings = ActiveSetOptions::default();
    if let Some(options) = options {
        for (key, value) in options {
            let name: String = key.extract()?;
            match name.as_str() {
                "max_iterations" => {
                    settings.max_iterations = super::scalars::checked_extract(&value)?
                }
                "feasibility_max_iterations" => {
                    settings.feasibility_max_iterations = super::scalars::checked_extract(&value)?
                }
                "feasibility_tolerance" => {
                    settings.feasibility_tolerance = super::scalars::checked_extract(&value)?
                }
                "optimality_tolerance" => {
                    settings.optimality_tolerance = super::scalars::checked_extract(&value)?
                }
                "rank_tolerance" => {
                    settings.rank_tolerance = super::scalars::checked_extract(&value)?
                }
                "lagrange_tolerance" => {
                    settings.lagrange_tolerance = super::scalars::checked_extract(&value)?
                }
                "tangent_basis" => {
                    let basis: String = value.extract()?;
                    settings.tangent_basis = match designopt_core::choice!(
                        basis.as_str(),
                        ["gram-schmidt", "householder"]
                    ) {
                        Some("gram-schmidt") => TangentBasis::GramSchmidt,
                        Some("householder") => TangentBasis::Householder,
                        _ => {
                            return Err(PyValueError::new_err(
                                "tangent_basis must be 'gram-schmidt' or 'householder'",
                            ));
                        }
                    };
                }
                "retain_history" => {
                    settings.retain_history = super::scalars::checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown active-set option: {name}"
                    )));
                }
            }
        }
    }
    Ok(settings)
}

/// Evaluate parameterized Ackley values for finite sample-major points with one or more coordinates.
/// Return one finite scalar per row. Reject nonfinite coefficients and unrepresentable formula values.
#[pyfunction(name = "ackley", signature = (points, *, a=20.0, b=0.2, c=std::f64::consts::TAU), text_signature = "(points, *, a=20.0, b=0.2, c=6.283185307179586)")]
fn py_ackley<'py>(
    py: Python<'py>,
    points: RealArray2,
    #[pyo3(from_py_with = super::scalars::checked_extract)] a: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] b: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] c: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let parameters = designopt_point::benchmarks::AckleyParameters { a, b, c };
    Ok(
        designopt_point::benchmarks::ackley_with_parameters(points.as_array(), &parameters)
            .map_err(native_error)?
            .into_pyarray(py),
    )
}

/// Evaluate parameterized Branin values for finite two-coordinate sample rows.
/// Return one finite scalar per row. Registry minima apply only to these published default coefficients.
#[pyfunction(name = "branin", signature = (points, *, a=1.0, b=5.1/(4.0*std::f64::consts::PI*std::f64::consts::PI), c=5.0/std::f64::consts::PI, r=6.0, s=10.0, t=1.0/(8.0*std::f64::consts::PI)), text_signature = "(points, *, a=1.0, b=0.12918450914398066, c=1.5915494309189535, r=6.0, s=10.0, t=0.039788735772973836)")]
#[allow(
    clippy::too_many_arguments,
    reason = "Expose the published Branin coefficients as independent Python keywords."
)]
fn py_branin<'py>(
    py: Python<'py>,
    points: RealArray2,
    #[pyo3(from_py_with = super::scalars::checked_extract)] a: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] b: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] c: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] r: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] s: f64,
    #[pyo3(from_py_with = super::scalars::checked_extract)] t: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let parameters = designopt_point::benchmarks::BraninParameters { a, b, c, r, s, t };
    Ok(
        designopt_point::benchmarks::branin_with_parameters(points.as_array(), &parameters)
            .map_err(native_error)?
            .into_pyarray(py),
    )
}

/// Register owned program models, native solvers, and configurable Ackley/Branin functions.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLinearProgram>()?;
    module.add_class::<PyQuadraticProgram>()?;
    module.add_function(wrap_pyfunction!(py_linear, module)?)?;
    module.add_function(wrap_pyfunction!(py_quadratic, module)?)?;
    module.add_function(wrap_pyfunction!(py_ackley, module)?)?;
    module.add_function(wrap_pyfunction!(py_branin, module)?)?;
    Ok(())
}
