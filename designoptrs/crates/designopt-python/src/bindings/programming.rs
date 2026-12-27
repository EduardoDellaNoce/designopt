//! Bind `LinearProgram`, `QuadraticProgram`, their solvers, and the Ackley and Branin test
//! functions.

use super::{RealArray1, RealArray2, native_error};
use designopt_point::programming::{
    ActiveSetOptions, AdmmOptions, LinearConstraints, LinearProgram, PivotRule, ProgramBounds,
    ProgramIteration, ProgramResult, QuadraticInteriorPointOptions, QuadraticProgram, SimplexBasis,
    SimplexOptions, TangentBasis, simplex, solve_linear_interior_point_with_progress,
    solve_quadratic_program_with_progress,
};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Copy a basis returned by a previous solve. The native solver checks its dimensions.
pub(super) fn simplex_basis(value: &Bound<'_, PyAny>) -> PyResult<SimplexBasis> {
    let record = value.cast::<PyDict>()?;
    let field = |key: &str| {
        record
            .get_item(key)?
            .ok_or_else(|| PyValueError::new_err(format!("simplex basis requires {key}")))
    };
    let basis = SimplexBasis {
        columns: super::scalars::checked_extract(&field("columns")?)?,
        at_upper: super::scalars::checked_extract(&field("at_upper")?)?,
        inequality_count: super::scalars::checked_extract(&field("inequality_count")?)?,
    };
    if record.len() != 3 {
        return Err(PyValueError::new_err("unknown simplex basis field"));
    }
    Ok(basis)
}

/// Read the `constraints` mapping of a program; an omitted family becomes a zero-row matrix.
pub(super) fn constraints_from_python(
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

/// Copy the affine matrices and right sides into a new dictionary.
fn constraints_to_python<'py>(
    py: Python<'py>,
    constraints: &LinearConstraints,
) -> PyResult<Bound<'py, PyDict>> {
    super::point_records::record(py, constraints, &[])
}

/// A linear program: minimize `linear @ x + constant` subject to affine rows and bounds.
///
/// Inequality rows are `A @ x <= b`, and equality rows are `E @ x = d`. The solvers target small
/// and moderate dense models.
///
/// Parameters:
/// - `linear` (1D array of float): finite objective coefficients, one per variable.
/// - `lower`, `upper` (1D arrays of float): ordered bounds; `-inf` and `+inf` mean no bound.
/// - `constraints` (dict or None): `inequality_matrix` (`A`), `inequality_rhs` (`b`),
///   `equality_matrix` (`E`), and `equality_rhs` (`d`), all finite. An omitted family has no rows.
///   An unknown key raises `ValueError`.
/// - `constant` (float): finite additive constant. Default 0.
/// - `integer_variables` (list of int or None): distinct zero-based indices of integer variables.
///   Continuous solvers reject a nonempty list.
#[pyclass(name = "LinearProgram", frozen, module = "designoptrs")]
pub(super) struct PyLinearProgram {
    pub(super) inner: LinearProgram,
}

#[pymethods]
impl PyLinearProgram {
    /// Copy and check the coefficients, the bounds, and the optional affine rows.
    #[new]
    #[pyo3(signature = (linear, lower, upper, *, constraints=None, constant=0.0, integer_variables=None))]
    fn new(
        linear: RealArray1,
        lower: RealArray1,
        upper: RealArray1,
        constraints: Option<&Bound<'_, PyDict>>,
        #[pyo3(from_py_with = super::scalars::checked_extract)] constant: f64,
        #[pyo3(from_py_with = super::scalars::checked_extract)] integer_variables: Option<
            Vec<usize>,
        >,
    ) -> PyResult<Self> {
        let constraints = constraints_from_python(linear.0.len(), constraints)?;
        let mut inner = LinearProgram::new(
            linear.0,
            ProgramBounds::new(lower.0, upper.0).map_err(native_error)?,
        )
        .map_err(native_error)?;
        inner.constraints = constraints;
        inner.constant = constant;
        inner.integer_variables = integer_variables.unwrap_or_default();
        inner.validate().map_err(native_error)?;
        Ok(Self { inner })
    }
    /// Zero-based indices of integer variables.
    #[getter]
    fn integer_variables(&self) -> Vec<usize> {
        self.inner.integer_variables.clone()
    }
    /// The linear coefficients, as a new array.
    #[getter]
    fn linear<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.linear.to_owned().into_pyarray(py)
    }
    /// The lower bounds, as a new array; `-inf` means no lower bound.
    #[getter]
    fn lower<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.bounds.lower.to_owned().into_pyarray(py)
    }
    /// The upper bounds, as a new array; `+inf` means no upper bound.
    #[getter]
    fn upper<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.bounds.upper.to_owned().into_pyarray(py)
    }
    /// The finite additive constant.
    #[getter]
    fn constant(&self) -> f64 {
        self.inner.constant
    }
    /// The affine matrices and right sides, as a new dictionary; an absent family has zero rows.
    #[getter]
    fn constraints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        constraints_to_python(py, &self.inner.constraints)
    }
}

/// A convex quadratic program: minimize `x @ Q @ x + linear @ x + constant` subject to affine rows
/// and bounds.
///
/// The Hessian is `Q + Q.T`, so only the symmetric part of `Q` affects the objective. Negative
/// curvature beyond the numerical tolerance raises `ValueError` before any optimization.
///
/// Parameters:
/// - `quadratic` (2D array of float): the finite square matrix `Q`.
/// - `linear`, `lower`, `upper`, `constraints`, `constant`: as for `LinearProgram`.
#[pyclass(name = "QuadraticProgram", frozen, module = "designoptrs")]
pub(super) struct PyQuadraticProgram {
    pub(super) inner: QuadraticProgram,
}

#[pymethods]
impl PyQuadraticProgram {
    /// Copy and check the coefficients, the bounds, and the optional affine rows.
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
    /// The quadratic coefficients `Q`, as a new array; their symmetric part defines the objective.
    #[getter]
    fn quadratic<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.quadratic.to_owned().into_pyarray(py)
    }
    /// The linear coefficients, as a new array.
    #[getter]
    fn linear<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.linear.to_owned().into_pyarray(py)
    }
    /// The lower bounds, as a new array; `-inf` means no lower bound.
    #[getter]
    fn lower<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.bounds.lower.to_owned().into_pyarray(py)
    }
    /// The upper bounds, as a new array; `+inf` means no upper bound.
    #[getter]
    fn upper<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.bounds.upper.to_owned().into_pyarray(py)
    }
    /// The finite additive constant.
    #[getter]
    fn constant(&self) -> f64 {
        self.inner.constant
    }
    /// The affine matrices and right sides, as a new dictionary; an absent family has zero rows.
    #[getter]
    fn constraints<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        constraints_to_python(py, &self.inner.constraints)
    }
}

/// Copy a program result: the candidate, the certificates, the feasibility, and the optional
/// history.
pub(super) fn result_to_python<'py>(
    py: Python<'py>,
    result: ProgramResult,
) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    dictionary.set_item("point", result.point.into_pyarray(py))?;
    dictionary.set_item("subproblems", result.subproblems)?;
    dictionary.set_item("primal_residual", result.primal_residual)?;
    dictionary.set_item("dual_residual", result.dual_residual)?;
    dictionary.set_item(
        "dual_infeasibility_ray",
        result
            .dual_infeasibility_ray
            .map(|ray| ray.into_pyarray(py)),
    )?;
    dictionary.set_item(
        "optimality_certificate",
        result
            .optimality_certificate
            .as_ref()
            .map(|cert| super::point_records::record(py, cert, &[]))
            .transpose()?,
    )?;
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
        "basis",
        result
            .basis
            .as_ref()
            .map(|basis| super::point_records::record(py, basis, &[]))
            .transpose()?,
    )?;
    dictionary.set_item("tableau", result.tableau.map(|a| a.into_pyarray(py)))?;
    dictionary.set_item(
        "minimum_scaled_eigenvalue",
        result.minimum_scaled_eigenvalue,
    )?;
    dictionary.set_item("elapsed_seconds", result.elapsed_seconds)?;
    let history = PyList::empty(py);
    for record in result.history {
        history.append(iteration_to_python(py, record)?)?;
    }
    dictionary.set_item("history", history)?;
    Ok(dictionary)
}

/// Materialize the same independent arrays for history and live progress.
fn iteration_to_python(py: Python<'_>, record: ProgramIteration) -> PyResult<Bound<'_, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("iteration", record.iteration)?;
    item.set_item("phase", record.phase)?;
    item.set_item("point", record.point.into_pyarray(py))?;
    item.set_item("objective_value", record.objective_value)?;
    item.set_item("active_inequalities", record.active_inequalities)?;
    item.set_item("basis", record.basis)?;
    item.set_item("at_upper", record.at_upper)?;
    item.set_item("step_size", record.step_size)?;
    item.set_item(
        "tableau",
        record.tableau.map(|tableau| tableau.into_pyarray(py)),
    )?;
    item.set_item(
        "interior_point",
        record
            .interior_point
            .as_ref()
            .map(|r| super::point_records::record(py, r, &[]))
            .transpose()?,
    )?;
    item.set_item(
        "admm",
        record
            .admm
            .as_ref()
            .map(|r| super::point_records::record(py, r, &[]))
            .transpose()?,
    )?;
    Ok(item)
}

/// Stop on a host error and propagate the original exception before returning a result.
fn observe_program<'py>(
    py: Python<'py>,
    progress: Option<&Bound<'py, PyAny>>,
    solve: impl FnOnce(
        &mut dyn FnMut(&ProgramIteration) -> bool,
    ) -> designopt_core::Result<ProgramResult>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut failure = None;
    let result = solve(&mut |record| {
        let Some(callback) = progress else {
            return false;
        };
        let response = iteration_to_python(py, record.clone())
            .and_then(|item| callback.call1((item,)))
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match response {
            Ok(stop) => stop,
            Err(error) => {
                failure = Some(error);
                true
            }
        }
    });
    if let Some(error) = failure {
        return Err(error);
    }
    result_to_python(py, result.map_err(native_error)?)
}

/// Read scalar method controls with the same type checks as the active-set solver.
macro_rules! program_options {
    ($reader:ident, $ty:ident, $($field:ident),+ $(,)?) => {
        fn $reader(options: Option<&Bound<'_,PyDict>>) -> PyResult<$ty> {
            let mut settings=$ty::default();
            if let Some(options)=options {
                for (key,value) in options {
                    let name:String=key.extract()?;
                    match name.as_str() {
                        $(stringify!($field)=>settings.$field=super::scalars::checked_extract(&value)?,)+
                        _=>return Err(PyValueError::new_err(format!("unknown {} option: {name}",stringify!($ty)))),
                    }
                }
            }
            Ok(settings)
        }
    };
}
program_options!(
    interior_options,
    QuadraticInteriorPointOptions,
    max_iterations,
    tolerance,
    step_fraction,
    history_stride,
    history_limit,
    retain_history,
    print_progress
);
program_options!(
    admm_options,
    AdmmOptions,
    max_iterations,
    rho,
    adaptive_rho,
    sigma,
    relaxation,
    absolute_tolerance,
    relative_tolerance,
    polish,
    tolerance,
    retain_history,
    history_stride,
    history_limit,
    print_progress
);

/// Solve a continuous linear program with the dense simplex method.
///
/// Success needs numerical primal and dual qualification. A limit, infeasibility, unboundedness,
/// and uncertain arithmetic each give their own status.
///
/// Parameters:
/// - `program` (`LinearProgram`): the model.
/// - `options` (dict or None): the fields of the native `SimplexOptions` (designopt-point), which
///   documents their meanings and defaults: `pivot_rule` ("dantzig" or "bland"), `max_iterations`,
///   `feasibility_tolerance`, `optimality_tolerance`, `retain_history`, `retain_tableau` (copy the
///   tableau into each retained record and keep the final constraint tableau), `history_limit`
///   and `warm_start` (a previous simplex result’s `basis` after changing bounds or adding rows).
///
/// Returns: a dictionary with the fields of the native `ProgramResult`, which documents the status
/// meanings: the candidate `point`, `objective_value`, `status`, `success`, `feasible`, `message`,
/// the iteration counts, the multipliers of each constraint family, `evidence` (a mapping with the
/// independent residuals `primal_residual`, `stationarity_residual`, `dual_residual`, and
/// `complementarity_residual`, and `dual_lower_bound` and `duality_gap`), `unbounded_ray` and
/// `infeasibility_certificate` (each None when the solve produced none), `elapsed_seconds`, and
/// `history`.
///
/// Raises:
/// - `ValueError`: an unknown option key or an invalid pivot rule.
#[pyfunction(name = "simplex", signature = (program, *, options=None))]
fn py_simplex<'py>(
    py: Python<'py>,
    program: &PyLinearProgram,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let settings = simplex_options(options, SimplexOptions::default())?;
    result_to_python(
        py,
        simplex(&program.inner, &settings).map_err(native_error)?,
    )
}

/// Solve a continuous linear program with the homogeneous interior-point method.
///
/// The solver starts at zero clipped to the bounds and uses a quadratic model with zero curvature.
///
/// Parameters:
/// - `program` (`LinearProgram`): the model.
/// - `options` (`QuadraticInteriorPointOptions` or None): predictor-corrector controls.
/// - `progress(record)` receives every step. True requests a stop.
///
/// Returns: a dictionary as for `simplex`, with predictor-corrector steps in the history.
///
/// Raises:
/// - `ValueError`: invalid input or an unknown option key.
#[pyfunction(name = "solve_linear_interior_point", signature = (program, *, options=None, progress=None))]
fn py_linear_interior_point<'py>(
    py: Python<'py>,
    program: &PyLinearProgram,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let settings = interior_options(options)?;
    observe_program(py, progress, |observer| {
        solve_linear_interior_point_with_progress(&program.inner, &settings, observer)
    })
}

/// Solve a convex quadratic program with the selected method.
///
/// The solver can repair the feasibility of the start with the simplex method. A feasible point
/// alone is not a success.
///
/// Parameters:
/// - `program` (`QuadraticProgram`): the model.
/// - `method` (str): `active-set` (default), `interior-point` or `admm`.
///   The last two accept `QuadraticInteriorPointOptions` or `AdmmOptions`, respectively.
///   ADMM residual convergence alone does not bound the solution error.
/// - `initial_point` (1D array of float): a finite start, one value per variable.
/// - `progress(record)` receives every quadratic step, including steps omitted from history. True requests a stop.
/// - `options` (dict or None): the fields of the native `ActiveSetOptions` (designopt-point), which
///   documents their meanings and defaults: `max_iterations`, `feasibility_max_iterations`,
///   `feasibility_tolerance`, `optimality_tolerance`, `rank_tolerance`, `lagrange_tolerance`,
///   `tangent_basis` ("gram-schmidt" or "householder"), and `retain_history`.
///
/// Returns: a dictionary as for `simplex`, with the Karush-Kuhn-Tucker (KKT) residuals
/// of the original model and the optional dual lower bound.
///
/// Raises:
/// - `ValueError`: invalid input or an unknown option key.
#[pyfunction(name = "solve_quadratic_program", signature = (program, initial_point, *, options=None, method="active-set", progress=None))]
fn py_quadratic<'py>(
    py: Python<'py>,
    program: &PyQuadraticProgram,
    initial_point: RealArray1,
    options: Option<&Bound<'py, PyDict>>,
    method: &str,
    progress: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let initial = initial_point.as_array();
    match designopt_core::choice!(method, ["active-set", "interior-point", "admm"]) {
        Some("active-set") => {
            let settings = active_set_options(options)?;
            observe_program(py, progress, |observer| {
                solve_quadratic_program_with_progress(&program.inner, initial, &settings, observer)
            })
        }
        Some("interior-point") => {
            let settings = interior_options(options)?;
            observe_program(py, progress, |observer| {
                solve_quadratic_program_with_progress(&program.inner, initial, &settings, observer)
            })
        }
        Some("admm") => {
            let settings = admm_options(options)?;
            observe_program(py, progress, |observer| {
                solve_quadratic_program_with_progress(&program.inner, initial, &settings, observer)
            })
        }
        _ => Err(PyValueError::new_err(
            "method must be active-set, interior-point or admm",
        )),
    }
}

/// Read a simplex options mapping over `base`; `simplex` documents the keys.
///
/// `base` is the default of the record that holds the simplex options: `SimplexOptions::default()`
/// for a standalone solve, or the simplex field of a method default, such as the 1e-6 tolerances of
/// `SlpOptions::default()`. Unknown keys and invalid pivot rules raise `ValueError`.
pub(super) fn simplex_options(
    options: Option<&Bound<'_, PyDict>>,
    base: SimplexOptions,
) -> PyResult<SimplexOptions> {
    let mut settings = base;
    if let Some(options) = options {
        for (key, value) in options {
            let name: String = key.extract()?;
            match name.as_str() {
                "warm_start" => {
                    settings.warm_start = if value.is_none() {
                        None
                    } else {
                        Some(simplex_basis(&value)?)
                    };
                }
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

/// Read the `options` mapping of `solve_quadratic_program`; omitted keys keep the native defaults.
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

/// Return the Ackley function value of each row of `points`.
///
/// `points` is a finite 2D array with one design per row and at least one column; `a`, `b`, and `c`
/// are finite coefficients. Returns one finite value per row. Raises `ValueError` for a nonfinite
/// coefficient or a value that float64 cannot represent.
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

/// Return the Branin function value of each row of `points`, which has two columns.
///
/// The coefficients default to the published values. The known minima of the test-function registry
/// hold only for these defaults. Returns one finite value per row. Raises `ValueError` for invalid
/// input.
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

/// Register the program models, their solvers, and the Ackley and Branin functions.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLinearProgram>()?;
    module.add_class::<PyQuadraticProgram>()?;
    module.add_function(wrap_pyfunction!(py_simplex, module)?)?;
    module.add_function(wrap_pyfunction!(py_linear_interior_point, module)?)?;
    module.add_function(wrap_pyfunction!(py_quadratic, module)?)?;
    module.add_function(wrap_pyfunction!(py_ackley, module)?)?;
    module.add_function(wrap_pyfunction!(py_branin, module)?)?;
    Ok(())
}
