//! Python callbacks and typed residuals for interpolation searches.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::constrained::PyConstraintResiduals;
use super::point::{PythonConstraints, PythonObjective};
use super::scalars::checked_extract;
use super::{RealArray1, callback_failure, native_error, point_records};
use designopt_point::EvaluationOptions;
use designopt_point::bobyqa::{BobyqaIteration, BobyqaOptions, bobyqa};
use designopt_point::cobyla::{CobylaIteration, CobylaOptions, cobyla};
use designopt_point::constrained::{DEFAULT_CONSTRAINT_TOLERANCE, NonlinearConstraints};
use designopt_point::interpolation::InterpolationResult;
use designopt_point::lincoa::{LincoaIteration, LincoaOptions, lincoa};
use designopt_point::newuoa::{NewuoaIteration, NewuoaOptions, newuoa};
use designopt_point::programming::LinearConstraints;
use designopt_point::uobyqa::{UobyqaIteration, UobyqaOptions, uobyqa};
use designopt_point::workflow::PointProblem;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;
use std::rc::Rc;

/// Parse the same controls for a standalone call and the solve workflow.
macro_rules! options_reader {
    ($reader:ident, $options:ident, $($field:ident),+) => {
        pub(super) fn $reader(
            dictionary: Option<&Bound<'_,PyDict>>, evaluation:EvaluationOptions,
        )->PyResult<$options>{
            let mut options = $options { evaluation, ..Default::default() };
            if let Some(dictionary) = dictionary {
                for (key,value) in dictionary {
                    let name:String=key.extract()?;
                    match name.as_str(){
                        $(stringify!($field)=>options.$field=checked_extract(&value)?,)+
                        _=>return Err(PyValueError::new_err(format!("unknown {} option: {name}",stringify!($options)))),
                    }
                }
            }
            Ok(options)
        }
    };
}

use designopt_point::cobyqa::CobyqaOptions;
options_reader!(
    cobyqa_options,
    CobyqaOptions,
    initial_radius,
    final_radius,
    n_interpolation_points,
    max_iterations,
    max_evaluations,
    retain_history,
    history_stride,
    history_limit,
    retain_model
);
options_reader!(
    cobyla_options,
    CobylaOptions,
    initial_radius,
    final_radius,
    max_iterations,
    max_evaluations,
    retain_history,
    history_stride,
    history_limit,
    retain_simplex
);
options_reader!(
    uobyqa_options,
    UobyqaOptions,
    initial_radius,
    final_radius,
    max_iterations,
    max_evaluations,
    retain_history,
    history_stride,
    history_limit,
    retain_model
);
options_reader!(
    newuoa_options,
    NewuoaOptions,
    initial_radius,
    final_radius,
    n_interpolation_points,
    max_iterations,
    max_evaluations,
    retain_history,
    history_stride,
    history_limit,
    retain_model
);
options_reader!(
    bobyqa_options,
    BobyqaOptions,
    initial_radius,
    final_radius,
    n_interpolation_points,
    max_iterations,
    max_evaluations,
    retain_history,
    history_stride,
    history_limit,
    retain_model
);
options_reader!(
    lincoa_options,
    LincoaOptions,
    initial_radius,
    final_radius,
    n_interpolation_points,
    max_iterations,
    max_evaluations,
    retain_history,
    history_stride,
    history_limit,
    retain_model
);

pub(super) fn linear_rows(
    dimension: usize,
    linear: Option<&Bound<'_, PyDict>>,
    tolerance: Option<f64>,
    has_callback: bool,
) -> PyResult<Option<LinearConstraints>> {
    if linear.is_none() {
        if tolerance.is_some() {
            return Err(PyValueError::new_err(
                "linear_tolerance requires linear_constraints",
            ));
        }
        return Ok(None);
    }
    if has_callback {
        return Err(PyValueError::new_err(
            "supply linear_constraints or a constraints callback",
        ));
    }
    super::programming::constraints_from_python(dimension, linear).map(Some)
}

pub(super) fn bind_linear(
    rows: &mut LinearConstraints,
    tolerance: Option<f64>,
) -> PyResult<NonlinearConstraints<'_>> {
    NonlinearConstraints::from_linear(rows, tolerance.unwrap_or(DEFAULT_CONSTRAINT_TOLERANCE))
        .map_err(native_error)
}

/// Progress and retained history expose identical fields, including residual objects.
pub(super) trait Iteration: serde::Serialize {
    fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>>
    where
        Self: Sized,
    {
        point_records::record(py, self, &[])
    }
}
impl Iteration for CobylaIteration {
    fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let item = point_records::record(py, self, &["constraints"])?;
        item.set_item(
            "constraints",
            self.constraints
                .clone()
                .map(|inner| PyConstraintResiduals { inner }),
        )?;
        Ok(item)
    }
}
impl Iteration for UobyqaIteration {}
impl Iteration for NewuoaIteration {}
impl Iteration for BobyqaIteration {}
impl Iteration for LincoaIteration {
    fn to_python<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let item = point_records::record(py, self, &["constraints"])?;
        item.set_item(
            "constraints",
            self.constraints
                .clone()
                .map(|inner| PyConstraintResiduals { inner }),
        )?;
        Ok(item)
    }
}

pub(super) fn result<'py, I: Iteration>(
    py: Python<'py>,
    value: &InterpolationResult<I>,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, value, &["history", "final_constraints"])?;
    item.set_item(
        "final_constraints",
        value
            .final_constraints
            .clone()
            .map(|inner| PyConstraintResiduals { inner }),
    )?;
    let history = PyList::empty(py);
    for record in &value.history {
        history.append(record.to_python(py)?)?;
    }
    item.set_item("history", history)?;
    Ok(item)
}

type Solver<O, I> = fn(
    &mut PointProblem<'_, '_>,
    &O,
    Option<&mut (dyn FnMut(&I) -> bool + '_)>,
) -> designopt_core::Result<InterpolationResult<I>>;

#[allow(
    clippy::too_many_arguments,
    reason = "Each binding supplies only the constraint controls its solver supports."
)]
fn solve<'py, O, I: Iteration>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    linear_constraints: Option<&Bound<'py, PyDict>>,
    linear_tolerance: Option<f64>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
    reader: fn(Option<&Bound<'_, PyDict>>, EvaluationOptions) -> PyResult<O>,
    solver: Solver<O, I>,
) -> PyResult<Bound<'py, PyDict>> {
    for (name, callback) in [
        ("objective", Some(&objective)),
        ("constraints", constraints.as_ref()),
        ("progress", progress.as_ref()),
    ] {
        if callback.is_some_and(|f| !f.is_callable()) {
            return Err(PyTypeError::new_err(format!("{name} must be callable")));
        }
    }
    let domain = super::extract_point_bounds(bounds)?;
    let errors = Rc::new(RefCell::new(None));
    let mut scalar = PythonObjective {
        py,
        callable: &objective,
        errors: &errors,
        vectorized,
    };
    let mut residuals = constraints.as_ref().map(|callable| PythonConstraints {
        py,
        callable,
        errors: &errors,
        vectorized,
    });
    let mut linear = linear_rows(
        domain.dimension(),
        linear_constraints,
        linear_tolerance,
        constraints.is_some(),
    )?;
    let options = super::subplex::options_from_python(options, errors.clone(), reader)?;
    let mut source = if let Some(rows) = &mut linear {
        Some(bind_linear(rows, linear_tolerance)?)
    } else {
        let (source, _) = super::constrained::gradient_constraints(
            residuals
                .as_mut()
                .map(|c| c as &mut dyn designopt_point::constrained::ConstraintCallback),
            inequality_tolerances,
            equality_tolerances,
            nonfinite_policy,
            None,
            errors.clone(),
        )?;
        source
    };
    let mut problem = PointProblem::new(&mut scalar, domain, initial_point.as_array());
    problem.constraints = source.as_mut();
    let mut observer = |record: &I| {
        let reply = record
            .to_python(py)
            .and_then(|item| progress.as_ref().expect("supplied progress").call1((item,)))
            .and_then(|value| checked_extract::<bool>(&value));
        match reply {
            Ok(stop) => stop,
            Err(error) => {
                let _: designopt_core::Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let outcome = solver(
        &mut problem,
        &options,
        if progress.is_some() {
            Some(&mut observer)
        } else {
            None
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    result(py, &outcome.map_err(native_error)?)
}

/// Reduce the maximum constraint violation and then improve the cost using linear models. The objective must accept samples outside the feasible region. Set retain_simplex to keep the vertices.
///
/// Pass one continuous initial design and PointBounds or DesignBox.
/// The objective returns a scalar, or one value per design row with vectorized=True.
/// The optional constraints callback returns ConstraintResiduals for each design.
/// Use nonfinite_policy="reject" to reject invalid constraint observations.
/// The optional tolerance vectors apply to the corresponding residual rows.
/// Options accept initial_radius, final_radius, max_iterations, max_evaluations, retain_history, history_stride, history_limit, retain_simplex and evaluation.
/// Return true from progress to stop after a decision.
/// The result includes the design, cost, status, counts and retained history.
/// The final resolution does not prove stationarity. Invalid inputs raise ValueError.
#[pyfunction(name="cobyla",signature=(objective,initial_point,bounds,*,constraints=None,nonfinite_policy="error",inequality_tolerances=None,equality_tolerances=None,options=None,progress=None,vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "The binding exposes individual constraint controls as keywords."
)]
fn py_cobyla<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    solve(
        py,
        objective,
        initial_point,
        bounds,
        constraints,
        nonfinite_policy,
        inequality_tolerances,
        equality_tolerances,
        None,
        None,
        options,
        progress,
        vectorized,
        cobyla_options,
        cobyla,
    )
}

/// Fit a full quadratic model from unbounded samples. Set retain_model to keep the samples, gradient and Hessian.
///
/// Pass one continuous initial design and PointBounds or DesignBox.
/// The objective returns a scalar, or one value per design row with vectorized=True.
/// Options accept initial_radius, final_radius, max_iterations, max_evaluations, retain_history, history_stride, history_limit, retain_model and evaluation.
/// Return true from progress to stop after a decision.
/// The result includes the design, cost, status, counts and retained history.
/// The final resolution does not prove stationarity. Invalid inputs raise ValueError.
#[pyfunction(name="uobyqa",signature=(objective,initial_point,bounds,*,options=None,progress=None,vectorized=false))]

fn py_uobyqa<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,

    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    solve(
        py,
        objective,
        initial_point,
        bounds,
        None,
        "error",
        None,
        None,
        None,
        None,
        options,
        progress,
        vectorized,
        uobyqa_options,
        uobyqa,
    )
}

/// Minimize an unconstrained objective with minimum-change curvature updates. Use unbounded coordinates. Set n_interpolation_points to choose the sample count and retain_model to keep each fit.
///
/// Pass one continuous initial design and PointBounds or DesignBox.
/// The objective returns a scalar, or one value per design row with vectorized=True.
/// Options accept initial_radius, final_radius, n_interpolation_points, max_iterations, max_evaluations, retain_history, history_stride, history_limit, retain_model and evaluation.
/// Return true from progress to stop after a decision.
/// The result includes the design, cost, status, counts and retained history.
/// The final resolution does not prove stationarity. Invalid inputs raise ValueError.
#[pyfunction(name="newuoa",signature=(objective,initial_point,bounds,*,options=None,progress=None,vectorized=false))]

fn py_newuoa<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,

    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    solve(
        py,
        objective,
        initial_point,
        bounds,
        None,
        "error",
        None,
        None,
        None,
        None,
        options,
        progress,
        vectorized,
        newuoa_options,
        newuoa,
    )
}

/// Minimize inside a finite box. Each free width must span at least twice initial_radius. Set n_interpolation_points to choose the sample count and retain_model to keep each fit.
///
/// Pass one continuous initial design and PointBounds or DesignBox.
/// The objective returns a scalar, or one value per design row with vectorized=True.
/// Options accept initial_radius, final_radius, n_interpolation_points, max_iterations, max_evaluations, retain_history, history_stride, history_limit, retain_model and evaluation.
/// Return true from progress to stop after a decision.
/// The result includes the design, cost, status, counts and retained history.
/// The final resolution does not prove stationarity. Invalid inputs raise ValueError.
#[pyfunction(name="bobyqa",signature=(objective,initial_point,bounds,*,options=None,progress=None,vectorized=false))]

fn py_bobyqa<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,

    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    solve(
        py,
        objective,
        initial_point,
        bounds,
        None,
        "error",
        None,
        None,
        None,
        None,
        options,
        progress,
        vectorized,
        bobyqa_options,
        bobyqa,
    )
}

/// Minimize from a feasible point with optional linear_constraints (Ax <= b and Ex = d). linear_tolerance is the absolute tolerance on all rows. The objective must accept samples outside these rows during initialization and geometry repair. Set n_interpolation_points to choose the sample count and retain_model to keep each fit.
///
/// Pass one continuous initial design and PointBounds or DesignBox.
/// The objective returns a scalar, or one value per design row with vectorized=True.
/// Supply inequality_matrix, inequality_rhs, equality_matrix and equality_rhs as needed.
/// The default linear tolerance is 1e-6.
/// Options accept initial_radius, final_radius, n_interpolation_points, max_iterations, max_evaluations, retain_history, history_stride, history_limit, retain_model and evaluation.
/// Return true from progress to stop after a decision.
/// The result includes the design, cost, status, counts and retained history.
/// The final resolution does not prove stationarity. Invalid inputs raise ValueError.
#[pyfunction(name="lincoa",signature=(objective,initial_point,bounds,*,linear_constraints=None,linear_tolerance=None,options=None,progress=None,vectorized=false))]
#[allow(
    clippy::too_many_arguments,
    reason = "The binding exposes individual constraint controls as keywords."
)]
fn py_lincoa<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,
    linear_constraints: Option<&Bound<'py, PyDict>>,
    #[pyo3(from_py_with=super::scalars::checked_extract)] linear_tolerance: Option<f64>,
    options: Option<&Bound<'py, PyDict>>,
    progress: Option<Bound<'py, PyAny>>,
    vectorized: bool,
) -> PyResult<Bound<'py, PyDict>> {
    solve(
        py,
        objective,
        initial_point,
        bounds,
        None,
        "error",
        None,
        None,
        linear_constraints,
        linear_tolerance,
        options,
        progress,
        vectorized,
        lincoa_options,
        lincoa,
    )
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_cobyla, module)?)?;
    module.add_function(wrap_pyfunction!(py_uobyqa, module)?)?;
    module.add_function(wrap_pyfunction!(py_newuoa, module)?)?;
    module.add_function(wrap_pyfunction!(py_bobyqa, module)?)?;
    module.add_function(wrap_pyfunction!(py_lincoa, module)?)?;
    Ok(())
}
