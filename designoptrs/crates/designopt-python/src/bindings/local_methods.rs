//! Expose native residual, trust-region, and simplex algorithms with their distinct numerical evidence.

use super::constrained::PyConstraintResiduals;
use super::{RealArray1, RealArray2, callback_failure, counts_to_python, native_error};
use designopt_point::constrained::NonlinearConstraints;
use designopt_point::least_squares::*;
use designopt_point::nelder_mead::*;
use designopt_point::trust_region::*;
use designopt_point::{
    Gradient, Objective, ObjectiveGradient,
    differentiation::{Hessian, ObjectiveHessian},
};
use ndarray::ArrayView1;
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;

/// Minimize half the squared norm of a finite residual vector with a native residual model.
///
/// Method selects gauss-newton or levenberg-marquardt. Residuals receives owned
/// finite points and returns a fixed nonempty finite vector. Optional Jacobian
/// returns finite residual-by-variable derivatives. Omission uses bounded three-point differences.
/// Optional bounds accept PointBounds or DesignBox. Omission permits any finite design.
/// Options contain common residual controls and method controls.
/// Progress receives copied attempted-step records and returns a Boolean stop.
/// Return the retained point, optional final residuals/objective, residual-gradient
/// evidence, exact work, and optional history. Only a small projected J.T*r gradient gives
/// success; nonzero residuals and nonminimum stationary points remain possible.
#[pyfunction(signature = (method, residuals, initial_point, *, bounds=None, options=None, jacobian=None, progress=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Keep independent Python keyword controls explicit."
)]
fn optimize_least_squares<'py>(
    py: Python<'py>,
    method: &str,
    residuals: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: Option<&Bound<'py, PyAny>>,
    options: Option<&Bound<'py, PyDict>>,
    jacobian: Option<Bound<'py, PyAny>>,
    progress: Option<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let method =
        designopt_core::choice!(method, ["gauss-newton", "levenberg-marquardt"]).unwrap_or(method);
    let bounds = bounds.map(super::extract_point_bounds).transpose()?;
    if !matches!(method, "gauss-newton" | "levenberg-marquardt") {
        return Err(PyValueError::new_err(
            "method must be gauss-newton or levenberg-marquardt",
        ));
    }
    let mut gauss = GaussNewtonOptions::default();
    let mut levenberg = LevenbergMarquardtOptions::default();
    if let Some(dictionary) = options {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match (method, name.as_str()) {
                (_, "common") => {
                    let common = least_options(Some(value.cast::<PyDict>()?))?;
                    gauss.common = common.clone();
                    levenberg.common = common;
                }
                ("gauss-newton", "max_backtracks") => {
                    gauss.max_backtracks = super::scalars::checked_extract(&value)?
                }
                ("gauss-newton", "sufficient_decrease_fraction") => {
                    gauss.sufficient_decrease_fraction = super::scalars::checked_extract(&value)?
                }
                ("gauss-newton", "step_contraction_factor") => {
                    gauss.step_contraction_factor = super::scalars::checked_extract(&value)?
                }
                ("levenberg-marquardt", "initial_damping") => {
                    levenberg.initial_damping = super::scalars::checked_extract(&value)?
                }
                ("levenberg-marquardt", "minimum_damping") => {
                    levenberg.minimum_damping = super::scalars::checked_extract(&value)?
                }
                ("levenberg-marquardt", "maximum_damping") => {
                    levenberg.maximum_damping = super::scalars::checked_extract(&value)?
                }
                ("levenberg-marquardt", "damping_increase") => {
                    levenberg.damping_increase = super::scalars::checked_extract(&value)?
                }
                ("levenberg-marquardt", "damping_decrease") => {
                    levenberg.damping_decrease = super::scalars::checked_extract(&value)?
                }
                ("levenberg-marquardt", "acceptance_threshold") => {
                    levenberg.acceptance_threshold = super::scalars::checked_extract(&value)?
                }
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown {method} option: {name}"
                    )));
                }
            }
        }
    }
    let errors = RefCell::new(None);
    let mut residual = |point: ArrayView1<'_, f64>| {
        if errors.borrow().is_some() {
            return Err(designopt_core::DesignOptError::Evaluation(
                "Python callback already failed".into(),
            ));
        }
        match residuals
            .call1((point.to_owned().into_pyarray(py),))
            .and_then(|value| value.extract::<RealArray1>().map(|array| array.0))
        {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut derivative = |point: ArrayView1<'_, f64>| {
        if errors.borrow().is_some() {
            return Err(designopt_core::DesignOptError::Evaluation(
                "Python callback already failed".into(),
            ));
        }
        let result = jacobian
            .as_ref()
            .expect("Jacobian supplied")
            .call1((point.to_owned().into_pyarray(py),))
            .and_then(|value| value.extract::<RealArray2>().map(|array| array.0));
        match result {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut observer = |record: &LeastSquaresIteration| {
        let result = least_iteration(py, record)
            .and_then(|record| {
                progress
                    .as_ref()
                    .expect("progress supplied")
                    .call1((record,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match result {
            Ok(value) => value,
            Err(error) => {
                let _: designopt_core::Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let derivative = if jacobian.is_some() {
        Some(&mut derivative as &mut dyn Jacobian)
    } else {
        None
    };
    let observer = if progress.is_some() {
        Some(&mut observer as &mut LeastSquaresProgressCallback<'_>)
    } else {
        None
    };
    let result = if method == "gauss-newton" {
        gauss_newton(
            &mut residual,
            initial_point.as_array(),
            bounds.as_ref(),
            &gauss,
            derivative,
            observer,
        )
    } else {
        levenberg_marquardt(
            &mut residual,
            initial_point.as_array(),
            bounds.as_ref(),
            &levenberg,
            derivative,
            observer,
        )
    };
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let item = least_result(py, &result.map_err(native_error)?)?;
    item.set_item("method", method)?;
    Ok(item)
}

/// Minimize a finite scalar inside PointBounds or DesignBox with a native truncated-CG model.
///
/// Objective receives owned points and returns finite real scalars. Optional
/// gradient and Hessian return matching finite derivatives directly or through
/// generators yielding bounded points for actual counted scalar observations.
/// Rust sends each scalar and receives the returned derivative array. Omission selects
/// bound-aware native differences. Options configure radii, model acceptance,
/// hard objective budget, and diagnostic retention. Progress receives copied
/// attempted trials and returns a Boolean stop request. Return the retained
/// point, optional projected stationarity, counts, final radius, and history.
/// Negative curvature truncates the model solve at the trust boundary. Only
/// verified projected stationarity establishes local first-order convergence.
/// Optional constraints returns ConstraintResiduals. The method then minimizes the merit of
/// options["evaluation"] (the default merit equals the objective) and qualifies the returned design
/// with the residuals and the optional tolerances; objective_value and the records report the merit,
/// and max_evaluations caps objective plus constraint rows. Tolerances or evaluation without
/// constraints raise ValueError.
#[pyfunction(name = "trust_region", signature = (objective, initial_point, bounds, *, options=None, gradient=None, hessian=None, progress=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Derivative callbacks and native trust controls are independent public inputs."
)]
fn py_trust_region<'py>(
    py: Python<'py>,
    objective: Bound<'py, PyAny>,
    initial_point: RealArray1,
    bounds: &Bound<'py, PyAny>,
    options: Option<&Bound<'py, PyDict>>,
    gradient: Option<Bound<'py, PyAny>>,
    hessian: Option<Bound<'py, PyAny>>,
    progress: Option<Bound<'py, PyAny>>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
) -> PyResult<Bound<'py, PyDict>> {
    let bounds = super::extract_point_bounds(bounds)?;
    let (options, evaluation) = super::constrained::split_evaluation(options)?;
    let options = trust_options(options.as_ref())?;
    let errors = std::rc::Rc::new(RefCell::new(None));
    let mut residuals = constraints
        .as_ref()
        .map(|callable| super::point::PythonConstraints {
            py,
            callable,
            errors: &errors,
            vectorized: false,
        });
    let (mut native_constraints, evaluation) = super::constrained::gradient_constraints(
        residuals.as_mut().map(|residuals| {
            residuals as &mut dyn designopt_point::constrained::ConstraintCallback
        }),
        inequality_tolerances,
        equality_tolerances,
        nonfinite_policy,
        evaluation.as_ref(),
        errors.clone(),
    )?;
    let mut scalar = |point: ArrayView1<'_, f64>| {
        if errors.borrow().is_some() {
            return Err(designopt_core::DesignOptError::Evaluation(
                "Python callback already failed".into(),
            ));
        }
        match objective
            .call1((point.to_owned().into_pyarray(py),))
            .and_then(|value| super::scalars::checked_extract::<f64>(&value))
        {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut derivative = ObjectiveGradient::new(
        |objective: &mut dyn Objective, point: ArrayView1<'_, f64>| {
            let value = super::constrained_callbacks::derivative_request(
                py,
                gradient.as_ref().expect("gradient supplied"),
                objective,
                point,
                &bounds,
                &errors,
            )?;
            match value.extract::<RealArray1>() {
                Ok(value) => Ok(value.0),
                Err(error) => callback_failure(&errors, error),
            }
        },
    );
    let mut second = ObjectiveHessian::new(
        |objective: &mut dyn Objective, point: ArrayView1<'_, f64>| {
            let value = super::constrained_callbacks::derivative_request(
                py,
                hessian.as_ref().expect("Hessian supplied"),
                objective,
                point,
                &bounds,
                &errors,
            )?;
            match value.extract::<RealArray2>() {
                Ok(value) => Ok(value.0),
                Err(error) => callback_failure(&errors, error),
            }
        },
    );
    let mut observer = |record: &TrustRegionIteration| {
        let result = trust_iteration(py, record)
            .and_then(|record| {
                progress
                    .as_ref()
                    .expect("progress supplied")
                    .call1((record,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match result {
            Ok(value) => value,
            Err(error) => {
                let _: designopt_core::Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let derivative = if gradient.is_some() {
        Some(&mut derivative as &mut dyn Gradient)
    } else {
        None
    };
    let second = if hessian.is_some() {
        Some(&mut second as &mut dyn Hessian)
    } else {
        None
    };
    let observer = if progress.is_some() {
        Some(&mut observer as &mut designopt_point::trust_region::TrustRegionProgressCallback<'_>)
    } else {
        None
    };
    let result = match native_constraints.as_mut() {
        Some(native_constraints) => designopt_point::trust_region::trust_region_with_constraints(
            &mut scalar,
            initial_point.as_array(),
            &bounds,
            native_constraints,
            &options,
            &evaluation,
            derivative,
            second,
            observer,
        ),
        None => trust_region(
            &mut scalar,
            initial_point.as_array(),
            &bounds,
            &options,
            derivative,
            second,
            observer,
        ),
    };
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    trust_result(py, &result.map_err(native_error)?)
}

/// Minimize a finite scalar over a finite box with native bounded Nelder-Mead simplex updates.
///
/// Objective receives an owned point and returns a finite real scalar. Options
/// configure initialization, reflection, expansion, contraction, shrink, budgets,
/// and retained simplex/trial diagnostics. Progress observes copied updates and
/// returns a Boolean stop request. Return the best evaluated point, geometric
/// convergence evidence, exact counts, free coordinates, and optional history.
/// Small normalized simplex diameter and objective spread certify geometric
/// contraction only. They do not prove stationarity or global optimality.
/// Optional constraints returns ConstraintResiduals. Tolerance vectors define its nonempty families; omitting both gives 1e-6 on every row.
/// Search comparisons use the raw objective. Each accepted vertex keeps its own observed residuals.
/// Final feasibility reuses that witness without another callback.
#[pyfunction(name = "nelder_mead", signature = (objective, initial_point, bounds, *, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None, options=None, progress=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "Optional physical constraints need separate callback and tolerance controls."
)]
fn py_nelder_mead<'py>(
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
) -> PyResult<Bound<'py, PyDict>> {
    let bounds = super::extract_point_bounds(bounds)?;
    let options = simplex_options(options)?;
    if constraints.is_none() && (inequality_tolerances.is_some() || equality_tolerances.is_some()) {
        return Err(PyValueError::new_err(
            "nonlinear tolerances require a constraints callback",
        ));
    }
    let errors = RefCell::new(None);
    let mut scalar = |point: ArrayView1<'_, f64>| match objective
        .call1((point.to_owned().into_pyarray(py),))
        .and_then(|value| super::scalars::checked_extract::<f64>(&value))
    {
        Ok(value) => Ok(value),
        Err(error) => callback_failure(&errors, error),
    };
    let mut residuals = |point: ArrayView1<'_, f64>| {
        let result = constraints
            .as_ref()
            .expect("constraints supplied")
            .call1((point.to_owned().into_pyarray(py),))
            .and_then(|value| {
                Ok(value
                    .extract::<PyRef<'_, PyConstraintResiduals>>()
                    .map(|values| values.inner.clone())?)
            });
        match result {
            Ok(values) => Ok(values),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let mut native_constraints = if constraints.is_some() {
        Some(super::constrained::apply_nonfinite_policy(
            NonlinearConstraints::with_optional_tolerances(
                &mut residuals,
                inequality_tolerances.map(|array| array.0),
                equality_tolerances.map(|array| array.0),
            )
            .map_err(native_error)?,
            nonfinite_policy,
        )?)
    } else {
        None
    };
    let mut observer = |record: &NelderMeadIteration| {
        let result = simplex_iteration(py, record)
            .and_then(|record| {
                progress
                    .as_ref()
                    .expect("progress supplied")
                    .call1((record,))
            })
            .and_then(|value| super::scalars::checked_extract::<bool>(&value));
        match result {
            Ok(value) => value,
            Err(error) => {
                let _: designopt_core::Result<()> = callback_failure(&errors, error);
                true
            }
        }
    };
    let result = nelder_mead(
        &mut scalar,
        initial_point.as_array(),
        &bounds,
        native_constraints.as_mut(),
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
    simplex_result(py, &result.map_err(native_error)?)
}

/// Register complete native residual, trust-region, and bounded-simplex workflows.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(optimize_least_squares, module)?)?;
    module.add_function(wrap_pyfunction!(py_trust_region, module)?)?;
    module.add_function(wrap_pyfunction!(py_nelder_mead, module)?)?;
    Ok(())
}

/// Read strict native LeastSquaresOptions controls while retaining omitted defaults.
fn least_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<LeastSquaresOptions> {
    let mut options = LeastSquaresOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "max_iterations" => {
                    options.max_iterations = super::scalars::checked_extract(&value)?
                }
                "max_evaluations" => {
                    options.max_evaluations = super::scalars::checked_extract(&value)?
                }
                "gradient_tolerance" => {
                    options.gradient_tolerance = super::scalars::checked_extract(&value)?
                }
                "step_tolerance" => {
                    options.step_tolerance = super::scalars::checked_extract(&value)?
                }
                "jacobian_step" => options.jacobian_step = super::scalars::checked_extract(&value)?,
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
                "rank_tolerance" => {
                    options.rank_tolerance = super::scalars::checked_extract(&value)?
                }
                "retain_history" => {
                    options.retain_history = super::scalars::checked_extract(&value)?
                }
                "retain_derivatives" => {
                    options.retain_derivatives = super::scalars::checked_extract(&value)?
                }
                "history_stride" => {
                    options.history_stride = super::scalars::checked_extract(&value)?
                }
                "history_limit" => options.history_limit = super::scalars::checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown LeastSquaresOptions option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read strict native TrustRegionOptions controls while retaining omitted defaults.
pub(super) fn trust_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<TrustRegionOptions> {
    let mut options = TrustRegionOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "max_iterations" => {
                    options.max_iterations = super::scalars::checked_extract(&value)?
                }
                "max_evaluations" => {
                    options.max_evaluations = super::scalars::checked_extract(&value)?
                }
                "gradient_tolerance" => {
                    options.gradient_tolerance = super::scalars::checked_extract(&value)?
                }
                "gradient_step" => {
                    options.gradient_step =
                        super::optimization_utilities::coordinate_control(&value, "gradient_step")?
                }
                "hessian_step" => {
                    options.hessian_step =
                        super::optimization_utilities::coordinate_control(&value, "hessian_step")?
                }
                "typical_x" => {
                    options.typical_x =
                        super::optimization_utilities::coordinate_control(&value, "typical_x")?
                }
                "gradient_relative_points" => {
                    options.gradient_relative_points =
                        super::optimization_utilities::relative_points(&value)?
                }
                "hessian_relative_points" => {
                    options.hessian_relative_points =
                        super::optimization_utilities::relative_points(&value)?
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
                "initial_radius" => {
                    options.initial_radius = super::scalars::checked_extract(&value)?
                }
                "maximum_radius" => {
                    options.maximum_radius = super::scalars::checked_extract(&value)?
                }
                "minimum_radius" => {
                    options.minimum_radius = super::scalars::checked_extract(&value)?
                }
                "acceptance_threshold" => {
                    options.acceptance_threshold = super::scalars::checked_extract(&value)?
                }
                "cg_tolerance" => options.cg_tolerance = super::scalars::checked_extract(&value)?,
                "retain_history" => {
                    options.retain_history = super::scalars::checked_extract(&value)?
                }
                "retain_derivatives" => {
                    options.retain_derivatives = super::scalars::checked_extract(&value)?
                }
                "history_stride" => {
                    options.history_stride = super::scalars::checked_extract(&value)?
                }
                "history_limit" => options.history_limit = super::scalars::checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown TrustRegionOptions option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read strict native NelderMeadOptions controls while retaining omitted defaults.
pub(super) fn simplex_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<NelderMeadOptions> {
    let mut options = NelderMeadOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match name.as_str() {
                "max_iterations" => {
                    options.max_iterations = super::scalars::checked_extract(&value)?
                }
                "max_evaluations" => {
                    options.max_evaluations = super::scalars::checked_extract(&value)?
                }
                "initial_step" => options.initial_step = super::scalars::checked_extract(&value)?,
                "point_tolerance" => {
                    options.point_tolerance = super::scalars::checked_extract(&value)?
                }
                "objective_tolerance" => {
                    options.objective_tolerance = super::scalars::checked_extract(&value)?
                }
                "reflection" => options.reflection = super::scalars::checked_extract(&value)?,
                "expansion" => options.expansion = super::scalars::checked_extract(&value)?,
                "contraction" => options.contraction = super::scalars::checked_extract(&value)?,
                "shrink" => options.shrink = super::scalars::checked_extract(&value)?,
                "retain_history" => {
                    options.retain_history = super::scalars::checked_extract(&value)?
                }
                "retain_simplex" => {
                    options.retain_simplex = super::scalars::checked_extract(&value)?
                }
                "retain_trials" => options.retain_trials = super::scalars::checked_extract(&value)?,
                "retain_evaluations" => {
                    options.retain_evaluations = super::scalars::checked_extract(&value)?
                }
                "history_stride" => {
                    options.history_stride = super::scalars::checked_extract(&value)?
                }
                "history_limit" => options.history_limit = super::scalars::checked_extract(&value)?,
                _ => {
                    return Err(PyValueError::new_err(format!(
                        "unknown NelderMeadOptions option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Copy every native LeastSquaresTrial field, preserving unavailable evidence and exact counts.
fn least_trial<'py>(py: Python<'py>, value: &LeastSquaresTrial) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", value.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", value.objective_value)?;
    item.set_item("step_size", value.step_size)?;
    Ok(item)
}

/// Copy every native LeastSquaresIteration field, preserving unavailable evidence and exact counts.
fn least_iteration<'py>(
    py: Python<'py>,
    value: &LeastSquaresIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("iteration", value.iteration)?;
    item.set_item(
        "starting_point",
        value.starting_point.to_owned().into_pyarray(py),
    )?;
    item.set_item("point", value.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", value.objective_value)?;
    item.set_item("residuals", value.residuals.to_owned().into_pyarray(py))?;
    item.set_item(
        "jacobian",
        value
            .jacobian
            .as_ref()
            .map(|jacobian| jacobian.to_owned().into_pyarray(py)),
    )?;
    item.set_item("gradient", value.gradient.to_owned().into_pyarray(py))?;
    item.set_item(
        "search_direction",
        value.search_direction.to_owned().into_pyarray(py),
    )?;
    item.set_item("step_size", value.step_size)?;
    item.set_item("step_accepted", value.step_accepted)?;
    item.set_item("descent_fallback", value.descent_fallback)?;
    item.set_item("jacobian_rank", value.jacobian_rank)?;
    item.set_item("damping", value.damping)?;
    item.set_item("next_damping", value.next_damping)?;
    item.set_item("predicted_reduction", value.predicted_reduction)?;
    item.set_item("actual_reduction", value.actual_reduction)?;
    item.set_item("agreement_ratio", value.agreement_ratio)?;
    let trials = PyList::empty(py);
    for record in &value.trials {
        trials.append(least_trial(py, record)?)?;
    }
    item.set_item("trials", trials)?;
    item.set_item(
        "jacobian_record",
        super::point_records::derivative_record(py, value.jacobian_record.as_ref())?,
    )?;
    item.set_item("counts", counts_to_python(py, &value.counts)?)?;
    item.set_item("elapsed_seconds", value.elapsed_seconds)?;
    Ok(item)
}

/// Copy every native LeastSquaresResult field, preserving unavailable evidence and exact counts.
fn least_result<'py>(py: Python<'py>, value: &LeastSquaresResult) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", value.point.to_owned().into_pyarray(py))?;
    item.set_item(
        "final_residuals",
        value
            .final_residuals
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item("objective_value", value.objective_value)?;
    item.set_item(
        "initial_point",
        value.initial_point.to_owned().into_pyarray(py),
    )?;
    item.set_item("initial_objective_value", value.initial_objective_value)?;
    item.set_item("status", value.status.as_str())?;
    item.set_item("solver_status", value.solver_status.as_str())?;
    item.set_item("success", value.success)?;
    item.set_item("feasible", value.feasible)?;
    item.set_item("message", &value.message)?;
    item.set_item("n_iterations", value.n_iterations)?;
    item.set_item("counts", counts_to_python(py, &value.counts)?)?;
    item.set_item("gradient_norm", value.gradient_norm)?;
    item.set_item("jacobian_rank", value.jacobian_rank)?;
    item.set_item("final_damping", value.final_damping)?;
    item.set_item("elapsed_seconds", value.elapsed_seconds)?;
    let history = PyList::empty(py);
    for record in &value.history {
        history.append(least_iteration(py, record)?)?;
    }
    item.set_item("history", history)?;
    Ok(item)
}

/// Copy every native TrustRegionIteration field, preserving unavailable evidence and exact counts.
fn trust_iteration<'py>(
    py: Python<'py>,
    value: &TrustRegionIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("iteration", value.iteration)?;
    item.set_item(
        "starting_point",
        value.starting_point.to_owned().into_pyarray(py),
    )?;
    item.set_item("point", value.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", value.objective_value)?;
    item.set_item(
        "gradient",
        value
            .gradient
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item(
        "hessian",
        value
            .hessian
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item("trial_point", value.trial_point.to_owned().into_pyarray(py))?;
    item.set_item("trial_objective_value", value.trial_objective_value)?;
    item.set_item(
        "search_direction",
        value.search_direction.to_owned().into_pyarray(py),
    )?;
    item.set_item("trust_radius", value.trust_radius)?;
    item.set_item("next_trust_radius", value.next_trust_radius)?;
    item.set_item("predicted_reduction", value.predicted_reduction)?;
    item.set_item("actual_reduction", value.actual_reduction)?;
    item.set_item("reduction_ratio", value.reduction_ratio)?;
    item.set_item("step_accepted", value.step_accepted)?;
    item.set_item("cg_iterations", value.cg_iterations)?;
    item.set_item("cg_stop_reason", value.cg_stop_reason.as_str())?;
    item.set_item("used_cauchy_step", value.used_cauchy_step)?;
    item.set_item("projected_gradient_norm", value.projected_gradient_norm)?;
    item.set_item(
        "gradient_record",
        super::point_records::derivative_record(py, value.gradient_record.as_ref())?,
    )?;
    item.set_item(
        "hessian_record",
        super::point_records::derivative_record(py, value.hessian_record.as_ref())?,
    )?;
    item.set_item("counts", counts_to_python(py, &value.counts)?)?;
    item.set_item("elapsed_seconds", value.elapsed_seconds)?;
    Ok(item)
}

/// Copy every native TrustRegionResult field, preserving unavailable evidence and exact counts.
pub(super) fn trust_result<'py>(
    py: Python<'py>,
    value: &TrustRegionResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", value.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", value.objective_value)?;
    item.set_item(
        "initial_point",
        value.initial_point.to_owned().into_pyarray(py),
    )?;
    item.set_item("initial_objective_value", value.initial_objective_value)?;
    item.set_item("status", value.status.as_str())?;
    item.set_item("solver_status", value.solver_status.as_str())?;
    item.set_item("success", value.success)?;
    item.set_item("feasible", value.feasible)?;
    item.set_item("message", &value.message)?;
    item.set_item("n_iterations", value.n_iterations)?;
    item.set_item("counts", counts_to_python(py, &value.counts)?)?;
    item.set_item("projected_gradient_norm", value.projected_gradient_norm)?;
    item.set_item("constraint_violation", value.constraint_violation)?;
    item.set_item("final_radius", value.final_radius)?;
    item.set_item("elapsed_seconds", value.elapsed_seconds)?;
    let history = PyList::empty(py);
    for record in &value.history {
        history.append(trust_iteration(py, record)?)?;
    }
    item.set_item("history", history)?;
    Ok(item)
}

/// Copy every native NelderMeadTrial field, preserving unavailable evidence and exact counts.
fn simplex_trial<'py>(py: Python<'py>, value: &NelderMeadTrial) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", value.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", value.objective_value)?;
    item.set_item(
        "evaluation",
        super::point_records::optional_evaluation(py, value.evaluation.as_ref())?,
    )?;
    Ok(item)
}

/// Copy every native NelderMeadIteration field, preserving unavailable evidence and exact counts.
fn simplex_iteration<'py>(
    py: Python<'py>,
    value: &NelderMeadIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("iteration", value.iteration)?;
    item.set_item("point", value.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", value.objective_value)?;
    item.set_item(
        "starting_simplex",
        value
            .starting_simplex
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item(
        "simplex",
        value
            .simplex
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item(
        "simplex_objectives",
        value
            .simplex_objectives
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    let trial_evaluations = PyList::empty(py);
    for record in &value.trial_evaluations {
        trial_evaluations.append(simplex_trial(py, record)?)?;
    }
    item.set_item("trial_evaluations", trial_evaluations)?;
    item.set_item(
        "evaluation",
        super::point_records::optional_evaluation(py, value.evaluation.as_ref())?,
    )?;
    item.set_item("operation", value.operation.as_str())?;
    item.set_item("simplex_diameter", value.simplex_diameter)?;
    item.set_item("objective_spread", value.objective_spread)?;
    item.set_item("counts", counts_to_python(py, &value.counts)?)?;
    item.set_item("elapsed_seconds", value.elapsed_seconds)?;
    Ok(item)
}

/// Copy every native NelderMeadResult field, preserving unavailable evidence and exact counts.
pub(super) fn simplex_result<'py>(
    py: Python<'py>,
    value: &NelderMeadResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("point", value.point.to_owned().into_pyarray(py))?;
    item.set_item("objective_value", value.objective_value)?;
    item.set_item(
        "initial_point",
        value.initial_point.to_owned().into_pyarray(py),
    )?;
    item.set_item("initial_objective_value", value.initial_objective_value)?;
    item.set_item(
        "final_constraints",
        value
            .final_constraints
            .as_ref()
            .map(|inner| PyConstraintResiduals {
                inner: inner.clone(),
            }),
    )?;
    item.set_item("status", value.status.as_str())?;
    item.set_item("solver_status", value.solver_status.as_str())?;
    item.set_item("success", value.success)?;
    item.set_item("feasible", value.feasible)?;
    item.set_item("message", &value.message)?;
    item.set_item("constraint_violation", value.constraint_violation)?;
    item.set_item("n_iterations", value.n_iterations)?;
    item.set_item("counts", counts_to_python(py, &value.counts)?)?;
    item.set_item("free_coordinates", &value.free_coordinates)?;
    item.set_item(
        "initial_simplex",
        value
            .initial_simplex
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item(
        "initial_simplex_objectives",
        value
            .initial_simplex_objectives
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    let initial_evaluations = value
        .initial_simplex_evaluations
        .as_ref()
        .map(|records| -> PyResult<_> {
            let output = PyList::empty(py);
            for record in records {
                output.append(super::point_records::objective_evaluation(py, record)?)?;
            }
            Ok(output)
        })
        .transpose()?;
    item.set_item("initial_simplex_evaluations", initial_evaluations)?;
    item.set_item("simplex_diameter", value.simplex_diameter)?;
    item.set_item("objective_spread", value.objective_spread)?;
    item.set_item(
        "simplex",
        value
            .simplex
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item(
        "simplex_objectives",
        value
            .simplex_objectives
            .as_ref()
            .map(|array| array.to_owned().into_pyarray(py)),
    )?;
    item.set_item("elapsed_seconds", value.elapsed_seconds)?;
    let history = PyList::empty(py);
    for record in &value.history {
        history.append(simplex_iteration(py, record)?)?;
    }
    item.set_item("history", history)?;
    Ok(item)
}
