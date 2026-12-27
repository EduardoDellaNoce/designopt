//! Nonlinear least squares, trust-region, and bounded Nelder-Mead local methods.

use super::constrained::PyConstraintResiduals;
use super::point_records;
use super::{RealArray1, RealArray2, callback_failure, counts_to_python, native_error};
use designopt_point::constrained::NonlinearConstraints;
use designopt_point::dogbox::*;
use designopt_point::least_squares::*;
use designopt_point::nelder_mead::*;
use designopt_point::trust_region::*;
use designopt_point::trust_region_reflective::*;
use designopt_point::{
    Gradient, Objective, ObjectiveGradient,
    differentiation::{
        Hessian, HessianVectorDifference, HessianVectorFunction, ObjectiveHessian,
        hessian_vector_product,
    },
};
use ndarray::ArrayView1;
use numpy::IntoPyArray;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::cell::RefCell;

/// Minimize a residual cost with "gauss-newton", "levenberg-marquardt", "dogbox" or "trust-region-reflective".
///
/// The reflective method tests a scaled gradient and keeps free variables strictly inside the bounds.
/// The other methods test a projected gradient. A stationary point can have nonzero residuals.
///
/// Parameters:
/// - `residuals(point)`: receives a copy of a finite point and returns a nonempty finite vector of fixed
///   length.
/// - `jacobian(point)`: returns the finite residual-by-variable matrix. Without it, central differences
///   inside the bounds estimate it. Set `common.first_derivative_stencil` to "two-point" to
///   use one probe per free variable. This costs fewer rows but can lower derivative accuracy.
///   The default is "three-point".
/// - `bounds`: a PointBounds or DesignBox; None allows any finite design.
/// - `options`: the method keys and a `common` dict. In `common`, `loss` selects "linear" (ordinary
///   least squares, the default), "huber", "soft-l1", "cauchy", or "arctan". The positive finite
///   `loss_scale` defaults to 1.0 in residual units. Other keys are `max_iterations` 100, `max_evaluations`
///   None, `gradient_tolerance` 1e-8, `step_tolerance` 1e-12, `jacobian_step` 6.06e-6,
///   `jacobian_relative_points` None, `typical_x` 1.0, `use_relative_step_size` True, `evaluation_batch_size`
///   None, `retain_derivative_records` False, `rank_tolerance` None, `retain_history` and
///   `retain_derivatives` True, `history_stride` 1, and `history_limit` None. "gauss-newton" takes
///   `max_backtracks` 30, `sufficient_decrease_fraction` 1e-4, and `step_contraction_factor` 0.5.
///   "levenberg-marquardt" takes `initial_damping` 1e-3, `minimum_damping` 1e-15, `maximum_damping` 1e15,
///   `damping_increase` 4.0, `damping_decrease` 0.5, and `acceptance_threshold` 1e-4.
///   "dogbox" and "trust-region-reflective" take `initial_radius` 1, `maximum_radius` 100
///   and `acceptance_threshold` 0.1. Both default to `evaluation_batch_size` 1 and require
///   `rank_tolerance` None. The reflective `subproblem` defaults to "exact".
///   "two-dimensional" saves memory but can need more trials and produce a worse fit.
/// - `progress(trial)`: receives a copy of each attempted step record; True requests a stop.
///
/// Returns the point, raw residuals, cost, gradient checks, work counts and optional history.
/// `inlier_count` counts final residuals with magnitude at most `loss_scale`, and `outlier_count`
/// counts the rest. Both are None without an initial observation.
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
    const METHODS: &[&str] = &[
        "gauss-newton",
        "levenberg-marquardt",
        "dogbox",
        "trust-region-reflective",
    ];
    let method = designopt_core::choice!(method, METHODS).ok_or_else(|| {
        PyValueError::new_err(designopt_core::choice_names::unknown_choice(
            "method", method, METHODS,
        ))
    })?;
    let bounds = bounds.map(super::extract_point_bounds).transpose()?;
    let mut gauss = GaussNewtonOptions::default();
    let mut levenberg = LevenbergMarquardtOptions::default();
    let mut rectangular = DogboxOptions::default();
    let mut reflective = TrustRegionReflectiveOptions::default();
    if let Some(dictionary) = options {
        for (key, value) in dictionary {
            let name: String = key.extract()?;
            match (method, name.as_str()) {
                (_, "common") => {
                    let common = match method {
                        "gauss-newton" => &mut gauss.common,
                        "levenberg-marquardt" => &mut levenberg.common,
                        "dogbox" => &mut rectangular.common,
                        "trust-region-reflective" => &mut reflective.common,
                        _ => unreachable!("checked least-squares method"),
                    };
                    least_options(value.cast::<PyDict>()?, common)?;
                }
                ("dogbox", "initial_radius") => {
                    rectangular.initial_radius = super::scalars::checked_extract(&value)?
                }
                ("dogbox", "maximum_radius") => {
                    rectangular.maximum_radius = super::scalars::checked_extract(&value)?
                }
                ("dogbox", "acceptance_threshold") => {
                    rectangular.acceptance_threshold = super::scalars::checked_extract(&value)?
                }
                ("trust-region-reflective", "initial_radius") => {
                    reflective.initial_radius = super::scalars::checked_extract(&value)?
                }
                ("trust-region-reflective", "maximum_radius") => {
                    reflective.maximum_radius = super::scalars::checked_extract(&value)?
                }
                ("trust-region-reflective", "acceptance_threshold") => {
                    reflective.acceptance_threshold = super::scalars::checked_extract(&value)?
                }
                ("trust-region-reflective", "subproblem") => {
                    let name: String = value.extract()?;
                    reflective.subproblem =
                        ReflectiveSubproblem::from_name(&name).ok_or_else(|| {
                            PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                                "subproblem",
                                &name,
                                &ReflectiveSubproblem::ALL.map(ReflectiveSubproblem::as_str),
                            ))
                        })?;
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
    let derivative = if jacobian.is_some() {
        Some(&mut derivative as &mut dyn Jacobian)
    } else {
        None
    };
    macro_rules! run {
        ($solve:ident, $options:ident, $iteration:ty) => {{
            let mut observer = |record: &$iteration| {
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
            let observer = progress
                .as_ref()
                .map(|_| &mut observer as &mut dyn FnMut(&$iteration) -> bool);
            let result = $solve(
                &mut residual,
                initial_point.as_array(),
                bounds.as_ref(),
                &$options,
                derivative,
                observer,
            );
            if let Some(error) = errors.borrow_mut().take() {
                return Err(error);
            }
            least_result(py, &result.map_err(native_error)?)?
        }};
    }
    let item = match method {
        "gauss-newton" => run!(gauss_newton, gauss, LeastSquaresIteration),
        "levenberg-marquardt" => run!(levenberg_marquardt, levenberg, LeastSquaresIteration),
        "dogbox" => run!(dogbox, rectangular, DogboxIteration),
        "trust-region-reflective" => run!(
            trust_region_reflective,
            reflective,
            TrustRegionReflectiveIteration
        ),
        _ => unreachable!("checked least-squares method"),
    };
    item.set_item("method", method)?;
    Ok(item)
}

pub(super) fn product_difference(field: &str, name: &str) -> PyResult<HessianVectorDifference> {
    HessianVectorDifference::from_name(name).ok_or_else(|| {
        PyValueError::new_err(designopt_core::choice_names::unknown_choice(
            field,
            name,
            &HessianVectorDifference::ALL.map(HessianVectorDifference::as_str),
        ))
    })
}

pub(super) fn call_product(
    py: Python<'_>,
    callback: &Bound<'_, PyAny>,
    x: ArrayView1<'_, f64>,
    v: ArrayView1<'_, f64>,
    errors: &RefCell<Option<PyErr>>,
) -> designopt_core::Result<ndarray::Array1<f64>> {
    match callback
        .call1((x.to_owned().into_pyarray(py), v.to_owned().into_pyarray(py)))
        .and_then(|value| value.extract::<RealArray1>())
    {
        Ok(value) => Ok(value.0),
        Err(error) => callback_failure(errors, error),
    }
}

/// Apply a Hessian to a finite vector without forming the matrix.
///
/// Supply matching vectors and either `hessian_vector_function(point, vector)` or
/// `gradient(point)`. Each callback returns one finite entry per variable.
/// A known `gradient_at_point` saves one call in a one-sided difference.
/// A central difference uses two opposite probes when both fit in `bounds`.
/// An unusable stencil requires the analytic callback.
#[pyfunction(name = "hessian_vector_product", signature = (point, vector, *, hessian_vector_function=None, gradient=None, gradient_at_point=None, bounds=None, difference="one-sided"))]
#[allow(clippy::too_many_arguments)]
fn py_hessian_vector_product<'py>(
    py: Python<'py>,
    point: RealArray1,
    vector: RealArray1,
    hessian_vector_function: Option<Bound<'py, PyAny>>,
    gradient: Option<Bound<'py, PyAny>>,
    gradient_at_point: Option<RealArray1>,
    bounds: Option<&Bound<'py, PyAny>>,
    difference: &str,
) -> PyResult<Bound<'py, numpy::PyArray1<f64>>> {
    let domain = bounds.map(super::extract_point_bounds).transpose()?;
    for (name, callback) in [
        ("hessian_vector_function", &hessian_vector_function),
        ("gradient", &gradient),
    ] {
        if callback.as_ref().is_some_and(|f| !f.is_callable()) {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "{name} must be callable"
            )));
        }
    }
    let errors = RefCell::new(None);
    let mut apply = |x: ArrayView1<'_, f64>, v: ArrayView1<'_, f64>| {
        call_product(
            py,
            hessian_vector_function.as_ref().expect("supplied product"),
            x,
            v,
            &errors,
        )
    };
    let mut probe = |x: ArrayView1<'_, f64>| match gradient
        .as_ref()
        .expect("supplied gradient")
        .call1((x.to_owned().into_pyarray(py),))
        .and_then(|value| value.extract::<RealArray1>())
    {
        Ok(value) => Ok(value.0),
        Err(error) => callback_failure(&errors, error),
    };
    let result = hessian_vector_product(
        point.as_array(),
        vector.as_array(),
        hessian_vector_function
            .as_ref()
            .map(|_| &mut apply as &mut HessianVectorFunction<'_>),
        gradient.as_ref().map(|_| &mut probe as &mut dyn Gradient),
        gradient_at_point.as_ref().map(RealArray1::as_array),
        domain.as_ref(),
        product_difference("difference", difference)?,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    Ok(result.map_err(native_error)?.into_pyarray(py))
}

/// Minimize `objective` inside `bounds` (a PointBounds or DesignBox) with a trust-region method.
///
/// Each trial approximately minimizes a quadratic model within a Euclidean ball.
/// Only verified projected stationarity establishes local first-order convergence.
///
/// Parameters:
/// - `objective(point)`: receives a copy of a point and returns a finite real value.
/// - `gradient`, `hessian`: return a finite array of matching shape, or a generator that yields points inside
///   the bounds, receives each counted objective value, and returns the array. Without them, finite
///   differences inside the bounds estimate the derivatives.
/// - `hessian_vector_function(point, vector)`: returns the product of the scalar Hessian
///   and a vector. It conflicts with `hessian`. Without it, `hessian_vector_difference` in
///   `options` can select "one-sided" or "central" probes of `gradient`. The default None
///   keeps the dense Hessian. Matrix-free trials store no Hessian matrix.
/// - `options["hessian"]`: "exact" uses callbacks or differences by default. "sr1" and "bfgs"
///   use gradients from accepted and rejected trials to update a dense model. They exclude
///   Hessian and product callbacks. Records include `hessian_update_skipped` and, with
///   retained derivatives, `hessian_inertia` (positive, negative and zero eigenvalue counts).
/// - `options`: `max_iterations` 100, `max_evaluations` None (it counts objective and constraint rows),
///   `gradient_tolerance` 1e-6, `gradient_step` 6.06e-6, `hessian_step` 1e-4, `typical_x` 1.0,
///   `gradient_relative_points` and `hessian_relative_points` None, `hessian_differences`
///   "objective-four-probe" ("objective-two-probe" or "gradient-differences"; see the native
///   `HessianDifferences`), `use_relative_step_size` True,
///   `evaluation_batch_size` None, `retain_derivative_records` False, `initial_radius` 1.0,
///   `maximum_radius` 100.0, `minimum_radius` 1e-12, `acceptance_threshold` 0.1, `cg_tolerance` 0.1,
///   `retain_history` and `retain_derivatives` True, `history_stride` 1, `history_limit` None, and
///   `evaluation` (the merit, see `constraints`).
/// - `options["subproblem"]`: "steihaug-cg" (default) truncates conjugate gradients.
///   "dogleg" requires a dense model. A failed Cholesky factorization selects the Cauchy
///   step and sets `subproblem_fallback`. "more-sorensen" solves a dense ball model and checks
///   the final step with `ball_optimal`. "gltr" solves a sequence of reduced Lanczos models.
///   Its `subspace_converged` flag applies to the reduced model before box truncation.
///   `gltr_tolerance` defaults to 1e-6 and must lie strictly between zero and one.
/// - `progress(trial)`: receives each completed trial. True requests a stop. A denied
///   quasi-Newton gradient keeps the trial in history but skips this callback.
/// - `constraints`: returns ConstraintResiduals. The method then minimizes the merit of
///   `options["evaluation"]` (the default merit is the objective) and qualifies the returned design with the
///   residuals and the optional tolerances; `objective_value` and the records report the merit.
///
/// Returns a dict with the point, the optional projected stationarity, the counts, the final radius, and the
/// history. Raises `ValueError` for tolerances or `evaluation` without `constraints`.
#[pyfunction(name = "trust_region", signature = (objective, initial_point, bounds, *, options=None, gradient=None, hessian=None, hessian_vector_function=None, progress=None, constraints=None, nonfinite_policy="error", inequality_tolerances=None, equality_tolerances=None))]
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
    hessian_vector_function: Option<Bound<'py, PyAny>>,
    progress: Option<Bound<'py, PyAny>>,
    constraints: Option<Bound<'py, PyAny>>,
    nonfinite_policy: &str,
    inequality_tolerances: Option<RealArray1>,
    equality_tolerances: Option<RealArray1>,
) -> PyResult<Bound<'py, PyDict>> {
    let bounds = super::extract_point_bounds(bounds)?;
    let (options, evaluation) = super::constrained::split_evaluation(options)?;
    let options = trust_options(options.as_ref())?;
    if hessian_vector_function
        .as_ref()
        .is_some_and(|f| !f.is_callable())
    {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "hessian_vector_function must be callable",
        ));
    }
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
    let mut apply = |x: ArrayView1<'_, f64>, v: ArrayView1<'_, f64>| {
        call_product(
            py,
            hessian_vector_function.as_ref().expect("supplied product"),
            x,
            v,
            &errors,
        )
    };
    let product = hessian_vector_function
        .as_ref()
        .map(|_| &mut apply as &mut HessianVectorFunction<'_>);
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
            product,
            observer,
        ),
        None => trust_region(
            &mut scalar,
            initial_point.as_array(),
            &bounds,
            &options,
            derivative,
            second,
            product,
            observer,
        ),
    };
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    trust_result(py, &result.map_err(native_error)?)
}

/// Minimize `objective` inside a finite box with the bounded Nelder-Mead simplex method.
///
/// A small normalized simplex diameter and a small objective spread show that the simplex contracted. They
/// do not prove stationarity or global optimality.
///
/// Parameters:
/// - `objective(point)`: receives a copy of a point and returns a finite real value.
/// - `options`: `max_iterations` 500, `max_evaluations` 10000, `initial_step` 0.05, `point_tolerance` 1e-7,
///   `objective_tolerance` 1e-10, `reflection` 1.0, `expansion` 2.0, `contraction` 0.5, `shrink` 0.5,
///   `rank_check_interval` 1, `defer_constraint_witness` False,
///   `retain_history`, `retain_simplex`, and `retain_trials` True, `retain_evaluations` False,
///   `history_stride` 1, and `history_limit` None. A larger positive rank check interval saves work
///   but can delay a rebuild and change the search path.
/// - `progress(update)`: receives a copy of each update; True requests a stop.
/// - `constraints`: returns ConstraintResiduals. The tolerance vectors set the nonempty residual families;
///   when both are omitted, every row has the tolerance 1e-6. The search compares raw objective values.
///   By default each vertex keeps its own residuals. Deferral reserves one row for the returned vertex
///   and skips trial constraints. This can change budget stops and the verdict of a stateful callback.
///
/// Returns a dict with the best evaluated point, the contraction checks, the counts, the free coordinates,
/// and the optional history. Raises `ValueError` for tolerances without `constraints`.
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

/// Register the least squares, trust-region, and Nelder-Mead bindings.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(optimize_least_squares, module)?)?;
    module.add_function(wrap_pyfunction!(py_trust_region, module)?)?;
    module.add_function(wrap_pyfunction!(py_hessian_vector_product, module)?)?;
    module.add_function(wrap_pyfunction!(py_nelder_mead, module)?)?;
    Ok(())
}

/// Read the `common` least squares options over the defaults; an unknown key raises `ValueError`.
fn least_options(
    dictionary: &Bound<'_, PyDict>,
    options: &mut LeastSquaresOptions,
) -> PyResult<()> {
    for (key, value) in dictionary {
        let name: String = key.extract()?;
        match name.as_str() {
            "loss" => {
                let name: String = value.extract()?;
                options.loss = LeastSquaresLoss::from_name(&name).ok_or_else(|| {
                    PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                        "loss",
                        &name,
                        &LeastSquaresLoss::ALL.map(LeastSquaresLoss::as_str),
                    ))
                })?;
            }
            "loss_scale" => options.loss_scale = super::scalars::checked_extract(&value)?,
            "max_iterations" => options.max_iterations = super::scalars::checked_extract(&value)?,
            "max_evaluations" => options.max_evaluations = super::scalars::checked_extract(&value)?,
            "gradient_tolerance" => {
                options.gradient_tolerance = super::scalars::checked_extract(&value)?
            }
            "step_tolerance" => options.step_tolerance = super::scalars::checked_extract(&value)?,
            "jacobian_step" => options.jacobian_step = super::scalars::checked_extract(&value)?,
            "first_derivative_stencil" => {
                options.jacobian_stencil =
                    super::truncated_newton::first_derivative_stencil(&value)?;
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
            "rank_tolerance" => options.rank_tolerance = super::scalars::checked_extract(&value)?,
            "retain_history" => options.retain_history = super::scalars::checked_extract(&value)?,
            "retain_derivatives" => {
                options.retain_derivatives = super::scalars::checked_extract(&value)?
            }
            "history_stride" => options.history_stride = super::scalars::checked_extract(&value)?,
            "history_limit" => options.history_limit = super::scalars::checked_extract(&value)?,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown LeastSquaresOptions option: {name}"
                )));
            }
        }
    }
    Ok(())
}

/// Read the trust-region options over the defaults; an unknown key raises `ValueError`.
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
                "hessian_differences" => {
                    options.hessian_differences =
                        super::optimization_utilities::hessian_differences(&value)?
                }
                "hessian" => {
                    let name = value.extract::<String>()?;
                    options.hessian = TrustRegionHessian::from_name(&name).ok_or_else(|| {
                        PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                            "hessian",
                            &name,
                            &TrustRegionHessian::ALL.map(TrustRegionHessian::as_str),
                        ))
                    })?;
                }
                "hessian_vector_difference" => {
                    options.hessian_vector_difference = value
                        .extract::<Option<String>>()?
                        .as_deref()
                        .map(|name| product_difference("hessian_vector_difference", name))
                        .transpose()?;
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
                "subproblem" => {
                    let name = value.extract::<String>()?;
                    options.subproblem =
                        TrustRegionSubproblem::from_name(&name).ok_or_else(|| {
                            PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                                "subproblem",
                                &name,
                                &TrustRegionSubproblem::ALL.map(TrustRegionSubproblem::as_str),
                            ))
                        })?;
                }
                "cg_tolerance" => options.cg_tolerance = super::scalars::checked_extract(&value)?,
                "gltr_tolerance" => {
                    options.gltr_tolerance = super::scalars::checked_extract(&value)?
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
                        "unknown TrustRegionOptions option: {name}"
                    )));
                }
            }
        }
    }
    Ok(options)
}

/// Read the Nelder-Mead options over the defaults; an unknown key raises `ValueError`.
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
                "rank_check_interval" => {
                    options.rank_check_interval = super::scalars::checked_extract(&value)?
                }
                "defer_constraint_witness" => {
                    options.defer_constraint_witness = super::scalars::checked_extract(&value)?
                }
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

/// Copy a least squares iteration record; an unavailable value stays None.
fn least_iteration<'py, I: serde::Serialize>(
    py: Python<'py>,
    value: &I,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, value, &[])?;
    point_records::move_before(item, &["jacobian_record"], "counts")
}

/// Copy a least squares result; an unavailable value stays None.
fn least_result<'py, I: serde::Serialize>(
    py: Python<'py>,
    value: &LeastSquaresResult<I>,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::with_history(py, value, &value.history, least_iteration)?;
    point_records::move_before(item, &["success"], "feasible")
}

/// Copy a trust-region iteration record; an unavailable value stays None.
fn trust_iteration<'py>(
    py: Python<'py>,
    value: &TrustRegionIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, value, &["hessian_inertia"])?;
    item.set_item("hessian_inertia", value.hessian_inertia)?;
    point_records::move_before(item, &["gradient_record", "hessian_record"], "counts")
}

/// Copy a trust-region result; an unavailable value stays None.
pub(super) fn trust_result<'py>(
    py: Python<'py>,
    value: &TrustRegionResult,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::with_history(py, value, &value.history, trust_iteration)?;
    point_records::move_before(item, &["constraint_violation"], "final_radius")
}

/// Copy a Nelder-Mead trial record; an unavailable value stays None.
fn simplex_trial<'py>(py: Python<'py>, value: &NelderMeadTrial) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, value, &["evaluation"])?;
    item.set_item(
        "evaluation",
        point_records::optional_evaluation(py, value.evaluation.as_ref())?,
    )?;
    Ok(item)
}

/// Copy a Nelder-Mead iteration record; an unavailable value stays None.
fn simplex_iteration<'py>(
    py: Python<'py>,
    value: &NelderMeadIteration,
) -> PyResult<Bound<'py, PyDict>> {
    let item = point_records::record(py, value, &["evaluation", "trial_evaluations"])?;
    let trial_evaluations = PyList::empty(py);
    for record in &value.trial_evaluations {
        trial_evaluations.append(simplex_trial(py, record)?)?;
    }
    item.set_item("trial_evaluations", trial_evaluations)?;
    item.set_item(
        "evaluation",
        point_records::optional_evaluation(py, value.evaluation.as_ref())?,
    )?;
    point_records::move_before(item, &["evaluation"], "operation")
}

/// Copy a Nelder-Mead result; an unavailable value stays None.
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
