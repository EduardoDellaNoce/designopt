//! Shared NumPy conversion and error mapping, the core box, evaluation, sampling, and scoring bindings, and
//! the module registry.

use designopt_core::{
    BadScorePolicy, DeficitScoringPolicy, DesignBox, DesignEvaluation, DesignOptError,
    GoodScorePolicy, sample_box, score_deficits_with_policy,
};
use ndarray::{Array, Array1, Array2, ArrayView, Dimension, Ix1, Ix2, IxDyn};
use numpy::{
    AllowTypeChange, IntoPyArray, PyArray, PyArray1, PyArray2, PyArrayLike, PyArrayMethods,
};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::cell::RefCell;

mod acquisition;
mod ant_colony;
mod artificial_bee_colony;
mod auxiliary_integration;
mod basin_hopping;
mod batch;
mod bayesian;
mod bayesian_learning;
mod benchmarks;
mod boundary_band;
mod branch_and_bound;
mod broyden;
mod callback_surrogate;
mod classifier;
mod classifier_learning;
mod component_strategies;
mod components;
mod conic;
mod constrained;
mod constrained_callbacks;
mod controlled_random_search;
mod conversion;
mod core_evaluation;
mod core_regions;
mod core_sampling;
mod decomposition_evolution;
mod distance;
mod dividing_rectangles;
mod dynamic_regions;
mod equations;
mod esch;
mod estimator_adapter;
mod evaluators;
mod factorization;
mod family;
mod family_execution;
mod filters;
mod functional_mapping;
mod gaussian_optimizer;
mod geometry;
mod goal_attainment;
mod gradient;
mod hypervolume_evolution;
mod implicit_filtering;
mod integer_search;
mod interpolation;
mod intervals;
mod learning;
mod learning_workflow;
mod line_search;
mod linear_least_squares;
mod local_methods;
mod local_run;
mod mapping;
mod mapping_facades;
mod mapping_learning;
mod measure_helpers;
mod model_selection;
mod multiobjective;
mod multiobjective_bayesian_optimization;
mod multistart;
mod natural_evolution_strategy;
mod normal_boundary_intersection;
mod numerics;
mod optimization_utilities;
mod pattern;
mod pattern_constraints;
mod plotting;
mod plotting_animation;
mod plotting_batch;
mod plotting_bayesian;
mod plotting_landscape;
mod plotting_palettes;
mod plotting_point_results;
mod plotting_population;
mod plotting_progress;
mod plotting_scene;
mod plotting_sso;
mod plotting_surrogate;
mod point;
mod point_bounds;
mod point_hull;
mod point_records;
mod population;
mod population_domain;
mod population_extra;
mod population_operators;
mod powell_conjugate_directions;
mod programming;
mod programming_callbacks;
mod proximal_gradient;
mod regions;
mod sampling;
mod scalarization;
mod scalarized_pareto_front;
mod scalars;
mod scheduled_selectors;
mod scientific_io;
mod sequential_model;
mod simplicial_homology_global_optimization;
mod simulated_annealing;
mod spectral_projected_gradient;
mod sso;
mod stencil;
mod stochastic_gradient;
mod stochastic_ranking_evolution_strategy;
mod stogo;
mod strength_pareto_evolution;
mod subplex;
mod successive_halving;
mod surrogate;
mod surrogate_optimal_sampling;
mod surrogate_sampling;
mod surrogate_validation;
mod truncated_newton;
mod truss;
mod truss_batches;
mod workflow;
mod xray;
mod xray_jobs;
mod xray_session;

pub(crate) use point_bounds::{PyPointBounds, extract_point_bounds};

/// Own a real numeric Python array after float64 conversion and dimension checks.
struct RealArray<D: Dimension>(Array<f64, D>);

type RealArray1 = RealArray<Ix1>;
type RealArray2 = RealArray<Ix2>;
type RealArrayDyn = RealArray<IxDyn>;

/// Own checked Boolean labels without treating nonzero numbers or NaN as feasibility evidence.
struct BooleanArray1(Array1<bool>);

impl<'a, 'py> FromPyObject<'a, 'py> for BooleanArray1 {
    type Error = PyErr;

    /// Copy one-dimensional Boolean values from a sequence or NumPy array; other data types raise `TypeError`.
    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(array) = value.cast_exact::<PyArray1<bool>>() {
            return Ok(Self(array.readonly().as_array().to_owned()));
        }
        let numpy = PyModule::import(value.py(), "numpy")?;
        let raw = numpy.call_method1("asarray", (value,))?;
        let kind: String = raw.getattr("dtype")?.getattr("kind")?.extract()?;
        if kind != "b" {
            return Err(PyTypeError::new_err(
                "expected Boolean labels; numeric values and NaN are not labels",
            ));
        }
        let array: PyArrayLike<'py, bool, Ix1, AllowTypeChange> = raw.extract()?;
        Ok(Self(array.as_array().to_owned()))
    }
}

impl<'a, 'py, D: Dimension + 'py> FromPyObject<'a, 'py> for RealArray<D> {
    type Error = PyErr;

    /// Copy a real numeric array as float64 with the requested dimension.
    ///
    /// Boolean, integer, and float data convert. Complex, string, and object data and Boolean scalars
    /// raise `TypeError`, so that conversion cannot discard information.
    fn extract(value: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Ok(array) = value.cast_exact::<PyArray<f64, D>>() {
            return Ok(Self(array.readonly().as_array().to_owned()));
        }
        let numpy = PyModule::import(value.py(), "numpy")?;
        let raw = numpy.call_method1("asarray", (value,))?;
        let kind: String = raw.getattr("dtype")?.getattr("kind")?.extract()?;
        let dimensions: usize = raw.getattr("ndim")?.extract()?;
        if dimensions == 0 && kind == "b" {
            return Err(PyTypeError::new_err(
                "Boolean scalar controls are unsupported; Boolean arrays remain valid numeric arrays",
            ));
        }
        if !matches!(kind.as_str(), "b" | "i" | "u" | "f") {
            return Err(PyTypeError::new_err(
                "expected a real numeric array; complex, string, and object values are unsupported",
            ));
        }
        let array: PyArrayLike<'py, f64, D, AllowTypeChange> = raw.extract()?;
        Ok(Self(array.as_array().to_owned()))
    }
}

impl<D: Dimension> RealArray<D> {
    /// Borrow the owned float64 array for one checked native call.
    fn as_array(&self) -> ArrayView<'_, f64, D> {
        self.0.view()
    }
}

/// Convert an optional real scalar or one-dimensional option to an owned vector.
fn scalar_or_vector(array: Option<RealArrayDyn>, name: &str) -> PyResult<Option<Array1<f64>>> {
    array
        .map(|array| {
            if array.0.ndim() <= 1 {
                Ok(Array1::from_iter(array.0.iter().copied()))
            } else {
                Err(PyValueError::new_err(format!(
                    "{name} must be a scalar or one-dimensional array"
                )))
            }
        })
        .transpose()
}

/// Retain the original Python exception and return a native callback failure.
fn callback_failure<T>(errors: &RefCell<Option<PyErr>>, error: PyErr) -> designopt_core::Result<T> {
    if errors.borrow().is_none() {
        *errors.borrow_mut() = Some(error);
    }
    Err(DesignOptError::Evaluation(
        "Python callback raised an exception".into(),
    ))
}

/// Copy every native work counter without deriving counts from retained histories.
fn counts_to_python<'py>(
    py: Python<'py>,
    counts: &designopt_point::EvaluationCounts,
) -> PyResult<Bound<'py, PyDict>> {
    let dictionary = PyDict::new(py);
    for (name, count) in counts.named_counts() {
        dictionary.set_item(name, count)?;
    }
    Ok(dictionary)
}

/// Convert native input, arithmetic, callback, and I/O failures to Python errors.
fn native_error(error: DesignOptError) -> PyErr {
    match error {
        DesignOptError::InvalidInput(message) => PyValueError::new_err(message),
        DesignOptError::Numerical(message) => PyRuntimeError::new_err(message),
        DesignOptError::Evaluation(message) => PyRuntimeError::new_err(message),
        DesignOptError::Io(message) => PyOSError::new_err(message),
    }
}

/// A closed, finite box with one lower and upper bound per coordinate.
///
/// Bounds are copied from one-dimensional real arrays. Fixed coordinates are
/// valid. Empty, nonfinite, reversed, and mismatched bounds raise ValueError.
#[pyclass(name = "DesignBox", frozen, module = "designoptrs")]
pub(crate) struct PyDesignBox {
    inner: DesignBox,
}

#[pymethods]
impl PyDesignBox {
    /// Copy finite ordered bounds into a checked native box.
    #[new]
    fn new(lower: RealArray1, upper: RealArray1) -> PyResult<Self> {
        Ok(Self {
            inner: DesignBox::new(lower.as_array().to_owned(), upper.as_array().to_owned())
                .map_err(native_error)?,
        })
    }

    /// Return a copy of the finite lower bounds, with shape (dimension,).
    #[getter]
    fn lower<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.lower().to_owned().into_pyarray(py)
    }

    /// Return a copy of the finite upper bounds, with shape (dimension,).
    #[getter]
    fn upper<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.upper().to_owned().into_pyarray(py)
    }

    /// Return the nonzero number of coordinates.
    #[getter]
    fn dimension(&self) -> usize {
        self.inner.dimension()
    }

    /// Return upper minus lower for each coordinate as a new array.
    #[getter]
    fn lengths<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.lengths().into_pyarray(py)
    }

    /// Return the product of coordinate lengths; the product can overflow to infinity.
    #[getter]
    fn volume(&self) -> f64 {
        self.inner.volume()
    }

    /// Return one inclusive membership label per row of a sample matrix.
    fn contains<'py>(
        &self,
        py: Python<'py>,
        samples: RealArray2,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        Ok(self
            .inner
            .contains(samples.as_array())
            .map_err(native_error)?
            .into_pyarray(py))
    }

    /// Map finite unit-coordinate rows in `[0,1]` to physical coordinates, preserving exact fixed values.
    fn interpolate<'py>(
        &self,
        py: Python<'py>,
        unit_samples: RealArray2,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self
            .inner
            .interpolate(unit_samples.as_array())
            .map_err(native_error)?
            .into_pyarray(py))
    }

    /// Map finite physical rows to unit coordinates; mismatched fixed coordinates return positive infinity.
    fn unit_coordinates<'py>(
        &self,
        py: Python<'py>,
        samples: RealArray2,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self
            .inner
            .unit_coordinates(samples.as_array())
            .map_err(native_error)?
            .into_pyarray(py))
    }

    /// Return inclusive membership and largest signed face violation for each finite sample row.
    ///
    /// Nonfixed face violations use dimensionless coordinates; fixed faces use absolute differences.
    #[allow(
        clippy::type_complexity,
        reason = "Python returns aligned label and score arrays."
    )]
    fn classify<'py>(
        &self,
        py: Python<'py>,
        samples: RealArray2,
    ) -> PyResult<(Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<f64>>)> {
        let (labels, scores) = self
            .inner
            .classify(samples.as_array())
            .map_err(native_error)?;
        Ok((labels.into_pyarray(py), scores.into_pyarray(py)))
    }

    /// Return a copied two-row bound matrix, with lower endpoints first and upper endpoints second.
    fn as_array<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.as_array().into_pyarray(py)
    }

    /// Return a new box with each face moved outward by `rate` times the `domain` width, clipped to `domain`.
    ///
    /// `rate` must be finite and nonnegative, and `domain` must have the same dimension; otherwise
    /// `ValueError` is raised.
    fn grow(
        &self,
        domain: &PyDesignBox,
        #[pyo3(from_py_with = scalars::checked_extract)] rate: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: self.inner.grow(&domain.inner, rate).map_err(native_error)?,
        })
    }
}

/// Signed deficits for a batch of designs, with one design per matrix row.
///
/// Nonpositive deficits satisfy requirements. Positive infinity violates them.
/// Negative infinity marks inactive requirements. NaN is invalid. A missing
/// physical group has zero columns and preserves the performance row count.
#[pyclass(name = "DesignEvaluation", frozen, module = "designoptrs")]
pub(crate) struct PyDesignEvaluation {
    inner: DesignEvaluation,
}

/// One Python object that an evaluator attaches to a batch evaluation as native evaluation metadata.
///
/// The native solver shares the handle; it does not copy or interpret the object. A `Py<PyAny>` handle
/// is `Send + Sync`, so it meets the bound of `EvaluationMetadata` and comes back to Python by identity.
struct PythonMetadata(Py<PyAny>);

/// Return the Python form of native evaluation metadata, or None.
///
/// - A Python object that a Python evaluator attached comes back shared, not copied.
/// - Multi-fidelity metadata becomes a new dictionary `{is_uncertain, low_fidelity_evaluation_metadata,
///   high_fidelity_evaluation_metadata}`; the member metadata convert by the same rule.
/// - Compensation metadata becomes its diagnostics record, as `NativeEvaluator.diagnostics` returns it.
/// - No metadata, and metadata of another native type, become None.
fn metadata_to_python(
    py: Python<'_>,
    metadata: Option<&designopt_core::EvaluationMetadata>,
) -> PyResult<Option<Py<PyAny>>> {
    let Some(metadata) = metadata else {
        return Ok(None);
    };
    if let Some(value) = metadata.downcast_ref::<PythonMetadata>() {
        return Ok(Some(value.0.clone_ref(py)));
    }
    if let Some(record) =
        metadata.downcast_ref::<designopt_sso::evaluation::MultiFidelityEvaluationMetadata>()
    {
        let output = PyDict::new(py);
        output.set_item(
            "is_uncertain",
            record.is_uncertain.to_owned().into_pyarray(py),
        )?;
        output.set_item(
            "low_fidelity_evaluation_metadata",
            metadata_to_python(py, record.low_fidelity_evaluation_metadata.as_ref())?,
        )?;
        output.set_item(
            "high_fidelity_evaluation_metadata",
            metadata_to_python(py, record.high_fidelity_evaluation_metadata.as_ref())?,
        )?;
        return Ok(Some(output.into_any().unbind()));
    }
    if let Some(diagnostics) =
        metadata.downcast_ref::<designopt_sso::evaluation::CompensationDiagnostics>()
    {
        return evaluators::compensation_diagnostics(py, diagnostics).map(Some);
    }
    Ok(None)
}

#[pymethods]
impl PyDesignEvaluation {
    /// Copy two row-aligned deficit matrices into a checked evaluation record.
    ///
    /// Parameters: `performance_deficit` and `physical_feasibility_deficit` are float arrays with shape
    /// (n_samples, n_requirements); None for the physical group gives zero columns. `metadata` is one optional
    /// Python object of the evaluator call. The solvers keep it shared and report it in `evaluation_metadata`
    /// when `save_evaluation_metadata` is true. Raises `ValueError` for NaN deficits or a row-count mismatch.
    #[new]
    #[pyo3(signature = (performance_deficit, physical_feasibility_deficit=None, *, metadata=None))]
    fn new(
        performance_deficit: RealArray2,
        physical_feasibility_deficit: Option<RealArray2>,
        metadata: Option<Py<PyAny>>,
    ) -> PyResult<Self> {
        let performance = performance_deficit.0;
        let physical = physical_feasibility_deficit
            .map(|array| array.0)
            .unwrap_or_else(|| Array2::zeros((performance.nrows(), 0)));
        Ok(Self {
            inner: DesignEvaluation::new(performance, physical)
                .map_err(native_error)?
                .with_metadata(
                    metadata.map(|value| {
                        designopt_core::EvaluationMetadata::new(PythonMetadata(value))
                    }),
                ),
        })
    }

    /// Return the metadata of the evaluation, or None when the evaluation carries none.
    ///
    /// The metadata is the attached Python object, or the record of a multi-fidelity or compensation
    /// evaluator.
    #[getter]
    fn metadata(&self, py: Python<'_>) -> PyResult<Option<Py<PyAny>>> {
        metadata_to_python(py, self.inner.metadata())
    }

    /// Return a copy of the sample-by-requirement performance deficits.
    #[getter]
    fn performance_deficit<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.performance_deficit().to_owned().into_pyarray(py)
    }

    /// Return a copy of the sample-by-requirement physical feasibility deficits.
    #[getter]
    fn physical_feasibility_deficit<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner
            .physical_feasibility_deficit()
            .to_owned()
            .into_pyarray(py)
    }

    /// Return the number of evaluated sample rows, including an empty batch.
    #[getter]
    fn n_samples(&self) -> usize {
        self.inner.n_samples()
    }
}

/// Draw count uniform samples from a finite box with an independent seeded stream.
///
/// Return a (count, dimension) float64 array. Fixed coordinates stay fixed.
/// The seed does not modify Python or NumPy global random state.
/// The sampling runs without the GIL, so other Python threads can run meanwhile.
#[pyfunction(name = "sample_box", signature = (bounds, count, *, seed=0))]
fn py_sample_box<'py>(
    py: Python<'py>,
    bounds: &PyDesignBox,
    #[pyo3(from_py_with = scalars::checked_extract)] count: usize,
    #[pyo3(from_py_with = scalars::checked_extract)] seed: u64,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let samples = py.detach(|| sample_box(&bounds.inner, count, &mut rng));
    Ok(samples.map_err(native_error)?.into_pyarray(py))
}

/// Label and score a sample-by-requirement signed deficit matrix.
///
/// Return (feasible, score), each with one entry per sample. `weights` is None, a positive finite
/// scalar, or one positive finite value per requirement. `good_policy` scores rows without a positive
/// deficit: "geometric-mean" (negative geometric mean of the margins) or "worst-case" (largest margin
/// divided by its weight). `bad_policy` scores the other rows: "euclidean-norm" (norm of the weighted
/// positive deficits) or "worst-case" (largest weighted positive deficit). Empty or all-inactive rows are
/// feasible and score -1. Raises `ValueError` for NaN deficits, invalid weights, or an unknown policy name.
/// The scoring runs without the GIL, so other Python threads can run meanwhile.
#[pyfunction(name = "score_deficits", signature = (deficits, weights=None, *, good_policy="geometric-mean", bad_policy="euclidean-norm"))]
#[allow(
    clippy::type_complexity,
    reason = "The explicit tuple documents the two NumPy outputs at the Python boundary."
)]
fn py_score_deficits<'py>(
    py: Python<'py>,
    deficits: RealArray2,
    weights: Option<RealArrayDyn>,
    good_policy: &str,
    bad_policy: &str,
) -> PyResult<(Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<f64>>)> {
    let weights = scalar_or_vector(weights, "weights")?;
    let weight_view = weights.as_ref().map(|array| array.view());
    let policy = DeficitScoringPolicy {
        good: {
            let choice = good_policy;
            GoodScorePolicy::from_name(choice).ok_or_else(|| {
                PyValueError::new_err("good_policy must be geometric-mean or worst-case")
            })?
        },
        bad: {
            let choice = bad_policy;
            BadScorePolicy::from_name(choice).ok_or_else(|| {
                PyValueError::new_err("bad_policy must be euclidean-norm or worst-case")
            })?
        },
    };
    let (labels, scores) = py
        .detach(|| score_deficits_with_policy(deficits.as_array(), weight_view, &policy))
        .map_err(native_error)?;
    Ok((labels.into_pyarray(py), scores.into_pyarray(py)))
}

/// Native DesignOptRs bindings with copied NumPy boundaries and checked records.
///
/// Inputs are copied into native storage, and results own their arrays. Invalid input raises `ValueError`,
/// numerical and evaluation failures raise `RuntimeError`, and I/O failures raise `OSError`. The first
/// exception of a Python callback is raised again unchanged.
///
/// A name option, such as a method or a policy, follows the choice-name rule: the given text matches a valid
/// name when both are equal after ASCII letters are lowered and `_` is read as `-`. For example,
/// "Two_Point" matches "two-point". Results and messages show the valid name.
#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyDesignBox>()?;
    module.add_class::<PyPointBounds>()?;
    module.add_class::<PyDesignEvaluation>()?;
    module.add_function(wrap_pyfunction!(py_sample_box, module)?)?;
    module.add_function(wrap_pyfunction!(py_score_deficits, module)?)?;
    point::register(module)?;
    pattern::register(module)?;
    sso::register(module)?;
    sampling::register(module)?;
    mapping::register(module)?;
    numerics::register(module)?;
    auxiliary_integration::register(module)?;
    filters::register(module)?;
    stencil::register(module)?;
    scientific_io::register(module)?;
    plotting::register(module)?;
    plotting_scene::register(module)?;
    plotting_point_results::register(module)?;
    plotting_progress::register(module)?;
    plotting_landscape::register(module)?;
    plotting_animation::register(module)?;
    plotting_palettes::register(module)?;
    plotting_sso::register(module)?;
    plotting_batch::register(module)?;
    plotting_population::register(module)?;
    plotting_bayesian::register(module)?;
    plotting_surrogate::register(module)?;
    pattern_constraints::register(module)?;
    regions::register(module)?;
    point_hull::register(module)?;
    components::register(module)?;
    component_strategies::register(module)?;
    evaluators::register(module)?;
    measure_helpers::register(module)?;
    family::register(module)?;
    batch::register(module)?;
    truss::register(module)?;
    truss_batches::register(module)?;
    surrogate::register(module)?;
    callback_surrogate::register(module)?;
    estimator_adapter::register(module)?;
    surrogate_sampling::register(module)?;
    surrogate_optimal_sampling::register(module)?;
    surrogate_validation::register(module)?;
    acquisition::register(module)?;
    model_selection::register(module)?;
    learning::register(module)?;
    learning_workflow::register(module)?;
    scheduled_selectors::register(module)?;
    bayesian_learning::register(module)?;
    boundary_band::register(module)?;
    intervals::register(module)?;
    branch_and_bound::register(module)?;
    conic::register(module)?;
    integer_search::register(module)?;
    programming::register(module)?;
    programming_callbacks::register(module)?;
    factorization::register(module)?;
    local_methods::register(module)?;
    equations::register(module)?;
    broyden::register(module)?;
    proximal_gradient::register(module)?;
    powell_conjugate_directions::register(module)?;
    subplex::register(module)?;
    implicit_filtering::register(module)?;
    interpolation::register(module)?;
    truncated_newton::register(module)?;
    spectral_projected_gradient::register(module)?;
    linear_least_squares::register(module)?;
    stochastic_gradient::register(module)?;
    optimization_utilities::register(module)?;
    gradient::register(module)?;
    line_search::register(module)?;
    scalarization::register(module)?;
    geometry::register(module)?;
    distance::register(module)?;
    core_regions::register(module)?;
    gaussian_optimizer::register(module)?;
    constrained::register(module)?;
    constrained_callbacks::register(module)?;
    classifier::register(module)?;
    classifier_learning::register(module)?;
    population::register(module)?;
    population_extra::register(module)?;
    multiobjective::register(module)?;
    population_domain::register(module)?;
    dividing_rectangles::register(module)?;
    simulated_annealing::register(module)?;
    basin_hopping::register(module)?;
    stogo::register(module)?;
    multistart::register(module)?;
    sequential_model::register(module)?;
    simplicial_homology_global_optimization::register(module)?;
    successive_halving::register(module)?;
    multiobjective_bayesian_optimization::register(module)?;
    strength_pareto_evolution::register(module)?;
    decomposition_evolution::register(module)?;
    hypervolume_evolution::register(module)?;
    scalarized_pareto_front::register(module)?;
    normal_boundary_intersection::register(module)?;
    goal_attainment::register(module)?;
    workflow::register(module)?;
    bayesian::register(module)?;
    benchmarks::register(module)?;
    xray::register(module)?;
    xray_session::register(module)?;
    xray_jobs::register(module)?;
    conversion::register(module)?;
    core_evaluation::register(module)?;
    core_sampling::register(module)?;
    functional_mapping::register(module)?;
    mapping_facades::register(module)?;
    mapping_learning::register(module)?;
    dynamic_regions::register(module)?;
    population_operators::register(module)?;
    Ok(())
}
