//! Bind checked native geometry, prepared distances, and functional reconstruction.

use super::{RealArray1, RealArray2, native_error};
use designopt_core::{
    ContinuousVariableMapping, DistanceMetric, Ellipsoid, FunctionalVariable, InterpolationCurve,
    InterpolationMethod, PreparedDistanceMetric, pairwise_distances_with_workers,
};
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Validate the named native curve rule without silently changing interpolation policy.
pub(super) fn interpolation_method(method: &str) -> PyResult<InterpolationMethod> {
    match designopt_core::choice!(method, ["pchip", "linear"]) {
        Some("pchip") => Ok(InterpolationMethod::Pchip),
        Some("linear") => Ok(InterpolationMethod::Linear),
        _ => Err(PyValueError::new_err("method must be pchip or linear")),
    }
}

/// Own finite scalar support data and native linear or shape-preserving cubic interpolation.
#[pyclass(name = "InterpolationCurve", frozen, module = "designoptrs")]
pub(super) struct PyInterpolationCurve {
    pub(super) inner: InterpolationCurve,
}

#[pymethods]
impl PyInterpolationCurve {
    /// Copy nonempty finite aligned support vectors with increasing locations and explicit extrapolation policy.
    #[new]
    #[pyo3(signature=(locations, values, *, method="pchip", extrapolate=true))]
    fn new(
        locations: RealArray1,
        values: RealArray1,
        method: &str,
        #[pyo3(from_py_with = super::scalars::checked_extract)] extrapolate: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: InterpolationCurve::new(
                locations.0,
                values.0,
                interpolation_method(method)?,
                extrapolate,
            )
            .map_err(native_error)?,
        })
    }
    /// Return copied strictly increasing support locations.
    #[getter]
    fn locations<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.locations().to_owned().into_pyarray(py)
    }
    /// Return copied finite support values in location order.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.values().to_owned().into_pyarray(py)
    }
    /// Evaluate finite query coordinates; disabled extrapolation rejects queries outside multi-point support.
    /// Single-point support defines a constant everywhere. Return one finite value per query.
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        queries: RealArray1,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        Ok(self
            .inner
            .evaluate(queries.as_array())
            .map_err(native_error)?
            .into_pyarray(py))
    }
}

/// Own free support locations and prescribed fixed function values.
#[pyclass(name = "FunctionalVariable", frozen, module = "designoptrs")]
pub(super) struct PyFunctionalVariable {
    pub(super) inner: FunctionalVariable,
}

#[pymethods]
impl PyFunctionalVariable {
    /// Copy finite nodes; fixed locations replace coincident free nodes and reject contradictory fixed values.
    /// At least one support point is required. Missing fixed arrays are empty.
    #[new]
    #[pyo3(signature=(free_locations, *, fixed_locations=None, fixed_values=None))]
    fn new(
        free_locations: RealArray1,
        fixed_locations: Option<RealArray1>,
        fixed_values: Option<RealArray1>,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: FunctionalVariable::new(
                free_locations.0,
                fixed_locations.map(|array| array.0).unwrap_or_default(),
                fixed_values.map(|array| array.0).unwrap_or_default(),
            )
            .map_err(native_error)?,
        })
    }
    /// Return copied remaining free node locations after fixed-node replacement.
    #[getter]
    fn free_locations<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.free_locations().to_owned().into_pyarray(py)
    }
    /// Return copied sorted unique fixed locations.
    #[getter]
    fn fixed_locations<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.fixed_locations().to_owned().into_pyarray(py)
    }
    /// Return copied prescribed values aligned with fixed locations.
    #[getter]
    fn fixed_values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.fixed_values().to_owned().into_pyarray(py)
    }
}

/// Build native functional-variable curves from finite nodal design rows.
/// Coordinates concatenate each variable's remaining free values in variable order.
/// Return one curve list per row. Fixed-only variables consume zero columns.
#[pyfunction(signature=(samples, variables, *, method="pchip", extrapolate=true))]
fn build_functional_samples(
    samples: RealArray2,
    variables: Vec<PyRef<'_, PyFunctionalVariable>>,
    method: &str,
    #[pyo3(from_py_with = super::scalars::checked_extract)] extrapolate: bool,
) -> PyResult<Vec<Vec<PyInterpolationCurve>>> {
    let mut mapping = ContinuousVariableMapping::new(
        (),
        variables
            .iter()
            .map(|variable| variable.inner.clone())
            .collect(),
    )
    .map_err(native_error)?;
    mapping.set_method(interpolation_method(method)?);
    mapping.set_extrapolate(extrapolate);
    Ok(mapping
        .build_functions(samples.as_array())
        .map_err(native_error)?
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(|inner| PyInterpolationCurve { inner })
                .collect()
        })
        .collect())
}

/// Own checked center, positive semi-axes, and an orthonormal local-to-global rotation.
#[pyclass(name = "Ellipsoid", frozen, module = "designoptrs")]
struct PyEllipsoid {
    inner: Ellipsoid,
}

#[pymethods]
impl PyEllipsoid {
    /// Copy finite dimension-matching geometry; absent rotation uses identity.
    #[new]
    #[pyo3(signature=(center, semi_axes, rotation=None))]
    fn new(
        center: RealArray1,
        semi_axes: RealArray1,
        rotation: Option<RealArray2>,
    ) -> PyResult<Self> {
        let dimension = center.0.len();
        Ok(Self {
            inner: Ellipsoid::new(
                center.0,
                semi_axes.0,
                rotation
                    .map(|array| array.0)
                    .unwrap_or_else(|| ndarray::Array2::eye(dimension)),
            )
            .map_err(native_error)?,
        })
    }
    /// Return copied finite center coordinates.
    #[getter]
    fn center<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.center().to_owned().into_pyarray(py)
    }
    /// Return copied positive semi-axis lengths.
    #[getter]
    fn semi_axes<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.inner.semi_axes().to_owned().into_pyarray(py)
    }
    /// Return copied orthonormal rotation columns.
    #[getter]
    fn rotation<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.rotation().to_owned().into_pyarray(py)
    }
    /// Return the native positive volume; unrepresentable results raise a numerical error.
    #[getter]
    fn volume(&self) -> PyResult<f64> {
        self.inner.volume().map_err(native_error)
    }
    /// Return finite sample membership and squared-radius-minus-one scores; tolerance changes labels only.
    #[pyo3(signature=(samples, tolerance=0.0))]
    #[allow(
        clippy::type_complexity,
        reason = "Python returns aligned label and score arrays."
    )]
    fn classify<'py>(
        &self,
        py: Python<'py>,
        samples: RealArray2,
        #[pyo3(from_py_with = super::scalars::checked_extract)] tolerance: f64,
    ) -> PyResult<(Bound<'py, PyArray1<bool>>, Bound<'py, PyArray1<f64>>)> {
        let (labels, scores) = self
            .inner
            .classify(samples.as_array(), tolerance)
            .map_err(native_error)?;
        Ok((labels.into_pyarray(py), scores.into_pyarray(py)))
    }
    /// Return the native positive-definite inverse-square geometry matrix when numerically representable.
    fn quadratic_form<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        Ok(self
            .inner
            .quadratic_form()
            .map_err(native_error)?
            .into_pyarray(py))
    }
}

/// Canonical names of `metric`, matched under the choice-name rule of
/// `designopt_core::choice_names`.
const METRIC_NAMES: &[&str] = &[
    "euclidean",
    "sqeuclidean",
    "cityblock",
    "chebyshev",
    "cosine",
    "correlation",
    "minkowski",
    "seuclidean",
    "mahalanobis",
];

/// Calculate native pairwise distances between finite sample-major point matrices.
/// Coordinate widths must match. Supplied variance/inverse covariance remains fixed.
/// Cosine zero vectors and correlation constant vectors are undefined and raise errors.
/// Singular covariance is rejected; no estimated statistics or pseudoinverse is substituted.
/// `workers` is the number of threads that fill blocks of output rows (default 1, the serial fill).
/// The distances do not depend on it. Zero raises ValueError.
#[pyfunction(name="pairwise_distances", signature=(first, second, *, metric="euclidean", power=None, variance=None, inverse_covariance=None, workers=1))]
#[allow(
    clippy::too_many_arguments,
    reason = "Python selects a metric and its independent native parameter family explicitly."
)]
fn py_pairwise_distances<'py>(
    py: Python<'py>,
    first: RealArray2,
    second: RealArray2,
    metric: &str,
    #[pyo3(from_py_with = super::scalars::checked_extract)] power: Option<f64>,
    variance: Option<RealArray1>,
    inverse_covariance: Option<RealArray2>,
    #[pyo3(from_py_with = super::scalars::checked_extract)] workers: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let metric = designopt_core::choice!(
        metric,
        [
            "minkowski",
            "seuclidean",
            "mahalanobis",
            "euclidean",
            "sqeuclidean",
            "cityblock",
            "chebyshev",
            "cosine",
            "correlation"
        ]
    )
    .unwrap_or(metric);
    let workers = super::distance::worker_count(workers)?;
    if (power.is_some() && metric != "minkowski")
        || (variance.is_some() && metric != "seuclidean")
        || (inverse_covariance.is_some() && metric != "mahalanobis")
    {
        return Err(PyValueError::new_err(
            "metric parameters must belong to the selected metric",
        ));
    }
    let metric = match designopt_core::choice!(metric, METRIC_NAMES) {
        Some("euclidean") => DistanceMetric::Euclidean,
        Some("sqeuclidean") => DistanceMetric::SquaredEuclidean,
        Some("cityblock") => DistanceMetric::Manhattan,
        Some("chebyshev") => DistanceMetric::Chebyshev,
        Some("cosine") => DistanceMetric::Cosine,
        Some("correlation") => DistanceMetric::Correlation,
        Some("minkowski") => DistanceMetric::Minkowski {
            power: power.ok_or_else(|| PyValueError::new_err("minkowski requires power"))?,
        },
        Some("seuclidean") => DistanceMetric::StandardizedEuclidean {
            variance: variance
                .ok_or_else(|| PyValueError::new_err("seuclidean requires variance"))?
                .0,
        },
        Some("mahalanobis") => DistanceMetric::Mahalanobis {
            inverse_covariance: inverse_covariance
                .ok_or_else(|| PyValueError::new_err("mahalanobis requires inverse_covariance"))?
                .0,
        },
        _ => {
            return Err(PyValueError::new_err(
                designopt_core::choice_names::unknown_choice("metric", metric, METRIC_NAMES),
            ));
        }
    };
    let prepared = PreparedDistanceMetric::new(metric, first.0.ncols()).map_err(native_error)?;
    Ok(
        pairwise_distances_with_workers(first.as_array(), second.as_array(), &prepared, workers)
            .map_err(native_error)?
            .into_pyarray(py),
    )
}

/// Return one native scalar-kernel volume per row of finite, ordered box bounds.
///
/// Copy equal-shape `(box_count, dimension)` real matrices, including strided arrays.
/// Require positive dimension; zero rows return an empty float64 vector.
/// `factors` defaults to one and accepts a finite nonnegative scalar or one-dimensional array.
/// One entry broadcasts. Otherwise, require one factor per row. Validate factors even for zero rows.
/// Reject complex, string, object, and Boolean scalar inputs. Boolean arrays follow the numeric-array policy.
/// Fixed sides and zero factors give zero. Final overflow gives infinity; final underflow rounds to subnormal or zero.
/// Each row preserves the native scalar kernel's coordinate order and compensated binary arithmetic.
#[pyfunction(
    name = "box_volumes",
    signature = (lower, upper, factors = super::RealArray(ndarray::arr0(1.0).into_dyn())),
    text_signature = "(lower, upper, factors=1.0)"
)]
fn py_box_volumes<'py>(
    py: Python<'py>,
    lower: RealArray2,
    upper: RealArray2,
    factors: super::RealArrayDyn,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let factors = super::scalar_or_vector(Some(factors), "factors")?;
    Ok(designopt_core::box_volumes(
        lower.as_array(),
        upper.as_array(),
        factors.as_ref().map(|values| values.view()),
    )
    .map_err(native_error)?
    .into_pyarray(py))
}

/// Register checked native geometry, interpolation records, functional reconstruction, and distances.
/// Return the affine rank of a finite point set: the dimension of the smallest affine subspace that holds it.
///
/// Input: a finite matrix with one point per row and at least one column. Output: an integer in `[0, columns]`,
/// with zero for an empty or one-point set, or None when the singular values of the offsets are not representable.
/// A singular value at or below the rounding tolerance does not count. Zero columns or a nonfinite entry raise
/// ValueError.
#[pyfunction(name = "compute_affine_rank")]
fn py_compute_affine_rank(points: RealArray2) -> PyResult<Option<usize>> {
    designopt_core::compute_affine_rank(points.as_array()).map_err(native_error)
}

/// Translate zero-based positions between a full list and the subset that a Boolean mask selects.
///
/// `is_in_subset` is a nonempty Boolean mask over the full list. `index_query` holds integer positions or a
/// Boolean mask over the source list, one query per column (a one-dimensional query is one column). `direction`
/// is `"subset-to-full"` or `"full-to-subset"`. Output: `positions`, float positions with NaN where a position is
/// unavailable (a full position outside the subset, or padding of a shorter Boolean column), and `mask`, the
/// destination mask. A one-dimensional query gives one-dimensional outputs. An empty position query keeps
/// its column count: a `(0, p)` query gives `(0, p)` positions and an all-False mask with `p` columns, one row
/// per destination position. Invalid inputs raise ValueError.
#[pyfunction(name = "convert_index_base")]
fn py_convert_index_base<'py>(
    py: Python<'py>,
    is_in_subset: &Bound<'py, PyAny>,
    index_query: &Bound<'py, PyAny>,
    direction: &str,
) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
    let direction = designopt_core::IndexBaseDirection::from_name(direction).ok_or_else(|| {
        PyValueError::new_err("direction must be subset-to-full or full-to-subset")
    })?;
    let mask: Vec<bool> = super::scalars::checked_extract(is_in_subset)?;
    let numpy = py.import("numpy")?;
    let query = numpy.call_method1("asarray", (index_query,))?;
    let one_dimensional = query.getattr("ndim")?.extract::<usize>()? == 1;
    let query = if one_dimensional {
        query.call_method1("reshape", ((-1_i64, 1_i64),))?
    } else {
        query
    };
    // The NumPy shape fixes the column count, also for a query without rows.
    let shape: Vec<usize> = query.getattr("shape")?.extract()?;
    let &[rows, columns] = shape.as_slice() else {
        return Err(PyValueError::new_err(
            "index_query must be a one- or two-dimensional array",
        ));
    };
    let is_boolean = query
        .getattr("dtype")?
        .getattr("kind")?
        .extract::<String>()?
        == "b";
    let conversion = if is_boolean {
        let values: Vec<Vec<bool>> = query.call_method0("tolist")?.extract()?;
        let matrix = rows_to_matrix(values, (rows, columns))?;
        designopt_core::convert_index_base(
            ndarray::ArrayView1::from(&mask),
            designopt_core::IndexQuery::Mask(matrix.view()),
            direction,
        )
    } else {
        let values: Vec<Vec<usize>> =
            super::scalars::checked_extract(&query.call_method0("tolist")?)?;
        let matrix = rows_to_matrix(values, (rows, columns))?;
        designopt_core::convert_index_base(
            ndarray::ArrayView1::from(&mask),
            designopt_core::IndexQuery::Positions(matrix.view()),
            direction,
        )
    }
    .map_err(native_error)?;
    let positions = conversion
        .positions
        .mapv(|value| value.map_or(f64::NAN, |position| position as f64));
    let output = pyo3::types::PyDict::new(py);
    if one_dimensional {
        output.set_item("positions", positions.column(0).to_owned().into_pyarray(py))?;
        output.set_item(
            "mask",
            conversion.mask.column(0).to_owned().into_pyarray(py),
        )?;
    } else {
        output.set_item("positions", positions.into_pyarray(py))?;
        output.set_item("mask", conversion.mask.into_pyarray(py))?;
    }
    Ok(output)
}

/// Copy nested rows into a matrix of the given `(rows, columns)` shape.
///
/// The shape comes from the NumPy array, so a query without rows keeps its column count. Rows that do
/// not fill the shape raise ValueError.
fn rows_to_matrix<T: Clone>(
    rows: Vec<Vec<T>>,
    shape: (usize, usize),
) -> PyResult<ndarray::Array2<T>> {
    let values: Vec<T> = rows.into_iter().flatten().collect();
    ndarray::Array2::from_shape_vec(shape, values)
        .map_err(|_| PyValueError::new_err("index_query must be a rectangular array"))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyInterpolationCurve>()?;
    module.add_class::<PyFunctionalVariable>()?;
    module.add_class::<PyEllipsoid>()?;
    module.add_function(wrap_pyfunction!(py_compute_affine_rank, module)?)?;
    module.add_function(wrap_pyfunction!(py_convert_index_base, module)?)?;
    module.add_function(wrap_pyfunction!(build_functional_samples, module)?)?;
    module.add_function(wrap_pyfunction!(py_pairwise_distances, module)?)?;
    module.add_function(wrap_pyfunction!(py_box_volumes, module)?)?;
    Ok(())
}
