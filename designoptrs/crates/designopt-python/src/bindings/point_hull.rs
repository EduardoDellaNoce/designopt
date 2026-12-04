//! Bind the convex hulls of plain point matrices: facets, facet normals, and two membership tests.

use super::regions::{geometry_options, region_error, scoring_options, to_python};
use super::scalars::checked_extract;
use super::{RealArray1, RealArray2, callback_failure};
use designopt_core::DeficitScore;
use designopt_regions::{
    FacePointPreference, FacetMembershipOptions, LinearProgrammingMembershipOptions,
    compute_convex_hull, find_convex_hull_facet_normal_inside, find_facet_reference_point_normal,
    is_in_convex_hull_linear_programming, is_in_convex_hull_with_facet_normal_with_callbacks,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cell::RefCell;

/// Read a matrix of zero-based row indices, one facet per row.
///
/// `empty_columns` is the column count of an input without rows. Non-integer entries raise
/// `TypeError`, and rows of different lengths raise `ValueError`.
fn index_matrix(value: &Bound<'_, PyAny>, empty_columns: usize) -> PyResult<Array2<usize>> {
    let rows: Vec<Vec<usize>> = checked_extract(value)?;
    let count = rows.len();
    let columns = rows.first().map_or(empty_columns, Vec::len);
    let values: Vec<usize> = rows.into_iter().flatten().collect();
    Array2::from_shape_vec((count, columns), values)
        .map_err(|_| PyValueError::new_err("facet_indices must be a rectangular index matrix"))
}

/// Parse the `options` mapping of `is_in_convex_hull_with_facet_normal`.
fn facet_options(dictionary: Option<&Bound<'_, PyDict>>) -> PyResult<FacetMembershipOptions> {
    let mut options = FacetMembershipOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "tolerance" => options.tolerance = checked_extract(&value)?,
                "facet_offset" => {
                    options.facet_offset = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray1>()?.0)
                    }
                }
                "coordinate_range" => {
                    options.coordinate_range = if value.is_none() {
                        None
                    } else {
                        Some(value.extract::<RealArray1>()?.0)
                    }
                }
                "scoring" => {
                    options.scoring = scoring_options(Some(value.cast::<PyDict>()?), false)?
                }
                "membership_batch_size" => options.membership_batch_size = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown facet membership option: {name}"
                    )));
                }
            }
        }
    }
    options.validate().map_err(region_error)?;
    Ok(options)
}

/// Parse the `options` mapping of `is_in_convex_hull_linear_programming`.
fn program_options(
    dictionary: Option<&Bound<'_, PyDict>>,
) -> PyResult<LinearProgrammingMembershipOptions> {
    let mut options = LinearProgrammingMembershipOptions::default();
    if let Some(dictionary) = dictionary {
        for (key, value) in dictionary {
            match key.extract::<String>()?.as_str() {
                "tolerance" => options.tolerance = checked_extract(&value)?,
                "hull_vertices_only" => options.hull_vertices_only = checked_extract(&value)?,
                name => {
                    return Err(PyValueError::new_err(format!(
                        "unknown linear-program membership option: {name}"
                    )));
                }
            }
        }
    }
    options.validate().map_err(region_error)?;
    Ok(options)
}

/// Python variant scorer of the facet test: `(deficits, weights)` returns one finite score per row.
///
/// The callable receives owned copies of the selected deficit rows and the expanded facet weights.
/// The first Python exception is kept in `errors` and raised after the native call returns.
struct PythonHullScore<'a, 'py> {
    callback: Bound<'py, PyAny>,
    errors: &'a RefCell<Option<PyErr>>,
}

impl DeficitScore for PythonHullScore<'_, '_> {
    /// Copy the deficits and the weights into Python and copy one returned real score per row.
    fn score(
        &mut self,
        deficits: ArrayView2<'_, f64>,
        weights: ArrayView1<'_, f64>,
    ) -> designopt_core::Result<Array1<f64>> {
        let py = self.callback.py();
        match self
            .callback
            .call1((
                deficits.to_owned().into_pyarray(py),
                weights.to_owned().into_pyarray(py),
            ))
            .and_then(|value| Ok(value.extract::<RealArray1>()?.0))
        {
            Ok(value) => Ok(value),
            Err(error) => callback_failure(self.errors, error),
        }
    }
}

/// Return the facets and the measure of the convex hull of finite points.
///
/// Parameters:
/// - `points` (2D array of float): one point per row, at least one column.
/// - `geometry` (dict or None): the geometry work mapping (see `CandidateRegion`); `maximum_facets`
///   caps the live facets.
///
/// Returns: `{facet_indices, measure}`. `facet_indices` has one facet per row, with `d` zero-based
/// row indices; the facet order is not part of the contract. `measure` is in `[0, +inf]`; `+inf`
/// means only that the measure exceeds the float64 range.
///
/// Raises:
/// - `ValueError`: invalid input.
/// - `RuntimeError` with `geometry_status`: degenerate points (affine rank below `d`), a work cap,
///   or unavailable arithmetic.
#[pyfunction(name = "compute_convex_hull", signature = (points, *, geometry=None))]
fn py_compute_convex_hull(
    py: Python<'_>,
    points: RealArray2,
    geometry: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let policy = geometry_options(geometry)?;
    to_python(
        py,
        &compute_convex_hull(points.as_array(), &policy).map_err(region_error)?,
    )
}

/// Return one reference point and one unit normal per supplied facet.
///
/// Parameters:
/// - `facet_vertices` (2D array of float): one point per row.
/// - `facet_indices` (2D array of int): one row of zero-based vertex indices per facet.
/// - `face_point_preference` (str): "center" (default; the mean of the facet vertices) or "vertex"
///   (the first indexed vertex).
///
/// Returns: `{reference_points, normals}`, each of shape `(n_facets, d)`. The normal signs are
/// arbitrary.
///
/// Raises:
/// - `ValueError`: an unknown preference, invalid indices, or a degenerate facet.
#[pyfunction(
    name = "find_facet_reference_point_normal",
    signature = (facet_vertices, facet_indices, *, face_point_preference="center")
)]
fn py_find_facet_reference_point_normal(
    py: Python<'_>,
    facet_vertices: RealArray2,
    facet_indices: &Bound<'_, PyAny>,
    face_point_preference: &str,
) -> PyResult<Py<PyAny>> {
    let preference = face_point_preference_from_name(face_point_preference)?;
    let indices = index_matrix(facet_indices, facet_vertices.0.ncols())?;
    to_python(
        py,
        &find_facet_reference_point_normal(facet_vertices.as_array(), indices.view(), preference)
            .map_err(region_error)?,
    )
}

/// Return the hull facets with reference points, inward unit normals, and outward plane shifts.
///
/// Parameters:
/// - `points`, `geometry`: as for `compute_convex_hull`.
/// - `face_point_preference` (str): the reference point of each facet: "center" (default; the mean
///   of the facet vertices) or "vertex" (the first indexed vertex, the row `points[facet_indices[f,
///   0]]`).
///
/// Returns: `{facet_points, inward_normals, facet_indices, measure, facet_offsets}`. `facet_points`
/// holds the reference points. Each offset is the nonnegative outward shift that keeps every input
/// point inside its facet plane; for a valid hull it is at the rounding level. The normals,
/// indices, and measure do not depend on the preference. The offsets and the automatic tolerance of
/// `is_in_convex_hull_with_facet_normal` use the reference point, so the two preferences can give
/// different labels only within the rounding allowance of a facet plane.
///
/// Raises:
/// - `ValueError`: an unknown preference (checked before any hull work).
/// - the errors of `compute_convex_hull`.
#[pyfunction(
    name = "find_convex_hull_facet_normal_inside",
    signature = (points, *, face_point_preference="center", geometry=None)
)]
fn py_find_convex_hull_facet_normal_inside(
    py: Python<'_>,
    points: RealArray2,
    face_point_preference: &str,
    geometry: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let preference = face_point_preference_from_name(face_point_preference)?;
    let policy = geometry_options(geometry)?;
    to_python(
        py,
        &find_convex_hull_facet_normal_inside(points.as_array(), preference, &policy)
            .map_err(region_error)?,
    )
}

/// Parse a facet reference-point name: "center" or "vertex"; another name raises `ValueError`.
fn face_point_preference_from_name(name: &str) -> PyResult<FacePointPreference> {
    FacePointPreference::from_name(name)
        .ok_or_else(|| PyValueError::new_err("face_point_preference must be center or vertex"))
}

/// Classify query points against inward facet planes.
///
/// A query is inside when it passes every facet within the tolerance. The scores rank the rows; the
/// labels do not depend on them.
///
/// Parameters:
/// - `facet_points`, `inward_normals` (2D arrays of float): one row per facet, as returned by
///   `find_convex_hull_facet_normal_inside`.
/// - `query_points` (2D array of float): one query per row.
/// - `options` (dict or None): the fields of the native `FacetMembershipOptions`
///   (designopt-regions), which documents their meanings and defaults: `tolerance`, `facet_offset`
///   (None or one value per facet), `coordinate_range` (None or one value per coordinate; not
///   together with an explicit `tolerance`), `scoring` (the scoring mapping, see
///   `CandidateRegion`), and `membership_batch_size`.
/// - `variant_good`, `variant_bad` (callable or None): `(deficits, weights) -> scores` replace the
///   built-in scorer of the inside and the outside rows; they need `options["scoring"]["enabled"]`.
///   A callable receives copies of the deficit rows of its group and the facet weights, and returns
///   one finite score per row. The good scorer sees inactive entries as NaN; the bad scorer sees
///   negative entries as zero. A scorer is called at most once per row batch, so it must score each
///   row from its own deficits.
///
/// Returns: the classification record `{is_inside, score}`.
///
/// Raises:
/// - `ValueError`: invalid inputs or options.
/// - `TypeError`: a scorer that is not callable.
///
/// The first exception of a scorer is raised unchanged.
#[pyfunction(
    name = "is_in_convex_hull_with_facet_normal",
    signature = (facet_points, inward_normals, query_points, *, options=None, variant_good=None, variant_bad=None)
)]
fn py_is_in_convex_hull_with_facet_normal<'py>(
    py: Python<'py>,
    facet_points: RealArray2,
    inward_normals: RealArray2,
    query_points: RealArray2,
    options: Option<&Bound<'py, PyDict>>,
    variant_good: Option<Bound<'py, PyAny>>,
    variant_bad: Option<Bound<'py, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let options = facet_options(options)?;
    for (name, callback) in [
        ("variant_good", &variant_good),
        ("variant_bad", &variant_bad),
    ] {
        if callback.as_ref().is_some_and(|value| !value.is_callable()) {
            return Err(PyTypeError::new_err(format!(
                "{name} must be callable or None"
            )));
        }
    }
    let errors = RefCell::new(None);
    let mut good = variant_good.map(|callback| PythonHullScore {
        callback,
        errors: &errors,
    });
    let mut bad = variant_bad.map(|callback| PythonHullScore {
        callback,
        errors: &errors,
    });
    let result = is_in_convex_hull_with_facet_normal_with_callbacks(
        facet_points.as_array(),
        inward_normals.as_array(),
        query_points.as_array(),
        &options,
        good.as_mut().map(|scorer| scorer as &mut dyn DeficitScore),
        bad.as_mut().map(|scorer| scorer as &mut dyn DeficitScore),
    );
    drop(good);
    drop(bad);
    if let Some(error) = errors.into_inner() {
        return Err(error);
    }
    to_python(py, &result.map_err(region_error)?)
}

/// Classify query points by one feasibility linear program per row over the hull points.
///
/// The test also works for hull points of lower dimension.
///
/// Parameters:
/// - `hull_points` (2D array of float): one point per row.
/// - `query_points` (2D array of float): one query per row.
/// - `options` (dict or None): `tolerance` (default 1e-9) and `hull_vertices_only` (default False).
///   `hull_vertices_only=True` solves smaller programs, but a query within the tolerance of the
///   boundary can change its label.
/// - `geometry` (dict or None): the geometry work mapping (see `CandidateRegion`);
///   `maximum_linear_program_iterations` caps the pivots per program.
///
/// Returns: `{is_inside, score, linear_programs, pivots, elapsed_seconds}`. A score of -1 is a
/// feasible program and 1 is certified infeasibility. NaN is inconclusive: it does not prove that
/// the row is outside.
///
/// Raises:
/// - `ValueError`: invalid inputs or an unknown option key.
#[pyfunction(
    name = "is_in_convex_hull_linear_programming",
    signature = (hull_points, query_points, *, options=None, geometry=None)
)]
fn py_is_in_convex_hull_linear_programming(
    py: Python<'_>,
    hull_points: RealArray2,
    query_points: RealArray2,
    options: Option<&Bound<'_, PyDict>>,
    geometry: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let options = program_options(options)?;
    let policy = geometry_options(geometry)?;
    to_python(
        py,
        &is_in_convex_hull_linear_programming(
            hull_points.as_array(),
            query_points.as_array(),
            &options,
            &policy,
        )
        .map_err(region_error)?,
    )
}

/// Register the point-hull functions.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_compute_convex_hull, module)?)?;
    module.add_function(wrap_pyfunction!(
        py_find_facet_reference_point_normal,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        py_find_convex_hull_facet_normal_inside,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        py_is_in_convex_hull_with_facet_normal,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        py_is_in_convex_hull_linear_programming,
        module
    )?)?;
    Ok(())
}
