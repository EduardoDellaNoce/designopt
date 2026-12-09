//! Objective landscapes: a scalar evaluated on a grid of two design coordinates.

use super::plotting::{PyContourData, field_limits};
use super::scalars::checked_extract;
use super::{RealArray1, RealArray2, RealArrayDyn, callback_failure, native_error};
use designopt_plotting::*;
use ndarray::Array1;
use numpy::{IntoPyArray, PyArray1, PyArray2};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::cell::RefCell;

/// Prepared scalar landscape on a grid of two design coordinates.
///
/// One grid serves several figures without a second evaluation: its `background` gives the
/// backgrounds of the progress views, and its `x`, `y`, and `values` give the landscape objective
/// of `point_optimization_results_svg`.
///
/// `values[row, column]` is the value at `(x[column], y[row])`: the columns follow coordinate
/// `first` and the rows coordinate `second`. `+inf` marks an unavailable value; NaN and `-inf` are
/// rejected, and at least one value is finite. The nodes are finite and nondecreasing (clipping a
/// node to a bound can repeat it).
#[pyclass(name = "LandscapeGrid", frozen, module = "designoptrs")]
pub(super) struct PyLandscapeGrid {
    inner: LandscapeGrid,
}

#[pymethods]
impl PyLandscapeGrid {
    /// Create a grid from supplied nodes and values.
    ///
    /// Inputs: distinct zero-based coordinates `first` and `second`, at least two finite
    /// nondecreasing nodes in `x` and in `y`, and `values` of shape `[len(y), len(x)]`. Errors
    /// (`ValueError`): equal coordinates, invalid nodes, a wrong shape, a NaN or `-inf` value, and a
    /// grid without a finite value.
    #[new]
    #[pyo3(signature = (first, second, x, y, values))]
    fn new(
        #[pyo3(from_py_with = checked_extract)] first: usize,
        #[pyo3(from_py_with = checked_extract)] second: usize,
        x: RealArray1,
        y: RealArray1,
        values: RealArray2,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: LandscapeGrid::from_values(first, second, x.0.to_vec(), y.0.to_vec(), values.0)
                .map_err(native_error)?,
        })
    }
    /// Return the zero-based design coordinate along `x` (the grid columns).
    #[getter]
    fn first(&self) -> usize {
        self.inner.first
    }
    /// Return the zero-based design coordinate along `y` (the grid rows).
    #[getter]
    fn second(&self) -> usize {
        self.inner.second
    }
    /// Return a copy of the nodes of coordinate `first`.
    #[getter]
    fn x<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from(self.inner.x.clone()).into_pyarray(py)
    }
    /// Return a copy of the nodes of coordinate `second`.
    #[getter]
    fn y<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        Array1::from(self.inner.y.clone()).into_pyarray(py)
    }
    /// Return a copy of the values, shape `[len(y), len(x)]`; `+inf` marks an unavailable value.
    #[getter]
    fn values<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        self.inner.values.clone().into_pyarray(py)
    }
    /// Return the number of unavailable values (`+inf`); the contours omit every cell with one.
    #[getter]
    fn unavailable_points(&self) -> usize {
        self.inner.unavailable_points()
    }
    /// Return `count` contour levels at interior value quantiles of the finite values.
    ///
    /// Each level is rounded to three significant digits; the levels are sorted and unique. The result is
    /// None for `count=0`, a constant field, or fewer than two remaining levels.
    fn quantile_levels(
        &self,
        #[pyo3(from_py_with = checked_extract)] count: usize,
    ) -> Option<Vec<f64>> {
        self.inner.quantile_levels(count)
    }
    /// Return the contours of the finite part of the landscape at finite, distinct `levels` (at most 64).
    ///
    /// Every cell with an unavailable corner is omitted and counted. `limits` takes the `contours_2d` field
    /// limits.
    #[pyo3(signature = (levels, *, limits=None))]
    fn contours(
        &self,
        levels: RealArray1,
        limits: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyContourData> {
        Ok(PyContourData {
            inner: self
                .inner
                .contours(&levels.0.to_vec(), &field_limits(limits)?)
                .map_err(native_error)?,
        })
    }
    /// Return the objective background of the progress views: filled bands and level lines at `levels`.
    ///
    /// The level lines are those of `contours`. Inputs: finite, distinct `levels` (at most 64; for example `quantile_levels(10)`) and the
    /// `contours_2d` field limits. Errors (`ValueError`): the errors of `contours`.
    #[pyo3(signature = (levels, *, limits=None))]
    fn background(
        &self,
        levels: RealArray1,
        limits: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyObjectiveBackground> {
        Ok(PyObjectiveBackground {
            inner: self
                .inner
                .background(&levels.0.to_vec(), &field_limits(limits)?)
                .map_err(native_error)?,
        })
    }
}

/// Objective background of a progress view: filled contour bands and level lines of one pair.
///
/// Each grid cell takes the band that holds the mean of its four corner values. Lighter bands are
/// lower values. A cell with an unavailable corner (`+inf`) is hatched and not filled.
#[pyclass(name = "ObjectiveBackground", frozen, module = "designoptrs")]
pub(super) struct PyObjectiveBackground {
    pub(super) inner: ObjectiveBackground,
}

#[pymethods]
impl PyObjectiveBackground {
    /// Return the zero-based `[across, up]` design coordinates of the background.
    #[getter]
    fn pair(&self) -> [usize; 2] {
        self.inner.pair()
    }
    /// Return the level lines and the omitted cells as `ContourData`.
    #[getter]
    fn lines(&self) -> PyContourData {
        PyContourData {
            inner: self.inner.lines().clone(),
        }
    }
    /// Return the band edges, increasing: the finite minimum, the inner levels, and the finite maximum.
    ///
    /// A constant field has one edge and no band; a grid with a fixed coordinate has no edge.
    #[getter]
    fn band_edges(&self) -> Vec<f64> {
        self.inner.band_edges().to_vec()
    }
}

/// Build the landscape options; their `validate` checks the values.
fn landscape_options(
    resolution: usize,
    max_evaluations: Option<usize>,
    batch_size: Option<usize>,
) -> LandscapeOptions {
    LandscapeOptions {
        resolution,
        max_evaluations,
        batch_size,
    }
}

/// Return the grid point count `pair_count * resolution**2` of a view after the cap check.
///
/// The check runs before any evaluation.
///
/// Inputs: the number of grids of the view and the landscape options. Output: the needed grid
/// points (0 for `pair_count=0`). Errors (`ValueError`): a zero `batch_size`, a resolution below
/// two, and a point count above `max_evaluations` (`None` removes the cap).
#[pyfunction(name = "check_landscape_budget", signature = (pair_count, *, resolution=100, max_evaluations=Some(1_000_000), batch_size=None), text_signature = "(pair_count, *, resolution=100, max_evaluations=1000000, batch_size=None)")]
fn py_check_landscape_budget(
    #[pyo3(from_py_with = checked_extract)] pair_count: usize,
    #[pyo3(from_py_with = checked_extract)] resolution: usize,
    #[pyo3(from_py_with = checked_extract)] max_evaluations: Option<usize>,
    #[pyo3(from_py_with = checked_extract)] batch_size: Option<usize>,
) -> PyResult<usize> {
    check_landscape_budget(
        pair_count,
        &landscape_options(resolution, max_evaluations, batch_size),
    )
    .map_err(native_error)
}

/// Evaluate a scalar on the slice of `fixed_design` that varies coordinates `first` and `second`.
///
/// Inputs: a finite `fixed_design`; distinct zero-based `first` and `second`; finite increasing
/// `x_limits` and `y_limits` (for example from `design_limits`); the bounds; and `objective`, a
/// callable that takes a design matrix (one design per row) and returns one value per row (any
/// shape with that many values). Rows go to the callable in consecutive batches of at most
/// `batch_size` rows, so the values do not depend on the batch size. The cap
/// `max_evaluations` (`None` removes it) is checked before the first call. Output: a
/// `LandscapeGrid` with the nodes `clip(linspace(limits, resolution), lower, upper)` and the raw
/// values. The first exception of `objective` is raised unchanged. Cost: `resolution**2`
/// evaluations outside the counts of the solver run.
#[pyfunction(name = "objective_landscape", signature = (fixed_design, first, second, x_limits, y_limits, lower, upper, objective, *, resolution=100, max_evaluations=Some(1_000_000), batch_size=None), text_signature = "(fixed_design, first, second, x_limits, y_limits, lower, upper, objective, *, resolution=100, max_evaluations=1000000, batch_size=None)")]
#[allow(
    clippy::too_many_arguments,
    reason = "The fixed design, two coordinates, two limit pairs, the bounds, the callable, and the work options are distinct inputs."
)]
fn py_objective_landscape(
    py: Python<'_>,
    fixed_design: RealArray1,
    #[pyo3(from_py_with = checked_extract)] first: usize,
    #[pyo3(from_py_with = checked_extract)] second: usize,
    #[pyo3(from_py_with = checked_extract)] x_limits: (f64, f64),
    #[pyo3(from_py_with = checked_extract)] y_limits: (f64, f64),
    lower: RealArray1,
    upper: RealArray1,
    objective: Bound<'_, PyAny>,
    #[pyo3(from_py_with = checked_extract)] resolution: usize,
    #[pyo3(from_py_with = checked_extract)] max_evaluations: Option<usize>,
    #[pyo3(from_py_with = checked_extract)] batch_size: Option<usize>,
) -> PyResult<PyLandscapeGrid> {
    if !objective.is_callable() {
        return Err(PyTypeError::new_err("landscape objective must be callable"));
    }
    let errors = RefCell::new(None);
    let result = objective_landscape(
        fixed_design.as_array(),
        first,
        second,
        x_limits,
        y_limits,
        lower.as_array(),
        upper.as_array(),
        &landscape_options(resolution, max_evaluations, batch_size),
        |designs| {
            let values = objective
                .call1((designs.to_owned().into_pyarray(py),))
                .and_then(|value| value.extract::<RealArrayDyn>());
            match values {
                Ok(values) => Ok(Array1::from_iter(values.0.iter().copied())),
                Err(error) => callback_failure(&errors, error),
            }
        },
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    Ok(PyLandscapeGrid {
        inner: result.map_err(native_error)?,
    })
}

/// Register the landscape grid class, the budget check, and the landscape evaluation.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyLandscapeGrid>()?;
    module.add_class::<PyObjectiveBackground>()?;
    module.add_function(wrap_pyfunction!(py_check_landscape_budget, module)?)?;
    module.add_function(wrap_pyfunction!(py_objective_landscape, module)?)?;
    Ok(())
}
