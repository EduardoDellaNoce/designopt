//! Bind the Bayesian optimization figures: one progress frame of a one-variable run and the
//! scalar history of a run of any dimension, with the inspection helpers of the history view.
//!
//! The caller fills a frame mapping from a retained run (design grid, surrogate mean and standard
//! deviation, designs, and acquisition values) and a history mapping from the result record
//! (`initial_objective_value`, `history`, and `n_iterations`). No function needs a model or calls
//! an objective.
//!
//! The optional key `acquisition_kind` of the acquisition panel and of each history record names the
//! plotted score: `acquisition` (the default), `feasibility_weighted` (the acquisition times the
//! probability of feasibility of modeled feasibility), or `feasibility` (that probability alone). The
//! views then name the score by its kind, so a feasibility-weighted score is never labeled as the
//! plain acquisition. A `bayesian_optimization` record holds the key, so its history passes unchanged.

use super::plotting::{PySvgPlot, check_keys, plot_options, required};
use super::plotting_population::{optional, points_array};
use super::scalars::checked_extract;
use super::{RealArray1, RealArray2, RealArrayDyn, native_error};
use designopt_plotting::*;
use ndarray::Ix2;
use numpy::PyArray2;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Copy `[x, y]` rows of a required field: an array of shape `(n, 2)`, or an empty sequence for
/// no rows. Nonfinite rows stay; the figure omits and counts them. Another shape raises
/// `ValueError("{key} must hold [x, y] rows with two columns")`.
fn point_rows(record: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<[f64; 2]>> {
    let array = required(record, key)?.extract::<RealArrayDyn>()?.0;
    if array.shape() == [0] {
        return Ok(Vec::new());
    }
    match array.into_dimensionality::<Ix2>() {
        Ok(rows) if rows.ncols() == 2 => Ok(rows
            .rows()
            .into_iter()
            .map(|row| [row[0], row[1]])
            .collect()),
        _ => Err(PyValueError::new_err(format!(
            "{key} must hold [x, y] rows with two columns"
        ))),
    }
}

/// Copy a required one-dimensional float field.
fn vector(record: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<f64>> {
    Ok(required(record, key)?.extract::<RealArray1>()?.0.to_vec())
}

/// Read the optional score kind `acquisition_kind` of a panel or a history record.
///
/// Output: the native `BayesianScoreKind`; an absent key or None keeps the native default
/// `acquisition`. Errors: `ValueError("acquisition_kind must be acquisition, feasibility_weighted, or
/// feasibility")` for another text. Names match under the choice-name rule of `designopt_core::choice_names`.
fn score_kind(record: &Bound<'_, PyDict>) -> PyResult<BayesianScoreKind> {
    let Some(value) = optional(record, "acquisition_kind")? else {
        return Ok(BayesianScoreKind::default());
    };
    let name: String = checked_extract(&value)?;
    BayesianScoreKind::from_name(&name).ok_or_else(|| {
        PyValueError::new_err(
            "acquisition_kind must be acquisition, feasibility_weighted, or feasibility",
        )
    })
}

/// Copy the acquisition panel mapping: `name`, optional `abbreviation` (None for a supplied
/// acquisition), optional `values` (None for the initial frame; otherwise one value per grid
/// point), optional `zero_test` (`{"scale", "scale_label"}`, or None for no test), and optional
/// `acquisition_kind` (the score of `values`; `score_kind`). `name` and `abbreviation` stay the
/// acquisition of the run for every kind.
fn acquisition_panel(record: &Bound<'_, PyDict>) -> PyResult<BayesianAcquisitionPanel> {
    check_keys(
        record,
        &[
            "name",
            "abbreviation",
            "values",
            "zero_test",
            "acquisition_kind",
        ],
    )?;
    let zero_test = match optional(record, "zero_test")? {
        Some(value) => {
            let test = value.cast::<PyDict>()?;
            check_keys(test, &["scale", "scale_label"])?;
            Some(AcquisitionZeroTest {
                scale: checked_extract(&required(test, "scale")?)?,
                scale_label: checked_extract(&required(test, "scale_label")?)?,
            })
        }
        None => None,
    };
    Ok(BayesianAcquisitionPanel {
        name: checked_extract(&required(record, "name")?)?,
        abbreviation: optional(record, "abbreviation")?
            .map(|value| checked_extract(&value))
            .transpose()?,
        values: optional(record, "values")?
            .map(|value| {
                value
                    .extract::<RealArray1>()
                    .map(|values| values.0.to_vec())
            })
            .transpose()?,
        zero_test,
        acquisition_kind: score_kind(record)?,
    })
}

/// Copy a Bayesian frame mapping into the native `BayesianFrame`.
///
/// Required keys: `title`, `design` (the grid), `mean`, `standard_deviation`, `mean_label`,
/// `earlier_designs` and `new_designs` (`[design, objective]` rows; an empty sequence for none),
/// `earlier_label`, and `acquisition`. Optional key: `objective_curve` (`{"label", "points"}`, or
/// None or absent for no curve). Unknown keys raise `ValueError`; the native frame checks values.
fn bayesian_frame(frame: &Bound<'_, PyDict>) -> PyResult<BayesianFrame> {
    check_keys(
        frame,
        &[
            "title",
            "design",
            "mean",
            "standard_deviation",
            "mean_label",
            "objective_curve",
            "earlier_designs",
            "earlier_label",
            "new_designs",
            "acquisition",
        ],
    )?;
    let objective_curve = match optional(frame, "objective_curve")? {
        Some(value) => {
            let curve = value.cast::<PyDict>()?;
            check_keys(curve, &["label", "points"])?;
            Some(BayesianCurve {
                label: checked_extract(&required(curve, "label")?)?,
                points: point_rows(curve, "points")?,
            })
        }
        None => None,
    };
    Ok(BayesianFrame {
        title: checked_extract(&required(frame, "title")?)?,
        design: vector(frame, "design")?,
        mean: vector(frame, "mean")?,
        standard_deviation: vector(frame, "standard_deviation")?,
        mean_label: checked_extract(&required(frame, "mean_label")?)?,
        objective_curve,
        earlier_designs: point_rows(frame, "earlier_designs")?,
        earlier_label: checked_extract(&required(frame, "earlier_label")?)?,
        new_designs: point_rows(frame, "new_designs")?,
        acquisition: acquisition_panel(required(frame, "acquisition")?.cast::<PyDict>()?)?,
    })
}

/// Copy a Bayesian history mapping into the native `BayesianHistory`.
///
/// Keys (all required, no others): `initial_objective_value` (a float, or None when the run has no
/// observation), `records`, and `n_iterations` (completed iterations, independent of retention).
/// Each record needs `iteration`, `objective_value` (the incumbent after the iteration; nonfinite
/// values are not drawn), and `predicted_improvement` (the candidate scores; empty when the
/// iteration scored none), and may hold `acquisition_kind` (the score of `predicted_improvement`;
/// `score_kind`). A record may hold other keys, so the `history` records of a
/// `bayesian_optimization` result pass unchanged; they are not read.
fn bayesian_history(history: &Bound<'_, PyDict>) -> PyResult<BayesianHistory> {
    check_keys(
        history,
        &["initial_objective_value", "records", "n_iterations"],
    )?;
    let mut records = Vec::new();
    for item in required(history, "records")?.try_iter()? {
        let item = item?;
        let record = item
            .cast::<PyDict>()
            .map_err(|_| PyTypeError::new_err("Bayesian history records must be mappings"))?;
        records.push(BayesianHistoryRecord {
            iteration: checked_extract(&required(record, "iteration")?)?,
            objective_value: checked_extract(&required(record, "objective_value")?)?,
            predicted_improvement: vector(record, "predicted_improvement")?,
            acquisition_kind: score_kind(record)?,
        });
    }
    Ok(BayesianHistory {
        initial_objective_value: checked_extract(&required(history, "initial_objective_value")?)?,
        records,
        n_iterations: checked_extract(&required(history, "n_iterations")?)?,
    })
}

/// Draw one Bayesian progress frame: the surrogate prediction with its 95 % band above and the
/// acquisition of the previous model below, on one design axis.
///
/// Inputs: `frame` (see `BayesianFrame`), `include_legend` (the native `BayesianFigureOptions`
/// switch), and `options` (`PlotOptions`: the prediction panel size, the title that replaces
/// `frame["title"]` when not empty, the item limit, and the text sizes; linear axes only). A panel
/// whose `acquisition_kind` is `feasibility_weighted` or `feasibility` names its score with the
/// feasibility texts (for example the vertical label `EI × PF`); the initial frame keeps the
/// acquisition texts. Output: `plotted` counts the finite grid, curve, and design points; `skipped`
/// the nonfinite curve points and designs. Errors (`ValueError`): the native frame checks, such as
/// a grid that does not increase strictly, misaligned or negative values, and a band edge that
/// overflows.
#[pyfunction(name = "bayesian_frame_svg", signature = (frame, *, include_legend=true, options=None))]
fn py_bayesian_frame_svg(
    frame: &Bound<'_, PyDict>,
    #[pyo3(from_py_with = checked_extract)] include_legend: bool,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let frame = bayesian_frame(frame)?;
    Ok(PySvgPlot {
        inner: bayesian_frame_svg(
            &frame,
            &BayesianFigureOptions { include_legend },
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}

/// Draw the scalar history of a Bayesian run: the best objective as a step line above and the
/// largest acquisition value of each iteration below, on one iteration axis.
///
/// Inputs: `history` (see `BayesianHistory`), `include_legend`, and `options` (`PlotOptions`; the
/// view chooses its panel scales, so the axes in `options` stay linear). Retention gaps break both
/// lines; a record without candidate scores breaks only the acquisition line. When a record has
/// another `acquisition_kind` than `acquisition`, the lower panel draws one series per kind present
/// (circles, diamonds, squares) and names the search score; no line joins two kinds. Output:
/// `plotted` counts the drawn points and `skipped` the points with a nonfinite value.
#[pyfunction(name = "bayesian_history_svg", signature = (history, *, include_legend=true, options=None))]
fn py_bayesian_history_svg(
    history: &Bound<'_, PyDict>,
    #[pyo3(from_py_with = checked_extract)] include_legend: bool,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let history = bayesian_history(history)?;
    Ok(PySvgPlot {
        inner: bayesian_history_svg(
            &history,
            &BayesianFigureOptions { include_legend },
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}

/// Return the points of the best-objective panel (`BayesianHistory::objective_points`):
/// `[0, initial value]` (NaN for None), then `[iteration, objective_value]` of each record, as a
/// float64 array of shape `(n_records + 1, 2)`.
#[pyfunction(name = "bayesian_history_objective_points", signature = (history))]
fn py_bayesian_history_objective_points<'py>(
    py: Python<'py>,
    history: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    Ok(points_array(
        py,
        &bayesian_history(history)?.objective_points(),
    ))
}

/// Return the points of the acquisition panel (`BayesianHistory::acquisition_points`):
/// `[iteration, largest predicted improvement]` of each record, shape `(n_records, 2)`. The
/// largest value is NaN for a record without scores and for a record with a NaN score.
#[pyfunction(name = "bayesian_history_acquisition_points", signature = (history))]
fn py_bayesian_history_acquisition_points<'py>(
    py: Python<'py>,
    history: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    Ok(points_array(
        py,
        &bayesian_history(history)?.acquisition_points(),
    ))
}

/// Return the acquisition points of each score kind present (`BayesianHistory::acquisition_series`).
///
/// Output: a list of `(kind, points)` pairs in the kind order `acquisition`, `feasibility_weighted`,
/// `feasibility`; `points` holds the `[iteration, largest score]` rows of the records of that kind,
/// shape `(n, 2)`, with the NaN rule of `bayesian_history_acquisition_points`. Kinds without a record
/// are left out, so a run without modeled feasibility gives one `acquisition` pair (none without
/// records). The history view draws each pair as its own series, so no line joins two kinds.
#[pyfunction(name = "bayesian_history_acquisition_series", signature = (history))]
fn py_bayesian_history_acquisition_series<'py>(
    py: Python<'py>,
    history: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyList>> {
    let output = PyList::empty(py);
    for (kind, points) in bayesian_history(history)?.acquisition_series() {
        output.append((kind.as_str(), points_array(py, &points)))?;
    }
    Ok(output)
}

/// Return the line segments of a history point list (`BayesianHistory::segments`) as lists of
/// zero-based row indices.
///
/// Input: points of shape `(n, 2)`, `[iteration, value]` rows. A segment is a maximal run of finite
/// rows whose neighboring iteration numbers differ by exactly one; a row with a nonfinite entry
/// belongs to no segment, and a segment of one row is drawn as a marker only.
#[pyfunction(name = "bayesian_history_segments", signature = (points))]
fn py_bayesian_history_segments(points: RealArray2) -> PyResult<Vec<Vec<usize>>> {
    if points.0.ncols() != 2 {
        return Err(PyValueError::new_err(
            "points must hold [iteration, value] rows with two columns",
        ));
    }
    let rows: Vec<[f64; 2]> = points
        .0
        .rows()
        .into_iter()
        .map(|row| [row[0], row[1]])
        .collect();
    Ok(BayesianHistory::segments(&rows))
}

/// Return whether the best-objective panel of `bayesian_history_svg` uses a logarithmic axis
/// (`BayesianHistory::objective_axis_is_logarithmic`): at least two finite values, all finite
/// values positive, and the largest more than 100 times the smallest.
#[pyfunction(name = "bayesian_history_objective_axis_is_logarithmic", signature = (history))]
fn py_bayesian_history_objective_axis_is_logarithmic(
    history: &Bound<'_, PyDict>,
) -> PyResult<bool> {
    Ok(bayesian_history(history)?.objective_axis_is_logarithmic())
}

/// Register the Bayesian frame and history views and the history inspection helpers.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_bayesian_frame_svg, module)?)?;
    module.add_function(wrap_pyfunction!(py_bayesian_history_svg, module)?)?;
    module.add_function(wrap_pyfunction!(
        py_bayesian_history_objective_points,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        py_bayesian_history_acquisition_points,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        py_bayesian_history_acquisition_series,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(py_bayesian_history_segments, module)?)?;
    module.add_function(wrap_pyfunction!(
        py_bayesian_history_objective_axis_is_logarithmic,
        module
    )?)?;
    Ok(())
}
