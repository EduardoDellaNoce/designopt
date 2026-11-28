//! Bind the surrogate-model figures: one-variable model sections, top-down learning progress,
//! held-out cross-validation predictions, and classifier training data.
//!
//! The section and progress figures query the model through a Python callable, so the native
//! crate needs no surrogate types. The first exception of a callable is kept and raised unchanged
//! after the native call; a reply of the wrong kind or shape raises a clear error through the same
//! channel. The cross-validation and classifier figures draw supplied results only.

use super::plotting::{PySvgPlot, check_keys, plot_options, required};
use super::plotting_population::optional;
use super::plotting_scene::PyScene3d;
use super::scalars::checked_extract;
use super::surrogate::PyPrediction;
use super::{PyDesignBox, RealArray1, RealArray2, RealArrayDyn, callback_failure, native_error};
use designopt_plotting::*;
use designopt_surrogate::UncertaintyKind;
use ndarray::{Array1, Array2, ArrayView2, Ix2};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString};
use std::cell::RefCell;

/// Native text of a malformed section prediction (an `Evaluation` error, `RuntimeError`).
const SECTION_SHAPE: &str =
    "section predictions must be finite, with one row per query design and one column per measure";
/// Native text of a malformed progress prediction (an `Evaluation` error, `RuntimeError`).
const PROGRESS_SHAPE: &str =
    "progress predictions must be finite, with one row per query design and one column per measure";

/// Copy one prediction matrix of a callable reply; an array that is not two-dimensional raises
/// `RuntimeError(message)`, the native text of a malformed prediction.
fn reply_matrix(value: &Bound<'_, PyAny>, message: &str) -> PyResult<Array2<f64>> {
    value
        .extract::<RealArrayDyn>()?
        .0
        .into_dimensionality::<Ix2>()
        .map_err(|_| PyRuntimeError::new_err(message.to_string()))
}

/// Read the reply of a section `predict` call.
///
/// Input: a `Prediction` object (its `uncertainty_kind` `"response"` maps to
/// `includes_observation_noise=True`, `"latent"` to False, and None to None), or a mapping with
/// `mean`, optional `standard_deviation` (None when the model reports no uncertainty), and optional
/// `includes_observation_noise` (True, False, or None). Errors: `TypeError` for another kind or an
/// array kind that is not real, `ValueError` for an unknown mapping key, and `RuntimeError` for an
/// array that is not two-dimensional. The native figure checks the shapes and values.
fn section_prediction(value: &Bound<'_, PyAny>) -> PyResult<SectionPrediction> {
    if let Ok(prediction) = value.cast::<PyPrediction>() {
        let inner = &prediction.get().inner;
        return Ok(SectionPrediction {
            mean: inner.mean.clone(),
            standard_deviation: inner.standard_deviation.clone(),
            includes_observation_noise: inner
                .uncertainty_kind
                .map(|kind| kind == UncertaintyKind::Response),
        });
    }
    let Ok(record) = value.cast::<PyDict>() else {
        return Err(PyTypeError::new_err(
            "predict must return a Prediction or a mapping with mean, standard_deviation, and includes_observation_noise",
        ));
    };
    check_keys(
        record,
        &["mean", "standard_deviation", "includes_observation_noise"],
    )?;
    Ok(SectionPrediction {
        mean: reply_matrix(&required(record, "mean")?, SECTION_SHAPE)?,
        standard_deviation: optional(record, "standard_deviation")?
            .map(|value| reply_matrix(&value, SECTION_SHAPE))
            .transpose()?,
        includes_observation_noise: optional(record, "includes_observation_noise")?
            .map(|value| checked_extract(&value))
            .transpose()?,
    })
}

/// Parse the `options` mapping of `surrogate_sections_svg` into `SectionPlotOptions`; omitted keys
/// keep the native defaults. Unknown keys raise `ValueError("unknown section plot option: {name}")`.
fn section_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<SectionPlotOptions> {
    let mut result = SectionPlotOptions::default();
    for (key, value) in options.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "interpolation_points" => result.interpolation_points = checked_extract(&value)?,
            "design_variable_names" => result.design_variable_names = checked_extract(&value)?,
            "measure_names" => result.measure_names = checked_extract(&value)?,
            "show_uncertainty" => result.show_uncertainty = checked_extract(&value)?,
            "variable_indices" => result.variable_indices = checked_extract(&value)?,
            "measure_indices" => result.measure_indices = checked_extract(&value)?,
            "panel_width" => result.panel_width = checked_extract(&value)?,
            "panel_height" => result.panel_height = checked_extract(&value)?,
            "max_points" => result.max_points = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown section plot option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Draw one-variable sections of a model through the column mean of its training designs: one
/// panel per selected measure (rows) and design variable (columns).
///
/// Inputs: finite `training_designs` and `training_measures` with equal row counts, the callable
/// `predict` (it takes a query matrix with the columns of `training_designs` and returns a
/// `Prediction` or a mapping; see `SectionPrediction`), and `options` (`SectionPlotOptions` keys).
/// `predict` runs exactly once per selected variable with `interpolation_points` rows, so
/// `predict=surrogate.predict` works directly. Output: `plotted` counts the training points over
/// all panels; `skipped` is 0. Errors: `ValueError` before the first call for invalid options and
/// arrays; `TypeError` when `predict` is not callable or returns another kind; `RuntimeError` for a
/// malformed prediction. The first exception of `predict` is raised unchanged.
#[pyfunction(name = "surrogate_sections_svg", signature = (training_designs, training_measures, predict, *, options=None))]
fn py_surrogate_sections_svg(
    py: Python<'_>,
    training_designs: RealArray2,
    training_measures: RealArray2,
    predict: Bound<'_, PyAny>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    if !predict.is_callable() {
        return Err(PyTypeError::new_err("predict must be callable"));
    }
    let options = section_options(options)?;
    let errors = RefCell::new(None);
    let mut query = |designs: ArrayView2<'_, f64>| -> designopt_core::Result<SectionPrediction> {
        let reply = predict
            .call1((designs.to_owned().into_pyarray(py),))
            .and_then(|value| section_prediction(&value));
        match reply {
            Ok(prediction) => Ok(prediction),
            Err(error) => callback_failure(&errors, error),
        }
    };
    let result = surrogate_sections_svg(
        training_designs.as_array(),
        training_measures.as_array(),
        &mut query,
        &options,
    );
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    Ok(PySvgPlot {
        inner: result.map_err(native_error)?,
    })
}

/// Parse the `options` mapping of `top_down_iteration_progress_svg` into `ProgressPlotOptions`;
/// omitted keys keep the native defaults. `plot_domain` takes `"training"` or `"design_space"`
/// (`PlotDomain::from_name`). Unknown keys raise
/// `ValueError("unknown progress plot option: {name}")`.
fn progress_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<ProgressPlotOptions> {
    let mut result = ProgressPlotOptions::default();
    for (key, value) in options.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "interpolation_points" => result.interpolation_points = checked_extract(&value)?,
            "isosurface_points" => result.isosurface_points = checked_extract(&value)?,
            "plot_domain" => {
                let name: String = checked_extract(&value)?;
                result.plot_domain = PlotDomain::from_name(&name).ok_or_else(|| {
                    PyValueError::new_err("plot_domain must be training or design_space")
                })?;
            }
            "measure_indices" => result.measure_indices = checked_extract(&value)?,
            "iterations" => result.iterations = checked_extract(&value)?,
            "design_variable_names" => result.design_variable_names = checked_extract(&value)?,
            "measure_names" => result.measure_names = checked_extract(&value)?,
            "equal_aspect" => result.equal_aspect = checked_extract(&value)?,
            "slices" => result.slices = checked_extract(&value)?,
            "max_columns" => result.max_columns = checked_extract(&value)?,
            "maximum_figures" => result.maximum_figures = checked_extract(&value)?,
            "prediction_batch_size" => result.prediction_batch_size = checked_extract(&value)?,
            "width" => result.width = checked_extract(&value)?,
            "height" => result.height = checked_extract(&value)?,
            "slice_width" => result.slice_width = checked_extract(&value)?,
            "max_points" => result.max_points = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown progress plot option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Copied arrays of one round snapshot and its prediction callable.
struct SnapshotArrays<'py> {
    training_designs: Array2<f64>,
    training_measures: Option<Array2<f64>>,
    predict: Bound<'py, PyAny>,
}

/// Copied arrays of one learning round.
struct RoundArrays<'py> {
    iteration: usize,
    selected_designs: Array2<f64>,
    snapshot: Option<SnapshotArrays<'py>>,
}

/// Copy one round mapping: `iteration` (one-based), `selected_designs` (shape `(0, d)` for a round
/// without a novel design), and optional `snapshot` (None or absent when the record keeps no model
/// state) with `training_designs`, optional `training_measures`, and the callable `predict`.
/// Unknown keys raise `ValueError`; a `predict` that is not callable raises `TypeError`.
fn round_arrays<'py>(round: &Bound<'py, PyDict>) -> PyResult<RoundArrays<'py>> {
    check_keys(round, &["iteration", "selected_designs", "snapshot"])?;
    let snapshot = match optional(round, "snapshot")? {
        Some(value) => {
            let snapshot = value.cast::<PyDict>()?;
            check_keys(
                snapshot,
                &["training_designs", "training_measures", "predict"],
            )?;
            let predict = required(snapshot, "predict")?;
            if !predict.is_callable() {
                return Err(PyTypeError::new_err("predict must be callable"));
            }
            Some(SnapshotArrays {
                training_designs: required(snapshot, "training_designs")?
                    .extract::<RealArray2>()?
                    .0,
                training_measures: optional(snapshot, "training_measures")?
                    .map(|value| value.extract::<RealArray2>().map(|array| array.0))
                    .transpose()?,
                predict,
            })
        }
        None => None,
    };
    Ok(RoundArrays {
        iteration: checked_extract(&required(round, "iteration")?)?,
        selected_designs: required(round, "selected_designs")?
            .extract::<RealArray2>()?
            .0,
        snapshot,
    })
}

/// Convert one native progress figure into `{iteration, measure_index, model_available, plot}`.
fn progress_figure<'py>(py: Python<'py>, figure: ProgressFigure) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("iteration", figure.iteration)?;
    result.set_item("measure_index", figure.measure_index)?;
    result.set_item("model_available", figure.model_available)?;
    result.set_item("plot", PySvgPlot { inner: figure.plot })?;
    Ok(result)
}

/// Draw the top-down learning progress: one figure per selected measure and selected round.
///
/// Inputs: `history`, a mapping with `design_space` (a `DesignBox` of two or three variables),
/// `lower_limits` and `upper_limits` (one per measure; `-inf` or `+inf` marks an absent limit),
/// optional `initial_designs` (None or absent), and `rounds` (see `round_arrays`); and `options`
/// (`ProgressPlotOptions` keys). A round with a snapshot shows where its pre-update model predicts
/// the limits; its `predict` takes consecutive grid rows (at most `prediction_batch_size` per call)
/// and returns the mean prediction, shape `(rows, measures)`. A round without a snapshot shows the
/// measured designs only. Output: a list of `{iteration, measure_index, model_available, plot}`.
/// Errors: `ValueError` before any prediction for invalid options and inputs; `TypeError` for a
/// `predict` that is not callable; `RuntimeError` for a malformed prediction. The first exception
/// of a callable is raised unchanged.
#[pyfunction(name = "top_down_iteration_progress_svg", signature = (history, *, options=None))]
fn py_top_down_iteration_progress_svg<'py>(
    py: Python<'py>,
    history: &Bound<'py, PyDict>,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyList>> {
    check_keys(
        history,
        &[
            "design_space",
            "lower_limits",
            "upper_limits",
            "initial_designs",
            "rounds",
        ],
    )?;
    let design_space = required(history, "design_space")?.extract::<PyRef<'_, PyDesignBox>>()?;
    let lower_limits = required(history, "lower_limits")?
        .extract::<RealArray1>()?
        .0
        .to_vec();
    let upper_limits = required(history, "upper_limits")?
        .extract::<RealArray1>()?
        .0
        .to_vec();
    let initial_designs = optional(history, "initial_designs")?
        .map(|value| value.extract::<RealArray2>().map(|array| array.0))
        .transpose()?;
    let mut rounds = Vec::new();
    for round in required(history, "rounds")?.try_iter()? {
        rounds.push(round_arrays(round?.cast::<PyDict>()?)?);
    }
    let options = progress_options(options)?;
    let errors = RefCell::new(None);
    // One prediction closure per snapshot; each keeps the first exception of any callable.
    let mut predictors: Vec<Option<_>> = rounds
        .iter()
        .map(|round| {
            round.snapshot.as_ref().map(|snapshot| {
                let errors = &errors;
                move |designs: ArrayView2<'_, f64>| -> designopt_core::Result<Array2<f64>> {
                    let reply = snapshot
                        .predict
                        .call1((designs.to_owned().into_pyarray(py),))
                        .and_then(|value| reply_matrix(&value, PROGRESS_SHAPE));
                    match reply {
                        Ok(mean) => Ok(mean),
                        Err(error) => callback_failure(errors, error),
                    }
                }
            })
        })
        .collect();
    let native_rounds: Vec<ProgressRound<'_>> =
        rounds
            .iter()
            .zip(predictors.iter_mut())
            .map(|(round, predictor)| ProgressRound {
                iteration: round.iteration,
                selected_designs: round.selected_designs.view(),
                snapshot: round.snapshot.as_ref().zip(predictor.as_mut()).map(
                    |(snapshot, predict)| ProgressSnapshot {
                        training_designs: snapshot.training_designs.view(),
                        training_measures: snapshot.training_measures.as_ref().map(|m| m.view()),
                        predict,
                    },
                ),
            })
            .collect();
    let mut native_history = ProgressHistory {
        design_space: &design_space.inner,
        lower_limits: &lower_limits,
        upper_limits: &upper_limits,
        initial_designs: initial_designs.as_ref().map(|designs| designs.view()),
        rounds: native_rounds,
    };
    let result = top_down_iteration_progress_svg(&mut native_history, &options);
    drop(native_history);
    if let Some(error) = errors.borrow_mut().take() {
        return Err(error);
    }
    let figures = PyList::empty(py);
    for figure in result.map_err(native_error)? {
        figures.append(progress_figure(py, figure)?)?;
    }
    Ok(figures)
}

/// Parse the `options` mapping of `cross_validation_svg` into `CrossValidationPlotOptions`;
/// omitted keys keep the native defaults. `panels` takes `"pooled"` or `"per-fold"`
/// (`CrossValidationPanels::from_name`). Unknown keys raise
/// `ValueError("unknown cross-validation plot option: {name}")`.
fn cross_validation_options(
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<CrossValidationPlotOptions> {
    let mut result = CrossValidationPlotOptions::default();
    for (key, value) in options.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "panels" => {
                let name: String = checked_extract(&value)?;
                result.panels = CrossValidationPanels::from_name(&name)
                    .ok_or_else(|| PyValueError::new_err("panels must be pooled or per-fold"))?;
            }
            "measure_names" => result.measure_names = checked_extract(&value)?,
            "show_reference_line" => result.show_reference_line = checked_extract(&value)?,
            "show_metrics" => result.show_metrics = checked_extract(&value)?,
            "show_residuals" => result.show_residuals = checked_extract(&value)?,
            "max_columns" => result.max_columns = checked_extract(&value)?,
            "panel_width" => result.panel_width = checked_extract(&value)?,
            "panel_height" => result.panel_height = checked_extract(&value)?,
            "max_points" => result.max_points = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown cross-validation plot option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Copy the two displayed metrics of one regression metrics mapping: `r_squared` and `rmse`, one
/// value per measure. Other keys are not read, so a `RegressionMetrics` record of `cross_validate`
/// passes unchanged. A value that is not a mapping raises `TypeError`.
fn metric_arrays(value: &Bound<'_, PyAny>) -> PyResult<(Array1<f64>, Array1<f64>)> {
    let record = value.cast::<PyDict>().map_err(|_| {
        PyTypeError::new_err("regression metrics must be mappings with r_squared and rmse")
    })?;
    Ok((
        required(record, "r_squared")?.extract::<RealArray1>()?.0,
        required(record, "rmse")?.extract::<RealArray1>()?.0,
    ))
}

/// Borrow copied `(r_squared, rmse)` arrays as the native metrics view.
fn metrics_view((r_squared, rmse): &(Array1<f64>, Array1<f64>)) -> RegressionMetricsView<'_> {
    RegressionMetricsView {
        r_squared: r_squared.view(),
        rmse: rmse.view(),
    }
}

/// Compare held-out predictions with observations: one panel per measure, or one panel per
/// measure and fold.
///
/// Inputs: `true_measures` and `predictions` of one shape (one row per held-out design),
/// `fold_index` (the zero-based fold of each row), `metrics` (the pooled metrics), `fold_metrics`
/// (one metrics mapping or None per fold), and `options` (`CrossValidationPlotOptions` keys). The
/// fields of a `cross_validate` result pass unchanged. The metrics are displayed as supplied, never
/// recomputed. Output: `plotted` counts the drawn markers and `skipped` the omitted markers (a row
/// or residual that is not finite). Errors (`ValueError`): the native shape, count, and layout
/// checks.
#[pyfunction(name = "cross_validation_svg", signature = (true_measures, predictions, fold_index, metrics, fold_metrics, *, options=None))]
fn py_cross_validation_svg(
    true_measures: RealArray2,
    predictions: RealArray2,
    #[pyo3(from_py_with = checked_extract)] fold_index: Vec<usize>,
    metrics: &Bound<'_, PyAny>,
    fold_metrics: &Bound<'_, PyAny>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let pooled = metric_arrays(metrics)?;
    let mut folds = Vec::new();
    for item in fold_metrics.try_iter()? {
        let item = item?;
        folds.push(if item.is_none() {
            None
        } else {
            Some(metric_arrays(&item)?)
        });
    }
    let fold_views: Vec<Option<RegressionMetricsView<'_>>> = folds
        .iter()
        .map(|fold| fold.as_ref().map(metrics_view))
        .collect();
    let data = CrossValidationData {
        true_measures: true_measures.as_array(),
        predictions: predictions.as_array(),
        fold_index: &fold_index,
        metrics: metrics_view(&pooled),
        fold_metrics: &fold_views,
    };
    Ok(PySvgPlot {
        inner: cross_validation_svg(&data, &cross_validation_options(options)?)
            .map_err(native_error)?,
    })
}

/// Owned classifier training labels of one kind and the optional positive class.
enum LabelArrays {
    Boolean(Vec<bool>, Option<bool>),
    Numeric(Vec<f64>, Option<f64>),
    Text(Vec<String>, Option<String>),
}

/// Copy classifier labels and the positive class, with the DesignOptPy kind rules.
///
/// Inputs: `labels` of any shape (flattened in row-major order) and `positive_class` (None, or a
/// value of the kind of the labels; a NumPy scalar counts as its Python value). Kinds: a Boolean
/// array is Boolean, an integer, unsigned, or float array is numeric (copied as float64), and a
/// `str` array or an object array of `str` values is text. Errors (`TypeError`): labels of another
/// kind (`labels must be Boolean, numeric, or text`) and a positive class of another kind
/// (`positive_class must have the type of the labels`; a `bool` is not numeric).
fn label_arrays(
    labels: &Bound<'_, PyAny>,
    positive_class: Option<&Bound<'_, PyAny>>,
) -> PyResult<LabelArrays> {
    let py = labels.py();
    let numpy = PyModule::import(py, "numpy")?;
    let values = numpy
        .call_method1("asarray", (labels,))?
        .call_method1("reshape", (-1,))?;
    let kind: String = values.getattr("dtype")?.getattr("kind")?.extract()?;
    let unsupported = || PyTypeError::new_err("labels must be Boolean, numeric, or text");
    let chosen = match positive_class {
        Some(value) if value.is_instance(&numpy.getattr("generic")?)? => {
            Some(value.call_method0("item")?)
        }
        Some(value) => Some(value.clone()),
        None => None,
    };
    let mismatch = || PyTypeError::new_err("positive_class must have the type of the labels");
    match kind.as_str() {
        "b" => {
            let class = match &chosen {
                Some(value) if value.is_instance_of::<PyBool>() => Some(value.extract()?),
                Some(_) => return Err(mismatch()),
                None => None,
            };
            Ok(LabelArrays::Boolean(
                values.call_method0("tolist")?.extract()?,
                class,
            ))
        }
        "i" | "u" | "f" => {
            let class = match &chosen {
                Some(value)
                    if !value.is_instance_of::<PyBool>()
                        && (value.is_instance_of::<PyInt>()
                            || value.is_instance_of::<PyFloat>()) =>
                {
                    Some(value.extract::<f64>()?)
                }
                Some(_) => return Err(mismatch()),
                None => None,
            };
            Ok(LabelArrays::Numeric(
                values
                    .call_method1("astype", ("float64",))?
                    .call_method0("tolist")?
                    .extract()?,
                class,
            ))
        }
        "U" | "O" => {
            let text: Vec<String> = values
                .call_method0("tolist")?
                .extract()
                .map_err(|_| unsupported())?;
            let class = match &chosen {
                Some(value) if value.is_instance_of::<PyString>() => Some(value.extract()?),
                Some(_) => return Err(mismatch()),
                None => None,
            };
            Ok(LabelArrays::Text(text, class))
        }
        _ => Err(unsupported()),
    }
}

/// Call `draw` with the native `ClassLabels` view of copied labels.
fn with_class_labels<T>(
    labels: &LabelArrays,
    draw: impl FnOnce(ClassLabels<'_>) -> designopt_core::Result<T>,
) -> PyResult<T> {
    match labels {
        LabelArrays::Boolean(labels, positive_class) => draw(ClassLabels::Boolean {
            labels,
            positive_class: *positive_class,
        }),
        LabelArrays::Numeric(labels, positive_class) => draw(ClassLabels::Numeric {
            labels,
            positive_class: *positive_class,
        }),
        LabelArrays::Text(labels, positive_class) => {
            let texts: Vec<&str> = labels.iter().map(String::as_str).collect();
            draw(ClassLabels::Text {
                labels: &texts,
                positive_class: positive_class.as_deref(),
            })
        }
    }
    .map_err(native_error)
}

/// Draw two-column classifier training designs: the accepted group (the rows whose label equals
/// the positive class) as green circles, the other rows as red crosses, and optional
/// support-vector rings.
///
/// Inputs: finite `samples` with two columns, one label per row (Boolean, numeric, or text; see
/// `label_arrays`), `positive_class` (None selects True, the largest number, or the last text in
/// code-point order), optional finite `support_vectors` with two columns, and `options`
/// (`PlotOptions`; linear axes only). Output: `plotted` counts the training rows; `skipped` is 0.
/// Errors: `TypeError` for a label or class kind mismatch; `ValueError` for the native checks, such
/// as a label count other than the row count, a NaN label, and a positive class that equals no
/// label.
#[pyfunction(name = "classifier_training_svg", signature = (samples, labels, *, positive_class=None, support_vectors=None, options=None))]
fn py_classifier_training_svg(
    samples: RealArray2,
    labels: &Bound<'_, PyAny>,
    positive_class: Option<&Bound<'_, PyAny>>,
    support_vectors: Option<RealArray2>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let labels = label_arrays(labels, positive_class)?;
    let plot = plot_options(options)?;
    let support = support_vectors.as_ref().map(|vectors| vectors.as_array());
    Ok(PySvgPlot {
        inner: with_class_labels(&labels, |labels| {
            classifier_training_svg(samples.as_array(), labels, support, &plot)
        })?,
    })
}

/// Convert three-column classifier training designs into a scene: support-vector points first
/// (grey, larger), then the accepted rows (green) and the rejected rows (red, drawn as crosses),
/// with one legend entry per group. Render it with `Scene3d.svg`.
///
/// Inputs: as `classifier_training_svg` with three columns and without `options`. Errors: as
/// `classifier_training_svg`.
#[pyfunction(name = "classifier_training_scene", signature = (samples, labels, *, positive_class=None, support_vectors=None))]
fn py_classifier_training_scene(
    samples: RealArray2,
    labels: &Bound<'_, PyAny>,
    positive_class: Option<&Bound<'_, PyAny>>,
    support_vectors: Option<RealArray2>,
) -> PyResult<PyScene3d> {
    let labels = label_arrays(labels, positive_class)?;
    let support = support_vectors.as_ref().map(|vectors| vectors.as_array());
    Ok(PyScene3d {
        inner: with_class_labels(&labels, |labels| {
            classifier_training_scene(samples.as_array(), labels, support)
        })?,
    })
}

/// Register the surrogate section, learning-progress, cross-validation, and classifier figures.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_surrogate_sections_svg, module)?)?;
    module.add_function(wrap_pyfunction!(
        py_top_down_iteration_progress_svg,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(py_cross_validation_svg, module)?)?;
    module.add_function(wrap_pyfunction!(py_classifier_training_svg, module)?)?;
    module.add_function(wrap_pyfunction!(py_classifier_training_scene, module)?)?;
    Ok(())
}
