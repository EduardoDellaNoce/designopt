//! Bind the surrogate-model figures: model sections, top-down learning progress, cross-validation
//! predictions, and classifier training data.

use super::plotting::{PySvgPlot, axes_options, check_keys, figure_options, required};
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

/// Message of a malformed section prediction (`RuntimeError`).
const SECTION_SHAPE: &str =
    "section predictions must be finite, with one row per query design and one column per measure";
/// Message of a malformed progress prediction (`RuntimeError`).
const PROGRESS_SHAPE: &str =
    "progress predictions must be finite, with one row per query design and one column per measure";

/// Copy one prediction matrix of a callable reply; an array that is not two-dimensional raises
/// `RuntimeError(message)`.
fn reply_matrix(value: &Bound<'_, PyAny>, message: &str) -> PyResult<Array2<f64>> {
    value
        .extract::<RealArrayDyn>()?
        .0
        .into_dimensionality::<Ix2>()
        .map_err(|_| PyRuntimeError::new_err(message.to_string()))
}

/// Read the reply of a section `predict` call; `surrogate_sections_svg` documents the accepted
/// replies.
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

/// Parse the `options` mapping of `surrogate_sections_svg`; omitted keys keep the native defaults.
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

/// Draw one-variable sections of a model through the column mean of its training designs.
///
/// The figure has one panel per selected measure (rows) and design variable (columns). The model is
/// queried through the Python callable `predict`, so any model works.
///
/// Parameters:
/// - `training_designs`, `training_measures` (2D arrays of float): finite, with equal row counts.
/// - `predict` (callable): takes a query matrix with the columns of `training_designs`. It runs
///   exactly once per selected variable, with `interpolation_points` rows, so
///   `predict=surrogate.predict` works directly. It returns one of:
///   - a `Prediction`; its `uncertainty_kind` "response" means the deviations include observation
///     noise, "latent" means they do not, and None means unknown;
///   - a mapping with `mean`, the optional `standard_deviation` (None when the model reports no
///     uncertainty), and the optional `includes_observation_noise` (True, False, or None).
/// - `options` (dict or None): the fields of the native `SectionPlotOptions` (designopt-plotting),
///   which documents their meanings and defaults: `interpolation_points`, `design_variable_names`,
///   `measure_names`, `show_uncertainty`, `variable_indices`, `measure_indices`, `panel_width`,
///   `panel_height`, and `max_points`.
///
/// Returns: an `SvgPlot`. `plotted` counts the training points over all panels; `skipped` is 0.
///
/// Raises:
/// - `ValueError`: invalid options or arrays, before the first call; an unknown option
///   (`unknown section plot option: <name>`); or an unknown key in a reply mapping.
/// - `TypeError`: `predict` is not callable, or it returns another kind or a non-real array.
/// - `RuntimeError`: a malformed prediction (not two-dimensional, not finite, or not one row per
///   query design and one column per measure).
///
/// The first exception of `predict` is raised unchanged.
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

/// Parse the `options` mapping of `top_down_iteration_progress_svg`; omitted keys keep the native
/// defaults.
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

/// Copy one round mapping of `top_down_iteration_progress_svg`.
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
/// A round with a snapshot shows where its pre-update model predicts the limits. A round without a
/// snapshot shows the measured designs only.
///
/// Parameters:
/// - `history` (dict): the learning history, with keys:
///   - `design_space`: a `DesignBox` of two or three variables.
///   - `lower_limits`, `upper_limits`: one value per measure; `-inf` or `+inf` marks an absent
///     limit.
///   - `initial_designs` (optional; None or absent when not recorded).
///   - `rounds`: a list of mappings with `iteration` (one-based), `selected_designs` (shape `(0,
///     d)` for a round without a novel design), and the optional `snapshot`. A snapshot is None or
///     absent when the round keeps no model state; otherwise it is a mapping with
///     `training_designs`, the optional `training_measures`, and the callable `predict`. `predict`
///     takes consecutive grid rows, at most `prediction_batch_size` per call, and returns the mean
///     prediction with shape `(rows, measures)`.
/// - `options` (dict or None): the fields of the native `ProgressPlotOptions` (designopt-plotting),
///   which documents their meanings and defaults: `interpolation_points`, `isosurface_points`,
///   `plot_domain` ("training" or "design_space"), `measure_indices`, `iterations`,
///   `design_variable_names`, `measure_names`, `equal_aspect`, `slices`, `max_columns`,
///   `maximum_figures`, `prediction_batch_size`, `width`, `height`, `slice_width`, and
///   `max_points`.
///
/// Returns: a list of `{iteration, measure_index, model_available, plot}` mappings.
///
/// Raises:
/// - `ValueError`: invalid options or inputs, before any prediction, or an unknown key
///   (`unknown progress plot option: <name>`).
/// - `TypeError`: a `predict` that is not callable.
/// - `RuntimeError`: a malformed prediction.
///
/// The first exception of a callable is raised unchanged.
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

/// Parse the `options` mapping of `cross_validation_svg`; omitted keys keep the native defaults.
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

/// Copy `r_squared` and `rmse` of one metrics mapping; other keys are not read.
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

/// Compare held-out predictions with observations: one panel per measure, or per measure and fold.
///
/// The fields of a `cross_validate` result pass unchanged. The metrics are drawn as supplied and
/// never recomputed.
///
/// Parameters:
/// - `true_measures`, `predictions` (2D arrays of float): one shape, one row per held-out design.
/// - `fold_index` (array of int): the zero-based fold of each row.
/// - `metrics` (mapping): the pooled metrics. Only `r_squared` and `rmse` (one value per measure)
///   are read, so a `RegressionMetrics` record passes unchanged.
/// - `fold_metrics` (sequence): one metrics mapping or None per fold.
/// - `options` (dict or None): the fields of the native `CrossValidationPlotOptions`
///   (designopt-plotting), which documents their meanings and defaults: `panels` ("pooled" or
///   "per-fold"), `measure_names`, `show_reference_line`, `show_metrics`, `show_residuals`,
///   `max_columns`, `panel_width`, `panel_height`, and `max_points`.
///
/// Returns: an `SvgPlot`. `plotted` counts the drawn markers, and `skipped` counts the omitted
/// markers (a row or residual that is not finite).
///
/// Raises:
/// - `ValueError`: a shape, count, or layout error, or an unknown key
///   (`unknown cross-validation plot option: <name>`).
/// - `TypeError`: a metrics value that is not a mapping.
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

/// Copy classifier labels and the positive class; `classifier_training_svg` documents the kind
/// rules.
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

/// Draw two-column classifier training designs.
///
/// The accepted group (the rows whose label equals the positive class) is drawn as green circles,
/// the other rows as red crosses, and the support vectors as rings.
///
/// Parameters:
/// - `samples` (2D array of float): finite, with two columns.
/// - `labels` (array): one label per row, flattened in row-major order. A Boolean array is Boolean;
///   an integer, unsigned, or float array is numeric (copied as float64); a `str` array or an
///   object array of `str` values is text.
/// - `positive_class` (None or a label value): a value of the kind of the labels; a NumPy scalar
///   counts as its Python value, and a `bool` is not numeric. None selects True, the largest
///   number, or the last text in code-point order.
/// - `support_vectors` (2D array of float or None): finite, with two columns.
/// - `figure` (dict or None): the figure options.
/// - `axes` (dict or None): the axes options; linear axes only.
///
/// Returns: an `SvgPlot`. `plotted` counts the training rows; `skipped` is 0.
///
/// Raises:
/// - `TypeError`: labels of another kind ("labels must be Boolean, numeric, or text"), or a
///   positive class of another kind ("positive_class must have the type of the labels").
/// - `ValueError`: a label count other than the row count, a NaN label, or a positive class that
///   equals no label.
#[pyfunction(name = "classifier_training_svg", signature = (samples, labels, *, positive_class=None, support_vectors=None, figure=None, axes=None))]
fn py_classifier_training_svg(
    samples: RealArray2,
    labels: &Bound<'_, PyAny>,
    positive_class: Option<&Bound<'_, PyAny>>,
    support_vectors: Option<RealArray2>,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let labels = label_arrays(labels, positive_class)?;
    let figure = figure_options(figure)?;
    let axes = axes_options(axes)?;
    let support = support_vectors.as_ref().map(|vectors| vectors.as_array());
    Ok(PySvgPlot {
        inner: with_class_labels(&labels, |labels| {
            classifier_training_svg(samples.as_array(), labels, support, None, &figure, &axes)
        })?,
    })
}

/// Convert three-column classifier training designs into a 3D scene.
///
/// The scene draws the support vectors first (grey, larger), then the accepted rows (green) and the
/// rejected rows (red crosses), with one legend entry per group. Render it with `Scene3d.svg`.
///
/// Parameters and errors are as for `classifier_training_svg`, with three columns and without
/// `figure` and `axes`.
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
