//! Bind the batch figures of several SSO runs: the batch comparison views, the one-option
//! sensitivity view, the measure scale of their axes, and the text and folder rules of case IDs.
//!
//! Each function copies plain Python records and draws them; no function runs a batch. A batch
//! run holds a run history with the field names of `sso_metric_views` (`SsoRunHistory`).

use super::native_error;
use super::plotting::{PySvgPlot, check_keys, required};
use super::plotting_sso::{figure_column, named_plots, present, sso_run_history};
use super::scalars::checked_extract;
use designopt_plotting::SsoRunHistory;
use designopt_plotting::batch::{
    BatchFigureRun, BatchMeasureScale, BatchViewOptions, SensitivityPoint, SensitivityView,
    batch_comparison_svgs, batch_sensitivity_svg, export_component, identifier,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Parse a measure scale mapping over `BatchMeasureScale::default()` (the raw scale: no
/// normalization, the labels "measure V" and "last measure V", the measure note, and no guide).
///
/// Keys: `normalization` (a finite positive divisor of the measures, or None), `history_label`,
/// `final_label`, `notes` (caption lines, in order), and `measure_reference` (`(value, name)` of a
/// dashed guide line, or None). Unknown keys raise `ValueError("unknown batch measure scale
/// option: <name>")`; the native views check the values.
fn measure_scale(scale: Option<&Bound<'_, PyDict>>) -> PyResult<BatchMeasureScale> {
    let mut result = BatchMeasureScale::default();
    for (key, value) in scale.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "normalization" => result.normalization = checked_extract(&value)?,
            "history_label" => result.history_label = checked_extract(&value)?,
            "final_label" => result.final_label = checked_extract(&value)?,
            "notes" => result.notes = checked_extract(&value)?,
            "measure_reference" => result.measure_reference = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown batch measure scale option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Convert a native measure scale to the mapping that `measure_scale` reads, with every field.
fn measure_scale_to_python<'py>(
    py: Python<'py>,
    scale: &BatchMeasureScale,
) -> PyResult<Bound<'py, PyDict>> {
    let output = PyDict::new(py);
    output.set_item("normalization", scale.normalization)?;
    output.set_item("history_label", &scale.history_label)?;
    output.set_item("final_label", &scale.final_label)?;
    output.set_item("notes", scale.notes.clone())?;
    output.set_item("measure_reference", scale.measure_reference.clone())?;
    Ok(output)
}

/// Return the measure scale of a component batch whose measures are divided by a box measure.
///
/// Inputs: `normalization`, the box measure (the views reject a value that is not finite and
/// positive), and `source`, where it comes from, such as "returned box measure". Output: the
/// `BatchMeasureScale` mapping of the native `BatchMeasureScale::relative`: the labels "relative
/// measure\nV / V_box" and "last relative measure\nV / V_box", the measure note and the note
/// "V_box: <source>, <value>", and the guide `(1.0, "V = V_box")`.
#[pyfunction(name = "batch_measure_scale_relative", signature = (normalization, source))]
fn py_batch_measure_scale_relative<'py>(
    py: Python<'py>,
    #[pyo3(from_py_with = checked_extract)] normalization: f64,
    source: &str,
) -> PyResult<Bound<'py, PyDict>> {
    measure_scale_to_python(py, &BatchMeasureScale::relative(normalization, source))
}

/// Parse the print options of the batch views over `BatchViewOptions::default()`: `column`
/// ("full" or "single") and `max_points`. Unknown keys raise `ValueError("unknown batch view
/// option: <name>")`.
fn view_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<BatchViewOptions> {
    let mut result = BatchViewOptions::default();
    for (key, value) in options.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "column" => result.column = figure_column(&value)?,
            "max_points" => result.max_points = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown batch view option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Owned fields of one batch comparison run; the native `BatchFigureRun` borrows them.
struct RunRecord {
    id: String,
    family: String,
    history: SsoRunHistory,
    is_reference: bool,
}

/// Copy one batch run mapping. Every key is required: `id` (the case ID, drawn as typed),
/// `family` (the reference ID of the case, or its own ID when it has none), `history` (a run
/// history mapping with at least one iteration), and `is_reference` (the ID is the reference ID
/// of some drawn case).
fn run_record(value: &Bound<'_, PyAny>) -> PyResult<RunRecord> {
    let record = value.cast::<PyDict>()?;
    check_keys(record, &["id", "family", "history", "is_reference"])?;
    Ok(RunRecord {
        id: checked_extract(&required(record, "id")?)?,
        family: checked_extract(&required(record, "family")?)?,
        history: sso_run_history(required(record, "history")?.cast::<PyDict>()?)?,
        is_reference: checked_extract(&required(record, "is_reference")?)?,
    })
}

/// Draw the batch comparison views of several runs and an optional box run.
///
/// Inputs: `runs`, batch run mappings in case order (see `run_record`); `box_run`, the run history
/// of the box run of a component batch, or None; `scale` (see `measure_scale`; None is the raw
/// scale); `options` (see `view_options`). Output: a list of `{"name": str, "plot": SvgPlot}`:
/// `PerformanceComparison-Evaluations`, `PerformanceComparison-Cost` (only when the finite totals
/// of the runs take more than one distinct value), and `PerformanceComparisonFinal`; an empty list
/// for no run and no box run. Errors (`ValueError`): the native scale, history, empty-measure,
/// label, and record-limit errors.
#[pyfunction(name = "batch_comparison_svgs", signature = (runs, *, box_run=None, scale=None, options=None))]
fn py_batch_comparison_svgs<'py>(
    py: Python<'py>,
    runs: &Bound<'py, PyAny>,
    box_run: Option<&Bound<'py, PyDict>>,
    scale: Option<&Bound<'py, PyDict>>,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyList>> {
    let records = runs
        .try_iter()?
        .map(|value| run_record(&value?))
        .collect::<PyResult<Vec<_>>>()?;
    let box_history = box_run.map(sso_run_history).transpose()?;
    let native: Vec<BatchFigureRun<'_>> = records
        .iter()
        .map(|record| BatchFigureRun {
            id: &record.id,
            family: &record.family,
            history: &record.history,
            is_reference: record.is_reference,
        })
        .collect();
    let views = batch_comparison_svgs(
        &native,
        box_history.as_ref(),
        &measure_scale(scale)?,
        &view_options(options)?,
    )
    .map_err(native_error)?;
    named_plots(py, views)
}

/// Copy one sensitivity point mapping: `option_value`, `measure` (raw last measure before
/// trimming), `evaluations` (total evaluations), and `purity` (last sample purity) are required;
/// `started_rate` (growth rate of the first exploration iteration) is optional and None when
/// absent. A nonfinite value is unavailable and draws nothing.
fn sensitivity_point(value: &Bound<'_, PyAny>) -> PyResult<SensitivityPoint> {
    let record = value.cast::<PyDict>()?;
    check_keys(
        record,
        &[
            "option_value",
            "measure",
            "evaluations",
            "purity",
            "started_rate",
        ],
    )?;
    let real = |key: &str| -> PyResult<f64> { checked_extract(&required(record, key)?) };
    Ok(SensitivityPoint {
        option_value: real("option_value")?,
        measure: real("measure")?,
        evaluations: real("evaluations")?,
        purity: real("purity")?,
        started_rate: present(record, "started_rate")?
            .map(|value| checked_extract(&value))
            .transpose()?,
    })
}

/// Draw the one-option sensitivity view of one selection.
///
/// Inputs: `view`, a mapping with the native `SensitivityView` fields, all required:
/// `option_name`, `reference_id`, `value_source` ("executed" or "declared"), `reference` (a
/// sensitivity point), `individual` (the runs that change only this option, the reference
/// included, sorted by option value), and `others` (the other related runs); see
/// `sensitivity_point`. `scale` and `options` as for `batch_comparison_svgs`. Output: one figure
/// with the last measure, the total evaluations, and the last purity against the option value.
/// Errors (`ValueError`): the native scale, value-source, label, and record-limit errors.
#[pyfunction(name = "batch_sensitivity_svg", signature = (view, *, scale=None, options=None))]
fn py_batch_sensitivity_svg(
    view: &Bound<'_, PyDict>,
    scale: Option<&Bound<'_, PyDict>>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    check_keys(
        view,
        &[
            "option_name",
            "reference_id",
            "value_source",
            "reference",
            "individual",
            "others",
        ],
    )?;
    let text = |key: &str| -> PyResult<String> { checked_extract(&required(view, key)?) };
    let points = |key: &str| -> PyResult<Vec<SensitivityPoint>> {
        required(view, key)?
            .try_iter()?
            .map(|value| sensitivity_point(&value?))
            .collect()
    };
    let option_name = text("option_name")?;
    let reference_id = text("reference_id")?;
    let value_source = text("value_source")?;
    let individual = points("individual")?;
    let others = points("others")?;
    let native = SensitivityView {
        option_name: &option_name,
        reference_id: &reference_id,
        value_source: &value_source,
        reference: sensitivity_point(&required(view, "reference")?)?,
        individual: &individual,
        others: &others,
    };
    Ok(PySvgPlot {
        inner: batch_sensitivity_svg(&native, &measure_scale(scale)?, &view_options(options)?)
            .map_err(native_error)?,
    })
}

/// Return a case ID or option name as one portable, distinct folder name: percent-encoded UTF-8
/// bytes (ASCII letters, digits, `-`, `_`, and `~` stay), `%45` for an empty name, a `%52` prefix
/// for a Windows device name, and `%54`, 100 characters, `-`, and the SHA-256 digest for a result
/// longer than 180 characters. Output: a nonempty ASCII name without `/`, `\`, or `.`.
#[pyfunction(name = "export_component", signature = (name))]
fn py_export_component(name: &str) -> String {
    export_component(name)
}

/// Return a case ID or option name as figure text that reads as typed: a control character or a
/// character that XML cannot hold becomes `?`, and a word joiner (U+2060) follows a `^` that the
/// label markup would draw as a power. The batch views apply this rule to every drawn ID; use it
/// for IDs in caller captions, such as the `notes` of a measure scale.
#[pyfunction(name = "identifier", signature = (text))]
fn py_identifier(text: &str) -> String {
    identifier(text)
}

/// Register the batch comparison and sensitivity views and their text and folder rules.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_batch_measure_scale_relative, module)?)?;
    module.add_function(wrap_pyfunction!(py_batch_comparison_svgs, module)?)?;
    module.add_function(wrap_pyfunction!(py_batch_sensitivity_svg, module)?)?;
    module.add_function(wrap_pyfunction!(py_export_component, module)?)?;
    module.add_function(wrap_pyfunction!(py_identifier, module)?)?;
    Ok(())
}
