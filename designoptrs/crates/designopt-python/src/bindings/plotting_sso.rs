//! Bind the views of stochastic solution space optimization (SSO) runs: the single-run views and
//! the comparison views of run histories, the region-state evolution of one component, the box
//! scene, and the styled projection figure with its style records.
//!
//! Each function copies plain Python records and draws them; no function runs an optimizer,
//! queries a model, or classifies a sample. A run history is a mapping with the field names of
//! the native `SsoRunHistory` (the DesignOptPy run-metric names). The projection style is a
//! mapping with the native `ProjectionStyle` fields; `XRaySession.projection_style` returns one.

use super::plotting::{PyCandidateSliceData, PySvgPlot, check_keys, plot_options, required};
use super::plotting_scene::PyScene3d;
use super::scalars::checked_extract;
use super::{BooleanArray1, RealArray1, RealArray2, native_error};
use designopt_plotting::style::{FigureColumn, MarkerShape};
use designopt_plotting::*;
use ndarray::Array2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};

/// Return a record value, or `None` when the key is absent or holds None.
pub(super) fn present<'py>(
    record: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(record.get_item(key)?.filter(|value| !value.is_none()))
}

/// Copy an optional real vector: `None` for an absent key or None, otherwise a float64 copy.
fn optional_vector(record: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<Vec<f64>>> {
    present(record, key)?
        .map(|value| Ok(value.extract::<RealArray1>()?.0.to_vec()))
        .transpose()
}

/// Copy an optional real matrix: `None` for an absent key or None, otherwise a float64 copy.
fn optional_matrix(record: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<Array2<f64>>> {
    present(record, key)?
        .map(|value| Ok(value.extract::<RealArray2>()?.0))
        .transpose()
}

/// Copy an optional count vector with the checked integer rules (no Boolean, no fraction).
fn optional_counts(record: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<Vec<usize>>> {
    present(record, key)?
        .map(|value| checked_extract(&value))
        .transpose()
}

/// Parse a width class name: "full" or "single" (`FigureColumn::from_name`).
pub(super) fn figure_column(value: &Bound<'_, PyAny>) -> PyResult<FigureColumn> {
    let name: String = checked_extract(value)?;
    FigureColumn::from_name(&name)
        .ok_or_else(|| PyValueError::new_err("column must be full or single"))
}

/// Parse a marker name, such as "circle" or "triangle-up" (`MarkerShape::from_name`); another
/// name raises `ValueError` that lists every accepted name.
pub(super) fn marker_shape(value: &Bound<'_, PyAny>) -> PyResult<MarkerShape> {
    let name: String = checked_extract(value)?;
    MarkerShape::from_name(&name).ok_or_else(|| {
        let names: Vec<&str> = MarkerShape::ALL
            .iter()
            .map(|shape| shape.as_str())
            .collect();
        PyValueError::new_err(format!("marker must be one of {}", names.join(", ")))
    })
}

/// Parse the `growth_target` of a run history: "unrecorded" (the native default: precomputed
/// metrics without options), "not-adapted" (the run kept its growth rate), or a target purity, a
/// real number that the native views check to lie in (0, 1].
fn growth_target(value: &Bound<'_, PyAny>) -> PyResult<GrowthTarget> {
    if value.is_instance_of::<PyString>() {
        let name: String = value.extract()?;
        return match designopt_core::choice!(name.as_str(), ["unrecorded", "not-adapted"]) {
            Some("unrecorded") => Ok(GrowthTarget::Unrecorded),
            Some("not-adapted") => Ok(GrowthTarget::NotAdapted),
            _ => Err(PyValueError::new_err(
                "growth_target must be unrecorded, not-adapted, or a target purity",
            )),
        };
    }
    Ok(GrowthTarget::Purity(checked_extract(value)?))
}

/// Copy a run-history mapping into the native `SsoRunHistory`.
///
/// Input: a mapping with the native field names. An omitted key keeps the native default (an
/// empty box history: kind "box", empty series, unrecorded optional series, no stage time, an
/// unrecorded growth target). An optional series (`normalized_measure`, the counts, the item
/// matrices, `padding_ratio`, `time_elapsed_iteration`, `box_bounds`, `final_measure`) is
/// unrecorded when it is absent or None. `phase` holds "exploration" or "consolidation" per
/// iteration; `stage_times` maps a stage key, such as "generate" or "trim", to its seconds per
/// iteration (NaN: the stage did not run). Output: the history; the native views check the
/// alignment and the kind rules before drawing. Errors: `ValueError` for an unknown key
/// ("unknown plotting field: <key>"), an unknown kind, phase, or stage name, and `TypeError` for a
/// value of the wrong kind.
pub(super) fn sso_run_history(record: &Bound<'_, PyDict>) -> PyResult<SsoRunHistory> {
    check_keys(
        record,
        &[
            "kind",
            "phase",
            "evaluations",
            "cumulative_evaluations",
            "purity",
            "measure_before_trim",
            "measure_after_trim",
            "normalized_measure",
            "normalized_measure_before_trim",
            "growth_rate",
            "cumulative_time",
            "final_measure",
            "is_using_requirement_spaces",
            "number_good_designs",
            "number_acceptable_designs",
            "number_useful_designs",
            "number_acceptable_and_useful_designs",
            "normalized_interval_size_before_trim",
            "normalized_interval_size_after_trim",
            "component_measure_before_trim",
            "component_measure_after_trim",
            "normalized_component_measure_before_trim",
            "normalized_component_measure_after_trim",
            "padding_ratio",
            "stage_times",
            "time_elapsed_iteration",
            "box_bounds",
            "growth_target",
        ],
    )?;
    let vector = |key: &str| -> PyResult<Vec<f64>> {
        Ok(match record.get_item(key)? {
            Some(value) => value.extract::<RealArray1>()?.0.to_vec(),
            None => Vec::new(),
        })
    };
    let counts = |key: &str| -> PyResult<Vec<usize>> {
        record
            .get_item(key)?
            .map(|value| checked_extract(&value))
            .transpose()
            .map(Option::unwrap_or_default)
    };
    let mut history = SsoRunHistory {
        evaluations: counts("evaluations")?,
        cumulative_evaluations: counts("cumulative_evaluations")?,
        purity: vector("purity")?,
        measure_before_trim: vector("measure_before_trim")?,
        measure_after_trim: vector("measure_after_trim")?,
        normalized_measure: optional_vector(record, "normalized_measure")?,
        normalized_measure_before_trim: optional_vector(record, "normalized_measure_before_trim")?,
        growth_rate: vector("growth_rate")?,
        cumulative_time: vector("cumulative_time")?,
        final_measure: present(record, "final_measure")?
            .map(|value| checked_extract(&value))
            .transpose()?,
        number_good_designs: optional_counts(record, "number_good_designs")?,
        number_acceptable_designs: optional_counts(record, "number_acceptable_designs")?,
        number_useful_designs: optional_counts(record, "number_useful_designs")?,
        number_acceptable_and_useful_designs: optional_counts(
            record,
            "number_acceptable_and_useful_designs",
        )?,
        normalized_interval_size_before_trim: optional_matrix(
            record,
            "normalized_interval_size_before_trim",
        )?,
        normalized_interval_size_after_trim: optional_matrix(
            record,
            "normalized_interval_size_after_trim",
        )?,
        component_measure_before_trim: optional_matrix(record, "component_measure_before_trim")?,
        component_measure_after_trim: optional_matrix(record, "component_measure_after_trim")?,
        normalized_component_measure_before_trim: optional_matrix(
            record,
            "normalized_component_measure_before_trim",
        )?,
        normalized_component_measure_after_trim: optional_matrix(
            record,
            "normalized_component_measure_after_trim",
        )?,
        padding_ratio: optional_vector(record, "padding_ratio")?,
        time_elapsed_iteration: optional_vector(record, "time_elapsed_iteration")?,
        ..SsoRunHistory::default()
    };
    if let Some(value) = record.get_item("kind")? {
        let name: String = checked_extract(&value)?;
        history.kind = SsoRunKind::from_name(&name)
            .ok_or_else(|| PyValueError::new_err("kind must be box or component"))?;
    }
    if let Some(value) = record.get_item("phase")? {
        let names: Vec<String> = checked_extract(&value)?;
        history.phase = names
            .iter()
            .map(|name| {
                SsoPhase::from_name(name).ok_or_else(|| {
                    PyValueError::new_err("phase entries must be exploration or consolidation")
                })
            })
            .collect::<PyResult<_>>()?;
    }
    if let Some(value) = record.get_item("is_using_requirement_spaces")? {
        history.is_using_requirement_spaces = checked_extract(&value)?;
    }
    if let Some(value) = record.get_item("stage_times")? {
        for (key, seconds) in value.cast::<PyDict>()? {
            let name: String = key.extract()?;
            let stage = SsoStage::from_name(&name).ok_or_else(|| {
                PyValueError::new_err(designopt_core::choice_names::unknown_choice(
                    "SSO stage",
                    &name,
                    &SsoStage::ALL.map(SsoStage::as_str),
                ))
            })?;
            history.stage_times.push(StageTimeSeries {
                stage,
                seconds: seconds.extract::<RealArray1>()?.0.to_vec(),
            });
        }
    }
    if let Some(bounds) = present(record, "box_bounds")? {
        let bounds = bounds.cast::<PyDict>()?;
        check_keys(
            bounds,
            &["lower_before", "upper_before", "lower_after", "upper_after"],
        )?;
        let matrix = |key: &str| -> PyResult<Array2<f64>> {
            Ok(required(bounds, key)?.extract::<RealArray2>()?.0)
        };
        history.box_bounds = Some(SsoBoxBounds {
            lower_before: matrix("lower_before")?,
            upper_before: matrix("upper_before")?,
            lower_after: matrix("lower_after")?,
            upper_after: matrix("upper_after")?,
        });
    }
    if let Some(value) = record.get_item("growth_target")? {
        history.growth_target = growth_target(&value)?;
    }
    Ok(history)
}

/// Convert named native views into a list of `{"name": str, "plot": SvgPlot}` in view order.
pub(super) fn named_plots<'py>(
    py: Python<'py>,
    views: Vec<NamedPlot>,
) -> PyResult<Bound<'py, PyList>> {
    let output = PyList::empty(py);
    for view in views {
        let item = PyDict::new(py);
        item.set_item("name", view.name)?;
        item.set_item("plot", PySvgPlot { inner: view.plot })?;
        output.append(item)?;
    }
    Ok(output)
}

/// Parse the options of `sso_metric_views` into `SsoMetricOptions`; omitted keys keep the native
/// defaults (no target, no reference, the label "reference", full width, 100 000 records).
///
/// Keys: `target_accepted_fraction` and `reference_measure` (a real number or None),
/// `reference_label`, `column` ("full" or "single"), and `max_points`. Unknown keys raise
/// `ValueError("unknown SSO metric option: <name>")`.
fn metric_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<SsoMetricOptions> {
    let mut result = SsoMetricOptions::default();
    for (key, value) in options.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "target_accepted_fraction" => {
                result.target_accepted_fraction = checked_extract(&value)?
            }
            "reference_measure" => result.reference_measure = checked_extract(&value)?,
            "reference_label" => result.reference_label = checked_extract(&value)?,
            "column" => result.column = figure_column(&value)?,
            "max_points" => result.max_points = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown SSO metric option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Draw the single-run views of one SSO run history.
///
/// Inputs: `history`, a run-history mapping (see `sso_run_history`), and `options` (see
/// `metric_options`). Output: a list of `{"name": str, "plot": SvgPlot}` in the native view order
/// (`TotalMeasure`, then the item, bound, growth, sample, change, normalized-measure, padding, and
/// timing views whose evidence is recorded); a history without iterations gives an empty list.
/// Each plot counts its finite records in `plotted` and its nonfinite records in `skipped`.
/// Errors (`ValueError`): the native alignment, kind, target, reference, label, and record-limit
/// errors.
#[pyfunction(name="sso_metric_views",signature=(history,*,options=None))]
fn py_sso_metric_views<'py>(
    py: Python<'py>,
    history: &Bound<'py, PyDict>,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyList>> {
    let history = sso_run_history(history)?;
    let views = sso_metric_views(&history, &metric_options(options)?).map_err(native_error)?;
    named_plots(py, views)
}

/// Copy one comparison run mapping: `history` (required), and the optional style fields `label`,
/// `color` ([r, g, b]), `marker` (a marker name), and `line_dash` (dash lengths in multiples of
/// the line width; an empty list is solid). None keeps the family default of the run position.
fn comparison_run(record: &Bound<'_, PyAny>) -> PyResult<SsoComparisonRun> {
    let record = record.cast::<PyDict>()?;
    check_keys(
        record,
        &["history", "label", "color", "marker", "line_dash"],
    )?;
    Ok(SsoComparisonRun {
        history: sso_run_history(required(record, "history")?.cast::<PyDict>()?)?,
        label: present(record, "label")?
            .map(|value| checked_extract(&value))
            .transpose()?,
        color: present(record, "color")?
            .map(|value| checked_extract(&value))
            .transpose()?,
        marker: present(record, "marker")?
            .map(|value| marker_shape(&value))
            .transpose()?,
        line_dash: present(record, "line_dash")?
            .map(|value| checked_extract(&value))
            .transpose()?,
    })
}

/// Parse the options of `sso_comparison_views` into `SsoComparisonOptions`: `column` ("full" or
/// "single") and `max_points`. Unknown keys raise `ValueError("unknown SSO comparison option:
/// <name>")`.
fn comparison_options(options: Option<&Bound<'_, PyDict>>) -> PyResult<SsoComparisonOptions> {
    let mut result = SsoComparisonOptions::default();
    for (key, value) in options.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "column" => result.column = figure_column(&value)?,
            "max_points" => result.max_points = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown SSO comparison option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Draw the comparison views of several box and component run histories.
///
/// Inputs: `box_runs` and `component_runs`, sequences of run mappings (see `comparison_run`) with
/// box and component histories; either may be empty, not both. `options`: see
/// `comparison_options`. Output: a list of `{"name": str, "plot": SvgPlot}` in the native view
/// order; an empty list when no run has an iteration. Errors (`ValueError`): no run, a history of
/// the other kind, an invalid dash pattern, the history validation, and the record limit.
#[pyfunction(name="sso_comparison_views",signature=(box_runs,component_runs,*,options=None))]
fn py_sso_comparison_views<'py>(
    py: Python<'py>,
    box_runs: &Bound<'py, PyAny>,
    component_runs: &Bound<'py, PyAny>,
    options: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyList>> {
    let runs = |values: &Bound<'py, PyAny>| -> PyResult<Vec<SsoComparisonRun>> {
        values
            .try_iter()?
            .map(|value| comparison_run(&value?))
            .collect()
    };
    let views = sso_comparison_views(
        &runs(box_runs)?,
        &runs(component_runs)?,
        &comparison_options(options)?,
    )
    .map_err(native_error)?;
    named_plots(py, views)
}

/// Parse a region state name: "initial", "grown", "before-trim", or "trimmed".
fn region_state(value: &Bound<'_, PyAny>) -> PyResult<RegionState> {
    let name: String = checked_extract(value)?;
    RegionState::from_name(&name).ok_or_else(|| {
        PyValueError::new_err("region state must be initial, grown, before-trim, or trimmed")
    })
}

/// Parse a sample class name, such as "acceptable" or "outside-trimmed".
fn sample_class(name: &str) -> PyResult<EvolutionSampleClass> {
    EvolutionSampleClass::from_name(name).ok_or_else(|| {
        PyValueError::new_err(
            "sample class must be acceptable, not-acceptable, outside-trimmed, excluded-by-other-component, or inside-every-trimmed",
        )
    })
}

/// Parse a region style mapping over `base`, the native style of the region state: `fill`
/// ([r, g, b]), `fill_alpha` (in [0, 1]), `edge` ([r, g, b]), `edge_width` (pixels), and `dashed`.
/// Unknown keys raise `ValueError("unknown region style option: <name>")`.
fn region_style(base: RegionStyle, value: &Bound<'_, PyAny>) -> PyResult<RegionStyle> {
    let mut result = base;
    for (key, value) in value.cast::<PyDict>()? {
        match key.extract::<String>()?.as_str() {
            "fill" => result.fill = checked_extract(&value)?,
            "fill_alpha" => result.fill_alpha = checked_extract(&value)?,
            "edge" => result.edge = checked_extract(&value)?,
            "edge_width" => result.edge_width = checked_extract(&value)?,
            "dashed" => result.dashed = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown region style option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Copy one region mapping: `state` (a region state name), `slice` (a `CandidateSliceData` from
/// `candidate_slice` with the displayed coordinates of the panel), and the optional `style` (see
/// `region_style`), which starts from the native style of the state (`RegionStyle::initial`,
/// `grown` for the grown and the before-trim state, or `trimmed`).
fn evolution_region(value: &Bound<'_, PyAny>) -> PyResult<EvolutionRegion> {
    let record = value.cast::<PyDict>()?;
    check_keys(record, &["state", "slice", "style"])?;
    let state = region_state(&required(record, "state")?)?;
    let base = match state {
        RegionState::Initial => RegionStyle::initial(),
        RegionState::Grown | RegionState::BeforeTrim => RegionStyle::grown(),
        RegionState::Trimmed => RegionStyle::trimmed(),
    };
    let style = match present(record, "style")? {
        Some(style) => region_style(base, &style)?,
        None => base,
    };
    let slice = required(record, "slice")?.extract::<PyRef<'_, PyCandidateSliceData>>()?;
    Ok(EvolutionRegion {
        state,
        slice: slice.inner.clone(),
        style,
    })
}

/// Copy one evolution panel mapping: one component in one iteration.
///
/// Keys: `axis_labels` (one to three names), `limits` (one `[low, high]` design-space range per
/// displayed coordinate), `point_size` (marker area in square points), `phase` ("exploration" or
/// "consolidation"), and `first_iteration` are required. `title` (empty draws none), `regions`
/// (see `evolution_region`), `sample_points` (shape `(n, k)`), `sample_classes` (one class name per
/// row), and `sample_colors` (one [r, g, b] per row) default to empty. The native figure checks the
/// coordinate counts and the alignment.
fn evolution_panel(record: &Bound<'_, PyDict>) -> PyResult<EvolutionPanel> {
    check_keys(
        record,
        &[
            "title",
            "axis_labels",
            "limits",
            "regions",
            "sample_points",
            "sample_classes",
            "sample_colors",
            "point_size",
            "phase",
            "first_iteration",
        ],
    )?;
    let axis_labels: Vec<String> = checked_extract(&required(record, "axis_labels")?)?;
    let regions = match present(record, "regions")? {
        Some(values) => values
            .try_iter()?
            .map(|value| evolution_region(&value?))
            .collect::<PyResult<Vec<_>>>()?,
        None => Vec::new(),
    };
    let sample_points = match present(record, "sample_points")? {
        Some(value) => value.extract::<RealArray2>()?.0,
        None => Array2::zeros((0, axis_labels.len())),
    };
    let sample_classes = match present(record, "sample_classes")? {
        Some(value) => checked_extract::<Vec<String>>(&value)?
            .iter()
            .map(|name| sample_class(name))
            .collect::<PyResult<Vec<_>>>()?,
        None => Vec::new(),
    };
    let phase: String = checked_extract(&required(record, "phase")?)?;
    Ok(EvolutionPanel {
        title: present(record, "title")?
            .map(|value| checked_extract(&value))
            .transpose()?
            .unwrap_or_default(),
        limits: checked_extract(&required(record, "limits")?)?,
        regions,
        sample_points,
        sample_classes,
        sample_colors: present(record, "sample_colors")?
            .map(|value| checked_extract(&value))
            .transpose()?
            .unwrap_or_default(),
        point_size: checked_extract(&required(record, "point_size")?)?,
        phase: SsoPhase::from_name(&phase)
            .ok_or_else(|| PyValueError::new_err("phase must be exploration or consolidation"))?,
        first_iteration: checked_extract(&required(record, "first_iteration")?)?,
        axis_labels,
    })
}

/// Parse the legend mapping of the evolution figures over the native default (no legend).
///
/// Keys: `show` (draw the legend; default False), `title` (a line break starts a new line),
/// `states` (region state names, or None to name the drawn states of a single figure), and
/// `classes` (sample class names, or None to name the drawn classes). Unknown keys raise
/// `ValueError("unknown evolution legend option: <name>")`.
fn evolution_legend(legend: Option<&Bound<'_, PyDict>>) -> PyResult<EvolutionLegend> {
    let mut result = EvolutionLegend::default();
    for (key, value) in legend.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "show" => result.show = checked_extract(&value)?,
            "title" => result.title = checked_extract(&value)?,
            "states" => {
                result.states = if value.is_none() {
                    None
                } else {
                    Some(
                        value
                            .try_iter()?
                            .map(|item| region_state(&item?))
                            .collect::<PyResult<_>>()?,
                    )
                }
            }
            "classes" => {
                result.classes = checked_extract::<Option<Vec<String>>>(&value)?
                    .map(|names| {
                        names
                            .iter()
                            .map(|name| sample_class(name))
                            .collect::<PyResult<Vec<_>>>()
                    })
                    .transpose()?
            }
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown evolution legend option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Draw one region-state evolution panel of one or two coordinates.
///
/// Inputs: `panel` (see `evolution_panel`), `legend` (see `evolution_legend`; None draws no
/// legend), and `options` (figure size, record limit, text sizes, and markup; the panel gives the
/// axis labels and limits). The figure draws the supplied regions and the samples by class; it
/// queries no model. Output: `plotted` counts the finite sample rows and `skipped` the others.
/// Errors (`ValueError`): three coordinates (use `component_evolution_scene`), the panel
/// validation, the record limit, and the plot option errors.
#[pyfunction(name="component_evolution_svg",signature=(panel,*,legend=None,options=None))]
fn py_component_evolution_svg(
    panel: &Bound<'_, PyDict>,
    legend: Option<&Bound<'_, PyDict>>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: component_evolution_svg(
            &evolution_panel(panel)?,
            &evolution_legend(legend)?,
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}

/// Build the 3D scene of one region-state evolution panel of three coordinates.
///
/// Inputs: `panel` with three coordinates and `legend`, as for `component_evolution_svg`. Output:
/// a `Scene3d` with the grown (or before-trim) and trimmed surfaces, the samples, the panel limits
/// as `axis_limits`, the panel title as `title`, and the legend entries. Render it with
/// `Scene3d.svg`, with `{"normalize_axes": True}` for a cube. Errors (`ValueError`): one or two
/// coordinates (use `component_evolution_svg`) and the panel validation.
#[pyfunction(name="component_evolution_scene",signature=(panel,*,legend=None))]
fn py_component_evolution_scene(
    panel: &Bound<'_, PyDict>,
    legend: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyScene3d> {
    Ok(PyScene3d {
        inner: component_evolution_scene(&evolution_panel(panel)?, &evolution_legend(legend)?)
            .map_err(native_error)?,
    })
}

/// Parse the box scene style over `BoxSceneStyle::default()` (blue edges of width 2, transparent
/// faces): `color` ([r, g, b]), `alpha` (face opacity in [0, 1]), and `line_width` (pixels in
/// (0, 32]). Unknown keys raise `ValueError("unknown box scene option: <name>")`.
fn box_scene_style(style: Option<&Bound<'_, PyDict>>) -> PyResult<BoxSceneStyle> {
    let mut result = BoxSceneStyle::default();
    for (key, value) in style.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "color" => result.color = checked_extract(&value)?,
            "alpha" => result.alpha = checked_extract(&value)?,
            "line_width" => result.line_width = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown box scene option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Build the scene of a three-dimensional box: its twelve edges and, with `alpha > 0`, its faces.
///
/// Inputs: `lower` and `upper` (finite ordered bounds, at least three coordinates), `dimensions`
/// (three distinct zero-based coordinates to display, or None for `[0, 1, 2]`), and `style` (see
/// `box_scene_style`). Output: a `Scene3d` without labels or legend; render it with
/// `Scene3d.svg`. Errors (`ValueError`): the native bound, coordinate, opacity, and width errors.
#[pyfunction(name="box_scene",signature=(lower,upper,*,dimensions=None,style=None))]
fn py_box_scene(
    lower: RealArray1,
    upper: RealArray1,
    #[pyo3(from_py_with = checked_extract)] dimensions: Option<[usize; 3]>,
    style: Option<&Bound<'_, PyDict>>,
) -> PyResult<PyScene3d> {
    Ok(PyScene3d {
        inner: box_scene(
            &lower.0.to_vec(),
            &upper.0.to_vec(),
            dimensions,
            &box_scene_style(style)?,
        )
        .map_err(native_error)?,
    })
}

/// Parse the overrides of one projection marker layer over `MarkerOptions::default()` (every
/// field None, the layer default).
///
/// Keys: `color` ([r, g, b]), `shape` (a marker name), `filled`, `outline`, `size` (area factor),
/// `area` (square points), `edge_width` (points), `opacity` (in [0, 1]), and `label` (an empty
/// label draws the marks without a legend entry). Each key accepts None, the layer default.
/// Unknown keys raise `ValueError("unknown marker option: <name>")`.
fn marker_options(value: &Bound<'_, PyAny>) -> PyResult<MarkerOptions> {
    let mut result = MarkerOptions::default();
    for (key, value) in value.cast::<PyDict>()? {
        match key.extract::<String>()?.as_str() {
            "color" => result.color = checked_extract(&value)?,
            "shape" => {
                result.shape = if value.is_none() {
                    None
                } else {
                    Some(marker_shape(&value)?)
                }
            }
            "filled" => result.filled = checked_extract(&value)?,
            "outline" => result.outline = checked_extract(&value)?,
            "size" => result.size = checked_extract(&value)?,
            "area" => result.area = checked_extract(&value)?,
            "edge_width" => result.edge_width = checked_extract(&value)?,
            "opacity" => result.opacity = checked_extract(&value)?,
            "label" => result.label = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown marker option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Parse the overrides of one projection line style over `LineOptions::default()`: `color`
/// ([r, g, b]), `width` (points), `dash` (lengths in multiples of the width; an empty list is
/// solid), and `opacity`. Each key accepts None. Unknown keys raise
/// `ValueError("unknown line option: <name>")`.
fn line_options(value: &Bound<'_, PyAny>) -> PyResult<LineOptions> {
    let mut result = LineOptions::default();
    for (key, value) in value.cast::<PyDict>()? {
        match key.extract::<String>()?.as_str() {
            "color" => result.color = checked_extract(&value)?,
            "width" => result.width = checked_extract(&value)?,
            "dash" => result.dash = checked_extract(&value)?,
            "opacity" => result.opacity = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown line option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Parse a projection style mapping over `ProjectionStyle::default()` (the DesignOptPy
/// `plot_projection` defaults).
///
/// Keys: the native `ProjectionStyle` fields `axes_labels` (`[x, y]` or None), `requirement_colors`,
/// `requirement_labels`, `rejected_color`, `plot_intervals`, `plot_solution_box`, the marker layers
/// `valid_options`, `bad_options`, and `infeasible_options` (see `marker_options`), the lines
/// `interval_options` and `box_options` (see `line_options`), `axis_label_options` (`font_size` in
/// points and `color`), and `legend_options` (`font_size` in points). Sizes are typographic points,
/// drawn at 100/72 pixels each. Unknown keys raise `ValueError("unknown projection style option:
/// <name>")`, `ValueError("unknown text option: <name>")`, or `ValueError("unknown legend option:
/// <name>")`.
pub(super) fn projection_style_from_python(
    style: Option<&Bound<'_, PyDict>>,
) -> PyResult<ProjectionStyle> {
    let mut result = ProjectionStyle::default();
    for (key, value) in style.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "axes_labels" => result.axes_labels = checked_extract(&value)?,
            "requirement_colors" => result.requirement_colors = checked_extract(&value)?,
            "requirement_labels" => result.requirement_labels = checked_extract(&value)?,
            "rejected_color" => result.rejected_color = checked_extract(&value)?,
            "plot_intervals" => result.plot_intervals = checked_extract(&value)?,
            "plot_solution_box" => result.plot_solution_box = checked_extract(&value)?,
            "valid_options" => result.valid_options = marker_options(&value)?,
            "bad_options" => result.bad_options = marker_options(&value)?,
            "infeasible_options" => result.infeasible_options = marker_options(&value)?,
            "interval_options" => result.interval_options = line_options(&value)?,
            "box_options" => result.box_options = line_options(&value)?,
            "axis_label_options" => {
                for (key, value) in value.cast::<PyDict>()? {
                    match key.extract::<String>()?.as_str() {
                        "font_size" => {
                            result.axis_label_options.font_size = checked_extract(&value)?
                        }
                        "color" => result.axis_label_options.color = checked_extract(&value)?,
                        name => {
                            return Err(PyValueError::new_err(format!(
                                "unknown text option: {name}"
                            )));
                        }
                    }
                }
            }
            "legend_options" => {
                for (key, value) in value.cast::<PyDict>()? {
                    match key.extract::<String>()?.as_str() {
                        "font_size" => result.legend_options.font_size = checked_extract(&value)?,
                        name => {
                            return Err(PyValueError::new_err(format!(
                                "unknown legend option: {name}"
                            )));
                        }
                    }
                }
            }
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown projection style option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Return a color as three Python integers. PyO3 converts a `[u8; 3]` to `bytes`, which a JSON
/// encoder rejects, so the style records widen the channels to integers that become a list.
fn rgb(color: [u8; 3]) -> [u16; 3] {
    color.map(u16::from)
}

/// Convert one marker layer to a dictionary with every native field; an unset field is None.
fn marker_options_to_python<'py>(
    py: Python<'py>,
    options: &MarkerOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("color", options.color.map(rgb))?;
    item.set_item("shape", options.shape.map(MarkerShape::as_str))?;
    item.set_item("filled", options.filled)?;
    item.set_item("outline", options.outline)?;
    item.set_item("size", options.size)?;
    item.set_item("area", options.area)?;
    item.set_item("edge_width", options.edge_width)?;
    item.set_item("opacity", options.opacity)?;
    item.set_item("label", options.label.as_deref())?;
    Ok(item)
}

/// Convert one line style to a dictionary with every native field; an unset field is None.
fn line_options_to_python<'py>(
    py: Python<'py>,
    options: &LineOptions,
) -> PyResult<Bound<'py, PyDict>> {
    let item = PyDict::new(py);
    item.set_item("color", options.color.map(rgb))?;
    item.set_item("width", options.width)?;
    item.set_item("dash", options.dash.clone())?;
    item.set_item("opacity", options.opacity)?;
    Ok(item)
}

/// Convert a native projection style to the mapping that `projection_style_from_python` reads.
///
/// Output: every `ProjectionStyle` field; an unset override is None, colors are `[r, g, b]`
/// lists of integers, and marker shapes are marker names. Passing the result back draws the same
/// style, and the record is valid JSON input.
pub(super) fn projection_style_to_python<'py>(
    py: Python<'py>,
    style: &ProjectionStyle,
) -> PyResult<Bound<'py, PyDict>> {
    let output = PyDict::new(py);
    output.set_item("axes_labels", style.axes_labels.clone())?;
    let colors: Vec<[u16; 3]> = style.requirement_colors.iter().copied().map(rgb).collect();
    output.set_item("requirement_colors", colors)?;
    output.set_item("requirement_labels", style.requirement_labels.clone())?;
    output.set_item("rejected_color", rgb(style.rejected_color))?;
    output.set_item("plot_intervals", style.plot_intervals)?;
    output.set_item("plot_solution_box", style.plot_solution_box)?;
    output.set_item(
        "valid_options",
        marker_options_to_python(py, &style.valid_options)?,
    )?;
    output.set_item(
        "bad_options",
        marker_options_to_python(py, &style.bad_options)?,
    )?;
    output.set_item(
        "infeasible_options",
        marker_options_to_python(py, &style.infeasible_options)?,
    )?;
    output.set_item(
        "interval_options",
        line_options_to_python(py, &style.interval_options)?,
    )?;
    output.set_item(
        "box_options",
        line_options_to_python(py, &style.box_options)?,
    )?;
    let text = PyDict::new(py);
    text.set_item("font_size", style.axis_label_options.font_size)?;
    text.set_item("color", style.axis_label_options.color.map(rgb))?;
    output.set_item("axis_label_options", text)?;
    let legend = PyDict::new(py);
    legend.set_item("font_size", style.legend_options.font_size)?;
    output.set_item("legend_options", legend)?;
    Ok(output)
}

/// Draw one projection pair as layered markers with interval guides and the solution box.
///
/// Inputs: `data`, a mapping with the native `ProjectionData` fields, all required: `points`
/// (shape `(n, 2)`), `is_good`, `is_physically_feasible`, and `model_rejected` (one Boolean per
/// row), `violated_requirement` (a zero-based requirement index per bad row, None otherwise),
/// `design_lower`, `design_upper`, `box_lower`, `box_upper` (two values each), and
/// `physical_feasibility_required` (the valid layer then reads "valid design", else "good
/// design"); `style` (see `projection_style_from_python`; None is the default style); `options`
/// (title, axis labels when `style["axes_labels"]` is None, size, limits, record limit, and text
/// sizes; the style text sizes replace the axis-label and legend sizes of `options`). Output:
/// `plotted` counts the rows with finite coordinates once and `skipped` the others. Errors
/// (`ValueError`): the native alignment, bound, style, and plot option errors.
#[pyfunction(name="projection_svg",signature=(data,*,style=None,options=None))]
fn py_projection_svg(
    data: &Bound<'_, PyDict>,
    style: Option<&Bound<'_, PyDict>>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    check_keys(
        data,
        &[
            "points",
            "is_good",
            "is_physically_feasible",
            "model_rejected",
            "violated_requirement",
            "design_lower",
            "design_upper",
            "box_lower",
            "box_upper",
            "physical_feasibility_required",
        ],
    )?;
    let points = required(data, "points")?.extract::<RealArray2>()?;
    let labels = |key: &str| -> PyResult<Vec<bool>> {
        Ok(required(data, key)?.extract::<BooleanArray1>()?.0.to_vec())
    };
    let is_good = labels("is_good")?;
    let feasible = labels("is_physically_feasible")?;
    let rejected = labels("model_rejected")?;
    let violated: Vec<Option<usize>> = checked_extract(&required(data, "violated_requirement")?)?;
    let pair = |key: &str| -> PyResult<[f64; 2]> { checked_extract(&required(data, key)?) };
    let native = ProjectionData {
        points: points.as_array(),
        is_good: &is_good,
        is_physically_feasible: &feasible,
        model_rejected: &rejected,
        violated_requirement: &violated,
        design_lower: pair("design_lower")?,
        design_upper: pair("design_upper")?,
        box_lower: pair("box_lower")?,
        box_upper: pair("box_upper")?,
        physical_feasibility_required: checked_extract(&required(
            data,
            "physical_feasibility_required",
        )?)?,
    };
    Ok(PySvgPlot {
        inner: projection_svg(
            &native,
            &projection_style_from_python(style)?,
            &plot_options(options)?,
        )
        .map_err(native_error)?,
    })
}

/// Register the SSO run-history views, the evolution figures, the box scene, and the projection.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_sso_metric_views, module)?)?;
    module.add_function(wrap_pyfunction!(py_sso_comparison_views, module)?)?;
    module.add_function(wrap_pyfunction!(py_component_evolution_svg, module)?)?;
    module.add_function(wrap_pyfunction!(py_component_evolution_scene, module)?)?;
    module.add_function(wrap_pyfunction!(py_box_scene, module)?)?;
    module.add_function(wrap_pyfunction!(py_projection_svg, module)?)?;
    Ok(())
}
