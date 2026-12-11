//! Bind the stochastic solution space optimization (SSO) run views, evolution figures, box scene,
//! and projection figure.

use super::plotting::{
    PyCandidateSliceData, PySvgPlot, axes_options, check_keys, figure_options, required,
};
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

/// Copy an optional real vector; an absent key or None gives `None`.
fn optional_vector(record: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<Vec<f64>>> {
    present(record, key)?
        .map(|value| Ok(value.extract::<RealArray1>()?.0.to_vec()))
        .transpose()
}

/// Copy an optional real matrix; an absent key or None gives `None`.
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

/// Parse a width class name: "full" or "single".
pub(super) fn figure_column(value: &Bound<'_, PyAny>) -> PyResult<FigureColumn> {
    let name: String = checked_extract(value)?;
    FigureColumn::from_name(&name)
        .ok_or_else(|| PyValueError::new_err("column must be full or single"))
}

/// Parse a marker name, such as "circle" or "triangle-up"; an unknown name raises `ValueError` that
/// lists every accepted name.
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

/// Parse the `growth_target` of a run history: "unrecorded", "not-adapted", or a target purity in
/// (0, 1].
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

/// Copy a run-history mapping into the native `SsoRunHistory`; `sso_metric_views` documents the
/// keys.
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

/// Parse the `options` mapping of `sso_metric_views`; omitted keys keep the native defaults.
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
/// The function copies plain records and draws them. It runs no optimizer and queries no model.
///
/// Parameters:
/// - `history` (dict): a run history with the field names of the native `SsoRunHistory`
///   (designopt-plotting). An omitted key keeps the native default, an empty box history. Keys:
///   - `kind`: "box" or "component".
///   - `phase`: "exploration" or "consolidation" per iteration.
///   - per-iteration series: `evaluations`, `cumulative_evaluations` (counts), `purity`,
///     `measure_before_trim`, `measure_after_trim`, `growth_rate`, `cumulative_time` (seconds).
///   - optional series, unrecorded when absent or None: `normalized_measure`,
///     `normalized_measure_before_trim`, `padding_ratio`, `time_elapsed_iteration`, `final_measure`
///     (one number), the counts `number_good_designs`, `number_acceptable_designs`,
///     `number_useful_designs`, `number_acceptable_and_useful_designs`, and the matrices (one row
///     per iteration) `normalized_interval_size_before_trim`,
///     `normalized_interval_size_after_trim`, `component_measure_before_trim`,
///     `component_measure_after_trim`, `normalized_component_measure_before_trim`,
///     `normalized_component_measure_after_trim`.
///   - `box_bounds`: None, or a mapping with the matrices `lower_before`, `upper_before`,
///     `lower_after`, `upper_after`.
///   - `stage_times`: maps a stage name, such as "generate" or "trim", to its seconds per iteration
///     (NaN: the stage did not run).
///   - `is_using_requirement_spaces` (bool).
///   - `growth_target`: "unrecorded" (default; precomputed metrics without options), "not-adapted"
///     (the run kept its growth rate), or a target purity in (0, 1].
/// - `options` (dict or None): `target_accepted_fraction` and `reference_measure` (a real number or
///   None; default None), `reference_label` (default "reference"), `column` ("full", the default,
///   or "single"), and `max_points` (record limit per view; default 100 000).
///
/// Returns: a list of `{"name": str, "plot": SvgPlot}` in the native view order: `TotalMeasure`,
/// then the item, bound, growth, sample, change, normalized-measure, padding, and timing views
/// whose data is recorded. A history without iterations gives an empty list. Each plot counts its
/// finite records in `plotted` and its nonfinite records in `skipped`.
///
/// Raises:
/// - `ValueError`: an unknown key (`unknown plotting field: <key>` or
///   `unknown SSO metric option: <name>`), an unknown kind, phase, or stage name, misaligned series, an invalid target,
///   reference, or label, or more records than `max_points`.
/// - `TypeError`: a value of the wrong kind.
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

/// Copy one comparison run mapping of `sso_comparison_views`.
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

/// Parse the `options` mapping of `sso_comparison_views`.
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
/// Parameters:
/// - `box_runs`, `component_runs` (sequences of dict): one mapping per run, with box and component
///   histories. Either sequence can be empty, but not both. Keys of a run mapping:
///   - `history` (required): a run history as for `sso_metric_views`.
///   - `label`, `color` ([r, g, b]), `marker` (a marker name, such as "circle" or "triangle-up"),
///     and `line_dash` (dash lengths in multiples of the line width; an empty list is solid). None
///     or an absent key keeps the default style of the run position.
/// - `options` (dict or None): `column` ("full", the default, or "single") and `max_points` (record
///   limit per view; default 100 000).
///
/// Returns: a list of `{"name": str, "plot": SvgPlot}` in the native view order. The list is empty
/// when no run has an iteration.
///
/// Raises:
/// - `ValueError`: no run, a history of the other kind, an invalid dash pattern or marker name, an
///   invalid history (see `sso_metric_views`), more records than `max_points`, or an unknown option
///   (`unknown SSO comparison option: <name>`).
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

/// Parse a region style mapping over `base`, the native style of the region state.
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

/// Copy one region mapping of an evolution panel.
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

/// Copy one evolution panel mapping; `component_evolution_svg` documents the keys.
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

/// Parse the legend mapping of the evolution figures; None draws no legend.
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
            "region_labels" => result.region_labels = checked_extract(&value)?,
            "class_labels" => {
                result.class_labels = checked_extract::<Vec<(String, String)>>(&value)?
                    .into_iter()
                    .map(|(class, label)| Ok((sample_class(&class)?, label)))
                    .collect::<PyResult<_>>()?
            }
            "notes" => result.notes = checked_extract(&value)?,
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
/// A panel shows one component in one iteration: the supplied regions and the samples by class. The
/// figure queries no model.
///
/// Parameters:
/// - `panel` (dict): the panel. Required keys: `axis_labels` (one to three names), `limits` (one
///   `[low, high]` design-space range per displayed coordinate), `point_size` (marker area in
///   square points), `phase` ("exploration" or "consolidation"), and `first_iteration` (bool).
///   Optional keys, empty by default:
///   - `title` (an empty title draws none).
///   - `regions`: a list of mappings with `state` ("initial", "grown", "before-trim", or
///     "trimmed"), `slice` (a `CandidateSliceData` from `candidate_slice`, in the displayed
///     coordinates of the panel), and the optional `style`. The style starts from the native style
///     of the state (the grown style also serves the before-trim state). Style keys: `fill` and
///     `edge` ([r, g, b]), `fill_alpha` (in [0, 1]), `edge_width` (pixels), and `dashed` (bool).
///   - `sample_points` (shape `(n, k)`), `sample_classes` (one class name per row, such as
///     "acceptable" or "outside-trimmed"), and `sample_colors` (one [r, g, b] per row).
/// - `legend` (dict or None): None draws no legend. Keys: `show` (default False), `title` (a line
///   break starts a new line), `states` (region state names, or None to name the drawn states),
///   `classes` (sample class names, or None to name the drawn classes), `region_labels` (one key
///   per region index, in place of the state keys), `class_labels` (`(class name, label)` pairs
///   that replace default class labels), and `notes` (lines below the panels).
/// - `figure` (dict or None): the figure options (size, record limit, text sizes, and markup). The
///   panel gives the axis labels and limits.
///
/// Returns: an `SvgPlot`. `plotted` counts the finite sample rows and `skipped` the others.
///
/// Raises:
/// - `ValueError`: three coordinates (use `component_evolution_scene`), mismatched coordinate
///   counts or row alignment, an unknown key or name, more records than the record limit, or an
///   invalid plot option.
#[pyfunction(name="component_evolution_svg",signature=(panel,*,legend=None,figure=None))]
fn py_component_evolution_svg(
    panel: &Bound<'_, PyDict>,
    legend: Option<&Bound<'_, PyDict>>,
    figure: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    Ok(PySvgPlot {
        inner: component_evolution_svg(
            &evolution_panel(panel)?,
            &evolution_legend(legend)?,
            &figure_options(figure)?,
        )
        .map_err(native_error)?,
    })
}

/// Build the 3D scene of one region-state evolution panel of three coordinates.
///
/// Parameters:
/// - `panel`, `legend`: as for `component_evolution_svg`, with three coordinates.
///
/// Returns: a `Scene3d` with the grown (or before-trim) and trimmed surfaces, the samples, the
/// panel limits as `axis_limits`, the panel title as `title`, and the legend entries. Render it
/// with `Scene3d.svg`; pass `{"normalize_axes": True}` to draw a cube.
///
/// Raises:
/// - `ValueError`: one or two coordinates (use `component_evolution_svg`) or an invalid panel.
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

/// Parse the `style` mapping of `box_scene` over the native default.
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
/// Parameters:
/// - `lower`, `upper` (array of float): finite ordered bounds with at least three coordinates.
/// - `dimensions` (sequence of int or None): three distinct zero-based coordinates to display. None
///   displays `[0, 1, 2]`.
/// - `style` (dict or None): `color` ([r, g, b]; default blue), `alpha` (face opacity in [0, 1];
///   default 0, transparent faces), and `line_width` (pixels in (0, 32]; default 2).
///
/// Returns: a `Scene3d` without labels or legend. Render it with `Scene3d.svg`.
///
/// Raises:
/// - `ValueError`: invalid bounds, coordinates, opacity, or width, or an unknown style key
///   (`unknown box scene option: <name>`).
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

/// Parse the overrides of one projection marker layer; every key accepts None, the layer default.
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
            "edge_shade" => result.edge_shade = checked_extract(&value)?,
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

/// Parse the overrides of one projection line style; every key accepts None.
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

/// Count-note nouns that a projection style mapping accepts as `items`: the native field holds
/// static text.
const PROJECTION_ITEMS: [&str; 3] = ["rows", "samples", "points"];

/// Parse a projection style mapping over the native `ProjectionStyle` default; `projection_svg`
/// documents the keys.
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
            "requirement_shapes" => {
                result.requirement_shapes = value
                    .try_iter()?
                    .map(|item| marker_shape(&item?))
                    .collect::<PyResult<_>>()?
            }
            "engineering_ticks" => result.engineering_ticks = checked_extract(&value)?,
            "outside_color" => result.outside_color = checked_extract(&value)?,
            "interval_label" => result.interval_label = checked_extract(&value)?,
            "box_label" => result.box_label = checked_extract(&value)?,
            "items" => {
                let name: String = checked_extract(&value)?;
                result.items = PROJECTION_ITEMS
                    .into_iter()
                    .find(|item| *item == name)
                    .ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "items must be one of {}",
                            PROJECTION_ITEMS.join(", ")
                        ))
                    })?;
            }
            "notes" => result.notes = checked_extract(&value)?,
            "outside_label" => result.outside_label = checked_extract(&value)?,
            "legend_beside" => result.legend_beside = checked_extract(&value)?,
            "grid" => result.grid = checked_extract(&value)?,
            "box_shares" => result.box_shares = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown projection style option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Return a color as three Python integers.
///
/// PyO3 converts a `[u8; 3]` to `bytes`, which a JSON encoder rejects. The wider integers become a
/// list.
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
    item.set_item("edge_shade", options.edge_shade)?;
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

/// Convert a native projection style to the mapping that `projection_svg` reads.
///
/// Every `ProjectionStyle` field is present: an unset override is None, a color is a `[r, g, b]`
/// list of integers, and a marker shape is a marker name. The mapping is valid JSON, and passing it
/// back draws the same style.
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
    let shapes: Vec<&str> = style
        .requirement_shapes
        .iter()
        .map(|shape| shape.as_str())
        .collect();
    output.set_item("requirement_shapes", shapes)?;
    output.set_item("engineering_ticks", style.engineering_ticks)?;
    output.set_item("outside_color", style.outside_color.map(rgb))?;
    output.set_item("interval_label", style.interval_label.clone())?;
    output.set_item("box_label", style.box_label.clone())?;
    output.set_item("items", style.items)?;
    output.set_item("notes", style.notes.clone())?;
    output.set_item("outside_label", style.outside_label.clone())?;
    output.set_item("legend_beside", style.legend_beside)?;
    output.set_item("grid", style.grid)?;
    output.set_item("box_shares", style.box_shares.clone())?;
    Ok(output)
}

/// Draw one projection pair as layered markers with interval guides and the solution box.
///
/// Parameters:
/// - `data` (dict): the native `ProjectionData` fields, all required: `points` (shape `(n, 2)`);
///   `is_good`, `is_physically_feasible`, and `model_rejected` (one bool per row);
///   `violated_requirement` (a zero-based requirement index per bad row, None otherwise);
///   `design_lower`, `design_upper`, `box_lower`, `box_upper` (two values each); and
///   `physical_feasibility_required` (bool; True labels the valid layer "valid design", False "good
///   design").
/// - `style` (dict or None): overrides of the default style; `XRaySession.projection_style` returns
///   a complete style. Keys:
///   - `axes_labels` (`[x, y]` or None), `requirement_colors`, `requirement_labels`,
///     `rejected_color`, `plot_intervals`, and `plot_solution_box`.
///   - marker layers `valid_options`, `bad_options`, and `infeasible_options`: mappings with
///     `color` ([r, g, b]), `shape` (a marker name), `filled`, `outline`, `size` (area factor),
///     `area` (square points), `edge_width` (points), `opacity` (in [0, 1]), `edge_shade` (outline
///     color as a share of the layer color, in [0, 1]), and `label` (an empty label draws the marks
///     without a legend entry). Each key accepts None, the layer default.
///   - lines `interval_options` and `box_options`: mappings with `color`, `width` (points), `dash`
///     (lengths in multiples of the width; an empty list is solid), and `opacity`. Each key accepts
///     None.
///   - `axis_label_options` (`font_size` in points and `color`) and `legend_options` (`font_size`
///     in points).
///   - `requirement_shapes` (marker names by requirement; empty keeps the default order),
///     `engineering_ticks` (bool), `outside_color` ([r, g, b] or None), `interval_label` and
///     `box_label` (legend texts; empty draws no key), `items` (the count-note noun: "rows",
///     "samples", or "points"), `notes` (caption paragraphs), `outside_label` (legend text of the
///     band of `outside_color`), `legend_beside` (legend column beside a square plot), `grid`
///     (vertical grid lines), and `box_shares` (str or None: the header of a legend list of the
///     class shares among the rows inside the solution box; None lists none).
///
///   Sizes are typographic points, drawn at 100/72 pixels each.
/// - `figure` (dict or None): the figure options (title, size, record limit, and text sizes). The
///   style text sizes replace the axis-label and legend sizes of `figure`.
/// - `axes` (dict or None): the axis labels when `style["axes_labels"]` is None, and the limits.
///
/// Returns: an `SvgPlot`. `plotted` counts the rows with finite coordinates once, and `skipped`
/// counts the others.
///
/// Raises:
/// - `ValueError`: misaligned rows, invalid bounds, an invalid style or plot option, or an unknown
///   style key ("unknown projection style option", "unknown marker option", "unknown line option",
///   "unknown text option", or "unknown legend option", each followed by the name).
#[pyfunction(name="projection_svg",signature=(data,*,style=None,figure=None,axes=None))]
fn py_projection_svg(
    data: &Bound<'_, PyDict>,
    style: Option<&Bound<'_, PyDict>>,
    figure: Option<&Bound<'_, PyDict>>,
    axes: Option<&Bound<'_, PyDict>>,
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
            &figure_options(figure)?,
            &axes_options(axes)?,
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
