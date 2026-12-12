//! Point-optimization result views: the dashboard, variable summaries, scalarized objectives, and Pareto
//! archive.

use super::plotting::{PySvgPlot, check_keys, figure_options, required};
use super::scalars::checked_extract;
use super::{RealArray1, RealArray2, native_error};
use designopt_plotting::*;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Return the history renderer of a `line_type` name.
///
/// The names are "line", "stairs", "stem", "semilogx", "semilogy", and "loglog", matched under the rule of
/// `designopt_core::choice_names`.
pub(super) fn renderer_name(name: &str) -> PyResult<HistoryRenderer> {
    HistoryRenderer::from_name(name).ok_or_else(|| {
        PyValueError::new_err("line_type must be line, stairs, stem, semilogx, semilogy, or loglog")
    })
}

/// Parse the history renderer of a `line_type` style value (a string; see `renderer_name`).
fn history_renderer(value: &Bound<'_, PyAny>) -> PyResult<HistoryRenderer> {
    renderer_name(&checked_extract::<String>(value)?)
}

/// Read an optional names list where the options record uses an empty list for the default names.
///
/// None gives an empty list (the default names); a sequence of strings gives those names. An explicit empty
/// sequence raises `ValueError(message)`, because its name count does not match the data.
pub(super) fn default_or_names(value: &Bound<'_, PyAny>, message: &str) -> PyResult<Vec<String>> {
    if value.is_none() {
        return Ok(Vec::new());
    }
    let names: Vec<String> = checked_extract(value)?;
    if names.is_empty() {
        return Err(PyValueError::new_err(message.to_string()));
    }
    Ok(names)
}

/// Parse the dashboard contour levels.
///
/// The value is an integer count (1 to 64 levels at value quantiles) or a sequence of finite, strictly
/// increasing level values. The view checks both ranges.
fn contour_levels(value: &Bound<'_, PyAny>) -> PyResult<ContourLevels> {
    if value.try_iter().is_ok() {
        Ok(ContourLevels::Values(checked_extract(value)?))
    } else {
        Ok(ContourLevels::Count(checked_extract(value)?))
    }
}

/// Parse the `style` mapping of `point_optimization_results_svg` into `PointResultPlotOptions`.
///
/// Omitted keys keep the defaults; unknown keys raise `ValueError`.
fn point_result_style(style: Option<&Bound<'_, PyDict>>) -> PyResult<PointResultPlotOptions> {
    let mut result = PointResultPlotOptions::default();
    let Some(style) = style else {
        return Ok(result);
    };
    for (key, value) in style {
        match key.extract::<String>()?.as_str() {
            "design_variable_names" => {
                result.design_variable_names = default_or_names(
                    &value,
                    "design_variable_names must have one name per design column",
                )?
            }
            "scalar_name" => result.scalar_name = checked_extract(&value)?,
            "show_contour" => result.show_contour = checked_extract(&value)?,
            "show_surface" => result.show_surface = checked_extract(&value)?,
            "show_surface_scatter" => result.show_surface_scatter = checked_extract(&value)?,
            "show_constraints" => result.show_constraints = checked_extract(&value)?,
            "contour_levels" => result.contour_levels = contour_levels(&value)?,
            "use_design_space_as_axis_limits" => {
                result.use_design_space_as_axis_limits = checked_extract(&value)?
            }
            "line_type" => result.line_type = history_renderer(&value)?,
            "equal_aspect" => result.equal_aspect = value.extract()?,
            "subplot_structure" => {
                let name: String = checked_extract(&value)?;
                result.subplot_structure = SubplotStructure::from_name(&name).ok_or_else(|| {
                    PyValueError::new_err("subplot_structure must be grid, horizontal, or vertical")
                })?;
            }
            "gradient_arrow_scale" => result.gradient_arrow_scale = checked_extract(&value)?,
            "make_individual_design_variable_plots" => {
                result.make_individual_design_variable_plots = checked_extract(&value)?
            }
            "make_normalized_design_variable_plots" => {
                result.make_normalized_design_variable_plots = checked_extract(&value)?
            }
            "pairwise_projections" => result.pairwise_projections = checked_extract(&value)?,
            "selected_pairs" => result.selected_pairs = checked_extract(&value)?,
            "maximum_history_ticks" => result.maximum_history_ticks = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown point result option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Copied landscape arrays of the dashboard: the grid nodes, the optional objective grid, and the residuals.
///
/// The borrowed `LandscapeData` view is built from it for one call.
struct LandscapeArrays {
    x: Vec<f64>,
    y: Vec<f64>,
    objective: Option<RealArray2>,
    inequality: Vec<RealArray2>,
    equality: Vec<RealArray2>,
}

/// Read the `landscape` mapping with the keys that `point_optimization_results_svg` lists.
fn landscape_arrays(record: &Bound<'_, PyDict>) -> PyResult<LandscapeArrays> {
    check_keys(record, &["x", "y", "objective", "inequality", "equality"])?;
    let grids = |key: &str| -> PyResult<Vec<RealArray2>> {
        match record.get_item(key)? {
            Some(value) if !value.is_none() => value.extract(),
            _ => Ok(Vec::new()),
        }
    };
    Ok(LandscapeArrays {
        x: required(record, "x")?.extract::<RealArray1>()?.0.to_vec(),
        y: required(record, "y")?.extract::<RealArray1>()?.0.to_vec(),
        objective: record
            .get_item("objective")?
            .filter(|value| !value.is_none())
            .map(|value| value.extract())
            .transpose()?,
        inequality: grids("inequality")?,
        equality: grids("equality")?,
    })
}

/// Read the `gradient` mapping with the keys that `point_optimization_results_svg` lists.
fn gradient_arrow(record: &Bound<'_, PyDict>) -> PyResult<GradientArrow> {
    check_keys(record, &["origin", "gradient", "label"])?;
    Ok(GradientArrow {
        origin: checked_extract(&required(record, "origin")?)?,
        gradient: checked_extract(&required(record, "gradient")?)?,
        label: record
            .get_item("label")?
            .map(|value| checked_extract(&value))
            .transpose()?
            .unwrap_or_default(),
    })
}

/// Return one dashboard panel as `{"kind": name, "columns": [...]}`.
///
/// `kind` is the `ResultPanel::as_str` name. `columns` holds the zero-based design columns of the panel:
/// one for "individual" and "individual-error", the `[x_index, y_index]` pair for "pairwise", and none
/// otherwise.
fn panel_record<'py>(py: Python<'py>, panel: ResultPanel) -> PyResult<Bound<'py, PyDict>> {
    let columns: Vec<usize> = match panel {
        ResultPanel::Individual(column) | ResultPanel::IndividualError(column) => vec![column],
        ResultPanel::Pairwise(pair) => pair.to_vec(),
        ResultPanel::DesignHistory
        | ResultPanel::ObjectiveHistory
        | ResultPanel::Normalized
        | ResultPanel::NormalizedError
        | ResultPanel::Contour
        | ResultPanel::Surface => Vec::new(),
    };
    let record = PyDict::new(py);
    record.set_item("kind", panel.as_str())?;
    record.set_item("columns", columns)?;
    Ok(record)
}

/// Draw the result dashboard of one point-optimization run from its retained history.
///
/// The functions of this group copy the supplied run arrays and draw them; they run no solver and
/// evaluate no model. `style` holds the drawing choices, and `figure` holds the shared figure
/// options. A `line_type` style value is "line", "stairs", "stem", "semilogx", "semilogy", or
/// "loglog".
///
/// Inputs: `iterations` (finite, strictly increasing; row 0 is the initial design), `designs` (finite, one
/// row per iteration), `objective_values` (one per row; a nonfinite value is missing, skipped, and counted),
/// and the bounds (`-inf`/`+inf` allowed). Optional `feasible` gives one verdict per row (True, False, or
/// None for unknown). The optional `landscape` mapping adds the contour and surface panels of a
/// two-variable result: `x` and `y` (grid nodes of design coordinates 0 and 1), optional `objective` (shape
/// `[len(y), len(x)]`; `+inf` marks an unavailable value), and optional `inequality` and `equality` lists of
/// residual grids of the same shape. The optional `gradient` mapping adds a schematic arrow: `origin` and
/// `gradient` (two finite values each) and an optional legend `label` (default empty, no legend entry).
///
/// `style` keys: `design_variable_names`, `scalar_name`, `show_contour`, `show_surface` (None, the
/// default, draws the surface in a full-width figure only), `show_surface_scatter`, `show_constraints`, `contour_levels` (an integer count from 1 to 64 at value
/// quantiles, or strictly increasing finite levels), `use_design_space_as_axis_limits`, `line_type`,
/// `subplot_structure`, `gradient_arrow_scale`, `make_individual_design_variable_plots`,
/// `make_normalized_design_variable_plots`, `pairwise_projections`, `selected_pairs`, and
/// `maximum_history_ticks`. `figure` sets the size, the item limit, and the title of each panel.
///
/// Returns `{"figure": SvgPlot, "panels": [...]}` with the drawn panels in drawing order. Each panel is
/// `{"kind": name, "columns": [...]}` with its zero-based design columns.
#[pyfunction(name="point_optimization_results_svg",signature=(iterations,designs,objective_values,lower_bounds,upper_bounds,*,feasible=None,landscape=None,gradient=None,style=None,figure=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "The run arrays, the optional landscape and arrow, the style, and the options are distinct inputs."
)]
fn py_point_optimization_results<'py>(
    py: Python<'py>,
    iterations: RealArray1,
    designs: RealArray2,
    objective_values: RealArray1,
    lower_bounds: RealArray1,
    upper_bounds: RealArray1,
    #[pyo3(from_py_with = checked_extract)] feasible: Option<Vec<Option<bool>>>,
    landscape: Option<&Bound<'py, PyDict>>,
    gradient: Option<&Bound<'py, PyDict>>,
    style: Option<&Bound<'py, PyDict>>,
    figure: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let style = point_result_style(style)?;
    let figure = figure_options(figure)?;
    let landscape = landscape.map(landscape_arrays).transpose()?;
    let gradient = gradient.map(gradient_arrow).transpose()?;
    let data = PointResultData {
        history: PointHistoryData {
            iterations: &iterations.0.to_vec(),
            designs: designs.as_array(),
            objective_values: &objective_values.0.to_vec(),
            lower_bounds: &lower_bounds.0.to_vec(),
            upper_bounds: &upper_bounds.0.to_vec(),
            feasible: feasible.as_deref(),
        },
        landscape: landscape.as_ref().map(|grid| LandscapeData {
            x: &grid.x,
            y: &grid.y,
            objective: grid.objective.as_ref().map(|values| values.as_array()),
            inequality: grid
                .inequality
                .iter()
                .map(|values| values.as_array())
                .collect(),
            equality: grid
                .equality
                .iter()
                .map(|values| values.as_array())
                .collect(),
        }),
        gradient,
    };
    let figure = point_optimization_results_svg(&data, &style, &figure).map_err(native_error)?;
    let panels = PyList::empty(py);
    for panel in figure.panels {
        panels.append(panel_record(py, panel)?)?;
    }
    let output = PyDict::new(py);
    output.set_item(
        "figure",
        PySvgPlot {
            inner: figure.figure,
        },
    )?;
    output.set_item("panels", panels)?;
    Ok(output)
}

/// Draw the Pareto archive of a multiobjective run.
///
/// The objective panel shows the front, and the design panel shows the archive designs.
///
/// Inputs: `pareto_designs` (finite, one row per archive member), `pareto_objectives` (finite,
/// aligned rows, at least two columns), the bounds, and optional `final_population_objectives`
/// (a row with a nonfinite value is an invalid member: skipped and counted). `style` holds the
/// `ParetoArchivePlotOptions` keys `design_variable_names`, `objective_value_names`,
/// `show_population`, `line_type`, and `use_design_space_as_axis_limits`.
#[pyfunction(name="pareto_archive_svg",signature=(pareto_designs,pareto_objectives,lower_bounds,upper_bounds,*,final_population_objectives=None,style=None,figure=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "The archive arrays, the optional population, the style, and the options are distinct inputs."
)]
fn py_pareto_archive(
    pareto_designs: RealArray2,
    pareto_objectives: RealArray2,
    lower_bounds: RealArray1,
    upper_bounds: RealArray1,
    final_population_objectives: Option<RealArray2>,
    style: Option<&Bound<'_, PyDict>>,
    figure: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let mut parsed = ParetoArchivePlotOptions::default();
    for (key, value) in style.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "design_variable_names" => {
                parsed.design_variable_names = default_or_names(
                    &value,
                    "design_variable_names must match the design dimension",
                )?
            }
            "objective_value_names" => {
                parsed.objective_value_names = default_or_names(
                    &value,
                    "objective_value_names must match the objective count",
                )?
            }
            "show_population" => parsed.show_population = checked_extract(&value)?,
            "equal_aspect" => parsed.equal_aspect = value.extract()?,
            "line_type" => parsed.line_type = history_renderer(&value)?,
            "use_design_space_as_axis_limits" => {
                parsed.use_design_space_as_axis_limits = checked_extract(&value)?
            }
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown pareto archive option: {name}"
                )));
            }
        }
    }
    let data = ParetoArchiveData {
        pareto_designs: pareto_designs.as_array(),
        pareto_objectives: pareto_objectives.as_array(),
        final_population_objectives: final_population_objectives.as_ref().map(|v| v.as_array()),
        lower_bounds: &lower_bounds.0.to_vec(),
        upper_bounds: &upper_bounds.0.to_vec(),
    };
    Ok(PySvgPlot {
        inner: pareto_archive_svg(&data, &parsed, &figure_options(figure)?)
            .map_err(native_error)?,
    })
}

/// Draw the scalarized-objective views of one run.
///
/// The views are one history per raw objective and the pairwise objective projections colored by the
/// recorded scalar.
///
/// Inputs: `iterations` (finite, strictly increasing), `base_objectives` (one row per iteration,
/// 2 to 7 columns; finite with magnitude at most 1e307, or `+inf` for an unavailable value), and
/// `scalar_objectives` (one recorded scalar per row; a nonfinite value is skipped and counted).
/// `style` holds the `ScalarizedObjectivePlotOptions` keys `objective_value_names`,
/// `scalar_name`, `line_type`, and `fit_objective_axis_limits`.
#[pyfunction(name="scalarized_objectives_svg",signature=(iterations,base_objectives,scalar_objectives,*,style=None,figure=None))]
fn py_scalarized_objectives(
    iterations: RealArray1,
    base_objectives: RealArray2,
    scalar_objectives: RealArray1,
    style: Option<&Bound<'_, PyDict>>,
    figure: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let mut parsed = ScalarizedObjectivePlotOptions::default();
    for (key, value) in style.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "objective_value_names" => {
                parsed.objective_value_names = default_or_names(
                    &value,
                    "objective_value_names must match the objective count",
                )?
            }
            "scalar_name" => parsed.scalar_name = checked_extract(&value)?,
            "equal_aspect" => parsed.equal_aspect = value.extract()?,
            "line_type" => parsed.line_type = history_renderer(&value)?,
            "fit_objective_axis_limits" => {
                parsed.fit_objective_axis_limits = checked_extract(&value)?
            }
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown scalarized objective option: {name}"
                )));
            }
        }
    }
    let data = ScalarizedObjectiveData {
        iterations: &iterations.0.to_vec(),
        base_objectives: base_objectives.as_array(),
        scalar_objectives: &scalar_objectives.0.to_vec(),
    };
    Ok(PySvgPlot {
        inner: scalarized_objectives_svg(&data, &parsed, &figure_options(figure)?)
            .map_err(native_error)?,
    })
}

/// Draw one three-panel summary figure per design variable.
///
/// The panels show the values, the normalized values, and the final-minus-current difference against the
/// iteration number.
///
/// Inputs: `iterations` (finite, strictly increasing), `designs` (finite, one row per
/// iteration), and the bounds (`-inf`/`+inf` allowed). `style` holds the
/// `DesignVariableSummaryPlotOptions` keys `design_variable_names`,
/// `use_design_space_as_axis_limits`, `line_type`, and `maximum_history_ticks`. Output: one
/// `SvgPlot` per design variable, in variable order.
#[pyfunction(name="design_variable_summaries_svg",signature=(iterations,designs,lower_bounds,upper_bounds,*,style=None,figure=None))]
fn py_design_variable_summaries(
    iterations: RealArray1,
    designs: RealArray2,
    lower_bounds: RealArray1,
    upper_bounds: RealArray1,
    style: Option<&Bound<'_, PyDict>>,
    figure: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<PySvgPlot>> {
    let mut parsed = DesignVariableSummaryPlotOptions::default();
    for (key, value) in style.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "design_variable_names" => {
                parsed.design_variable_names = default_or_names(
                    &value,
                    "design_variable_names must have one name per design column",
                )?
            }
            "use_design_space_as_axis_limits" => {
                parsed.use_design_space_as_axis_limits = checked_extract(&value)?
            }
            "line_type" => parsed.line_type = history_renderer(&value)?,
            "maximum_history_ticks" => parsed.maximum_history_ticks = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown design variable summary option: {name}"
                )));
            }
        }
    }
    let data = DesignHistoryData {
        iterations: &iterations.0.to_vec(),
        designs: designs.as_array(),
        lower_bounds: &lower_bounds.0.to_vec(),
        upper_bounds: &upper_bounds.0.to_vec(),
    };
    Ok(
        design_variable_summaries_svg(&data, &parsed, &figure_options(figure)?)
            .map_err(native_error)?
            .into_iter()
            .map(|inner| PySvgPlot { inner })
            .collect(),
    )
}

/// Register the point-optimization result views.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_point_optimization_results, module)?)?;
    module.add_function(wrap_pyfunction!(py_pareto_archive, module)?)?;
    module.add_function(wrap_pyfunction!(py_scalarized_objectives, module)?)?;
    module.add_function(wrap_pyfunction!(py_design_variable_summaries, module)?)?;
    Ok(())
}
