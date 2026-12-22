//! Optimization progress views: objective, gradient, line-search, constraint, and population progress.

use super::plotting::{PySvgPlot, check_keys, figure_options, required};
use super::plotting_landscape::PyObjectiveBackground;
use super::plotting_point_results::renderer_name;
use super::scalars::checked_extract;
use super::{RealArray1, RealArray2, native_error};
use designopt_plotting::*;
use designopt_point::line_search::{LineSearchOptions, WolfeAcceptance, WolfeOptions};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Return finite display limits `(low, high)` of one design coordinate from its bounds and its history.
///
/// Inputs: `lower <= upper` (either may be infinite, not NaN), the recorded values `history`
/// (nonfinite entries are ignored), and `use_design_space_limits`. Output: the two finite bounds
/// when they are preferred; otherwise the history extremes, with an infinite bound replaced by
/// the history extreme padded by 5 % of the history range. Equal limits widen by
/// `0.05 * max(1, |a|)` on each side. Errors (`ValueError`): reversed or NaN bounds, a needed
/// history without a finite value, a history outside a finite bound, and limits that leave the
/// floating-point range.
#[pyfunction(name = "design_limits", signature = (lower, upper, history, use_design_space_limits))]
fn py_design_limits(
    #[pyo3(from_py_with = checked_extract)] lower: f64,
    #[pyo3(from_py_with = checked_extract)] upper: f64,
    history: RealArray1,
    #[pyo3(from_py_with = checked_extract)] use_design_space_limits: bool,
) -> PyResult<(f64, f64)> {
    design_limits(lower, upper, &history.0.to_vec(), use_design_space_limits).map_err(native_error)
}

/// Return the shown coordinate pairs of `objective_progress_svg` and the number of available pairs.
///
/// Inputs: the design `dimension`, optional `selected_pairs` (zero-based `[across, up]`, in
/// panel order; a pair may repeat), and an optional positive `panel_budget`. Output:
/// `(pairs, available)`: all pairs `[i, j]` with `i < j` in lexicographic order, or the selected
/// pairs; a budget keeps the first `panel_budget - 1`, because the objective history takes one
/// panel. Call it before computing contour slices, so only shown pairs are evaluated.
#[pyfunction(name = "objective_progress_pairs", signature = (dimension, *, selected_pairs=None, panel_budget=None))]
fn py_objective_progress_pairs(
    #[pyo3(from_py_with = checked_extract)] dimension: usize,
    #[pyo3(from_py_with = checked_extract)] selected_pairs: Option<Vec<[usize; 2]>>,
    #[pyo3(from_py_with = checked_extract)] panel_budget: Option<usize>,
) -> PyResult<(Vec<[usize; 2]>, usize)> {
    objective_progress_pairs(dimension, selected_pairs.as_deref(), panel_budget)
        .map_err(native_error)
}

/// Return the zero-based `[across, up]` pairs of the lower-triangle population matrix, in panel order.
///
/// Inputs: the problem `dimension` (at least 2) and an optional selection of at least two
/// distinct zero-based variables below `dimension`, in display order. `None` selects the first
/// `min(dimension, POPULATION_MATRIX_VARIABLES)` variables. Output: `k (k - 1) / 2` pairs for `k`
/// shown variables; each unordered pair appears once.
#[pyfunction(name = "population_matrix_pairs", signature = (dimension, selected_variables=None))]
fn py_population_matrix_pairs(
    #[pyo3(from_py_with = checked_extract)] dimension: usize,
    #[pyo3(from_py_with = checked_extract)] selected_variables: Option<Vec<usize>>,
) -> PyResult<Vec<[usize; 2]>> {
    population_matrix_pairs(dimension, selected_variables.as_deref()).map_err(native_error)
}

/// Draw the objective progress of a point-optimization run.
///
/// The figure has one panel per shown coordinate pair with the path, and the objective history.
///
/// The progress views draw supplied run records; they run no solver and evaluate no model.
/// `frame=None` draws the static view, and `frame=k` draws animation frame `k`;
/// `write_frame_sequence` and `write_gif` write a list of frames. Backgrounds are
/// `ObjectiveBackground` objects from `LandscapeGrid.background`.
///
/// Inputs: `path` (start then recorded designs, at least two finite columns), `iterations` (one
/// nonnegative solver iteration per row, 0 for the start), `objective` (one value per row;
/// nonfinite values are skipped and counted), and the bounds. Optional `populations` gives the
/// population of each path row. Optional `contours` holds the `ObjectiveBackground`
/// of shown pairs; each background names its pair. `line_type` ("line", "stairs", "stem", "semilogx", "semilogy",
/// or "loglog") sets the objective panel; each panel chooses its own scales. `figure.width` is
/// the width of the whole view; the panel columns share it, and the panels stack in fewer columns
/// when a column would be narrower than 300 pixels.
#[pyfunction(name="objective_progress_svg",signature=(path,iterations,objective,lower,upper,*,populations=None,contours=None,frame=None,algorithm=None,selected_pairs=None,panel_budget=None,include_legend=true,include_arrow=true,arrow_scale=0.01,line_type="line",variable_names=None,use_design_space_as_axis_limits=true,background_label="objective",figure=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "The run arrays, the backgrounds, the frame, and each view option are distinct public keywords."
)]
fn py_objective_progress(
    path: RealArray2,
    #[pyo3(from_py_with = checked_extract)] iterations: Vec<usize>,
    objective: RealArray1,
    lower: RealArray1,
    upper: RealArray1,
    populations: Option<Vec<RealArray2>>,
    contours: Option<Vec<PyRef<'_, PyObjectiveBackground>>>,
    #[pyo3(from_py_with = checked_extract)] frame: Option<usize>,
    algorithm: Option<String>,
    #[pyo3(from_py_with = checked_extract)] selected_pairs: Option<Vec<[usize; 2]>>,
    #[pyo3(from_py_with = checked_extract)] panel_budget: Option<usize>,
    #[pyo3(from_py_with = checked_extract)] include_legend: bool,
    #[pyo3(from_py_with = checked_extract)] include_arrow: bool,
    #[pyo3(from_py_with = checked_extract)] arrow_scale: f64,
    line_type: &str,
    variable_names: Option<Vec<String>>,
    #[pyo3(from_py_with = checked_extract)] use_design_space_as_axis_limits: bool,
    background_label: &str,
    figure: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let view_options = ObjectiveProgressOptions {
        algorithm,
        selected_pairs,
        panel_budget,
        include_legend,
        include_arrow,
        arrow_scale,
        line_type: renderer_name(line_type)?,
        variable_names,
        use_design_space_as_axis_limits,
        background_label: background_label.to_string(),
    };
    let backgrounds: Vec<ObjectiveBackground> = contours
        .unwrap_or_default()
        .iter()
        .map(|background| background.inner.clone())
        .collect();
    let populations: Option<Vec<_>> = populations
        .as_ref()
        .map(|items| items.iter().map(|values| values.as_array()).collect());
    let data = ObjectiveProgressData {
        path: path.as_array(),
        iterations: &iterations,
        objective: &objective.0.to_vec(),
        lower: lower.as_array(),
        upper: upper.as_array(),
        populations: populations.as_deref(),
        contours: &backgrounds,
    };
    Ok(PySvgPlot {
        inner: objective_progress_svg(&data, frame, &view_options, &figure_options(figure)?)
            .map_err(native_error)?,
    })
}

/// Copied arrays of one gradient step mapping.
struct StepArrays {
    iteration: usize,
    starting_point: RealArray1,
    point: RealArray1,
    gradient: RealArray1,
    search_direction: RealArray1,
}

/// Draw the gradient and search-direction progress of a two- or three-variable gradient run.
///
/// Inputs: `initial_point` (path row 0), `steps` (at least one mapping with the keys
/// `iteration` (one-based), `starting_point`, `point`, `gradient`, and `search_direction`; a
/// nonfinite gradient or direction entry omits that arrow and counts it in `skipped`), the
/// bounds, and an optional `contour` (`ObjectiveBackground` of pair `[0, 1]`; two variables only). `arrow_scale=None` draws
/// each vector as long as the step; a finite value multiplies both stored vectors. `figure.width`
/// is the width of the whole view; the two panels stack, local panel first, when a column would
/// be narrower than 300 pixels.
#[pyfunction(name="gradient_progress_svg",signature=(initial_point,steps,lower,upper,*,contour=None,frame=None,optimization_method="Conjugate gradient",design_variable_names=None,arrow_scale=None,use_design_space_as_axis_limits=true,figure=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "The run arrays, the background, the frame, and each view option are distinct public keywords."
)]
fn py_gradient_progress(
    initial_point: RealArray1,
    steps: Vec<Bound<'_, PyDict>>,
    lower: RealArray1,
    upper: RealArray1,
    contour: Option<PyRef<'_, PyObjectiveBackground>>,
    #[pyo3(from_py_with = checked_extract)] frame: Option<usize>,
    optimization_method: &str,
    design_variable_names: Option<Vec<String>>,
    #[pyo3(from_py_with = checked_extract)] arrow_scale: Option<f64>,
    #[pyo3(from_py_with = checked_extract)] use_design_space_as_axis_limits: bool,
    figure: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let mut copied = Vec::with_capacity(steps.len());
    for record in &steps {
        check_keys(
            record,
            &[
                "iteration",
                "starting_point",
                "point",
                "gradient",
                "search_direction",
            ],
        )?;
        copied.push(StepArrays {
            iteration: checked_extract(&required(record, "iteration")?)?,
            starting_point: required(record, "starting_point")?.extract()?,
            point: required(record, "point")?.extract()?,
            gradient: required(record, "gradient")?.extract()?,
            search_direction: required(record, "search_direction")?.extract()?,
        });
    }
    let native_steps: Vec<GradientStep<'_>> = copied
        .iter()
        .map(|step| GradientStep {
            iteration: step.iteration,
            starting_point: step.starting_point.as_array(),
            point: step.point.as_array(),
            gradient: step.gradient.as_array(),
            search_direction: step.search_direction.as_array(),
        })
        .collect();
    let data = GradientProgressData {
        initial_point: initial_point.as_array(),
        steps: &native_steps,
        lower: lower.as_array(),
        upper: upper.as_array(),
        contour: contour.as_ref().map(|contour| &contour.inner),
    };
    let view_options = GradientProgressOptions {
        optimization_method: optimization_method.to_string(),
        design_variable_names,
        arrow_scale,
        use_design_space_as_axis_limits,
    };
    Ok(PySvgPlot {
        inner: gradient_progress_svg(&data, frame, &view_options, &figure_options(figure)?)
            .map_err(native_error)?,
    })
}

/// Read a complete options record. A missing control must not select a new default.
fn retained_wolfe_options(search: &Bound<'_, PyDict>) -> PyResult<WolfeOptions> {
    let settings = required(search, "wolfe_options")?;
    if settings.is_none() {
        return Err(PyValueError::new_err(
            "the search has no retained Wolfe options",
        ));
    }
    let settings = settings.cast::<PyDict>()?;
    for key in [
        "sufficient_decrease_fraction",
        "curvature_fraction",
        "max_iterations",
        "initial_step",
        "retain_history",
    ] {
        required(settings, key)?;
    }
    let kind = if settings.contains("relative_value_tolerance")? {
        "approximate-wolfe-search"
    } else {
        "strong-wolfe-search"
    };
    match super::line_search::standalone_options(search.py(), Some(settings), kind)? {
        LineSearchOptions::StrongWolfe(o) => Ok(WolfeOptions::Strong(o)),
        LineSearchOptions::ApproximateWolfe(o) => Ok(WolfeOptions::Approximate(o)),
        _ => unreachable!("selected Wolfe policy"),
    }
}

/// Compare objective changes and directional derivatives with the recorded Wolfe limits.
///
/// Pass the result of strong_wolfe_search or approximate_wolfe_search, or the line_search
/// record of a smooth solver iteration. Keep the start and at least one trial. The plot
/// uses only recorded values. It calls neither the objective nor its gradient.
/// The optional figure dictionary sets the SVG dimensions, labels and work limit.
/// Returns an SvgPlot. Invalid or inconsistent search evidence raises ValueError.
#[pyfunction(name = "wolfe_conditions_svg", signature = (search, *, figure=None))]
fn py_wolfe_conditions(
    search: &Bound<'_, PyDict>,
    figure: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let options = retained_wolfe_options(search)?;
    let condition: Option<String> = required(search, "acceptance_condition")?.extract()?;
    let acceptance = condition
        .as_deref()
        .map(|name| {
            WolfeAcceptance::ALL
                .into_iter()
                .find(|reason| reason.as_str() == name)
                .ok_or_else(|| PyValueError::new_err("unknown Wolfe acceptance_condition"))
        })
        .transpose()?;
    let records = match (search.get_item("history")?, search.get_item("iterations")?) {
        (Some(rows), None) | (None, Some(rows)) => rows.extract::<Vec<Bound<'_, PyDict>>>()?,
        _ => {
            return Err(PyValueError::new_err(
                "supply one Wolfe history or iterations record",
            ));
        }
    };
    let (retained, maximum) = match options {
        WolfeOptions::Strong(o) => (o.retain_history, o.max_iterations),
        WolfeOptions::Approximate(o) => (o.retain_history, o.max_iterations),
    };
    if !retained || records.len() < 2 || records.len() - 1 > maximum {
        return Err(PyValueError::new_err(
            "a retained Wolfe start and at least one trial within max_iterations are required",
        ));
    }
    let start = &records[0];
    let initial: f64 = checked_extract(&required(start, "objective_value")?)?;
    let slope: f64 = checked_extract(&required(start, "directional_derivative")?)?;
    let limits = options
        .limits(initial, slope, acceptance)
        .map_err(native_error)?;
    let mut trials = Vec::with_capacity(records.len());
    for (index, record) in records.iter().enumerate() {
        let step_size: f64 = checked_extract(&required(record, "step_size")?)?;
        let objective_value: Option<f64> = checked_extract(&required(record, "objective_value")?)?;
        let directional_derivative: Option<f64> =
            checked_extract(&required(record, "directional_derivative")?)?;
        if (index == 0) != (step_size == 0.0)
            || directional_derivative.is_some_and(|s| !s.is_finite())
            || objective_value.is_some_and(f64::is_finite) != directional_derivative.is_some()
        {
            return Err(PyValueError::new_err(
                "invalid Wolfe trial step, value or directional derivative",
            ));
        }
        trials.push(WolfeTrial {
            step_size,
            objective_value,
            directional_derivative,
            armijo_change: options
                .armijo_change(slope, step_size)
                .map_err(native_error)?,
        });
    }
    let selected: f64 = checked_extract(&required(search, "step_size")?)?;
    let converged: bool = checked_extract(&required(search, "converged")?)?;
    let last = trials.last().expect("at least one trial");
    if converged != acceptance.is_some()
        || (converged && (selected != last.step_size || last.directional_derivative.is_none()))
        || (!converged && selected != 0.0)
    {
        return Err(PyValueError::new_err(
            "the selected step and acceptance_condition disagree with the Wolfe trace",
        ));
    }
    let trace = WolfeTrace {
        trials: &trials,
        slope_lower: limits.slope_lower,
        slope_upper: limits.slope_upper,
        relaxed_change: limits.relaxed_change,
        acceptance_condition: condition.as_deref(),
    };
    Ok(PySvgPlot {
        inner: wolfe_conditions_svg(&trace, &figure_options(figure)?).map_err(native_error)?,
    })
}

/// Copy the line-search trial mappings with the keys that `line_search_progress_svg` lists.
fn line_search_trials(trials: &[Bound<'_, PyDict>]) -> PyResult<Vec<(f64, Option<f64>, String)>> {
    trials
        .iter()
        .map(|record| {
            check_keys(record, &["step_size", "objective_value", "phase"])?;
            Ok((
                checked_extract(&required(record, "step_size")?)?,
                checked_extract(&required(record, "objective_value")?)?,
                checked_extract(&required(record, "phase")?)?,
            ))
        })
        .collect()
}

/// Borrow copied trial values as `LineSearchTrial` records.
fn native_trials(trials: &[(f64, Option<f64>, String)]) -> Vec<LineSearchTrial<'_>> {
    trials
        .iter()
        .map(|(step_size, objective_value, phase)| LineSearchTrial {
            step_size: *step_size,
            objective_value: *objective_value,
            phase,
        })
        .collect()
}

/// Draw the trials of one line search and the step that the solver record retained.
///
/// Inputs: `trials` (at least one mapping with `step_size`, `objective_value`, and `phase`; a nonfinite
/// `step_size` omits and counts the trial, `objective_value` is None when the proposal was not evaluated, and
/// `phase` is the saved phase name, such as "bracketing", "sectioning", or "backtracking"), `iteration`
/// (one-based solver record), `search_step_size` (the returned step, finite), `design_step_size` (the step of
/// the solver record, zero after a rejected search), `converged` (the completion test of the search), and
/// `selected_objective_value` (the record objective). Optional `curve` holds at least two objective values at
/// the steps of `line_search_curve_step_sizes(trials, search_step_size=..., discretization=len(curve))`.
#[pyfunction(name="line_search_progress_svg",signature=(trials,*,iteration,search_step_size,design_step_size,converged,selected_objective_value,curve=None,frame=None,figure=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "The trials, the record fields, the curve, and the frame are distinct public keywords."
)]
fn py_line_search_progress(
    trials: Vec<Bound<'_, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] iteration: usize,
    #[pyo3(from_py_with = checked_extract)] search_step_size: f64,
    #[pyo3(from_py_with = checked_extract)] design_step_size: f64,
    #[pyo3(from_py_with = checked_extract)] converged: bool,
    #[pyo3(from_py_with = checked_extract)] selected_objective_value: f64,
    curve: Option<RealArray1>,
    #[pyo3(from_py_with = checked_extract)] frame: Option<usize>,
    figure: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let copied = line_search_trials(&trials)?;
    let native = native_trials(&copied);
    let trace = LineSearchTrace {
        iteration,
        trials: &native,
        search_step_size,
        design_step_size,
        converged,
        selected_objective_value,
    };
    let curve = curve.map(|values| values.0.to_vec());
    Ok(PySvgPlot {
        inner: line_search_progress_svg(&trace, curve.as_deref(), frame, &figure_options(figure)?)
            .map_err(native_error)?,
    })
}

/// Return the step sizes of the reference curve of `line_search_progress_svg`.
///
/// Output: `discretization` equally spaced steps from 0 to the largest of the finite trial
/// steps, `search_step_size`, and zero (NumPy `linspace`). Evaluate the objective at
/// `starting_point + step * search_direction` for each step and pass the values as `curve`.
/// Errors (`ValueError`): `discretization < 2` and a nonfinite `search_step_size`.
#[pyfunction(name="line_search_curve_step_sizes",signature=(trials,*,search_step_size,discretization))]
fn py_line_search_curve_step_sizes(
    trials: Vec<Bound<'_, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] search_step_size: f64,
    #[pyo3(from_py_with = checked_extract)] discretization: usize,
) -> PyResult<Vec<f64>> {
    let copied = line_search_trials(&trials)?;
    let native = native_trials(&copied);
    // The step sizes read only the trials and the returned step; the other record fields take
    // neutral values that the method does not read.
    let trace = LineSearchTrace {
        iteration: 1,
        trials: &native,
        search_step_size,
        design_step_size: search_step_size,
        converged: true,
        selected_objective_value: f64::NAN,
    };
    trace.curve_step_sizes(discretization).map_err(native_error)
}

/// Copied residual grids of a constraint slice.
struct SliceArrays {
    x: Vec<f64>,
    y: Vec<f64>,
    inequality: Vec<RealArray2>,
    equality: Vec<RealArray2>,
}

/// Draw the constrained progress of a run.
///
/// The figure has the design panel (two variables), the objective history, and the largest constraint
/// violation.
///
/// Inputs: `path`, `iterations` (one per path row, 0 for the start), `objective`, and `records`
/// (at least one mapping with `path_row`, `violation` (nonnegative; NaN or `+inf` is skipped and
/// counted), and `feasible`, with strictly increasing path rows), and the bounds. Optional
/// `tolerance` (shared feasibility tolerance), `contour` (`ObjectiveBackground` of pair `[0, 1]`), and `constraints` (a mapping with grid
/// nodes `x`, `y` and lists of residual grids `inequality` (`c(x) <= 0`) and `equality`
/// (`h(x) = 0`)) draw the background of a two-variable run.
#[pyfunction(name="constraint_progress_svg",signature=(path,iterations,objective,records,lower,upper,*,tolerance=None,contour=None,constraints=None,frame=None,optimization_method=None,design_variable_names=None,arrow_scale=0.01,include_legend=true,use_design_space_as_axis_limits=true,background_label="objective",figure=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "The run arrays, the backgrounds, the frame, and each view option are distinct public keywords."
)]
fn py_constraint_progress(
    path: RealArray2,
    #[pyo3(from_py_with = checked_extract)] iterations: Vec<usize>,
    objective: RealArray1,
    records: Vec<Bound<'_, PyDict>>,
    lower: RealArray1,
    upper: RealArray1,
    #[pyo3(from_py_with = checked_extract)] tolerance: Option<f64>,
    contour: Option<PyRef<'_, PyObjectiveBackground>>,
    constraints: Option<&Bound<'_, PyDict>>,
    #[pyo3(from_py_with = checked_extract)] frame: Option<usize>,
    optimization_method: Option<String>,
    design_variable_names: Option<Vec<String>>,
    #[pyo3(from_py_with = checked_extract)] arrow_scale: f64,
    #[pyo3(from_py_with = checked_extract)] include_legend: bool,
    #[pyo3(from_py_with = checked_extract)] use_design_space_as_axis_limits: bool,
    background_label: &str,
    figure: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let mut native_records = Vec::with_capacity(records.len());
    for record in &records {
        check_keys(record, &["path_row", "violation", "feasible"])?;
        native_records.push(ConstraintRecord {
            path_row: checked_extract(&required(record, "path_row")?)?,
            violation: checked_extract(&required(record, "violation")?)?,
            feasible: checked_extract(&required(record, "feasible")?)?,
        });
    }
    let slice = constraints
        .map(|record| -> PyResult<SliceArrays> {
            check_keys(record, &["x", "y", "inequality", "equality"])?;
            let grids = |key: &str| -> PyResult<Vec<RealArray2>> {
                match record.get_item(key)? {
                    Some(value) if !value.is_none() => value.extract(),
                    _ => Ok(Vec::new()),
                }
            };
            Ok(SliceArrays {
                x: required(record, "x")?.extract::<RealArray1>()?.0.to_vec(),
                y: required(record, "y")?.extract::<RealArray1>()?.0.to_vec(),
                inequality: grids("inequality")?,
                equality: grids("equality")?,
            })
        })
        .transpose()?;
    let slice_views = slice.as_ref().map(|slice| {
        (
            slice
                .inequality
                .iter()
                .map(|v| v.as_array())
                .collect::<Vec<_>>(),
            slice
                .equality
                .iter()
                .map(|v| v.as_array())
                .collect::<Vec<_>>(),
        )
    });
    let native_slice =
        slice
            .as_ref()
            .zip(slice_views.as_ref())
            .map(|(slice, (inequality, equality))| ConstraintSlice {
                x: &slice.x,
                y: &slice.y,
                inequality,
                equality,
            });
    let data = ConstraintProgressData {
        path: path.as_array(),
        iterations: &iterations,
        objective: &objective.0.to_vec(),
        records: &native_records,
        lower: lower.as_array(),
        upper: upper.as_array(),
        tolerance,
        contour: contour.as_ref().map(|contour| &contour.inner),
        constraints: native_slice.as_ref(),
    };
    let view_options = ConstraintProgressOptions {
        optimization_method,
        design_variable_names,
        arrow_scale,
        include_legend,
        use_design_space_as_axis_limits,
        background_label: background_label.to_string(),
    };
    Ok(PySvgPlot {
        inner: constraint_progress_svg(&data, frame, &view_options, &figure_options(figure)?)
            .map_err(native_error)?,
    })
}

/// Draw the generations of a population method as a lower-triangle matrix of pair panels.
///
/// Inputs: `frames` (at least one mapping with `iteration` (one-based), `current` (the
/// population the generation started from), and `next` (the population it produced)),
/// `initial_population` (at least one finite design row), and the bounds (at least two
/// variables). `method` names the title. Optional `contour` is the `ObjectiveBackground` of a
/// two-variable problem, in the shown orientation. `selected_variables` chooses at most 11 matrix variables in display order.
#[pyfunction(name="population_progress_svg",signature=(frames,initial_population,lower,upper,*,method="Population",contour=None,frame=None,selected_variables=None,variable_names=None,include_legend=true,use_design_space_as_axis_limits=true,figure=None))]
#[allow(
    clippy::too_many_arguments,
    reason = "The generations, the bounds, the background, the frame, and each view option are distinct public keywords."
)]
fn py_population_progress(
    frames: Vec<Bound<'_, PyDict>>,
    initial_population: RealArray2,
    lower: RealArray1,
    upper: RealArray1,
    method: &str,
    contour: Option<PyRef<'_, PyObjectiveBackground>>,
    #[pyo3(from_py_with = checked_extract)] frame: Option<usize>,
    #[pyo3(from_py_with = checked_extract)] selected_variables: Option<Vec<usize>>,
    variable_names: Option<Vec<String>>,
    #[pyo3(from_py_with = checked_extract)] include_legend: bool,
    #[pyo3(from_py_with = checked_extract)] use_design_space_as_axis_limits: bool,
    figure: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let mut copied = Vec::with_capacity(frames.len());
    for record in &frames {
        check_keys(record, &["iteration", "current", "next"])?;
        copied.push((
            checked_extract::<usize>(&required(record, "iteration")?)?,
            required(record, "current")?.extract::<RealArray2>()?,
            required(record, "next")?.extract::<RealArray2>()?,
        ));
    }
    let native_frames: Vec<PopulationFrame<'_>> = copied
        .iter()
        .map(|(iteration, current, next)| PopulationFrame {
            iteration: *iteration,
            current: current.as_array(),
            next: next.as_array(),
        })
        .collect();
    let data = PopulationProgressData {
        frames: &native_frames,
        initial_population: initial_population.as_array(),
        lower: lower.as_array(),
        upper: upper.as_array(),
        method,
        contour: contour.as_ref().map(|contour| &contour.inner),
    };
    let view_options = PopulationProgressOptions {
        selected_variables,
        variable_names,
        include_legend,
        use_design_space_as_axis_limits,
    };
    Ok(PySvgPlot {
        inner: population_progress_svg(&data, frame, &view_options, &figure_options(figure)?)
            .map_err(native_error)?,
    })
}

/// Register the optimization progress views and their helpers.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("POPULATION_MATRIX_VARIABLES", POPULATION_MATRIX_VARIABLES)?;
    module.add_function(wrap_pyfunction!(py_design_limits, module)?)?;
    module.add_function(wrap_pyfunction!(py_objective_progress_pairs, module)?)?;
    module.add_function(wrap_pyfunction!(py_population_matrix_pairs, module)?)?;
    module.add_function(wrap_pyfunction!(py_objective_progress, module)?)?;
    module.add_function(wrap_pyfunction!(py_gradient_progress, module)?)?;
    module.add_function(wrap_pyfunction!(py_wolfe_conditions, module)?)?;
    module.add_function(wrap_pyfunction!(py_line_search_progress, module)?)?;
    module.add_function(wrap_pyfunction!(py_line_search_curve_step_sizes, module)?)?;
    module.add_function(wrap_pyfunction!(py_constraint_progress, module)?)?;
    module.add_function(wrap_pyfunction!(py_population_progress, module)?)?;
    Ok(())
}
