//! Bind the population stage views of differential evolution, the genetic algorithm, and
//! particle swarm: the stage figure and the geometry that it draws.
//!
//! A stage view replays retained generations of a population run. The caller supplies a history
//! mapping with the design bounds, the optional initial and final populations, and one record
//! mapping per retained generation. Each record names its `stage` and holds NumPy arrays with the
//! DesignOptPy field names. The binding copies every array and builds the borrowed native history;
//! no view reruns an operator or evaluates a model.

use super::plotting::{PySvgPlot, check_keys, plot_options, required};
use super::plotting_point_results::default_or_names;
use super::scalars::checked_extract;
use super::{BooleanArray1, RealArray1, RealArray2, native_error};
use designopt_plotting::*;
use ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Owned copy of one retained generation; `view` borrows it as a native stage record.
enum StageRecordArrays {
    /// Arrays of one differential-evolution generation.
    DifferentialEvolution {
        iteration: usize,
        starting_population: Array2<f64>,
        donor_indices: Vec<[usize; 3]>,
        donor_vectors: Array2<f64>,
        trial_vectors: Array2<f64>,
        accepted: Vec<bool>,
    },
    /// Arrays of one genetic-algorithm generation.
    GeneticAlgorithm {
        iteration: usize,
        starting_population: Array2<f64>,
        parent_indices: Vec<[usize; 2]>,
        offspring: Array2<f64>,
        mutated: Array2<f64>,
        crossover_is_offspring: Vec<bool>,
        mutation_is_mutated: Vec<bool>,
        survivor_is_new: Vec<bool>,
    },
    /// Arrays of one particle-swarm generation.
    ParticleSwarm {
        iteration: usize,
        starting_population: Array2<f64>,
        population: Array2<f64>,
        velocities: Array2<f64>,
        starting_personal_best_positions: Array2<f64>,
        starting_global_best_position: Option<Array1<f64>>,
    },
}

impl StageRecordArrays {
    /// Borrow the copied arrays as the native record of the same stage.
    fn view(&self) -> PopulationStageRecord<'_> {
        match self {
            Self::DifferentialEvolution {
                iteration,
                starting_population,
                donor_indices,
                donor_vectors,
                trial_vectors,
                accepted,
            } => PopulationStageRecord::DifferentialEvolution {
                iteration: *iteration,
                starting_population: starting_population.view(),
                donor_indices,
                donor_vectors: donor_vectors.view(),
                trial_vectors: trial_vectors.view(),
                accepted,
            },
            Self::GeneticAlgorithm {
                iteration,
                starting_population,
                parent_indices,
                offspring,
                mutated,
                crossover_is_offspring,
                mutation_is_mutated,
                survivor_is_new,
            } => PopulationStageRecord::GeneticAlgorithm {
                iteration: *iteration,
                starting_population: starting_population.view(),
                parent_indices,
                offspring: offspring.view(),
                mutated: mutated.view(),
                crossover_is_offspring,
                mutation_is_mutated,
                survivor_is_new,
            },
            Self::ParticleSwarm {
                iteration,
                starting_population,
                population,
                velocities,
                starting_personal_best_positions,
                starting_global_best_position,
            } => PopulationStageRecord::ParticleSwarm {
                iteration: *iteration,
                starting_population: starting_population.view(),
                population: population.view(),
                velocities: velocities.view(),
                starting_personal_best_positions: starting_personal_best_positions.view(),
                starting_global_best_position: starting_global_best_position
                    .as_ref()
                    .map(|best| best.view()),
            },
        }
    }
}

/// Owned copy of a stage history mapping; `view` borrows it as the native history.
struct StageHistoryArrays {
    lower: Array1<f64>,
    upper: Array1<f64>,
    initial_population: Option<Array2<f64>>,
    final_population: Option<Array2<f64>>,
    records: Vec<StageRecordArrays>,
}

impl StageHistoryArrays {
    /// Borrow the copied arrays as the native `PopulationStageHistory`.
    fn view(&self) -> PopulationStageHistory<'_> {
        PopulationStageHistory {
            lower: self.lower.view(),
            upper: self.upper.view(),
            initial_population: self.initial_population.as_ref().map(|p| p.view()),
            final_population: self.final_population.as_ref().map(|p| p.view()),
            records: self.records.iter().map(StageRecordArrays::view).collect(),
        }
    }
}

/// Return the optional value of `key`: None when the key is absent or holds None, so an explicit
/// None keeps the native absent value. The Bayesian and surrogate figure readers share it.
pub(super) fn optional<'py>(
    record: &Bound<'py, PyDict>,
    key: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    Ok(record.get_item(key)?.filter(|value| !value.is_none()))
}

/// Copy a required float matrix field of a record (one design per row).
fn matrix(record: &Bound<'_, PyDict>, key: &str) -> PyResult<Array2<f64>> {
    Ok(required(record, key)?.extract::<RealArray2>()?.0)
}

/// Copy a required Boolean mask field of a record (one entry per row; numbers are rejected).
fn mask(record: &Bound<'_, PyDict>, key: &str) -> PyResult<Vec<bool>> {
    Ok(required(record, key)?
        .extract::<BooleanArray1>()?
        .0
        .to_vec())
}

/// Copy one stage record mapping.
///
/// Input: a mapping with `stage` (`"differential_evolution"`, `"genetic_algorithm"`, or
/// `"particle_swarm"`, the `PopulationStage::as_str` names), `iteration` (one-based), and
/// `starting_population`, plus the fields of that stage:
/// - differential evolution: `donor_indices` (three zero-based rows per target), `donor_vectors`,
///   `trial_vectors`, `accepted` (Booleans);
/// - genetic algorithm: `parent_indices` (two zero-based rows per couple; zero couples allowed),
///   `offspring`, `mutated`, `crossover_is_offspring`, `mutation_is_mutated`, `survivor_is_new`;
/// - particle swarm: `population`, `velocities`, `starting_personal_best_positions`, and
///   `starting_global_best_position` (a vector, or None or absent before any finite observation).
///
/// Output: the owned arrays. Errors: `ValueError` for an unknown stage, a missing field, or a key
/// of another stage; `TypeError` for an array kind that is not real or not Boolean. The native
/// view checks shapes and indices.
fn stage_record(record: &Bound<'_, PyDict>) -> PyResult<StageRecordArrays> {
    let name: String = checked_extract(&required(record, "stage")?)?;
    let stage = PopulationStage::from_name(&name).ok_or_else(|| {
        PyValueError::new_err(
            "stage must be differential_evolution, genetic_algorithm, or particle_swarm",
        )
    })?;
    let iteration: usize = checked_extract(&required(record, "iteration")?)?;
    Ok(match stage {
        PopulationStage::DifferentialEvolution => {
            check_keys(
                record,
                &[
                    "stage",
                    "iteration",
                    "starting_population",
                    "donor_indices",
                    "donor_vectors",
                    "trial_vectors",
                    "accepted",
                ],
            )?;
            StageRecordArrays::DifferentialEvolution {
                iteration,
                starting_population: matrix(record, "starting_population")?,
                donor_indices: checked_extract(&required(record, "donor_indices")?)?,
                donor_vectors: matrix(record, "donor_vectors")?,
                trial_vectors: matrix(record, "trial_vectors")?,
                accepted: mask(record, "accepted")?,
            }
        }
        PopulationStage::GeneticAlgorithm => {
            check_keys(
                record,
                &[
                    "stage",
                    "iteration",
                    "starting_population",
                    "parent_indices",
                    "offspring",
                    "mutated",
                    "crossover_is_offspring",
                    "mutation_is_mutated",
                    "survivor_is_new",
                ],
            )?;
            StageRecordArrays::GeneticAlgorithm {
                iteration,
                starting_population: matrix(record, "starting_population")?,
                parent_indices: checked_extract(&required(record, "parent_indices")?)?,
                offspring: matrix(record, "offspring")?,
                mutated: matrix(record, "mutated")?,
                crossover_is_offspring: mask(record, "crossover_is_offspring")?,
                mutation_is_mutated: mask(record, "mutation_is_mutated")?,
                survivor_is_new: mask(record, "survivor_is_new")?,
            }
        }
        PopulationStage::ParticleSwarm => {
            check_keys(
                record,
                &[
                    "stage",
                    "iteration",
                    "starting_population",
                    "population",
                    "velocities",
                    "starting_personal_best_positions",
                    "starting_global_best_position",
                ],
            )?;
            StageRecordArrays::ParticleSwarm {
                iteration,
                starting_population: matrix(record, "starting_population")?,
                population: matrix(record, "population")?,
                velocities: matrix(record, "velocities")?,
                starting_personal_best_positions: matrix(
                    record,
                    "starting_personal_best_positions",
                )?,
                starting_global_best_position: optional(record, "starting_global_best_position")?
                    .map(|value| value.extract::<RealArray1>().map(|best| best.0))
                    .transpose()?,
            }
        }
    })
}

/// Copy a stage history mapping: `lower`, `upper`, optional `initial_population` and
/// `final_population` (None or absent when the run did not retain them), and `records` (a
/// sequence of stage record mappings, one per animation frame). Unknown keys raise `ValueError`.
fn stage_history(history: &Bound<'_, PyDict>) -> PyResult<StageHistoryArrays> {
    check_keys(
        history,
        &[
            "lower",
            "upper",
            "initial_population",
            "final_population",
            "records",
        ],
    )?;
    let population = |key: &str| -> PyResult<Option<Array2<f64>>> {
        optional(history, key)?
            .map(|value| value.extract::<RealArray2>().map(|array| array.0))
            .transpose()
    };
    let mut records = Vec::new();
    for record in required(history, "records")?.try_iter()? {
        records.push(stage_record(record?.cast::<PyDict>()?)?);
    }
    Ok(StageHistoryArrays {
        lower: required(history, "lower")?.extract::<RealArray1>()?.0,
        upper: required(history, "upper")?.extract::<RealArray1>()?.0,
        initial_population: population("initial_population")?,
        final_population: population("final_population")?,
        records,
    })
}

/// Copy the optional objective grid mapping `{"x", "y", "values"}` of a two-variable problem:
/// nodes of variable 0 (across) and variable 1 (up), and values indexed `[y, x]`. The native view
/// checks that the nodes increase strictly and that every value is finite.
fn objective_grid(contour: Option<&Bound<'_, PyDict>>) -> PyResult<Option<ObjectiveGrid>> {
    let Some(contour) = contour else {
        return Ok(None);
    };
    check_keys(contour, &["x", "y", "values"])?;
    Ok(Some(ObjectiveGrid {
        x: required(contour, "x")?.extract::<RealArray1>()?.0.to_vec(),
        y: required(contour, "y")?.extract::<RealArray1>()?.0.to_vec(),
        values: matrix(contour, "values")?,
    }))
}

/// Parse the `style` mapping into `PopulationStageOptions`; omitted keys keep the native defaults.
///
/// Keys: `variable_names` (None gives `x1`, `x2`, ...; an empty sequence raises the name-count
/// error), `use_design_space_as_axis_limits`, `show_grid`, `include_legend`, `number_of_rows` and
/// `number_of_columns` (particle swarm only; None derives them), and `selected_pairs` (zero-based
/// `[across, up]` pairs or None). Unknown keys raise
/// `ValueError("unknown population stage option: {name}")`; the native view checks the values.
fn stage_options(style: Option<&Bound<'_, PyDict>>) -> PyResult<PopulationStageOptions> {
    let mut result = PopulationStageOptions::default();
    for (key, value) in style.into_iter().flatten() {
        match key.extract::<String>()?.as_str() {
            "variable_names" => {
                result.variable_names = default_or_names(
                    &value,
                    "variable_names must contain one name per design variable",
                )?
            }
            "use_design_space_as_axis_limits" => {
                result.use_design_space_as_axis_limits = checked_extract(&value)?
            }
            "show_grid" => result.show_grid = checked_extract(&value)?,
            "include_legend" => result.include_legend = checked_extract(&value)?,
            "number_of_rows" => result.number_of_rows = checked_extract(&value)?,
            "number_of_columns" => result.number_of_columns = checked_extract(&value)?,
            "selected_pairs" => result.selected_pairs = checked_extract(&value)?,
            name => {
                return Err(PyValueError::new_err(format!(
                    "unknown population stage option: {name}"
                )));
            }
        }
    }
    Ok(result)
}

/// Return `[across, up]` points as a float64 array of shape `(n, 2)`; nonfinite entries stay.
pub(super) fn points_array<'py>(py: Python<'py>, points: &[[f64; 2]]) -> Bound<'py, PyArray2<f64>> {
    Array2::from_shape_fn((points.len(), 2), |(row, column)| points[row][column]).into_pyarray(py)
}

/// Return `[start, end]` arrows as a float64 array of shape `(n, 2, 2)`.
fn arrows_array<'py>(py: Python<'py>, arrows: &[[[f64; 2]; 2]]) -> Bound<'py, PyArray3<f64>> {
    Array3::from_shape_fn((arrows.len(), 2, 2), |(index, end, axis)| {
        arrows[index][end][axis]
    })
    .into_pyarray(py)
}

/// Return a list of polylines, each a float64 array of shape `(k, 2)`.
fn polylines_list<'py>(py: Python<'py>, lines: &[Vec<[f64; 2]>]) -> PyResult<Bound<'py, PyList>> {
    PyList::new(py, lines.iter().map(|line| points_array(py, line)))
}

/// Convert one native stage panel into a dictionary with one key per `StagePanel` field.
///
/// Point lists become float64 arrays of shape `(n, 2)`, arrows `(n, 2, 2)`, single points and
/// axis limits tuples, and the ring roles their `RingRole::as_str` names. Unavailable values
/// (a missing heading, step, ring name, or stack note) are None.
fn panel_to_python<'py>(py: Python<'py>, panel: &StagePanel) -> PyResult<Bound<'py, PyDict>> {
    let layers = PyList::empty(py);
    for layer in &panel.layers {
        let item = PyDict::new(py);
        item.set_item("role", &layer.role)?;
        item.set_item("points", points_array(py, &layer.points))?;
        layers.append(item)?;
    }
    let connectors = PyList::empty(py);
    for set in &panel.connectors {
        let item = PyDict::new(py);
        item.set_item("role", &set.role)?;
        item.set_item("dashed", set.dashed)?;
        item.set_item("polylines", polylines_list(py, &set.polylines)?)?;
        connectors.append(item)?;
    }
    let arrows = PyList::empty(py);
    for set in &panel.arrows {
        let item = PyDict::new(py);
        item.set_item("role", &set.role)?;
        item.set_item("arrows", arrows_array(py, &set.arrows))?;
        arrows.append(item)?;
    }
    let rings = PyList::empty(py);
    for ring in &panel.highlight.rings {
        let item = PyDict::new(py);
        item.set_item("point", (ring.point[0], ring.point[1]))?;
        item.set_item("role", ring.role.as_str())?;
        item.set_item("name", &ring.name)?;
        rings.append(item)?;
    }
    let highlight = PyDict::new(py);
    highlight.set_item("links", polylines_list(py, &panel.highlight.links)?)?;
    highlight.set_item("dashed_links", panel.highlight.dashed_links)?;
    // The step `[start, end]` becomes one array of shape (2, 2).
    highlight.set_item(
        "step",
        panel
            .highlight
            .step
            .as_ref()
            .map(|step| points_array(py, step)),
    )?;
    highlight.set_item("rings", rings)?;
    let stack_note = match &panel.stack_note {
        Some(note) => {
            let item = PyDict::new(py);
            item.set_item("text", &note.text)?;
            item.set_item("at", (note.at[0], note.at[1]))?;
            Some(item)
        }
        None => None,
    };
    let legend = PyList::empty(py);
    for entry in &panel.legend {
        let item = PyDict::new(py);
        item.set_item("text", &entry.text)?;
        item.set_item("present", entry.present)?;
        legend.append(item)?;
    }
    let result = PyDict::new(py);
    result.set_item("cell", panel.cell)?;
    result.set_item("pair", panel.pair)?;
    result.set_item("heading", &panel.heading)?;
    result.set_item("layers", layers)?;
    result.set_item("connectors", connectors)?;
    result.set_item("arrows", arrows)?;
    result.set_item("highlight", highlight)?;
    result.set_item("stack_note", stack_note)?;
    result.set_item("legend", legend)?;
    result.set_item("x_limits", panel.x_limits)?;
    result.set_item("y_limits", panel.y_limits)?;
    result.set_item("equal_aspect", panel.equal_aspect)?;
    result.set_item("outside", points_array(py, &panel.outside))?;
    Ok(result)
}

/// Convert the native `PopulationStageData` into a dictionary with one key per field.
fn stage_data_to_python<'py>(
    py: Python<'py>,
    data: &PopulationStageData,
) -> PyResult<Bound<'py, PyDict>> {
    let panels = PyList::empty(py);
    for panel in &data.panels {
        panels.append(panel_to_python(py, panel)?)?;
    }
    let result = PyDict::new(py);
    result.set_item("stage", data.stage.as_str())?;
    result.set_item("iteration", data.iteration)?;
    result.set_item("population_size", data.population_size)?;
    result.set_item("pairs", &data.pairs)?;
    result.set_item("grid", data.grid)?;
    result.set_item("panels", panels)?;
    result.set_item("title", &data.title)?;
    result.set_item("footnote", &data.footnote)?;
    result.set_item("zoomed_variables", &data.zoomed_variables)?;
    result.set_item("outside_markers", data.outside_markers)?;
    Ok(result)
}

/// Return the geometry of one population stage view: the numbers that `population_stage_svg`
/// draws.
///
/// Inputs: `history` (bounds of at least two variables, optional initial and final populations,
/// and at least one record of one stage), `frame` (None for the static view of the last record,
/// or a zero-based record index for one animation frame), an optional `contour` grid of a
/// two-variable problem, and `style` (`PopulationStageOptions` keys). Output: a dictionary with
/// `stage`, `iteration`, `population_size`, `pairs`, `grid` (`[rows, columns]`), `panels`,
/// `title`, `footnote`, `zoomed_variables`, and `outside_markers`. Layer points keep nonfinite
/// positions. Errors (`ValueError`): the native input errors, such as a mixed history, misaligned
/// arrays, an index outside the population, and a frame outside the records.
#[pyfunction(name = "population_stage_data", signature = (history, *, frame=None, contour=None, style=None))]
fn py_population_stage_data<'py>(
    py: Python<'py>,
    history: &Bound<'py, PyDict>,
    #[pyo3(from_py_with = checked_extract)] frame: Option<usize>,
    contour: Option<&Bound<'py, PyDict>>,
    style: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let arrays = stage_history(history)?;
    let grid = objective_grid(contour)?;
    let data = population_stage_data(&arrays.view(), frame, grid.as_ref(), &stage_options(style)?)
        .map_err(native_error)?;
    stage_data_to_python(py, &data)
}

/// Draw one population stage view: four stage panels per coordinate pair for differential
/// evolution and the genetic algorithm, or one swarm panel per pair for particle swarm.
///
/// Inputs: as `population_stage_data`, plus `options` (`PlotOptions`: size, title, item limit, and
/// text sizes; the panels draw linear axes only). `frame=None` draws the static view of the last
/// record with the zoom to the designs; `frame=k` draws animation frame `k` with bound limits, so
/// every frame of one history has the same size for `write_frame_sequence` and `write_gif`.
/// Output: `plotted` counts the finite design markers and `skipped` the markers with a nonfinite
/// coordinate. Errors (`ValueError`): the native input and layout errors.
#[pyfunction(name = "population_stage_svg", signature = (history, *, frame=None, contour=None, style=None, options=None))]
fn py_population_stage_svg(
    history: &Bound<'_, PyDict>,
    #[pyo3(from_py_with = checked_extract)] frame: Option<usize>,
    contour: Option<&Bound<'_, PyDict>>,
    style: Option<&Bound<'_, PyDict>>,
    options: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let arrays = stage_history(history)?;
    let grid = objective_grid(contour)?;
    let style = stage_options(style)?;
    let plot = plot_options(options)?;
    Ok(PySvgPlot {
        inner: population_stage_svg(&arrays.view(), frame, grid.as_ref(), &style, &plot)
            .map_err(native_error)?,
    })
}

/// Register the population stage views and their layout constants.
pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("MAX_STAGE_PAIR_ROWS", MAX_STAGE_PAIR_ROWS)?;
    module.add("MAX_SWARM_PANELS", MAX_SWARM_PANELS)?;
    module.add("MAX_CONNECTED_GROUPS", MAX_CONNECTED_GROUPS)?;
    module.add("STACK_TOLERANCE", STACK_TOLERANCE)?;
    module.add_function(wrap_pyfunction!(py_population_stage_data, module)?)?;
    module.add_function(wrap_pyfunction!(py_population_stage_svg, module)?)?;
    Ok(())
}
