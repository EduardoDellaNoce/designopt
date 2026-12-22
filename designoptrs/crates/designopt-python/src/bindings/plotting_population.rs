//! Population stage views of differential evolution, the genetic algorithm, and particle swarm.

use super::plotting::{PySvgPlot, check_keys, figure_options, required};
use super::plotting_point_results::default_or_names;
use super::scalars::{CheckedFromPython, checked_extract};
use super::{BooleanArray1, RealArray1, RealArray2, native_error};
use designopt_plotting::*;
use designopt_point::population::DifferentialEvolutionAdaptation;
use ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyArray2, PyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

/// Owned copy of one retained generation; `view` borrows it as a stage record.
enum StageRecordArrays {
    /// Arrays of one differential-evolution generation.
    DifferentialEvolution {
        iteration: usize,
        starting_population: Array2<f64>,
        donor_indices: Array2<usize>,
        strategy_indices: Option<Vec<usize>>,
        starting_best_index: Option<usize>,
        donor_coordinates: Option<Array2<bool>>,
        forced_coordinates: Option<Vec<Option<usize>>>,
        adaptation: Option<Box<DifferentialEvolutionAdaptation>>,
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
    /// Borrow the copied arrays as the stage record of the same stage.
    fn view(&self) -> PopulationStageRecord<'_> {
        match self {
            Self::DifferentialEvolution {
                iteration,
                starting_population,
                donor_indices,
                strategy_indices,
                starting_best_index,
                donor_coordinates,
                forced_coordinates,
                adaptation,
                donor_vectors,
                trial_vectors,
                accepted,
            } => PopulationStageRecord::DifferentialEvolution {
                iteration: *iteration,
                starting_population: starting_population.view(),
                donor_indices: donor_indices.view(),
                strategy_indices: strategy_indices.as_deref(),
                starting_best_index: *starting_best_index,
                donor_coordinates: donor_coordinates.as_ref().map(|m| m.view()),
                forced_coordinates: forced_coordinates.as_deref(),
                adaptation: adaptation.as_ref().map(|a| DifferentialStageAdaptation {
                    mutation_factors: &a.mutation_factors,
                    crossover_probabilities: &a.crossover_probabilities,
                    member_mutation_factors: a.member_mutation_factors.as_deref(),
                    member_crossover_probabilities: a.member_crossover_probabilities.as_deref(),
                    strategy_probabilities: a.strategy_probabilities.as_ref(),
                    attraction_factors: a.attraction_factors.as_deref(),
                }),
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

/// Owned copy of a stage history mapping; `view` borrows it as the stage history.
struct StageHistoryArrays {
    lower: Array1<f64>,
    upper: Array1<f64>,
    initial_population: Option<Array2<f64>>,
    final_population: Option<Array2<f64>>,
    records: Vec<StageRecordArrays>,
}

impl StageHistoryArrays {
    /// Borrow the copied arrays as the `PopulationStageHistory`.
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

/// Return the optional value of `key`; an absent key and an explicit None both give None.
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

/// Require equal row lengths before flattening, even when errors would cancel in the total.
fn rectangular<T: CheckedFromPython>(value: &Bound<'_, PyAny>, key: &str) -> PyResult<Array2<T>> {
    let rows: Vec<Vec<T>> = checked_extract(value)?;
    let columns = rows.first().map_or(0, Vec::len);
    let invalid = || PyValueError::new_err(format!("{key} must be a rectangular matrix"));
    if rows.iter().any(|row| row.len() != columns) {
        return Err(invalid());
    }
    Array2::from_shape_vec((rows.len(), columns), rows.into_iter().flatten().collect())
        .map_err(|_| invalid())
}

/// Read a retained field without filling in missing evidence.
fn checked_optional<T: CheckedFromPython>(
    record: &Bound<'_, PyDict>,
    key: &str,
) -> PyResult<Option<T>> {
    optional(record, key)?
        .as_ref()
        .map(checked_extract)
        .transpose()
}

/// Accept the solver's adaptation record directly. Only the displayed controls need copies.
fn adaptation_record(value: &Bound<'_, PyAny>) -> PyResult<Box<DifferentialEvolutionAdaptation>> {
    let record = value.cast::<PyDict>()?;
    check_keys(
        record,
        &[
            "mutation_factors",
            "crossover_probabilities",
            "member_mutation_factors",
            "member_crossover_probabilities",
            "strategy_probabilities",
            "attraction_factors",
            "crossover_means",
            "strategy_attempts",
            "strategy_successes",
        ],
    )?;
    Ok(Box::new(DifferentialEvolutionAdaptation {
        mutation_factors: checked_extract(&required(record, "mutation_factors")?)?,
        crossover_probabilities: checked_extract(&required(record, "crossover_probabilities")?)?,
        member_mutation_factors: checked_optional(record, "member_mutation_factors")?,
        member_crossover_probabilities: checked_optional(record, "member_crossover_probabilities")?,
        strategy_probabilities: checked_optional(record, "strategy_probabilities")?,
        attraction_factors: checked_optional(record, "attraction_factors")?,
        ..Default::default()
    }))
}

/// Copy one stage record mapping with the keys that `population_stage_data` lists.
///
/// Raises `ValueError` for an unknown stage, a missing field, or a key of another stage, and `TypeError`
/// for an array kind that is not real or not Boolean. The view checks shapes and indices.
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
                    "strategy_indices",
                    "starting_best_index",
                    "donor_coordinates",
                    "forced_coordinates",
                    "adaptation",
                    "donor_vectors",
                    "trial_vectors",
                    "accepted",
                ],
            )?;
            StageRecordArrays::DifferentialEvolution {
                iteration,
                starting_population: matrix(record, "starting_population")?,
                donor_indices: rectangular(&required(record, "donor_indices")?, "donor_indices")?,
                strategy_indices: checked_optional(record, "strategy_indices")?,
                starting_best_index: checked_optional(record, "starting_best_index")?,
                donor_coordinates: optional(record, "donor_coordinates")?
                    .as_ref()
                    .map(|value| rectangular(value, "donor_coordinates"))
                    .transpose()?,
                forced_coordinates: checked_optional(record, "forced_coordinates")?,
                adaptation: optional(record, "adaptation")?
                    .as_ref()
                    .map(adaptation_record)
                    .transpose()?,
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

/// Copy a stage history mapping with the keys that `population_stage_data` lists.
///
/// Unknown keys raise `ValueError`.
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

/// Copy the optional objective grid mapping `{"x", "y", "values"}` of a two-variable problem.
///
/// The view checks that the nodes increase strictly and that every value is finite.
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

/// Parse the `style` mapping of `population_stage_data` into `PopulationStageOptions`.
///
/// Omitted keys keep the defaults. Unknown keys raise `ValueError("unknown population stage option:
/// {name}")`; the view checks the values.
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

/// Convert one stage panel into a dictionary with one key per `StagePanel` field.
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
    result.set_item("zoomed", panel.zoomed)?;
    result.set_item("outside", points_array(py, &panel.outside))?;
    Ok(result)
}

/// Convert the `PopulationStageData` into a dictionary with one key per field.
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
    result.set_item("notes", &data.notes)?;
    result.set_item("footnote", &data.footnote)?;
    result.set_item("zoomed_variables", &data.zoomed_variables)?;
    result.set_item("outside_markers", data.outside_markers)?;
    Ok(result)
}

/// Return the geometry of one population stage view: the numbers that `population_stage_svg` draws.
///
/// A stage view replays the retained generations of a population run; it reruns no operator and
/// evaluates no model.
///
/// Inputs:
/// - `history`: a mapping with `lower`, `upper` (at least two variables), the optional
///   `initial_population` and `final_population` (None or absent when the run did not retain them), and
///   `records`, one mapping per retained generation. Each record has `stage` ("differential_evolution",
///   "genetic_algorithm", or "particle_swarm"), `iteration` (one-based), `starting_population`, and the
///   arrays of its stage:
///   - differential evolution: `donor_indices` (three zero-based rows per target, five for SaDE),
///     `donor_vectors`, `trial_vectors`, and `accepted` (Booleans). For SaDE include `strategy_indices`
///     and, for rand-to-best, `starting_best_index`. Pass `donor_coordinates`, `forced_coordinates`
///     and `adaptation` from the solver details when available. The member controls identify jDE.
///     The strategy, source rows and trial controls describe the first accepted trial, or the
///     first target if all trials were rejected.
///   - genetic algorithm: `parent_indices` (two zero-based rows per couple; zero couples allowed),
///     `offspring`, `mutated`, `crossover_is_offspring`, `mutation_is_mutated`, and `survivor_is_new`;
///   - particle swarm: `population`, `velocities`, `starting_personal_best_positions`, and
///     `starting_global_best_position` (a vector, or None or absent before any finite observation).
/// - `frame`: None for the static view of the last record, or a zero-based record index for one
///   animation frame.
/// - `contour`: an optional `{"x", "y", "values"}` grid of a two-variable problem: the nodes of variable 0
///   (across) and variable 1 (up), and the values indexed `[y, x]`.
/// - `style`: `variable_names` (None gives `$x_{1}$`, `$x_{2}$`, ...; an empty sequence raises the name-count error),
///   `use_design_space_as_axis_limits`, `show_grid`, `include_legend`, `number_of_rows` and
///   `number_of_columns` (particle swarm only; None derives them), and `selected_pairs` (zero-based
///   `[across, up]` pairs or None).
///
/// Output: a dictionary with `stage`, `iteration`, `population_size`, `pairs`, `grid`
/// (`[rows, columns]`), `panels`, `title`, `notes`, `footnote`, `zoomed_variables`, and `outside_markers`.
/// Layer points keep nonfinite positions. Errors (`ValueError`): a mixed history, misaligned
/// arrays, an index outside the population, a frame outside the records, and an unknown key.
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

/// Draw one population stage view.
///
/// The view has four stage panels per coordinate pair for differential evolution and the genetic algorithm,
/// or one swarm panel per pair for particle swarm.
///
/// Inputs: as `population_stage_data`, plus `figure` (size, title, item limit, and text sizes; the
/// panels draw linear axes only). `frame=None` draws the static view of the last
/// record with the zoom to the designs; `frame=k` draws animation frame `k` with bound limits, so
/// every frame of one history has the same size for `write_frame_sequence` and `write_gif`.
/// `figure.width` is the width of the whole view; the stages stack in fewer columns when a column
/// would be narrower than 300 pixels. `figure.height` sets the start height of the layout; the
/// final height follows the content, so a stacked view is taller.
/// Output: `plotted` counts the finite design markers and `skipped` the markers with a nonfinite
/// coordinate. Errors (`ValueError`): the input and layout errors of `population_stage_data`.
#[pyfunction(name = "population_stage_svg", signature = (history, *, frame=None, contour=None, style=None, figure=None))]
fn py_population_stage_svg(
    history: &Bound<'_, PyDict>,
    #[pyo3(from_py_with = checked_extract)] frame: Option<usize>,
    contour: Option<&Bound<'_, PyDict>>,
    style: Option<&Bound<'_, PyDict>>,
    figure: Option<&Bound<'_, PyDict>>,
) -> PyResult<PySvgPlot> {
    let arrays = stage_history(history)?;
    let grid = objective_grid(contour)?;
    let style = stage_options(style)?;
    let figure = figure_options(figure)?;
    Ok(PySvgPlot {
        inner: population_stage_svg(&arrays.view(), frame, grid.as_ref(), &style, &figure)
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
