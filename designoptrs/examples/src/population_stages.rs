//! Convert retained population runs of `designopt-point` into the stage views of
//! `designopt-plotting`.
//!
//! [`population_stage_view`] borrows the retained records of a differential-evolution,
//! genetic-algorithm, or particle-swarm result, evaluates the objective once on a grid for the
//! contour background of a two-variable problem, and returns a [`PopulationStageView`]. Its
//! [`PopulationStageView::svg`] draws the static view (`None`) or animation frame `k`
//! (`Some(k)`, one frame per retained record) without further objective calls.
//! `designopt_plotting::animation::write_frame_sequence` writes the frames as a numbered sequence
//! that the figure index of the run folder plays with a slider:
//!
//! ```rust,no_run
//! use designopt_core::DesignBox;
//! use designopt_examples::population_stages::{PopulationStageFigureOptions, population_stage_view};
//! use designopt_plotting::FigureOptions;
//! use designopt_plotting::animation::{AnimationOptions, write_frame_sequence};
//! use designopt_plotting::output::{create_run_folder, write_gallery_index};
//! use designopt_point::population::{
//!     DifferentialEvolutionOptions, PopulationHistoryOptions, PopulationOptions,
//!     differential_evolution,
//! };
//! use ndarray::{ArrayView1, array};
//! use rand::SeedableRng;
//! use rand_chacha::ChaCha8Rng;
//!
//! let bounds = DesignBox::new(array![-1.0, -1.0], array![1.0, 1.0])?;
//! let mut objective = |x: ArrayView1<'_, f64>| -> designopt_core::Result<f64> { Ok(x.dot(&x)) };
//! // The stage views need the algorithm details of every retained record.
//! let options = DifferentialEvolutionOptions {
//!     population: PopulationOptions {
//!         history: PopulationHistoryOptions {
//!             algorithm_details: true,
//!             ..PopulationHistoryOptions::default()
//!         },
//!         ..PopulationOptions::default()
//!     },
//!     ..DifferentialEvolutionOptions::default()
//! };
//! let mut rng = ChaCha8Rng::seed_from_u64(4);
//! let result = differential_evolution(&mut objective, &bounds, None, &mut rng, &options, None)?;
//! // One objective call evaluates the contour grid of this two-variable problem.
//! let figure_options = PopulationStageFigureOptions::default();
//! let view = population_stage_view(&result, &bounds, Some(&mut objective), &figure_options)?;
//! let plot = FigureOptions { width: 660, height: 600, ..FigureOptions::default() };
//! let folder = create_run_folder("RESULTS", "population_stages")?;
//! view.svg(None, &plot)?.write(folder.join("differential_evolution_progress.svg"))?;
//! let animation = AnimationOptions::default();
//! write_frame_sequence(&folder, "differential_evolution_progress", view.frame_count(),
//!     &animation, |k| view.svg(Some(k), &plot))?;
//! write_gallery_index(&folder, "Differential evolution stages")?;
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```
//!
//! The views draw the saved decisions of the run (donor indices, parent indices, masks,
//! velocities); they never rerun an operator, so the random draws of the run are shown as they
//! happened. The converter never reconstructs a missing state: a record without details or a
//! particle-swarm record without its population is an input error, and a population that the
//! result did not retain stays `None`. The contour background evaluates the objective outside the
//! solver: these calls do not change the counts of the result.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_plotting::{
    DifferentialStageAdaptation, FigureOptions, ObjectiveGrid, PopulationStageHistory,
    PopulationStageOptions, PopulationStageRecord, SvgPlot, population_stage_data,
    population_stage_svg,
};
use designopt_point::Objective;
use designopt_point::population::{PopulationDetails, PopulationResult};
use ndarray::Array2;

/// Return the stage history of a population result: every retained record with algorithm details.
///
/// `result` comes from `differential_evolution`, `genetic_algorithm`, or `particle_swarm` (or
/// their `_with_*` variants); `bounds` is the design box of the run, which the result does not keep. The
/// record variant gives the stage.
///
/// The history borrows the arrays of `result` and `bounds`. Field mapping:
/// differential-evolution `donors` and `trials` become `donor_vectors` and `trial_vectors`;
/// genetic `candidates`, `crossed`, `mutated`, and `accepted` become `mutated`,
/// `crossover_is_offspring`, `mutation_is_mutated`, and `survivor_is_new`; a particle-swarm record
/// takes its next swarm from `PopulationIteration::population`. The initial and final populations
/// are borrowed when the result retained them, else `None`.
///
/// # Errors
///
/// `InvalidInput` for: no retained record with details ("population stage views need
/// retained algorithm details; keep PopulationHistoryOptions::algorithm_details"); covariance
/// matrix adaptation records ("covariance matrix adaptation records have no stage view"); a
/// particle-swarm record without its population ("particle-swarm stage views need retained
/// populations; keep PopulationHistoryOptions::populations"). Domain-only methods
/// have their own iteration records and no stage view here.
pub fn population_stage_history<'a>(
    result: &'a PopulationResult,
    bounds: &'a DesignBox,
) -> Result<PopulationStageHistory<'a>> {
    let mut records = Vec::new();
    for record in &result.history {
        let Some(details) = &record.details else {
            continue;
        };
        records.push(match details {
            PopulationDetails::DifferentialEvolution {
                starting_population,
                donor_indices,
                strategy_indices,
                starting_best_index,
                donor_coordinates,
                forced_coordinates,
                adaptation,
                donors,
                trials,
                accepted,
                ..
            } => PopulationStageRecord::DifferentialEvolution {
                iteration: record.iteration,
                starting_population: starting_population.view(),
                donor_indices: donor_indices.view(),
                strategy_indices: strategy_indices.as_deref(),
                starting_best_index: *starting_best_index,
                donor_coordinates: Some(donor_coordinates.view()),
                forced_coordinates: Some(forced_coordinates),
                adaptation: adaptation.as_ref().map(|controls| DifferentialStageAdaptation {
                    mutation_factors: &controls.mutation_factors,
                    crossover_probabilities: &controls.crossover_probabilities,
                    member_mutation_factors: controls.member_mutation_factors.as_deref(),
                    member_crossover_probabilities: controls.member_crossover_probabilities.as_deref(),
                    strategy_probabilities: controls.strategy_probabilities.as_ref(),
                    attraction_factors: controls.attraction_factors.as_deref(),
                }),
                donor_vectors: donors.view(),
                trial_vectors: trials.view(),
                accepted,
            },
            PopulationDetails::Genetic {
                starting_population,
                parent_indices,
                offspring,
                candidates,
                crossed,
                mutated,
                accepted,
                ..
            } => PopulationStageRecord::GeneticAlgorithm {
                iteration: record.iteration,
                starting_population: starting_population.view(),
                parent_indices,
                offspring: offspring.view(),
                mutated: candidates.view(),
                crossover_is_offspring: crossed,
                mutation_is_mutated: mutated,
                survivor_is_new: accepted,
            },
            PopulationDetails::ParticleSwarm {
                starting_population,
                velocities,
                starting_personal_best,
                starting_global_best,
                ..
            } => {
                let Some(population) = &record.population else {
                    return Err(DesignOptError::InvalidInput(
                        "particle-swarm stage views need retained populations; keep PopulationHistoryOptions::populations".into(),
                    ));
                };
                PopulationStageRecord::ParticleSwarm {
                    iteration: record.iteration,
                    starting_population: starting_population.view(),
                    population: population.points.view(),
                    velocities: velocities.view(),
                    starting_personal_best_positions: starting_personal_best.view(),
                    starting_global_best_position: starting_global_best
                        .as_ref()
                        .map(|best| best.view()),
                }
            }
            PopulationDetails::Esch(_)
            | PopulationDetails::ControlledRandomSearch(_)
            | PopulationDetails::StochasticRankingEvolutionStrategy(_)
            | PopulationDetails::NaturalEvolutionStrategy(_)
            | PopulationDetails::ArtificialBeeColony(_)
            | PopulationDetails::AntColony(_) => {
                return Err(DesignOptError::InvalidInput(
                    "domain population records have no stage view".into(),
                ));
            }
            PopulationDetails::CovarianceMatrixAdaptation { .. } => {
                return Err(DesignOptError::InvalidInput(
                    "covariance matrix adaptation records have no stage view".into(),
                ));
            }
        });
    }
    if records.is_empty() {
        return Err(DesignOptError::InvalidInput(
            "population stage views need retained algorithm details; keep PopulationHistoryOptions::algorithm_details".into(),
        ));
    }
    Ok(PopulationStageHistory {
        lower: bounds.lower().view(),
        upper: bounds.upper().view(),
        initial_population: result.initial_population.as_ref().map(|p| p.points.view()),
        final_population: result.final_population.as_ref().map(|p| p.points.view()),
        records,
    })
}

/// Return evenly spaced nodes from `low` to `high`, both included.
///
/// The bounds are finite and `count >= 2`. The nodes are `low + k (high - low) / (count - 1)` for
/// `k < count - 1`, then exactly `high`.
pub(crate) fn linspace(low: f64, high: f64, count: usize) -> Vec<f64> {
    let step = (high - low) / (count - 1) as f64;
    (0..count)
        .map(|k| {
            if k + 1 == count {
                high
            } else {
                low + k as f64 * step
            }
        })
        .collect()
}

/// Evaluate the objective on a grid of a two-variable box: the contour background of the stage
/// views.
///
/// `bounds` has two variables with `lower < upper` in both. `contour_resolution` is the number of evenly spaced
/// nodes per variable (at least 2), bounds included. The grid has `values[(row_y, column_x)]`. The objective
/// receives all `contour_resolution^2` nodes in one `evaluate_rows` call, in the row order of `values` (y outer,
/// x inner). These calls are outside the solver: they change no count of a result.
///
/// # Errors
///
/// `InvalidInput` for another dimension, a fixed variable, or fewer than two nodes;
/// `Evaluation` when the objective fails or does not return one finite value per node ("the
/// contour background needs one finite objective value per grid point").
pub fn objective_grid(
    objective: &mut dyn Objective,
    bounds: &DesignBox,
    contour_resolution: usize,
) -> Result<ObjectiveGrid> {
    if bounds.dimension() != 2 {
        return Err(DesignOptError::InvalidInput(
            "the contour background needs a two-variable problem".into(),
        ));
    }
    if contour_resolution < 2 {
        return Err(DesignOptError::InvalidInput(
            "contour_resolution must be at least 2".into(),
        ));
    }
    let (lower, upper) = (bounds.lower(), bounds.upper());
    if lower[0] >= upper[0] || lower[1] >= upper[1] {
        return Err(DesignOptError::InvalidInput(
            "the contour background needs lower < upper in both design variables; set show_contour to false".into(),
        ));
    }
    let x = linspace(lower[0], upper[0], contour_resolution);
    let y = linspace(lower[1], upper[1], contour_resolution);
    let count = contour_resolution
        .checked_mul(contour_resolution)
        .ok_or_else(|| DesignOptError::InvalidInput("contour_resolution is too large".into()))?;
    let points = Array2::from_shape_fn((count, 2), |(row, column)| {
        if column == 0 {
            x[row % contour_resolution]
        } else {
            y[row / contour_resolution]
        }
    });
    let values = objective.evaluate_rows(points.view())?;
    if values.len() != count || values.iter().any(|v| !v.is_finite()) {
        return Err(DesignOptError::Evaluation(
            "the contour background needs one finite objective value per grid point".into(),
        ));
    }
    let values = Array2::from_shape_vec((contour_resolution, contour_resolution), values.to_vec())
        .expect("one value per grid node");
    Ok(ObjectiveGrid { x, y, values })
}

/// Choices of a population stage view: the view options and the contour background.
#[derive(Debug, Clone)]
pub struct PopulationStageFigureOptions {
    /// Names, limits, grid, legends, panel grid, and pair selection of the view.
    pub stage: PopulationStageOptions,
    /// True draws contour lines of the objective behind the panels of a two-variable problem;
    /// with more variables nothing is drawn. Default true.
    pub show_contour: bool,
    /// Grid nodes per variable of the contour background, at least 2. Default 100.
    pub contour_resolution: usize,
}

impl Default for PopulationStageFigureOptions {
    /// Return the default view, contours on, and 100 nodes per variable.
    fn default() -> Self {
        Self {
            stage: PopulationStageOptions::default(),
            show_contour: true,
            contour_resolution: 100,
        }
    }
}

impl PopulationStageFigureOptions {
    /// Check the view options and `contour_resolution >= 2`.
    ///
    /// # Errors
    ///
    /// `InvalidInput` for a failed check.
    pub fn validate(&self) -> Result<()> {
        self.stage.validate()?;
        if self.contour_resolution < 2 {
            return Err(DesignOptError::InvalidInput(
                "contour_resolution must be at least 2".into(),
            ));
        }
        Ok(())
    }
}

/// A population stage view ready to draw: the borrowed history, its contour grid, and options.
#[derive(Debug, Clone)]
pub struct PopulationStageView<'a> {
    /// Retained records of the run.
    pub history: PopulationStageHistory<'a>,
    /// Contour grid of a two-variable problem, or `None`.
    pub contour: Option<ObjectiveGrid>,
    /// View options.
    pub options: PopulationStageOptions,
}

impl PopulationStageView<'_> {
    /// Return the number of animation frames: one per retained record.
    pub fn frame_count(&self) -> usize {
        self.history.frame_count()
    }

    /// Draw the static view (`None`) or animation frame `k` (`Some(k)`) with
    /// `designopt_plotting::population_stage_svg`; `plot` sets the view size, title, and marker
    /// budget.
    ///
    /// # Errors
    ///
    /// The errors of `population_stage_svg`, such as a frame index outside the records.
    pub fn svg(&self, frame: Option<usize>, plot: &FigureOptions) -> Result<SvgPlot> {
        population_stage_svg(
            &self.history,
            frame,
            self.contour.as_ref(),
            &self.options,
            plot,
        )
    }
}

/// Prepare the stage view of a population run: validate, borrow the records, and evaluate the
/// contour grid once.
///
/// `objective` is the objective of the run. It is needed exactly when a contour is drawn
/// (`options.show_contour` and two design variables) and must be `None` otherwise.
///
/// The view's `svg` draws the static view and every frame without further objective
/// calls. The objective receives `contour_resolution^2` rows in one `evaluate_rows` call, after
/// the history and the view options passed their checks. These calls do not change the counts of
/// the result.
///
/// # Errors
///
/// The errors of [`population_stage_history`], [`objective_grid`], and the view checks
/// of `population_stage_data` (pairs, grid sizes, names); `InvalidInput` when a contour needs the
/// objective and none is given ("show_contour needs the objective of a two-variable problem; pass
/// it or set show_contour to false"), or when an objective is given but no contour is drawn
/// ("the objective is used only for the contour background of a two-variable problem with
/// show_contour; pass None").
pub fn population_stage_view<'a>(
    result: &'a PopulationResult,
    bounds: &'a DesignBox,
    objective: Option<&mut dyn Objective>,
    options: &PopulationStageFigureOptions,
) -> Result<PopulationStageView<'a>> {
    options.validate()?;
    let history = population_stage_history(result, bounds)?;
    // Check the records and the view options before any objective call.
    population_stage_data(&history, None, None, &options.stage)?;
    let drawn = options.show_contour && bounds.dimension() == 2;
    let contour = match (drawn, objective) {
        (true, Some(objective)) => Some(objective_grid(
            objective,
            bounds,
            options.contour_resolution,
        )?),
        (true, None) => {
            return Err(DesignOptError::InvalidInput(
                "show_contour needs the objective of a two-variable problem; pass it or set show_contour to false".into(),
            ));
        }
        (false, Some(_)) => {
            return Err(DesignOptError::InvalidInput(
                "the objective is used only for the contour background of a two-variable problem with show_contour; pass None".into(),
            ));
        }
        (false, None) => None,
    };
    Ok(PopulationStageView {
        history,
        contour,
        options: options.stage.clone(),
    })
}
