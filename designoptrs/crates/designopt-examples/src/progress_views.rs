//! Convert retained `designopt-point` results into the data records of the progress views of
//! `designopt-plotting`.
//!
//! Behavior: the progress views draw plain borrowed records. The converters of this module build
//! them from solver results, with the conversion rules of the plotting crate:
//!
//! - [`gradient_steps`]: one `GradientStep` per retained record of a gradient method. A record
//!   without its gradient or search direction (`LocalOptions::retain_derivatives` false) fails the
//!   conversion, as DesignOptPy raises; no record is skipped silently.
//! - [`line_search_replay`]: the trials of the retained line search of one gradient record, the
//!   step returned by the search, the design step of the record, and its objective. The returned
//!   [`LineSearchReplay`] owns the trial list and lends a `LineSearchTrace` with
//!   [`LineSearchReplay::trace`].
//! - [`constraint_replay`]: the path of a constrained run (the start, then one row per retained
//!   record) with one `ConstraintRecord` per row. The start record comes from one caller evaluation
//!   of the constraints at the start, because the result records no residuals of its start. The
//!   returned [`ConstraintReplay`] owns the path and lends a `ConstraintProgressData` with
//!   [`ConstraintReplay::data`].
//! - [`objective_replay`]: the path of a population run (the best initial member, then the best
//!   design of each retained record) with the population of each row. [`ObjectiveReplay::data`]
//!   lends an `ObjectiveProgressData`.
//! - [`population_frames`]: one `PopulationFrame` per retained record of a population run.
//!
//! [`save_frames`] writes the animation frames of one view into the run folder of a lesson, where
//! the figure index plays them with a slider.
//!
//! Theory: the views replay saved records; they never rerun a solver step, so the drawn path is
//! the path of the run. Only the backgrounds (objective landscapes, constraint grids, line-search
//! profiles) call the models again, and these calls lie outside the counts of the solver result.
//! A converter never reconstructs a missing record: missing evidence is an input error that names
//! the retention option to set.
//!
//! The lessons `point_progress_views` and `population_progress_views` use these converters; the
//! DesignOptPy lessons of the same names pass the solver results to the plot functions directly.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_plotting::animation::{AnimationOptions, write_frame_sequence};
use designopt_plotting::{
    ConstraintProgressData, ConstraintRecord, ConstraintSlice, ContourData, GradientStep,
    LineSearchTrace, LineSearchTrial, ObjectiveProgressData, PairContour, PopulationFrame, SvgPlot,
};
use designopt_point::constrained::{
    ConstrainedOptimizationResult, ConstraintResiduals, ConstraintTolerances,
};
use designopt_point::gradient_methods::{GradientIteration, GradientOptimizationResult};
use designopt_point::population::{PopulationDetails, PopulationResult};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};

use crate::{RunOutput, say};

/// Return one gradient step per retained record of a gradient-method result.
///
/// Input: a result of steepest descent, conjugate gradients, quasi-Newton, or modified Newton,
/// run with `LocalOptions { retain_history: true, retain_derivatives: true, .. }` (the defaults).
/// Output: the steps in history order, borrowed from the result: the iteration number, the design
/// before and after the step, the gradient at the starting design, and the search direction. Step
/// `k` starts at the design of step `k - 1` when every record is retained, and the first step
/// starts at `result.initial_point`.
///
/// Errors: `InvalidInput("gradient and search_direction evidence was not retained for this plot")`
/// for a record without its vectors.
pub fn gradient_steps(result: &GradientOptimizationResult) -> Result<Vec<GradientStep<'_>>> {
    result
        .history
        .iter()
        .map(
            |record| match (&record.gradient, &record.search_direction) {
                (Some(gradient), Some(direction)) => Ok(GradientStep {
                    iteration: record.iteration,
                    starting_point: record.starting_point.view(),
                    point: record.point.view(),
                    gradient: gradient.view(),
                    search_direction: direction.view(),
                }),
                _ => Err(DesignOptError::InvalidInput(
                    "gradient and search_direction evidence was not retained for this plot".into(),
                )),
            },
        )
        .collect()
}

/// The retained line search of one gradient record, owned for the line-search view.
#[derive(Debug, Clone)]
pub struct LineSearchReplay<'a> {
    /// One-based iteration of the gradient record.
    pub iteration: usize,
    /// Trials in evaluation order: step size, observed objective (`None` when not evaluated), and
    /// phase name.
    pub trials: Vec<LineSearchTrial<'a>>,
    /// Step returned by the search (`ScalarLineSearchResult::step_size`).
    pub search_step_size: f64,
    /// Design step of the gradient record (`GradientIteration::step_size`); zero after a rejected
    /// search.
    pub design_step_size: f64,
    /// Completion test of the search (`ScalarLineSearchResult::converged`).
    pub converged: bool,
    /// Objective of the gradient record at its retained design.
    pub selected_objective_value: f64,
}

impl LineSearchReplay<'_> {
    /// Lend the replay as the trace record of `designopt_plotting::line_search_progress_svg`.
    pub fn trace(&self) -> LineSearchTrace<'_> {
        LineSearchTrace {
            iteration: self.iteration,
            trials: &self.trials,
            search_step_size: self.search_step_size,
            design_step_size: self.design_step_size,
            converged: self.converged,
            selected_objective_value: self.selected_objective_value,
        }
    }
}

/// Return the retained line search of one gradient record.
///
/// Input: a record of a run with `LocalOptions::retain_line_search` (the default). Output: the
/// replay with one trial per retained line-search record. Errors: `InvalidInput` when the record
/// holds no line search.
pub fn line_search_replay(record: &GradientIteration) -> Result<LineSearchReplay<'_>> {
    let search = record.line_search.as_ref().ok_or_else(|| {
        DesignOptError::InvalidInput(
            "the record holds no line search: set retain_line_search".into(),
        )
    })?;
    Ok(LineSearchReplay {
        iteration: record.iteration,
        trials: search
            .history
            .iter()
            .map(|trial| LineSearchTrial {
                step_size: trial.step_size,
                objective_value: trial.objective_value,
                phase: trial.phase.as_str(),
            })
            .collect(),
        search_step_size: search.step_size,
        design_step_size: record.step_size,
        converged: search.converged,
        selected_objective_value: record.objective_value,
    })
}

/// The path and the constraint records of a constrained run, owned for the constraint view.
#[derive(Debug, Clone)]
pub struct ConstraintReplay {
    /// The start, then the design of each retained record, one row each.
    pub path: Array2<f64>,
    /// 0 for the start, then the iteration number of each record.
    pub iterations: Vec<usize>,
    /// Objective of each path row; NaN when the start objective is unavailable.
    pub objective: Vec<f64>,
    /// One record per path row: the largest raw violation and the verdict under the run tolerances.
    pub records: Vec<ConstraintRecord>,
    /// The shared tolerance `t` when every inequality and equality tolerance equals `t`, else
    /// `None` (the rule of DesignOptPy `_common_tolerance`).
    pub tolerance: Option<f64>,
}

impl ConstraintReplay {
    /// Lend the replay as the data record of `designopt_plotting::constraint_progress_svg`.
    ///
    /// Inputs: the bounds of the run, one per path column, and the optional objective contours and
    /// constraint grid of a two-variable run. Output: the data record; the view checks the shapes.
    pub fn data<'a>(
        &'a self,
        lower: ArrayView1<'a, f64>,
        upper: ArrayView1<'a, f64>,
        contour: Option<&'a ContourData>,
        constraints: Option<&'a ConstraintSlice<'a>>,
    ) -> ConstraintProgressData<'a> {
        ConstraintProgressData {
            path: self.path.view(),
            iterations: &self.iterations,
            objective: &self.objective,
            records: &self.records,
            lower,
            upper,
            tolerance: self.tolerance,
            contour,
            constraints,
        }
    }
}

/// Return the path and the constraint records of a constrained run.
///
/// Inputs: the result; its start design; the residuals of the original constraints at the start,
/// which the caller evaluates once (outside the solver counts), because the result records none;
/// and the tolerances of the run (`NonlinearConstraints::tolerances` after the run). Output: the
/// replay: row 0 is the start with `result.initial_objective_value` (NaN when unavailable) and the
/// start record, then one row per retained record with its original objective, its
/// `constraint_violation`, and its verdict `constraints.feasible(tolerances)`.
///
/// Errors: `InvalidInput` when the start design and a record design differ in length; the errors
/// of `ConstraintResiduals::feasible` for residual counts that do not match the tolerances.
pub fn constraint_replay(
    result: &ConstrainedOptimizationResult,
    initial_point: ArrayView1<'_, f64>,
    start: &ConstraintResiduals,
    tolerances: &ConstraintTolerances,
) -> Result<ConstraintReplay> {
    let mut rows = vec![initial_point.to_owned()];
    let mut iterations = vec![0];
    let mut objective = vec![result.initial_objective_value.unwrap_or(f64::NAN)];
    let mut records = vec![ConstraintRecord {
        path_row: 0,
        violation: start.violation(),
        feasible: start.feasible(tolerances)?,
    }];
    for record in &result.history {
        rows.push(record.point.clone());
        iterations.push(record.iteration);
        objective.push(record.objective_value);
        records.push(ConstraintRecord {
            path_row: rows.len() - 1,
            violation: record.constraint_violation,
            feasible: record.constraints.feasible(tolerances)?,
        });
    }
    let first = tolerances
        .inequality
        .iter()
        .chain(&tolerances.equality)
        .next()
        .copied();
    let shared = tolerances
        .inequality
        .iter()
        .chain(&tolerances.equality)
        .all(|&t| Some(t) == first);
    Ok(ConstraintReplay {
        path: stacked(&rows)?,
        iterations,
        objective,
        records,
        tolerance: first.filter(|_| shared),
    })
}

/// Stack equal-length design rows into one matrix, one row each.
///
/// Errors: `InvalidInput` when two rows differ in length.
fn stacked(rows: &[Array1<f64>]) -> Result<Array2<f64>> {
    let views: Vec<ArrayView1<'_, f64>> = rows.iter().map(|row| row.view()).collect();
    ndarray::stack(Axis(0), &views).map_err(|_| {
        DesignOptError::InvalidInput("every path design must have the length of the start".into())
    })
}

/// The path, the objectives, and the populations of a population run, for the objective view.
#[derive(Debug, Clone)]
pub struct ObjectiveReplay<'a> {
    /// The best initial member, then the best design so far of each retained record.
    pub path: Array2<f64>,
    /// 0 for the start, then the generation number of each record.
    pub iterations: Vec<usize>,
    /// Objective of each path row; NaN when a record holds none.
    pub objective: Vec<f64>,
    /// Population of each path row: the initial population, then the population of each record,
    /// borrowed from the result.
    pub populations: Vec<ArrayView2<'a, f64>>,
}

impl<'a> ObjectiveReplay<'a> {
    /// Lend the replay as the data record of `designopt_plotting::objective_progress_svg`.
    ///
    /// Inputs: the bounds of the run, one per design column, and the contours of the shown pairs
    /// (empty for none). Output: the data record with the populations of every path row.
    pub fn data<'b>(
        &'b self,
        lower: ArrayView1<'b, f64>,
        upper: ArrayView1<'b, f64>,
        contours: &'b [PairContour<'b>],
    ) -> ObjectiveProgressData<'b>
    where
        'a: 'b,
    {
        ObjectiveProgressData {
            path: self.path.view(),
            iterations: &self.iterations,
            objective: &self.objective,
            lower,
            upper,
            populations: Some(&self.populations),
            contours,
        }
    }
}

/// Return the initial population of a population result.
///
/// Errors: `InvalidInput` that names `retain_populations` when the result keeps none.
fn initial_population(result: &PopulationResult) -> Result<ArrayView2<'_, f64>> {
    result
        .initial_population
        .as_ref()
        .map(|population| population.points.view())
        .ok_or_else(|| {
            DesignOptError::InvalidInput(
                "the run did not retain its initial population: set retain_populations".into(),
            )
        })
}

/// Return the path, the objectives, and the populations of a scalar population run.
///
/// Input: a result with `retain_populations` and `PopulationHistoryOptions::populations` (both
/// default true). Output: the replay: row 0 is the best initial member (the lowest finite objective,
/// the first on ties, as DesignOptPy `initial_point`) with its objective and the initial population;
/// row `j` is the best design so far of record `j - 1`, its objective, and its population.
///
/// Errors: `InvalidInput` when the result retains no initial population, has no finite initial
/// objective, or has a record without a design or a population.
pub fn objective_replay(result: &PopulationResult) -> Result<ObjectiveReplay<'_>> {
    let initial = result.initial_population.as_ref().ok_or_else(|| {
        DesignOptError::InvalidInput(
            "the run did not retain its initial population: set retain_populations".into(),
        )
    })?;
    let (best, value) = initial
        .objectives
        .iter()
        .enumerate()
        .filter_map(|(row, value)| value.filter(|v| v.is_finite()).map(|v| (row, v)))
        .fold(
            None,
            |best: Option<(usize, f64)>, (row, value)| match best {
                Some((_, known)) if known <= value => best,
                _ => Some((row, value)),
            },
        )
        .ok_or_else(|| {
            DesignOptError::InvalidInput("the initial population holds no finite objective".into())
        })?;
    let mut rows = vec![initial.points.row(best).to_owned()];
    let mut iterations = vec![0];
    let mut objective = vec![value];
    let mut populations = vec![initial.points.view()];
    for record in &result.history {
        let point = record.point.as_ref().ok_or_else(|| {
            DesignOptError::InvalidInput("a population record holds no design".into())
        })?;
        let population = record.population.as_ref().ok_or_else(|| {
            DesignOptError::InvalidInput(
                "generation populations were not retained: set history.populations".into(),
            )
        })?;
        rows.push(point.clone());
        iterations.push(record.iteration);
        objective.push(record.objective_value.unwrap_or(f64::NAN));
        populations.push(population.points.view());
    }
    Ok(ObjectiveReplay {
        path: stacked(&rows)?,
        iterations,
        objective,
        populations,
    })
}

/// Return one population frame per retained record of a scalar population run.
///
/// Input: a result with retained populations (see [`objective_replay`]). Output: the frames in
/// history order, borrowed from the result. The population that a generation started from follows
/// the DesignOptPy start rule: the starting population of the record's algorithm details, else the
/// initial population for generation 1, else the population of the preceding record when it is the
/// previous generation.
///
/// Errors: `InvalidInput` when the result retains no initial population, a record holds no
/// population, or a sparse transition has no starting population.
pub fn population_frames(result: &PopulationResult) -> Result<Vec<PopulationFrame<'_>>> {
    let initial = initial_population(result)?;
    let retained = |index: usize| -> Result<ArrayView2<'_, f64>> {
        result.history[index]
            .population
            .as_ref()
            .map(|population| population.points.view())
            .ok_or_else(|| {
                DesignOptError::InvalidInput(
                    "generation populations were not retained: set history.populations".into(),
                )
            })
    };
    let mut frames = Vec::with_capacity(result.history.len());
    for (index, record) in result.history.iter().enumerate() {
        let current = match &record.details {
            Some(
                PopulationDetails::DifferentialEvolution {
                    starting_population,
                    ..
                }
                | PopulationDetails::ParticleSwarm {
                    starting_population,
                    ..
                }
                | PopulationDetails::Genetic {
                    starting_population,
                    ..
                },
            ) => starting_population.view(),
            _ if record.iteration == 1 => initial,
            _ if index > 0 && result.history[index - 1].iteration + 1 == record.iteration => {
                retained(index - 1)?
            }
            _ => {
                return Err(DesignOptError::InvalidInput(
                    "starting_population is required to plot a sparse population transition".into(),
                ));
            }
        };
        frames.push(PopulationFrame {
            iteration: record.iteration,
            current,
            next: retained(index)?,
        });
    }
    Ok(frames)
}

/// Write the animation frames of one view into the run folder and print where they are.
///
/// Inputs: the run output of a lesson with figures; the portable folder name of the sequence, for
/// example `"gradient_progress"`; the frame count of the view; the animation options; and
/// `render(k)`, which draws frame `k`. Output: with a run folder, the numbered SVG frames and their
/// manifest in `<run folder>/<name>` (`designopt_plotting::animation::write_frame_sequence`) and one
/// console line `Frames: <folder> (<n> frames; <items> items; <skipped> skipped)`; the figure index of
/// the run plays them with a slider. Without a run folder (`--no-save`), nothing is written and
/// `render` is not called.
///
/// Errors: `InvalidInput` when the lesson declares no figures; the errors of
/// `write_frame_sequence` and of `render`.
pub fn save_frames(
    out: &RunOutput,
    name: &str,
    frame_count: usize,
    options: &AnimationOptions,
    render: impl FnMut(usize) -> Result<SvgPlot>,
) -> Result<()> {
    if !out.figures {
        return Err(DesignOptError::InvalidInput(format!(
            "{} declares no figures; set Capabilities::figures to save the frames of {name}",
            out.name
        )));
    }
    let Some(folder) = out.folder() else {
        return Ok(());
    };
    let sequence = write_frame_sequence(folder, name, frame_count, options, render)?;
    say!(
        out,
        "Frames: {} ({} frames; {} items; {} skipped)",
        sequence.folder.display(),
        sequence.frames.len(),
        sequence.plotted,
        sequence.skipped
    );
    Ok(())
}
