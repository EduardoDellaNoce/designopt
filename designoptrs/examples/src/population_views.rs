//! Draw population decisions beside the history of the best observed design.
//!
//! Scalar searches store their populations as matrices. Domain searches store
//! candidates with their constraint residuals. Both views keep the solver's
//! recorded best feasible observation even if that member later disappears.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::gradient_views::{recorded_path, show_constraint_replay, show_path};
use crate::population_stages::population_stage_view;
use crate::progress_views::{ConstraintReplay, ObjectiveReplay, objective_replay};
use crate::{PANEL_SIZE, RunOutput, say};
use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_plotting::{
    ConstraintRecord, FieldLimits, FigureOptions, ObjectiveProgressOptions, PopulationFrame,
    PopulationProgressData, objective_landscape, objective_progress_svg, population_progress_svg,
};
use designopt_point::constrained::ConstraintResiduals;
use designopt_point::population::{
    FeasiblePopulationCandidate, FeasiblePopulationResult, PopulationDetails, PopulationResult,
};
use designopt_point::{OptimizationStatus, PointBounds};
use ndarray::{Array2, ArrayView1};

type Cost = fn(ArrayView1<'_, f64>) -> f64;

fn missing() -> DesignOptError {
    DesignOptError::Numerical(
        "The lesson needs all populations and their best feasible observations.".into(),
    )
}

/// Check the reported cost against a fresh evaluation and an analytical minimum.
///
/// A finite design and cost are required. A mismatch or a cost below the known
/// minimum beyond rounding error gives a numerical error.
pub fn check_best(
    out: &RunOutput,
    point: ArrayView1<'_, f64>,
    reported: Option<f64>,
    cost: Cost,
    minimum: f64,
) -> Result<()> {
    let measured = cost(point);
    let tolerance = 1e-12 * (1. + measured.abs());
    if !measured.is_finite()
        || !minimum.is_finite()
        || point.iter().any(|x| !x.is_finite())
        || !reported.is_some_and(|v| (v - measured).abs() <= tolerance)
        || measured < minimum - tolerance
    {
        return Err(DesignOptError::Numerical(
            "The best observation disagrees with the cost or its lower bound.".into(),
        ));
    }
    say!(
        out,
        "Best observed design {point:.6}, cost {measured:.6e}. Known minimum cost {minimum:.6e}."
    );
    say!(out, "The search gives no global certificate.");
    Ok(())
}

fn check_stop(
    out: &RunOutput,
    status: OptimizationStatus,
    feasible: bool,
    iterations: usize,
    evaluations: usize,
) -> Result<()> {
    say!(
        out,
        "Stop {} after {iterations} iterations and {evaluations} objective evaluations.",
        status.as_str()
    );
    if !feasible
        || !matches!(
            status,
            OptimizationStatus::Converged
                | OptimizationStatus::MaxIterations
                | OptimizationStatus::MaxEvaluations
        )
    {
        return Err(DesignOptError::Numerical(
            "Expected a feasible result at convergence or the search limit.".into(),
        ));
    }
    Ok(())
}

fn figure() -> FigureOptions {
    FigureOptions {
        width: PANEL_SIZE[0],
        height: PANEL_SIZE[1],
        ..Default::default()
    }
}

/// Check a scalar search and plot its population, best path and available first-generation stages.
///
/// The initial population and all iterations must retain their designs and objectives.
/// Missing observations, inconsistent costs, unexpected stops and export errors propagate.
pub fn show_population(
    out: &RunOutput,
    name: &str,
    result: &PopulationResult,
    bounds: &DesignBox,
    cost: Cost,
    minimum: f64,
) -> Result<()> {
    check_stop(
        out,
        result.public_status(),
        result.feasible,
        result.n_iterations,
        result.counts.objective,
    )?;
    check_best(
        out,
        result.point.as_ref().ok_or_else(missing)?.view(),
        result.objective_value,
        cost,
        minimum,
    )?;
    if out.folder().is_none() {
        return Ok(());
    }
    let replay = objective_replay(result)?;

    if matches!(
        result.history.first().and_then(|row| row.details.as_ref()),
        Some(
            PopulationDetails::Genetic { .. }
                | PopulationDetails::DifferentialEvolution { .. }
                | PopulationDetails::ParticleSwarm { .. }
        )
    ) {
        let view = population_stage_view(
            result,
            bounds,
            Some(&mut |x: ArrayView1<'_, f64>| Ok(cost(x))),
            &Default::default(),
        )?;
        out.write_replay("stages", view.frame_count(), 0, |k| {
            view.svg(Some(k), &figure())
        })?;
    }
    draw(out, name, &replay, bounds, cost)
}

/// Check a domain search and draw the path of its best feasible observation.
///
/// Each population must contain retained rows. A feasible start and a feasible
/// incumbent at each generation are required. The optional residual is for
/// the lesson with a single inequality and zero tolerance.
/// Missing evidence, inconsistent costs, unexpected stops and export errors propagate.
pub fn show_domain(
    out: &RunOutput,
    name: &str,
    result: &FeasiblePopulationResult,
    cost: Cost,
    minimum: f64,
    residual: Option<fn(ArrayView1<'_, f64>) -> Result<ConstraintResiduals>>,
) -> Result<()> {
    check_stop(
        out,
        result.public_status(),
        result.feasible,
        result.n_iterations,
        result.counts.objective,
    )?;
    check_best(
        out,
        result.point.as_ref().ok_or_else(missing)?.view(),
        result.objective_value,
        cost,
        minimum,
    )?;
    if out.folder().is_none() {
        return Ok(());
    }
    let bounds = &result.bounds;
    let initial = result.initial_population.as_ref().ok_or_else(missing)?;
    let first = initial
        .iter()
        .filter(|row| row.domain_feasible && row.physically_feasible)
        .filter_map(|row| row.objective_value.map(|value| (row, value)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .ok_or_else(missing)?
        .0;
    let matrix = |rows: &[FeasiblePopulationCandidate]| {
        Array2::from_shape_fn((rows.len(), bounds.dimension()), |(i, j)| rows[i].point[j])
    };
    let mut groups = vec![matrix(initial)];
    let mut best = vec![first];
    let mut iterations = vec![0];
    for step in &result.history {
        best.push(step.best_feasible.as_ref().ok_or_else(missing)?);
        iterations.push(step.iteration);
        groups.push(matrix(step.population.as_ref().ok_or_else(missing)?));
    }
    let path = Array2::from_shape_fn((best.len(), bounds.dimension()), |(i, j)| best[i].point[j]);
    let objective = best
        .iter()
        .map(|row| row.objective_value.ok_or_else(missing))
        .collect::<Result<Vec<_>>>()?;
    if let Some(residual) = residual {
        let records = best
            .iter()
            .enumerate()
            .map(|(path_row, row)| ConstraintRecord {
                path_row,
                violation: row.raw_violation,
                feasible: row.physically_feasible,
            })
            .collect();
        let replay = ConstraintReplay {
            path,
            iterations,
            objective,
            records,
            tolerance: Some(0.),
        };
        let limits = PointBounds::new(bounds.lower().clone(), bounds.upper().clone())?;
        return show_constraint_replay(out, name, &replay, &limits, cost, residual);
    }

    let replay = ObjectiveReplay {
        path,
        iterations,
        objective,
        populations: groups.iter().map(|p| p.view()).collect(),
    };
    draw(out, name, &replay, bounds, cost)
}

fn draw(
    out: &RunOutput,
    name: &str,
    replay: &ObjectiveReplay<'_>,
    bounds: &DesignBox,
    cost: Cost,
) -> Result<()> {
    let limits = PointBounds::new(bounds.lower().clone(), bounds.upper().clone())?;
    let rows = (1..replay.path.nrows()).map(|i| {
        (
            replay.iterations[i],
            replay.path.row(i),
            replay.objective[i],
        )
    });
    let path = recorded_path(replay.path.row(0), Some(replay.objective[0]), rows);
    show_path(out, &format!("{name} best"), &path, &limits, cost, &[])?;
    if bounds.dimension() < 2 {
        return Ok(());
    }
    let mut contours = Vec::new();
    if bounds.dimension() == 2 {
        let (lo, hi) = (bounds.lower(), bounds.upper());
        let grid = objective_landscape(
            lo.view(),
            0,
            1,
            (lo[0], hi[0]),
            (lo[1], hi[1]),
            lo.view(),
            hi.view(),
            &Default::default(),
            |rows| Ok(rows.rows().into_iter().map(cost).collect()),
        )?;
        if let Some(levels) = grid.quantile_levels(10) {
            contours.push(grid.background(&levels, &FieldLimits::default())?);
        }
    }
    let options = ObjectiveProgressOptions {
        algorithm: Some(name.into()),
        ..Default::default()
    };
    let data = replay.data(bounds.lower().view(), bounds.upper().view(), &contours);
    out.write_replay(
        "population_history",
        data.frame_count(),
        data.frame_count().saturating_sub(1),
        |k| objective_progress_svg(&data, Some(k), &options, &figure()),
    )?;
    let frames: Vec<_> = replay
        .populations
        .windows(2)
        .zip(&replay.iterations[1..])
        .map(|(pair, &iteration)| PopulationFrame {
            iteration,
            current: pair[0].view(),
            next: pair[1].view(),
        })
        .collect();
    let movement = PopulationProgressData {
        frames: &frames,
        initial_population: replay.populations[0].view(),
        lower: bounds.lower().view(),
        upper: bounds.upper().view(),
        method: name,
        contour: contours.first(),
    };
    out.write_replay(
        "population_progress",
        movement.frame_count(),
        movement.frame_count().saturating_sub(1),
        |k| population_progress_svg(&movement, Some(k), &Default::default(), &figure()),
    )?;
    Ok(())
}
