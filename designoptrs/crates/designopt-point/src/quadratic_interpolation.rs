//! Interpolation points and radius updates for Powell's quadratic methods.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, Axis};

use crate::evaluation::objective_channel;
use crate::interpolation_models::InterpolationSet;
use crate::merit::merit_record;
use crate::workflow::PointProblem;
use crate::{EvaluationLedger, EvaluationOptions, ObjectiveEvaluation};

/// Evaluate one finite point without nonlinear constraints, unless its row is denied.
pub(crate) fn observe(
    problem: &mut PointProblem<'_, '_>,
    point: &Array1<f64>,
    evaluation: &EvaluationOptions,
    ledger: &EvaluationLedger,
) -> Result<Option<ObjectiveEvaluation>> {
    let Ok(mut reservation) = ledger.reserve(1, 0) else {
        return Ok(None);
    };
    let values = objective_channel(
        problem.objective,
        point.view().insert_axis(Axis(0)),
        &mut reservation,
    )?;
    if !(values[0].is_finite()
        || values[0] == f64::INFINITY && problem.objective.allows_positive_infinity())
    {
        return Err(DesignOptError::Evaluation(
            "objective returned non-finite values".into(),
        ));
    }
    // LINCOA evaluates the known affine rows directly. Only the objective costs a callback.
    let residuals = problem
        .constraints
        .as_deref()
        .and_then(|source| source.linear_rows())
        .map(|rows| rows.residuals_at(point.view()))
        .transpose()?;
    merit_record(
        point.view(),
        values.view(),
        residuals.as_ref(),
        evaluation,
        false,
    )
    .map(Some)
}

/// Validate the number of samples in the free coordinates.
pub(crate) fn point_count(n: usize, requested: Option<usize>) -> Result<usize> {
    if n == 0 {
        if requested.is_some() {
            return Err(DesignOptError::InvalidInput(
                "n_interpolation_points must be None for a fixed box.".into(),
            ));
        }
        return Ok(1);
    }
    let count = requested.unwrap_or(2 * n + 1);
    let full = (n + 1) * (n + 2) / 2;
    if !(n + 2..=full).contains(&count) {
        return Err(DesignOptError::InvalidInput(format!(
            "n_interpolation_points must be between {} and {full}.",
            n + 2
        )));
    }
    Ok(count)
}

/// Start with axis displacements, then take pairs of first displacements.
pub(crate) fn initial_points(
    start: &Array1<f64>,
    first: &Array1<f64>,
    second: &Array1<f64>,
    count: usize,
) -> Option<Array2<f64>> {
    let n = start.len();
    let mut points = start.broadcast((count, n))?.to_owned();
    for i in 0..n {
        points[[1 + i, i]] += first[i];
        if 1 + n + i < count {
            points[[1 + n + i, i]] += second[i];
        }
    }
    let mut row = 2 * n + 1;
    'pairs: for i in 0..n {
        for j in i + 1..n {
            if row >= count {
                break 'pairs;
            }
            points[[row, i]] += first[i];
            points[[row, j]] += first[j];
            row += 1;
        }
    }
    points.iter().all(|x| x.is_finite()).then_some(points)
}

/// Favor a large update denominator and the removal of distant points.
/// A weak pivot relative to the squared cardinals calls for a geometry step.
pub(crate) fn replacement_index(
    models: &InterpolationSet,
    trial: &Array1<f64>,
    delta: f64,
    keep_index: usize,
) -> Option<(usize, f64)> {
    let denominators = models.denominators(trial)?;
    let mut largest = -1.0;
    let mut index = 0;
    for (i, point) in models.points().rows().into_iter().enumerate() {
        if i == keep_index {
            continue;
        }
        let distance = (&point - models.origin())
            .iter()
            .copied()
            .fold(0.0, f64::hypot);
        let score = (distance / delta).max(1.0).powi(6) * denominators[i];
        if !score.is_finite() {
            return None;
        }
        if score > largest {
            index = i;
            largest = score;
        }
    }
    let scale = models
        .lagrange_values(trial)?
        .iter()
        .map(|x| x * x)
        .fold(1.0, f64::max);
    (denominators[index] > f64::EPSILON.sqrt() * scale).then_some((index, denominators[index]))
}

/// Reduce the resolution in stages and keep room for a larger trust step.
pub(crate) fn next_radius(rho: f64, final_radius: f64) -> (f64, f64) {
    let reduced = if rho <= 16.0 * final_radius {
        final_radius
    } else if rho <= 250.0 * final_radius {
        rho.sqrt() * final_radius.sqrt()
    } else {
        0.1 * rho
    };
    (reduced, (0.5 * rho).max(reduced))
}

/// Use the agreement with the model to control the next trust region.
pub(crate) fn next_trust_radius(rho: f64, delta: f64, length: f64, ratio: f64) -> Option<f64> {
    let next = if ratio <= 0.1 {
        0.5 * length
    } else if ratio <= 0.7 {
        (0.5 * delta).max(length)
    } else {
        (0.5 * delta).max(2.0 * length)
    };
    next.is_finite()
        .then_some(if next <= 1.5 * rho { rho } else { next })
}
