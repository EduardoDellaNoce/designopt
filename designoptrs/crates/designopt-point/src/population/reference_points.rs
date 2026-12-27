//! Preference ranking and epsilon clearing within feasible Pareto fronts.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::Result;
use ndarray::{Array1, ArrayView1};
use num_rational::BigRational;
use rand::{Rng, seq::SliceRandom};

use super::{FeasibleParetoCandidate, ParetoSearchOptions, input_error};

/// Preference diagnostics before survival, indexed by combined population row.
pub(super) struct Preferences {
    ranks: Vec<usize>,
    cleared: Vec<bool>,
}

impl Preferences {
    /// Keep diagnostics only for survivors and only when requested.
    pub(super) fn selected(
        &self,
        selected: &[usize],
        details: bool,
    ) -> (Option<Vec<usize>>, Option<Vec<bool>>) {
        (
            details.then(|| selected.iter().map(|&i| self.ranks[i]).collect()),
            details.then(|| selected.iter().map(|&i| self.cleared[i]).collect()),
        )
    }
}

/// Only physically feasible candidates take part, even if other rows have objectives.
pub(super) fn apply_domain(
    state: &[FeasibleParetoCandidate],
    ranks: &[usize],
    scores: &mut [f64],
    options: &ParetoSearchOptions,
    rng: &mut impl Rng,
) -> Result<Option<Preferences>> {
    if options.aspiration_points.is_none() {
        return Ok(None);
    }
    let values: Vec<_> = state
        .iter()
        .map(|r| r.objectives.as_ref().filter(|_| r.physically_feasible))
        .collect();
    apply(&values, ranks, scores, options, rng)
}

/// Replace the scores of feasible finite rows for survival and subsequent tournaments.
///
/// Unavailable rows keep the score from constraint or invalid-objective handling.
pub(super) fn apply(
    values: &[Option<&Array1<f64>>],
    ranks: &[usize],
    scores: &mut [f64],
    options: &ParetoSearchOptions,
    rng: &mut impl Rng,
) -> Result<Option<Preferences>> {
    let Some(points) = &options.aspiration_points else {
        return Ok(None);
    };
    let epsilon = options.epsilon.unwrap_or(0.001);
    let mut preferences = Preferences {
        ranks: vec![0; values.len()],
        cleared: vec![false; values.len()],
    };
    let mut members = Vec::new();
    let mut minima = vec![f64::INFINITY; points.ncols()];
    let mut maxima = vec![f64::NEG_INFINITY; points.ncols()];
    for (i, &row) in values.iter().enumerate() {
        if let Some(row) = row {
            members.push(i);
            preferences.ranks[i] = values.len();
            for (j, &x) in row.iter().enumerate() {
                minima[j] = minima[j].min(x);
                maxima[j] = maxima[j].max(x);
            }
        }
    }
    if members.is_empty() {
        return Ok(Some(preferences));
    }
    // Scale all fronts together. Constant objectives cannot distinguish two members.
    let mut axes = Vec::new();
    for j in 0..points.ncols() {
        let span = maxima[j] - minima[j];
        if !span.is_finite() {
            return input_error("objective spans exceed the f64 range; rescale the objectives");
        }
        if span > 0.0 {
            axes.push((j, span));
        }
    }

    members.sort_by_key(|&i| ranks[i]);
    for front in members.chunk_by_mut(|&a, &b| ranks[a] == ranks[b]) {
        if front.len() == 1 {
            preferences.ranks[front[0]] = 1;
        } else {
            for point in points.rows() {
                rank_distances(front, values, point, &axes, &mut preferences.ranks)?;
            }
        }
        // A random permutation lets us skip a cleared neighbor without redrawing.
        front.shuffle(rng);
        for (position, &i) in front.iter().enumerate() {
            if preferences.cleared[i] {
                continue;
            }
            let center = values[i].unwrap();
            for &k in &front[position + 1..] {
                let other = values[k].unwrap();
                let nearby = if epsilon == 0.0 {
                    // Scaling could round a nonzero difference to zero.
                    center == other
                } else {
                    axes.iter()
                        .map(|&(j, span)| (center[j] - other[j]).abs() / span)
                        .sum::<f64>()
                        <= epsilon
                };
                preferences.cleared[k] |= nearby;
            }
        }
        // Larger scores win. A population-size penalty puts all cleared rows last
        // within this front and preserves the preference order inside each group.
        for &i in front.iter() {
            let penalty = if preferences.cleared[i] {
                values.len()
            } else {
                0
            };
            scores[i] = -((preferences.ranks[i] + penalty) as f64);
        }
    }
    Ok(Some(preferences))
}

/// Update each row's best one-based rank. A tie shares the first tied position.
fn rank_distances(
    front: &[usize],
    values: &[Option<&Array1<f64>>],
    point: ArrayView1<'_, f64>,
    axes: &[(usize, f64)],
    best: &mut [usize],
) -> Result<()> {
    let mut distances = Vec::with_capacity(front.len());
    for &i in front {
        let row = values[i].unwrap();
        let distance = axes.iter().fold(0.0_f64, |norm, &(j, span)| {
            norm.hypot((row[j] - point[j]) / span)
        });
        if !distance.is_finite() {
            return input_error("normalized distances to aspiration_points exceed the f64 range");
        }
        distances.push((i, distance));
    }
    distances.sort_by(|a, b| a.1.total_cmp(&b.1));
    // Subtraction, division and the accumulated norm can hide a difference,
    // especially for a distant point. The margin selects arithmetic, never a tie.
    let margin = (axes.len() + 4) as f64 * f64::EPSILON;
    if distances.windows(2).any(|pair| {
        let [(a, x), (b, y)] = [pair[0], pair[1]];
        y - x <= margin * y && values[a] != values[b]
    }) {
        let exact = |x| BigRational::from_float(x).expect("finite objective, point and span");
        let mut squared = Vec::with_capacity(front.len());
        for &i in front {
            let row = values[i].unwrap();
            let sum = axes
                .iter()
                .map(|&(j, span)| {
                    let gap = (exact(row[j]) - exact(point[j])) / exact(span);
                    &gap * &gap
                })
                .sum::<BigRational>();
            squared.push((i, sum));
        }
        squared.sort_by(|a, b| a.1.cmp(&b.1));
        update_ranks(&squared, best);
    } else {
        update_ranks(&distances, best);
    }
    Ok(())
}

/// Assign ranks from either sorted distances or sorted exact squared distances.
fn update_ranks<T: PartialEq>(sorted: &[(usize, T)], best: &mut [usize]) {
    let mut rank = 1;
    for (position, (i, distance)) in sorted.iter().enumerate() {
        if position > 0 && sorted[position - 1].1 != *distance {
            rank = position + 1;
        }
        best[*i] = best[*i].min(rank);
    }
}
