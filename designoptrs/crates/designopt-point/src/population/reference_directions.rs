//! Reference-line association and niche selection for both Pareto searches.
// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{ParetoSearchOptions, ParetoSurvival, input_error, validate_matrix_size};
use crate::multiobjective::{normalize_by_intercepts, reference_directions};
use designopt_core::Result;
use ndarray::{Array1, Array2, ArrayView1};
use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use rand::Rng;
use std::collections::BTreeSet;

/// Check distinctness after removing the length of each direction.
pub(super) fn validate(directions: &Array2<f64>) -> Result<()> {
    if directions.nrows() == 0 || directions.ncols() < 2 {
        return input_error("reference_directions requires at least one row and two columns");
    }
    let mut seen = BTreeSet::new();
    for row in directions.rows() {
        let scale = row.fold(0.0_f64, |largest, &x| largest.max(x));
        if scale == 0.0 || row.iter().any(|&x| !x.is_finite() || x < 0.0) {
            return input_error("reference_directions requires finite nonnegative nonzero rows");
        }
        let key: Vec<_> = row.iter().map(|x| (x / scale).abs().to_bits()).collect();
        if !seen.insert(key) {
            return input_error("reference_directions must specify distinct lines");
        }
    }
    Ok(())
}

/// Find the largest fitting lattice, keeping the axes even for a smaller population.
fn partitions(m: usize, size: usize) -> usize {
    // The layer with p partitions has C(p + m - 1, m - 1) rows.
    let mut count = m as u128;
    let mut p = 1;
    while count <= size as u128 {
        count = count * (m + p) as u128 / (p + 1) as u128;
        if count > size as u128 {
            break;
        }
        p += 1;
    }
    p
}

/// Optional per-survivor details and the number of places filled by niching.
#[derive(Default)]
pub(super) struct Niches {
    pub(super) indices: Option<Vec<usize>>,
    pub(super) distances: Option<Vec<f64>>,
    pub(super) count: usize,
}

/// Replace only the survivor suffix from a split finite feasible front.
///
/// The order already ranks infeasible and rejected rows after the finite feasible
/// rows. The objective accessor returns None for those rows. Cache the default
/// lattice for the rest of this solve.
pub(super) fn select_survivors<'a>(
    order: &mut [usize],
    ranks: &[usize],
    objective: impl Fn(usize) -> Option<&'a Array1<f64>>,
    options: &ParetoSearchOptions,
    lattice: &mut Option<Array2<f64>>,
    rng: &mut impl Rng,
) -> Result<Niches> {
    let size = options.population_size;
    let split_rank = ranks[order[size]];
    if options.survival != ParetoSurvival::ReferenceDirections
        || ranks[order[size - 1]] != split_rank
    {
        return Ok(Niches::default());
    }
    let Some(first) = objective(order[size]) else {
        return Ok(Niches::default());
    };
    let m = first.len();
    let directions = match &options.reference_directions {
        Some(lines) => lines,
        None => {
            if lattice.is_none() {
                *lattice = Some(reference_directions(m, partitions(m, size), None)?);
            }
            lattice.as_ref().expect("lattice generated once per solve")
        }
    };

    // The complete fronts keep their order. Members of the split front enter
    // in evaluation order so ties for the closest candidate favor the first.
    let accepted = order.partition_point(|&i| ranks[i] < split_rank);
    let mut pool = order[..accepted].to_vec();
    pool.extend((0..ranks.len()).filter(|&i| ranks[i] == split_rank));
    validate_matrix_size(pool.len(), m)?;
    let mut values = Array2::zeros((pool.len(), m));
    for (mut row, &index) in values.rows_mut().into_iter().zip(&pool) {
        row.assign(objective(index).expect("finite feasible front"));
    }
    let normalized = normalize_by_intercepts(values.view())?;
    let (indices, distances) = associate(&normalized, directions)?;
    let keep = select_niches(&indices, &distances, accepted, size, rng);
    for (slot, &i) in order.iter_mut().zip(&keep) {
        *slot = pool[i];
    }
    let details = options.history.algorithm_details;
    Ok(Niches {
        indices: details.then(|| keep.iter().map(|&i| indices[i]).collect()),
        distances: details.then(|| keep.iter().map(|&i| distances[i]).collect()),
        count: size - accepted,
    })
}

/// Scale nonnegative coordinates to keep the projection dot products finite.
fn scale_row(row: ArrayView1<'_, f64>) -> (Array1<f64>, f64, bool) {
    let scale = row.fold(0.0_f64, |largest, &x| largest.max(x));
    let scaled = &row / if scale == 0.0 { 1.0 } else { scale };
    let extreme = row
        .iter()
        .zip(&scaled)
        .any(|(&x, &y)| x != 0.0 && y < f64::MIN_POSITIVE);
    (scaled, scale, extreme)
}

/// Associate each normalized row with its nearest line and keep the distance.
fn associate(normalized: &Array2<f64>, directions: &Array2<f64>) -> Result<(Vec<usize>, Vec<f64>)> {
    let mut lines = Vec::with_capacity(directions.nrows());
    let mut extreme_lines = false;
    for direction in directions.rows() {
        let (line, _, extreme) = scale_row(direction);
        extreme_lines |= extreme;
        let squared_length = line.dot(&line);
        lines.push((line, squared_length));
    }
    let mut indices = Vec::with_capacity(normalized.nrows());
    let mut distances = Vec::with_capacity(normalized.nrows());
    for row in normalized.rows() {
        let (scaled, scale, extreme) = scale_row(row);
        if extreme_lines || extreme {
            let (index, distance) = nearest_exact(row, directions)?;
            indices.push(index);
            distances.push(distance);
            continue;
        }
        // A projection residual preserves small distances that subtracting
        // squared lengths would lose. Compare before restoring the scale.
        let mut closest = 0;
        let mut minimum = f64::INFINITY;
        for (index, (line, squared_length)) in lines.iter().enumerate() {
            let projection = scaled.dot(line) / squared_length;
            let distance = scaled
                .iter()
                .zip(line)
                .fold(0.0_f64, |norm, (&x, &y)| norm.hypot(x - projection * y));
            if distance < minimum {
                minimum = distance;
                closest = index;
            }
        }
        let distance = minimum * scale;
        if !distance.is_finite() {
            return input_error("reference line distances exceed the f64 range");
        }
        indices.push(closest);
        distances.push(distance);
    }
    Ok((indices, distances))
}

/// Recover a nearest line when scaling could erase a small coordinate.
fn nearest_exact(row: ArrayView1<'_, f64>, directions: &Array2<f64>) -> Result<(usize, f64)> {
    let exact = |&x: &f64| BigRational::from_float(x).expect("finite coordinate");
    let values: Vec<_> = row.iter().map(exact).collect();
    let mut closest = 0;
    let mut best = BigRational::zero();
    for (index, direction) in directions.rows().into_iter().enumerate() {
        let mut dot = BigRational::zero();
        let mut length_squared = BigRational::zero();
        for (x, y) in values.iter().zip(direction.iter().map(exact)) {
            dot += x * &y;
            length_squared += &y * &y;
        }
        // The largest squared projection gives the smallest squared distance.
        let projection_squared = &dot * &dot / length_squared;
        if projection_squared > best {
            best = projection_squared;
            closest = index;
        }
    }
    let squared = values.iter().map(|x| x * x).sum::<BigRational>() - best;
    Ok((closest, rounded_distance(squared)?))
}

/// Round the exact square root once, including at the subnormal boundary.
fn rounded_distance(squared: BigRational) -> Result<f64> {
    if squared.is_zero() {
        return Ok(0.0);
    }
    let two = BigRational::from_integer(2.into());
    let mut exponent = squared.numer().bits() as i32 - squared.denom().bits() as i32;
    if squared < two.pow(exponent) {
        exponent -= 1;
    }
    // Binary64 has 52 stored fraction bits and minimum spacing 2^-1074.
    let unit = two.pow((exponent.div_euclid(2) - 52).max(-1074));
    let units_squared = squared / (&unit * &unit);
    let mut lower = units_squared.to_integer().sqrt();
    let midpoint = BigRational::new(&lower * 2 + 1, 2.into());
    let threshold = &midpoint * &midpoint;
    if units_squared > threshold || (units_squared == threshold && lower.bit(0)) {
        lower += 1;
    }
    if lower.is_zero() {
        return input_error("reference line distance is too small for f64");
    }
    match (BigRational::from_integer(lower) * unit).to_f64() {
        Some(distance) if distance.is_finite() => Ok(distance),
        _ => input_error("reference line distances exceed the f64 range"),
    }
}

/// Fill the split front by updating the occupancy of each selected niche.
fn select_niches(
    indices: &[usize],
    distances: &[f64],
    accepted: usize,
    size: usize,
    rng: &mut impl Rng,
) -> Vec<usize> {
    let n = 1 + indices.iter().max().expect("nonempty selection pool");
    let mut counts = vec![0; n];
    let mut candidates = vec![Vec::new(); n];
    for (row, &niche) in indices.iter().enumerate() {
        if row < accepted {
            counts[niche] += 1;
        } else {
            candidates[niche].push(row);
        }
    }
    let mut keep: Vec<_> = (0..accepted).collect();
    let mut least = Vec::new();
    while keep.len() < size {
        least.clear();
        let mut minimum = usize::MAX;
        for (niche, &count) in counts.iter().enumerate() {
            if candidates[niche].is_empty() {
                continue;
            }
            if count < minimum {
                minimum = count;
                least.clear();
            }
            if count == minimum {
                least.push(niche);
            }
        }
        let niche = least[rng.random_range(0..least.len())];
        let group = &mut candidates[niche];
        let choice = if counts[niche] == 0 {
            (0..group.len())
                .min_by(|&a, &b| distances[group[a]].total_cmp(&distances[group[b]]))
                .expect("niche has candidates")
        } else {
            rng.random_range(0..group.len())
        };
        keep.push(group.remove(choice));
        counts[niche] += 1;
    }
    keep
}
