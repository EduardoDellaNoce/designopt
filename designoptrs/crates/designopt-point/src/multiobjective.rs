//! Reference geometry and exclusive hypervolume for minimized objectives.
//!
//! The Das-Dennis lattice distributes equal parts among objectives. Moving another lattice
//! toward the center adds directions in the simplex interior. A reference direction specifies
//! relative objective values after translation and scaling.
//!
//! Wierzbicki's achievement function measures the worst scaled shortfall from an aspiration
//! point. A positive augmentation also rewards improvements in other objectives. Deb and Jain
//! minimize the unaugmented function near each axis to select extreme points. After subtracting
//! the ideal point, the extreme rows E define a hyperplane E c = 1. Its axis intercepts are
//! the reciprocals of c. Dividing by those intercepts places the extremes on a unit simplex.
//! A degenerate fit uses the front and population ranges, following Blank, Deb and Roy (2019),
//! "Investigating the Normalization Procedure of NSGA-III", Algorithm 3. Estimates describe
//! the supplied rows alone. They cannot establish optimality.
//!
//! A row contributes the volume it dominates alone up to a reference point. In two dimensions,
//! only the strip between the lowest and second-lowest active coordinates belongs to one row.
//! Integrating the strips over successive slices gives exclusive volumes in three dimensions.
//! In more dimensions the loss after removing one row gives its contribution. Direct slicing
//! avoids cancellation when that difference is small. A Monte Carlo estimate counts samples
//! in the bounding box that exactly one row dominates.
//!
//! ```
//! use designopt_point::multiobjective::{nadir_estimate, normalize_by_intercepts};
//! use ndarray::array;
//! let rows = array![[1., 3.], [2., 1.], [3., 5.]];
//! assert_eq!(nadir_estimate(rows.view())?, array![2., 3.]);
//! let scaled = normalize_by_intercepts(rows.view())?;
//! assert!((scaled[[2, 0]] - 2.).abs() < 1e-14);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::hypervolume::pareto_hypervolume;
use crate::population::nondominated_mask;
use designopt_core::{DesignOptError, Result};
use nalgebra::{DMatrix, DVector};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, Axis};
use rand::{Rng, RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Generate distinct unit simplex rows, outer layer first and each layer in lexicographic order.
///
/// Supply at least two objectives and positive partition counts. `inner_partitions = None`
/// gives one layer. Each inner direction lies halfway between a lattice point and the center.
/// A layer with p partitions in m objectives has (p + m - 1) choose (m - 1) rows before
/// duplicate removal. Invalid counts or an unrepresentable matrix size give an input error.
pub fn reference_directions(
    n_objectives: usize,
    partitions: usize,
    inner_partitions: Option<usize>,
) -> Result<Array2<f64>> {
    let m = n_objectives;
    if m < 2 {
        return Err(DesignOptError::InvalidInput(
            "n_objectives must be at least 2".into(),
        ));
    }
    if partitions == 0 || inner_partitions == Some(0) {
        return Err(DesignOptError::InvalidInput(
            "partitions and inner_partitions must be positive".into(),
        ));
    }
    let size_error = || DesignOptError::InvalidInput("reference lattice is too large".into());
    let mut data = Vec::new();
    for (layer, p) in [Some(partitions), inner_partitions]
        .into_iter()
        .flatten()
        .enumerate()
    {
        let slots = p.checked_add(m - 1).ok_or_else(size_error)?;
        let mut count = 1_u128;
        for i in 1..=p.min(m - 1) {
            count = count * (slots - i + 1) as u128 / i as u128;
            if count > (isize::MAX as usize / m / size_of::<f64>()) as u128 {
                return Err(size_error());
            }
        }
        data.try_reserve_exact(count as usize * m)
            .map_err(|_| size_error())?;
        // The last coordinate holds the parts left after assigning earlier coordinates.
        let mut parts = vec![0; m];
        parts[m - 1] = p;
        loop {
            if layer == 0 {
                data.extend(parts.iter().map(|&k| k as f64 / p as f64));
            } else {
                // A direction already belongs to the outer layer when each coordinate
                // is an integer multiple of its grid spacing.
                let denominator = 2 * m * p;
                let numerators = parts.iter().map(|&k| m * k + p);
                if !numerators
                    .clone()
                    .all(|n| (n as u128 * partitions as u128).is_multiple_of(denominator as u128))
                {
                    data.extend(numerators.map(|n| n as f64 / denominator as f64));
                }
            }
            let Some(j) = (1..m).rev().find(|&j| parts[j] != 0) else {
                break;
            };
            let remaining = parts[j] - 1;
            parts[j - 1] += 1;
            parts[j] = 0;
            parts[m - 1] = remaining;
        }
    }
    Array2::from_shape_vec((data.len() / m, m), data).map_err(|_| size_error())
}

fn check_rows(rows: ArrayView2<'_, f64>, allow_empty: bool) -> Result<()> {
    if rows.ncols() == 0
        || (!allow_empty && rows.nrows() == 0)
        || rows.iter().any(|x| !x.is_finite())
    {
        return Err(DesignOptError::InvalidInput(
            "objectives need finite rows and at least one column".into(),
        ));
    }
    Ok(())
}

/// Return the column minima. Each objective may attain its minimum on a different row.
///
/// An empty or nonfinite matrix gives an input error.
pub fn ideal_point(objectives: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    check_rows(objectives, false)?;
    Ok(objectives.fold_axis(Axis(0), f64::INFINITY, |x, y| x.min(*y)))
}

fn front_indices(objectives: ArrayView2<'_, f64>) -> Result<Vec<usize>> {
    Ok(nondominated_mask(objectives, 0.)?
        .indexed_iter()
        .filter_map(|(i, &keep)| keep.then_some(i))
        .collect())
}

/// Estimate the nadir point by the column maxima over the nondominated rows.
///
/// An empty or nonfinite matrix gives an input error.
pub fn nadir_estimate(objectives: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
    check_rows(objectives, false)?;
    let front = objectives.select(Axis(0), &front_indices(objectives)?);
    Ok(front.fold_axis(Axis(0), f64::NEG_INFINITY, |x, y| x.max(*y)))
}

/// Score minimized rows against finite aspiration levels, with lower scores preferred.
///
/// For each row, let `d = (row - reference) / weights`. The score is
/// `max(d) + augmentation * sum(d)`. Use zero augmentation for the unaugmented score.
/// The matrix must be finite with at least one column. Each column needs a finite reference
/// and a positive finite divisor. Invalid data, negative or nonfinite augmentation and
/// nonfinite intermediate results give input errors.
pub fn achievement_scalarizing_function(
    objectives: ArrayView2<'_, f64>,
    reference: ArrayView1<'_, f64>,
    weights: ArrayView1<'_, f64>,
    augmentation: f64,
) -> Result<Array1<f64>> {
    check_rows(objectives, true)?;
    if reference.len() != objectives.ncols() || reference.iter().any(|x| !x.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "reference requires one finite value per objective".into(),
        ));
    }
    if weights.len() != objectives.ncols() || weights.iter().any(|&w| !w.is_finite() || w <= 0.) {
        return Err(DesignOptError::InvalidInput(
            "weights require one positive finite divisor per objective".into(),
        ));
    }
    if !augmentation.is_finite() || augmentation < 0. {
        return Err(DesignOptError::InvalidInput(
            "augmentation must be finite and nonnegative".into(),
        ));
    }
    let deviations = (&objectives - &reference) / weights;
    let mut scores = deviations.fold_axis(Axis(1), f64::NEG_INFINITY, |x, y| x.max(*y));
    if augmentation != 0. {
        scores += &(deviations.sum_axis(Axis(1)) * augmentation);
    }
    if deviations.iter().chain(&scores).any(|x| !x.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "scaled deviations or scores exceed f64 range".into(),
        ));
    }
    Ok(scores)
}

/// Subtract the ideal point and scale by Deb-Jain intercepts, preserving the matrix shape.
///
/// Each extreme minimizes the achievement score with divisor 1 for its axis and 1e-6 elsewhere.
/// A singular fit or an intercept outside the positive observed range selects the nadir estimate.
/// A zero front range then uses the population range. Constant columns become zero.
/// Values can exceed one. Nonfinite data, zero columns or arithmetic overflow give input errors.
pub fn normalize_by_intercepts(objectives: ArrayView2<'_, f64>) -> Result<Array2<f64>> {
    check_rows(objectives, true)?;
    if objectives.nrows() == 0 {
        return Ok(objectives.to_owned());
    }
    let mut shifted = &objectives - &ideal_point(objectives)?;
    if shifted.iter().any(|x| !x.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "objective span exceeds f64 range".into(),
        ));
    }
    let front = shifted.select(Axis(0), &front_indices(objectives)?);
    let spans = shifted.fold_axis(Axis(0), 0_f64, |x, y| x.max(*y));
    let mut scales = front.fold_axis(Axis(0), 0_f64, |x, y| x.max(*y));
    if spans.iter().all(|&s| s > 0.) {
        let m = spans.len();
        let origin = Array1::zeros(m);
        let mut extremes = DMatrix::zeros(m, m);
        for axis in 0..m {
            // A common factor prevents overflow without changing the minimizing row.
            let mut weights = Array1::ones(m);
            weights[axis] = 1e6;
            let scores =
                achievement_scalarizing_function(front.view(), origin.view(), weights.view(), 0.)?;
            let best = (0..scores.len())
                .min_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                .unwrap();
            for j in 0..m {
                extremes[(axis, j)] = front[[best, j]] / spans[j];
            }
        }
        if let Some(intercepts) = fit_intercepts(extremes, &spans) {
            scales = intercepts;
        }
    }
    for (j, mut column) in shifted.columns_mut().into_iter().enumerate() {
        let divisor = if scales[j] > 0. { scales[j] } else { spans[j] };
        if divisor > 0. {
            column /= divisor;
        }
    }
    if shifted.iter().any(|x| !x.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "normalized objectives exceed f64 range".into(),
        ));
    }
    Ok(shifted)
}

// Use singular values in units of column spans for a scale-independent rank test.
fn fit_intercepts(extremes: DMatrix<f64>, spans: &Array1<f64>) -> Option<Array1<f64>> {
    let m = spans.len();
    let fit = extremes.clone().try_svd(true, true, f64::EPSILON, 1000)?;
    let tolerance = m as f64 * f64::EPSILON;
    let cutoff = fit.singular_values.max() * tolerance;
    if fit.rank(cutoff) != m {
        return None;
    }
    // Refine the solve before comparing the plane with the observed spans.
    // Rounding near one can otherwise reject a valid intercept.
    let ones = DVector::from_element(m, 1.);
    let mut coefficients = fit.solve(&ones, cutoff).ok()?;
    let residual = ones - extremes * &coefficients;
    coefficients += fit.solve(&residual, cutoff).ok()?;
    if coefficients
        .iter()
        .any(|&c| !c.is_finite() || c < 1. - tolerance)
    {
        return None;
    }
    let intercepts = Array1::from_shape_fn(m, |j| spans[j] / coefficients[j].max(1.));
    intercepts.iter().all(|&s| s > 0.).then_some(intercepts)
}

/// Return each row's exclusive dominated volume in input order.
///
/// Supply a finite matrix with at least one column and one finite reference value per
/// column. Duplicate rows, dominated rows and rows outside the open reference box contribute
/// zero. A dominated row can still reduce another row's contribution. `Ok(None)` means
/// a required measure or intermediate calculation is outside the normal `f64` range.
///
/// Use `None, None` for exact geometry. A positive `monte_carlo_samples` requests uniform
/// sampling from the bounding box. Supply a generator or use `None` for a fresh stream.
/// Tradeoff: sampling can save work in many dimensions but can miss a small contribution
/// or change the order by contribution. Invalid data, a zero sample count or a generator
/// without a sample count gives an input error.
pub fn hypervolume_contributions(
    front: ArrayView2<'_, f64>,
    reference: ArrayView1<'_, f64>,
    monte_carlo_samples: Option<usize>,
    rng: Option<&mut dyn RngCore>,
) -> Result<Option<Array1<f64>>> {
    check_rows(front, true)?;
    if reference.len() != front.ncols() || reference.iter().any(|x| !x.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "reference requires one finite value per objective".into(),
        ));
    }
    if monte_carlo_samples == Some(0) || (monte_carlo_samples.is_none() && rng.is_some()) {
        return Err(DesignOptError::InvalidInput(
            "sampling with rng requires positive monte_carlo_samples".into(),
        ));
    }
    let mut result = Array1::zeros(front.nrows());
    let covering: Vec<_> = (0..front.nrows())
        .filter(|&i| front.row(i).iter().zip(reference).all(|(x, r)| x < r))
        .collect();
    if covering.is_empty() {
        return Ok(Some(result));
    }
    // Scale before subtracting. Close rows may have identical rounded distances to a
    // distant reference point. Exact powers of two preserve their separation.
    let mut rows = front.select(Axis(0), &covering);
    let mut target = reference.to_owned();
    let mut power = 0_i64;
    for (j, mut column) in rows.columns_mut().into_iter().enumerate() {
        let largest = column.iter().fold(target[j].abs(), |a, b| a.max(b.abs()));
        let exponent = libm::frexp(largest).1;
        power += i64::from(exponent);
        for value in column.iter_mut().chain(std::iter::once(&mut target[j])) {
            let scaled = libm::ldexp(*value, -exponent);
            if scaled.is_subnormal() || libm::ldexp(scaled, exponent) != *value {
                return Ok(None);
            }
            *value = scaled;
        }
    }
    let contributions = if let Some(samples) = monte_carlo_samples {
        let mut fresh;
        let generator = match rng {
            Some(rng) => rng,
            None => {
                fresh = ChaCha8Rng::from_os_rng();
                &mut fresh
            }
        };
        sample_contributions(&rows, &target, samples, generator)
    } else if rows.ncols() <= 3 {
        exclusive_sweep(
            &rows,
            &target,
            &(0..rows.nrows()).collect::<Vec<_>>(),
            rows.ncols(),
        )
    } else {
        volume_losses(&rows, &target)?
    };
    let Some(shares) = contributions else {
        return Ok(None);
    };
    for (&i, share) in covering.iter().zip(shares) {
        if share != 0. {
            let Ok(exponent) = i32::try_from(power) else {
                return Ok(None);
            };
            result[i] = libm::ldexp(share, exponent);
            if !result[i].is_normal() {
                return Ok(None);
            }
        }
    }
    Ok(Some(result))
}

// NumPy signals underflow for inexact tiny products. An exact subnormal strip can still
// become a normal volume when the power-of-two scale returns.
fn product(a: f64, b: f64) -> Option<f64> {
    let value = a * b;
    if value.is_normal() || a == 0. || b == 0. {
        return Some(value);
    }
    // Multiplication adds the exponents of the lowest nonzero bits. A bit below
    // 2^-1074 cannot be represented even in the subnormal range.
    let lowest_bit = |x: f64| {
        let (fraction, exponent) = libm::frexp(x);
        let significand = libm::ldexp(fraction, 53) as u64;
        exponent - 53 + significand.trailing_zeros() as i32
    };
    (value.is_subnormal() && lowest_bit(a) + lowest_bit(b) >= -1074).then_some(value)
}

fn exclusive_sweep(
    rows: &Array2<f64>,
    target: &Array1<f64>,
    active: &[usize],
    dimensions: usize,
) -> Option<Array1<f64>> {
    let last = dimensions - 1;
    let mut order = active.to_vec();
    order.sort_by(|&a, &b| rows[[a, last]].total_cmp(&rows[[b, last]]));
    let mut shares = Array1::zeros(rows.nrows());
    let mut owner = order[0];
    let mut lowest = target[0];
    let mut second = lowest;
    for (i, &index) in order.iter().enumerate() {
        let end = order
            .get(i + 1)
            .map_or(target[last], |&next| rows[[next, last]]);
        let width = end - rows[[index, last]];
        if dimensions == 1 {
            shares[index] = width;
            break;
        }
        if dimensions == 2 {
            let x = rows[[index, 0]];
            if x < lowest {
                second = lowest;
                lowest = x;
                owner = index;
            } else if x < second {
                second = x;
            }
            shares[owner] += product(width, second - lowest)?;
        } else if width > 0. {
            let section = exclusive_sweep(rows, target, &order[..=i], last)?;
            for &j in &order[..=i] {
                shares[j] += product(width, section[j])?;
            }
        }
    }
    Some(shares)
}

fn volume_losses(rows: &Array2<f64>, target: &Array1<f64>) -> Result<Option<Array1<f64>>> {
    let Some(total) = pareto_hypervolume(rows.view(), target.view())? else {
        return Ok(None);
    };
    let indices: Vec<_> = (0..rows.nrows()).collect();
    let mut losses = Array1::zeros(rows.nrows());
    for (i, row) in rows.outer_iter().enumerate() {
        if indices
            .iter()
            .any(|&j| j != i && rows.row(j).iter().zip(row).all(|(x, y)| x <= y))
        {
            continue;
        }
        let mut others = indices.clone();
        others.remove(i);
        let reduced_rows = rows.select(Axis(0), &others);
        let Some(reduced) = pareto_hypervolume(reduced_rows.view(), target.view())? else {
            return Ok(None);
        };
        losses[i] = total - reduced;
        // Avoid losing half or more of the significand through cancellation.
        if losses[i] <= f64::EPSILON.sqrt() * total {
            return Ok(exclusive_sweep(rows, target, &indices, rows.ncols()));
        }
    }
    Ok(Some(losses))
}

fn sample_contributions(
    rows: &Array2<f64>,
    target: &Array1<f64>,
    samples: usize,
    rng: &mut dyn RngCore,
) -> Option<Array1<f64>> {
    let lower = rows.fold_axis(Axis(0), f64::INFINITY, |x, y| x.min(*y));
    let spans = target - &lower;
    let thresholds = (rows - &lower) / &spans;
    let volume = spans.iter().try_fold(1., |v, &s| product(v, s))?;
    let mut hits = Array1::<usize>::zeros(rows.nrows());
    let mut point = Array1::zeros(target.len());
    for _ in 0..samples {
        point.mapv_inplace(|_| rng.random::<f64>());
        let mut owners = thresholds.outer_iter().enumerate().filter(|(_, row)| {
            row.iter()
                .zip(&point)
                .all(|(threshold, sample)| sample >= threshold)
        });
        if let Some((i, _)) = owners.next()
            && owners.next().is_none()
        {
            hits[i] += 1;
        }
    }
    let mut shares = Array1::zeros(rows.nrows());
    for (share, count) in shares.iter_mut().zip(hits) {
        *share = product(count as f64 / samples as f64, volume)?;
    }
    Some(shares)
}
