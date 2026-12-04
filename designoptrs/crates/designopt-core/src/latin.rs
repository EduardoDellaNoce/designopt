//! Latin hypercubes expose stratification, quality ranking, coordinate descent, and modified Lloyd relaxation.
//!
//! Behavior: `sample_latin_hypercube_with_options` draws finite rows inside a `DesignBox` with the caller's
//! random generator. Fixed coordinates stay exact and are excluded from every quality calculation. The
//! default draws one jittered sample per stratum, makes one candidate, and optimizes nothing. Seeded calls
//! replay the native method; they do not reproduce NumPy trajectories.
//!
//! Theory: strength one puts one sample in each equal-width interval of each free coordinate, so every
//! one-dimensional projection is evenly covered. Strength two (an orthogonal-array construction) also
//! balances every pair of coarse coordinate symbols; it needs `count = p^2` for a prime `p` and at most
//! `p + 1` free coordinates. Several independent candidates can then be ranked by `Maximin` (largest
//! minimum Euclidean distance in free unit coordinates) or `Correlation` (smallest largest absolute column
//! correlation), after any optimization. Coordinate descent swaps two entries of one column when the centered
//! discrepancy decreases. A swap keeps the strata, and only the terms of the two swapped rows change, so each
//! proposal costs `O(n d)` instead of the full `O(n^2 d)` formula. Swaps can break strength-two pair balance.
//!
//! Modified Lloyd relaxation (see [`relax_lloyd_unit`]) moves points toward the means of their finite
//! Voronoi vertices to even out spacing. It is post-processing: it can remove Latin strata, pair balance,
//! and discrepancy quality, and candidate ranking does not restore them.
//!
//! ```rust
//! use designopt_core::{
//!     DesignBox, LatinHypercubeOptions, LatinOptimization,
//!     sample_latin_hypercube_with_options,
//! };
//! use ndarray::array;
//! use rand::{SeedableRng, rngs::StdRng};
//!
//! let bounds = DesignBox::new(array![-2.0, 5.0], array![2.0, 9.0])?;
//! let mut rng = StdRng::seed_from_u64(17);
//! let options = LatinHypercubeOptions {
//!     optimization: Some(LatinOptimization::Lloyd(Default::default())),
//!     ..Default::default()
//! };
//! let result = sample_latin_hypercube_with_options(&bounds, 16, &mut rng, &options)?;
//! assert_eq!(result.samples.dim(), (16, 2));
//! assert!(result.lloyd.is_some());
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use ndarray::{Array2, Axis, Slice};
use rand::{Rng, seq::SliceRandom};
use serde::{Deserialize, Serialize};

use crate::distance::{DecisionDistances, DistanceWorkspace};
use crate::{DesignBox, DesignOptError, DistanceMetric, PreparedDistanceMetric, Result};

#[path = "latin_lloyd.rs"]
mod lloyd;
pub use lloyd::{
    LloydGeometryDiagnostics, LloydIteration, LloydOptions, LloydResult, LloydTermination,
    LloydVoronoiMode, LloydWork, relax_lloyd_unit,
};

/// Coordinate stratification strength for a Latin hypercube.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LatinHypercubeStrength {
    /// One point in every equal-width coordinate interval.
    #[default]
    One,
    /// Balance every pair of coarse coordinate symbols before optional optimization.
    /// Requires `count = prime^2` and at most `prime + 1` free dimensions.
    Two,
}

/// Quality rule for choosing among independently generated Latin designs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LatinHypercubeCriterion {
    /// Retain the first candidate, independently of later candidate quality.
    #[default]
    None,
    /// Maximize the minimum pairwise Euclidean distance in free unit coordinates.
    Maximin,
    /// Minimize the largest absolute correlation between free coordinate columns.
    Correlation,
}

/// Optional optimization after initial Latin stratification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LatinOptimization {
    /// Keep the initially generated Latin design.
    None,
    /// Randomly swap two values in a coordinate column and retain swaps that lower centered discrepancy.
    /// Stop at the total swap cap or the consecutive rejected-swap cap.
    CoordinateDescent {
        maximum_swaps: usize,
        maximum_stall: usize,
    },
    /// Relax toward finite Voronoi-vertex means with SciPy's modified Lloyd boundary and stopping rules.
    /// This can lose Latin strata and orthogonal-array balance. Geometry work is explicitly bounded.
    Lloyd(LloydOptions),
}

/// Native Latin design controls with Python-compatible default choices.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatinHypercubeOptions {
    /// Jitter within coordinate strata. False uses each stratum midpoint. Defaults to true.
    pub scramble: bool,
    /// Coordinate stratification strength. Defaults to one.
    pub strength: LatinHypercubeStrength,
    /// Candidate ranking rule. Defaults to none.
    pub criterion: LatinHypercubeCriterion,
    /// Number of independent candidates to generate and compare. Must be positive. Defaults to one.
    pub iterations: usize,
    /// Optional explicit optimization. None selects coordinate descent for maximin/correlation criteria and no optimization otherwise.
    /// An explicit `Some(LatinOptimization::None)` disables this automatic choice.
    pub optimization: Option<LatinOptimization>,
    /// Retain generated candidate matrices and their quality diagnostics.
    pub retain_history: bool,
}

impl Default for LatinHypercubeOptions {
    fn default() -> Self {
        Self {
            scramble: true,
            strength: LatinHypercubeStrength::One,
            criterion: LatinHypercubeCriterion::None,
            iterations: 1,
            optimization: None,
            retain_history: false,
        }
    }
}

/// Optional evidence for one independently generated Latin candidate.
#[derive(Debug, Clone, Serialize)]
pub struct LatinCandidateDiagnostics {
    /// Zero-based candidate index.
    pub iteration: usize,
    /// Candidate quality. Larger values are better under the selected ranking rule.
    pub quality: f64,
    /// Centered discrepancy after coordinate descent, when requested.
    pub discrepancy: Option<f64>,
    /// Number of proposed coordinate swaps.
    pub proposed_swaps: usize,
    /// Number of accepted improving coordinate swaps.
    pub accepted_swaps: usize,
    /// Candidate in physical box coordinates.
    pub samples: Array2<f64>,
    /// Optional actual Lloyd result in free unit coordinates, including its per-candidate cap status.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lloyd: Option<LloydResult>,
}

/// Selected Latin design and optional quality-search evidence.
#[derive(Debug, Clone, Serialize)]
pub struct LatinHypercubeResult {
    /// Selected finite sample rows, with exact fixed coordinates.
    pub samples: Array2<f64>,
    /// Selected quality. Larger is better. Zero represents a disabled or inapplicable quality comparison.
    pub quality: f64,
    /// Number of independently generated candidates.
    pub candidates: usize,
    /// Total proposed coordinate swaps across all candidates.
    pub proposed_swaps: usize,
    /// Total accepted improving swaps across all candidates.
    pub accepted_swaps: usize,
    /// Total time in seconds.
    pub elapsed_seconds: f64,
    /// Optional complete candidate evidence.
    pub history: Option<Vec<LatinCandidateDiagnostics>>,
    /// Lloyd evidence for the selected candidate, in free unit coordinates. None means no selected Lloyd candidate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lloyd: Option<LloydResult>,
    /// Aggregate actual Lloyd work across every independent candidate, including partial discarded geometry.
    /// Each candidate separately uses LloydOptions::maximum_geometry_work. None means Lloyd was not requested.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lloyd_work: Option<LloydWork>,
    /// One truthful Lloyd completion/cap reason per generated candidate, even when full history is disabled.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lloyd_terminations: Option<Vec<LloydTermination>>,
    /// Original box-coordinate indices corresponding to the columns of the retained unit Lloyd samples.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lloyd_free_coordinates: Option<Vec<usize>>,
}

/// Draw finite Latin-hypercube box samples with explicit quality and optimization controls.
///
/// Return `count` sample-major rows and search diagnostics. Fixed coordinates are excluded from Latin quality calculations.
/// A zero count returns an empty design without random draws. Positive candidate counts and valid optimization budgets are required.
/// Strength two requires a squared prime sample count and at most prime-plus-one free coordinates.
/// Every coarse symbol pair then occurs once before optional optimization. All-fixed boxes need no orthogonal-array construction.
///
/// Independent candidates cost more generation work and can improve the requested quality, without guaranteeing an optimum.
/// Coordinate descent lowers centered discrepancy by column swaps. It preserves Latin strata but can change strength-two pair balance.
/// The automatic quality-based optimization uses at most 10,000 swaps and 100 consecutive rejected swaps.
/// Each proposed swap is tested by its exact discrepancy change, with linear sample-count cost per proposed swap.
/// The explicit quadratic formula gives the start and final discrepancy values.
/// Explicit Lloyd relaxation uses finite unbounded Voronoi vertices. It can lose marginal strata and pair balance.
/// Its default iteration/tolerance rules match SciPy; capped or unresolved geometry is reported without false convergence.
pub fn sample_latin_hypercube_with_options(
    bounds: &DesignBox,
    count: usize,
    rng: &mut impl Rng,
    options: &LatinHypercubeOptions,
) -> Result<LatinHypercubeResult> {
    if let Some(LatinOptimization::Lloyd(settings)) = options.optimization {
        settings.validate()?;
    }
    if options.iterations == 0
        || matches!(
            options.optimization,
            Some(
                LatinOptimization::CoordinateDescent {
                    maximum_swaps: 0,
                    ..
                } | LatinOptimization::CoordinateDescent {
                    maximum_stall: 0,
                    ..
                }
            )
        )
    {
        return Err(DesignOptError::InvalidInput(
            "Latin candidate counts and coordinate-descent budgets must be positive".into(),
        ));
    }
    if count
        .checked_mul(bounds.dimension())
        .and_then(|elements| elements.checked_mul(std::mem::size_of::<f64>()))
        .is_none_or(|bytes| bytes > isize::MAX as usize)
    {
        return Err(DesignOptError::InvalidInput(
            "Latin sample dimensions exceed addressable memory".into(),
        ));
    }
    let started = Instant::now();
    let free: Vec<usize> = (0..bounds.dimension())
        .filter(|index| bounds.lower()[*index] != bounds.upper()[*index])
        .collect();
    let optimization =
        options
            .optimization
            .unwrap_or(if options.criterion == LatinHypercubeCriterion::None {
                LatinOptimization::None
            } else {
                LatinOptimization::CoordinateDescent {
                    maximum_swaps: 10_000,
                    maximum_stall: 100,
                }
            });
    let uses_lloyd = matches!(optimization, LatinOptimization::Lloyd(_));
    if uses_lloyd && count > 0 && free.len() == 1 {
        return Err(DesignOptError::InvalidInput(
            "Lloyd optimization requires at least two free dimensions".into(),
        ));
    }
    if count == 0 {
        return Ok(LatinHypercubeResult {
            samples: Array2::zeros((0, bounds.dimension())),
            quality: 0.0,
            candidates: 0,
            proposed_swaps: 0,
            accepted_swaps: 0,
            elapsed_seconds: started.elapsed().as_secs_f64(),
            history: options.retain_history.then(Vec::new),
            lloyd: None,
            lloyd_work: uses_lloyd.then(LloydWork::default),
            lloyd_terminations: uses_lloyd.then(Vec::new),
            lloyd_free_coordinates: uses_lloyd.then_some(free),
        });
    }
    let prime = if options.strength == LatinHypercubeStrength::Two && !free.is_empty() {
        let root = count.isqrt();
        if root.checked_mul(root) != Some(count) || !is_prime(root) || free.len() > root + 1 {
            return Err(DesignOptError::InvalidInput(
                "strength-two Latin designs require count=prime^2 and free dimension<=prime+1"
                    .into(),
            ));
        }
        Some(root)
    } else {
        None
    };
    let mut selected = None;
    let mut best_quality = f64::NEG_INFINITY;
    let mut total_proposed = 0usize;
    let mut total_accepted = 0usize;
    let mut history = options.retain_history.then(Vec::new);
    let mut selected_lloyd = None;
    let mut lloyd_work = uses_lloyd.then(LloydWork::default);
    let mut lloyd_terminations = uses_lloyd.then(Vec::new);
    for iteration in 0..options.iterations {
        let mut unit = initial_latin(count, free.len(), prime, options.scramble, rng);
        let (proposed, accepted, discrepancy, candidate_lloyd) = match optimization {
            LatinOptimization::Lloyd(settings) => {
                let relaxed = relax_lloyd_unit(unit.view(), &settings)?;
                unit = relaxed.samples.clone();
                if let Some(total) = &mut lloyd_work {
                    *total = total.checked_add(relaxed.work)?;
                }
                if let Some(stops) = &mut lloyd_terminations {
                    stops.push(relaxed.termination);
                }
                (0, 0, None, Some(relaxed))
            }
            other => {
                let (proposed, accepted, discrepancy) = optimize(&mut unit, other, rng)?;
                (proposed, accepted, discrepancy, None)
            }
        };
        total_proposed = total_proposed
            .checked_add(proposed)
            .ok_or_else(|| DesignOptError::InvalidInput("Latin swap count overflowed".into()))?;
        total_accepted += accepted;
        let quality = candidate_quality(&unit, options.criterion);
        let mut full_unit = Array2::<f64>::zeros((count, bounds.dimension()));
        for (local, &global) in free.iter().enumerate() {
            full_unit.column_mut(global).assign(&unit.column(local));
        }
        let samples = bounds.interpolate(full_unit.view())?;
        if selected.is_none() || quality > best_quality {
            best_quality = quality;
            selected = Some(samples.clone());
            selected_lloyd = candidate_lloyd.clone();
        }
        if let Some(history) = &mut history {
            history.push(LatinCandidateDiagnostics {
                iteration,
                quality,
                discrepancy,
                proposed_swaps: proposed,
                accepted_swaps: accepted,
                samples,
                lloyd: candidate_lloyd,
            });
        }
    }
    Ok(LatinHypercubeResult {
        samples: selected.expect("positive iteration count produces a Latin candidate"),
        quality: best_quality,
        candidates: options.iterations,
        proposed_swaps: total_proposed,
        accepted_swaps: total_accepted,
        elapsed_seconds: started.elapsed().as_secs_f64(),
        history,
        lloyd: selected_lloyd,
        lloyd_work,
        lloyd_terminations,
        lloyd_free_coordinates: uses_lloyd.then_some(free),
    })
}

/// Construct randomized unit-coordinate strata, optionally from a prime-field orthogonal array.
fn initial_latin(
    count: usize,
    dimension: usize,
    prime: Option<usize>,
    scramble: bool,
    rng: &mut impl Rng,
) -> Array2<f64> {
    let mut unit = Array2::zeros((count, dimension));
    for column in 0..dimension {
        if let Some(prime) = prime {
            let mut symbols: Vec<usize> = (0..prime).collect();
            symbols.shuffle(rng);
            let symbol_at = |row: usize| -> usize {
                let first = row / prime;
                let second = row % prime;
                symbols[match column {
                    0 => first,
                    1 => second,
                    _ => (first + (column - 1) * second) % prime,
                }]
            };
            for symbol in 0..prime {
                let rows: Vec<usize> = (0..count).filter(|row| symbol_at(*row) == symbol).collect();
                let mut strata: Vec<usize> = (0..prime).collect();
                strata.shuffle(rng);
                for (&row, stratum) in rows.iter().zip(strata) {
                    let jitter = if scramble { rng.random::<f64>() } else { 0.5 };
                    unit[(row, column)] =
                        (symbol as f64 + (stratum as f64 + jitter) / prime as f64) / prime as f64;
                }
            }
        } else {
            let mut strata: Vec<usize> = (0..count).collect();
            strata.shuffle(rng);
            for (row, stratum) in strata.into_iter().enumerate() {
                let jitter = if scramble { rng.random::<f64>() } else { 0.5 };
                unit[(row, column)] = (stratum as f64 + jitter) / count as f64;
            }
        }
    }
    unit
}

/// Compute candidate ranking quality in free unit coordinates, returning zero for inapplicable comparisons.
fn candidate_quality(unit: &Array2<f64>, criterion: LatinHypercubeCriterion) -> f64 {
    if unit.nrows() < 2 || unit.ncols() == 0 {
        return 0.0;
    }
    match criterion {
        LatinHypercubeCriterion::None => 0.0,
        LatinHypercubeCriterion::Maximin => minimum_pair_distance(unit),
        LatinHypercubeCriterion::Correlation => {
            let mut largest: f64 = 0.0;
            for first in 0..unit.ncols() {
                let first_mean = unit.column(first).sum() / unit.nrows() as f64;
                for second in first + 1..unit.ncols() {
                    let second_mean = unit.column(second).sum() / unit.nrows() as f64;
                    let mut product = 0.0;
                    let mut first_norm: f64 = 0.0;
                    let mut second_norm: f64 = 0.0;
                    for row in 0..unit.nrows() {
                        let a = unit[(row, first)] - first_mean;
                        let b = unit[(row, second)] - second_mean;
                        product += a * b;
                        first_norm = first_norm.hypot(a);
                        second_norm = second_norm.hypot(b);
                    }
                    largest = largest.max(((product / first_norm) / second_norm).abs().min(1.0));
                }
            }
            -largest
        }
    }
}

/// Return the smallest Euclidean distance over all distinct row pairs of a unit design.
///
/// Input: at least two finite rows in `[0, 1]` with at least one column. Output: the finite minimum.
/// Each pair distance is the stable scalar norm: a `hypot` fold over the coordinate differences.
/// Cheap sum-of-squares estimates screen every pair first. Only a pair whose estimate can still
/// reach the running minimum gets the exact fold, so the result equals folding every pair.
/// `hypot` ignores the signs of its arguments, so the fold over absolute differences equals the
/// fold over signed differences. Rows are taken in blocks of at most one million estimated pairs.
fn minimum_pair_distance(unit: &Array2<f64>) -> f64 {
    const BLOCK_PAIRS: usize = 1_000_000;
    let metric = PreparedDistanceMetric::new(DistanceMetric::Euclidean, unit.ncols())
        .expect("Euclidean distance has no parameters to reject");
    let mut workspace = DistanceWorkspace::new(&metric);
    let count = unit.nrows();
    let block_rows = (BLOCK_PAIRS / count).max(1);
    let mut minimum = f64::INFINITY;
    for start in (0..count).step_by(block_rows) {
        let end = (start + block_rows).min(count);
        // Compare block rows with themselves and all later rows; only later partners are used.
        let rows = unit.slice_axis(Axis(0), Slice::from(start..end));
        let partners = unit.slice_axis(Axis(0), Slice::from(start..));
        let distances = DecisionDistances::new(rows, partners, &metric)
            .expect("finite unit coordinates have representable Euclidean distances");
        for row in 0..end - start {
            for partner in row + 1..count - start {
                let candidate = distances
                    .competitive(row, partner, minimum, &mut workspace)
                    .expect("finite unit coordinates have representable Euclidean distances");
                if let Some(distance) = candidate {
                    minimum = minimum.min(distance);
                }
            }
        }
    }
    minimum
}

/// Improve centered discrepancy through bounded random column swaps, preserving each marginal Latin stratum.
///
/// Input: finite unit coordinates in `[0, 1]`, one row per sample, and the optimization rule.
/// Output: proposed swaps, accepted swaps, and the final squared centered discrepancy (None without descent).
/// Each proposal draws one column and two distinct rows. A swap is kept only when it lowers the discrepancy.
/// The search stops at the total swap cap or after the consecutive rejected-swap cap.
///
/// The acceptance test uses `swap_discrepancy_change`, the exact change of the formula for one swap.
/// That change involves only the two swapped rows, so one proposal costs `O(n d)`, not `O(n^2 d)`.
/// The full formula in `centered_discrepancy` gives the start value and the reported final value.
/// The change is computed from the current design, so no rounding error accumulates over many swaps.
fn optimize(
    unit: &mut Array2<f64>,
    optimization: LatinOptimization,
    rng: &mut impl Rng,
) -> Result<(usize, usize, Option<f64>)> {
    let LatinOptimization::CoordinateDescent {
        maximum_swaps,
        maximum_stall,
    } = optimization
    else {
        return Ok((0, 0, None));
    };
    let start = centered_discrepancy(unit)?;
    if unit.nrows() < 2 || unit.ncols() == 0 {
        return Ok((0, 0, Some(start)));
    }
    let mut proposed = 0;
    let mut accepted = 0;
    let mut stall = 0;
    while proposed < maximum_swaps && stall < maximum_stall {
        let column = rng.random_range(0..unit.ncols());
        let first = rng.random_range(0..unit.nrows());
        let mut second = rng.random_range(0..unit.nrows() - 1);
        if second >= first {
            second += 1;
        }
        let change = swap_discrepancy_change(unit, column, first, second)?;
        proposed += 1;
        if change < 0.0 {
            unit.swap((first, column), (second, column));
            accepted += 1;
            stall = 0;
        } else {
            stall += 1;
        }
    }
    let best = if accepted == 0 {
        start
    } else {
        centered_discrepancy(unit)?
    };
    Ok((proposed, accepted, Some(best)))
}

/// Return the change of squared centered discrepancy if rows `first` and `second` swap their `column` values.
///
/// Inputs: finite unit coordinates in `[0, 1]`, a valid column, and two distinct valid rows. The design is not changed.
/// Output: the finite change `D^2(after) - D^2(before)`. A negative value means the swap lowers the discrepancy.
/// A nonfinite change returns the same numerical error as `centered_discrepancy`.
///
/// Write `f(x) = 1 + |x-1/2|/2 - |x-1/2|^2/2` and `g(x, y) = 1 + |x-1/2|/2 + |y-1/2|/2 - |x-y|/2`.
/// The formula is `(13/12)^d - (2/n) sum_i prod_k f(x_ik) + (1/n^2) sum_i sum_j prod_k g(x_ik, x_jk)`.
/// Let `u` and `v` be the old values of the two rows in the swapped column `c`.
/// Only terms that contain one of the two rows change, and only in their factor for column `c`.
/// - One-point terms change by `(P_first - P_second) * (f(v) - f(u))`.
/// - Each other row `i` adds `2 * (Q_first,i - Q_second,i) * (g(v, x_ic) - g(u, x_ic))`.
///   The factor two counts the ordered pairs `(row, i)` and `(i, row)`, because `g` is symmetric.
/// - The two diagonal terms change by `(R_first - R_second) * (g(v, v) - g(u, u))`.
/// - The pair of the two swapped rows does not change, because `g(u, v) = g(v, u)`.
///
/// Here `P`, `Q`, and `R` are the products of `f` and `g` over all columns except `c`.
/// This identity is exact; only the floating-point summation order differs from the full formula.
fn swap_discrepancy_change(
    unit: &Array2<f64>,
    column: usize,
    first: usize,
    second: usize,
) -> Result<f64> {
    let one_point = |value: f64, _: f64| {
        let distance = (value - 0.5).abs();
        1.0 + 0.5 * distance - 0.5 * distance * distance
    };
    let pair =
        |a: f64, b: f64| 1.0 + 0.5 * (a - 0.5).abs() + 0.5 * (b - 0.5).abs() - 0.5 * (a - b).abs();
    let row = |index: usize| {
        unit.row(index)
            .to_slice()
            .expect("Latin unit designs have standard layout")
    };
    let (first_row, second_row) = (row(first), row(second));
    let u = first_row[column];
    let v = second_row[column];
    let one_point_change = (product_except(first_row, first_row, column, one_point)
        - product_except(second_row, second_row, column, one_point))
        * (one_point(v, v) - one_point(u, u));
    let mut pair_change = (product_except(first_row, first_row, column, pair)
        - product_except(second_row, second_row, column, pair))
        * (pair(v, v) - pair(u, u));
    for other in 0..unit.nrows() {
        if other == first || other == second {
            continue;
        }
        let other_row = row(other);
        let value = other_row[column];
        pair_change += 2.0
            * (product_except(first_row, other_row, column, pair)
                - product_except(second_row, other_row, column, pair))
            * (pair(v, value) - pair(u, value));
    }
    let count = unit.nrows() as f64;
    let change = -2.0 * one_point_change / count + pair_change / count / count;
    if !change.is_finite() {
        return Err(DesignOptError::Numerical(
            "Latin centered discrepancy is not finite".into(),
        ));
    }
    Ok(change)
}

/// Multiply `factor(a[k], b[k])` over every coordinate `k` except `skip`.
/// Inputs are equally long finite slices. An empty product is one.
fn product_except(a: &[f64], b: &[f64], skip: usize, factor: impl Fn(f64, f64) -> f64) -> f64 {
    let mut product = 1.0;
    for (index, (x, y)) in a.iter().zip(b).enumerate() {
        if index != skip {
            product *= factor(*x, *y);
        }
    }
    product
}

/// Calculate centered discrepancy from its explicit one-point and two-point product formula.
/// Unit-coordinate matrices are finite. Reject unrepresentable dimension-dependent products.
/// This is the reference definition. Coordinate descent evaluates its swaps with `swap_discrepancy_change`.
fn centered_discrepancy(unit: &Array2<f64>) -> Result<f64> {
    if unit.nrows() == 0 {
        return Ok(0.0);
    }
    let first: f64 = unit
        .rows()
        .into_iter()
        .map(|row| {
            row.iter()
                .map(|value| {
                    let distance = (value - 0.5).abs();
                    1.0 + 0.5 * distance - 0.5 * distance * distance
                })
                .product::<f64>()
        })
        .sum();
    let mut pairs = 0.0;
    for first_row in unit.rows() {
        for second_row in unit.rows() {
            pairs += first_row
                .iter()
                .zip(second_row.iter())
                .map(|(a, b)| {
                    1.0 + 0.5 * (a - 0.5).abs() + 0.5 * (b - 0.5).abs() - 0.5 * (a - b).abs()
                })
                .product::<f64>();
        }
    }
    let count = unit.nrows() as f64;
    let discrepancy =
        (13.0_f64 / 12.0).powf(unit.ncols() as f64) - 2.0 * first / count + pairs / count / count;
    if !discrepancy.is_finite() {
        return Err(DesignOptError::Numerical(
            "Latin centered discrepancy is not finite".into(),
        ));
    }
    Ok(discrepancy.max(0.0))
}

/// Test whether an integer at least two is prime by trial division through its integer square root.
fn is_prime(value: usize) -> bool {
    value >= 2 && (2..=value.isqrt()).all(|divisor| !value.is_multiple_of(divisor))
}
