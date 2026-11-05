//! Latin hypercubes expose stratification, quality ranking, coordinate descent, and modified Lloyd relaxation.

#![doc = include_str!("../LATIN_HYPERCUBE.md")]

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::time::Instant;

use ndarray::Array2;
use rand::{Rng, seq::SliceRandom};
use serde::{Deserialize, Serialize};

use crate::{DesignBox, DesignOptError, Result};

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
/// This educational implementation recomputes discrepancy explicitly, with quadratic sample-count cost per proposed swap.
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
        LatinHypercubeCriterion::Maximin => {
            let mut minimum = f64::INFINITY;
            for first in 0..unit.nrows() {
                for second in first + 1..unit.nrows() {
                    let distance = unit
                        .row(first)
                        .iter()
                        .zip(unit.row(second).iter())
                        .fold(0.0_f64, |norm, (a, b)| norm.hypot(a - b));
                    minimum = minimum.min(distance);
                }
            }
            minimum
        }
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

/// Improve centered discrepancy through bounded random column swaps, preserving each marginal Latin stratum.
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
    let mut best = centered_discrepancy(unit)?;
    if unit.nrows() < 2 || unit.ncols() == 0 {
        return Ok((0, 0, Some(best)));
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
        unit.swap((first, column), (second, column));
        let score = centered_discrepancy(unit)?;
        proposed += 1;
        if score < best {
            best = score;
            accepted += 1;
            stall = 0;
        } else {
            unit.swap((first, column), (second, column));
            stall += 1;
        }
    }
    Ok((proposed, accepted, Some(best)))
}

/// Calculate centered discrepancy from its explicit one-point and two-point product formula.
/// Unit-coordinate matrices are finite. Reject unrepresentable dimension-dependent products.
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
