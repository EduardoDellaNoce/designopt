//! Convert physical response measures to normalized signed requirement deficits.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::{DesignOptError, Result};

/// Limits, scales, and weights used to convert each response measure to a deficit.
///
/// Every optional array accepts one scalar entry or one entry per measure column.
/// Omitted lower limits are negative infinity. Omitted upper limits are zero.
/// NaN lower or upper limits disable that side. Restrictive infinite limits are configuration errors.
/// Positive finite normalization factors fix each scale. Omitted or NaN factors request automatic scales.
/// Weights must be positive and finite. Side-specific weights override the shared `weight`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DeficitConversionPolicy {
    /// Lower response limits. `None` means no lower limit.
    pub lower_limit: Option<Array1<f64>>,
    /// Upper response limits. `None` means an upper limit of zero.
    pub upper_limit: Option<Array1<f64>>,
    /// Positive finite scales, or NaN entries for automatic normalization.
    pub normalization_factor: Option<Array1<f64>>,
    /// Shared positive finite weights. `None` means unit weights.
    pub weight: Option<Array1<f64>>,
    /// Optional lower-limit weights that override `weight`.
    pub weight_lower_limit: Option<Array1<f64>>,
    /// Optional upper-limit weights that override `weight`.
    pub weight_upper_limit: Option<Array1<f64>>,
    /// Permit observed range and absolute mean as automatic-scale fallbacks.
    /// These fallbacks make scales depend on the entire current sample batch.
    pub normalize_with_measure: bool,
}

/// Translate signed requirement deficits into finite weighted inequality residuals for a solver.
///
/// `deficits` has one sample per row and one requirement per column. NaN is invalid; signed infinity is valid.
/// Optional weights contain one positive finite scalar or one positive finite value per requirement. None uses one.
/// Replace negative infinity with minus one and positive infinity with plus one, then multiply each column by its weight.
/// Return the input shape, including empty batches and zero-column groups. The original deficits remain unchanged.
/// Validate supplied scalar values before empty-column expansion. Unrepresentable nonzero products return numerical errors.
///
/// These residuals are solver data, not final engineering evidence. A finite placeholder loses the infinite rejection marker.
/// Solver adapters must separately append an unweighted rejection inequality: plus one for rejected designs and minus one otherwise.
/// They must also qualify the final design against its raw evaluation. Solver tolerances can accept a small positive weighted residual.
pub fn finite_solver_residuals(
    deficits: ArrayView2<'_, f64>,
    weights: Option<ArrayView1<'_, f64>>,
) -> Result<Array2<f64>> {
    if deficits.iter().any(|value| value.is_nan()) {
        return Err(DesignOptError::InvalidInput(
            "solver deficits must not contain NaN".into(),
        ));
    }
    if let Some(values) = weights
        && ((values.len() != 1 && values.len() != deficits.ncols())
            || values
                .iter()
                .any(|value| !value.is_finite() || *value <= 0.0))
    {
        return Err(DesignOptError::InvalidInput(
            "solver deficit weights must be positive finite scalars or requirement-width vectors"
                .into(),
        ));
    }
    let mut residuals = Array2::zeros(deficits.raw_dim());
    for ((row, column), output) in residuals.indexed_iter_mut() {
        let deficit = deficits[(row, column)];
        let finite = if deficit.is_infinite() {
            deficit.signum()
        } else {
            deficit
        };
        let weight = weights.map_or(1.0, |values| {
            values[if values.len() == 1 { 0 } else { column }]
        });
        let weighted = finite * weight;
        if !weighted.is_finite() || (weighted == 0.0 && finite != 0.0) {
            return Err(DesignOptError::Numerical(
                "weighted solver residual is outside the representable nonzero finite range".into(),
            ));
        }
        *output = weighted;
    }
    Ok(residuals)
}

/// Convert a sample-major response matrix to signed deficits and return the scales used.
///
/// Measures may contain signed infinity, but must not contain NaN.
/// The output matrix has the input shape. The scale vector has one entry per measure column.
/// Validate policy dimensions even for zero-row batches. Zero-column matrices remain row-aligned.
///
/// For each active side, calculate `(lower - measure) / scale` or `(measure - upper) / scale`.
/// Multiply positive deficits by their side weight. Divide nonpositive deficits by that weight.
/// Return the larger side deficit. Nonpositive results satisfy the requirement.
/// Both inactive sides produce negative infinity. Explicit rejection produces positive infinity.
/// Ordinary conversion follows the limits for infinite measures. Mapping adapters separately preserve explicit model rejection.
/// Skip inactive sides before arithmetic to avoid undefined infinity subtraction.
/// Finite-input overflow and positive-deficit underflow return numerical errors.
pub fn measure_to_deficit(
    measure: ArrayView2<'_, f64>,
    policy: &DeficitConversionPolicy,
) -> Result<(Array2<f64>, Array1<f64>)> {
    if measure.iter().any(|value| value.is_nan()) {
        return Err(DesignOptError::InvalidInput(
            "measures must not contain NaN".into(),
        ));
    }
    let width = measure.ncols();
    // Validate supplied values before scalar expansion, which can erase them for zero-column groups.
    for values in [
        &policy.weight,
        &policy.weight_lower_limit,
        &policy.weight_upper_limit,
    ]
    .into_iter()
    .flatten()
    {
        if values
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(DesignOptError::InvalidInput(
                "deficit weights must be positive and finite".into(),
            ));
        }
    }
    let (lower, upper) = limits(policy, width)?;
    let factors = resolve_factors(measure, policy, &lower, &upper)?;
    let weight = expand(policy.weight.as_ref(), width, 1.0, "weight")?;
    let lower_weight = if policy.weight_lower_limit.is_some() {
        expand(
            policy.weight_lower_limit.as_ref(),
            width,
            1.0,
            "lower-limit weight",
        )?
    } else {
        weight.clone()
    };
    let upper_weight = if policy.weight_upper_limit.is_some() {
        expand(
            policy.weight_upper_limit.as_ref(),
            width,
            1.0,
            "upper-limit weight",
        )?
    } else {
        weight.clone()
    };
    for values in [&weight, &lower_weight, &upper_weight] {
        if values
            .iter()
            .any(|value| !value.is_finite() || *value <= 0.0)
        {
            return Err(DesignOptError::InvalidInput(
                "deficit weights must be positive and finite".into(),
            ));
        }
    }
    let mut deficits = Array2::zeros(measure.raw_dim());
    for ((row, column), output) in deficits.indexed_iter_mut() {
        let response = measure[(row, column)];
        let low = side_deficit(
            lower[column],
            response,
            factors[column],
            lower_weight[column],
            true,
        )?;
        let high = side_deficit(
            upper[column],
            response,
            factors[column],
            upper_weight[column],
            false,
        )?;
        *output = low.max(high);
        if response.is_finite()
            && (lower[column].is_finite() || upper[column].is_finite())
            && !output.is_finite()
        {
            return Err(DesignOptError::Numerical(format!(
                "finite measure conversion produced an unrepresentable deficit at row {row}, column {column}"
            )));
        }
    }
    Ok((deficits, factors))
}

/// Return positive finite normalization factors for each measure column.
///
/// Accept sample-major measures and the same limits and explicit scales as `measure_to_deficit`.
/// Explicit positive finite factors take precedence. NaN entries request automatic factors.
/// Automatic factors try positive finite limit span, absolute upper limit, then absolute lower limit.
/// If enabled, observed finite range and absolute finite mean follow. The final fallback is one.
/// Ignore nonfinite observations when computing observed scales. Empty batches use limit-based scales.
/// Observed fallbacks depend on every batch row and should not be used in stochastic evaluators.
pub fn measure_normalization_factors(
    measure: ArrayView2<'_, f64>,
    policy: &DeficitConversionPolicy,
) -> Result<Array1<f64>> {
    let (lower, upper) = limits(policy, measure.ncols())?;
    resolve_factors(measure, policy, &lower, &upper)
}

/// Expand one optional scalar or column-width vector into an owned per-measure array.
fn expand(
    value: Option<&Array1<f64>>,
    width: usize,
    default: f64,
    name: &str,
) -> Result<Array1<f64>> {
    match value {
        None => Ok(Array1::from_elem(width, default)),
        Some(value) if value.len() == 1 => Ok(Array1::from_elem(width, value[0])),
        Some(value) if value.len() == width => Ok(value.clone()),
        Some(_) => Err(DesignOptError::InvalidInput(format!(
            "{name} must contain one scalar or one value per measure column"
        ))),
    }
}

/// Resolve inactive limit signals and reject reversed finite limits for the requested width.
fn limits(policy: &DeficitConversionPolicy, width: usize) -> Result<(Array1<f64>, Array1<f64>)> {
    if policy
        .lower_limit
        .as_ref()
        .is_some_and(|values| values.iter().any(|value| *value == f64::INFINITY))
        || policy
            .upper_limit
            .as_ref()
            .is_some_and(|values| values.iter().any(|value| *value == f64::NEG_INFINITY))
    {
        return Err(DesignOptError::InvalidInput("a lower limit of +infinity or upper limit of -infinity is invalid; use NaN or the opposite infinity for an inactive limit".into()));
    }
    let mut lower = expand(
        policy.lower_limit.as_ref(),
        width,
        f64::NEG_INFINITY,
        "lower limit",
    )?;
    let mut upper = expand(policy.upper_limit.as_ref(), width, 0.0, "upper limit")?;
    lower.mapv_inplace(|value| {
        if value.is_nan() {
            f64::NEG_INFINITY
        } else {
            value
        }
    });
    upper.mapv_inplace(|value| if value.is_nan() { f64::INFINITY } else { value });
    for index in 0..width {
        if lower[index].is_finite() && upper[index].is_finite() && lower[index] > upper[index] {
            return Err(DesignOptError::InvalidInput(format!(
                "finite limits are reversed at column {index}"
            )));
        }
    }
    Ok((lower, upper))
}

/// Choose explicit or automatic finite positive factors, preserving one result per measure column.
fn resolve_factors(
    measure: ArrayView2<'_, f64>,
    policy: &DeficitConversionPolicy,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
) -> Result<Array1<f64>> {
    if policy.normalization_factor.as_ref().is_some_and(|values| {
        values
            .iter()
            .any(|value| !value.is_nan() && (!value.is_finite() || *value <= 0.0))
    }) {
        return Err(DesignOptError::InvalidInput(
            "normalization factors must be positive finite values or NaN".into(),
        ));
    }
    let mut factors = expand(
        policy.normalization_factor.as_ref(),
        measure.ncols(),
        f64::NAN,
        "normalization factor",
    )?;
    for (column, factor) in factors.iter_mut().enumerate() {
        if !factor.is_nan() {
            if !factor.is_finite() || *factor <= 0.0 {
                return Err(DesignOptError::InvalidInput(
                    "normalization factors must be positive finite values or NaN".into(),
                ));
            }
            continue;
        }
        let candidates = [
            upper[column] - lower[column],
            upper[column].abs(),
            lower[column].abs(),
        ];
        if let Some(candidate) = candidates
            .into_iter()
            .find(|value| value.is_finite() && *value > 0.0)
        {
            *factor = candidate;
            continue;
        }
        if policy.normalize_with_measure {
            let observations = measure.column(column);
            let mut low = f64::INFINITY;
            let mut high = f64::NEG_INFINITY;
            let mut largest: f64 = 0.0;
            let mut count = 0usize;
            for &value in observations.iter().filter(|value| value.is_finite()) {
                low = low.min(value);
                high = high.max(value);
                largest = largest.max(value.abs());
                count += 1;
            }
            let range = high - low;
            if range.is_finite() && range > 0.0 {
                *factor = range;
                continue;
            }
            if count > 0 && largest > 0.0 {
                // Scale observations before addition so a representable mean does not overflow.
                let scaled_mean: f64 = observations
                    .iter()
                    .filter(|value| value.is_finite())
                    .map(|value| (*value / largest) / count as f64)
                    .sum();
                let mean = scaled_mean.abs().min(1.0) * largest;
                if mean.is_finite() && mean > 0.0 {
                    *factor = mean;
                    continue;
                }
            }
        }
        *factor = 1.0;
    }
    Ok(factors)
}

/// Calculate one weighted side deficit with explicit infinity handling and overflow recovery.
fn side_deficit(limit: f64, response: f64, scale: f64, weight: f64, lower: bool) -> Result<f64> {
    let inactive = if lower {
        f64::NEG_INFINITY
    } else {
        f64::INFINITY
    };
    if limit == inactive {
        return Ok(f64::NEG_INFINITY);
    }
    let (first, second) = if lower {
        (limit, response)
    } else {
        (response, limit)
    };
    let difference = first - second;
    let normalized = if first.is_finite() && second.is_finite() && !difference.is_finite() {
        // Normalize before subtraction when the raw finite difference overflows.
        first / scale - second / scale
    } else {
        difference / scale
    };
    let weighted = if normalized > 0.0 {
        normalized * weight
    } else {
        normalized / weight
    };
    if first.is_finite()
        && second.is_finite()
        && ((difference > 0.0 && normalized == 0.0) || (normalized > 0.0 && weighted == 0.0))
    {
        return Err(DesignOptError::Numerical(
            "positive requirement deficit underflowed to zero".into(),
        ));
    }
    Ok(weighted)
}
