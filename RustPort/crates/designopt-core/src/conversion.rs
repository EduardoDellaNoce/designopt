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
/// This configuration remains mutable. Construct `PreparedDeficitConversion` to retain checked, owned settings.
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
    /// Give every measure of positive infinity a deficit of positive infinity, whatever its limits.
    /// Use this when a model returns positive infinity to mark a design that it rejected.
    /// The default follows the limits: positive infinity then satisfies a lower-only requirement.
    pub reject_positive_infinity: bool,
}

/// Owned signed deficits and the normalization factors used for one measure batch.
///
/// The first array has one sample per row and one response per column.
/// The second array has one positive finite factor per response column.
/// Signed infinity in deficits retains its requirement meaning. No output contains NaN.
pub type DeficitConversion = (Array2<f64>, Array1<f64>);

/// Checked, owned settings for repeated measure-to-deficit conversion.
///
/// Construction copies the policy arrays. Later policy changes cannot change this conversion.
/// Scalar settings accept any response width. Used vectors fix the required response width.
/// Side-specific weights override the shared weight, including its length, but every supplied weight must be valid.
/// Without observed normalization, automatic factors depend only on limits and are calculated once.
/// With observed normalization, unresolved factors are calculated independently for each measure batch.
/// Private fields prevent changes that could invalidate the prepared settings.
#[derive(Debug, Clone)]
pub struct PreparedDeficitConversion {
    lower: Array1<f64>,
    upper: Array1<f64>,
    factors: Array1<f64>,
    lower_weight: Array1<f64>,
    upper_weight: Array1<f64>,
    width: Option<usize>,
    normalize_with_measure: bool,
    reject_positive_infinity: bool,
}

impl PreparedDeficitConversion {
    /// Check a conversion policy and copy its effective settings for repeated use.
    ///
    /// Accept scalar or compatible response-width vectors, including empty vectors for zero-column groups.
    /// Reject restrictive infinite limits, reversed finite limits, invalid factors, and invalid weights.
    /// Infer width from limits, factors, and effective side weights. Ignore an overridden shared weight's length.
    /// Return owned settings, or an input error before any measure or model evaluation is needed.
    pub fn new(policy: &DeficitConversionPolicy) -> Result<Self> {
        Self::prepare(policy, None)
    }

    /// Convert sample-major measures and return owned deficits and the factors used.
    ///
    /// Accept signed infinity but reject NaN. Used vector settings must match the measure column count.
    /// Scalar-only settings also accept zero-column groups. Empty batches retain their declared shape.
    /// Normalize active-side differences, multiply positive deficits by weights, and divide nonpositive deficits.
    /// Keep the larger side deficit. Both inactive sides give negative infinity.
    /// Conversion follows the limits for infinite measures, unless `reject_positive_infinity` is set.
    /// With that setting, every measure of positive infinity gives a deficit of positive infinity.
    /// Recover overflowing finite differences by subtracting normalized values instead.
    /// Unrepresentable finite results and positive-deficit underflow return numerical errors.
    pub fn convert(&self, measure: ArrayView2<'_, f64>) -> Result<DeficitConversion> {
        if measure.iter().any(|value| value.is_nan()) {
            return Err(DesignOptError::InvalidInput(
                "measures must not contain NaN".into(),
            ));
        }
        self.convert_non_nan(measure)
    }

    /// Copy policy settings for a declared width, or infer the width when it is absent.
    /// Return checked rows and precomputed limit-based factors, with no references to mutable policy arrays.
    fn prepare(policy: &DeficitConversionPolicy, width: Option<usize>) -> Result<Self> {
        // Check raw weights before expansion can erase a scalar in a zero-column group.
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
        let lower_weight = policy
            .weight_lower_limit
            .as_ref()
            .or(policy.weight.as_ref());
        let upper_weight = policy
            .weight_upper_limit
            .as_ref()
            .or(policy.weight.as_ref());
        let width = width.or_else(|| {
            [
                policy.lower_limit.as_ref(),
                policy.upper_limit.as_ref(),
                policy.normalization_factor.as_ref(),
                lower_weight,
                upper_weight,
            ]
            .into_iter()
            .flatten()
            .map(|values| values.len())
            .filter(|count| *count != 1)
            .max()
        });
        // A scalar-only conversion stores one shared entry instead of choosing a response width.
        let stored_width = width.unwrap_or(1);
        let (lower, upper) = limits(policy, stored_width)?;
        let mut factors = checked_factors(policy, stored_width)?;
        // RBT-13 (Rust Basics Teaching): Resolve a borrowed setting into owned data.
        // The next let reuses lower_weight for the expanded owned array.
        // It hides the earlier Option<&Array1<f64>> binding. Rust calls this shadowing.
        // A new binding can have a new type. Assignment with = keeps the existing binding and its type.

        let lower_weight = expand(lower_weight, stored_width, 1.0, "lower-limit weight")?;
        let upper_weight = expand(upper_weight, stored_width, 1.0, "upper-limit weight")?;
        if !policy.normalize_with_measure {
            fill_automatic_factors(
                Array2::zeros((0, stored_width)).view(),
                &mut factors,
                &lower,
                &upper,
                false,
            );
        }
        Ok(Self {
            lower,
            upper,
            factors,
            lower_weight,
            upper_weight,
            width,
            normalize_with_measure: policy.normalize_with_measure,
            reject_positive_infinity: policy.reject_positive_infinity,
        })
    }

    /// Convert a measure matrix already checked for NaN, and reject incompatible response widths.
    /// Return independent arrays so a caller cannot change later conversion results through earlier outputs.
    fn convert_non_nan(&self, measure: ArrayView2<'_, f64>) -> Result<DeficitConversion> {
        let width = measure.ncols();
        if self.width.is_some_and(|required| required != width) {
            return Err(DesignOptError::InvalidInput(format!(
                "prepared conversion requires {} measure columns, received {width}",
                self.lower.len()
            )));
        }
        let mut factors = if self.width.is_none() {
            Array1::from_elem(width, self.factors[0])
        } else {
            self.factors.clone()
        };
        if self.normalize_with_measure {
            fill_automatic_factors(measure, &mut factors, &self.lower, &self.upper, true);
        }
        let mut deficits = Array2::zeros(measure.raw_dim());
        for ((row, column), output) in deficits.indexed_iter_mut() {
            let setting = if self.width.is_none() { 0 } else { column };
            let response = measure[(row, column)];
            let low = side_deficit(
                self.lower[setting],
                response,
                factors[column],
                self.lower_weight[setting],
                true,
            )?;
            let high = side_deficit(
                self.upper[setting],
                response,
                factors[column],
                self.upper_weight[setting],
                false,
            )?;
            *output = low.max(high);
            if self.reject_positive_infinity && response == f64::INFINITY {
                // Positive infinity is the model's rejection signal. It overrides every limit.
                *output = f64::INFINITY;
            }
            if response.is_finite()
                && (self.lower[setting].is_finite() || self.upper[setting].is_finite())
                && !output.is_finite()
            {
                return Err(DesignOptError::Numerical(format!(
                    "finite measure conversion produced an unrepresentable deficit at row {row}, column {column}"
                )));
            }
        }
        Ok((deficits, factors))
    }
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
/// Both inactive sides produce negative infinity. A measure on the violating side of a finite limit produces positive infinity.
/// Conversion follows the limits for infinite measures, unless `reject_positive_infinity` is set.
/// With that setting, every measure of positive infinity gives a deficit of positive infinity.
/// Skip inactive sides before arithmetic to avoid undefined infinity subtraction.
/// Finite-input overflow and positive-deficit underflow return numerical errors.
/// Prepare the current policy on every call. Mutable policy changes therefore take effect immediately.
/// Use `PreparedDeficitConversion` when unchanged settings should be checked and expanded only once.
pub fn measure_to_deficit(
    measure: ArrayView2<'_, f64>,
    policy: &DeficitConversionPolicy,
) -> Result<DeficitConversion> {
    if measure.iter().any(|value| value.is_nan()) {
        return Err(DesignOptError::InvalidInput(
            "measures must not contain NaN".into(),
        ));
    }
    PreparedDeficitConversion::prepare(policy, Some(measure.ncols()))?.convert_non_nan(measure)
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
    let mut factors = checked_factors(policy, measure.ncols())?;
    fill_automatic_factors(
        measure,
        &mut factors,
        &lower,
        &upper,
        policy.normalize_with_measure,
    );
    Ok(factors)
}

// RBT-09: Select one matching case.
// The match expression selects the first matching branch, called an arm, and covers every input case.
// Some(value) binds the borrowed array. A following if adds a condition, called a pattern guard.
// Some(_) accepts any remaining present value without naming it. _ is a wildcard pattern.
// Each arm returns Result<Array1<f64>>. None selects the documented default.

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
/// Check supplied scalar limits before expansion can erase them for a zero-column group.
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
    let scalar_lower = match &policy.lower_limit {
        None => Some(f64::NEG_INFINITY),
        Some(values) if values.len() == 1 => Some(values[0]),
        Some(_) => None,
    };
    let scalar_upper = match &policy.upper_limit {
        None => Some(0.0),
        Some(values) if values.len() == 1 => Some(values[0]),
        Some(_) => None,
    };
    if let (Some(lower), Some(upper)) = (scalar_lower, scalar_upper)
        && lower.is_finite()
        && upper.is_finite()
        && lower > upper
    {
        return Err(DesignOptError::InvalidInput(
            "finite limits are reversed at column 0".into(),
        ));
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

/// Validate raw normalization values and return owned factors for the requested response width.
/// Positive finite entries remain fixed. NaN entries request automatic factors, including in an empty batch.
fn checked_factors(policy: &DeficitConversionPolicy, width: usize) -> Result<Array1<f64>> {
    if policy.normalization_factor.as_ref().is_some_and(|values| {
        values
            .iter()
            .any(|value| !value.is_nan() && (!value.is_finite() || *value <= 0.0))
    }) {
        return Err(DesignOptError::InvalidInput(
            "normalization factors must be positive finite values or NaN".into(),
        ));
    }
    expand(
        policy.normalization_factor.as_ref(),
        width,
        f64::NAN,
        "normalization factor",
    )
}

/// Replace automatic NaN factors using limits, optional observations, and a final unit fallback.
/// Limits have one shared entry or one entry per response. Factors have one entry per measure column.
/// Explicit factors stay unchanged. Observed fallbacks ignore nonfinite values and belong only to this batch.
fn fill_automatic_factors(
    measure: ArrayView2<'_, f64>,
    factors: &mut Array1<f64>,
    lower: &Array1<f64>,
    upper: &Array1<f64>,
    normalize_with_measure: bool,
) {
    for (column, factor) in factors.iter_mut().enumerate() {
        if !factor.is_nan() {
            continue;
        }
        let setting = if lower.len() == 1 { 0 } else { column };
        let candidates = [
            upper[setting] - lower[setting],
            upper[setting].abs(),
            lower[setting].abs(),
        ];
        if let Some(candidate) = candidates
            .into_iter()
            .find(|value| value.is_finite() && *value > 0.0)
        {
            *factor = candidate;
            continue;
        }
        if normalize_with_measure {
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
