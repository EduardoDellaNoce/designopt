//! Conversion of response measures to requirement deficits.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};

use crate::{DesignOptError, Result};

/// Limits, scales, and weights that convert each response measure to a requirement deficit.
///
/// A deficit measures how far a response violates its requirement: positive violates it, and zero or negative
/// satisfies it. Each measure column has a lower and an upper limit. For each active side,
/// the normalized side deficit is `(lower - measure) / scale` or `(measure - upper) / scale`. A positive side
/// deficit is multiplied by the side weight and a nonpositive one is divided by it, so a heavier weight makes
/// both the violation and the margin count more. The deficit is the larger side deficit. With both sides
/// inactive, it is negative infinity. Inactive sides are skipped before any arithmetic, so no infinity is
/// subtracted from infinity. An infinite measure follows the limits: on the violating side of a finite limit it
/// gives positive infinity (see also `reject_positive_infinity`). A finite difference that overflows is
/// recomputed from the normalized values.
///
/// Every array holds one scalar entry or one entry per measure column. The struct is a plain mutable
/// configuration; [`PreparedDeficitConversion`] checks and copies it once for repeated use.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DeficitConversionPolicy {
    /// Lower limits. NaN or negative infinity makes the side inactive; positive infinity is an error.
    /// Default: `None`, no lower limit.
    pub lower_limit: Option<Array1<f64>>,
    /// Upper limits. NaN or positive infinity makes the side inactive; negative infinity is an error. Finite
    /// limits must not be reversed. Default: `None`, an upper limit of zero.
    pub upper_limit: Option<Array1<f64>>,
    /// Normalization scales: positive finite, or NaN for an automatic scale (see
    /// [`measure_normalization_factors`]). Default: `None`, all automatic.
    pub normalization_factor: Option<Array1<f64>>,
    /// Weights of both sides, positive and finite. Default: `None`, unit weights.
    pub weight: Option<Array1<f64>>,
    /// Lower-side weights that replace `weight`, positive and finite. Default: `None`, use `weight`.
    pub weight_lower_limit: Option<Array1<f64>>,
    /// Upper-side weights that replace `weight`, positive and finite. Default: `None`, use `weight`.
    pub weight_upper_limit: Option<Array1<f64>>,
    /// Allow the observed range and absolute mean of the batch as automatic scales. Default: `false`.
    ///
    /// Tradeoff: the scales then depend on every row of the batch, so one design's deficit depends on the other
    /// designs of its batch. Do not use it in a stochastic evaluator.
    pub normalize_with_measure: bool,
    /// Give every measure of positive infinity a deficit of positive infinity, whatever its limits.
    /// Use this when a model returns positive infinity to mark a design that it rejected.
    /// Default: `false`, which follows the limits: positive infinity then satisfies a lower-only requirement.
    pub reject_positive_infinity: bool,
}

/// Deficits and the normalization factors of one measure batch.
///
/// The first array has the shape of the measures. The second has one positive finite factor per measure
/// column. Deficits can be signed infinity, never NaN.
pub type DeficitConversion = (Array2<f64>, Array1<f64>);

/// A checked copy of a [`DeficitConversionPolicy`] for repeated conversion.
///
/// Later changes of the policy do not change it. Scalar settings accept any measure width; a vector setting fixes
/// the width. Without `normalize_with_measure`, the automatic factors depend only on the limits and are computed
/// once; with it, they are computed for each batch.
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
    /// Check `policy` and copy its settings.
    ///
    /// The measure width is taken from the vector settings: the limits, the factors, and the effective side
    /// weights. A shared `weight` that both side weights replace does not set the width, but its values must
    /// still be valid. Empty vectors are valid for a zero-column group.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] for a restrictive infinite limit, reversed finite limits, a factor that
    /// is neither positive finite nor NaN, a weight that is not positive and finite, or vector settings of
    /// different lengths.
    pub fn new(policy: &DeficitConversionPolicy) -> Result<Self> {
        Self::prepare(policy, None)
    }

    /// Convert measures, one design per row, with the rule of [`DeficitConversionPolicy`].
    ///
    /// Measures can be signed infinity. An empty batch keeps its shape.
    ///
    /// # Errors
    ///
    /// - [`DesignOptError::InvalidInput`] for a NaN measure, or a column count other than the width of a vector
    ///   setting.
    /// - [`DesignOptError::Numerical`] when a finite measure gives a nonfinite deficit, or a positive deficit
    ///   underflows to zero.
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

/// Turn deficits into finite weighted inequality residuals for a solver.
///
/// Negative infinity becomes -1 and positive infinity becomes +1; then each column is multiplied by its weight.
/// The result has the input shape. `weights` holds one positive finite scalar or one value per requirement;
/// `None` uses one.
///
/// The residuals are solver data, not a final verdict. The finite placeholder loses the infinite rejection
/// marker, so a solver adapter must add an unweighted rejection inequality (+1 for a rejected design, -1
/// otherwise). It must also judge the final design with its raw evaluation, because a solver tolerance can
/// accept a small positive weighted residual.
///
/// # Errors
///
/// - [`DesignOptError::InvalidInput`] for a NaN deficit or invalid weights. Supplied weights are checked also
///   for zero columns.
/// - [`DesignOptError::Numerical`] when a nonzero product is not finite or underflows to zero.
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

/// Convert measures, one design per row, to deficits with the rule of [`DeficitConversionPolicy`].
///
/// The function checks the policy on every call, so a changed policy takes effect at once. Use
/// [`PreparedDeficitConversion`] to check unchanged settings only once. The policy widths are checked also for
/// a zero-row batch.
///
/// # Errors
///
/// The errors of [`PreparedDeficitConversion::new`] and [`PreparedDeficitConversion::convert`].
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

/// Return the positive finite normalization factor of each measure column.
///
/// An explicit factor is kept. A NaN or missing factor takes the first positive finite value of: the limit span
/// `upper - lower`, `|upper|`, `|lower|`, and, with `normalize_with_measure`, the observed range and the absolute
/// mean of the finite measures of the batch. The last fallback is one.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`] for invalid limits or factors, or a setting width that does not match the
/// measure columns.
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
