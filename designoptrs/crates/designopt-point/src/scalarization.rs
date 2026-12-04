//! Turn a matrix of responses into one scalar score per sample row.
//!
//! Each response column becomes one weighted term per sample row. The targets of that column
//! select the term before any arithmetic is done:
//!
//! - with a lower or upper limit: the weighted positive violation divided by the normalization
//!   (the two violations are added when both limits exist);
//! - otherwise, with a nominal target: the weighted absolute deviation from it;
//! - otherwise: the weighted raw value.
//!
//! An [`Aggregation`] then combines the selected terms of a row into one scalar.
//!
//! A limit expresses "good enough": a satisfied limit contributes zero, and a violated limit
//! takes precedence over the nominal and raw terms. Normalization puts violations of different
//! units on a comparable scale. Every selected operation must stay inside finite `f64`
//! arithmetic, so no NaN or infinity becomes a score. Only the selected terms are computed, so an
//! overflow in an unused term cannot change the result. Response targets are not design bounds.
//! A scalar score certifies neither feasibility nor an optimum.
//!
//! ```rust
//! use designopt_point::scalarization::{scalarize_linear, ScalarizationOptions};
//! use ndarray::{array, Array1};
//!
//! // Two responses. Column 0 has an upper limit 1.0; column 1 has no target (raw value).
//! let responses = array![[0.5, 2.0], [3.0, 2.0]];
//! let options = ScalarizationOptions {
//!     upper: Some(Array1::from(vec![1.0, f64::NAN])),
//!     ..Default::default()
//! };
//! let scores = scalarize_linear(responses.view(), Some(&options)).unwrap();
//! // Row 0 satisfies the limit (term 0). Row 1 violates it by 2.0, divided by |upper| = 1.0.
//! assert_eq!(scores.to_vec(), vec![2.0, 4.0]);
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView2};

/// Weights and response targets of a scalarization.
///
/// Each supplied vector has length one or the response width. A length-one vector broadcasts to
/// every response. A NaN target entry omits that target for its response. Finite paired lower and
/// upper limits must satisfy `lower <= upper`.
#[derive(Clone, Debug, Default)]
pub struct ScalarizationOptions {
    /// Finite signed weights, applied to each term before aggregation (also before squaring).
    /// Default (`None`): unit weights.
    pub weights: Option<Array1<f64>>,
    /// Positive finite divisors of the limit violations. Nominal and raw terms are not normalized.
    /// Default (`None`): per response, the first positive finite value among `upper - lower`,
    /// `|upper|`, `|lower|`, `|nominal|`, and `1.0`.
    pub normalization: Option<Array1<f64>>,
    /// Nominal targets of the absolute deviation, finite or NaN. Default (`None`): no nominal target.
    pub nominal: Option<Array1<f64>>,
    /// Lower limits, finite, NaN, or negative infinity. Negative infinity selects a lower limit
    /// whose violation is always zero. Default (`None`): no lower limit.
    pub lower: Option<Array1<f64>>,
    /// Upper limits, finite, NaN, or positive infinity. Positive infinity selects an upper limit
    /// whose violation is always zero. Default (`None`): no upper limit.
    pub upper: Option<Array1<f64>>,
}

impl ScalarizationOptions {
    /// Check the option domains without a response matrix.
    ///
    /// The scalarization functions also check each width against the response width.
    ///
    /// # Errors
    ///
    /// Returns `InvalidInput` for an empty vector, a value outside its field domain, lower and
    /// upper widths that cannot broadcast together, or a finite lower limit above its upper limit.
    pub fn validate(&self) -> Result<()> {
        for (name, option) in [
            ("weights", &self.weights),
            ("normalization", &self.normalization),
            ("nominal", &self.nominal),
            ("lower", &self.lower),
            ("upper", &self.upper),
        ] {
            if let Some(values) = option {
                if values.is_empty() {
                    return Err(invalid(&format!("{name} must be a nonempty vector")));
                }
                for &value in values {
                    let valid = match name {
                        "weights" => value.is_finite(),
                        "normalization" => value.is_finite() && value > 0.0,
                        "nominal" => !value.is_infinite(),
                        "lower" => value != f64::INFINITY,
                        "upper" => value != f64::NEG_INFINITY,
                        _ => unreachable!(),
                    };
                    if !valid {
                        return Err(invalid(&format!("invalid {name} value")));
                    }
                }
            }
        }
        if let (Some(lower), Some(upper)) = (&self.lower, &self.upper) {
            let width = lower.len().max(upper.len());
            if (lower.len() != 1 && lower.len() != width)
                || (upper.len() != 1 && upper.len() != width)
            {
                return Err(invalid("lower and upper target widths are incompatible"));
            }
            for i in 0..width {
                let l = lower[if lower.len() == 1 { 0 } else { i }];
                let u = upper[if upper.len() == 1 { 0 } else { i }];
                if l.is_finite() && u.is_finite() && l > u {
                    return Err(invalid(
                        "finite lower targets must not exceed upper targets",
                    ));
                }
            }
        }
        Ok(())
    }
}

/// All four weighted term families of a response matrix, and the masks of the defined targets.
///
/// Each matrix has the input shape (sample rows, response columns). A term of an omitted target
/// is NaN. Each mask has one entry per response column and depends only on the options, not on
/// the response rows. The masks state the selection rule of [`select_objective_terms`] as data.
#[derive(Clone, Debug)]
pub struct ObjectiveBaseTerms {
    /// Weight times the raw response.
    pub raw: Array2<f64>,
    /// Weight times absolute nominal deviation, without normalization.
    pub nominal: Array2<f64>,
    /// Weighted positive lower violation divided by its normalization.
    pub lower: Array2<f64>,
    /// Weighted positive upper violation divided by its normalization.
    pub upper: Array2<f64>,
    /// True where the nominal target is defined (not NaN). The terms of a defined target are
    /// finite. The mask also exists for a zero-row batch.
    pub has_nominal: Array1<bool>,
    /// True where the lower limit is defined (not NaN). A `-inf` limit is defined and gives zero terms.
    pub has_lower: Array1<bool>,
    /// True where the upper limit is defined (not NaN). A `+inf` limit is defined and gives zero terms.
    pub has_upper: Array1<bool>,
}

/// Rule that combines the selected terms of one sample row into one finite scalar.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Aggregation {
    /// Sum signed selected terms.
    Linear,
    /// Sum the squares of the weighted terms. A negative raw term adds a positive square.
    Quadratic,
    /// Take the signed maximum, not the maximum absolute magnitude.
    WorstCase,
}

/// Scores of [`scalarize`] and, optionally, the selected terms that produced them.
#[derive(Clone, Debug)]
pub struct ScalarizationResult {
    /// One finite aggregated scalar per sample row.
    pub values: Array1<f64>,
    /// Finite selected weighted terms, with the input shape. `None` unless `retain_terms` is true.
    pub selected_terms: Option<Array2<f64>>,
}

/// Expand checked options to one value per response and derive positive finite limit divisors.
struct Prepared {
    weights: Array1<f64>,
    nominal: Array1<f64>,
    lower: Array1<f64>,
    upper: Array1<f64>,
    normalization: Array1<f64>,
}

/// Construct an input-domain error from a specific option or shape failure.
fn invalid(message: &str) -> DesignOptError {
    DesignOptError::InvalidInput(message.into())
}

/// Require finite arithmetic; return a numerical error instead of NaN or infinity as a score.
fn finite(value: f64) -> Result<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DesignOptError::Numerical(
            "scalarization arithmetic exceeded the finite f64 range".into(),
        ))
    }
}

/// Broadcast one supplied option or validate its exact response width, returning an owned vector.
fn expand(option: &Option<Array1<f64>>, width: usize, default: f64) -> Result<Array1<f64>> {
    match option {
        None => Ok(Array1::from_elem(width, default)),
        Some(values) if values.len() == 1 => Ok(Array1::from_elem(width, values[0])),
        Some(values) if values.len() == width => Ok(values.clone()),
        Some(_) => Err(invalid(
            "each option must have length one or match the objective width",
        )),
    }
}

/// Validate finite matrix rows and checked options, then return broadcast term controls.
fn prepare(values: ArrayView2<'_, f64>, options: &ScalarizationOptions) -> Result<Prepared> {
    options.validate()?;
    if values.iter().any(|x| !x.is_finite()) || values.ncols() == 0 {
        return Err(invalid(
            "values must be finite sample-major rows with at least one objective column",
        ));
    }
    let width = values.ncols();
    let weights = expand(&options.weights, width, 1.0)?;
    let nominal = expand(&options.nominal, width, f64::NAN)?;
    let lower = expand(&options.lower, width, f64::NAN)?;
    let upper = expand(&options.upper, width, f64::NAN)?;
    let normalization = match &options.normalization {
        Some(_) => expand(&options.normalization, width, 1.0)?,
        None => Array1::from_iter((0..width).map(|i| {
            [
                upper[i] - lower[i],
                upper[i].abs(),
                lower[i].abs(),
                nominal[i].abs(),
            ]
            .into_iter()
            .find(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(1.0)
        })),
    };
    Ok(Prepared {
        weights,
        nominal,
        lower,
        upper,
        normalization,
    })
}

/// Calculate one finite weighted nominal deviation; a missing target returns the NaN omission marker.
fn nominal_term(value: f64, target: f64, weight: f64) -> Result<f64> {
    if target.is_nan() {
        Ok(f64::NAN)
    } else if weight == 0.0 {
        Ok(0.0)
    } else {
        finite(weight * finite(value - target)?.abs())
    }
}

/// Calculate a finite weighted positive limit violation, preserving outward-infinity selection.
fn limit_term(value: f64, target: f64, weight: f64, divisor: f64, lower: bool) -> Result<f64> {
    if target.is_nan() {
        return Ok(f64::NAN);
    }
    if weight == 0.0 {
        return Ok(0.0);
    }
    if !target.is_finite() || (lower && value >= target) || (!lower && value <= target) {
        return Ok(weight * 0.0);
    }
    let violation = finite(if lower {
        target - value
    } else {
        value - target
    })?;
    finite(finite(weight * violation)? / divisor)
}

/// Compute every term family of finite response rows, for inspection.
///
/// `values` has shape `(n_samples, n_responses)`, with `n_responses >= 1` and `n_samples >= 0`.
/// `None` options select unit weights and no targets. A defined term of a zero-weight column is
/// exactly `0.0`. This function computes all families, so it can overflow where [`scalarize`]
/// does not.
///
/// # Errors
///
/// Returns `InvalidInput` for a non-finite value, zero columns, or invalid options (see
/// [`ScalarizationOptions::validate`] and the width rule). Returns `Numerical` when a raw term or
/// a term of a defined target overflows `f64`.
pub fn objective_base_terms(
    values: ArrayView2<'_, f64>,
    options: Option<&ScalarizationOptions>,
) -> Result<ObjectiveBaseTerms> {
    let defaults = ScalarizationOptions::default();
    let p = prepare(values, options.unwrap_or(&defaults))?;
    let mut terms = ObjectiveBaseTerms {
        raw: Array2::zeros(values.dim()),
        nominal: Array2::from_elem(values.dim(), f64::NAN),
        lower: Array2::from_elem(values.dim(), f64::NAN),
        upper: Array2::from_elem(values.dim(), f64::NAN),
        has_nominal: p.nominal.mapv(|target| !target.is_nan()),
        has_lower: p.lower.mapv(|target| !target.is_nan()),
        has_upper: p.upper.mapv(|target| !target.is_nan()),
    };
    for ((row, col), &value) in values.indexed_iter() {
        terms.raw[(row, col)] = finite(p.weights[col] * value)?;
        terms.nominal[(row, col)] = nominal_term(value, p.nominal[col], p.weights[col])?;
        terms.lower[(row, col)] = limit_term(
            value,
            p.lower[col],
            p.weights[col],
            p.normalization[col],
            true,
        )?;
        terms.upper[(row, col)] = limit_term(
            value,
            p.upper[col],
            p.weights[col],
            p.normalization[col],
            false,
        )?;
    }
    Ok(terms)
}

/// Select one finite weighted term per response, by the rule in the [module docs](self).
///
/// The output has the input shape. Only the selected term is computed, so an overflowing raw term
/// of a response with a target does not cause an error.
///
/// # Errors
///
/// The same as [`objective_base_terms`], but `Numerical` applies only to selected terms.
pub fn select_objective_terms(
    values: ArrayView2<'_, f64>,
    options: Option<&ScalarizationOptions>,
) -> Result<Array2<f64>> {
    let defaults = ScalarizationOptions::default();
    let p = prepare(values, options.unwrap_or(&defaults))?;
    let mut selected = Array2::zeros(values.dim());
    for ((row, col), &value) in values.indexed_iter() {
        selected[(row, col)] = if !p.lower[col].is_nan() || !p.upper[col].is_nan() {
            let lower = if p.lower[col].is_nan() {
                0.0
            } else {
                limit_term(
                    value,
                    p.lower[col],
                    p.weights[col],
                    p.normalization[col],
                    true,
                )?
            };
            let upper = if p.upper[col].is_nan() {
                0.0
            } else {
                limit_term(
                    value,
                    p.upper[col],
                    p.weights[col],
                    p.normalization[col],
                    false,
                )?
            };
            finite(lower + upper)?
        } else if !p.nominal[col].is_nan() {
            nominal_term(value, p.nominal[col], p.weights[col])?
        } else {
            finite(p.weights[col] * value)?
        };
    }
    Ok(selected)
}

/// Score each response row with the selected terms and an [`Aggregation`].
///
/// `values` has shape `(n_samples, n_responses)`, with `n_responses >= 1`. `None` options select
/// unit weights and no targets. The scores have shape `(n_samples,)`; zero rows give an empty
/// vector. `retain_terms` keeps the selected term matrix in the result and does not change the
/// scores.
///
/// # Errors
///
/// The same as [`select_objective_terms`]. Also returns `Numerical` when a running sum or a
/// square overflows `f64`.
pub fn scalarize(
    values: ArrayView2<'_, f64>,
    options: Option<&ScalarizationOptions>,
    aggregation: Aggregation,
    retain_terms: bool,
) -> Result<ScalarizationResult> {
    let terms = select_objective_terms(values, options)?;
    if aggregation == Aggregation::WorstCase && terms.ncols() == 0 {
        return Err(invalid(
            "worst-case aggregation requires at least one objective column",
        ));
    }
    let mut scores = Array1::zeros(terms.nrows());
    for (row, selected) in terms.rows().into_iter().enumerate() {
        let mut score = if aggregation == Aggregation::WorstCase {
            f64::NEG_INFINITY
        } else {
            0.0
        };
        for &term in selected {
            score = match aggregation {
                Aggregation::Linear => finite(score + term)?,
                Aggregation::Quadratic => finite(score + finite(term * term)?)?,
                Aggregation::WorstCase => score.max(term),
            };
        }
        scores[row] = finite(score)?;
    }
    Ok(ScalarizationResult {
        values: scores,
        selected_terms: retain_terms.then_some(terms),
    })
}

/// Return the [`scalarize`] scores with [`Aggregation::Linear`].
///
/// # Errors
///
/// The same as [`scalarize`].
pub fn scalarize_linear(
    values: ArrayView2<'_, f64>,
    options: Option<&ScalarizationOptions>,
) -> Result<Array1<f64>> {
    Ok(scalarize(values, options, Aggregation::Linear, false)?.values)
}

/// Return the [`scalarize`] scores with [`Aggregation::Quadratic`].
///
/// # Errors
///
/// The same as [`scalarize`].
pub fn scalarize_quadratic(
    values: ArrayView2<'_, f64>,
    options: Option<&ScalarizationOptions>,
) -> Result<Array1<f64>> {
    Ok(scalarize(values, options, Aggregation::Quadratic, false)?.values)
}

/// Return the [`scalarize`] scores with [`Aggregation::WorstCase`].
///
/// # Errors
///
/// The same as [`scalarize`].
pub fn scalarize_worst_case(
    values: ArrayView2<'_, f64>,
    options: Option<&ScalarizationOptions>,
) -> Result<Array1<f64>> {
    Ok(scalarize(values, options, Aggregation::WorstCase, false)?.values)
}
