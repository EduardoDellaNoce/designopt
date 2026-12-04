//! Select weighted objective terms and aggregate finite sample-major response matrices.
//!
//! Behavior: each response column becomes one weighted term per sample row. The configured targets
//! decide the term, before any arithmetic:
//!
//! - with a lower or upper limit: the weighted positive violation divided by the normalization
//!   (both violations added when both limits exist);
//! - otherwise, with a nominal target: the weighted absolute deviation from it;
//! - otherwise: the weighted raw value.
//!
//! Linear aggregation sums the signed terms, quadratic aggregation sums their squares, and
//! worst-case aggregation takes their signed maximum. The term-definition masks (`has_nominal`,
//! `has_lower`, `has_upper` of `ObjectiveBaseTerms`) state this selection rule as data.
//!
//! Theory: a limit expresses "good enough", so a satisfied limit contributes zero and a violated
//! limit dominates nominal and raw terms. Normalization puts violations of different units on a
//! comparable scale. Every selected operation must stay inside finite
//! `f64` arithmetic, or the call returns `Numerical`; no NaN or infinity becomes a score. Only the
//! selected families are computed, so an overflow in an unused family cannot change the result.
//! Response targets are not design bounds, and a scalar score certifies neither feasibility nor an
//! optimum.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView2};

/// Configure weights and output targets; each supplied vector has length one or the output width.
///
/// A length-one vector broadcasts. Omission supplies unit weights and no targets.
/// Finite signed weights are allowed. Explicit normalization must be positive and finite.
/// Nominal targets are finite or NaN. Lower targets also allow negative infinity;
/// upper targets also allow positive infinity. NaN omits that target.
/// Finite paired lower/upper targets must be ordered. These are response targets, not design bounds.
#[derive(Clone, Debug, Default)]
pub struct ScalarizationOptions {
    /// Optional finite signed weights, applied before quadratic aggregation.
    pub weights: Option<Array1<f64>>,
    /// Optional positive finite divisors used only for limit violations. An omitted divisor uses the
    /// first positive finite value among the limit width, `|upper|`, `|lower|`, `|nominal|`, and one.
    pub normalization: Option<Array1<f64>>,
    /// Optional absolute-deviation targets. NaN omits a nominal target.
    pub nominal: Option<Array1<f64>>,
    /// Optional lower targets. Negative infinity selects a zero lower violation.
    pub lower: Option<Array1<f64>>,
    /// Optional upper targets. Positive infinity selects a zero upper violation.
    pub upper: Option<Array1<f64>>,
}

impl ScalarizationOptions {
    /// Validate option domains and broadcast-compatible paired targets without an objective matrix.
    ///
    /// Return `InvalidInput` for empty vectors, invalid values, incompatible paired widths,
    /// or reversed finite target pairs. Aggregation also validates all widths against its matrix.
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

/// Store four weighted term families with sample rows and response columns, and three
/// term-definition masks with one entry per response column.
///
/// Behavior: missing target terms use NaN. Outward infinite limits produce finite zero
/// violations. `has_nominal`, `has_lower`, and `has_upper` mark the columns whose nominal target,
/// lower limit, or upper limit is defined (not NaN).
///
/// Theory: a mask marks a declared target. A NaN target means "undefined", not an observed value,
/// so the masks depend only on the options and not on the response rows. Selection reads them to
/// pick one term per column (`select_objective_terms`).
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
    /// True where the nominal target is defined (not NaN), one entry per response column.
    /// The mask is a property of the options. A returned term of a defined target is finite,
    /// because an overflowing term returns `Numerical`. The masks also exist for a zero-row batch,
    /// which has no term.
    pub has_nominal: Array1<bool>,
    /// True where the lower limit is defined (not NaN), with the rules of `has_nominal`.
    /// A defined `-inf` lower limit gives a zero term.
    pub has_lower: Array1<bool>,
    /// True where the upper limit is defined (not NaN), with the rules of `has_nominal`.
    /// A defined `+inf` upper limit gives a zero term.
    pub has_upper: Array1<bool>,
}

/// Select an aggregation of weighted terms. All return one finite scalar per input row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Aggregation {
    /// Sum signed selected terms.
    Linear,
    /// Sum squares after weighting, including signed raw terms.
    Quadratic,
    /// Take the signed maximum, not the maximum absolute magnitude.
    WorstCase,
}

/// Return scalar rows and optional selected-term evidence, independent of diagnostic retention.
#[derive(Clone, Debug)]
pub struct ScalarizationResult {
    /// One finite aggregated scalar per sample row.
    pub values: Array1<f64>,
    /// Optional finite selected weighted terms, with the same shape as the input matrix.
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

/// Return weighted raw, nominal, lower, and upper matrices and the term-definition masks for
/// finite response rows.
///
/// Input: finite sample-major rows with at least one column (zero rows allowed) and optional
/// options. Options default when omitted. Each option broadcasts from length one or matches the
/// response width. Targets use the domains documented in `ScalarizationOptions`; missing terms
/// contain NaN markers. Output: the four matrices with the input shape, and the masks
/// `has_nominal`, `has_lower`, and `has_upper` (`!target.is_nan()` of each expanded target).
/// A defined term of a zero-weight column is exactly `0.0`.
/// Errors: `InvalidInput` for invalid rows or options. Every requested present term must fit
/// finite f64 arithmetic, or this function returns `Numerical`.
/// Scalar aggregation evaluates selected families only, so unused-family overflow cannot change policy.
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

/// Select one finite weighted term per response, with limit, nominal, then raw precedence.
///
/// Inputs are finite sample-major rows and optional checked scalarization options.
/// Add both limit violations when both targets exist. Outward infinities remain selected zero limits.
/// Normalize only limit violations. Do not evaluate unused families, including overflowing raw terms.
/// Return the input shape, or an explicit invalid-input/numerical-range error.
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

/// Aggregate finite response rows and optionally retain the selected weighted term matrix.
///
/// Options default when omitted. Output scalars have shape `(n_samples,)`; retained terms match input.
/// Linear sums signed terms. Quadratic sums squared weighted terms. Worst-case uses the signed maximum.
/// Every batch needs at least one column. Zero-row positive-width batches return empty scalar vectors.
/// All selected arithmetic and running sums must remain finite; overflow returns `Numerical`.
/// Diagnostics do not change selection or numerical acceptance. No optimization certificate is implied.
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

/// Sum selected signed weighted terms for finite response rows; optional options default to raw unit weights.
/// Return one finite scalar per row, or the shape, option, and numerical errors documented by `scalarize`.
pub fn scalarize_linear(
    values: ArrayView2<'_, f64>,
    options: Option<&ScalarizationOptions>,
) -> Result<Array1<f64>> {
    Ok(scalarize(values, options, Aggregation::Linear, false)?.values)
}

/// Sum squares of selected weighted terms for finite response rows; weighting precedes squaring.
/// Return one finite scalar per row, or the shape, option, and numerical errors documented by `scalarize`.
pub fn scalarize_quadratic(
    values: ArrayView2<'_, f64>,
    options: Option<&ScalarizationOptions>,
) -> Result<Array1<f64>> {
    Ok(scalarize(values, options, Aggregation::Quadratic, false)?.values)
}

/// Take the signed maximum selected weighted term per finite response row; require positive response width.
/// Return one finite scalar per row, or the shape, option, and numerical errors documented by `scalarize`.
pub fn scalarize_worst_case(
    values: ArrayView2<'_, f64>,
    options: Option<&ScalarizationOptions>,
) -> Result<Array1<f64>> {
    Ok(scalarize(values, options, Aggregation::WorstCase, false)?.values)
}
