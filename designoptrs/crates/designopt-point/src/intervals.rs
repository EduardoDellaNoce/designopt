//! Scalar intervals and Hessian eigenvalue bounds on a box.
//!
//! Each operator considers all independent choices from its input intervals.
//! If an expression repeats a variable, this independence can widen the result.
//! For an interval `x` that contains zero, `x * x` can include negative values.
//! The power `x.powi(2)` keeps the dependency and gives a nonnegative range.
//!
//! Basic arithmetic assumes binary64 operations with gradual underflow.
//! Each operation rounds to the nearest representable value. Moving each extreme
//! one representable step outward covers the exact result, even after rounding
//! a tiny product to zero. This argument does not apply to a library approximation
//! of an elementary function.
//!
//! For a twice continuously differentiable function, the Hessian is symmetric.
//! Each row defines an interval centered at its diagonal entry. The radius is
//! the sum of the absolute values of its off-diagonal entries. By Gershgorin's
//! theorem each eigenvalue lies in at least one of these intervals. The caller
//! must enclose each entry over the entire box. Sampling the Hessian at the
//! center can miss curvature elsewhere.
//!
//! ```
//! use designopt_point::intervals::{Interval, hessian_eigenvalue_bounds};
//! use ndarray::array;
//!
//! let x = Interval::new(-1., 2.)?;
//! // The second derivative of x^4 - x^2 is 12 x^2 - 2.
//! let matrix = array![[12. * x.powi(2) - 2.]];
//! let bounds = hessian_eigenvalue_bounds(matrix.view(), None)?;
//! assert!(bounds.bound_rigorous && bounds.lower <= -2. && bounds.upper >= 46.);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::FRAC_PI_2;
use std::ops::{Add, Div, Mul, Neg, Sub};

use designopt_core::{
    DerivativeOrder, DesignOptError, Result, StencilDifferentiationOptions,
    StencilDifferentiationPlan,
};
use ndarray::{Array2, ArrayView1, ArrayView2, Axis};

/// A closed scalar interval with an enclosure guarantee.
///
/// The operators `+`, `-`, `*` and `/` accept intervals and finite `f64` scalars.
/// A zero in the denominator interval, a domain error or overflow makes the
/// result unavailable. Its range is `[-inf, inf]` and its guarantee is false.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct Interval {
    lower: f64,
    upper: f64,
    bound_rigorous: bool,
}

impl Interval {
    const UNAVAILABLE: Self = Self {
        lower: f64::NEG_INFINITY,
        upper: f64::INFINITY,
        bound_rigorous: false,
    };

    /// Create an interval whose finite endpoints assert an enclosure.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for unordered endpoints, NaN,
    /// or an interval containing no real number.
    pub fn new(lower: f64, upper: f64) -> Result<Self> {
        Self::with_rigor(lower, upper, true)
    }

    /// Create an interval with an explicit guarantee. Use `false` for estimated endpoints.
    ///
    /// # Errors
    ///
    /// The endpoint checks are those of [`Self::new`].
    pub fn with_rigor(lower: f64, upper: f64, bound_rigorous: bool) -> Result<Self> {
        if lower.is_nan()
            || upper.is_nan()
            || lower > upper
            || lower == f64::INFINITY
            || upper == f64::NEG_INFINITY
        {
            return Err(DesignOptError::InvalidInput(
                "interval endpoints must satisfy lower <= upper and span real values".into(),
            ));
        }
        Ok(Self {
            lower,
            upper,
            bound_rigorous: bound_rigorous && lower.is_finite() && upper.is_finite(),
        })
    }

    /// Lower endpoint, possibly negative infinity.
    pub fn lower(self) -> f64 {
        self.lower
    }

    /// Upper endpoint, possibly positive infinity.
    pub fn upper(self) -> f64 {
        self.upper
    }

    /// True for a guaranteed finite enclosure. A false input propagates through all operations.
    /// Infinite endpoints, fractional powers and elementary function estimates clear the flag.
    pub fn bound_rigorous(self) -> bool {
        self.bound_rigorous
    }

    /// Raise the interval to an integer power by repeated squaring.
    ///
    /// The zeroth power is the constant polynomial one. A negative power
    /// requires an interval that excludes zero.
    pub fn powi(self, exponent: i32) -> Self {
        self.power(f64::from(exponent))
    }

    /// Raise the interval to a real power. An integral exponent uses repeated squaring.
    /// A fractional exponent gives an estimate on nonnegative bases only.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for a nonfinite exponent.
    pub fn powf(self, exponent: f64) -> Result<Self> {
        if !exponent.is_finite() {
            return Err(DesignOptError::InvalidInput(
                "exponent must be finite".into(),
            ));
        }
        Ok(self.power(exponent))
    }

    fn power(self, exponent: f64) -> Self {
        if !self.finite() {
            return Self::UNAVAILABLE;
        }
        if exponent < 0. {
            return 1. / self.power(-exponent);
        }
        if exponent.fract() != 0. {
            if self.lower < 0. {
                return Self::UNAVAILABLE;
            }
            return Self::outward(self.lower.powf(exponent), self.upper.powf(exponent), false);
        }
        if exponent == 0. {
            return Self {
                lower: 1.,
                upper: 1.,
                bound_rigorous: self.bound_rigorous,
            };
        }
        // Halving a binary integer is exact, even above the range of u64.
        let mut remaining = exponent;
        let mut factor = self;
        let mut product: Option<Self> = None;
        while remaining >= 1. {
            if remaining % 2. != 0. {
                product = Some(match product {
                    Some(value) => value * factor,
                    None => factor,
                });
            }
            remaining = (remaining / 2.).floor();
            if remaining >= 1. {
                let left = factor.lower * factor.lower;
                let right = factor.upper * factor.upper;
                let high = left.max(right).next_up();
                if !high.is_finite() {
                    return Self::UNAVAILABLE;
                }
                let low = if factor.contains_zero() {
                    0.
                } else {
                    left.min(right).next_down().max(0.)
                };
                factor = Self {
                    lower: low,
                    upper: high,
                    bound_rigorous: self.bound_rigorous,
                };
            }
        }
        let mut result = product.expect("a positive integer has a set bit");
        if exponent % 2. == 0. && result.finite() {
            result.lower = result.lower.max(0.);
        }
        result
    }

    /// Estimate the exponential range.
    pub fn exp(self) -> Self {
        Self::outward(self.lower.exp(), self.upper.exp(), false)
    }

    /// Estimate the natural logarithm range for a positive interval.
    pub fn log(self) -> Self {
        if self.lower <= 0. {
            return Self::UNAVAILABLE;
        }
        Self::outward(self.lower.ln(), self.upper.ln(), false)
    }

    /// Estimate the sine range for angles in radians.
    pub fn sin(self) -> Self {
        self.wave(f64::sin, 1.)
    }

    /// Estimate the cosine range for angles in radians.
    pub fn cos(self) -> Self {
        self.wave(f64::cos, 0.)
    }

    /// Estimate the tangent range in radians, unavailable across a possible pole.
    pub fn tan(self) -> Self {
        if self.contains_phase(1., 2.) {
            return Self::UNAVAILABLE;
        }
        Self::outward(self.lower.tan(), self.upper.tan(), false)
    }

    fn wave(self, function: fn(f64) -> f64, peak: f64) -> Self {
        if !self.finite() {
            return Self::UNAVAILABLE;
        }
        let left = function(self.lower);
        let right = function(self.upper);
        let lower = if self.contains_phase(peak + 2., 4.) {
            -1.
        } else {
            left.min(right).next_down().max(-1.)
        };
        let upper = if self.contains_phase(peak, 4.) {
            1.
        } else {
            left.max(right).next_up().min(1.)
        };
        Self {
            lower,
            upper,
            bound_rigorous: false,
        }
    }

    fn contains_phase(self, offset: f64, period: f64) -> bool {
        // A peak or pole occurs at an integer repeat in quarter turns.
        let quarter_turn = Self {
            lower: FRAC_PI_2.next_down(),
            upper: FRAC_PI_2.next_up(),
            bound_rigorous: true,
        };
        let repeats = (self / quarter_turn - offset) / period;
        !repeats.finite() || repeats.lower.ceil() <= repeats.upper.floor()
    }

    fn contains_zero(self) -> bool {
        self.lower <= 0. && self.upper >= 0.
    }

    fn finite(self) -> bool {
        self.lower.is_finite() && self.upper.is_finite()
    }

    fn outward(low: f64, high: f64, bound_rigorous: bool) -> Self {
        let lower = low.next_down();
        let upper = high.next_up();
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Self::UNAVAILABLE;
        }
        Self {
            lower,
            upper,
            bound_rigorous,
        }
    }

    fn corners(self, other: Self, operation: fn(f64, f64) -> f64) -> Self {
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        for a in [self.lower, self.upper] {
            for b in [other.lower, other.upper] {
                let value = operation(a, b);
                if !value.is_finite() {
                    return Self::UNAVAILABLE;
                }
                low = low.min(value);
                high = high.max(value);
            }
        }
        Self::outward(low, high, self.bound_rigorous && other.bound_rigorous)
    }
}

impl Neg for Interval {
    type Output = Self;
    fn neg(self) -> Self {
        Self {
            lower: -self.upper,
            upper: -self.lower,
            bound_rigorous: self.bound_rigorous,
        }
    }
}

impl Add for Interval {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self::outward(
            self.lower + other.lower,
            self.upper + other.upper,
            self.bound_rigorous && other.bound_rigorous,
        )
    }
}

impl Sub for Interval {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self::outward(
            self.lower - other.upper,
            self.upper - other.lower,
            self.bound_rigorous && other.bound_rigorous,
        )
    }
}

impl Mul for Interval {
    type Output = Self;
    fn mul(self, other: Self) -> Self {
        self.corners(other, |x, y| x * y)
    }
}

impl Div for Interval {
    type Output = Self;
    fn div(self, other: Self) -> Self {
        if other.contains_zero() {
            return Self::UNAVAILABLE;
        }
        self.corners(other, |x, y| x / y)
    }
}

// Both scalar orders use the same interval operation and rounding rule.
macro_rules! scalar_operands {
    ($trait:ident, $method:ident) => {
        impl $trait<f64> for Interval {
            type Output = Self;
            fn $method(self, other: f64) -> Self {
                self.$method(Self::new(other, other).unwrap_or(Self::UNAVAILABLE))
            }
        }
        impl $trait<Interval> for f64 {
            type Output = Interval;
            fn $method(self, other: Interval) -> Interval {
                Interval::new(self, self)
                    .unwrap_or(Interval::UNAVAILABLE)
                    .$method(other)
            }
        }
    };
}
scalar_operands!(Add, add);
scalar_operands!(Sub, sub);
scalar_operands!(Mul, mul);
scalar_operands!(Div, div);

/// Limits on the eigenvalues of one symmetric Hessian.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize)]
pub struct HessianBounds {
    /// Lower eigenvalue limit. Negative infinity means unavailable.
    pub lower: f64,
    /// Upper eigenvalue limit. Positive infinity means unavailable.
    pub upper: f64,
    /// True when all input intervals carry a guarantee and the finite limits
    /// follow by outward rounding. Estimates cannot certify convexity or pruning.
    pub bound_rigorous: bool,
}

const NO_CURVATURE: HessianBounds = HessianBounds {
    lower: f64::NEG_INFINITY,
    upper: f64::INFINITY,
    bound_rigorous: false,
};

/// Bound all eigenvalues of a symmetric interval Hessian by Gershgorin's theorem.
///
/// Each entry of the nonempty square matrix must enclose its second partial derivative
/// over the entire box. `dimension` specifies the expected row count, or `None` takes
/// the matrix size. Infinite endpoints or overflow give unavailable limits.
///
/// # Errors
///
/// Returns [`DesignOptError::InvalidInput`] for an inconsistent dimension or shape,
/// or when symmetric entries have no overlap.
pub fn hessian_eigenvalue_bounds(
    hessian: ArrayView2<'_, Interval>,
    dimension: Option<usize>,
) -> Result<HessianBounds> {
    let size = dimension.unwrap_or(hessian.nrows());
    if size == 0 || hessian.dim() != (size, size) {
        return Err(DesignOptError::InvalidInput(format!(
            "hessian must be a nonempty square matrix of dimension {size}"
        )));
    }
    if !hessian.iter().all(|value| value.finite()) {
        return Ok(NO_CURVATURE);
    }

    let mut lower = f64::INFINITY;
    let mut upper = f64::NEG_INFINITY;
    let mut bound_rigorous = true;
    for (i, row) in hessian.outer_iter().enumerate() {
        let mut low = row[i].lower;
        let mut high = row[i].upper;
        for (j, entry) in row.iter().enumerate() {
            bound_rigorous &= entry.bound_rigorous;
            if i == j {
                continue;
            }
            // Symmetry permits the intersection of the two supplied ranges.
            let mirror = hessian[(j, i)];
            let left = entry.lower.max(mirror.lower);
            let right = entry.upper.min(mirror.upper);
            if left > right {
                return Err(DesignOptError::InvalidInput(format!(
                    "symmetric hessian entries at ({i}, {j}) must overlap"
                )));
            }
            let radius = left.abs().max(right.abs());
            if radius > 0. {
                low = (low - radius).next_down();
                high = (high + radius).next_up();
            }
        }
        lower = lower.min(low);
        upper = upper.max(high);
    }
    if !lower.is_finite() || !upper.is_finite() {
        return Ok(NO_CURVATURE);
    }
    Ok(HessianBounds {
        lower,
        upper,
        bound_rigorous,
    })
}

/// Estimate Hessian eigenvalue ranges from finite differences at the box center.
///
/// The endpoint vectors define a finite box with at least one coordinate. The
/// callback receives one batch of design rows and returns one row per design.
/// A solver supplies its counted callbacks to charge these rows to its budget.
/// Fixed coordinates have zero Hessian rows and columns in the estimate.
///
/// The result has one estimate per output column. A nonfinite output makes its
/// estimate unavailable. An overflowing difference quotient can invalidate the
/// whole batch. No estimate is rigorous.
///
/// # Errors
///
/// Returns [`DesignOptError::InvalidInput`] for invalid bounds or response shapes,
/// or [`DesignOptError::Numerical`] for an unrepresentable stencil.
/// Callback errors propagate unchanged.
pub fn estimate_hessian_bounds(
    mut values: impl FnMut(ArrayView2<'_, f64>) -> Result<Array2<f64>>,
    lower: ArrayView1<'_, f64>,
    upper: ArrayView1<'_, f64>,
) -> Result<Vec<HessianBounds>> {
    if lower.is_empty()
        || lower.len() != upper.len()
        || lower
            .iter()
            .zip(&upper)
            .any(|(&a, &b)| !a.is_finite() || !b.is_finite() || a > b)
    {
        return Err(DesignOptError::InvalidInput(
            "lower and upper must be matching nonempty finite vectors with lower <= upper".into(),
        ));
    }
    let center = Array2::from_shape_fn((1, lower.len()), |(_, j)| {
        (lower[j] / 2. + upper[j] / 2.).clamp(lower[j], upper[j])
    });
    let plan = StencilDifferentiationPlan::new(
        center.view(),
        DerivativeOrder::Hessian,
        &StencilDifferentiationOptions {
            lower_bound: Some(lower.to_owned()),
            upper_bound: Some(upper.to_owned()),
            retain_evaluation_trace: false,
            ..Default::default()
        },
    )?;
    // A fully fixed box needs one row to determine the output width and validity.
    let fixed = lower == upper;
    let points = if fixed {
        &center
    } else {
        plan.evaluation_points()
    };
    let mut responses = values(points.view())?;
    if responses.nrows() != points.nrows() || responses.ncols() == 0 {
        return Err(DesignOptError::InvalidInput(
            "values must return one row per point and at least one column".into(),
        ));
    }
    let mut available = Vec::with_capacity(responses.ncols());
    for mut column in responses.columns_mut() {
        let valid = column.iter().all(|value| value.is_finite());
        available.push(valid);
        if !valid {
            // Isolate failed outputs while the stencil processes the remaining columns.
            column.fill(0.);
        }
    }
    if fixed {
        let zero = HessianBounds {
            lower: 0.,
            upper: 0.,
            bound_rigorous: false,
        };
        return Ok(available
            .into_iter()
            .map(|valid| if valid { zero } else { NO_CURVATURE })
            .collect());
    }
    let derivatives = match plan.from_function_values(responses.view()) {
        Err(DesignOptError::Numerical(_)) => return Ok(vec![NO_CURVATURE; responses.ncols()]),
        result => result?,
    };
    let matrices = derivatives.hessian.expect("the stencil requested Hessians");
    let mut results = Vec::with_capacity(responses.ncols());
    for (valid, matrix) in available
        .into_iter()
        .zip(matrices.index_axis(Axis(0), 0).outer_iter())
    {
        if !valid {
            results.push(NO_CURVATURE);
            continue;
        }
        let entries = matrix.mapv(|value| Interval {
            lower: value,
            upper: value,
            bound_rigorous: false,
        });
        results.push(hessian_eigenvalue_bounds(entries.view(), None)?);
    }
    Ok(results)
}
