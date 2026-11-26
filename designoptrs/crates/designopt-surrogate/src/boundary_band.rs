//! Select the training designs that lie near a requirement limit for a boundary-band refit.
//!
//! Behavior: [`select_boundary_band`] receives the requirement deficits of evaluated training designs.
//! A deficit is the signed, normalized requirement margin of `designopt_core::measure_to_deficit`; a deficit
//! at or below zero satisfies the requirement. The function selects every design whose absolute deficit is
//! at most a band. When fewer than a minimum number of designs lie in the band, it widens the selection to
//! the designs nearest to a limit. It returns the selection as a [`BoundaryBandSelection`] record, so a
//! caller can inspect which designs a refit uses and why. DesignOptPy has the same function and record.
//!
//! Theory: a surrogate fitted by least squares gives every training design the same weight, also the designs
//! far from every limit. A predicted label depends only on the predicted boundaries, where the prediction
//! crosses a limit. A model that cannot follow the response everywhere can still place its predicted
//! boundaries correctly, but a fit to all designs trades boundary accuracy for small residuals far from the
//! limits. A refit on the designs near a limit is a weighted least-squares fit with weight one inside the band
//! and zero outside it. This is called a *local fit*: it spends the shape of the model on the region that
//! decides the labels. The minimum count keeps the refit well determined: with too few designs a
//! least-squares fit can pass through every design, and its shape between them is arbitrary.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView2};

/// Band and minimum size of a boundary-band selection.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct BoundaryBandOptions {
    /// Largest absolute deficit of a design inside the band (inclusive). Finite and positive. Default 0.1.
    pub band: f64,
    /// Smallest number of selected designs. Below it, the selection widens to the designs nearest to a limit.
    /// Positive. Default 20.
    pub minimum_count: usize,
}

impl Default for BoundaryBandOptions {
    /// Band 0.1 and at least 20 designs, as the hollow-sphere lesson uses: a quadratic in three variables has
    /// 10 coefficients, so 20 designs give twice as many observations as coefficients.
    fn default() -> Self {
        Self {
            band: 0.1,
            minimum_count: 20,
        }
    }
}

impl BoundaryBandOptions {
    /// Check the band and the minimum count before any work.
    ///
    /// Output: `Ok(())` for a finite positive band and a positive minimum count.
    /// Errors (`InvalidInput`, the DesignOptPy texts): `"band must be positive and finite"`, and
    /// `"minimum_count must be a positive integer; received 0"`. A `usize` cannot be fractional, so the
    /// DesignOptPy type error of a fractional count has no counterpart here.
    pub fn validate(&self) -> Result<()> {
        if !self.band.is_finite() || self.band <= 0.0 {
            return Err(DesignOptError::InvalidInput(
                "band must be positive and finite".into(),
            ));
        }
        if self.minimum_count == 0 {
            return Err(DesignOptError::InvalidInput(format!(
                "minimum_count must be a positive integer; received {}",
                self.minimum_count
            )));
        }
        Ok(())
    }
}

/// Record which training designs a boundary-band refit selects, and why.
///
/// [`select_boundary_band`] returns this record. Arrays have one entry per training design, in the row order
/// of the deficits. DesignOptPy `BoundaryBandSelection` has the same fields.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct BoundaryBandSelection {
    /// Requested band: the largest absolute deficit of a design inside the band.
    pub band: f64,
    /// Requested smallest number of selected designs.
    pub minimum_count: usize,
    /// Absolute value of the largest deficit of each design, in `[0, +inf)`. For one requirement column it is
    /// `|deficit|`.
    pub absolute_deficit: Array1<f64>,
    /// True for each design that the refit uses.
    pub is_selected: Array1<bool>,
    /// Number of true entries of `is_selected`, in `[0, n]`.
    pub design_count: usize,
    /// Largest absolute deficit among the selected designs. `None` when no design is selected, which happens
    /// only for zero designs. It exceeds `band` only when the selection is widened (a necessary condition, not a
    /// sufficient one): with fewer designs than `minimum_count`, every design is selected, and the value exceeds
    /// `band` only when a design lies outside the band.
    pub largest_deficit: Option<f64>,
    /// True when fewer than `minimum_count` designs lie in the band, so the selection holds the
    /// `min(minimum_count, n)` designs nearest to a limit instead.
    pub is_widened: bool,
}

/// Select the designs whose absolute deficit lies in a band, widened to a minimum count.
///
/// Inputs: `deficits`, the finite deficits of the evaluated training designs, one row per design and
/// `m >= 1` requirement columns (pass the deficits of the finite training rows of the model, for example from
/// `designopt_core::measure_to_deficit`); `options`, the band and the minimum count.
///
/// Output: the [`BoundaryBandSelection`]. The function computes the absolute deficit of each row,
/// `|max_j d_ij|`: the absolute value of the largest deficit of the row. It selects every row with an absolute
/// deficit at most `band` (an inclusive band). When fewer than `minimum_count` rows lie in the band, it widens
/// the selection: it sorts the absolute deficits in ascending order with a stable sort, so equal values keep
/// their row order, and selects the first `min(minimum_count, n)` rows of that order. The band rows are among
/// these rows, because every band value is at most every other value. With fewer rows than `minimum_count`,
/// every row is selected. `largest_deficit` is `None` without a selected row.
///
/// Absolute deficit: for the requirement `L <= y <= U` with the normalization factor `s`, the deficit is
/// `max((L - y) / s, (y - U) / s)`, so its absolute value is `min(|y - L|, |y - U|) / s` inside the limits:
/// the distance from the nearest limit, divided by the normalization factor. Outside the limits it is the
/// normalized violation.
///
/// Several requirements: a design is good exactly when its largest deficit is at most zero. The absolute value
/// of the largest deficit is therefore the normalized distance of the design from its predicted label change in
/// the worst-case requirement. This rule gives `|d_i|` for one column.
///
/// Zero rows: a `(0, m)` matrix with `m >= 1` is valid. The result has an empty mask, `design_count = 0`,
/// `largest_deficit = None`, and `is_widened = true`, because zero designs are fewer than the minimum.
///
/// Numeric domain: finite `f64` deficits of any magnitude. The absolute value, the row maximum, the stable sort,
/// and the maximum are exact operations, so the outputs are exact functions of the inputs.
///
/// Errors (`InvalidInput`, the DesignOptPy texts), in this order: the errors of
/// [`BoundaryBandOptions::validate`]; `"deficits must have at least one requirement column"`; and
/// `"deficits must be finite"` for NaN or a signed infinity. A signed infinite deficit marks a rejected design or
/// a design without an active requirement; it has no distance from a limit, so it is an input error, not a
/// ranked value.
///
/// Theory: a least-squares refit on the selected designs is a weighted fit with weight one inside the band and
/// zero outside it, a *local fit*. It moves the predicted boundaries toward the true limits when the model class
/// cannot follow the response far from them. A wide band admits far designs again.
///
/// ```
/// use designopt_surrogate::{BoundaryBandOptions, select_boundary_band};
/// use ndarray::array;
///
/// let deficits = array![[-0.05], [0.2], [-0.08], [0.1], [-0.4]];
/// let options = BoundaryBandOptions { band: 0.1, minimum_count: 2 };
/// let selection = select_boundary_band(deficits.view(), &options)?;
/// assert_eq!(selection.is_selected.to_vec(), [true, false, true, true, false]);
/// assert_eq!((selection.design_count, selection.largest_deficit), (3, Some(0.1)));
/// assert!(!selection.is_widened);
/// # Ok::<(), designopt_surrogate::DesignOptError>(())
/// ```
pub fn select_boundary_band(
    deficits: ArrayView2<'_, f64>,
    options: &BoundaryBandOptions,
) -> Result<BoundaryBandSelection> {
    options.validate()?;
    if deficits.ncols() == 0 {
        return Err(DesignOptError::InvalidInput(
            "deficits must have at least one requirement column".into(),
        ));
    }
    if !deficits.iter().all(|value| value.is_finite()) {
        return Err(DesignOptError::InvalidInput(
            "deficits must be finite".into(),
        ));
    }
    let rows = deficits.nrows();

    // Step 1: the absolute value of the largest deficit of each row. For one requirement column it is the
    // normalized distance of the design from its nearest limit. `abs` maps -0.0 to +0.0, so the sort below
    // never sees a negative zero.
    let absolute_deficit: Array1<f64> = deficits
        .rows()
        .into_iter()
        .map(|row| row.iter().copied().fold(f64::NEG_INFINITY, f64::max).abs())
        .collect();
    // Step 2: the inclusive band.
    let mut is_selected = absolute_deficit.mapv(|value| value <= options.band);
    // Step 3: too few designs in the band widen the selection to the designs nearest to a limit. `sort_by` is
    // stable, so equal values keep their row order, and the band designs are among the first rows of the order.
    let is_widened =
        is_selected.iter().filter(|&&selected| selected).count() < options.minimum_count;
    if is_widened {
        let mut order: Vec<usize> = (0..rows).collect();
        order.sort_by(|&a, &b| absolute_deficit[a].total_cmp(&absolute_deficit[b]));
        for &row in order.iter().take(options.minimum_count.min(rows)) {
            is_selected[row] = true;
        }
    }
    let design_count = is_selected.iter().filter(|&&selected| selected).count();
    let largest_deficit = absolute_deficit
        .iter()
        .zip(&is_selected)
        .filter(|(_, selected)| **selected)
        .map(|(&value, _)| value)
        .reduce(f64::max);
    Ok(BoundaryBandSelection {
        band: options.band,
        minimum_count: options.minimum_count,
        absolute_deficit,
        is_selected,
        design_count,
        largest_deficit,
        is_widened,
    })
}
