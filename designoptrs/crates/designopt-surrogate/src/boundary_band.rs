//! Boundary-band selection of training designs: [`select_boundary_band`].

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, ArrayView2};

/// Band and minimum size of a boundary-band selection.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct BoundaryBandOptions {
    /// Largest absolute deficit of a design inside the band (inclusive), finite and positive. Default: `0.1`.
    ///
    /// A wide band admits designs far from the limits again.
    pub band: f64,
    /// Smallest number of selected designs, at least 1. Below it, the selection widens to the designs nearest
    /// to a limit. Default: `20`.
    ///
    /// Choose at least the number of model coefficients. A quadratic in three variables has 10 coefficients,
    /// so 20 designs give twice as many observations as coefficients.
    pub minimum_count: usize,
}

impl Default for BoundaryBandOptions {
    /// Return the defaults that the field docs state.
    fn default() -> Self {
        Self {
            band: 0.1,
            minimum_count: 20,
        }
    }
}

impl BoundaryBandOptions {
    /// Check the band and the minimum count.
    ///
    /// # Errors
    ///
    /// [`DesignOptError::InvalidInput`] if `band` is not finite and positive, or if `minimum_count = 0`.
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

/// Record of which training designs a boundary-band refit uses, and why.
///
/// Arrays have one entry per training design, in the row order of the deficits.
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
    /// only for zero designs. It can exceed `band` only when the selection is widened.
    pub largest_deficit: Option<f64>,
    /// True when fewer than `minimum_count` designs lie in the band, so the selection holds the
    /// `min(minimum_count, n)` designs nearest to a limit instead.
    pub is_widened: bool,
}

/// Select the training designs near a requirement limit for a boundary-band refit (a local fit).
///
/// A surrogate fitted by least squares gives every training design the same weight, also the designs far from
/// every limit. A predicted label depends only on the predicted boundaries, where the prediction crosses a limit.
/// A model that cannot follow the response everywhere can still place its boundaries correctly, but a fit to all
/// designs trades boundary accuracy for small residuals far from the limits. A least-squares refit on the selected
/// designs is a weighted least-squares fit with weight one on the selected designs and zero on the others, a
/// *local fit*. It spends
/// the shape of the model on the region that decides the labels. The minimum count keeps the refit well
/// determined: with too few designs, a least-squares fit can pass through every design, and its shape between
/// them is arbitrary.
///
/// `deficits` holds one row per evaluated training design and `m >= 1` requirement columns, for example from
/// `designopt_core::measure_to_deficit`. A deficit is a signed, normalized requirement margin: for
/// `L <= y <= U` with normalization factor `s`, it is `max((L - y) / s, (y - U) / s)`. A design is good exactly
/// when its largest deficit is at most zero. The absolute deficit of a row, `|max_j d_ij|`, is therefore the
/// normalized distance of the design from the label change in its worst-case requirement. Any finite magnitude is
/// valid, and every step is exact.
///
/// The function selects every row with an absolute deficit at most `band`. When fewer than `minimum_count` rows
/// lie in the band, it selects the `min(minimum_count, n)` rows with the smallest absolute deficits instead
/// (a stable sort, so a tie keeps the row order); the band rows are among them. A `(0, m)` matrix is valid and
/// gives an empty selection with `is_widened = true`.
///
/// # Errors
///
/// [`DesignOptError::InvalidInput`], in this order: the errors of [`BoundaryBandOptions::validate`]; `deficits`
/// has no column; a deficit is NaN or infinite. An infinite deficit marks a rejected design or a design without
/// an active requirement. It has no distance from a limit, so it is an input error.
///
/// # Examples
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
