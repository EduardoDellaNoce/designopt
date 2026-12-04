//! Design bounds of the point solvers.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, ArrayView1};

/// Ordered design bounds for point optimization, with optional infinite endpoints.
///
/// A lower endpoint may be negative infinity and an upper endpoint may be positive infinity.
/// Equal finite endpoints fix a coordinate. The designs that a solver sends to an objective are
/// always finite. A sampling method needs finite widths instead: use [`PointBounds::finite_box`]
/// to get a [`DesignBox`].
#[derive(Debug, Clone, serde::Serialize)]
pub struct PointBounds {
    lower: Array1<f64>,
    upper: Array1<f64>,
}

impl PointBounds {
    /// Check and own the lower and upper endpoint vectors.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] when the vectors are empty or differ in length,
    /// when an endpoint is NaN, when a lower endpoint is positive infinity, when an upper
    /// endpoint is negative infinity, or when a lower endpoint is greater than its upper endpoint.
    pub fn new(lower: Array1<f64>, upper: Array1<f64>) -> Result<Self> {
        if lower.is_empty() || lower.len() != upper.len() {
            return Err(DesignOptError::InvalidInput(
                "point bounds require matching nonempty endpoint vectors".into(),
            ));
        }
        if lower.iter().zip(&upper).any(|(&lo, &hi)| {
            lo.is_nan() || hi.is_nan() || lo == f64::INFINITY || hi == f64::NEG_INFINITY || lo > hi
        }) {
            return Err(DesignOptError::InvalidInput(
                "point bounds must be ordered with only outward infinities".into(),
            ));
        }
        Ok(Self { lower, upper })
    }

    /// Return bounds from negative to positive infinity on each of `dimension` coordinates.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] when `dimension` is zero.
    pub fn unbounded(dimension: usize) -> Result<Self> {
        Self::new(
            Array1::from_elem(dimension, f64::NEG_INFINITY),
            Array1::from_elem(dimension, f64::INFINITY),
        )
    }

    /// Borrow one lower endpoint per coordinate. Negative infinity means no lower face.
    pub fn lower(&self) -> &Array1<f64> {
        &self.lower
    }

    /// Borrow one upper endpoint per coordinate. Positive infinity means no upper face.
    pub fn upper(&self) -> &Array1<f64> {
        &self.upper
    }

    /// Return the number of coordinates (at least one).
    pub fn dimension(&self) -> usize {
        self.lower.len()
    }

    /// Return the nonnegative width `upper - lower` of each coordinate.
    ///
    /// An unbounded or overflowing width is positive infinity.
    pub fn lengths(&self) -> Array1<f64> {
        &self.upper - &self.lower
    }

    /// Return whether `point` is finite and lies inside the closed bounds.
    ///
    /// A wrong coordinate count, a NaN, or an infinite coordinate gives `false`.
    pub fn contains(&self, point: ArrayView1<'_, f64>) -> bool {
        point.len() == self.dimension()
            && point.iter().enumerate().all(|(index, value)| {
                value.is_finite() && *value >= self.lower[index] && *value <= self.upper[index]
            })
    }

    /// Project `point` onto the closed bounds and return the finite projected point.
    ///
    /// An infinite coordinate projects onto a finite face when that face exists.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for a wrong coordinate count or a NaN, and
    /// [`DesignOptError::Numerical`] when a projected coordinate stays infinite.
    pub fn clip(&self, point: ArrayView1<'_, f64>) -> Result<Array1<f64>> {
        if point.len() != self.dimension() || point.iter().any(|value| value.is_nan()) {
            return Err(DesignOptError::InvalidInput(
                "point projection requires matching coordinates without NaN".into(),
            ));
        }
        let projected = Array1::from_iter(
            point
                .iter()
                .enumerate()
                .map(|(index, value)| value.clamp(self.lower[index], self.upper[index])),
        );
        if projected.iter().any(|value| !value.is_finite()) {
            return Err(DesignOptError::Numerical(
                "point projection did not produce finite design coordinates".into(),
            ));
        }
        Ok(projected)
    }

    /// Copy these bounds into a finite sampling box. Fixed coordinates stay fixed.
    ///
    /// # Errors
    ///
    /// Returns the [`DesignBox::new`] error when an endpoint is infinite.
    pub fn finite_box(&self) -> Result<DesignBox> {
        DesignBox::new(self.lower.clone(), self.upper.clone())
    }

    /// Return the largest step `t >= 0` such that `point + t * direction` stays inside the bounds.
    ///
    /// Each moving coordinate limits `t` at the face it moves toward. A ray that meets no finite
    /// face gives positive infinity. A face difference that overflows is computed from the face,
    /// the point, and the direction divided by a common scale.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] when `point` is not contained (see
    /// [`PointBounds::contains`]), or when `direction` has a wrong length or a nonfinite entry.
    pub fn maximum_step(
        &self,
        point: ArrayView1<'_, f64>,
        direction: ArrayView1<'_, f64>,
    ) -> Result<f64> {
        if !self.contains(point)
            || direction.len() != self.dimension()
            || direction.iter().any(|value| !value.is_finite())
        {
            return Err(DesignOptError::InvalidInput(
                "maximum step requires a contained finite point and matching finite direction"
                    .into(),
            ));
        }
        let mut maximum = f64::INFINITY;
        for index in 0..self.dimension() {
            let delta = direction[index];
            if delta == 0.0 {
                continue;
            }
            let face = if delta > 0.0 {
                self.upper[index]
            } else {
                self.lower[index]
            };
            if !face.is_finite() {
                continue;
            }
            let difference = face - point[index];
            let step = if difference.is_finite() {
                difference / delta
            } else {
                let scale = face.abs().max(point[index].abs());
                (face / scale - point[index] / scale) / (delta / scale)
            };
            maximum = maximum.min(step.max(0.0));
        }
        Ok(maximum)
    }
}

impl From<&DesignBox> for PointBounds {
    /// Copy the endpoints of a checked finite box.
    fn from(bounds: &DesignBox) -> Self {
        Self {
            lower: bounds.lower().clone(),
            upper: bounds.upper().clone(),
        }
    }
}

impl From<DesignBox> for PointBounds {
    /// Convert an owned checked finite box.
    fn from(bounds: DesignBox) -> Self {
        Self::from(&bounds)
    }
}
