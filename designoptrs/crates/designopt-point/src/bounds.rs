//! Point-solver bounds permit finite intervals and outward infinite rays.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignBox, DesignOptError, Result};
use ndarray::{Array1, ArrayView1};

/// Own ordered design bounds for point optimization.
///
/// Lower endpoints may be negative infinity. Upper endpoints may be positive infinity.
/// Designs passed to an objective remain finite. This differs from a finite sampling box.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PointBounds {
    lower: Array1<f64>,
    upper: Array1<f64>,
}

impl PointBounds {
    /// Validate matching nonempty ordered endpoint vectors and own the checked point domain.
    /// Reject NaN, positive-infinite lower bounds, and negative-infinite upper bounds.
    /// Equal finite endpoints fix a coordinate. Return an input error for invalid bounds.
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

    /// Return an unrestricted domain with a positive coordinate count `dimension`.
    /// Each coordinate has endpoints negative and positive infinity. Zero dimensions reject.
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

    /// Return the positive number of coordinates in this domain.
    pub fn dimension(&self) -> usize {
        self.lower.len()
    }

    /// Return nonnegative endpoint differences. Unbounded or overflowing widths are positive infinity.
    /// Widths describe geometry; algorithms needing finite sampling widths must use `finite_box`.
    pub fn lengths(&self) -> Array1<f64> {
        &self.upper - &self.lower
    }

    /// Return whether one matching finite point lies inside every inclusive face.
    /// A wrong coordinate count, NaN, or infinite design value returns false.
    pub fn contains(&self, point: ArrayView1<'_, f64>) -> bool {
        point.len() == self.dimension()
            && point.iter().enumerate().all(|(index, value)| {
                value.is_finite() && *value >= self.lower[index] && *value <= self.upper[index]
            })
    }

    /// Project one matching vector onto the closed domain and return a finite owned point.
    /// Infinite trial values may project onto finite faces. NaN or an unbounded infinite result rejects.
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

    /// Convert this domain into a finite sampling box, or reject an unbounded endpoint.
    /// Fixed coordinates remain valid. The finite core `DesignBox` contract remains unchanged.
    pub fn finite_box(&self) -> Result<DesignBox> {
        DesignBox::new(self.lower.clone(), self.upper.clone())
    }

    /// Return the largest nonnegative step from a contained point along a finite direction.
    /// Both vectors must match the coordinate count. An unrestricted ray returns positive infinity.
    /// Each moving coordinate limits the step at its facing bound. Scale overflowing differences first.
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
    /// Copy an already checked finite sampling box into the broader point-solver domain.
    fn from(bounds: &DesignBox) -> Self {
        Self {
            lower: bounds.lower().clone(),
            upper: bounds.upper().clone(),
        }
    }
}

impl From<DesignBox> for PointBounds {
    /// Convert an owned checked finite box. Both types retain their distinct numerical domains.
    fn from(bounds: DesignBox) -> Self {
        Self::from(&bounds)
    }
}
