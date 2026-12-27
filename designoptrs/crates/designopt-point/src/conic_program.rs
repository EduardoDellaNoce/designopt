//! Linear objectives with equality and cone constraints.
//!
//! A [`ConicProgram`] partitions the slack vector `h - G x` into consecutive blocks.
//! Each block must lie in its own [`Cone`]. Together they form a product of convex cones,
//! so the line segment between feasible designs remains feasible.
//! The equalities use separate rows `A x = b`. A cone containing only zero has no
//! interior for an interior-point method to use.
//!
//! The smallest `t` at least as large as the Euclidean norm of `[3, 4]` is 5.
//! A second-order cone represents this constraint using the slack `[t, 3, 4]`.
//!
//! ```
//! use designopt_point::conic_program::{ConicProgram, SecondOrderCone};
//! use ndarray::{Array1, Array2, array};
//!
//! let program = ConicProgram::new(
//!     array![1.], Array2::zeros((0, 1)), Array1::zeros(0),
//!     array![[-1.], [0.], [0.]], array![0., 3., 4.],
//!     vec![SecondOrderCone::new(3)?.into()],
//! )?;
//! let slack = program.h() - program.g().dot(&array![5.]);
//! assert_eq!(slack, array![5., 3., 4.]);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::f64::consts::SQRT_2;

use designopt_core::{DesignOptError, Result};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

/// Each slack entry must be nonnegative.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NonnegativeCone {
    dimension: usize,
}

impl NonnegativeCone {
    /// Create a block with `dimension` slack entries.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for zero entries.
    pub fn new(dimension: usize) -> Result<Self> {
        if dimension == 0 {
            return Err(DesignOptError::InvalidInput(
                "dimension must be a positive integer.".into(),
            ));
        }
        Ok(Self { dimension })
    }

    /// Number of slack entries.
    pub fn dimension(&self) -> usize {
        self.dimension
    }
}

/// The first slack entry must equal or exceed the Euclidean norm of the others.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SecondOrderCone {
    dimension: usize,
}

impl SecondOrderCone {
    /// Create a block with `dimension` slack entries, including the first.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for fewer than two entries.
    pub fn new(dimension: usize) -> Result<Self> {
        if dimension < 2 {
            return Err(DesignOptError::InvalidInput(
                "dimension must be an integer of at least 2.".into(),
            ));
        }
        Ok(Self { dimension })
    }

    /// Number of slack entries.
    pub fn dimension(&self) -> usize {
        self.dimension
    }
}

/// The symmetric slack matrix must have only nonnegative eigenvalues.
///
/// Symmetric vectorization stores the upper triangle in row order.
/// Each off-diagonal entry occurs twice in the matrix, so [`Self::pack`] scales it by
/// the square root of two. The dot product of packed matrices X and Y then equals
/// `trace(X Y)` up to roundoff. The convention applies to both `h` and every column of `G`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PositiveSemidefiniteCone {
    order: usize,
}

impl PositiveSemidefiniteCone {
    /// Create a block for a square matrix with `order` rows.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for zero order or a matrix too large to index.
    pub fn new(order: usize) -> Result<Self> {
        if order == 0 {
            return Err(DesignOptError::InvalidInput(
                "order must be a positive integer.".into(),
            ));
        }
        if order
            .checked_mul(order)
            .is_none_or(|n| n > isize::MAX as usize / size_of::<f64>())
        {
            return Err(DesignOptError::InvalidInput(
                "order is too large for a dense square matrix.".into(),
            ));
        }
        Ok(Self { order })
    }

    /// Number of rows of the symmetric matrix.
    pub fn order(&self) -> usize {
        self.order
    }

    /// Number of packed slack entries in the upper triangle.
    pub fn dimension(&self) -> usize {
        self.order * (self.order + 1) / 2
    }

    /// Convert a symmetric coefficient matrix to packed slack coordinates.
    ///
    /// Coefficient matrices can have negative eigenvalues.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for the wrong shape, unequal triangles
    /// or nonfinite packed entries, including overflow during scaling.
    pub fn pack(&self, matrix: ArrayView2<'_, f64>) -> Result<Array1<f64>> {
        if matrix.dim() != (self.order, self.order) || matrix != matrix.t() {
            return Err(DesignOptError::InvalidInput(format!(
                "matrix must be symmetric with shape ({0}, {0}).",
                self.order
            )));
        }
        let mut packed = Vec::with_capacity(self.dimension());
        for i in 0..self.order {
            packed.push(matrix[(i, i)]);
            for j in i + 1..self.order {
                packed.push(matrix[(i, j)] * SQRT_2);
            }
        }
        if packed.iter().any(|entry| !entry.is_finite()) {
            return Err(DesignOptError::InvalidInput(
                "matrix must have finite packed entries.".into(),
            ));
        }
        Ok(Array1::from_vec(packed))
    }

    /// Recover the symmetric matrix from a packed slack vector.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for a wrong length or nonfinite entries.
    pub fn unpack(&self, vector: ArrayView1<'_, f64>) -> Result<Array2<f64>> {
        if vector.len() != self.dimension() || vector.iter().any(|entry| !entry.is_finite()) {
            return Err(DesignOptError::InvalidInput(format!(
                "vector must have {} finite entries.",
                self.dimension()
            )));
        }
        let mut matrix = Array2::zeros((self.order, self.order));
        let mut entry = 0;
        for i in 0..self.order {
            matrix[(i, i)] = vector[entry];
            entry += 1;
            for j in i + 1..self.order {
                let value = vector[entry] / SQRT_2;
                matrix[(i, j)] = value;
                matrix[(j, i)] = value;
                entry += 1;
            }
        }
        Ok(matrix)
    }
}

/// A constraint on one consecutive block of slack rows.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Cone {
    /// Componentwise lower bounds of zero.
    Nonnegative(NonnegativeCone),
    /// An upper bound on a Euclidean norm.
    SecondOrder(SecondOrderCone),
    /// A positive semidefinite matrix in packed coordinates.
    PositiveSemidefinite(PositiveSemidefiniteCone),
}

impl Cone {
    /// Number of slack entries consumed by this block.
    pub fn dimension(&self) -> usize {
        match self {
            Self::Nonnegative(cone) => cone.dimension(),
            Self::SecondOrder(cone) => cone.dimension(),
            Self::PositiveSemidefinite(cone) => cone.dimension(),
        }
    }
}

impl From<NonnegativeCone> for Cone {
    fn from(cone: NonnegativeCone) -> Self {
        Self::Nonnegative(cone)
    }
}

impl From<SecondOrderCone> for Cone {
    fn from(cone: SecondOrderCone) -> Self {
        Self::SecondOrder(cone)
    }
}

impl From<PositiveSemidefiniteCone> for Cone {
    fn from(cone: PositiveSemidefiniteCone) -> Self {
        Self::PositiveSemidefinite(cone)
    }
}

/// Minimize `cᵀ x` with `A x = b` and `h - G x` in a product of cones.
#[derive(Clone, Debug, PartialEq)]
pub struct ConicProgram {
    c: Array1<f64>,
    a: Array2<f64>,
    b: Array1<f64>,
    g: Array2<f64>,
    h: Array1<f64>,
    cones: Vec<Cone>,
}

impl ConicProgram {
    /// Own the finite coefficients and the ordered cone blocks.
    ///
    /// Each matrix has one column per entry of `c` and one row per right-hand side.
    /// Use zero rows for an absent constraint family. The cone dimensions sum to the row count of `G`.
    ///
    /// # Errors
    ///
    /// Returns [`DesignOptError::InvalidInput`] for empty `c`, nonfinite coefficients,
    /// incompatible shapes or a partition that does not cover the slack rows exactly.
    pub fn new(
        c: Array1<f64>,
        a: Array2<f64>,
        b: Array1<f64>,
        g: Array2<f64>,
        h: Array1<f64>,
        cones: Vec<Cone>,
    ) -> Result<Self> {
        for (name, values) in [
            ("c", c.view().into_dyn()),
            ("A", a.view().into_dyn()),
            ("b", b.view().into_dyn()),
            ("G", g.view().into_dyn()),
            ("h", h.view().into_dyn()),
        ] {
            if values.iter().any(|entry| !entry.is_finite()) {
                return Err(DesignOptError::InvalidInput(format!(
                    "{name} must contain only finite values."
                )));
            }
        }
        if c.is_empty() {
            return Err(DesignOptError::InvalidInput(
                "c must have at least one entry.".into(),
            ));
        }
        if a.dim() != (b.len(), c.len()) {
            return Err(DesignOptError::InvalidInput(
                "A must have one row per entry of b and one column per entry of c.".into(),
            ));
        }
        if g.dim() != (h.len(), c.len()) {
            return Err(DesignOptError::InvalidInput(
                "G must have one row per entry of h and one column per entry of c.".into(),
            ));
        }
        let rows = cones
            .iter()
            .try_fold(0usize, |n, cone| n.checked_add(cone.dimension()));
        if rows != Some(h.len()) {
            return Err(DesignOptError::InvalidInput(
                "The dimensions of cones must sum to the number of rows in G.".into(),
            ));
        }
        Ok(Self {
            c,
            a,
            b,
            g,
            h,
            cones,
        })
    }

    /// Finite linear objective coefficients in variable order.
    pub fn c(&self) -> &Array1<f64> {
        &self.c
    }

    /// Equality matrix A.
    pub fn a(&self) -> &Array2<f64> {
        &self.a
    }

    /// Equality right-hand sides b.
    pub fn b(&self) -> &Array1<f64> {
        &self.b
    }

    /// Cone coefficient matrix G.
    pub fn g(&self) -> &Array2<f64> {
        &self.g
    }

    /// Cone right-hand sides h.
    pub fn h(&self) -> &Array1<f64> {
        &self.h
    }

    /// Slack blocks in row order.
    pub fn cones(&self) -> &[Cone] {
        &self.cones
    }
}
