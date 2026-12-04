//! Native sparse analysis of pin-jointed, linear elastic trusses.
//!
//! Coordinates, forces, and material properties use consistent engineering units.
//! Each design occupies one array row in the parametric models.
//! The tube models expose their section formulas and can add a local (thin-shell) buckling ratio.
//! The topology catalogues provide named truss geometries with the starts, design spaces, and
//! settings of the truss teaching studies.

#![doc = include_str!("../README.md")]
//!
//! ## Mechanical model and solve
//!
//! The model assumes small displacements, linear axial elasticity, and freely rotating joints.
//! Bars carry only axial force; they have no bending stiffness. The analysis (`analyze_truss_with_options`)
//! has these steps:
//!
//! 1. Compute bar lengths and unit directions. Reject lengths unresolved at endpoint precision.
//! 2. Form the free-coordinate compatibility matrix, which maps displacement to first-order bar extension.
//! 3. Normalize its columns and factor it with sparse QR (`Q R`). A small diagonal of `R` reveals a displacement
//!    column that depends on the others: a mechanism, which rejects the design.
//! 4. Assemble the free stiffness `K_ff` and the prescribed-motion load from the bar stiffness `E A / L`.
//! 5. Divide the equations by the square roots of the diagonal stiffness.
//! 6. Factor the scaled stiffness with sparse Cholesky (`L L^T`) and check its one-norm condition number.
//!    A scaled condition above `1/f64::EPSILON` rejects the design. One iterative-refinement step follows.
//! 7. Recover bar force, stress, strain, and support reactions.
//! 8. Check equilibrium of both the stiffness equations and the recovered bar forces.
//!
//! The backend is the sparse solver of [faer](https://docs.rs/faer/0.24.4/faer/). There is no dense fallback and
//! no stiffness regularization. Sparse storage does not guarantee small factor fill for every topology.
//!
//! Rank test. Each independent compatibility component uses its own tolerance `epsilon * max(rows, columns)`,
//! so unrelated bars do not change the rank decision of another component. Sparse QR uses a fill-reducing column
//! ordering, not numerical column pivoting, so near the roundoff threshold a rank decision can differ from the
//! pivoted dense QR of DesignOptPy.
//!
//! Equilibrium test. The componentwise backward error divides each residual by the magnitudes before bar-force
//! cancellation. A nearly zero-force bar therefore passes, but an unresolved equilibrium equation does not.
//!
//! Condition. The scaled condition decides the rank test: a zero applied load does not bypass it, and stiffness
//! contrasts that diagonal scaling removes can pass with a large unscaled condition. The unscaled condition is the
//! sensitivity signal `TrussResult::conditioning_estimate`. Its exact value needs one factor solve per free
//! coordinate; `ConditionMethod` documents the cheaper estimate and its tradeoff.
//!
//! Limits: no automatic unit conversion and no material nonlinearity. Derived area, stiffness, inertia, Euler
//! load, and responses must stay representable in double precision. This crate draws nothing; the truss figures
//! are in `designopt-plotting`.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod analysis;
mod models;
mod topologies;

pub use analysis::*;
pub use models::*;
pub use topologies::*;
