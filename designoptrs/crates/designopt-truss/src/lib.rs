//! Native sparse analysis of pin-jointed, linear elastic trusses.

#![doc = include_str!("../README.md")]
//!
//! ## Mechanical model and solve
//!
//! The model assumes small displacements, linear axial elasticity, and freely rotating joints.
//! Bars carry only axial force; they have no bending stiffness. [`analyze_truss_with_options`] has these
//! steps:
//!
//! 1. Compute bar lengths and unit directions. Reject lengths unresolved at endpoint precision.
//! 2. Form the free-coordinate compatibility matrix, which maps displacement to first-order bar extension.
//! 3. Normalize its columns and factor it with sparse QR (`Q R`). A small diagonal of `R` reveals a displacement
//!    column that depends on the others: a mechanism, which rejects the design.
//! 4. Assemble the free stiffness `K_ff` and the prescribed-motion load from the bar stiffness `E A / L`.
//! 5. Divide the equations by the square roots of the diagonal stiffness (diagonal scaling).
//! 6. Factor the scaled stiffness with sparse Cholesky (`L L^T`) and compute its one-norm condition number.
//!    A condition so large that rounding can decide the response rejects the design.
//!    One iterative-refinement step follows.
//! 7. Recover bar force, stress, strain, and support reactions.
//! 8. Check equilibrium of both the stiffness equations and the recovered bar forces.
//!
//! The backend is the sparse solver of [faer](https://docs.rs/faer/0.24.4/faer/). There is no dense fallback and
//! no stiffness regularization. Sparse storage does not guarantee small factor fill for every topology.
//! A [`TrussGeometry`] prepared with a support mask keeps steps 1 to 3 and the sparse pattern of step 4, so
//! that designs with the same geometry and supports repeat only the numerical work.
//!
//! Rank test. Each independent compatibility component uses its own tolerance `epsilon * max(rows, columns)`,
//! so unrelated bars do not change the rank decision of another component. Sparse QR uses a fill-reducing column
//! ordering, not numerical column pivoting, so near the roundoff threshold a rank decision can differ from that
//! of a column-pivoted dense QR.
//!
//! Equilibrium test. The componentwise backward error divides each residual by the magnitudes before bar-force
//! cancellation. A nearly zero-force bar therefore passes, but an unresolved equilibrium equation does not.
//!
//! Condition. The scaled condition decides the rank test: a zero applied load does not bypass it, and stiffness
//! contrasts that diagonal scaling removes can pass with a large unscaled condition. The unscaled condition is the
//! sensitivity signal [`TrussResult::conditioning_estimate`]. Its exact value needs one factor solve per free
//! coordinate; [`ConditionMethod`] describes the cheaper estimate and its tradeoff.
//!
//! Limits: no automatic unit conversion and no material nonlinearity. Derived area, stiffness, inertia, Euler
//! load, and responses must stay representable in double precision. This crate draws nothing; the truss figures
//! are in `designopt-plotting`.
//!
//! ## Parametric models
//!
//! A [`TrussApplicationDefinition`] holds the shared geometry, supports, and loads. An evaluator turns each
//! design row into performance measures and physical feasibility deficits. A movable coordinate is a node
//! coordinate that a design chooses; the definition holds NaN there, and [`movable_node_positions`] states the
//! fill order. [`tube_section_properties`] gives the tube section formulas, and
//! [`evaluate_truss_bar_properties_movable_nodes_with_options`] explains the local (thin-shell) buckling ratio.
//! [`TrussMappingResult`] states the meaning of a rejected row.
//!
//! ## Topology catalogues
//!
//! A truss topology is the layout of a truss: the node positions, the bars that connect the nodes (the
//! connectivity), the supports, and the loads. In the catalogues, a support fixes a node coordinate at zero.
//! "Planar" topologies have two coordinates per node and "spatial" topologies three. The number before `-bar`
//! in a name counts the bars. The number before `-coordinate` counts the movable coordinates, which are the
//! design variables of a movable-node study.
//!
//! - [`truss_topology`] returns one of the library topologies ([`TrussTopologyName::ALL`]): the base geometry,
//!   the start of the movable coordinates, their design space, and figure suggestions.
//! - [`bar_property_truss_study`] returns a fixed-node topology with the settings of the bar-property teaching
//!   study. Its design variables are the cross-section and the material of each bar.
//! - [`movable_node_truss_study`] returns a movable-node topology with the bar properties, the units, two design
//!   spaces, and the settings of the movable-node teaching studies.
//!
//! The catalogue values are teaching benchmarks, not optimized designs. Every entry is rigid at its start, and
//! every start lies inside its design spaces. The study settings are plain values, because this crate does not
//! depend on `designopt-sso`, the solution space optimization (SSO) crate.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod analysis;
mod models;
mod topologies;

pub use analysis::*;
pub use models::*;
pub use topologies::*;
