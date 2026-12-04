//! Quadrotor physical responses, empirical component costs, and component catalogue boundaries.
//! The UAV lessons of this crate use them.
//!
//! A design row holds 13 component properties in source units: motor (rpm/V, A, g), frame (inch, g),
//! electronic speed controller (A, g), battery (mAh, A, g), and propeller (inch, inch, g).
//! [`quadrotor_uav_model`] returns five performance responses, five catalogue scores, and hover labels.
//! [`drone_individual_design_model`] adds five fleet component costs in front of the responses.
//! [`QuadrotorModel`] binds the inputs once and reuses the catalogue scores of repeated component blocks.
//!
//! Physics. The model converts to metre, kilogram, and second units. The current per motor is the
//! smallest of the motor rating, the controller rating, and one quarter of the battery discharge
//! current. Torque balance gives the propeller speed `n_torque = sqrt(Q/(Cq*rho*D^5))` at maximum
//! motor torque `Q`, with air density `rho = 1.225 kg/m^3`. A turning motor also generates a voltage
//! (back electromotive force) that equals the supply voltage at its no-load speed `Kv*V/60`, so the
//! accepted speed is the smaller of the two.
//! This bound prevents overstated thrust for low speed constants; winding resistance is not modeled.
//! Thrust is `4*Ct*rho*n^2*D^4`, with the empirical pitch fits `Ct = 0.04+0.03*q`, `Cq = 0.005+0.008*q`,
//! and `q = (pitch_inches-1)/7`. When thrust supports the weight, the remaining horizontal force balances
//! quadratic drag (coefficient 1.1) on an empirical frame area fitted in inches. Hover time is battery
//! energy (charge times voltage) divided by the ideal momentum-theory hover power
//! `W^1.5/sqrt(2*rho*disc_area)`. The model omits motor losses, voltage sag, detailed aerodynamics,
//! and flight control, so hover time is an ideal, conditional estimate ([`QuadrotorResult`]).
//!
//! Catalogue membership. Each component must lie inside the convex hull of tabulated products, given
//! as inward facet inequalities ([`CatalogueHull`]). The score of a design is the largest outward
//! projection `-(query-facet_point).inward_normal` minus an allowance, so a nonpositive score is inside.
//! Normals keep their stored scale, so a score is not a Euclidean distance. The default allowance
//! ([`CatalogueTolerance::LocalRoundoff`]) is a few floating-point spacings of the local projection
//! scale, so rounding cannot move a design that lies on a facet to the outside. Every evaluation
//! needs all five hulls: the bundled catalogue ([`bundled_quadrotor_catalogues`]), a caller folder
//! ([`load_quadrotor_catalogues`]), or caller facets. No missing boundary is inferred, because an
//! invented boundary would report a membership that no catalogue supports. Membership does not prove
//! that a component is sold or manufacturable.
//!
//! ```rust
//! use designopt_examples::applications::{
//!     QuadrotorConfig, bundled_quadrotor_catalogues, quadrotor_uav_model, reference_quadrotor_design,
//! };
//! let catalogues = bundled_quadrotor_catalogues()?;
//! let config = QuadrotorConfig::new(100.0)?;
//! let result = quadrotor_uav_model(reference_quadrotor_design().view(), &config, &catalogues)?;
//! assert_eq!(result.performance().ncols(), 5);
//! assert_eq!(result.physical_feasibility().ncols(), 5);
//! # Ok::<(), designopt_core::DesignOptError>(())
//! ```

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

mod catalogue;
mod catalogue_io;
mod quadrotor;

pub use catalogue::*;
pub use catalogue_io::*;
pub use quadrotor::*;
