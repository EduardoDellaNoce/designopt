//! Optimize the position of one free truss node for displacement, mass, and a combined score.
//! From `designoptrs`: `cargo run -p designopt-examples --bin truss_movable_nodes`.
//!
//! A two-bar planar truss has fixed supports at `(0, 0)` and `(0, 1)`. A free node carries a 1000 N downward load.
//! The design variables are the two coordinates of the free node, in metres. They enter the model as NaN placeholders.
//! The axial truss model returns the load-direction displacement, the mass, and the bar stresses for each design row.
//! Three separate Nelder-Mead searches minimize the displacement, the mass, and their sum. Each term is divided by its start value.
//! The model assumes pin joints, linear elasticity, axial action, and small displacements.
//! In this topology a node closer to the supports gives shorter bars. Shorter bars are both stiffer and lighter.
//! All three searches therefore end at the lower bound of the horizontal coordinate. The bounds decide the result.
//! A topology with bars that load each other differently can give conflicting objectives. The method stays the same.
//! The searches find designs inside the coordinate bounds. They do not prove a global optimum.
//!
//! A plain run records its console lines in a new run folder below `RESULTS`. Add `--no-save` to write no file.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::{DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_point::PointBounds;
use designopt_point::nelder_mead::{NelderMeadOptions, nelder_mead};
use designopt_truss::{
    MovableNodeProperties, TrussApplicationDefinition, evaluate_movable_node_truss,
};
use ndarray::{Array2, ArrayView1, array};

/// Return displacement `[m]` and mass `[kg]` of the truss with the free node at `point`.
/// Steel bars of area `1e-4 m^2` have Young's modulus `210e9 Pa` and density `7850 kg/m^3`.
/// A geometry that the model rejects returns positive infinity, which a search treats as a bad design.
fn displacement_and_mass(
    definition: &TrussApplicationDefinition,
    properties: &MovableNodeProperties,
    point: ArrayView1<'_, f64>,
) -> Result<(f64, f64)> {
    let design = point.to_owned().insert_axis(ndarray::Axis(0));
    let response = evaluate_movable_node_truss(design.view(), definition, properties)
        .map_err(|error| DesignOptError::Evaluation(error.to_string()))?;
    Ok((response.performance[(0, 0)], response.performance[(0, 1)]))
}

/// Run the three searches and print the designs and their measures.
fn main() -> Result<()> {
    let out = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: false,
        },
    )?
    .start()?;
    let positions = array![[0.0, 0.0], [0.0, 1.0], [f64::NAN, f64::NAN]];
    let supports = array![[0.0, 0.0], [0.0, 0.0], [f64::NAN, f64::NAN]];
    let forces = array![[0.0, 0.0], [0.0, 0.0], [0.0, -1000.0]];
    let connectivity = Array2::from_shape_vec((2, 2), vec![0, 2, 1, 2]).expect("two bars");
    let definition = TrussApplicationDefinition::new(positions, supports, forces, connectivity)
        .map_err(|error| DesignOptError::InvalidInput(error.to_string()))?;
    let mut properties = MovableNodeProperties::new(1e-4, 210e9);
    properties.density = Some(7850.0.into());

    let bounds = PointBounds::new(array![0.3, 0.1], array![2.0, 1.5])?;
    let start = array![1.0, 0.5];
    let (start_displacement, start_mass) =
        displacement_and_mass(&definition, &properties, start.view())?;
    say!(
        out,
        "Start {start}: displacement {start_displacement:.4e} m, mass {start_mass:.4} kg"
    );

    // The three objectives share the model. Each weights the displacement and the mass,
    // both divided by their start values. The combined score gives the start design the value two.
    let objectives = [
        ("Minimum displacement", [1.0, 0.0]),
        ("Minimum mass", [0.0, 1.0]),
        ("Combined score", [1.0, 1.0]),
    ];
    for (name, weights) in objectives {
        let mut objective = |point: ArrayView1<'_, f64>| {
            let (d, m) = displacement_and_mass(&definition, &properties, point)?;
            Ok(weights[0] * d / start_displacement + weights[1] * m / start_mass)
        };
        let result = nelder_mead(
            &mut objective,
            start.view(),
            &bounds,
            None,
            &NelderMeadOptions::default(),
            None,
        )?;
        let (d, m) = displacement_and_mass(&definition, &properties, result.point.view())?;
        say!(
            out,
            "{name}: node {:.4}; displacement {d:.4e} m; mass {m:.4} kg; status {}; objective calls {}",
            result.point,
            result.status.as_str(),
            result.counts.objective
        );
    }
    say!(
        out,
        "Both measures fall as the node approaches the supports, so every search ends on the lower coordinate bound."
    );
    out.finish()
}
