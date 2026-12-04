//! Solve a braced planar bridge with a pin support and a roller support.
//!
//! The bridge has a bottom and a top chord of `bays` panels, a vertical at every joint, and one
//! diagonal per panel. The pin at the bottom-left joint holds both coordinates; the roller at the
//! bottom-right joint holds only the vertical one. A 100 kN load pulls the middle top joint down.
//! The example shows a sparse solve of about 200 free coordinates and the diagnostics that
//! `TrussAnalysisOptions::keep_diagnostics` keeps.
//!
//! Run `cargo run -p designopt-truss --example braced_bridge` from designoptrs.
//! Coordinates use metres, area square metres, the modulus pascals, and loads newtons.
//!
//! What the output means:
//!
//! - The vertical displacement of the loaded joint is negative: the joint moves down.
//! - The two vertical reactions point up and sum to the load magnitude, because the structure is in
//!   equilibrium.
//! - The stored stiffness entries grow linearly with `bays`, while a dense matrix would grow with the
//!   square of the free coordinates.
//! - The condition estimate measures how strongly input errors can grow in the displacements.
//! - The equilibrium backward error is small for an accepted solve; above `1e-8` the solve fails.
//!
//! Change `bays` to see the sparse storage grow. Change `load` to see that every response scales
//! linearly with the load.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_truss::{TrussAnalysisOptions, TrussModel, analyze_truss_with_options};
use ndarray::Array2;

/// Build the bridge, solve it, and print the deflection, the reactions, and the solve diagnostics.
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let bays = 50usize;
    let load = -100_000.0;
    let width = bays + 1;
    let nodes = 2 * width;
    let positions = Array2::from_shape_fn((nodes, 2), |(node, axis)| {
        if axis == 0 {
            (node % width) as f64
        } else {
            2.0 * (node / width) as f64
        }
    });
    let mut pairs = Vec::new();
    for bay in 0..bays {
        pairs.extend([bay, bay + 1]);
        pairs.extend([width + bay, width + bay + 1]);
        pairs.extend([bay, width + bay + 1]);
    }
    for joint in 0..width {
        pairs.extend([joint, width + joint]);
    }
    let connectivity = Array2::from_shape_vec((pairs.len() / 2, 2), pairs)?;
    let mut supports = Array2::from_elem((nodes, 2), f64::NAN);
    // The pin restrains both coordinates. The roller restrains only vertical motion.
    supports[[0, 0]] = 0.0;
    supports[[0, 1]] = 0.0;
    supports[[bays, 1]] = 0.0;
    let mut forces = Array2::zeros((nodes, 2));
    let loaded_node = width + bays / 2;
    forces[[loaded_node, 1]] = load;
    let model = TrussModel::new(positions, connectivity, 4e-3, 210e9, forces, supports)?;
    let result = analyze_truss_with_options(
        &model,
        None,
        &TrussAnalysisOptions {
            keep_diagnostics: true,
            ..Default::default()
        },
    )?;
    let evidence = result.diagnostics.as_ref().expect("diagnostics requested");
    println!("Nodes: {nodes}; bars: {}", model.connectivity().nrows());
    println!(
        "Loaded-node vertical displacement: {:.8e} m",
        result.displacements[[loaded_node, 1]]
    );
    println!("Left vertical reaction: {:.8e} N", result.reactions[[0, 1]]);
    println!(
        "Right vertical reaction: {:.8e} N",
        result.reactions[[bays, 1]]
    );
    println!("Free coordinates: {}", evidence.rigidity.free_coordinates);
    println!("Stored stiffness entries: {}", evidence.stiffness_nonzeros);
    match result.condition_number {
        Some(value) => println!("Condition number: {value:.5e}"),
        None => println!("Condition number: unavailable"),
    }
    println!(
        "Equilibrium backward error: {:.3e}",
        result.equilibrium_backward_error
    );
    Ok(())
}
