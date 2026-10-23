//! Solve a braced planar bridge with a pin support and a roller support.
//!
//! Run `cargo run -p designopt-truss --example braced_bridge` from RustPort.
//! Coordinates use metres. Area uses square metres. Modulus uses pascals. Loads use newtons.
//! Change `bays` to inspect sparse storage growth. Change `load` to inspect linear response scaling.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_truss::{TrussAnalysisOptions, TrussModel, analyze_truss_with_options};
use ndarray::Array2;

/// Build an axial bridge, solve its sparse equations, and print reactions, deflection, and storage evidence.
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
    println!(
        "Condition estimate ({:?}): {:.5e}",
        result.condition_estimate_kind, result.conditioning_estimate
    );
    println!(
        "Equilibrium backward error: {:.3e}",
        result.equilibrium_backward_error
    );
    Ok(())
}
