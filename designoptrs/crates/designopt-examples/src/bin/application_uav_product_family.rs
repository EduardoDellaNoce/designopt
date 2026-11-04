//! Find a solution box for each of five quadrotor products, then look for designs that the products can share.
//! From designoptrs, run `cargo run -p designopt-examples --features catalogue-io --bin application_uav_product_family -- CATALOGUE_FOLDER`.
//! The folder must hold the five component facet files of `designopt-applications`. This example has no bundled catalogue default.
//!
//! The workflow has three steps for each product variant, using that variant's payload and requirements:
//! 1. Qualify the stored start design, and repair it with a local solver only if it fails.
//! 2. Grow a box around the qualified seed with box search, using the physical model as the evaluator.
//! 3. Compare the five boxes: count the overlap patterns, then search for one design inside every box.
//!
//! A design is good when it meets all performance requirements of its product. It is physically feasible when
//! the component catalogues support it. A valid design is good and physically feasible.
//! The boxes are sampled evidence. They do not certify every design inside them.
//! A failed search for a shared design does not prove that no shared design exists.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_applications::load_quadrotor_catalogues;
use designopt_core::{DesignBox, DesignEvaluation};
use designopt_examples::uav_seed_search::{
    UavSeedEvaluator, UavSeedSearchOptions, UavSeedStarts, uav_problem, uav_seed_search,
    uav_variant_evaluator,
};
use designopt_regions::{BoundingBoxRegion, CandidateRegion};
use designopt_sso::family::{
    CommonDesignOptions, ContinuousSearchOptions, box_commonality, find_common_design,
};
use designopt_sso::{BoxSsoOptions, optimize_box_seeded};
use ndarray::{Axis, Slice};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Run the three steps for the five products and print the evidence of each step.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut arguments = std::env::args_os().skip(1);
    let folder = arguments
        .next()
        .ok_or("supply exactly one caller-owned catalogue folder")?;
    if arguments.next().is_some() {
        return Err("supply exactly one caller-owned catalogue folder".into());
    }
    let loaded = load_quadrotor_catalogues(folder, &Default::default())?;
    let problem = uav_problem()?;
    let mut boxes: Vec<DesignBox> = Vec::new();
    for (variant, name) in problem.variant_names.iter().enumerate() {
        // Step 1: seed. The search checks the stored start independently of any solver status.
        let mut evaluator = uav_variant_evaluator(&problem, variant, &loaded.catalogues)?;
        let start = problem
            .initial_designs
            .slice_axis(Axis(0), Slice::from(variant..variant + 1));
        let search = uav_seed_search(
            &mut evaluator,
            &problem.design_space,
            UavSeedStarts::Samples(start),
            &UavSeedSearchOptions::new(1, 1)?,
            None,
        )?;
        if !search.complete {
            println!("{name}: no qualified seed; the product is left out of the comparison.");
            continue;
        }
        let seed = search.seeds.row(0).to_owned();

        // Step 2: box. The physical model is the evaluator. A zero-volume box at the seed is the start.
        let mut model =
            |designs: ndarray::ArrayView2<'_, f64>| -> designopt_core::Result<DesignEvaluation> {
                Ok(evaluator.evaluate(designs)?.evaluation)
            };
        let initial = DesignBox::new(seed.clone(), seed)?;
        let options = BoxSsoOptions {
            number_samples: 100,
            maximum_iterations: Some(6),
            ..Default::default()
        };
        let result = optimize_box_seeded(
            &mut model,
            &initial,
            &problem.design_space,
            &options,
            variant as u64,
        )?;
        println!(
            "{name}: seed qualified (repaired: {}); box search {:?}; box measure {:.4e}; model rows {}",
            search.repairs.first().is_some_and(Option::is_some),
            result.termination_reason,
            result.final_measure,
            result.evaluated_rows
        );
        boxes.push(result.candidate_box);
    }
    if boxes.len() < 2 {
        println!("Fewer than two products have boxes, so there is nothing to compare.");
        return Ok(());
    }

    // Step 3: commonality. Count the overlap patterns, then search for one design inside every box.
    let commonality = box_commonality(&boxes, None, None, Some(20), None)?;
    println!(
        "Overlap traversal: {:?}; processed patterns: {}",
        commonality[0].termination,
        commonality[0].entries.len()
    );
    let regions = boxes
        .iter()
        .map(|bounds| BoundingBoxRegion::from_box(problem.design_space.clone(), bounds.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    let references: Vec<&dyn CandidateRegion> = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect();
    let options = CommonDesignOptions {
        search: ContinuousSearchOptions {
            stop_when_feasible: true,
            maximum_evaluations: Some(200),
            ..Default::default()
        },
        ..Default::default()
    };
    let shared = find_common_design(
        &references,
        &options,
        &mut ChaCha8Rng::seed_from_u64(7),
        None,
        None,
    )?;
    println!(
        "Shared design search: {:?}; termination {:?}; verified witness: {:?}",
        shared.outcome, shared.termination, shared.design
    );
    Ok(())
}
