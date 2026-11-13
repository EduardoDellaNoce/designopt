//! Find a solution box for each of five quadrotor products, then look for components that the products can share.
//! From designoptrs, run `cargo run --release -p designopt-examples --features catalogue-io --bin application_uav_product_family -- CATALOGUE_FOLDER`.
//! The folder must hold the five component facet files of `designopt-applications`. This example has no bundled catalogue default.
//!
//! The workflow has three steps for each product variant, using that variant's payload and requirements:
//! 1. Qualify the stored start design, and repair it with a local solver only if it fails.
//! 2. Start a box at the qualified seed and search it with box SSO, using the physical model as the evaluator.
//!    Growth and trimming can move the box away from the seed.
//! 3. Compare the boxes component by component (motor, frame, controller, battery, propeller):
//!    list the groups of products whose boxes overlap in that component's coordinates, then search
//!    one shared component design for each largest group.
//!
//! A design is good when it meets all performance requirements of its product. It is physically feasible when
//! the component catalogues support it. A valid design is good and physically feasible.
//! The boxes are sampled evidence. They do not certify every design inside them.
//! A failed search for a shared design does not prove that no shared design exists.
//!
//! A shared component design lies inside the component box of every product in its group and inside
//! the component catalogue hull. A box is a product of intervals, so a product design that takes the
//! shared component and keeps its other coordinates inside its box stays inside its box. The example
//! checks the designs independently: it evaluates the center of each product box, and the same
//! center with the shared component, with that product's model.
//!
//! A call with only the folder runs the study configuration: the box SSO defaults (100 samples
//! per iteration, 40 iterations in total), every overlap pattern of every component, and the
//! shared-design search defaults. Options after the folder replace single budgets: `--samples N`,
//! `--iterations N` (total box iterations), `--pattern-limit N` (overlap patterns over all
//! components), and `--shared-evaluations N` (rows per shared-design search).
//! For a fast first run with small budgets, add
//! `--samples 100 --iterations 6 --pattern-limit 20 --shared-evaluations 200`.
//! The example writes no file.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::path::PathBuf;

use designopt_applications::{
    CatalogueHull, CatalogueTolerance, QuadrotorComponent, load_quadrotor_catalogues,
};
use designopt_core::{DesignBox, DesignEvaluation};
use designopt_examples::uav_seed_search::{
    UavSeedEvaluator, UavSeedSearchOptions, UavSeedStarts, uav_problem, uav_seed_search,
    uav_variant_evaluator,
};
use designopt_regions::{BoundingBoxRegion, CandidateRegion};
use designopt_sso::family::{
    CommonDesignOptions, ContinuousSearchOptions, LinearInequalities, box_commonality,
    find_common_design,
};
use designopt_sso::{BoxSsoOptions, optimize_box_seeded};
use ndarray::{Array1, ArrayView1, Axis, Slice};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

type Error = Box<dyn std::error::Error>;

/// Command-line inputs. Only the folder is required; `None` keeps the study default of a budget.
struct Arguments {
    folder: PathBuf,
    samples: Option<usize>,
    iterations: Option<usize>,
    pattern_limit: Option<usize>,
    shared_evaluations: Option<usize>,
}

/// Read the catalogue folder and the optional budget flags that follow it.
/// Every flag needs a positive integer. Return an error for a missing folder, an unknown flag,
/// a missing value, or a value that is not a positive integer.
fn arguments() -> Result<Arguments, Error> {
    let mut inputs = std::env::args_os().skip(1);
    let folder = inputs
        .next()
        .ok_or("supply one caller-owned catalogue folder, then optional budget flags")?;
    let mut arguments = Arguments {
        folder: PathBuf::from(folder),
        samples: None,
        iterations: None,
        pattern_limit: None,
        shared_evaluations: None,
    };
    while let Some(flag) = inputs.next() {
        let flag = flag.to_string_lossy().into_owned();
        let target = match flag.as_str() {
            "--samples" => &mut arguments.samples,
            "--iterations" => &mut arguments.iterations,
            "--pattern-limit" => &mut arguments.pattern_limit,
            "--shared-evaluations" => &mut arguments.shared_evaluations,
            _ => return Err(format!("unknown option {flag}; see the file header").into()),
        };
        let value: usize = inputs
            .next()
            .ok_or_else(|| format!("{flag} requires a value"))?
            .to_string_lossy()
            .parse()
            .map_err(|_| format!("{flag} requires a positive integer"))?;
        if value == 0 {
            return Err(format!("{flag} requires a positive integer").into());
        }
        *target = Some(value);
    }
    Ok(arguments)
}

/// Return the facets of one catalogue hull as linear rows `A*x <= b` in the component coordinates.
///
/// A facet with reference point `p` and inward normal `n` admits component designs with
/// `(x - p) dot n >= 0`, so its row is `-n dot x <= -n dot p`.
/// The rows describe the hull exactly, so every design inside the catalogue hull satisfies them,
/// up to the small rounding allowance of the hull membership test. The linear-program test of the
/// shared-design search uses them as the outer linear description of physical feasibility.
fn hull_rows(hull: &CatalogueHull) -> LinearInequalities {
    let normals = hull.inward_normals();
    let rhs = Array1::from_shape_fn(hull.facet_count(), |facet| {
        -normals.row(facet).dot(&hull.facet_points().row(facet))
    });
    LinearInequalities {
        matrix: normals.mapv(|value| -value),
        rhs,
    }
}

/// Return the box restricted to the given columns, in that order.
fn project(bounds: &DesignBox, columns: &[usize]) -> designopt_core::Result<DesignBox> {
    DesignBox::new(
        bounds.lower().select(Axis(0), columns),
        bounds.upper().select(Axis(0), columns),
    )
}

/// Evaluate one full design with a product model and return whether it is a valid design.
fn is_valid(
    evaluator: &mut impl UavSeedEvaluator,
    design: ArrayView1<'_, f64>,
) -> designopt_core::Result<bool> {
    let evaluation = evaluator.evaluate(design.insert_axis(Axis(0)))?.evaluation;
    Ok(evaluation
        .performance_deficit()
        .iter()
        .chain(evaluation.physical_feasibility_deficit().iter())
        .all(|deficit| *deficit <= 0.0))
}

/// Run the three steps for the five products and print the evidence of each step.
fn main() -> Result<(), Error> {
    let arguments = arguments()?;
    let loaded = load_quadrotor_catalogues(&arguments.folder, &Default::default())?;
    let problem = uav_problem()?;
    let box_options = BoxSsoOptions {
        number_samples: arguments
            .samples
            .unwrap_or(BoxSsoOptions::default().number_samples),
        maximum_iterations: arguments.iterations,
        retain_history: false,
        ..Default::default()
    };
    let search = ContinuousSearchOptions {
        stop_when_feasible: true,
        maximum_evaluations: arguments.shared_evaluations,
        ..CommonDesignOptions::default().search
    };
    println!(
        "Budgets: box SSO {} samples per iteration, {} iterations in total; overlap patterns {}; shared-design rows {}",
        box_options.number_samples,
        box_options
            .maximum_iterations
            .map_or("40 (library default)".to_string(), |value| value
                .to_string()),
        arguments
            .pattern_limit
            .map_or("all".to_string(), |value| format!("at most {value}")),
        search.maximum_evaluations.map_or(
            format!(
                "bounded by {} solver iterations (library default)",
                search.maximum_iterations
            ),
            |value| format!("at most {value}")
        ),
    );
    println!(
        "Fast first run: add --samples 100 --iterations 6 --pattern-limit 20 --shared-evaluations 200"
    );
    let mut boxes: Vec<DesignBox> = Vec::new();
    let mut names: Vec<&str> = Vec::new();
    let mut variants: Vec<usize> = Vec::new();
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
        let result = optimize_box_seeded(
            &mut model,
            &initial,
            &problem.design_space,
            &box_options,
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
        names.push(name);
        variants.push(variant);
    }
    if boxes.len() < 2 {
        println!("Fewer than two products have boxes, so there is nothing to compare.");
        return Ok(());
    }

    // Step 3: commonality, one catalogue component at a time. Exact box intersections decide each pattern.
    let components = QuadrotorComponent::all();
    let columns: Vec<Vec<usize>> = components
        .iter()
        .map(|component| {
            (component.first_column()..component.first_column() + component.dimension()).collect()
        })
        .collect();
    let commonality = box_commonality(&boxes, Some(&columns), None, arguments.pattern_limit, None)?;
    let label = |members: &[usize]| {
        members
            .iter()
            .map(|index| names[*index])
            .collect::<Vec<_>>()
            .join("+")
    };
    for ((component, coordinates), result) in components.iter().zip(&columns).zip(&commonality) {
        let groups: Vec<Vec<usize>> = result
            .entries
            .iter()
            .filter(|entry| entry.intersection.is_some())
            .map(|entry| {
                entry
                    .pattern
                    .iter()
                    .enumerate()
                    .filter_map(|(index, selected)| selected.then_some(index))
                    .collect::<Vec<usize>>()
            })
            .filter(|members| members.len() > 1)
            .collect();
        // Keep the largest groups: a group inside a larger overlapping group adds no new sharing choice.
        let largest: Vec<&Vec<usize>> = groups
            .iter()
            .filter(|members| {
                !groups.iter().any(|other| {
                    other.len() > members.len() && members.iter().all(|index| other.contains(index))
                })
            })
            .collect();
        println!(
            "{component:?}: overlap traversal {:?}; processed patterns {}; largest groups whose boxes overlap: {}",
            result.termination,
            result.entries.len(),
            if largest.is_empty() {
                "none".to_string()
            } else {
                largest
                    .iter()
                    .map(|members| label(members))
                    .collect::<Vec<_>>()
                    .join(", ")
            }
        );
        // Search one shared component design for each largest group, in the component coordinates.
        // Each candidate is checked against the catalogue hull, and the linear-program test sees
        // the hull facets as rows.
        let hull = loaded.catalogues.hull(*component);
        let domain = project(&problem.design_space, coordinates)?;
        let options = CommonDesignOptions {
            search: search.clone(),
            physical_linear_rows: Some(hull_rows(hull)),
            ..Default::default()
        };
        for members in largest {
            let regions = members
                .iter()
                .map(|index| {
                    Ok(BoundingBoxRegion::from_box(
                        domain.clone(),
                        project(&boxes[*index], coordinates)?,
                    )?)
                })
                .collect::<Result<Vec<_>, Error>>()?;
            let references: Vec<&dyn CandidateRegion> = regions
                .iter()
                .map(|region| region as &dyn CandidateRegion)
                .collect();
            let mut constraint = |design: ArrayView1<'_, f64>| -> designopt_core::Result<Vec<f64>> {
                Ok(hull
                    .classify(design.insert_axis(Axis(0)), CatalogueTolerance::default())?
                    .score
                    .to_vec())
            };
            let shared = find_common_design(
                &references,
                &options,
                &mut ChaCha8Rng::seed_from_u64(7),
                Some(&mut constraint),
                None,
            )?;
            println!(
                "    shared {component:?} for {}: {:?} ({:?}); witness {:?}",
                label(members),
                shared.outcome,
                shared.reason,
                shared.design.as_ref().map(|design| design.to_vec())
            );
            // Independent check: the box center of each product, then the same center with the shared component.
            if let Some(design) = &shared.design {
                for index in members {
                    let bounds = &boxes[*index];
                    let center = (bounds.lower() + bounds.upper()) * 0.5;
                    let mut sharing = center.clone();
                    for (local, column) in coordinates.iter().enumerate() {
                        sharing[*column] = design[local];
                    }
                    let mut evaluator =
                        uav_variant_evaluator(&problem, variants[*index], &loaded.catalogues)?;
                    println!(
                        "        {}: box center valid {}; with the shared {component:?} valid {}",
                        names[*index],
                        is_valid(&mut evaluator, center.view())?,
                        is_valid(&mut evaluator, sharing.view())?
                    );
                }
            }
        }
    }
    Ok(())
}
