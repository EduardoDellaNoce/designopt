//! Find shared beam-height choices for three product variants using interval intersections and native region search.
//!
//! Each variant accepts a permissible interval of beam heights. Variants whose intervals overlap can share
//! one height, so a product family needs as few distinct heights as the intervals allow. In one dimension,
//! a greedy grouping of the intervals finds and certifies the minimum group count: here two groups, where
//! the first two variants share `[0.03, 0.04]` m. A numerical region search then finds a shared height of
//! the first two variants and verifies it. A search that finds no shared height does not prove that none
//! exists. The intervals are assumed inputs; their geometry does not establish structural suitability.
//!
//! From `designoptrs`: `cargo run -p designopt-examples --bin application_product_family -- --diagnostics`.
//!
//! A plain run saves `Console Output.txt` and the interval figure (SVG) into a new run folder
//! `RESULTS/application_product_family/YYYY-MM-DD_HH-MM-SS` below the current folder, then opens the figure index.
//! `--no-show` saves without opening the index, `--no-save` writes no file, and `--output DIRECTORY`
//! replaces `RESULTS` as the parent of the run folder. `--help` lists the options.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use designopt_core::DesignBox;
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::{AxesOptions, FigureOptions, intervals_svg};
use designopt_regions::{BoundingBoxRegion, CandidateRegion};
use designopt_sso::family::{
    CommonDesignOptions, ContinuousSearchMethod, ContinuousSearchOptions, FamilyGeometry,
    FamilyOptimizationOptions, box_commonality, find_common_design, group_intervals,
    optimize_product_family,
};
use ndarray::array;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Usage line of `--help`: the first sentence of the file header.
const USAGE: &str = "Find shared beam-height choices for three product \
     variants using interval intersections and native region search.";

/// Group three permissible beam-height intervals in metres, verify a common design for the first two
/// variants, and save the three intervals as an SVG figure.
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: true,
            figures: true,
        },
        USAGE,
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let intervals = [[0.02, 0.04], [0.03, 0.05], [0.07, 0.09]];
    let grouping = group_intervals(&intervals)?;
    say!(
        out,
        "Variant group labels: {:?}; number of groups: {}; minimum certified: {}",
        grouping.assignment.groups(),
        grouping.assignment.number_of_groups(),
        grouping.minimum_group_count_certified
    );
    say!(
        out,
        "Analytic reference: two groups; first two variants share [0.03, 0.04] m"
    );
    for (group, bounds) in grouping.shared_boxes.iter().enumerate() {
        say!(
            out,
            "Group {group}: {} to {} m",
            bounds.lower(),
            bounds.upper()
        );
    }
    let boxes: Vec<DesignBox> = intervals
        .iter()
        .map(|interval| DesignBox::new(array![interval[0]], array![interval[1]]))
        .collect::<designopt_core::Result<_>>()?;
    let commonality = box_commonality(&boxes, None, None, Some(20), None)?;
    say!(
        out,
        "Commonality traversal: {:?}; processed patterns: {}",
        commonality[0].termination,
        commonality[0].entries.len()
    );
    let domain = DesignBox::new(array![0.0], array![0.1])?;
    let first = BoundingBoxRegion::from_box(domain.clone(), boxes[0].clone())?;
    let second = BoundingBoxRegion::from_box(domain, boxes[1].clone())?;
    let regions: [&dyn CandidateRegion; 2] = [&first, &second];
    let options = CommonDesignOptions {
        search: ContinuousSearchOptions {
            stop_when_feasible: true,
            maximum_evaluations: Some(100),
            retain_history: out.diagnostics(),
            ..Default::default()
        },
        ..Default::default()
    };
    let result = find_common_design(
        &regions,
        &options,
        &mut ChaCha8Rng::seed_from_u64(24),
        None,
        None,
    )?;
    say!(
        out,
        "Native search: {:?}; termination {:?}; verified witness [m]: {:?}",
        result.outcome,
        result.termination,
        result.design
    );
    say!(
        out,
        "Actual classifications: {}; elapsed {:.6} seconds",
        result.diagnostics.classification_cells,
        result.diagnostics.elapsed_seconds
    );
    // Enumerate the discrete assignments. Solve each feasible shared-height problem with native coordinate polling.
    // Cost uses a weighted sum: group count plus a small squared-height penalty in a 0.1 m reference scale.
    let optimization = optimize_product_family(
        FamilyGeometry::Boxes {
            boxes: &boxes,
            coordinates: &[0],
        },
        None,
        &FamilyOptimizationOptions {
            continuous: ContinuousSearchOptions {
                method: ContinuousSearchMethod::CoordinatePoll,
                maximum_iterations: 40,
                maximum_evaluations: Some(300),
                retain_history: out.diagnostics(),
                ..Default::default()
            },
            retain_candidates: out.diagnostics(),
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(25),
        |heights, assignment| {
            Ok(assignment.number_of_groups() as f64
                + 0.01
                    * heights
                        .iter()
                        .map(|height| (height / 0.1).powi(2))
                        .sum::<f64>())
        },
        None,
        None,
    )?;
    say!(
        out,
        "Assignment traversal complete: {}; termination {:?}; objective calls {}",
        optimization.traversal_complete,
        optimization.termination,
        optimization.diagnostics.objective_evaluations
    );
    if let Some(best) = &optimization.best {
        say!(
            out,
            "Best verified assignment: {:?}; heights [m]: {:?}; cost {:?}",
            best.assignment.groups(),
            best.design,
            best.cost
        );
    } else {
        say!(out, "No verified family design was retained");
    }
    say!(
        out,
        "Analytic cost reference: 2.0058, with shared heights [0.03, 0.07] m"
    );
    say!(
        out,
        "Nonnegative intervals minimize the squared-height term at their lower bounds."
    );
    say!(
        out,
        "The third interval is disjoint, so fewer than two groups are impossible here."
    );
    say!(
        out,
        "Complete assignment traversal does not certify arbitrary continuous cost subproblems."
    );
    if out.folder().is_some() {
        let lower: Vec<f64> = intervals.iter().map(|bounds| bounds[0]).collect();
        let upper: Vec<f64> = intervals.iter().map(|bounds| bounds[1]).collect();
        out.write_svg(
            "product_family.svg",
            &intervals_svg(
                &lower,
                &upper,
                &FigureOptions {
                    title: "Permissible beam-height intervals".into(),
                    ..FigureOptions::default()
                },
                &AxesOptions {
                    x_label: "Beam height [m]".into(),
                    y_label: "Variant".into(),
                    ..AxesOptions::default()
                },
            )?,
        )?;
    }
    out.finish()?;
    Ok(())
}
