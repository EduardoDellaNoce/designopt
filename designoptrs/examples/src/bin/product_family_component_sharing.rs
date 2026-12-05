//! Decide which products can share one component design, and what the sharing costs.
//! From `designoptrs`: `cargo run -p designopt-examples --bin product_family_component_sharing`.
//!
//! Up to five products use one component with two design variables `x1` and `x2`. Product `i` accepts the designs
//! inside its circular component solution space `||x - c_i||^2 - r_i^2 <= 0` in the design domain `[0, 1]^2`, with
//! the sampling bounds `[c_i - r_i, c_i + r_i]`. Products that share one component design need a design inside all of
//! their circles. The lesson runs five steps:
//!
//! 1. Common bounds (the intersection of the declared bounds and the membership boxes) and all-inclusive bounds (the
//!    envelope of the sampling boxes). Empty common bounds prove that no design is shared by all products; the
//!    envelope proves nothing.
//! 2. Commonality validation level by level from the singletons upward, with superset pruning.
//! 3. The assignments whose groups are all witnessed patterns, with the pattern bounds and witnesses packed as bounds
//!    and start of each assignment.
//! 4. Exhaustive optimization of these assignments with the sharing cost `k / 5 + (1 / sqrt(2)) sum_g n_g ||x_g||`.
//!    The workflow verifies the start and the solver proposal independently and keeps the proposal only when it is
//!    accepted with a strictly lower cost.
//! 5. The best verified assignment: the lowest finite cost.
//!
//! A plain run saves `Console Output.txt` and `component_sharing.svg` (the circles, the two bound boxes, and the
//! verified group designs) into a new run folder `RESULTS/product_family_component_sharing/YYYY-MM-DD_HH-MM-SS` below
//! the current folder, then opens the figure index. `--no-show` saves without opening the index, `--no-save` writes no
//! file, and `--output DIRECTORY` replaces `RESULTS` as the parent of the run folder. Options: `--number-variants N` (1
//! to 5, default 3), `--evaluation-budget N` (explicit pattern checks of the validation and, separately, processed
//! assignments of the optimization; default 8), and `--solver-iterations N` (iteration limit of sequential quadratic
//! programming in the score search and in each cost subproblem; default 5). `--help` lists them.
//!
//! Printed product numbers are one-based ("product 1"). Arrays, pattern masks, and assignment group labels are
//! zero-based, as the library returns them; mask `101` selects products 1 and 3.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::product_family_demos::{
    CIRCLE_CENTERS, CIRCLE_RADII, MARKER_SHAPES, check_source_name, checked_count, circle_regions,
    four_significant_digits, group_labels, item_pattern, legend_height, pattern_mask, rectangle,
    rejection_reason_name, sharing_cost, stop_reason_name, subproblem_stop_reason_name,
};
use designopt_examples::{Capabilities, RunOptions, height_below_title, say};
use designopt_plotting::style::{FigureColumn, FigureShape, GOOD_COLOR, NEUTRAL_COLOR, item_color};
use designopt_plotting::{
    AxesOptions, FigureOptions, LinePattern, OverlayGeometry, OverlayLayer, OverlayOptions,
    overlay_svg, svg_grid_with_title,
};
use designopt_regions::CandidateRegion;
use designopt_sso::family::{
    CommonDesignOptions, ContinuousSearchMethod, ContinuousSearchOptions, FamilyExecution,
    FamilyGeometry, FamilyOptimizationOptions, FamilyOptimizationResult, GroupingExecution,
    GroupingOptions, PreparedFamilyAssignment, all_inclusive_bounds, common_bounds,
    optimize_product_family_with_execution, validate_component_commonality,
    vectors_for_assignment_schemes,
};
use ndarray::{Array1, Array2, ArrayView1, Axis};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Domain message of `--number-variants`.
const VARIANTS_MESSAGE: &str = "--number-variants must be an integer from 1 through 5";
/// Domain message of `--evaluation-budget`.
const BUDGET_MESSAGE: &str = "evaluation_budget must be a nonnegative integer";
/// Domain message of `--solver-iterations`.
const ITERATIONS_MESSAGE: &str = "solver_iterations must be a positive integer";
/// Labeled legend entries of the default run: three circles, the all-inclusive bounds, and three assignments.
const DEFAULT_LEGEND_ENTRIES: usize = 7;

/// Command-line inputs of the lesson.
struct Arguments {
    /// Number of products, 1 to 5.
    number_variants: usize,
    /// Explicit pattern checks of the validation, and processed assignments of the optimization.
    evaluation_budget: usize,
    /// Positive iteration limit of the sequential quadratic programming solves.
    solver_iterations: usize,
    run: RunOptions,
}

/// Read the options from the command line and check their domains before the run folder exists.
/// `--help` prints the options and returns `None`. Return an input error for an unknown option, a missing value, or a
/// value outside its domain. Reading creates no file.
fn arguments() -> Result<Option<Arguments>> {
    let mut run = RunOptions::new(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
    );
    let (mut number_variants, mut evaluation_budget, mut solver_iterations) = (3, 8, 5);
    // `args_os` keeps a non-Unicode word, such as a Windows path with an unpaired surrogate, as an `OsString`.
    // `args` would panic on that word, so `--output` passes the directory to `RunOptions` unchanged.
    let mut inputs = std::env::args_os().skip(1);
    while let Some(argument) = inputs.next() {
        if run.accept(&argument, &mut inputs)? {
            continue;
        }
        // Every option name is ASCII, so the lossy text of a non-Unicode word matches no option and only shows in
        // the error message.
        let flag = argument.to_string_lossy();
        if flag == "--help" || flag == "-h" {
            // The help text prints before a run starts, so no run folder records it.
            println!(
                "Component sharing with circular solution spaces\n\n\
                 --number-variants N        Number of products, 1 to 5 (default 3)\n\
                 --evaluation-budget N      Pattern checks of the validation and processed assignments (default 8)\n\
                 --solver-iterations N      Iteration limit of each native SQP solve, at least 1 (default 5)\n\
                 --no-show                  Save the run folder, but do not open the figure index\n\
                 --no-save                  Write no file (no run folder, no figure)\n\
                 --output DIRECTORY         Create the run folder below DIRECTORY instead of RESULTS"
            );
            return Ok(None);
        }
        let (target, accepted, message) = match flag.as_ref() {
            "--number-variants" => (&mut number_variants, 1..=5, VARIANTS_MESSAGE),
            "--evaluation-budget" => (&mut evaluation_budget, 0..=usize::MAX, BUDGET_MESSAGE),
            "--solver-iterations" => (&mut solver_iterations, 1..=usize::MAX, ITERATIONS_MESSAGE),
            _ => {
                return Err(DesignOptError::InvalidInput(format!(
                    "unknown option {flag}; use --help to list the options"
                )));
            }
        };
        // Every value is numeric, so the lossy text of a non-Unicode value fails its domain check.
        let value = inputs
            .next()
            .ok_or_else(|| DesignOptError::InvalidInput(format!("{flag} requires a value")))?
            .to_string_lossy()
            .into_owned();
        *target = checked_count(&value, accepted, message)?;
    }
    Ok(Some(Arguments {
        number_variants,
        evaluation_budget,
        solver_iterations,
        run,
    }))
}

/// Return a design vector as text with four decimals, such as `"(0.3196, 0.3587)"`.
fn point(values: ArrayView1<'_, f64>) -> String {
    let coordinates: Vec<String> = values.iter().map(|value| format!("{value:.4}")).collect();
    format!("({})", coordinates.join(", "))
}

/// Return the sequential quadratic programming controls with `iterations` iterations.
/// The method is named explicitly, because the `Default` of `ContinuousSearchOptions` is differential evolution.
fn solver(iterations: usize) -> ContinuousSearchOptions {
    ContinuousSearchOptions {
        method: ContinuousSearchMethod::SequentialQuadraticProgramming,
        maximum_iterations: iterations,
        ..Default::default()
    }
}

/// Check that each reported design lies inside the circles of its group and has the recomputed sharing cost.
/// Errors (`Numerical`): `"every reported design must lie inside the circles of its group"` and
/// `"every reported cost must equal the recomputed sharing cost"` (relative `1e-12`). A correct library never fails.
fn check_candidates(
    optimization: &FamilyOptimizationResult,
    regions: &[&dyn CandidateRegion],
) -> Result<()> {
    for candidate in optimization.candidates.iter().flatten() {
        let (Some(design), Some(cost)) = (&candidate.design, candidate.cost) else {
            continue;
        };
        if !cost.is_finite() {
            continue;
        }
        for (variant, &group) in candidate.assignment.groups().iter().enumerate() {
            let block = design.slice_axis(Axis(0), (2 * group..2 * group + 2).into());
            let inside = regions[variant]
                .classify(block.insert_axis(Axis(0)))
                .map_err(|error| DesignOptError::Evaluation(error.to_string()))?
                .is_inside[0];
            if !inside {
                return Err(DesignOptError::Numerical(
                    "every reported design must lie inside the circles of its group".into(),
                ));
            }
        }
        let recomputed = sharing_cost(design.view(), &candidate.assignment)?;
        if (cost - recomputed).abs() > 1e-12 * recomputed.abs() {
            return Err(DesignOptError::Numerical(
                "every reported cost must equal the recomputed sharing cost".into(),
            ));
        }
    }
    Ok(())
}

/// Return the `vertices` corners of the regular polygon inscribed in a circle, in boundary order.
/// With 72 vertices and a data area of about 450 pixels, the polygon of the largest circle (radius 0.4) lies within
/// `180 * (1 - cos(2.5 degrees)) = 0.2` pixel of the circle.
fn circle_polygon(center: [f64; 2], radius: f64, vertices: usize) -> Vec<[f64; 2]> {
    (0..vertices)
        .map(|index| {
            let angle = std::f64::consts::TAU * index as f64 / vertices as f64;
            [
                center[0] + radius * angle.cos(),
                center[1] + radius * angle.sin(),
            ]
        })
        .collect()
}

/// Find the shareable product groups of circular solution spaces and the best verified assignment.
///
/// Default result (3 products): products 1 and 2 have empty common bounds, so the pair `110` is certified infeasible
/// and the triple `111` is pruned without a search. Six checks witness `100`, `010`, `001`, `101`, and `011`, which
/// give three assignments; the best verified one, `(0, 1, 0)`, lets products 1 and 3 share one design. The solver
/// proposals of the cost subproblems tend to end on a circle boundary; the exact membership check has no allowance, so
/// such a proposal is rejected (`membership`) and the verified start is kept (`incumbent`). With five products, eight
/// checks stop the validation: the pair of products 1 and 4 stays unresolved, because the circles are disjoint but
/// their boxes touch along `x2 = 0.4`, so no proof exists.
///
/// Limits: a search bound alone proves no feasibility; local optimization does not find a global minimum; exact
/// membership checks reject boundary proposals.
fn main() -> Result<()> {
    let Some(arguments) = arguments()? else {
        return Ok(());
    };
    let count = arguments.number_variants;
    let budget = arguments.evaluation_budget;
    let iterations = arguments.solver_iterations;
    let mut run = arguments.run;
    // Show library INFO records in the console.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let regions = circle_regions(count)?;
    let refs: Vec<&dyn CandidateRegion> = regions
        .iter()
        .map(|region| region as &dyn CandidateRegion)
        .collect();
    for index in 0..count {
        say!(
            out,
            "product {}: circle center ({:.4}, {:.4}), radius {:.1}",
            index + 1,
            CIRCLE_CENTERS[index][0],
            CIRCLE_CENTERS[index][1],
            CIRCLE_RADII[index]
        );
    }

    // Step 1: what the bound boxes prove.
    let shared = common_bounds(&refs)?;
    let sampling_boxes: Vec<DesignBox> = refs
        .iter()
        .map(|region| region.sampling_box().clone())
        .collect();
    let inclusive = all_inclusive_bounds(&sampling_boxes)?;
    match &shared {
        None => say!(
            out,
            "Common bounds: empty. No design is shared by all products (certified)."
        ),
        Some(bounds) => say!(
            out,
            "Common bounds: {} to {}. Every design shared by all products lies in this box; the box alone proves \
             no shared design.",
            point(bounds.lower().view()),
            point(bounds.upper().view())
        ),
    }
    say!(
        out,
        "All-inclusive bounds: {} to {}. This envelope is a sampling region for grouping heuristics; it contains \
         points outside every circle and proves nothing about sharing.",
        point(inclusive.lower().view()),
        point(inclusive.upper().view())
    );

    // Step 2: validate the commonality patterns from the singletons upward. The search draws no random
    // number; the seeded generator only satisfies the signature.
    let mut rng = ChaCha8Rng::seed_from_u64(4);
    let commonality = validate_component_commonality(
        &refs,
        None,
        &CommonDesignOptions {
            search: solver(iterations),
            ..Default::default()
        },
        &GroupingOptions {
            evaluation_budget: Some(budget),
            ..Default::default()
        },
        &mut rng,
        &mut GroupingExecution::default(),
        None,
    )?;
    say!(
        out,
        "Commonality validation: {} of {budget} checks, stop reason {}; {} witnessed, {} certified infeasible, \
         {} unresolved, {} pruned.",
        commonality.number_evaluations,
        stop_reason_name(commonality.stop_reason),
        commonality.patterns.len(),
        commonality.failed_patterns.len(),
        commonality.unresolved_patterns.len(),
        commonality.number_pruned
    );
    if let Some(next) = commonality.next_pattern.first() {
        say!(out, "  next pattern: {}", pattern_mask(next));
    }
    for (pattern, design) in commonality.patterns.iter().zip(&commonality.designs) {
        say!(
            out,
            "  {}: witnessed at {}",
            pattern_mask(pattern),
            point(design.view())
        );
    }
    for pattern in &commonality.failed_patterns {
        say!(
            out,
            "  {}: certified infeasible, witness none",
            pattern_mask(pattern)
        );
    }
    for pattern in &commonality.unresolved_patterns {
        say!(
            out,
            "  {}: unresolved (search miss), witness none",
            pattern_mask(pattern)
        );
    }

    // Step 3: the assignments whose groups are all witnessed patterns, with packed bounds (value inputs 0 and 1)
    // and packed starts (value input 2).
    let mut assignments = Vec::new();
    let mut prepared_assignments = BTreeMap::new();
    if !commonality.patterns.is_empty() {
        let matrix = |rows: &[Array1<f64>]| -> Result<Array2<f64>> {
            let views: Vec<ArrayView1<'_, f64>> = rows.iter().map(|row| row.view()).collect();
            ndarray::stack(Axis(0), &views)
                .map_err(|error| DesignOptError::Numerical(error.to_string()))
        };
        let (lower, upper, starts) = (
            matrix(&commonality.lower_bounds)?,
            matrix(&commonality.upper_bounds)?,
            matrix(&commonality.designs)?,
        );
        let vectorization = vectors_for_assignment_schemes(
            &[count],
            std::slice::from_ref(&commonality.patterns),
            &[vec![lower.view()], vec![upper.view()], vec![starts.view()]],
            None,
        )?
        .remove(0);
        for (assignment, values) in vectorization
            .assignments
            .iter()
            .zip(&vectorization.values_by_assignment)
        {
            prepared_assignments.insert(
                assignment.clone(),
                PreparedFamilyAssignment {
                    bounds: Some(DesignBox::new(values[0].clone(), values[1].clone())?),
                    initial_design: Some(values[2].clone()),
                    ..Default::default()
                },
            );
        }
        assignments = vectorization.assignments;
    }
    let mut optimization = None;
    if assignments.is_empty() {
        say!(
            out,
            "No assignment is available, so the cost optimization is skipped."
        );
    } else {
        // Step 4: optimize every assignment; each candidate keeps its verification evidence.
        let result = optimize_product_family_with_execution(
            FamilyGeometry::Components { regions: &refs },
            Some(&assignments),
            &FamilyOptimizationOptions {
                evaluation_budget: Some(budget),
                continuous: solver(iterations),
                ..Default::default()
            },
            &mut rng,
            sharing_cost,
            None,
            None,
            &mut FamilyExecution {
                prepared_assignments,
                ..Default::default()
            },
        )?;
        check_candidates(&result, &refs)?;
        for candidate in result.candidates.iter().flatten() {
            let groups = group_labels(candidate.assignment.groups());
            let Some(design) = &candidate.design else {
                let reason = candidate
                    .evidence
                    .reason
                    .map_or("unknown", subproblem_stop_reason_name);
                say!(out, "groups {groups}: no verified design ({reason})");
                continue;
            };
            let cost = candidate
                .cost
                .map_or_else(|| "unavailable".to_owned(), |cost| format!("{cost:.4}"));
            let mut line = format!(
                "groups {groups}: verified cost {cost} at {}, source {}",
                point(design.view()),
                check_source_name(candidate.evidence.source)
            );
            if let Some(proposal) = &candidate.evidence.candidate
                && !proposal.accepted
            {
                let reason = proposal
                    .rejection_reason
                    .map_or("unknown", rejection_reason_name);
                line.push_str(&format!("; proposal rejected: {reason}"));
            }
            say!(out, "{line}");
        }
        say!(
            out,
            "Assignment traversal: {} of {} processed, stop reason {}",
            result.processed_assignments,
            assignments.len(),
            stop_reason_name(result.stop_reason)
        );
        // Step 5: the best verified assignment, the lowest finite cost.
        if let Some(best) = &result.best
            && let Some(design) = &best.design
        {
            say!(
                out,
                "Best verified assignment: groups {}",
                group_labels(best.assignment.groups())
            );
            for (group, members) in best.assignment.memberships().iter().enumerate() {
                let products: Vec<String> = members
                    .iter()
                    .map(|member| (member + 1).to_string())
                    .collect();
                let block = design.slice_axis(Axis(0), (2 * group..2 * group + 2).into());
                if members.len() == 1 {
                    say!(out, "  product {} uses {}", products[0], point(block));
                } else {
                    say!(
                        out,
                        "  products {} share {}",
                        products.join(", "),
                        point(block)
                    );
                }
            }
        } else {
            say!(out, "No processed assignment has a verified design.");
        }
        optimization = Some(result);
    }
    say!(
        out,
        "Limits: a search bound alone proves no feasibility. Local optimization does not find a global minimum. \
         Exact membership checks reject boundary proposals."
    );

    // The figure: circles, bound boxes, and the verified group designs of every costed assignment.
    if out.folder().is_some() {
        let mut layers = Vec::new();
        for index in 0..count {
            layers.push(OverlayLayer {
                label: format!("product {}", index + 1),
                color: item_color(index),
                geometry: OverlayGeometry::Polygon {
                    vertices: circle_polygon(CIRCLE_CENTERS[index], CIRCLE_RADII[index], 72),
                    fill_opacity: 0.0,
                    outline: Some(item_pattern(index)),
                    line_width: 1.5,
                },
            });
        }
        let corners = |bounds: &DesignBox| {
            rectangle(
                [bounds.lower()[0], bounds.lower()[1]],
                [bounds.upper()[0], bounds.upper()[1]],
            )
        };
        if let Some(bounds) = &shared {
            layers.push(OverlayLayer {
                label: "common bounds".into(),
                color: NEUTRAL_COLOR,
                geometry: OverlayGeometry::Polygon {
                    vertices: corners(bounds),
                    fill_opacity: 0.0,
                    outline: Some(LinePattern::Solid),
                    line_width: 0.8,
                },
            });
        }
        layers.push(OverlayLayer {
            label: "all-inclusive bounds".into(),
            color: NEUTRAL_COLOR,
            geometry: OverlayGeometry::Polygon {
                vertices: corners(&inclusive),
                fill_opacity: 0.0,
                outline: Some(LinePattern::Dashed),
                line_width: 1.0,
            },
        });
        let costed = optimization
            .iter()
            .flat_map(|result| result.candidates.iter().flatten())
            .filter_map(|candidate| {
                let cost = candidate.cost.filter(|cost| cost.is_finite())?;
                Some((candidate, candidate.design.as_ref()?, cost))
            });
        for (number, (candidate, design, cost)) in costed.enumerate() {
            layers.push(OverlayLayer {
                label: format!(
                    "groups {}: cost {}",
                    group_labels(candidate.assignment.groups()),
                    four_significant_digits(cost)
                ),
                color: GOOD_COLOR,
                geometry: OverlayGeometry::Markers {
                    points: design
                        .as_slice()
                        .unwrap_or_default()
                        .chunks(2)
                        .map(|block| [block[0], block[1]])
                        .collect(),
                    shape: MARKER_SHAPES[number % MARKER_SHAPES.len()],
                    size: 7.0,
                },
            });
        }
        let labeled = layers
            .iter()
            .filter(|layer| !layer.label.is_empty())
            .count();
        let title = format!("Shared component designs of {count} circular solution spaces");
        let square = FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full);
        let frame = [
            square.width,
            legend_height(square.height, labeled, DEFAULT_LEGEND_ENTRIES),
        ];
        let figure = |title: String, height: u32| FigureOptions {
            title,
            height,
            ..square.clone()
        };
        let axes = AxesOptions {
            x_label: "x1".into(),
            y_label: "x2".into(),
            x_limits: Some((0.0, 1.0)),
            y_limits: Some((0.0, 1.0)),
            equal_aspect: Some(true),
            ..AxesOptions::default()
        };
        // The square figure holds one title line; with empty common bounds, the title goes into a title band
        // inside the frame, above the figure, and the figure names the empty bounds.
        let plot = if shared.is_none() {
            let height = height_below_title(frame, square.title_font_size)?;
            let panel = overlay_svg(
                &layers,
                &OverlayOptions::default(),
                &figure("common bounds: empty".into(), height),
                &axes,
            )?;
            svg_grid_with_title(&[panel], 1, &title, square.title_font_size)?
        } else {
            overlay_svg(
                &layers,
                &OverlayOptions::default(),
                &figure(title, frame[1]),
                &axes,
            )?
        };
        out.write_svg("component_sharing.svg", &plot)?;
    }
    out.finish()
}
