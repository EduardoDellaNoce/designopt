//! Optimize shared component designs for products whose solution spaces are boxes.
//! From `designoptrs`: `cargo run -p designopt-examples --bin product_family_box_optimization`.
//!
//! Up to six products each have a box-shaped solution space in three design variables (`BOX_LOWER` and
//! `BOX_UPPER`). Two components divide the variables: component 1 uses `x1` and `x2`, component 2 uses `x3`. Products
//! that share one design of a component need a value inside all of their boxes in the component coordinates. The
//! boxes are exact, so an intersection decides sharing without a search. The lesson runs five steps:
//!
//! 1. Box commonality of each component: the patterns whose boxes intersect in every component coordinate, with the
//!    intersection bounds.
//! 2. The assignments of each component whose groups all equal such patterns, with packed bounds.
//! 3. Greedy box grouping of each component: a quick alternative without optimization. It gives the minimum group
//!    count only for a one-variable component.
//! 4. Exhaustive optimization of the assignments of both components, components in order, with one shared budget of
//!    processed assignments and the illustrative cost `k / 6 + sum_g n_g ||x_g|| / (0.8 sqrt(2))`.
//! 5. Analytic reference: every box lies in the nonnegative orthant, so each group term `n_g ||x_g||` is smallest at
//!    the lower corner of the group's intersection box. The cost at the packed lower bounds is the exact minimum of an
//!    assignment. A verified cost below it is impossible, and the lesson stops with an error if it sees one.
//!
//! A plain run saves `Console Output.txt` and `box_family_designs.svg` (the component-1 boxes and the verified group
//! designs of each costed component-1 assignment) into a new run folder
//! `RESULTS/product_family_box_optimization/YYYY-MM-DD_HH-MM-SS` below the current folder, then opens the figure index.
//! `--no-show` saves without opening the index, `--no-save` writes no file, and `--output DIRECTORY` replaces `RESULTS`
//! as the parent of the run folder. Options: `--number-variants N` (1 to 6, default 3), `--evaluation-budget N`
//! (processed assignments across both components, component 1 first; default 4), and `--solver-iterations N` (iteration
//! limit of sequential quadratic programming in each cost subproblem; default 5). `--help` lists them.
//!
//! Printed product and component numbers are one-based ("product 1", "component 1"). Arrays, pattern masks,
//! coordinate indices, and assignment group labels are zero-based, as the library returns them; mask `101` selects
//! products 1 and 3.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;

use designopt_core::{DesignBox, DesignOptError, Result, format_general};
use designopt_examples::product_family_demos::{
    BOX_COMPONENTS, BOX_LOWER, BOX_UPPER, MARKER_SHAPES, analytic_minimum_cost, box_family_cost,
    checked_count, four_significant_digits, group_labels, item_pattern, legend_height,
    pattern_mask, rectangle, scientific, stop_reason_name,
};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::style::{FigureColumn, FigureShape, GOOD_COLOR, item_color};
use designopt_plotting::{
    AxesOptions, FigureOptions, OverlayGeometry, OverlayLayer, OverlayOptions, overlay_svg,
};
use designopt_sso::family::{
    AssignmentScheme, ContinuousSearchMethod, ContinuousSearchOptions, FamilyExecution,
    FamilyOptimizationOptions, PreparedFamilyAssignment, box_commonality, group_boxes,
    optimize_box_product_family_exhaustive, vectors_for_assignment_schemes,
};
use ndarray::{Array1, Array2, ArrayView1, Axis};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Domain message of `--number-variants`.
const VARIANTS_MESSAGE: &str = "--number-variants must be an integer from 1 through 6";
/// Domain message of `--evaluation-budget`.
const BUDGET_MESSAGE: &str = "evaluation_budget must be a nonnegative integer";
/// Domain message of `--solver-iterations`.
const ITERATIONS_MESSAGE: &str = "solver_iterations must be a positive integer";
/// Labeled legend entries of the default run: three product boxes and one component-1 assignment.
const DEFAULT_LEGEND_ENTRIES: usize = 4;

/// Command-line inputs of the lesson.
struct Arguments {
    /// Number of products, 1 to 6.
    number_variants: usize,
    /// Processed assignments across both components.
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
    let (mut number_variants, mut evaluation_budget, mut solver_iterations) = (3, 4, 5);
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
                "Box product-family optimization\n\n\
                 --number-variants N        Number of products, 1 to 6 (default 3)\n\
                 --evaluation-budget N      Processed assignments across both components (default 4)\n\
                 --solver-iterations N      Iteration limit of each native SQP solve, at least 1 (default 5)\n\
                 --no-show                  Save the run folder, but do not open the figure index\n\
                 --no-save                  Write no file (no run folder, no figure)\n\
                 --output DIRECTORY         Create the run folder below DIRECTORY instead of RESULTS"
            );
            return Ok(None);
        }
        let (target, accepted, message) = match flag.as_ref() {
            "--number-variants" => (&mut number_variants, 1..=6, VARIANTS_MESSAGE),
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

/// Return a vector as text in the shortest general format with up to six significant digits, such as `"(0.2, 0.5)"`.
fn point(values: ArrayView1<'_, f64>) -> String {
    let coordinates: Vec<String> = values
        .iter()
        .map(|value| format_general(*value, 6))
        .collect();
    format!("({})", coordinates.join(", "))
}

/// Return `values` (row-major) as a matrix of `shape`, or a numerical error when the count does not match.
fn matrix(shape: (usize, usize), values: Vec<f64>) -> Result<Array2<f64>> {
    Array2::from_shape_vec(shape, values)
        .map_err(|error| DesignOptError::Numerical(error.to_string()))
}
/// Find the shareable groups of product boxes, optimize the assignments of both components, and check every verified
/// cost against its analytic minimum.
///
/// Default result (3 products): component 1 has only the three singleton patterns (the `x2` intervals are disjoint),
/// so its one assignment is `(0, 1, 2)`. Component 2 has five patterns and three assignments. The four assignments
/// use the default budget of 4 exactly, and the solver reaches each analytic minimum at the lower corners. With six
/// products, component 1 has 37 assignments; the budget stops it after 4 (`evaluation-budget`), and component 2 gets
/// no assignment of the shared budget: it reports `evaluation-budget` with 0 processed assignments.
///
/// Limits: the cost is illustrative. Solver termination is no proof of a global optimum; here only the analytic
/// reference proves it. The greedy grouping does not optimize the cost.
fn main() -> Result<()> {
    let Some(arguments) = arguments()? else {
        return Ok(());
    };
    let count = arguments.number_variants;
    let mut run = arguments.run;
    // Show library INFO records in the console.
    run.log_level = log::LevelFilter::Info;
    let out = run.start()?;
    let boxes: Vec<DesignBox> = (0..count)
        .map(|index| {
            DesignBox::new(
                Array1::from(BOX_LOWER[index].to_vec()),
                Array1::from(BOX_UPPER[index].to_vec()),
            )
        })
        .collect::<Result<_>>()?;
    for (index, bounds) in boxes.iter().enumerate() {
        say!(
            out,
            "product {}: box {} to {}",
            index + 1,
            point(bounds.lower().view()),
            point(bounds.upper().view())
        );
    }
    let components: Vec<Vec<usize>> = BOX_COMPONENTS
        .iter()
        .map(|indices| indices.to_vec())
        .collect();

    // Steps 1 and 2: the feasible patterns of each component and their assignments with packed bounds (value inputs
    // 0 and 1).
    let commonality = box_commonality(&boxes, Some(&components), None, None, None)?;
    let mut patterns = Vec::new();
    let mut lower = Vec::new();
    let mut upper = Vec::new();
    for (result, coordinates) in commonality.iter().zip(&components) {
        // `box_commonality` lists every tested pattern. An empty intersection (`None`) is infeasible and left out, so
        // the lesson lists the feasible patterns only; the library order of the others stays.
        let mut rows = Vec::new();
        let mut low = Vec::new();
        let mut high = Vec::new();
        for entry in &result.entries {
            if let Some(intersection) = &entry.intersection {
                rows.push(entry.pattern.clone());
                low.extend(intersection.lower().iter().copied());
                high.extend(intersection.upper().iter().copied());
            }
        }
        let shape = (rows.len(), coordinates.len());
        lower.push(matrix(shape, low)?);
        upper.push(matrix(shape, high)?);
        patterns.push(rows);
    }
    let vectorization = vectors_for_assignment_schemes(
        &[count, count],
        &patterns,
        &[
            lower.iter().map(|matrix| matrix.view()).collect(),
            upper.iter().map(|matrix| matrix.view()).collect(),
        ],
        None,
    )?;
    for (number, (component, coordinates)) in vectorization.iter().zip(&components).enumerate() {
        say!(
            out,
            "Component {} (coordinates {}): {} feasible patterns",
            number + 1,
            group_labels(coordinates),
            patterns[number].len()
        );
        for (row, pattern) in patterns[number].iter().enumerate() {
            say!(
                out,
                "  {}: {} to {}",
                pattern_mask(pattern),
                point(lower[number].row(row)),
                point(upper[number].row(row))
            );
        }
        let labels: Vec<String> = component
            .assignments
            .iter()
            .map(|assignment| group_labels(assignment.groups()))
            .collect();
        let noun = if labels.len() == 1 {
            "assignment"
        } else {
            "assignments"
        };
        say!(out, "  {} {noun}: {}", labels.len(), labels.join(", "));
    }

    // Step 3: the greedy grouping, a quick alternative without optimization.
    let heuristic = group_boxes(&boxes, Some(&components))?;

    // Step 4: optimize the assignments of both components with one shared budget. The prepared bounds are the group
    // intersections, so each solve starts at their midpoint. Sequential quadratic programming draws nothing;
    // the seeded generator only satisfies the signature. The method is named explicitly, because the `Default` of
    // `ContinuousSearchOptions` is differential evolution.
    let assignments: Vec<Vec<AssignmentScheme>> = vectorization
        .iter()
        .map(|component| component.assignments.clone())
        .collect();
    let mut executions = Vec::new();
    let mut packed_lower: Vec<BTreeMap<AssignmentScheme, Array1<f64>>> = Vec::new();
    for component in &vectorization {
        let mut prepared = BTreeMap::new();
        let mut lowers = BTreeMap::new();
        for (assignment, values) in component
            .assignments
            .iter()
            .zip(&component.values_by_assignment)
        {
            prepared.insert(
                assignment.clone(),
                PreparedFamilyAssignment {
                    bounds: Some(DesignBox::new(values[0].clone(), values[1].clone())?),
                    initial_design: None,
                    ..Default::default()
                },
            );
            lowers.insert(assignment.clone(), values[0].clone());
        }
        executions.push(FamilyExecution {
            prepared_assignments: prepared,
            ..Default::default()
        });
        packed_lower.push(lowers);
    }
    let optimization = optimize_box_product_family_exhaustive(
        &boxes,
        &components,
        Some(&assignments),
        &FamilyOptimizationOptions {
            evaluation_budget: Some(arguments.evaluation_budget),
            continuous: ContinuousSearchOptions {
                method: ContinuousSearchMethod::SequentialQuadraticProgramming,
                maximum_iterations: arguments.solver_iterations,
                ..Default::default()
            },
            ..Default::default()
        },
        &mut ChaCha8Rng::seed_from_u64(4),
        box_family_cost,
        None,
        None,
        &mut executions,
    )?;

    // Step 5: compare every verified cost with its analytic minimum.
    for (number, (component, schemes)) in
        optimization.components.iter().zip(&assignments).enumerate()
    {
        say!(out, "Component {} verified costs:", number + 1);
        let candidates = component.candidates.as_deref().unwrap_or_default();
        if candidates.is_empty() {
            say!(out, "  no assignment processed");
        }
        for candidate in candidates {
            let groups = group_labels(candidate.assignment.groups());
            let Some(cost) = candidate
                .cost
                .filter(|cost| cost.is_finite() && candidate.design.is_some())
            else {
                say!(out, "  groups {groups}: no verified design");
                continue;
            };
            let minimum = analytic_minimum_cost(
                packed_lower[number][&candidate.assignment].view(),
                &candidate.assignment,
            )?;
            if cost < minimum - 1e-9 {
                return Err(DesignOptError::Numerical(
                    "a verified cost must not fall below the analytic minimum".into(),
                ));
            }
            say!(
                out,
                "  groups {groups}: verified cost {cost:.6}, analytic minimum {minimum:.6}, difference {}",
                scientific(cost - minimum, 2)
            );
        }
        say!(
            out,
            "Component {}: {}, {} of {} assignments processed",
            number + 1,
            stop_reason_name(component.stop_reason),
            candidates.len(),
            schemes.len()
        );
    }
    for (number, (grouping, component)) in
        heuristic.iter().zip(&optimization.components).enumerate()
    {
        let shared: Vec<String> = grouping
            .shared_boxes
            .iter()
            .map(|bounds| {
                format!(
                    "{} to {}",
                    point(bounds.lower().view()),
                    point(bounds.upper().view())
                )
            })
            .collect();
        // Only candidates with a finite cost count for the smallest group count.
        let smallest = component
            .candidates
            .iter()
            .flatten()
            .filter(|candidate| candidate.cost.is_some())
            .map(|candidate| candidate.assignment.number_of_groups())
            .min()
            .map_or_else(|| "none processed".to_owned(), |groups| groups.to_string());
        say!(
            out,
            "Greedy grouping of component {}: {}, {} groups (smallest group count of the processed assignments: \
             {smallest}); shared boxes {}",
            number + 1,
            group_labels(grouping.assignment.groups()),
            grouping.assignment.number_of_groups(),
            shared.join(", ")
        );
    }
    say!(
        out,
        "Limits: the cost is illustrative. Solver termination is no proof of a global optimum; here only the analytic \
         reference proves it. The greedy grouping does not optimize the cost."
    );

    // The figure: the component-1 boxes and the verified group designs of each costed component-1 assignment.
    if out.folder().is_some() {
        let mut layers = Vec::new();
        for (index, bounds) in boxes.iter().enumerate() {
            layers.push(OverlayLayer {
                label: format!("product {}", index + 1),
                color: item_color(index),
                geometry: OverlayGeometry::Polygon {
                    vertices: rectangle(
                        [bounds.lower()[0], bounds.lower()[1]],
                        [bounds.upper()[0], bounds.upper()[1]],
                    ),
                    fill_opacity: 0.15,
                    outline: Some(item_pattern(index)),
                    line_width: 1.5,
                },
            });
        }
        let costed = optimization.components[0]
            .candidates
            .iter()
            .flatten()
            .filter_map(|candidate| {
                let cost = candidate.cost.filter(|cost| cost.is_finite())?;
                Some((candidate, candidate.design.as_ref()?, cost))
            });
        for (number, (candidate, design, cost)) in costed.enumerate() {
            let points = design
                .view()
                .into_shape_with_order((design.len() / 2, 2))
                .map_err(|error| DesignOptError::Numerical(error.to_string()))?
                .axis_iter(Axis(0))
                .map(|block| [block[0], block[1]])
                .collect();
            layers.push(OverlayLayer {
                label: format!(
                    "groups {}: cost {}",
                    group_labels(candidate.assignment.groups()),
                    four_significant_digits(cost)
                ),
                color: GOOD_COLOR,
                geometry: OverlayGeometry::Markers {
                    points,
                    shape: MARKER_SHAPES[number % MARKER_SHAPES.len()],
                    size: 7.0,
                },
            });
        }
        let labeled = layers
            .iter()
            .filter(|layer| !layer.label.is_empty())
            .count();
        let square = FigureOptions::with_shape(FigureShape::Square, FigureColumn::Full);
        let square_axes = AxesOptions::default();
        let plot = overlay_svg(
            &layers,
            &OverlayOptions::default(),
            &FigureOptions {
                title: "Component 1 boxes and verified shared designs".into(),
                height: legend_height(square.height, labeled, DEFAULT_LEGEND_ENTRIES),
                ..square
            },
            &AxesOptions {
                x_label: "x1".into(),
                y_label: "x2".into(),
                x_limits: Some((0.0, 1.0)),
                y_limits: Some((0.0, 1.0)),
                equal_aspect: Some(true),
                ..square_axes.clone()
            },
        )?;
        out.write_svg("box_family_designs.svg", &plot)?;
    }
    out.finish()
}
