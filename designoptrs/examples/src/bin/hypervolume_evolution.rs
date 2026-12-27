//! See why hypervolume selection measures one front at a time.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin hypervolume_evolution`.
//! A plain run saves `Console Output.txt` and `hypervolume_evolution.svg` below `RESULTS`
//! and opens the figure index. Use `--no-show` to keep it closed. Use `--no-save`
//! to check the calculation without writing files. Use `--help` for all options.
//!
//! Four integer choices give four pairs of costs. Both costs should be small.
//! The S metric selection evolutionary multiobjective algorithm (SMS-EMOA)
//! adds a child to three parents. One of these four designs must leave.
//!
//! Each pair covers a rectangle up to the reference point. In two objectives,
//! hypervolume is the area of the union of these rectangles. Removing a design
//! loses only its exclusive area. The first front covers the entire square.
//! Including it would give designs A, B and C zero exclusive area. Within the
//! worst front, removing A costs one square unit. Removing B would cost nine
//! and removing the child C would cost two.
//! See [`designopt_point::population::hypervolume_evolution()`] for the selection rule.

//!
//! Next, minimize the squared distances to (0, 0) and (1, 0). At each x, y = 0
//! minimizes both costs. Along the segment, reducing one cost increases the other.
//! The exact front satisfies sqrt(f1) + sqrt(f2) = 1. Its dominated area up to (1, 1)
//! is the integral of 2 sqrt(u) - u from zero to one, or 5/6. The area detects gaps.
//! Try a more distant reference. How do the extreme designs change?

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::{SvgPlot, style::FONT_FAMILY};
use designopt_point::multiobjective::hypervolume_contributions;
use designopt_point::population::{
    HypervolumeEvolutionOptions, ParetoProblem, hypervolume_evolution,
};
use ndarray::{Array2, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Compare the observed deletion with the areas for the complete population.
fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "Compare exclusive areas in the full population and the worst front.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    explain_steps(&out)?;

    // Let the solver sample its own initial population for the full search.
    let domain = DesignBox::new(array![0., -0.5], array![1., 0.5])?;
    let mut distances = |x: ArrayView1<'_, f64>| {
        Ok(designopt_examples::pareto_search_demo::distance_objectives(
            x,
        ))
    };
    let mut search = designopt_point::population::ParetoProblem::new(&mut distances, &domain);
    let controls = HypervolumeEvolutionOptions {
        population_size: 16,
        hypervolume_reference_point: Some(array![1.3, 1.3]),
        max_iterations: 150,
        ..Default::default()
    };
    let full = designopt_point::population::hypervolume_evolution(
        &mut search,
        None,
        &mut ChaCha8Rng::seed_from_u64(7),
        &controls,
        None,
    )?;
    designopt_examples::pareto_search_demo::show_distance_archive(&out, &full)?;
    out.finish()
}

fn explain_steps(out: &designopt_examples::RunOutput) -> Result<()> {
    let table = array![[0., 0.], [2., 6.], [3., 3.], [6., 1.]];
    let mut costs = |x: ArrayView1<'_, f64>| Ok(table.row(x[0] as usize).to_owned());
    let bounds = DesignBox::new(array![0.], array![3.])?;
    let mut problem = ParetoProblem::new(&mut costs, &bounds);
    problem.integer_variables = vec![0];
    let options = HypervolumeEvolutionOptions {
        population_size: 3,
        max_iterations: 1,
        hypervolume_reference_point: Some(array![7., 7.]),
        mutation_index: 0.0,
        ..Default::default()
    };
    let result = hypervolume_evolution(
        &mut problem,
        Some(array![[0.], [1.], [2.]].view()),
        &mut ChaCha8Rng::seed_from_u64(5),
        &options,
        None,
    )?;
    let [step] = result.history.as_slice() else {
        return Err(DesignOptError::Numerical(
            "Expected one completed generation.".into(),
        ));
    };
    let parents = result
        .initial_population
        .as_ref()
        .expect("retained parents");
    let child = step.offspring.as_ref().expect("retained child");
    let survivors = result
        .final_population
        .as_ref()
        .expect("retained survivors");
    let (Some(reference), Some(areas)) = (&step.reference_point, &step.contributions) else {
        return Err(DesignOptError::Numerical(
            "Expected a comparison by exclusive area.".into(),
        ));
    };
    let mut combined = Array2::zeros((4, 2));
    for (mut row, design) in combined
        .rows_mut()
        .into_iter()
        .zip(parents.iter().chain([child]))
    {
        row.assign(design.objectives.as_ref().expect("finite costs"));
    }
    let full = hypervolume_contributions(combined.view(), reference.view(), None, None)?
        .ok_or_else(|| DesignOptError::Numerical("The combined areas are unavailable.".into()))?;
    if !(combined == table
        && step.candidate_indices.as_deref() == Some(&[1, 2, 3])
        && step.removed_index == 1
        && *reference == array![7., 7.]
        && *areas == array![1., 9., 2.]
        && full.iter().skip(1).all(|&area| area == 0.0)
        && survivors.iter().map(|row| row.point[0]).eq([0., 2., 3.])
        && result.archive.len() == 1
        && result.archive[0].point[0] == 0.0)
    {
        return Err(DesignOptError::Numerical(
            "Expected child C to replace A in the worst front.".into(),
        ));
    }

    // Only the next horizontal cost and the preceding vertical cost limit each exclusive box.
    let mut rectangles = Vec::new();
    for (i, &area) in areas.iter().enumerate() {
        let x = combined[[i + 1, 0]];
        let y = combined[[i + 1, 1]];
        let right = if i == 2 {
            reference[0]
        } else {
            combined[[i + 2, 0]]
        };
        let top = if i == 0 {
            reference[1]
        } else {
            combined[[i, 1]]
        };
        if (right - x) * (top - y) != area {
            return Err(DesignOptError::Numerical(
                "The rectangles must match the measured areas.".into(),
            ));
        }
        rectangles.push(Rectangle {
            x,
            y,
            right,
            top,
            area,
            removed: i + 1 == step.removed_index,
        });
    }
    say!(out, "A, B and C each add zero area to the full population.");
    say!(
        out,
        "Their exclusive areas within the worst front are {areas}."
    );
    say!(
        out,
        "Child C replaces A. Only the design at (0, 0) reaches the archive."
    );
    if out.folder().is_some() {
        out.write_svg("hypervolume_evolution.svg", &selection_svg(&rectangles))?;
    }
    Ok(())
}

/// One exclusive rectangle in objective units, with its recorded area and decision.
struct Rectangle {
    x: f64,
    y: f64,
    right: f64,
    top: f64,
    area: f64,
    removed: bool,
}

/// Use the same axis scales for both fronts and both costs.
fn selection_svg(rectangles: &[Rectangle]) -> SvgPlot {
    let title = "SMS-EMOA compares exclusive area only within the worst front";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="660" viewBox="0 0 1080 660">
<title>{title}</title>
<desc>The first front covers the entire square. Within the worst front, the exclusive areas are 1 for A, 9 for B and 2 for child C. A leaves.</desc>
<rect width="1080" height="660" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="#12283d" font-size="17">
<text x="540" y="37" font-size="25">{title}</text>
<text transform="translate(22 376) rotate(-90)">Second cost (minimize)</text>"##
    );
    for (origin, heading, caption) in [
        (
            76,
            "1. Rank the four designs",
            "The design at (0, 0) dominates A, B and C.",
        ),
        (
            598,
            "2. Remove the smallest contributor",
            "Each number is the area lost within the worst front.",
        ),
    ] {
        write!(
            svg,
            r##"<g transform="translate({origin} 586)">
<text x="210" y="-505" font-size="21">{heading}</text>
<text x="210" y="-478" fill="#465a70">{caption}</text>
<text x="405" y="-433" text-anchor="end">Reference (7, 7)</text>
<text x="210" y="57">First cost (minimize)</text>"##
        )
        .unwrap();
        for tick in 0..=7 {
            let position = tick * 60;
            write!(
                svg,
                r##"<path d="M{position} 0v-420 M0 -{position}h420" stroke="#dfe6ef"/>
<text x="{position}" y="27">{tick}</text>
<text x="-19" y="{}" text-anchor="end">{tick}</text>"##,
                6 - position
            )
            .unwrap();
        }
        svg.push_str("</g>");
    }

    svg.push_str(
        r##"<g transform="translate(76 586)">
<rect y="-420" width="420" height="420" fill="#dfe9f3" stroke="#748ea7" stroke-width="1.5"/>
<rect x="-8" y="-8" width="16" height="16" fill="#12283d" stroke="white" stroke-width="2"/>
<g text-anchor="start">
<text x="15" y="-42" font-size="18">First front (0, 0)</text>
<text x="15" y="-16">This design covers the entire square.</text>
<text x="24" y="-278" font-size="19" fill="#465a70">A, B and C form the worst front.</text>
<text x="24" y="-250" fill="#465a70">Each adds zero area in the full population.</text>
</g></g>
<g transform="translate(598 586)">
<rect x="-8" y="-8" width="16" height="16" fill="#7289a2" stroke="white" stroke-width="2"/>
<rect x="11" y="-35" width="211" height="24" fill="white"/>
<text x="15" y="-17" text-anchor="start" fill="#465a70">First front, not compared</text>"##,
    );
    // The union of the three boxes stays gray where two or more designs overlap.
    for rect in rectangles {
        write!(
            svg,
            r##"<rect x="{}" y="-420" width="{}" height="{}" fill="#e9ebee"/>"##,
            60. * rect.x,
            60. * (7. - rect.x),
            60. * (7. - rect.y)
        )
        .unwrap();
    }
    svg.push_str(r##"<text x="290" y="-385" fill="#465a70">Shared area</text></g>"##);
    let labels = [("A", 88), ("B", 66), ("C (child)", 124)];
    for (rect, (label, text_width)) in rectangles.iter().zip(labels) {
        let x = rect.x * 60.;
        let y = -rect.y * 60.;
        let width = (rect.right - rect.x) * 60.;
        let height = (rect.top - rect.y) * 60.;
        let (decision, edge, fill) = if rect.removed {
            ("Remove", "#962158", "#f5d6e5")
        } else {
            ("Keep", "#1c5985", "#afd9f4")
        };
        write!(svg, r##"<g transform="translate({} {})">
<circle r="7" fill="#465a70" stroke="white" stroke-width="1.5"/>
<text x="-14" y="6" text-anchor="end" font-size="18">{label}</text></g>
<g transform="translate({} {})" fill="{edge}">
<rect y="-{height}" width="{width}" height="{height}" stroke="{edge}" stroke-width="2" fill="{fill}"/>
<text x="{}" y="{}" font-size="26">{}</text>
<rect x="-{}" y="-13" width="{text_width}" height="26" fill="white"/>
<text x="-14" y="6" text-anchor="end" font-size="18">{decision} {label}</text>"##,
            76. + x, 586. + y, 598. + x, 586. + y, width / 2., 8. - height / 2., rect.area, text_width + 11).unwrap();
        if rect.removed {
            write!(
                svg,
                r#"<path d="M-6 -6L6 6M-6 6L6 -6" stroke="{edge}" stroke-width="5"/>"#
            )
            .unwrap();
        } else {
            svg.push_str(r#"<circle r="8" stroke="white" stroke-width="1.5"/>"#);
        }
        svg.push_str("</g>");
    }
    for x in [496, 1018] {
        write!(svg, r#"<path transform="translate({x} 166)" d="M0 -9L9 0L0 9L-9 0Z" stroke="white" stroke-width="1.5"/>"#).unwrap();
    }
    svg.push_str("</g></svg>");
    SvgPlot {
        svg,
        plotted: 4,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
