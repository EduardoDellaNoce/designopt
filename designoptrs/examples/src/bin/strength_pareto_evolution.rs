//! See why the Strength Pareto Evolutionary Algorithm 2 (SPEA2) updates neighbor distances.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin strength_pareto_evolution`.
//! A plain run saves `Console Output.txt` and `strength_pareto_evolution.svg` below `RESULTS`
//! and opens the figure index. Use `--no-show` to keep it closed. Use `--no-save`
//! to check the calculation without writing files. Use `--help` for all options.
//!
//! Choose a location x between 0 and 8. Minimize its distances to both ends.
//! Moving closer to one end increases the other distance. All six initial locations
//! are nondominated, but the mating archive has only four places.
//!
//! SPEA2 removes one crowded location at a time. Compare distances to the closest
//! neighbor first. For a tie, compare distances to the second neighbor, and so on.
//! Each gap in x changes both objectives by the same amount in opposite directions.
//! The Euclidean distance on this front equals the gap times the square root of two.
//! The tables use gaps because this common factor preserves their order.
//!
//! Three runs select the initial archive with six, five and four places.
//! This isolates both removals before mating. The original gaps put design 4
//! second in line for removal. Removing design 3 doubles its nearest gap.
//! See [the SPEA2 selection rules](mod@designopt_point::population::strength_pareto_evolution).

//!
//! Next, minimize the squared distances to (0, 0) and (1, 0). At each x, y = 0
//! minimizes both costs. Along the segment, reducing one cost increases the other.
//! The exact front satisfies sqrt(f1) + sqrt(f2) = 1. Its dominated area up to (1, 1)
//! is the integral of 2 sqrt(u) - u from zero to one, or 5/6. The area detects gaps.
//! Try eight archive slots. How does the largest gap on the front change?

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::BTreeMap;
use std::fmt::Write;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, item_color};
use designopt_point::population::{
    ParetoProblem, StrengthParetoEvolutionOptions, strength_pareto_evolution,
};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Each location maps to its gaps to the other selected designs, nearest first.
type Gaps = BTreeMap<i32, Vec<i32>>;

/// Read the selected tradeoffs and check that their coordinates support the gap comparison.
fn select(capacity: usize) -> Result<Gaps> {
    let bounds = DesignBox::new(array![0.0], array![8.0])?;
    let initial = array![[0.0], [1.0], [3.0], [4.0], [6.0], [8.0]];
    let mut distances = |x: ArrayView1<'_, f64>| Ok(array![x[0], 8.0 - x[0]]);
    let options = StrengthParetoEvolutionOptions {
        population_size: initial.nrows(),
        archive_size: Some(capacity),
        max_iterations: 0,
        ..Default::default()
    };
    let result = strength_pareto_evolution(
        &mut ParetoProblem::new(&mut distances, &bounds),
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(3),
        &options,
        None,
    )?;
    let mut locations = Vec::new();
    for row in result.archive {
        let x = row.point[0] as i32;
        if row.point[0] != f64::from(x)
            || row.objectives != Some(array![f64::from(x), 8.0 - f64::from(x)])
        {
            return Err(DesignOptError::Numerical(
                "Each design must give the two distances from its integer location.".into(),
            ));
        }
        locations.push(x);
    }
    let mut gaps = Gaps::new();
    for &x in &locations {
        let mut row: Vec<_> = locations
            .iter()
            .filter(|&&y| y != x)
            .map(|y| (x - y).abs())
            .collect();
        row.sort_unstable();
        gaps.insert(x, row);
    }
    if gaps.len() != capacity {
        return Err(DesignOptError::Numerical(
            "The archive must fill each place with a distinct tradeoff.".into(),
        ));
    }
    Ok(gaps)
}

/// Check the gap ranking against the next smaller archive before explaining the two decisions.
fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "Compare two successive removals from the SPEA2 mating archive.",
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
    let controls = StrengthParetoEvolutionOptions {
        population_size: 20,
        archive_size: Some(16),
        max_iterations: 20,
        ..Default::default()
    };
    let full = designopt_point::population::strength_pareto_evolution(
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
    let six = select(6)?;
    let five = select(5)?;
    let four = select(4)?;
    for gaps in [&six, &five, &four] {
        say!(
            out,
            "{} places keep designs {:?}.",
            gaps.len(),
            gaps.keys().collect::<Vec<_>>()
        );
    }
    for (before, after, removed, rank) in [(&six, &five, 3, 4), (&five, &four, 1, 2)] {
        let mut ranking: Vec<_> = before.keys().copied().collect();
        ranking.sort_by_key(|x| &before[x]);
        let decisive_gap = before[&ranking[0]]
            .iter()
            .zip(&before[&ranking[1]])
            .position(|(a, b)| a < b);
        if ranking[0] != removed
            || decisive_gap != Some(rank - 1)
            || !ranking[1..].iter().all(|x| after.contains_key(x))
            || (before.len() == 6 && ranking[1] != 4)
        {
            return Err(DesignOptError::Numerical(
                "Each removal must discard the design with the smallest ordered gaps.".into(),
            ));
        }
    }
    if six[&0][..2] != [1, 3] || six[&4][..2] != [1, 2] || five[&4][..2] != [2, 3] {
        return Err(DesignOptError::Numerical(
            "Removing design 3 must double the nearest gap for design 4.".into(),
        ));
    }
    say!(
        out,
        "Design 3 has the smallest fourth gap among designs 1, 3 and 4."
    );
    say!(
        out,
        "Its removal doubles the nearest gap for design 4. Design 1 goes next."
    );
    if out.folder().is_some() {
        out.write_svg("strength_pareto_evolution.svg", &removals_svg(&six, &five))?;
    }
    Ok(())
}

/// Draw both fronts at the same scale and show the gap that resolves each tie.
fn removals_svg(six: &Gaps, five: &Gaps) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#42566e";
    let blue = "#265c90";
    let [r, g, b] = item_color(3);
    let purple = format!("#{r:02x}{g:02x}{b:02x}");
    let title = "Why design 4 survives the second removal";
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="745" viewBox="0 0 1050 745">
<title>{title}</title>
<desc>After design 3 leaves, the nearest gap for design 4 grows from 1 to 2. Design 1 loses the tie with design 0 on the second gap.</desc>
<rect width="1050" height="745" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="525" y="37" font-size="28">{title}</text>
<g fill="{gray}">
<text x="525" y="69">SPEA2 keeps four of six designs labeled by x. Compare gaps from left to right to break ties.</text>
<text x="525" y="95">The blue ring marks design 4’s nearest gap. The purple disk marks the gap that decides which design leaves.</text>
</g>"#
    );
    for (offset, gaps, removed, rank, heading, change, reason, decision) in [
        (
            0,
            six,
            3,
            4,
            "First, remove design 3",
            "Design 0 leaves the tie at the second gap.",
            "Designs 1, 3 and 4 tie on their first three gaps.",
            "Design 3 has the smallest fourth gap.",
        ),
        (
            525,
            five,
            1,
            2,
            "Next, remove design 1",
            "Removing 3 raises design 4’s nearest gap from 1 to 2.",
            "Only designs 0 and 1 still have a gap of 1.",
            "Design 1 has the smaller second gap.",
        ),
    ] {
        write!(
            svg,
            r##"<g transform="translate({offset} 0)">
<text x="272" y="138" font-size="22">{heading}</text>
<text x="272" y="623">Distance to 0 (x)</text>
<text transform="translate(24 366) rotate(-90)">Distance to 8 (8 − x)</text>
<text x="262" y="663">{change}</text>
<text x="262" y="689">{reason}</text>
<text x="262" y="715">{decision}</text>
<path d="M80 174V558H464" fill="none" stroke="#c1ced9" stroke-width="1.3"/>
<path d="M80 174L464 558" stroke="#b4c1ce" stroke-width="2"/>"##
        )
        .unwrap();
        for tick in [0, 2, 4, 6, 8] {
            write!(
                svg,
                r##"<g fill="{gray}" font-size="16">
<path d="M{} 558v6M80 {}h-6" stroke="#aebcca" stroke-width="1.3"/>
<text x="{}" y="592">{tick}</text>
<text x="54" y="{}">{tick}</text></g>"##,
                80 + tick * 48,
                558 - tick * 48,
                80 + tick * 48,
                564 - tick * 48
            )
            .unwrap();
        }
        let gap = gaps[&4][0];
        let neighbor = *gaps.keys().find(|&&x| (4 - x).abs() == gap).unwrap();
        let unit = if gap == 1 { "unit" } else { "units" };
        let delta = 48 * (neighbor - 4);
        write!(
            svg,
            r#"<g fill="{blue}">
<path d="M272 366l{delta} {delta}" stroke="{blue}" stroke-width="5"/>
<text x="364" y="207">Nearest gap for design 4</text>
<text x="364" y="232">{gap} {unit} to design {neighbor}</text>
<path d="M350 244L{} {}" stroke="{blue}" stroke-width="1.8"/>
<circle cx="{}" cy="{}" r="3.5"/></g>"#,
            272 + delta / 2,
            366 + delta / 2,
            272 + delta / 2,
            366 + delta / 2
        )
        .unwrap();
        for &x in gaps.keys() {
            let (mark, color) = if x == removed {
                (
                    r#"<path d="M-10 -5L-5 -10L0 -5L5 -10L10 -5L5 0L10 5L5 10L0 5L-5 10L-10 5L-5 0Z"/>"#,
                    purple.as_str(),
                )
            } else if x == 4 {
                (r#"<path d="M0 -12L12 0L0 12L-12 0Z"/>"#, blue)
            } else {
                (r#"<circle r="8"/>"#, ink)
            };
            write!(
                svg,
                r#"<g transform="translate({} {})" fill="{color}">
<g stroke="white" stroke-width="1.5">{mark}</g>
<text x="18" y="-10" font-size="21">{x}</text></g>"#,
                80 + 48 * x,
                174 + 48 * x
            )
            .unwrap();
        }

        // Include all first-gap ties, even when a later column rules them out.
        let rows: Vec<_> = gaps
            .iter()
            .filter(|&(&x, distances)| x == 4 || distances[0] == gaps[&removed][0])
            .collect();
        let separated = gaps[&4][0] != gaps[&removed][0];
        let padding = if separated { 15 } else { 0 };
        write!(
            svg,
            r##"<rect x="94" y="397" width="36" height="{}" fill="#edf2f7"/>
<text x="94" y="384" text-anchor="start" fill="{gray}">Nearest gaps in x</text>
<path d="M94 427H{}" stroke="#aebcca" stroke-width="1.4"/>"##,
            31 + 31 * rows.len() + padding,
            130 + rank * 42
        )
        .unwrap();
        if separated {
            svg.push_str(r##"<path d="M94 498H214" stroke="#aebcca" stroke-width="1.4" stroke-dasharray="5 4"/>"##);
        }
        for (col, label) in ["x", "1st", "2nd", "3rd", "4th"][..=rank]
            .iter()
            .enumerate()
        {
            write!(
                svg,
                r#"<text x="{}" y="419" fill="{gray}" font-size="17">{label}</text>"#,
                112 + col * 42
            )
            .unwrap();
        }
        svg.push_str(r#"<g font-size="20">"#);
        for (row, (&x, distances)) in rows.into_iter().enumerate() {
            let y = 444 + row * 31 + if x == 4 { padding } else { 0 };
            let color = if x == removed {
                purple.as_str()
            } else if x == 4 {
                blue
            } else {
                ink
            };
            write!(
                svg,
                r#"<text x="112" y="{}" fill="{color}">{x}</text>"#,
                y + 7
            )
            .unwrap();
            for (col, gap) in distances[..rank].iter().enumerate() {
                let center = 154 + col * 42;
                let mut fill = color;
                if x == 4 && col == 0 {
                    write!(svg, r#"<circle cx="{center}" cy="{y}" r="12" fill="white" stroke="{blue}" stroke-width="2"/>"#).unwrap();
                } else if x == removed && col + 1 == rank {
                    write!(
                        svg,
                        r#"<circle cx="{center}" cy="{y}" r="13" fill="{color}"/>"#
                    )
                    .unwrap();
                    fill = "white";
                }
                write!(
                    svg,
                    r#"<text x="{center}" y="{}" fill="{fill}">{gap}</text>"#,
                    y + 7
                )
                .unwrap();
            }
        }
        svg.push_str("</g></g>");
    }
    svg.push_str("</g></svg>");
    SvgPlot {
        svg,
        plotted: six.len() + five.len(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
