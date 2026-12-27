//! See how a new neighbor changes a Pareto survival score.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin adaptive_geometry`.
//! A plain run saves `Console Output.txt` and `adaptive_geometry.svg` below `RESULTS`
//! and opens the figure index. Use `--no-show` to keep it closed. Use `--no-save`
//! to check the calculation without writing files. Use `--help` for all options.
//!
//! An integer selects one of five designs from Figure 1 of Panichella (2019),
//! doi:10.1145/3321707.3321839. Both objectives are minimized. The four parents
//! and their child D are all nondominated among the observations. The archive
//! keeps all five designs. Only four can enter the next population.
//!
//! The adaptive geometry estimation multiobjective evolutionary algorithm
//! (AGE-MOEA) protects the extremes A and B. These set the objective scales.
//! C lies on the diagonal at (0.5, 0.5). The fitted exponent p solves
//! `2 * 0.5^p = 1`, so p is one. Each distance adds the absolute changes in
//! the two coordinates. The right angles show how to measure these lengths.
//!
//! Each candidate adds its distances to the two closest designs already selected.
//! It divides this sum by its distance to the ideal point (0, 0). The largest
//! score wins. This example reconstructs the provisional scores and checks
//! each winner against the recorded survivors. A and B are equally far from C.
//! The right panel shows B as the second neighbor after D enters.
//! See [`designopt_point::population`] for the general rule.

//!
//! Next, minimize the squared distances to (0, 0) and (1, 0). At each x, y = 0
//! minimizes both costs. Along the segment, reducing one cost increases the other.
//! The exact front satisfies sqrt(f1) + sqrt(f2) = 1. Its dominated area up to (1, 1)
//! is the integral of 2 sqrt(u) - u from zero to one, or 5/6. The area detects gaps.
//! Compare the first and last fitted exponents. Do they approach 0.5?

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{Capabilities, RunOptions, say};
use designopt_plotting::{SvgPlot, style::FONT_FAMILY};
use designopt_point::population::{
    ParetoProblem, ParetoSearchOptions, ParetoSurvival, PopulationFeasibilityOptions,
    pareto_search_with_domain,
};
use ndarray::{Array1, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Return the length of a horizontal and a vertical segment between two designs.
fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).abs() + (a[1] - b[1]).abs()
}

/// Reconstruct the score of one interior design for the fitted exponent of one.
fn score(point: [f64; 2], selected: &[[f64; 2]]) -> f64 {
    let mut gaps: Vec<_> = selected
        .iter()
        .map(|&other| distance(point, other))
        .collect();
    gaps.sort_by(f64::total_cmp);
    (gaps[0] + gaps[1]) / distance(point, [0.0, 0.0])
}

fn main() -> Result<()> {
    let Some(run) = RunOptions::from_env(
        env!("CARGO_BIN_NAME"),
        Capabilities {
            diagnostics: false,
            figures: true,
        },
        "Inspect two survival decisions in a Pareto search with adaptive geometry.",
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
    let controls = ParetoSearchOptions {
        population_size: 20,
        survival: ParetoSurvival::AdaptiveGeometry,
        max_iterations: 20,
        ..Default::default()
    };
    let full = designopt_point::population::pareto_search_with_domain(
        &mut search,
        None,
        &mut ChaCha8Rng::seed_from_u64(7),
        &controls,
        &designopt_point::population::PopulationFeasibilityOptions::default(),
        None,
    )?;
    designopt_examples::pareto_search_demo::show_distance_archive(&out, &full)?;
    out.finish()
}

fn explain_steps(out: &designopt_examples::RunOutput) -> Result<()> {
    // The catalog follows increasing first objective. The four parents omit D.
    let catalog = [[0.0, 1.0], [0.2, 0.7], [0.5, 0.5], [0.9, 0.25], [1.0, 0.0]];
    let mut objective =
        |x: ArrayView1<'_, f64>| Ok(Array1::from_vec(catalog[x[0] as usize].to_vec()));
    let bounds = DesignBox::new(array![0.0], array![4.0])?;
    let mut problem = ParetoProblem::new(&mut objective, &bounds);
    problem.integer_variables = vec![0];
    let options = ParetoSearchOptions {
        survival: ParetoSurvival::AdaptiveGeometry,
        population_size: 4,
        offspring_size: Some(1),
        max_iterations: 1,
        ..Default::default()
    };
    let result = pareto_search_with_domain(
        &mut problem,
        Some(array![[0.0], [2.0], [3.0], [4.0]].view()),
        &mut ChaCha8Rng::seed_from_u64(30),
        &options,
        &PopulationFeasibilityOptions::default(),
        None,
    )?;
    let record = &result.history[0];
    let mut front: Vec<_> = result
        .archive
        .iter()
        .map(|row| {
            let pair = row.objectives.as_ref().expect("finite archive objectives");
            [pair[0], pair[1]]
        })
        .collect();
    front.sort_by(|x, y| x[0].total_cmp(&y[0]));
    let offspring = record.offspring.as_ref().expect("retained child");
    if front != catalog || offspring[0].point[0] != 1.0 || record.geometry_exponent != Some(1.0) {
        return Err(DesignOptError::Numerical(
            "The four parents and D must give the illustrated flat fit.".into(),
        ));
    }
    let [a, d, c, f, b] = front.try_into().expect("five designs");
    let before = [d, c, f].map(|point| score(point, &[a, b]));
    let after = [c, f].map(|point| score(point, &[a, b, d]));
    let survivors = record.population.as_ref().expect("retained population");
    let scores = record.survival_scores.as_ref().expect("adaptive scores");
    if !(before[0] > before[1].max(before[2])
        && after[0] > after[1]
        && survivors
            .iter()
            .map(|row| row.point[0])
            .eq([0.0, 4.0, 1.0, 2.0])
        && (scores[2] - before[0]).abs() < 1e-12
        && (scores[3] - after[0]).abs() < 1e-12)
    {
        return Err(DesignOptError::Numerical(
            "The recorded winners and scores must agree with the distances.".into(),
        ));
    }

    say!(out, "The first front gives exponent p = 1.");
    say!(
        out,
        "D scores {:.2}, ahead of C at {:.2} and F at {:.2}.",
        scores[2],
        before[1],
        before[2]
    );
    say!(
        out,
        "With D included, C scores {:.2} and F scores {:.2}.",
        scores[3],
        after[1]
    );
    say!(
        out,
        "The population keeps A, B, D and C. The archive also keeps F."
    );
    if out.folder().is_some() {
        let figure = neighbors_svg([a, d, c, f, b], before, after);
        out.write_svg("adaptive_geometry.svg", &figure)?;
    }
    Ok(())
}

/// Show both measurements on identical axes. The paths add horizontal and vertical gaps.
fn neighbors_svg([a, d, c, f, b]: [[f64; 2]; 5], before: [f64; 3], after: [f64; 2]) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#42566e";
    let blue = "#225e99";
    let purple = "#95205f";
    let title = "A closer neighbor lowers C’s survival score";
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="698" viewBox="0 0 1020 698">
<title>{title}</title>
<desc>C initially measures distances of one to both A and B. Choosing D replaces one of these distances with a half. C still wins the final place ahead of F.</desc>
<rect width="1020" height="698" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="510" y="36" font-size="28">{title}</text>
<text x="510" y="68" fill="{gray}" font-size="19">Filled markers show selected designs. Add the distances from C to the two nearest selected designs.</text>
<text x="510" y="96" fill="{gray}" font-size="19">Divide by C’s distance to the ideal point, 0.5 <tspan stroke="{gray}" stroke-width="0.6">+</tspan> 0.5 <tspan stroke="{gray}" stroke-width="0.6">=</tspan> 1.</text>
<g transform="translate(0 28)">"#
    );
    let x = |v: f64| 336.0 * v;
    let y = |v: f64| 480.0 - 336.0 * v;
    let (cx, cy) = (x(c[0]), y(c[1]));
    let common = distance(c, b);
    let radius = distance(c, [0.0, 0.0]);
    for (offset, heading, neighbor, color, value, caption, caption_color) in [
        (
            104,
            "Before D joins, C uses A and B",
            a,
            blue,
            before[1],
            format!(
                "D scores highest at {:.2}, ahead of C ({:.2}) and F ({:.2}).",
                before[0], before[1], before[2]
            ),
            purple,
        ),
        (
            596,
            "After D joins, C uses D and B",
            d,
            purple,
            after[0],
            format!(
                "C beats F, {:.1} to {:.1}, for the last place.",
                after[0], after[1]
            ),
            blue,
        ),
    ] {
        write!(
            svg,
            r#"<g transform="translate({offset} 0)">
<text x="168" y="111" font-size="21">{heading}</text>
<g font-size="16" fill="{gray}">"#
        )
        .unwrap();
        for tick in [0.0, 0.25, 0.5, 0.75, 1.0] {
            let (tx, ty) = (x(tick), y(tick));
            write!(
                svg,
                r##"<path d="M{tx} 130V494 M-14 {ty}H350" stroke="#e0e5eb" fill="none"/>
<text x="{tx}" y="513">{tick}</text>
<text x="-20" y="{}" text-anchor="end">{tick}</text>"##,
                ty + 5.0
            )
            .unwrap();
        }
        let (nx, ny) = (x(neighbor[0]), y(neighbor[1]));
        let gap = format!("{:.1}", distance(c, neighbor));
        let gap = gap.trim_end_matches(".0");
        let diamond = if neighbor == d { purple } else { "white" };
        let label_y = if neighbor == d { 266 } else { 212 };
        write!(svg, r#"</g>
<text x="168" y="540">First objective f<tspan dy="4" font-size="13">1</tspan></text>
<text transform="translate(-69 312) rotate(-90)">Second objective f<tspan dy="4" font-size="13">2</tspan></text>
<path d="M{cx} {cy}V{ny}H{nx}" stroke="{color}" fill="none" stroke-width="4"/>
<path d="M{cx} {cy}V{}H{}" stroke="{blue}" fill="none" stroke-width="4"/>
<text x="186" y="{label_y}" text-anchor="start" fill="{color}">Distance {gap}</text>
<text x="186" y="444" text-anchor="start" fill="{blue}">Distance {common}</text>
<rect x="{}" y="{}" width="15" height="15" stroke="white" stroke-width="2" fill="{ink}"/>
<rect x="{}" y="{}" width="15" height="15" stroke="white" stroke-width="2" fill="{ink}"/>
<circle cx="{cx}" cy="{cy}" r="7" stroke="{blue}" stroke-width="2.5" fill="white"/>
<circle cx="{}" cy="{}" r="7" stroke="{gray}" stroke-width="2.5" fill="white"/>
<path transform="translate({} {})" d="M0 -10L10 0L0 10L-10 0Z" fill="{diamond}" stroke="{purple}" stroke-width="2.5"/>
<path d="M-8 480H8M0 472V488" stroke="{gray}" stroke-width="2.5"/>
<rect x="10" y="448" width="95" height="22" fill="white"/>
<text x="12" y="464" text-anchor="start" fill="{gray}">Ideal point</text>"#,
            y(b[1]), x(b[0]), x(a[0])-7.5, y(a[1])-7.5, x(b[0])-7.5, y(b[1])-7.5,
            x(f[0]), y(f[1]), x(d[0]), y(d[1]))
        .unwrap();
        for (point, label, shade, dx, dy) in [
            (a, "A", ink, 0.0, 29.0),
            (b, "B", ink, 0.0, -18.0),
            (c, "C", blue, 22.0, 6.0),
            (d, "D", purple, 0.0, -19.0),
            (f, "F", gray, 0.0, -17.0),
        ] {
            write!(
                svg,
                r#"<text x="{}" y="{}" fill="{shade}" font-size="19">{label}</text>"#,
                x(point[0]) + dx,
                y(point[1]) + dy
            )
            .unwrap();
        }
        write!(svg,r#"<g fill="{blue}" font-size="20">
<rect x="28" y="326" width="88" height="24" fill="white"/>
<rect x="37" y="391" width="20" height="21" fill="white"/>
<rect x="81" y="373" width="55" height="21" fill="white"/>
<text x="72" y="344">C’s score</text>
<text x="47" y="374">{gap} <tspan stroke="{blue}" stroke-width="0.6">+</tspan> {common}</text>
<path d="M14 384H80" stroke="{blue}" stroke-width="1.5"/>
<text x="47" y="408">{radius}</text>
<text x="88" y="390" text-anchor="start"><tspan stroke="{blue}" stroke-width="0.6">=</tspan> {value}</text>
</g>
<text x="168" y="579" font-size="18" fill="{caption_color}">{caption}</text></g>"#).unwrap();
    }
    write!(svg, r#"<g fill="{gray}" font-size="17">
<text x="510" y="620">A and B tie at distance 1 from C. After D joins, using A or B gives C the same score.</text>
<text x="510" y="648">The fitted front shape gives p <tspan stroke="{gray}" stroke-width="0.6">=</tspan> 1, so each distance adds the horizontal and vertical gaps.</text>
</g></g></g></svg>"#).unwrap();
    SvgPlot {
        svg,
        plotted: 10,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
