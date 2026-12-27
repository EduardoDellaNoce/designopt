//! See how an ant selects a center and samples a new design.
//!
//! The cost `(x + y/2)² + 15(y - x/2)²` rises slowly along y = x/2
//! and steeply across it. Seven archived designs lie near this valley.
//! The lowest cost has the highest probability of selection. Both runs use
//! the same seed and draw the second rank as the Gaussian center. Rotation
//! uses extra random draws, so the two displacements also differ.
//!
//! Each standard deviation is 0.85 times the mean absolute distance to the
//! other six designs along that direction. The spread in x and y hides the
//! narrow width of the valley. Rotation uses an offset between two archived
//! designs and its perpendicular. Projecting the offsets onto these axes
//! reveals the small spread across the valley.
//!
//! Each run keeps the seven lowest costs. Only the rotated trial enters
//! the archive here. A different draw can reverse that outcome.
//! See [`designopt_point::population::ant_colony()`] for the sampling rules.
//!
//! Does the first successful trial predict which kernel finds the lowest final cost?
//! Run `cargo run -p designopt-examples --bin ant_colony` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{RunOptions, population_views::show_domain, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, darker_color, item_color};
use designopt_point::population::{
    AntColonyIteration, AntColonyOptions, FeasiblePopulationResult, PopulationDetails,
    PopulationProblem, ant_colony,
};
use ndarray::{Array2, ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Compare one draw from each kernel and check which trial enters the archive.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Compare fixed and rotated sampling directions in ant colony optimization.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = DesignBox::new(array![-3., -3.], array![3., 3.])?;
    let initial = array![
        [-1.8, -0.88],
        [-1.1, -0.38],
        [-0.65, -0.48],
        [0.05, 0.17],
        [0.48, 0.2],
        [1.18, 0.44],
        [1.8, 1.1]
    ];
    let options = AntColonyOptions {
        archive_size: initial.nrows(),
        ants: 1,
        q: 0.32,
        xi: 0.85,
        max_iterations: 70,
        ..Default::default()
    };
    let solve = |rotate| {
        let mut cost = |p: ArrayView1<'_, f64>| {
            let (x, y) = (p[0], p[1]);
            Ok((x + y / 2.).powi(2) + 15. * (y - x / 2.).powi(2))
        };
        ant_colony(
            &mut PopulationProblem::new(&mut cost, &bounds),
            Some(initial.view()),
            &mut ChaCha8Rng::seed_from_u64(589),
            &AntColonyOptions {
                rotate,
                ..options.clone()
            },
            &Default::default(),
            None,
        )
    };
    let fixed = solve(false)?;
    let rotated = solve(true)?;
    explain_steps(&out, &bounds, &options, &fixed, &rotated)?;

    show_domain(
        &out,
        "Ant colony",
        &rotated,
        |x| (x[0] + x[1] / 2.).powi(2) + 15. * (x[1] - x[0] / 2.).powi(2),
        0.,
        None,
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    bounds: &DesignBox,
    options: &AntColonyOptions,
    fixed: &FeasiblePopulationResult,
    rotated: &FeasiblePopulationResult,
) -> Result<()> {
    let a = draw(fixed)?;
    let b = draw(rotated)?;
    let costs: Vec<_> = fixed
        .initial_population
        .as_ref()
        .expect("retained archive")
        .iter()
        .map(|row| row.objective_value.expect("finite cost"))
        .collect();
    let cutoff = costs[costs.len() - 1];
    let unchanged = fixed.history[0].population.as_ref().is_some_and(|rows| {
        rows.len() == costs.len()
            && rows
                .iter()
                .enumerate()
                .all(|(i, row)| row.point == a.starting_population.row(i))
    });
    let replaced = rotated.history[0].population.as_ref().is_some_and(|rows| {
        rows.len() == costs.len()
            && rows.iter().any(|row| row.point == b.trials.row(0))
            && rows
                .iter()
                .all(|row| row.point != b.starting_population.row(costs.len() - 1))
    });
    if !(a.starting_population == b.starting_population
        && a.rank_probabilities == b.rank_probabilities
        && a.center_indices == [1]
        && b.center_indices == [1]
        && b.trial_objectives[0] < cutoff
        && cutoff < a.trial_objectives[0]
        && unchanged
        && replaced)
    {
        return Err(DesignOptError::Numerical(
            "Expected both ants to choose rank 2 and only the rotated trial to enter.".into(),
        ));
    }
    let width = bounds.lengths()[0];
    let ellipses = [
        ellipse(a, width, options.xi)?,
        ellipse(b, width, options.xi)?,
    ];
    say!(
        out,
        "Both ants choose rank 2 at {}. Its draw probability is {:.1}%.",
        a.starting_population.row(1),
        100. * a.rank_probabilities[1]
    );
    say!(out, "A trial must beat the cost at rank 7, {cutoff:.4}.");
    say!(
        out,
        "The fixed-axis trial at {:.3} costs {:.2}. The archive discards it.",
        a.trials.row(0),
        a.trial_objectives[0]
    );
    say!(
        out,
        "The rotated trial at {:.3} costs {:.2}. It replaces the design at rank 7.",
        b.trials.row(0),
        b.trial_objectives[0]
    );
    say!(
        out,
        "Final costs with fixed and rotated axes are {:.4e} and {:.4e}. The history follows the rotated run.",
        fixed
            .objective_value
            .ok_or_else(|| DesignOptError::Numerical(fixed.public_status().as_str().into()))?,
        rotated
            .objective_value
            .ok_or_else(|| DesignOptError::Numerical(rotated.public_status().as_str().into()))?
    );
    if out.folder().is_some() {
        out.write_svg("ant_colony.svg", &sampling_svg(a, b, &costs, ellipses))?;
    }
    Ok(())
}

/// Read the center, directions and trial from the single generation.
fn draw(result: &FeasiblePopulationResult) -> Result<&AntColonyIteration> {
    if let [record, ..] = result.history.as_slice()
        && let Some(PopulationDetails::AntColony(step)) = &record.details
    {
        return Ok(step);
    }
    Err(DesignOptError::Numerical(
        "Expected one recorded ant colony generation.".into(),
    ))
}

/// Check the projected distances and return the two radii and rotation in design coordinates.
fn ellipse(step: &AntColonyIteration, width: f64, xi: f64) -> Result<(f64, f64, f64)> {
    let archive = &step.starting_population;
    let center = archive.row(step.center_indices[0]);
    let axes = Array2::eye(2);
    let directions = step.directions.as_ref().map_or(&axes, |rows| &rows[0]);
    // The box is square, so the two normalized directions keep their angles.
    let radii = &step.standard_deviations.row(0) * width;
    for (i, axis) in directions.outer_iter().enumerate() {
        let total: f64 = archive
            .outer_iter()
            .map(|p| (&p - &center).dot(&axis).abs())
            .sum();
        let mean_distance = total / (archive.nrows() - 1) as f64;
        if (radii[i] - xi * mean_distance).abs() > 1e-12 {
            return Err(DesignOptError::Numerical(
                "The kernel width disagrees with the projected archive distances.".into(),
            ));
        }
    }
    let angle = directions[[0, 1]].atan2(directions[[0, 0]]).to_degrees();
    Ok((radii[0], radii[1], angle))
}

/// Draw the archive ranks, equal-cost curves, sampling ellipses and actual trials.
fn sampling_svg(
    fixed: &AntColonyIteration,
    rotated: &AntColonyIteration,
    costs: &[f64],
    ellipses: [(f64, f64, f64); 2],
) -> SvgPlot {
    let scale = 131.;
    let x = |p: f64| 740. + scale * p;
    let y = |p: f64| 342. - scale * p;
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let blue = hex(darker_color(item_color(0), 0.8));
    let purple = hex(darker_color(item_color(3), 0.9));
    let selected = hex(item_color(5));
    let ink = "#12283d";
    let gray = "#465b70";
    let title = "How an ant samples a new design";
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="680" viewBox="0 0 1050 680">
<title>{title}</title>
<desc>Both ants choose rank 2 but draw different displacements. Only the rotated trial beats the cost at rank 7 in this draw.</desc>
<defs><clipPath id="plot"><rect x="452" y="156" width="576" height="372"/></clipPath></defs>
<rect width="1050" height="680" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="525" y="38" font-size="29">{title}</text>
<text x="525" y="72" font-size="20" fill="{gray}">Both ants choose rank 2 from the same archive. Rotation aligns the Gaussian with the valley.</text>
<g font-size="23">
<text x="203" y="124">Center selection</text>
<text x="740" y="124">One ant in each of two runs</text>
</g>
<g fill="{gray}">
<text x="45" y="179">Rank</text>
<text x="105" y="179">Cost</text>
<text x="257" y="179">Draw probability</text>
</g>
<rect x="452" y="156" width="576" height="372" fill="none" stroke="#c6ced8"/>
<g clip-path="url(#plot)" fill="none" stroke="#c6ced8" stroke-width="1.25">"##
    );
    // Invert u = x + y/2 and v = y - x/2 on the ellipse u² + 15v² = cost.
    let angle = -(0.5_f64).atan().to_degrees();
    for cost in [0.6_f64, 2., 5., 10., 20., 40.] {
        let rx = scale * (cost / 1.25).sqrt();
        let ry = rx / 15_f64.sqrt();
        write!(
            svg,
            r#"<ellipse transform="translate(740 342) rotate({angle})" rx="{rx}" ry="{ry}"/>"#
        )
        .unwrap();
    }
    svg.push_str("</g>");
    for tick in -2_i32..=2 {
        let label = tick.to_string().replace('-', "−");
        write!(
            svg,
            r#"<text x="{}" y="555">{label}</text>"#,
            x(tick.into())
        )
        .unwrap();
        if tick.abs() <= 1 {
            write!(
                svg,
                r#"<text x="432" y="{}">{label}</text>"#,
                y(tick.into()) + 6.
            )
            .unwrap();
        }
    }
    svg.push_str(
        r#"<g font-size="21" font-style="italic">
<text x="740" y="582">x</text><text x="404" y="348">y</text></g>"#,
    );

    let index = fixed.center_indices[0];
    let center = fixed.starting_population.row(index);
    let (cx, cy) = (x(center[0]), y(center[1]));
    for ((a, b, angle), color, line) in
        [(ellipses[0], &purple, "10 6"), (ellipses[1], &blue, "none")]
    {
        write!(svg, r#"<ellipse transform="translate({cx} {cy}) rotate({})" rx="{}" ry="{}" fill="{color}" fill-opacity="0.075" stroke="{color}" stroke-width="3" stroke-dasharray="{line}"/>"#,
            -angle, a*scale, b*scale).unwrap();
    }
    for (i, p) in fixed.starting_population.outer_iter().enumerate() {
        let row = 173. + 47. * (i + 1) as f64;
        let percent = 100. * fixed.rank_probabilities[i];
        let width = 6. * percent;
        let (bar, color, fill, number, radius) = if i == index {
            (
                selected.as_str(),
                selected.as_str(),
                selected.as_str(),
                "white",
                15,
            )
        } else {
            ("#7894ac", gray, "white", ink, 13)
        };
        write!(
            svg,
            r#"<g transform="translate(0 {row})" fill="{color}">
<text x="105" y="6">{:.2}</text>
<rect x="148" y="-8" width="{width}" height="16" fill="{bar}"/>
<text x="{}" y="6" text-anchor="start">{percent:.1}%</text></g>"#,
            costs[i],
            156. + width
        )
        .unwrap();
        for (u, v) in [(45., row), (x(p[0]), y(p[1]))] {
            write!(
                svg,
                r#"<g transform="translate({u} {v})">
<circle r="{radius}" fill="{fill}" stroke="{color}" stroke-width="2"/>
<text y="6" font-size="17" fill="{number}">{}</text></g>"#,
                i + 1
            )
            .unwrap();
        }
    }
    let (fx, fy) = (x(fixed.trials[[0, 0]]), y(fixed.trials[[0, 1]]));
    let (rx, ry) = (x(rotated.trials[[0, 0]]), y(rotated.trials[[0, 1]]));
    let halo = r#"stroke="white" stroke-width="5" stroke-linejoin="round" paint-order="stroke""#;
    write!(svg,
        r#"<g fill="{purple}">
<path d="M615 222L{fx} {fy}" stroke="{purple}" stroke-width="1.8"/>
<path transform="translate({fx} {fy})" d="M-10 -6L-6 -10L0 -4L6 -10L10 -6L4 0L10 6L6 10L0 4L-6 10L-10 6L-4 0Z" stroke="white" stroke-width="1.5"/>
<text x="595" y="185" {halo}>Fixed-axis trial (dashed ellipse)</text>
<text x="595" y="211" {halo}>Cost {:.2}, discarded</text></g>
<g fill="{blue}">
<path d="M962 401L{rx} {ry}" stroke="{blue}" stroke-width="1.8"/>
<path transform="translate({rx} {ry})" d="M0 -12L12 0L0 12L-12 0Z" stroke="white" stroke-width="1.8"/>
<text x="894" y="423" {halo}>Rotated trial (solid ellipse)</text>
<text x="894" y="449" {halo}>Cost {:.2}, kept</text></g>
<text x="525" y="612">Distances to the other six designs set each ellipse’s spread of one standard deviation.</text>
<text x="525" y="637">Trials can fall outside the ellipses. Another draw can reverse the outcome.</text>
<text x="525" y="662" fill="{gray}">Gray curves show equal cost. A trial must beat the cost at rank 7 (about {cutoff:.2}).</text>
</g></svg>"#,
        fixed.trial_objectives[0], rotated.trial_objectives[0], cutoff = costs[costs.len()-1]).unwrap();
    SvgPlot {
        svg,
        plotted: costs.len() + 2,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
