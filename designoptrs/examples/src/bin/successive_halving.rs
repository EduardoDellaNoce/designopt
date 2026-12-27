//! See why Hyperband starts fresh when cheap evaluations reverse the ranking.
//!
//! From `designoptrs`, run `cargo run -p designopt-examples --bin successive_halving`.
//! A plain run saves `Console Output.txt` and `successive_halving.svg` below `RESULTS`
//! and opens the figure index. Use `--no-show` to keep it closed. Use `--no-save`
//! to check the calculation without writing files. Use `--help` for all options.
//!
//! Minimize the squared error `(x - r/4)^2` on [0, 1]. The resource r sets
//! the cost of each evaluation. The target uses r = 4, so its minimum is at
//! x = 1. Cheaper evaluations favor smaller x.
//!
//! A bracket is one run of successive halving. Each rung evaluates its designs
//! at the same resource. Here the best half advance, rounded down, and the
//! resource doubles. The first rung favors x near 0.25. It drops a design
//! near 1. At r = 2, the two survivors switch rank. Testing the finalist at
//! r = 4 costs four units even after the test at r = 2.
//!
//! Hyperband starts each later bracket with fresh designs at a higher resource.
//! The last bracket tests all its draws at full resource. One wins among the
//! five full tests. The discarded design lies closer to 1 and would beat it.
//! The solver never ran that test. The figure rounds x to three decimal places.
//! See [`designopt_point::successive_halving`] for the schedule.
//!
//! To inspect the rank reversal, compare `designs` and `values` in the first
//! two records of `result.rungs` after the solver call.

//!
//! The dashboard updates once per full-resource rung. Each point shows the best
//! full-resource observation so far. The five tests form three rungs, one per bracket.
//! Compare the first bracket alone with all brackets. Which extra tests improve the winner?

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignOptError, Result};
use designopt_examples::{RunOptions, say};
use designopt_plotting::{SvgPlot, style::FONT_FAMILY};
use designopt_point::successive_halving::{
    SuccessiveHalvingOptions, SuccessiveHalvingResult, successive_halving,
};
use designopt_point::{MultiFidelityProblem, OptimizationStatus, PointBounds};
use ndarray::{ArrayView2, array};

/// Check the rank reversal before using it to explain the final selection.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false)
        .read_env("Follow the promotions and full resource charges in Hyperband.")?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let mut error = |x: ArrayView2<'_, f64>, r: f64| Ok(x.column(0).mapv(|v| (v - r / 4.).powi(2)));
    let bounds = PointBounds::new(array![0.], array![1.])?;
    let mut problem =
        MultiFidelityProblem::new(&mut error, bounds, 1., 4., Default::default(), None)?;
    let options = SuccessiveHalvingOptions {
        reduction_factor: 2,
        // The two survivors switch rank, and the last bracket wins.
        seed: 221_775,
        ..Default::default()
    };
    let result = successive_halving(&mut problem, &options, None)?;
    explain_steps(&out, &problem, &result)?;

    let full: Vec<_> = result
        .rungs
        .iter()
        .filter(|r| r.resource == problem.max_resource())
        .collect();
    let mut best = full[0];
    let path = designopt_examples::gradient_views::recorded_path(
        best.point.view(),
        Some(best.objective_value),
        full.iter().skip(1).enumerate().map(|(i, &r)| {
            if r.objective_value < best.objective_value {
                best = r;
            }
            (i + 1, best.point.view(), best.objective_value)
        }),
    );
    if result.objective_value != Some(best.objective_value)
        || (best.point[0] - 1.).powi(2) != best.objective_value
    {
        return Err(DesignOptError::Numerical(
            "The selected design must win at full resource.".into(),
        ));
    }
    say!(
        out,
        "{}   Full-resource cost {:.6}   minimum 0 at x = 1",
        result.status.as_str(),
        best.objective_value
    );
    designopt_examples::gradient_views::show_path(
        &out,
        "Successive halving",
        &path,
        &PointBounds::new(array![0.], array![1.])?,
        |x| (x[0] - 1.).powi(2),
        &[],
    )?;

    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    problem: &MultiFidelityProblem<'_>,
    result: &SuccessiveHalvingResult,
) -> Result<()> {
    let [first, second, _, _, _, last] = result.rungs.as_slice() else {
        return Err(DesignOptError::Numerical(
            "Expected six Hyperband rungs.".into(),
        ));
    };
    let dropped = first.designs.column(0).iter().copied().fold(0., f64::max);
    let full_tests: usize = result
        .rungs
        .iter()
        .filter(|r| r.resource == problem.max_resource())
        .map(|r| r.designs.nrows())
        .sum();
    if !(result.status == OptimizationStatus::EvaluationsCompleted
        && second.designs.nrows() == 2
        && second.designs[[0, 0]] == first.point[0]
        && second.values[0] > second.values[1]
        && dropped > result.point[0]
        && !second.designs.column(0).iter().any(|&x| x == dropped)
        && full_tests == 5
        && result.objective_value == Some(last.objective_value)
        && result.counts.resource == 34.)
    {
        return Err(DesignOptError::Numerical(
            "Expected the survivors to switch rank and the last bracket to win.".into(),
        ));
    }

    say!(
        out,
        "Minimize (x - r/4)^2 on [0, 1]. At full resource r = 4, the minimum is at x = 1."
    );
    say!(
        out,
        "To fill the next rung of a bracket, keep the best half and round the count down."
    );
    // Rank the first rung independently and check the promoted rows.
    let mut starts = first.designs.column(0).to_vec();
    starts.sort_by(|x, y| (x - 0.25).abs().total_cmp(&(y - 0.25).abs()));
    if !second
        .designs
        .column(0)
        .iter()
        .copied()
        .eq(starts[..2].iter().copied())
    {
        return Err(DesignOptError::Numerical(
            "The two best low-resource observations must advance.".into(),
        ));
    }
    say!(
        out,
        "At r = 1, the two designs nearest 0.25 advance. They are {:.4} and {:.4}.",
        starts[0],
        starts[1]
    );
    for rung in &result.rungs {
        let n = rung.designs.nrows();
        if rung.rung == 0 {
            say!(out, "Start a new bracket with {n} fresh designs.");
        }
        say!(
            out,
            "  At r = {}, the rung costs {} units. x = {:.3} gives the lowest error {:.5}.",
            rung.resource,
            n as f64 * rung.resource,
            rung.point[0],
            rung.objective_value
        );
    }
    say!(out, "The first rung drops x = {dropped:.3}.");
    say!(
        out,
        "The lead switches from x = {:.3} to x = {:.3}.",
        first.point[0],
        second.point[0]
    );
    say!(
        out,
        "Among {full_tests} full tests, bracket 3 wins with x = {:.3}.",
        result.point[0]
    );
    say!(
        out,
        "The discarded design lies closer to 1 and would win at full resource."
    );
    say!(
        out,
        "{} evaluations cost {} units. Each promotion costs the full new resource.",
        result.counts.objective,
        result.counts.resource
    );
    if out.folder().is_some() {
        out.write_svg("successive_halving.svg", &schedule_svg(result, dropped))?;
    }
    Ok(())
}

/// Connect repeated designs on a common scale. Each horizontal row shows one rung.
fn schedule_svg(result: &SuccessiveHalvingResult, dropped: f64) -> SvgPlot {
    let ink = "#12283d";
    let gray = "#42566e";
    let blue = "#205d94";
    let green = "#08634e";
    let band = "#e5f4ee";
    let diamond = "M0 -13L13 0L0 13L-13 0Z";
    let minimum = "M-9 -6H9L0 7Z";
    let purple = "#753e84";
    let title = "Why Hyperband starts fresh";
    let first = &result.rungs[0];
    let second = &result.rungs[1];
    let winner = result.point[0];
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="970" viewBox="0 0 1320 970">
<title>{title}</title>
<desc>The first bracket drops x = {dropped:.3}. Its two survivors switch rank when the resource doubles. The third bracket supplies the best full test at x = {winner:.3}.</desc>
<rect width="1320" height="970" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="22">
<text x="660" y="46" font-size="35">{title}</text>
<text x="660" y="86" fill="{gray}">Minimize (<tspan font-style="italic">x</tspan> − <tspan font-style="italic">r</tspan>/4)<tspan dy="-8" font-size="16">2</tspan><tspan dy="8"> on [0, 1]. Doubling resource </tspan><tspan font-style="italic">r</tspan> moves the optimal <tspan font-style="italic">x</tspan> from 0.25 to 0.5 to 1.</text>
<text x="660" y="120">Each row is a rung. To fill the next rung of a bracket, keep the best half and round the count down.</text>
<g transform="translate(0 165)" text-anchor="start" fill="{gray}">
<circle cx="53" r="8" fill="white" stroke="{gray}" stroke-width="2.5"/>
<text x="74" y="7">Other tested design</text>
<path transform="translate(310 0)" d="{diamond}" fill="{blue}"/>
<text x="334" y="7">Rung winner</text>
<path d="M496 -14V14" stroke="{blue}" stroke-width="4"/>
<text x="514" y="7">Promotion</text>
<path transform="translate(660 0)" d="{minimum}" fill="{purple}"/>
<text x="682" y="7">Optimal <tspan font-style="italic">x</tspan> (<tspan font-style="italic">r</tspan>/4)</text>
<rect x="871" y="-13" width="34" height="26" fill="{band}" stroke="{green}"/>
<text x="915" y="7">Full test (<tspan font-style="italic">r</tspan> = 4)</text>
<circle cx="1124" r="18" stroke="{green}" stroke-width="2.5" fill="none"/>
<path transform="translate(1124 0)" d="{diamond}" fill="{green}"/>
<text x="1155" y="7">Final winner</text>
</g>
<path d="M36 198H1284 M36 512H1284 M36 686H1284" stroke="#c8d4de" stroke-width="1.5"/>
<text x="89" y="234">Bracket</text>
<text x="214" y="234">Designs</text>
<text x="343" y="234">Resource <tspan font-style="italic">r</tspan></text>
<text x="721" y="234">Design <tspan font-style="italic">x</tspan></text>
<text x="1167" y="234">Resource used</text>
<text x="1167" y="269" fill="{gray}">designs × <tspan font-style="italic">r</tspan></text>"##
    );
    let project = |x: f64| 421. + 600. * x;
    for tick in 0..=4 {
        let value = f64::from(tick) / 4.;
        write!(
            svg,
            r#"<text x="{}" y="269" fill="{gray}">{value}</text>"#,
            project(value)
        )
        .unwrap();
    }
    for (index, rung) in result.rungs.iter().enumerate() {
        let bracket = first.bracket - rung.bracket + 1;
        let n = rung.designs.nrows();
        let resource = rung.resource;
        let full = resource == 4.;
        let color = if full { green } else { blue };
        let background = if full { band } else { "white" };
        let y = 322 + index * 69 + (bracket - 1) * 36;
        write!(svg, r#"<g transform="translate(0 {y})">"#).unwrap();
        if full {
            write!(
                svg,
                r#"<rect x="36" y="-33" width="1248" height="64" fill="{band}"/>"#
            )
            .unwrap();
        }
        let source = if rung.rung == 0 {
            write!(svg, r#"<text x="89" y="7">{bracket}</text>"#).unwrap();
            "new"
        } else {
            "promoted"
        };
        write!(svg, r##"<text x="214" y="7" fill="{gray}">{n} {source}</text>
<text x="343" y="7" fill="{color}">{resource}</text>
<text x="1167" y="7" fill="{color}">{n} × {resource} = {}</text>
<path d="M421 0H1021 M421 -6V6 M571 -5V5 M721 -5V5 M871 -5V5 M1021 -6V6" stroke="#899eaf" stroke-width="1.5"/>"##, n as f64 * resource).unwrap();
        for &design in rung.designs.column(0) {
            let x = project(design);
            if rung.rung > 0 {
                write!(
                    svg,
                    r#"<path d="M{x} -59V0" stroke="{blue}" stroke-width="4"/>"#
                )
                .unwrap();
            }
            if design != rung.point[0] {
                write!(
                    svg,
                    r#"<circle cx="{x}" r="8" fill="white" stroke="{gray}" stroke-width="2.5"/>"#
                )
                .unwrap();
            }
        }
        // The exact minimum is a reference. It need not be among the samples.
        write!(
            svg,
            r#"<path transform="translate({} -25)" d="{minimum}" fill="{purple}"/>"#,
            project(resource / 4.)
        )
        .unwrap();
        let best = rung.point[0];
        let x = project(best);
        let (label, marker) = if full && result.objective_value == Some(rung.objective_value) {
            write!(
                svg,
                r#"<circle cx="{x}" r="19" fill="none" stroke="{green}" stroke-width="3"/>"#
            )
            .unwrap();
            (x - 57., green)
        } else {
            (x + 50., blue)
        };
        write!(svg, r#"<path transform="translate({x} 0)" d="{diamond}" fill="{marker}" stroke="white" stroke-width="2"/>"#).unwrap();
        write!(
            svg,
            r#"<rect x="{}" y="-14" width="62" height="28" fill="{background}"/>
<text x="{label}" y="7" fill="{marker}">{best:.3}</text>"#,
            label - 31.
        )
        .unwrap();
        if index == 0 {
            let label = project(dropped) - 49.;
            write!(
                svg,
                r#"<rect x="{}" y="-14" width="62" height="28" fill="white"/>
<text x="{label}" y="7" fill="{gray}">{dropped:.3}</text>"#,
                label - 31.
            )
            .unwrap();
        }
        svg.push_str("</g>");
    }
    write!(svg, r#"<text x="660" y="813">At <tspan font-style="italic">r</tspan> = 1, <tspan font-style="italic">x</tspan> = {:.3} leads. At <tspan font-style="italic">r</tspan> = 2, <tspan font-style="italic">x</tspan> = {:.3} overtakes it.</text>
<text x="660" y="847">The cheapest test drops <tspan font-style="italic">x</tspan> = {dropped:.3}. At <tspan font-style="italic">r</tspan> = 4, it would beat <tspan font-style="italic">x</tspan> = {winner:.3}.</text>
<text x="660" y="895" fill="{green}" font-size="24">Later brackets start fresh at higher resources. Bracket 3 wins with <tspan font-style="italic">x</tspan> = {winner:.3}.</text>
<text x="660" y="936" fill="{gray}">The {} evaluations use {} resource units. Each promotion uses the full new resource.</text>
</g></svg>"#, first.point[0], second.point[0], result.counts.objective, result.counts.resource).unwrap();
    SvgPlot {
        svg,
        plotted: result.counts.objective,
        skipped: 0,
        hidden_back_faces: 0,
    }
}
