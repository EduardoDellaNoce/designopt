//! See how an infeasible design can become the first parent in stochastic ranking.
//!
//! Minimize x squared for x between 0 and 5, subject to x >= 3.
//! The first generation starts with A at 1, B at 3 and C at 4.
//! Stochastic ranking compares neighboring designs over successive passes.
//! Each time A meets B, the comparison favors A on objective with probability
//! 0.45 or B on violation with probability 0.55. B and C are both feasible,
//! so B always wins their comparison on objective. The bar gives the probabilities
//! for one comparison. The shuffle and the sequence of comparisons determine rank.
//!
//! The improved stochastic ranking evolution strategy (ISRES) selects two parents.
//! Here A ranks first. B still has the lowest objective among all feasible
//! observations, including the offspring. The solver returns B when the generation
//! limit stops the search. See [designopt_point::population::stochastic_ranking_evolution_strategy()].
//!
//! Inspect the second generation. Does its first parent satisfy the constraint?
//! Run `cargo run -p designopt-examples --bin stochastic_ranking_evolution_strategy` from DesignOptRs.
//! Add `-- --no-show` to save the figures without opening them.

// Copyright 2026 Eduardo Rodrigues Della Noce
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::fmt::Write;

use designopt_core::{DesignBox, DesignOptError, Result};
use designopt_examples::{RunOptions, population_views::show_domain, say};
use designopt_plotting::SvgPlot;
use designopt_plotting::style::{FONT_FAMILY, GOOD_COLOR, INFEASIBLE_RING_COLOR};
use designopt_point::OptimizationStatus;
use designopt_point::constrained::{
    ConstraintResiduals, ConstraintTolerances, NonlinearConstraints,
};
use designopt_point::population::{
    FeasiblePopulationCandidate, PopulationDetails, PopulationOptions, PopulationProblem,
    StochasticRankingEvolutionStrategyOptions, stochastic_ranking_evolution_strategy,
};
use ndarray::{ArrayView1, array};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Inspect the first generation and compare parent selection with the best feasible observation.
fn main() -> Result<()> {
    let Some(run) = RunOptions::optimization(env!("CARGO_BIN_NAME"), false).read_env(
        "Compare parent selection with the best feasible observation in stochastic ranking.",
    )?
    else {
        return Ok(());
    };
    let out = run.start()?;
    let bounds = DesignBox::new(array![0.0], array![5.0])?;
    let mut objective = |x: ArrayView1<'_, f64>| Ok(x[0].powi(2));
    let mut residual =
        |x: ArrayView1<'_, f64>| ConstraintResiduals::new(array![3.0 - x[0]], array![]);
    let mut constraints =
        NonlinearConstraints::new(&mut residual, ConstraintTolerances::uniform(1, 0, 0.0)?)?;
    let mut problem = PopulationProblem::new(&mut objective, &bounds);
    problem.constraints = Some(&mut constraints);
    let initial = array![[1.0], [3.0], [4.0]];
    let options = StochasticRankingEvolutionStrategyOptions {
        population: PopulationOptions {
            population_size: initial.nrows(),
            max_iterations: 20,
            ..Default::default()
        },
        parent_count: Some(2),
        ..Default::default()
    };
    let result = stochastic_ranking_evolution_strategy(
        &mut problem,
        Some(initial.view()),
        &mut ChaCha8Rng::seed_from_u64(5),
        &options,
        &Default::default(),
        &mut Default::default(),
        None,
    )?;
    explain_steps(&out, &initial, &options, &result)?;

    show_domain(
        &out,
        "Stochastic ranking",
        &result,
        |x| x[0].powi(2),
        9.,
        Some(|x| ConstraintResiduals::new(array![3. - x[0]], array![])),
    )?;
    out.finish()
}

fn explain_steps(
    out: &designopt_examples::RunOutput,
    initial: &ndarray::Array2<f64>,
    options: &StochasticRankingEvolutionStrategyOptions,
    result: &designopt_point::population::FeasiblePopulationResult,
) -> Result<()> {
    let Some([a, b, c]) = result.initial_population.as_deref() else {
        return Err(DesignOptError::Numerical(
            "Expected three initial observations.".into(),
        ));
    };
    let Some(PopulationDetails::StochasticRankingEvolutionStrategy(step)) = result
        .history
        .first()
        .and_then(|record| record.details.as_ref())
    else {
        return Err(DesignOptError::Numerical(
            "Missing first-generation parent order.".into(),
        ));
    };
    if !(result.public_status() == OptimizationStatus::MaxIterations
        && result.feasible
        && !result.success
        && step.selected_indices == [0, 1]
        && step.starting_population == initial
        && [a.violation, b.violation, c.violation] == [2.0, 0.0, 0.0]
        && [a.objective_value, b.objective_value, c.objective_value]
            == [Some(1.0), Some(9.0), Some(16.0)]
        && result.point.as_ref() == Some(&b.point)
        && result.objective_value == b.objective_value)
    {
        return Err(DesignOptError::Numerical(
            "A must rank first among the parents and B must remain the best feasible design."
                .into(),
        ));
    }
    say!(out, "A ranks first and B ranks second as parents.");
    say!(
        out,
        "A has objective 1 and violates the constraint by {}.",
        a.violation
    );
    say!(
        out,
        "B remains the best feasible observation at x = {} with objective 9.",
        b.point[0]
    );
    if out.folder().is_some() {
        let figure = ranking_svg([a, b, c], options.objective_probability);
        out.write_svg("stochastic_ranking_evolution_strategy.svg", &figure)?;
    }
    Ok(())
}

/// Show the initial observations on the quadratic and the rule for one comparison.
fn ranking_svg(rows: [&FeasiblePopulationCandidate; 3], probability: f64) -> SvgPlot {
    let x = |p: f64| 76.0 + 180.0 * p;
    let y = |f: f64| 594.0 - 24.0 * f;
    let [a, b, c] = rows;
    let [fa, fb, fc] = rows.map(|row| row.objective_value.expect("checked scalar"));
    let (ax, ay) = (x(a.point[0]), y(fa));
    let (bx, by) = (x(b.point[0]), y(fb));
    let (cx, cy) = (x(c.point[0]), y(fc));
    let (va, vb) = (a.violation, b.violation);
    let hex = |[r, g, b]: [u8; 3]| format!("#{r:02x}{g:02x}{b:02x}");
    let red = hex(INFEASIBLE_RING_COLOR);
    let boundary = hex(GOOD_COLOR);
    let green = "#175e32";
    let ink = "#12283d";
    let gray = "#354861";
    let title = "Stochastic ranking can put an infeasible parent first";
    // A quadratic Bezier segment draws x squared exactly up to the top of the plot.
    let end = x(21.0_f64.sqrt());
    let middle = (x(0.0) + end) / 2.0;
    let mut svg = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="660" viewBox="0 0 1000 660">
<title>{title}</title>
<desc>A wins an objective comparison against B. B wins on constraint violation and has the lowest feasible objective.</desc>
<rect width="1000" height="660" fill="white"/>
<g font-family="{FONT_FAMILY}" text-anchor="middle" fill="{ink}" font-size="18">
<text x="500" y="34" font-size="27">{title}</text>
<text x="500" y="66" font-size="19" fill="{gray}">Minimize <tspan font-style="italic">f</tspan>(<tspan font-style="italic">x</tspan>) <tspan stroke="{gray}" stroke-width="0.6">=</tspan> <tspan font-style="italic">x</tspan><tspan dy="-7" font-size="14">2</tspan><tspan dy="7"> for <tspan font-style="italic">x</tspan> at least 3. This run selects A first and returns B.</tspan></text>
<rect x="{bx}" y="90" width="360" height="504" fill="#eaf5ee"/>
<rect x="76" y="90" width="900" height="504" fill="none" stroke="#c7d4df" stroke-width="1.2"/>
<path d="M{bx} 90V594" stroke="{boundary}" stroke-width="2" stroke-dasharray="8 5"/>
<text x="635" y="124" text-anchor="start" fill="{green}">Feasible for <tspan font-style="italic">x</tspan> at least 3</text>
<path d="M76 594Q{middle} 594 {end} 90" stroke="{ink}" stroke-width="3" fill="none"/>
<text x="526" y="647" font-size="20">Design <tspan font-style="italic">x</tspan></text>
<text transform="translate(22 342) rotate(-90)" font-size="20">Objective <tspan font-style="italic">f</tspan>(<tspan font-style="italic">x</tspan>)</text>
<g font-size="16">"##
    );
    for tick in 0..=5 {
        write!(svg, r#"<text x="{}" y="620">{tick}</text>"#, x(tick.into())).unwrap();
    }
    for tick in [0, 5, 10, 15, 20] {
        write!(
            svg,
            r#"<text x="60" y="{}" text-anchor="end">{tick}</text>"#,
            y(tick.into()) + 5.0
        )
        .unwrap();
    }
    write!(
        svg,
        r##"</g>
<rect x="98" y="112" width="474" height="169" fill="white" stroke="#bccddd" stroke-width="1.3"/>
<text x="335" y="143" font-size="20">Each comparison of A and B uses a fresh draw</text>"##
    )
    .unwrap();
    for (left, share, criterion, winner, color) in [
        (
            0.0,
            probability,
            "Compare objective",
            format!("A wins  ({fa} &lt; {fb})"),
            red.as_str(),
        ),
        (
            probability,
            1.0 - probability,
            "Compare violation",
            format!("B wins  ({vb} &lt; {va})"),
            green,
        ),
    ] {
        let start = 110.0 + 450.0 * left;
        let width = 450.0 * share;
        let center = start + width / 2.0;
        write!(svg, r#"<rect x="{start}" y="160" width="{width}" height="60" fill="{color}" stroke="white" stroke-width="3"/>
<text x="{center}" y="185" fill="white">{:.0}%</text>
<text x="{center}" y="208" fill="white">{criterion}</text>
<text x="{center}" y="254" fill="{color}">{winner}</text>"#, share * 100.0).unwrap();
    }
    write!(svg, r#"<text x="335" y="317" fill="{red}">In this run, A ranks ahead of B on objective.</text>
<text x="796" y="482" fill="{green}">For two feasible designs,</text>
<text x="796" y="507" fill="{green}">the objective always decides.</text>
<text x="796" y="532" fill="{green}">B beats C because {fb} &lt; {fc}.</text>
<g text-anchor="start">
<g transform="translate({ax} {ay})" fill="{red}">
<path d="M-7 -7L7 7M-7 7L7 -7" stroke="white" stroke-width="9"/>
<path d="M-7 -7L7 7M-7 7L7 -7" stroke="{red}" stroke-width="5"/>
<text x="-120" y="-75">A. First parent</text>
<text x="-120" y="-51">Infeasible,  <tspan font-style="italic">f</tspan> = {fa}</text>
</g>
<g transform="translate({bx} {by})" fill="{green}">
<path d="M0 -12L12 0L0 12L-12 0Z" stroke="white" stroke-width="2"/>
<text x="20" y="7">B. Second parent</text>
<text x="20" y="32">Best feasible design returned,  <tspan font-style="italic">f</tspan> = {fb}</text>
</g>
<g transform="translate({cx} {cy})" fill="{gray}">
<circle r="9" stroke="white" stroke-width="2"/>
<text x="18" y="9">C. Third place</text>
<text x="18" y="34">Not selected</text>
<text x="18" y="59">Feasible,  <tspan font-style="italic">f</tspan> = {fc}</text>
</g></g>
<path d="M{} {ay}H{bx}m-9 -5l9 5 -9 5M{} {ay}m9 -5l-9 5 9 5" fill="none" stroke="{red}" stroke-width="2"/>
<text x="466" y="552" fill="{red}">Violation of A = {va}</text>
</g></svg>"#,ax + 13.0,ax + 13.0).unwrap();
    SvgPlot {
        svg,
        plotted: rows.len(),
        skipped: 0,
        hidden_back_faces: 0,
    }
}
